"""021 A1. Four decisive masks with the same physical side unions."""
from hashlib import sha256

import numpy as np
import torch

from packetization.configs import root
from packetization.metrics.quality import mse
from packetization.network import EP, derive_seed
from packetization.strategies import validate
from packetization_studies.audit import require
from packetization_studies.offline import aligned, load_controls
from . import clean_error, decode, spec
from .devmap import inputs, check_traces
from .fixed import shape
from .focal import ANCHORS
from .spatial import ACTIVE

SOURCES = 25
POINTS = [0, 1, 8, 9]
CELLS = np.array([12, 3, 10, 5])
POLES = np.array(list(np.ndindex((2,)*4)), dtype=bool)
OUT = np.setdiff1d(np.arange(224), ACTIVE)
NAMES = ("F", "X", "U", "H")


def weights():
    p = EP["EP6"]
    matrix = p.transition()
    z = np.tile(p.equilibrium(), (16, 1))
    for i, power in enumerate((0, 1, 7, 1)):
        z = z @ np.linalg.matrix_power(matrix, power)
        z *= POLES[:, i, None] == [True, False, True]
    w = z.sum(1).reshape((2,)*4)
    cut = w.sum((1, 2))[:, None, None, :]*w.sum((0, 3))[None, :, :, None]
    require(np.isclose(w.sum(), 1) and np.isclose(cut.sum(), 1)
            and np.all(w >= 0) and np.allclose(w, w.transpose(3, 2, 1, 0))
            and np.allclose(cut, cut.swapaxes(1, 2)), "incorrect four-slot distribution")
    return w.ravel(), cut.ravel()


def partners():
    left = list(OUT)
    pairs = {}
    for k in ACTIVE:
        other = next(v for v in left if (v < 128) == (k < 128))
        pairs[k] = other
        left.remove(other)
    return pairs


def layouts(s, swapped=False, labels=None):
    n = shape(s)
    q = n//8
    require(q >= 1, "too few spatial sites")
    ids = np.full((4, s.units), -1, dtype=np.int32)
    pairs = partners()
    if labels is None:
        labels = ACTIVE < 128
    require(len(labels) == 34 and np.sum(labels) == 11, "unexpected role counts")

    def chunks(k):
        gen = np.random.default_rng(derive_seed("idea021", s.seed, "channel", int(k)))
        idx = k*n+gen.permutation(n)
        return idx[:6*q].reshape(2, 3, q), idx[6*q:]

    for (k, v), motion in zip(pairs.items(), labels):
        primary, mid = chunks(k)
        blank, _ = chunks(v)
        if swapped:
            primary[:, 0] = primary[::-1, 0].copy()
        m = len(mid)
        ids[:, mid] = np.repeat(np.arange(2, 8), np.diff(np.arange(7)*m//6))
        for arm in range(4):
            supplements = []
            for side, endpoint in enumerate((0, 9)):
                a, b = primary[side], blank[side]
                count = 2 if arm == 2 else (3 if motion == (side == 0) else 1)
                ids[arm, np.vstack((a[:count], b[:4-count]))] = endpoint
                supplements.append(np.vstack((a[count:], b[4-count:])))
            p = np.stack(supplements)
            if arm == 1:
                p = p[::-1]
            if arm == 3:
                p[:, 1] = p[::-1, 1].copy()
            ids[arm, p[0]] = 1
            ids[arm, p[1]] = 8
    unused = np.flatnonzero(ids[0] == -1)
    require((ids[:, unused] == -1).all(), "inconsistent spare channels")
    order = np.random.default_rng(derive_seed("idea021", s.seed, "fill")).permutation(len(unused))
    space = s.sizes-np.bincount(ids[0, ids[0] >= 0], minlength=10)
    ids[:, unused[order]] = np.repeat(np.arange(10), space)
    f, x, u, h = ids
    require(np.array_equal(f <= 1, u <= 1) and np.array_equal(f >= 8, u >= 8),
            "unequal side unions")
    swap = np.array([0, 8, 2, 3, 4, 5, 6, 7, 1, 9])
    require(np.array_equal(swap[f.reshape(224, n)[ACTIVE]], x.reshape(224, n)[ACTIVE]),
            "unpaired X")
    for sl in (slice(None, 128*n), slice(128*n, None)):
        fixed = np.bincount(f[sl], minlength=10)
        require(all(np.array_equal(np.bincount(a[sl], minlength=10), fixed) for a in (x, u, h)),
                "different branch quotas")
    return np.stack([validate(s, a) for a in ids])


def response(codec, frames, t, clean):
    f = frames[t]
    s = spec(f, t+1, "EP6")
    ref = codec.initial if not t else frames[t-1].clean
    fresh = decode(codec, f, torch.ones_like(f.encoded.code, dtype=torch.bool), True, ref)
    e = float((fresh-f.clean).abs().max())
    require(e <= 1e-5, "changed clean output")
    maps = layouts(s)
    v = np.concatenate(f.planes).reshape(224, -1).astype(float)
    require(not v[OUT].any(), "check nonzero outside K")
    nz = v.ravel() != 0
    cells = np.ones((16, 10), dtype=bool)
    cells[:, POINTS] = POLES
    swapped = cells.copy()
    swapped[:, [1, 8]] = cells[:, [8, 1]]
    require(np.array_equal(cells[:, maps[1, nz]], swapped[:, maps[0, nz]]),
            "X changes observations beyond swap")
    same = (POLES[:, 0] == POLES[:, 1]) & (POLES[:, 2] == POLES[:, 3])
    require(np.array_equal(cells[same][:, maps[0]], cells[same][:, maps[2]]), "F/U discrepancy")
    raw, stats = [], []
    for bits in cells[CELLS]:
        keep = bits[maps[0]]
        y = decode(codec, f, torch.as_tensor(keep, device=ref.device), True, ref)
        raw.append(float(mse(f.original, y)))
        rx = v*keep.reshape(v.shape)
        stats.append([[np.count_nonzero(a), np.sum(a*a)] for a in (rx[:128], rx[128:])])
    return dict(mse=raw, clean=clean, mass=stats, error=e, sizes=s.sizes, seed=np.uint64(s.seed),
                layout_sha=[sha256(v.astype("<i4").tobytes()).hexdigest() for v in maps])


def measure(source):
    public, profiles = inputs(source)
    meta, table = load_controls(root(), "width-653")
    other, support = load_controls(root(), "support-652")
    aligned(meta, other)
    require(np.array_equal(ACTIVE, table["table"][:34]) and not support["nonzero"][..., OUT].any()
            and meta["inputs"] == public.info["sources"] and meta["model_sha"] == source.codec.model_sha
            and np.array_equal(profiles, support["profiles"]), "support or alignment mismatch")
    low = np.sort(np.argsort(profiles[:, 1], kind="stable")[:12])
    rows, observed = [], []
    for i in low:
        frames, sha = source.get(int(i))
        clean = np.array([clean_error(f) for f in frames])
        observed.append(check_traces(public, int(i), sha, ("EP6",), clean)[0])
        for j in ANCHORS:
            rows.append(response(source.codec, frames, j, clean[j]))
        print("OBSERVED", int(i), flush=True)
    x = {k: np.stack([r[k] for r in rows]).reshape(12, 3, *np.shape(v)) for k, v in rows[0].items()}
    return dict(**x, source_ids=low, profiles=profiles, cells=POLES[CELLS], events=np.array(observed),
                methods=np.array(NAMES), weights=np.stack(weights()),
                passed=x["mse"] <= 2*x["clean"][..., None])


def gate(y):
    require(y.shape == (12, 3, 4), "wrong four-cell panel")
    w, cut = weights()
    delta = w[12]-w[10]
    require(delta > 0 and abs(cut[12]-cut[10]) < 1e-14, "unpaired equilibrium")
    net = y.astype(int) @ np.array([1, 1, -1, -1])
    score = int(net.sum())
    pp = 100*delta*score/36
    require((pp >= 2.) == (score >= 8), "gate was rounded")
    return dict(decision=score >= 8, checks=dict(exchange=score >= 8), measured=144,
                delta=float(delta), net=score, pp=float(pp), source=net.sum(1).tolist(),
                totals=y.sum((0, 1)).tolist(), anchors=net.tolist())


def summarize(x):
    require(np.array_equal(x["passed"], x["mse"] <= 2*x["clean"][..., None])
            and np.array_equal(x["cells"], POLES[CELLS]), "changed score or masks")
    return dict(**gate(x["passed"]), error=float(x["error"].max()))
