"""010 A1. Test post-loss coverage at equal per-channel packet quotas."""
import hashlib

import numpy as np
import torch

from packetization.metrics.quality import mse
from packetization.network import derive_seed
from packetization.strategies import validate
from packetization_studies.audit import require
from . import clean_error, decode, spec
from .devmap import inputs, check_traces
from .fixed import positions, shape
from .focal import CORE, ANCHORS

SOURCES = 25
MV = list(CORE[:4])
ARMS = ("B", "R", "P")


def cases(b):
    other = np.delete(np.arange(10), b)
    kept = np.ones((2, 9, 10), bool)
    for i, d in enumerate((1, 4)):
        for j in range(9):
            kept[i, j, [b, other[j], other[(j+d) % 9]]] = False
    return kept


def variants(s):
    n = shape(s)
    b = positions(s)[1]
    y, x = np.indices(s.planes[0][1:])
    require(min(x.shape) >= 3, "no complete neighborhood")
    parity = (x+y) % 2
    grid = np.delete(np.arange(10), b)
    z = x % 3 + 3*(y % 3)
    pairs = [np.where(parity == p, grid[(z+d) % 9], b)
             for d in (0, 4) for p in (0, 1)]
    labels = np.array(pairs).reshape(4, n)
    raw = np.full((224, n), -1, np.int32)
    raw[MV] = labels
    raw[list(CORE[4:])] = b
    fill = np.random.default_rng(derive_seed("idea010-fill", s.seed))
    spare = fill.permutation(np.flatnonzero(raw < 0))
    free = s.sizes-np.bincount(raw[raw >= 0], minlength=10)
    raw.ravel()[spare] = np.repeat(np.arange(10), free)
    out = []
    count = np.array([np.bincount(row, minlength=10) for row in labels])
    for arm in ARMS:
        a = raw.copy()
        if arm != "B":
            for k, row in zip(MV, labels):
                rng = np.random.default_rng(derive_seed("idea010-"+arm, s.seed, k))
                mask = (row != b) if arm == "P" else np.ones(n, bool)
                a[k, mask] = rng.permutation(row[mask])
        for k, c in zip(MV, count):
            require(np.array_equal(np.bincount(a[k], minlength=10), c), "unequal quota")
        out.append(validate(s, a.ravel()))
    ids = np.stack(out)
    require(np.array_equal(ids[0] == b, ids[2] == b), "main packet changed")
    return b, ids, count


def window(x):
    return np.lib.stride_tricks.sliding_window_view(x, (3, 3)).sum((-1, -2))


def coverage(ids, motions, kept):
    present = kept[ids]
    active = motions != 0
    total = present.sum(0)
    count = window(total)
    holes = window(total == 0)
    missing = (active.any(0) & ~(active & present).any(0)).sum()
    return [count.min(), count.mean(), holes.max(), holes.mean(),
            np.sum(total == 0), missing / total.size]


def exposures(b, condition):
    kept = cases(b)
    if condition == "lost":
        return kept
    require(condition in ("received", "triple"), "unknown treatment")
    kept[..., b] = True
    if condition == "triple":
        kept = kept.all(0, keepdims=True)
    return kept


def anchor(codec, frames, j, clean, condition="lost"):
    ref = codec.initial if not j else frames[j-1].clean
    f, g = frames[j:j+2]
    s = spec(f, j+1)
    b, ids, quotas = variants(s)
    full = torch.ones(s.units, device=ref.device, dtype=torch.bool)
    require(spec(g, j+2).units == s.units, "successor geometry changed")
    first = decode(codec, f, full, True, ref)
    second = decode(codec, g, full, True, first)
    error = [float((x-y.clean).abs().max()) for x, y in zip((first, second), (f, g))]
    require(max(error) <= 1e-5, "intact replay mismatch")
    kept = exposures(b, condition)
    labels = ids.reshape(3, 224, *f.planes[0].shape[1:])[:, MV]
    motion = f.planes[0][MV]
    features = np.concatenate(f.planes).astype(float).ravel()
    stats = np.array([[np.bincount(a, weights=w, minlength=10)
                       for w in (features != 0, features**2)] for a in ids])
    mass = np.einsum("abk,dik->adib", stats, ~kept)
    expected = 3 if condition == "triple" else 2
    repeats = len(kept)
    total = stats.sum(2)
    main = stats[:, :, b]
    summed = 2*total+7*main if condition == "lost" else expected*(total-main)
    require(np.array_equal(mass[0].sum(1), mass[2].sum(1)) and np.array_equal(
        mass.sum(2), np.repeat(summed[:, None, :], repeats, 1)),
        "mismatched aggregate losses")
    maps = torch.as_tensor(ids, device=ref.device)
    receive = torch.as_tensor(kept, device=ref.device)
    geom = np.empty((3, repeats, 9, 6))
    raw = []
    for a, d, i in np.ndindex((3, repeats, 9)):
        geom[a, d, i] = coverage(labels[a], motion, kept[d, i])
        u = decode(codec, f, receive[d, i][maps[a]], True, ref)
        v = decode(codec, g, full, True, u)
        raw.append(torch.stack([mse(f.original, u), mse(g.original, v),
                                (u.double()-first.double()).square().mean(),
                                (v.double()-second.double()).square().mean()]))
    raw = torch.stack(raw).cpu().numpy().reshape(3, repeats, 9, 4)
    slots = 14 if condition == "lost" else 36-2*expected
    holes = np.arange(2)[:, None, None] if condition == "lost" else 0
    require(np.all(geom[0, :, :, :2] == slots) and np.all(
        geom[0, :, :, 2:4] == holes), "grid invariant")
    return dict(main=b, time=j+1, seed=np.uint64(s.seed), kept=kept, geometry=geom,
                loss=mass, packets=stats, quota=quotas, raw=raw, clean=clean[j:j+2],
                passed=raw[..., :2] <= 2*clean[j:j+2], reference=error,
                shape=motion.shape, active=(motion != 0).any(0).sum(),
                layout_sha=[hashlib.sha256(a.astype("<i4").tobytes()).hexdigest() for a in ids])


def measure(source, condition="lost"):
    public, _ = inputs(source)
    rows = []
    for i in range(SOURCES):
        frames, sha = source.get(i)
        clean = np.array([clean_error(f) for f in frames])
        check_traces(public, i, sha, ("iid30",), clean)
        rows.extend(anchor(source.codec, frames, j, clean, condition) for j in ANCHORS)
        print("OBSERVED", i, flush=True)
    return {k: np.stack([row[k] for row in rows]).reshape(SOURCES, 3, *np.shape(v))
            for k, v in rows[0].items()}


def split(y):
    b, r, p = np.moveaxis(y.astype(int), 2, 0)
    result = {}
    for name, other in (("R", r), ("P", p)):
        diff = b-other
        group = b[..., 0]*2+other[..., 0]
        result[name] = dict(net=diff.sum((0, 1, 2, 3)).tolist(),
                            source=diff[..., 1].sum((1, 2, 3)).tolist(),
                            offset=diff[..., 1].sum((0, 1, 3)).tolist(),
                            contributions=[int(diff[..., 1][group == j].sum()) for j in range(4)])
    return result


def summarize(x, repeats=2):
    y = x["passed"]
    require(y.shape == (25, 3, 3, repeats, 9, 2) and y.dtype == np.bool_ and
            np.array_equal(y, x["raw"][..., :2] <= 2*x["clean"][:, :, None, None, None, :]) and
            np.array_equal(x["time"], np.tile(ANCHORS+1, (SOURCES, 1))), "mismatched panel")
    result = split(y)
    r = result["R"]
    checks = dict(net=r["net"][1] >= 68, signs=sum(v > 0 for v in r["source"]) >= 8,
                  offsets=min(r["offset"]) > 0, pairing=result["P"]["net"][1] > 0,
                  recovery=r["contributions"][0] > 0)
    a = x["raw"][..., 2:].sum((1, 3, 4))
    require(not np.any((a[..., 0] == 0) & (a[..., 1] > 0)), "zero propagation denominator")
    return dict(decision=all(checks.values()), checks=checks, paired=result, arms=list(ARMS),
                measured=int(y.size), intact=int(x["reference"].size),
                mean=x["raw"].mean((0, 1, 3, 4)).tolist(),
                retention=[[float(v/u) if u else None for u, v in row] for row in a],
                coverage=x["geometry"].mean((0, 1, 4)).tolist(),
                hits=y.sum((0, 1, 3, 4)).tolist())
