"""030 A1: a pair of true reference transitions under two different share counts."""
import numpy as np
import torch

from packetization.configs import root
from packetization.metrics.quality import mse
from packetization.network import EP
from packetization_studies.audit import require
from packetization_studies.offline import aligned, load_controls
from . import clean_error, spec
from .devmap import check_traces, inputs
from .fixed import shape
from .focal import ANCHORS, CORE
from .phase import checksum
from .width import BITS

SOURCES = 25
BLOCKS = (slice(2), slice(2, 10))
FLAGS = np.vstack([np.zeros(3, bool), np.ones(3, bool), BITS])
SCENARIOS = ("steady", "native1", "native6", "native11", "reset", "iid20")


def membership(s):
    n = shape(s)
    h, w = s.planes[0][1:]
    r, left = w % 6, w-w % 6
    y, x = np.indices((h, w))
    part = np.where(x < left, x+5*y, r*y+x-left)
    shares = (part[None]+np.arange(22)[:, None, None]) % 6
    counts = np.stack([(shares == i).sum((1, 2)) for i in range(6)], 1)
    require(np.ptp(counts, axis=1).max() <= 1 and np.all(counts.sum(1) == n)
            and min(s.sizes) >= n*22, "unbalanced tails")
    # Both C states have identical flags in the three columns. All outside data are present.
    ids = np.full((224, h, w), 3, dtype=np.int8)
    ids[list(CORE)] = shares % 3
    return ids.ravel(), counts


def laws():
    p = EP["EP5"].transition()
    pi = EP["EP5"].equilibrium()
    require(np.max(abs(p-np.array([[.9, .1, 0], [.4, .6, 0], [0, .9, .1]]))) < 1e-13
            and np.allclose(pi, [.8, .2, 0]), "EP5 law changed")
    d = (np.diag([0., 1., 0.]), np.diag([1., 0., 1.]))
    def power(n):
        return np.linalg.matrix_power(p, int(n))
    kernels = np.stack([power(5) @ v @ power(6) for v in d] +
                       [p @ d[int(a)] @ power(4) @ d[int(b)] @ power(5) @ d[int(c)] @ p
                        for a, b, c in BITS])
    for block in BLOCKS:
        require(np.max(abs(kernels[block].sum(0)-power(11))) < 1e-13, "wrong frame length")
    one = np.ones(3)
    steady = pi @ kernels @ one
    iid = np.r_[[.2, .8], np.where(BITS, .8, .2).prod(1)]
    states = [pi, *[np.full(3, 1/3) @ power(11*t) for t in ANCHORS]]
    mass = [np.einsum("i,aij,bjk,k->ab", state, kernels, kernels, one) for state in states]
    law = np.stack([*mass, np.outer(steady, steady), np.outer(iid, iid)])
    project = np.column_stack([np.eye(2)[BITS[:, 1].astype(int)], np.eye(8)])
    require(law.min() >= -1e-15 and
            np.max(abs(project.T @ law[:, 2:, 2:] @ project-law)) < 1e-12,
            "projection of six-bit events failed")
    for a in BLOCKS:
        for b in BLOCKS:
            require(np.max(abs(law[:, a, b].sum((1, 2))-1.)) < 1e-12, "wrong pair mass")
    return law


def observe(codec, frames, initial, masks, clean):
    first, second, prior = [], [], []
    hi = 0.
    for i, keep in enumerate(masks[0]):
        im = codec.decode(frames[0], keep, True, initial)
        require(im is not None, "undefined reference after failure")
        if i in (1, 9):
            hi = max(hi, float((im-frames[0].clean).abs().max()))
        prior.append(checksum(im))
        first.append(float(mse(frames[0].original, im)))
        row = []
        for j, take in enumerate(masks[1]):
            out = codec.decode(frames[1], take, True, im)
            require(out is not None, "second frame decode failed")
            if i in (1, 9) and j in (1, 9):
                hi = max(hi, float((out-frames[1].clean).abs().max()))
            row.append(float(mse(frames[1].original, out)))
        second.append(row)
    f, v = np.array(first), np.array(second)
    require(hi <= 1e-5 and np.array_equal(v[1], v[9]) and np.array_equal(v[0], v[2])
            and np.array_equal(v[:, 1], v[:, 9]) and np.array_equal(v[:, 0], v[:, 2])
            and f[1] == f[9] == clean[0] and v[1, 1] == clean[1], "intact or duplicate inconsistency")
    return dict(first=f, second=v, ref_sha=prior, intact=hi, failed=np.zeros(110, bool),
                y1=f <= 2*clean[0], y2=v <= 2*clean[1], clean=clean)


def collect(frame, t, standby):
    s = spec(frame, t, "EP5")
    ids, counts = membership(s)
    mask = np.column_stack([FLAGS, np.ones(10, bool)])[:, ids]
    z = np.concatenate(frame.planes).astype(float).ravel()
    fill = z.reshape(224, -1)[standby]
    def stats(x):
        return [x.size, np.count_nonzero(x), (x*x).sum()]
    mass = np.array([stats(z[~keep]) for keep in mask])
    return mask, dict(seed=np.uint64(s.seed), counts=counts, missing=mass, filler=stats(fill),
                      share_sha=checksum(ids), code_sha=checksum(frame.encoded.code), sites=shape(s))


def measure(source):
    base, profiles = inputs(source)
    meta, width = load_controls(root(), "width-653")
    other, support = load_controls(root(), "support-652")
    aligned(meta, other)
    require(meta["model_sha"] == source.codec.model_sha and meta["inputs"] == base.info["sources"]
            and np.array_equal(width["table"][:22], CORE) and np.array_equal(profiles, support["profiles"]),
            "wrong calibration")
    standby = np.setdiff1d(np.arange(224), width["table"][:34])[:44]
    rows, traces = [], []
    for i in range(SOURCES):
        frames, sha = source.get(i)
        clean = np.array([clean_error(f) for f in frames])
        require(np.array_equal(clean, support["clean"][i]), "wrong clean error")
        for t in ANCHORS:
            pair = frames[t:t+2]
            masks, records = zip(*(collect(f, int(t)+a+1, standby) for a, f in enumerate(pair)))
            ref = source.codec.initial if t == 0 else frames[t-1].clean
            panel = torch.as_tensor(np.stack(masks), device=ref.device)
            row = observe(source.codec, pair, ref, panel, clean[t:t+2])
            row.update({k: np.stack([r[k] for r in records]) for k in records[0]})
            rows.append(row)
        traces.append(check_traces(base, i, sha, ("EP5", "iid20"), clean))
        print("OBSERVED", i, flush=True)
    x = {k: np.array([r[k] for r in rows]).reshape(SOURCES, 3, *np.shape(v)) for k, v in rows[0].items()}
    x.update(profiles=profiles, events=np.stack(traces), table=width["table"], standby=standby, weights=laws())
    return x


def outcomes(y1, y2, w):
    f = np.stack([(y1[..., a]*w[..., a, :2].sum(-1)).sum(-1) for a in BLOCKS], -1)
    v = np.stack([np.stack([(y2[..., a, b]*w[..., a, b]).sum((-1, -2)) for b in BLOCKS], -1)
                  for a in BLOCKS], -2)
    return f, v


def effects(v):
    d = v[..., 1]-v[..., 0]
    c, t = d[..., 0], d[..., 1]
    gain, alt = (abs(c)+abs(t)-abs(c+t))/4, np.minimum(c, -t)/2
    fixed = v.mean(-2).max(-1)
    require(np.max(abs(gain-v.max(-1).mean(-1)+fixed)) < 1e-12 and
            np.max(abs(alt-(v[..., 0, 1]+v[..., 1, 0])/2+fixed)) < 1e-12,
            "advantage identity")
    classes = np.where(np.minimum(abs(c), abs(t)) < .02, 4, (c < 0)*2 + (t > 0))
    return gain, alt, d, classes


def diagnose(y1, y2, w, x, name):
    f, v = outcomes(y1, y2, w)
    _, negative = outcomes(y1, np.repeat(y2[..., 1:2, :], 10, axis=-2), w)
    require(np.max(abs(negative[..., 1, :]-negative[..., 0, :])) < 1e-12, "history leaks into clean case")
    gain, alt, d, category = effects(v)
    both = (f[..., None]+v)/2
    spread = (category == 0).any(1)
    x.update({name+"_"+k: a for k, a in dict(f=f, v=v, delta=d, gain=gain, alt=alt,
                                              category=category, clean_control=negative).items()})
    return dict(g_pp=float(100*gain.mean()), a_pp=float(100*alt.mean()), sources=int(spread.sum()),
                classes=np.bincount(category.ravel(), minlength=5).tolist(),
                drop_g_pp=(100*(gain.sum()-gain.sum(1))/(gain.size-3)).tolist(),
                drop_a_pp=(100*(alt.sum()-alt.sum(1))/(alt.size-3)).tolist(),
                schedule_pct=(100*both.mean((0, 1))).tolist(), upper_pct=float(100*both.max((-1, -2)).mean()))


def summarize(x):
    p, q = x["y1"], x["y2"]
    require(q.shape == (25, 3, 10, 10) and not x["failed"].any()
            and np.array_equal(p, x["first"] <= 2*x["clean"][..., :1])
            and np.array_equal(q, x["second"] <= 2*x["clean"][..., 1:, None]), "response mismatch")
    w = x["weights"]
    out = {k: diagnose(p, q, weights, x, k) for k, weights in
           (("steady", w[0]), ("native", w[1:4]), ("reset", w[4]), ("iid20", w[5]))}
    steady = out["steady"]
    checks = dict(g=steady["g_pp"] >= 1.50, sources=steady["sources"] >= 8,
                  alternate=steady["a_pp"] > 0, native=out["native"]["a_pp"] > 0, reset=out["reset"]["a_pp"] > 0)
    groups = {"excluding": np.arange(5, 25)}
    for j, name in enumerate(("space", "time")):
        order = np.argsort(x["profiles"][:, j], kind="stable")
        groups.update({name+"_low": order[:12], name+"_high": order[12:]})
    strata = {k: [float(100*x["steady_"+term][ids].mean()) for term in ("gain", "alt")]
              for k, ids in groups.items()}
    losses = x["missing"][..., 0]/(22*x["sites"][..., None])
    errors = []
    for a in BLOCKS:
        prob = w[0, a, :2].sum(-1)
        mean = (losses[..., a]*prob).sum(-1)
        require(np.max(abs(mean-.2)) < 1e-12, "unequal mean erased fraction")
        errors.append([float((((losses[..., a]-.2)**2)*prob).sum(-1).mean()),
                       float((x["first"][..., a]*prob).sum(-1).mean()),
                       float((x["second"][..., a, 1]*prob).sum(-1).mean())])
    return dict(decision=all(checks.values()), checks=checks, results=out, strata=strata, errors=errors,
                intact=float(x["intact"].max()), filler_nz=int(x["filler"][..., 1].sum()))
