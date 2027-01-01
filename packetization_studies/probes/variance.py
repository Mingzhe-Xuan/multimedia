"""016 A. Independent switches for motion and residual concentration."""
import hashlib

import numpy as np
import torch

from packetization.configs import root
from packetization.metrics.quality import mse
from packetization.network import derive_seed
from packetization.strategies import validate
from packetization_studies.audit import require
from packetization_studies.offline import load_controls
from . import clean_error, decode, spec
from .devmap import inputs, check_traces
from .fixed import positions, shape
from .focal import CORE, ANCHORS
from .recover import manual
from .spatial import ACTIVE

SOURCES = 25
ARMS = ("D", "M", "R", "C", "U")
KM, KR, O = list(CORE[:4]), list(CORE[4:]), ACTIVE[22:]
V = np.setdiff1d(np.arange(224), ACTIVE)


def grids(s):
    n = shape(s)
    require(n >= 64, "small control grid")
    b = positions(s)[1]
    c, u = (manual(s, b, name).reshape(224, n) for name in ("C", "U"))
    target = c.copy()
    target[KM] = u[KM]
    quota = np.diff(np.arange(11)*n//10)
    for k in KR:
        order = np.random.default_rng(derive_seed("idea016-res", s.seed, k)).permutation(n)
        target[k, order] = np.repeat(np.arange(10), quota)
    vertices = (V[:, None]*n+np.arange(n)).ravel()
    m, r = c.copy(), c.copy()
    for j in range(10):
        if j == b:
            continue
        spare = vertices[c.ravel()[vertices] == j]
        for a, group, start in ((r, KM, 0), (m, KR, 4*quota[j])):
            which = (np.sort(group)[:, None]*n+np.arange(n)).ravel()
            ix = which[target.ravel()[which] == j]
            dst = spare[start:start+len(ix)]
            require(len(ix) == len(group)*quota[j] == len(dst), "wrong swap size")
            a.flat[ix], a.flat[dst] = j, b
    require(not np.any((m != c) & (r != c)), "shared filler")
    d = np.where(m == c, r, m)
    require(np.array_equal(d[list(CORE)], target[list(CORE)]) and
            np.array_equal(r[list(CORE)], u[list(CORE)]) and
            all(np.array_equal(a[O], c[O]) for a in (d, m, r)), "changed support")
    return b, np.stack([validate(s, a.ravel()) for a in (d, m, r, c, u)])


def inputs_for_frame(f):
    z = np.concatenate(f.planes).astype(float)
    require(not np.any(z[V]), "nonzero filler")
    n = z.shape[1]*z.shape[2]
    raw = [np.count_nonzero(z[:128]), np.count_nonzero(z[128:]),
           (z[:128]**2).sum(), (z[128:]**2).sum()]
    vec = np.log1p(np.array(raw)/n).tolist()
    for group in (KM, KR):
        part = z[group]
        padded = np.pad(part, ((0, 0), (1, 1), (1, 1)), mode="edge")
        blocks = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(1, 2))
        diff = part-np.median(blocks, axis=(-2, -1))
        vec.append((diff**2).sum()/(1+(part**2).sum()))
    return np.array(vec)


def panel(codec, frames, j, events):
    f, g = frames[j:j+2]
    ref = codec.initial if not j else frames[j-1].clean
    a = decode(codec, f, torch.ones_like(f.encoded.code, dtype=torch.bool), True, ref)
    full = torch.ones_like(g.encoded.code, dtype=torch.bool)
    nxt = decode(codec, g, full, True, a)
    err = [float((a-f.clean).abs().max()), float((nxt-g.clean).abs().max())]
    require(max(err) <= 1e-5, "clean mismatch")
    s = spec(f, j+1, "iid20")
    n = shape(s)
    b, maps = grids(s)
    z = np.concatenate(f.planes).reshape(224, n).astype(float)
    require(not np.any(z[V]), "contaminated control")
    plane = maps.reshape(5, 224, n)
    detail = np.zeros((5, 224, 10), dtype=np.int32)
    for arm, prop in enumerate(plane):
        for k in range(10):
            detail[arm, :, k] = (prop == k).sum(1)
    stats = []
    for group in (KM, KR, O, V):
        v = z[group]
        stats.append([[np.bincount(layout[group].ravel(), weights=w.ravel(), minlength=10)
                       for w in (v != 0, v**2)] for layout in plane])
    residual = plane[2, O]
    other = plane[4, O]
    off = (residual != other)
    changed = np.array([off.sum(), (off & (z[O] != 0)).sum(), (off*z[O]**2).sum()])
    observed = np.broadcast_to(events[:, None], (3, 2, 11)).copy()
    observed[:, :, b] = [False, True]
    diff = ((observed[..., residual] != observed[..., other]) & (z[O] != 0)).sum((-2, -1))
    values = []
    receive = torch.as_tensor(observed, device=ref.device)
    ids = torch.as_tensor(maps, device=ref.device)
    for rep, h in np.ndindex(3, 2):
        keep = receive[rep, h, :10][ids]
        count = (f.encoded.code*keep[2] != f.encoded.code*keep[4]).sum().item()
        require(count == diff[rep, h], "U difference outside O")
        for i in range(5):
            y = decode(codec, f, keep[i], observed[rep, h, -1], ref)
            v = decode(codec, g, full, True, y)
            values.append(torch.stack([mse(f.original, y).double(), mse(g.original, v).double(),
                                       (y.double()-f.clean.double()).square().mean(),
                                       (v.double()-g.clean.double()).square().mean()]))
    raw = torch.stack(values).cpu().numpy().reshape(3, 2, 5, 4)
    require(np.array_equal(raw[:, :, 2][diff == 0], raw[:, :, 4][diff == 0]),
            "no effective change but decoder disagrees")
    return dict(raw=raw, error=err, main=b, seed=np.uint64(s.seed), packets=detail, mass=stats,
                change=changed, changed_received=diff, observed=observed, events=events,
                layout_sha=[hashlib.sha256(v.astype("<i4").tobytes()).hexdigest() for v in maps],
                size=s.planes[0][1:])


def measure(source):
    public, profiles = inputs(source)
    meta, ctrl = load_controls(root(), "width-653")
    require(meta["model_sha"] == source.codec.model_sha and meta["inputs"] == public.info["sources"]
            and np.array_equal(ctrl["table"][:34], ACTIVE), "unsupported table")
    rows, feat, clean = [], [], []
    for i in range(SOURCES):
        frames, sha = source.get(i)
        f = np.array([clean_error(u) for u in frames])
        events = check_traces(public, i, sha, ("iid20",), f)[0]
        feat.append([inputs_for_frame(u) for u in frames])
        clean.append(f[np.arange(15).reshape(3, 5)[:, :2]])
        for j in ANCHORS:
            rows.append(panel(source.codec, frames, j, events[:, j]))
        print("OBSERVED", i, flush=True)
    x = {k: np.stack([r[k] for r in rows]).reshape(SOURCES, 3, *np.shape(v))
         for k, v in rows[0].items()}
    clean = np.array(clean)
    return dict(**x, clean=clean, profiles=profiles, features=np.array(feat), methods=np.array(ARMS),
                passed=x["raw"][..., :2] <= 2*clean[:, :, None, None, None, :])

def contrast(y):
    y = y.astype(float).mean((0, 1, 2))
    d, m, r, c = y[:, :4].transpose(1, 0, 2)
    effects = np.stack([r-d, c-m, m-d, c-r, (r-d+c-m)/2, (m-d+c-r)/2, c-m-r+d])
    return dict(arms=y.tolist(), effects=effects.tolist(),
                weighted=(.2*effects[:, 0]+.8*effects[:, 1]).tolist())


def evidence(flags):
    y = flags.astype(int)
    d, m, r, c, u = np.moveaxis(y, 4, 0)
    h, g = (r-c)[..., 0, 1], (r-d)[..., 1, :]
    hu, gu = (u-c)[..., 0, 1], (u-d)[..., 1, :]
    vs_m = (r-m)[..., 0, 1]
    both = ((1-r[..., 0, 0])*(1-c[..., 0, 0])*h).sum()

    def stats(a):
        totals = a.reshape(25, -1).sum(1)
        return dict(net=int(a.sum()), positive=int((totals > 0).sum()),
                    wins=int((a > 0).sum()), losses=int((a < 0).sum()),
                    source=totals.tolist(), no_calibration=int(totals[5:].sum()))

    hh, gg, mm = stats(h), stats(g), stats(vs_m)
    code = (h.sum(2) > 0).astype(int)*2+(g.sum((2, 3)) > 0)
    checks = dict(lost=hh["net"] >= 23 and hh["positive"] >= 5,
                  received=gg["net"] >= 14 and gg["positive"] >= 5,
                  opposite=mm["net"] > 0 and mm["positive"] >= 5,
                  prior=bool(hu.sum() > 0 and gu.sum() > 0))
    return dict(checks=checks, decision=all(checks.values()), h=hh, g=gg, vs_m=mm,
                both=int(both), hu=stats(hu), gu=stats(gu), vs_u_h=stats(h-hu),
                vs_u_g=stats(g-gu), overlap=np.bincount(code.ravel(), minlength=4).tolist(),
                totals=y.sum((0, 1, 2)).tolist(), contrast=contrast(y))


def summarize(x):
    raw = x["raw"]
    y = x["passed"]
    require(y.shape == (25, 3, 3, 2, 5, 2) and np.array_equal(
        y, raw[..., :2] <= 2*x["clean"][:, :, None, None, None, :]), "wrong panel")
    expect = np.repeat(x["events"][:, :, :, None], 2, axis=3)
    for i, j in np.ndindex(25, 3):
        expect[i, j, :, :, x["main"][i, j]] = [False, True]
    require(np.array_equal(x["observed"], expect) and x["error"].max() <= 1e-5,
            "different background")
    return dict(**evidence(y), measured=int(y.size), mse_contrast=contrast(raw[..., :2]),
                error=float(x["error"].max()), changed=int((x["changed_received"] > 0).sum()))
