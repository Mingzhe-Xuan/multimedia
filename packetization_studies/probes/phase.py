"""014 A. Fixed-reference, same-site vs crossed motion/residual erasures."""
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
from .devmap import check_traces, inputs
from .fixed import positions, shape
from .focal import ANCHORS
from .regions import patch
from .spatial import ACTIVE

SOURCES = 25
MV = ACTIVE[ACTIVE < 128]
RES = ACTIVE[ACTIVE >= 128]
CASES = ((-1, -1), (0, -1), (1, -1), (-1, 0), (-1, 1),
         (0, 0), (0, 1), (1, 0), (1, 1))
SIGNS = np.array([1, -1, -1, 1])


def cells_and_choices(z, seed):
    _, h, w = z.shape
    a, b = h//8, w//8
    yy, xx = np.indices((a, b))
    parity = ((yy//2 + xx//2) % 2).ravel()
    d = min((parity == j).sum() for j in range(2))
    require(d > 0, "empty checkerboard phase")
    local = np.stack([np.flatnonzero(parity == k)[:d] for k in range(2)])
    grid = (np.arange(h*w).reshape(h, w)[:a*8, :b*8]
            .reshape(8, a, 8, b).transpose(0, 2, 1, 3).reshape(64, a*b))
    pairs = grid[:, local]
    sites = np.sort(pairs.reshape(64, -1))

    def energy(x):
        return (x*x).sum(0).ravel()[sites]

    def median(x):
        padded = np.pad(x, ((0, 0), (1, 1), (1, 1)), mode="edge")
        blocks = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(1, 2))
        return np.median(blocks, axis=(-2, -1))

    m, r = z[MV[:4]], z[RES]
    med = median(m)
    u, v = energy(m-med), energy(med)
    c = energy(r-median(r))
    mass = np.stack([energy(z[grp]).sum(1) for grp in (MV, RES)])
    e = (mass/np.maximum(1, mass.sum(1, keepdims=True))).sum(0)
    score = np.stack([(np.sqrt(u*c)/(1+v)).sum(1), e,
                      (np.sqrt(u*np.roll(c, d, 1))/(1+v)).sum(1)])
    q = np.random.default_rng(derive_seed("idea014-Q", seed)).permutation(64)[:12]
    choice = np.vstack([np.argsort(-score, 1, kind="stable")[:, :12], q])
    return pairs, score, mass, choice


def maps(s, pairs, choice):
    n = shape(s)
    slots = positions(s)
    other = np.delete(np.arange(10), slots)
    free = np.setdiff1d(np.arange(224), ACTIVE)
    spare = (free[:, None]*n+np.arange(n)).ravel()
    a = np.full(s.units, -1, dtype=np.int32)
    counts = np.diff(34*n*np.arange(9)//8)
    rnd = np.random.default_rng(derive_seed("idea014-grid", s.seed))
    a.reshape(224, n)[ACTIVE] = rnd.permutation(np.repeat(other, counts)).reshape(34, n)
    k = s.sizes[slots[0]]
    carriers = spare[:2*k].reshape(2, k)
    require(carriers.max() < 128*n and s.sizes[slots[1]] == k, "unbalanced carriers")
    a[carriers] = np.asarray(slots)[:, None]
    rem = s.sizes-np.bincount(a[a >= 0], minlength=10)
    fill = np.random.default_rng(derive_seed("idea014-fill", s.seed))
    a[spare[2*k:]] = fill.permutation(np.repeat(np.arange(10), rem))
    validate(s, a)
    pts = np.sort(pairs[choice].transpose(1, 0, 2).reshape(2, -1))
    m, r = [((c[None, :, None]*n)+pts[:, None]).reshape(2, -1) for c in (MV, RES)]
    focus = np.column_stack([m, r])
    donors = carriers[:, :focus.shape[1]]
    a[focus], a[donors] = a[donors].copy(), a[focus].copy()
    b = a.copy()
    b[r] = a[r[::-1]]
    u, v = slots
    require(np.array_equal(a[:128*n], b[:128*n]) and
            np.array_equal(a[128*n:] == u, b[128*n:] == v) and
            np.array_equal(a[128*n:] == v, b[128*n:] == u) and
            np.count_nonzero(a != b) == r.size, "branch margins changed")
    return validate(s, a), validate(s, b), m, r


def checksum(z):
    if torch.is_tensor(z):
        z = z.detach().contiguous().cpu().numpy()
    return hashlib.sha256(z.tobytes()).hexdigest()


def observe(codec, f, keep, refresh, ref, repeat=False):
    model = codec.model.grace_coder.gracemodel.model
    preds, res = [], []

    def pred_hook(_, args, out):
        preds.append((out + args[0][:, :3])[0].detach().clone())

    def res_hook(_, args, out):
        res.append(out[0].detach().clone())

    handles = []
    try:
        handles.append(model.warpnet.register_forward_hook(pred_hook))
        handles.append(model.resDecoder.register_forward_hook(res_hook))
        image = decode(codec, f, keep, refresh, ref)
    finally:
        for handle in handles:
            handle.remove()
    require(len(preds) == len(res) == 1, "ambiguous hook")
    p, r = preds[0], res[0]
    diff = (p+r).float().clamp(0, 1) - image
    if refresh:
        diff[patch(f)] = 0
    err = float(diff.abs().max())
    require(err <= 1e-5, "pre-refresh disagreement")
    delta = 0.
    if repeat:
        y = decode(codec, f, keep, refresh, ref)
        delta = float((image-y).abs().max())
        gate = 2*clean_error(f)
        require(delta <= 1e-5 and bool((mse(f.original, y) <= gate) ==
                (mse(f.original, image) <= gate)), "hook affects output")
    return image, p, r, err, delta


def joint_effect(pred, res, before, clipped, actual, covered):
    dp = torch.stack([pred[i].double()-pred[0].double() for i in (1, 2)])
    dr = torch.stack([res[i].double()-res[0].double() for i in (3, 4)])
    data = []
    for mask in (None, covered):
        if mask:
            dp[(slice(None),)+mask] = 0
            dr[(slice(None),)+mask] = 0
        single = torch.cat([dp, dr]).square().flatten(1).mean(1)
        cross = torch.stack([(dp[i]*dr[j]).mean() for i, j in CASES[5:]])
        total = torch.stack([(dp[i]+dr[j]).square().mean() for i, j in CASES[5:]])
        require(torch.allclose(total, single[:2].repeat_interleave(2)+single[2:].repeat(2)+2*cross,
                               atol=1e-14, rtol=1e-10), "cross term mismatch")
        data.append(torch.cat([single, cross, total]))

    def errors(images):
        return torch.stack([(x.double()-images[0].double()).square().mean() for x in images])

    return torch.stack(data), torch.stack([errors(images) for images in (before, clipped, actual)])

def background(codec, f, g, ref, event, study, first):
    slots, ids, m, r = study
    state = event.copy()
    state[list(slots)] = True
    arrive = torch.as_tensor(state, device=ref.device)
    base = arrive[ids[0]]
    require(torch.equal(base, arrive[ids[1]]), "joint delivery changes a codeword")
    for t in slots:
        arrive[t] = False
    require(torch.equal(arrive[ids[0]], arrive[ids[1]]), "joint loss changes a codeword")
    full = torch.ones_like(g.encoded.code, dtype=torch.bool)
    imgs, pred, res, readings, errors, hashes = [], [], [], [], [], []
    for case, (i, j) in enumerate(CASES):
        keep = base.clone()
        if i >= 0:
            keep[m[i]] = False
        if j >= 0:
            keep[r[j]] = False
        if case >= 5:
            arrive[list(slots)] = True
            arrive[slots[i]] = False
            physical = arrive[ids[int(i != j)]]
            require(torch.equal(f.encoded.code*keep, f.encoded.code*physical), "payload mismatch")
        image, p, residual, err, delta = observe(codec, f, keep, state[-1], ref,
                                                 first and case in (0, 5))
        imgs.append(image)
        pred.append(p)
        res.append(residual)
        errors.append((err, delta))
        hashes.append([checksum(keep), checksum(image)])
        if case:
            require(torch.equal(p, pred[1+i if i >= 0 else 0]) and
                    torch.equal(residual, res[3+j if j >= 0 else 0]), "coupled decoder paths")
        nxt = decode(codec, g, full, True, image)
        readings.append(torch.stack([mse(f.original, image).double(), mse(g.original, nxt).double(),
                                     (image.double()-f.clean.double()).square().mean(),
                                     (nxt.double()-g.clean.double()).square().mean()]))
    before = [p+r for p, r in zip(pred, res)]
    clipped = [y.float().clamp(0, 1) for y in before]
    terms, energy = joint_effect(pred, res, before, clipped, imgs, patch(f) if state[-1] else None)
    return dict(raw=torch.stack(readings).cpu().numpy(), error=errors, digest=hashes,
                terms=terms.cpu().numpy(), energy=energy.cpu().numpy(), background=state)


def anchor(codec, frames, j, events, clean):
    ref = codec.initial if j == 0 else frames[j-1].clean
    f, g = frames[j:j+2]
    s = spec(f, j+1)
    z = np.concatenate(f.planes).astype(float)
    require(not z[np.setdiff1d(np.arange(224), ACTIVE)].any(), "outside active table")
    pairs, score, mass, chosen = cells_and_choices(z, s.seed)
    a, b, m, r = maps(s, pairs, chosen[0])
    slots = positions(s)
    study = (slots, *(torch.as_tensor(v, device=ref.device) for v in (np.stack([a, b]), m, r)))
    rows = [background(codec, f, g, ref, event, study, j == 0 and i == 0)
            for i, event in enumerate(events)]
    stats = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
    values = [z.ravel()[v] for v in (m, r)]
    return dict(**stats, clean=clean[j:j+2], events=events, choices=chosen, scores=score,
                primary=slots, seed=np.uint64(s.seed), time=j+1, size=z.shape[1:], mass=mass,
                overlap=[np.intersect1d(chosen[0], v).size for v in chosen[1:]],
                count=[(v != 0).sum(1) for v in values], channel_energy=[(v*v).sum(1) for v in values],
                reference=checksum(ref), layout_sha=[checksum(a), checksum(b)], d=pairs.shape[-1])


def measure(source):
    base, profiles = inputs(source)
    meta, controls = load_controls(root(), "width-653")
    require(np.array_equal(controls["table"][:34], ACTIVE) and
            meta["inputs"] == base.info["sources"] and meta["model_sha"] == source.codec.model_sha,
            "wrong support")
    result = []
    for i in range(SOURCES):
        frames, sha = source.get(i)
        clean = np.array([clean_error(f) for f in frames])
        events = check_traces(base, i, sha, ("iid30",), clean)[0]
        for j in ANCHORS:
            result.append(anchor(source.codec, frames, j, events[:, j], clean))
        print("OBSERVED", i, flush=True)
    x = {k: np.stack([r[k] for r in result]).reshape(SOURCES, 3, *np.shape(v))
         for k, v in result[0].items()}
    return dict(**x, passed=x["raw"][..., :2] <= 2*x["clean"][:, :, None, None, :],
                support=ACTIVE, profiles=profiles)


def factors(t):
    total = t[..., :4].sum((1, 2, 3))
    cross = t[..., 4:8].sum((1, 2))
    denom = np.where(total > 0, total, 1)
    c = -2*(cross[:, 0]+cross[:, 3])/denom
    x = -2*(cross[:, 1]+cross[:, 2])/denom
    return np.stack([total, c, x], 1)


def summarize(x):
    y = x["passed"]
    require(y.shape == (25, 3, 3, 9, 2) and
            np.array_equal(y, x["raw"][..., :2] <= 2*x["clean"][:, :, None, None, :]),
            "wrong panel")
    order = np.argsort(x["profiles"][:, 1], kind="stable")
    low, high = order[:12], order[12:]
    t = x["terms"][..., 1, :]
    cols = factors(t)
    _, c, crossed = cols[low].mean(0)
    now = x["raw"][..., 0]
    better = np.minimum(now[..., 1:3], now[..., 3:5])-now[..., [5, 8]]
    benefit = (better > 0) & (t[..., [4, 7]] < 0)
    count = int(benefit[low].any((1, 2, 3)).sum())
    additive = (now[..., [1, 1, 2, 2]] + now[..., [3, 4, 3, 4]] - now[..., :1])
    approx = additive <= 2*x["clean"][:, :, None, 0, None]
    diff = (y[..., 5:, :].astype(int)*SIGNS[:, None]).sum(3)
    per = diff.sum((1, 2, 3))
    l, h = (float(21*per[idx].mean()/18) for idx in (low, high))
    checks = dict(energy=bool(c >= .1 and c-crossed >= .1), counterexamples=count >= 4,
                  gain=l >= 3, selectivity=l-h >= 2)
    return dict(decision=all(checks.values()), checks=checks, measured=int(y.size),
                low=low.tolist(), high=high.tolist(), terms=cols.tolist(),
                full=factors(x["terms"][..., 0, :]).tolist(), means=[float(c), float(c-crossed)],
                counts=benefit.sum((1, 2, 3)).tolist(), supported=count,
                material=int((benefit & (better >= .01*x["clean"][:, :, None, 0, None]))[low].sum()),
                by_source=per.tolist(), low_pp=l, high_pp=h,
                by_time=diff[low].sum((0, 1, 2)).tolist(), by_repeat=diff[low].sum((0, 1, 3)).tolist(),
                net=int(per[low].sum()), additive=int((approx[low].astype(int)*SIGNS).sum()),
                overlap=x["overlap"].mean((0, 1)).tolist(), error=x["error"].max((0, 1, 2, 3)).tolist())
