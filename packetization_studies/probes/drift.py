"""idea_003: common current packet events crossed with two input references."""
from itertools import combinations

import numpy as np
import torch

from packetization.metrics.quality import mse
from packetization_studies.audit import require
from . import DESIGN, clean_error, decode, mask_on, public, spec
from .devmap import check_traces, inputs
from .fixed import channel_values, header, layout, recover

SOURCES = 25
TIMES = np.array([2, 4, 7, 9, 12, 14])
ARMS = ("C", "S", "element_random", "placebo_C", "placebo_S")
ROTATIONS = 10


def activity(frame):
    x, nz, energy = channel_values(frame.planes)
    h = header(nz, energy, "energy")
    a, b = recover(spec(frame, 1), "energy", h)
    value = (energy[a].sum()+energy[b+128].sum()) / max(float(energy.sum()), 1e-20)
    return [nz[:128].sum() / x[:128].size, nz[128:].sum() / x[128:].size, value], h


def labels(frame, t, h, baseline):
    s = spec(frame, t)
    ids = [layout(s, "energy", h, public=True, k=k) for k in (1, 10)]
    ids += [baseline]
    ids += [layout(s, "random", b"", public=True, k=k) for k in (1, 10)]
    selected = recover(s, "energy", h)
    sites = int(np.prod(frame.geometry[0][1:]))
    weights = np.empty((len(ARMS), 2, 10))
    for m, slots in enumerate(ids):
        for b, index in enumerate(selected):
            subset = slots.reshape(224, sites)[index+128*b].ravel()
            weights[m, b] = np.bincount(subset, minlength=10)/len(subset)
    return [torch.tensor(i, dtype=torch.int32, device=frame.original.device) for i in ids], weights


def rotations(keep):
    return np.stack([np.roll(keep, k) for k in range(ROTATIONS)])


def measure_one(index, source, base):
    codec = source.codec
    frames, sha = source.get(index)
    clean = np.array([clean_error(f) for f in frames])
    streams = check_traces(base, index, sha, ("iid30",), clean)[0]
    features, headers = zip(*(activity(f) for f in frames))
    shape = (6, 3, ROTATIONS, 2, len(ARMS), 2)
    loss, drift = np.empty(shape), np.empty(shape)
    kept = np.empty((6, 3, ROTATIONS, len(ARMS), 2))
    q, prev = np.empty((6, 3)), np.empty((6, 3))
    prefix = {}
    for j, frame in enumerate(frames):
        t = j+1
        if t % 5 == 0:
            continue
        ids = public(frame, t, "element_random")
        baseline = mask_on(frame, ids)
        if t in TIMES:
            pos = int(np.flatnonzero(TIMES == t)[0])
            nxt = frames[t]
            layouts, mass = labels(frame, t, headers[j], ids)
            next_mask = torch.ones_like(nxt.encoded.code, dtype=torch.bool)
        for r, events in enumerate(streams[:, j]):
            start = j % 5 == 0
            ref0 = codec.initial if j == 0 else frames[j-1].clean
            old, intact = (ref0, True) if start else prefix[r]
            if t in TIMES:
                prev[pos, r] = float(mse(old, ref0))/clean[j-1]
                full = decode(codec, frame, torch.ones_like(baseline, dtype=torch.bool), True, old)
                q[pos, r] = float(mse(frame.original, full))/clean[j] - 1
                mask = rotations(events[:-1])
                kept[pos, r] = np.einsum("rk,mbk->rmb", mask, mass)
                for rot, row in enumerate(mask):
                    bits = torch.tensor(row, dtype=torch.bool, device=frame.original.device)
                    for ri, ref in enumerate((ref0, old)):
                        for ai, slots in enumerate(layouts):
                            x = decode(codec, frame, bits[slots], events[-1], ref)
                            y = decode(codec, nxt, next_mask, True, x)
                            key = (pos, r, rot, ri, ai)
                            loss[key] = (float(mse(frame.original, x)), float(mse(nxt.original, y)))
                            drift[key] = (float(mse(frame.clean, x)), float(mse(nxt.clean, y)))
            intact = intact and bool(events.all())
            if intact:
                ref = frame.clean
            else:
                bits = torch.tensor(events[:-1], dtype=torch.bool, device=frame.original.device)
                ref = decode(codec, frame, bits[baseline], events[-1], old)
            ref_loss = float(mse(frame.original, ref))
            frozen = base.mse[list(base.info["methods"]).index("element_random"), index,
                              DESIGN.channels.index("iid30"), r, j]
            require(np.isclose(ref_loss, frozen, rtol=2e-5, atol=1e-12), "prefix differs from P3")
            prefix[r] = (ref, intact)
    selected = streams[:, TIMES-1].swapaxes(0, 1)
    return dict(clean=clean, activity=np.array(features), headers=np.array([x.hex() for x in headers]),
                events=selected, trace=streams, q=q, previous=prev, mass=kept, mse=loss, drift=drift)


def measure(source):
    base, profiles = inputs(source)
    rows = []
    for i in range(SOURCES):
        rows.append(measure_one(i, source, base))
        print("OBSERVED", source.items[i][0].name, flush=True)
    a = {k: np.array([row[k] for row in rows]) for k in rows[0]}
    a.update(profiles=profiles, methods=np.array(ARMS), times=TIMES)
    a["passed"] = normalized(a) <= 2
    a["failed"] = ~np.isfinite(a["mse"])
    return a


def normalized(a):
    scale = a["clean"][:, np.column_stack([TIMES-1, TIMES])]
    return a["mse"]/scale[:, :, None, None, None, None, :]


def features(activity, threshold, shuffled, seed):
    bits = (activity > threshold).astype(float)
    x = bits[:, TIMES-1]
    h = np.stack([bits[:, (t-1)//5*5:t-1].mean(1) for t in TIMES], axis=1)
    if shuffled:
        # A window is a block. Both positions share the same donor window.
        block = h.reshape(-1, 2, 3)
        h = block[np.random.default_rng(seed).permutation(len(block))].reshape(h.shape)
    pos = np.broadcast_to((TIMES % 5 == 4).astype(float), x.shape[:-1])
    def pairs(a):
        return [a[..., i]*a[..., j] for i, j in combinations(range(3), 2)]
    plain = [np.ones_like(pos), pos, *x.transpose(2,0,1), *pairs(x)]
    history = [*h.transpose(2,0,1), *pairs(h)]
    cross = [x[..., i]*h[..., j] for i in range(3) for j in range(3)]
    return np.stack(plain, axis=-1), np.stack(plain+history+cross, axis=-1)


def predict(train, y, test):
    d = train.shape[-1]
    x = train.reshape(-1, d)
    ridge = np.eye(d)
    ridge[0, 0] = 0
    beta = np.linalg.solve(x.T @ x + ridge, x.T @ y.ravel())
    return test @ beta


def folds(values, visible, rotations=64):
    """Fit current-only and history controls using other sources only."""
    n = len(values)
    require(values.shape == (n, 6, 2, 2) and visible.shape == (n, 15, 3), "wrong folds")
    decisions = np.zeros((5+rotations, n, 6), dtype=bool)
    decisions[0] = True
    target = values[:, :, 0].mean(-1) - values[:, :, 1].mean(-1)
    thresholds = []
    for i in range(n):
        others = np.arange(n) != i
        train_y = target[others]
        median = np.median(visible[others], axis=(0,1))
        thresholds.append(median)
        decisions[2, i] = np.tile(train_y.reshape(-1, 2).mean(0) > 0, 3)
        for j in range(-1, rotations):
            seed = 19003 + i*(rotations+1)*2 + (j+1)*2
            xf, hf = features(visible[others], median, j >= 0, seed)
            xt, ht = features(visible[i:i+1], median, j >= 0, seed+1)
            if j == -1:
                decisions[3, i] = predict(xf, train_y, xt)[0] > 0
            decisions[5+j, i] = predict(hf, train_y, ht)[0] > 0
    score = np.where(decisions[..., None], values[None,:,:,0], values[None,:,:,1])
    by_src = score.mean(2)*100
    means = by_src.mean(1)
    metric = means.mean(1)
    k = int(np.argmax(metric[:4]))
    return dict(choices=decisions[:5].astype(int).tolist(), median=np.array(thresholds).tolist(),
                by_source=by_src[:5].tolist(), scores=means[:5].tolist(),
                policies=["always_C", "always_S", "position", "current", "history"],
                best_without_history=k, gain=float(metric[4]-metric[k]),
                lag=float(means[4,1]-means[k,1]),
                shuffled_mean=float(metric[5:].mean()),
                shuffled_ge=float((metric[5:] >= metric[4]).mean()))


def summarize(a):
    y = a["passed"]
    z = normalized(a)
    require(y.shape == (25,6,3,10,2,5,2) and not a["failed"].any(), "missing intervention")
    require(np.array_equal(y, z <= 2) and np.isfinite(z).all(), "incorrect success")
    data = a["events"][..., :-1]
    require(np.array_equal(a["trace"][:, :, TIMES-1].swapaxes(1,2), a["events"]),
            "events changed")
    require(np.allclose(a["mass"].mean(axis=3), data.mean(-1)[..., None, None]),
            "rotations changed a marginal")
    extremes = data.all(-1) | ~data.any(-1)
    require(np.allclose(z[extremes], z[extremes][..., :1, :], rtol=2e-5, atol=1e-11),
            "different layouts with full or empty transmission")
    same = a["previous"] == 0
    require(np.allclose(z[same][:, :, 0], z[same][:, :, 1], rtol=2e-5, atol=1e-11),
            "identical reference discrepancy")
    # Average over ten rotations before any source-wise aggregation.
    result = y.mean(3)
    diff = (result[...,0,:] - result[...,1,:])*100
    placebo = (result[...,3,:] - result[...,4,:])*100
    medium = (a["q"] >= .5) & (a["q"] < 1)

    def group(select):
        counts = select.sum((1, 2))
        valid = counts > 0
        if not valid.any():
            return dict(n=0, sources=0, supporting=0)
        def average(value):
            return np.stack([v[w].mean(0) for v, w in zip(value, select) if w.any()])
        paired = average(diff)
        gap = paired[:,1]-paired[:,0]
        p = average(placebo)
        var = z.var(3)[..., 0]  # current normalized distortion, per reference and arm
        variance = average(var[...,0]-var[...,1])
        return dict(n=int(counts.sum()), sources=int(valid.sum()), counts=counts.tolist(),
                    delta=paired.mean(0).tolist(), paired=gap.mean(0).tolist(),
                    pooled=diff[select].mean(0).tolist(), supporting=int((gap[:,0] > 1e-10).sum()),
                    paired_by_source=gap.tolist(), means=(100*average(result).mean(0)).tolist(),
                    variance_gain=variance.mean(0).tolist(), placebo=(p[:,1]-p[:,0]).mean(0).tolist())

    labels = dict(all=np.ones_like(medium), low=a["q"] < .5, medium=medium, high=a["q"] >= 1,
                  patch=a["events"][..., -1], no_patch=~a["events"][..., -1],
                  position2=np.broadcast_to((TIMES % 5 == 2)[None,:,None], medium.shape),
                  position4=np.broadcast_to((TIMES % 5 == 4)[None,:,None], medium.shape))
    labels.update({"lost_"+str(k): (~data).sum(-1) == k for k in range(11)})
    for j, name in enumerate(("spatial", "temporal")):
        ids = np.argsort(a["profiles"][:, j], kind="stable")
        low = np.isin(np.arange(SOURCES), ids[:12])
        labels[name+"_low"] = np.broadcast_to(low[:,None,None], medium.shape)
        labels[name+"_high"] = ~labels[name+"_low"]
    groups = {name: group(take) for name, take in labels.items()}
    h = folds(result[:, :, :, 1, :2, :].mean(2), a["activity"])
    clean = folds(result[:, :, :, 0, :2, :].mean(2), a["activity"])
    v = groups["medium"]
    gates = dict(coverage=v["n"] >= 45 and v["sources"] >= 13,
                 reversal=v["n"] > 0 and v["delta"][0][0] <= -3+1e-10 and
                 v["delta"][1][0] >= 8-1e-10 and v["paired"][0] >= 10-1e-10 and v["supporting"] >= 13,
                 propagated=v["n"] > 0 and v["paired"][1] >= 3-1e-10,
                 variance=v["n"] > 0 and v["variance_gain"][1] > 0,
                 visible=h["gain"] >= 2-1e-10 and h["lag"] > 1e-10 and
                 sum(h["scores"][4])*.5 > h["shuffled_mean"]+1e-10)
    focus = a["mass"][..., 0, 0] > .5
    require(np.array_equal(focus, a["mass"][..., 0, 1] > .5), "mismatched core positions")
    split = {}
    current = (y[..., 0, :].astype(float) - y[..., 1, :])*100
    for name, mask in (("core_in", focus), ("core_out", ~focus)):
        selected = mask & medium[..., None]
        split[name] = dict(n=int(selected.sum()), effect=current[selected].mean(0).tolist()
                           if selected.any() else None)
    gates["core_tradeoff"] = bool(split["core_in"]["n"] and split["core_out"]["n"] and
                                  split["core_in"]["effect"][1][0] > 0 and
                                  split["core_out"]["effect"][1][0] < 0)
    gates["distinct_from_placebo"] = bool(medium.any() and
                                          not np.allclose(diff[medium], placebo[medium]))
    gates["history_control"] = not np.allclose(result[:, :, :, 0, :2], result[:, :, :, 1, :2])
    psnr = -10*np.log10(np.maximum(a["mse"], 1e-16))
    return dict(decision=all(gates.values()), checks=gates, groups=groups, history=h, clean=clean,
                core_delivery=split, psnr_p05=np.percentile(psnr, 5, axis=(0,1,2,3)).tolist())
