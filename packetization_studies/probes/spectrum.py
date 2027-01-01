"""Frozen spatial templates for the first propagation diagnostic of 008."""
import hashlib

import numpy as np
import torch

from packetization.metrics.quality import mse
from packetization.network import derive_seed
from packetization_studies.audit import require
from . import clean_error, decode, spec
from .devmap import check_traces, inputs
from .fixed import capacities, shape

SOURCES = 25


def positions(s, k, repeat=False):
    """Map all complete 2 x 5 cells bijectively. Never change a tail on a template swap."""
    n = shape(s)
    c, h, w = s.planes[0]
    require(0 <= k <= 15 and (not repeat or k < 2), "bad template")
    hh, ww = h//2*2, w//5*5
    u = np.arange(5)
    v = np.arange(2)[:, None]
    domain = "idea008-phase-repeat" if repeat else "idea008-phase"
    template = np.empty((c, 2, 5), np.int32)
    for chan in range(c):
        if k in (0, 1, 14, 15):
            a, b = {0: (4, 5), 1: (2, 1), 14: (4, 1), 15: (2, 5)}[k]
            idx = a*u+b*v
        else:
            idx = np.random.default_rng(derive_seed("idea008-map", s.seed, chan, k)).permutation(10)
        template[chan] = (idx.reshape(2, 5)+derive_seed(domain, s.seed, chan) % 10) % 10
    ids = np.empty((c, h, w), np.int32)
    ids[:, :hh, :ww] = np.tile(template, (1, hh//2, ww//5))
    outside = np.ones((h, w), bool)
    outside[:hh, :ww] = False
    extra = n-hh*ww
    target = capacities(s)[0]
    high = target > c*n//10
    order = np.r_[np.flatnonzero(high), np.flatnonzero(~high)]
    ids[:, outside] = order[np.arange(c*extra) % 10].reshape(c, extra)
    require(np.array_equal(np.bincount(ids.ravel(), minlength=10), target), "wrong branch quota")
    require(np.all(np.sort(template.reshape(c, 10), axis=1) == np.arange(10)), "not bijective")
    return ids, outside


def smooth(err):
    """Denominator includes four samples for every valid window, including boundary pixels."""
    blocks = (err[..., :-1, :-1], err[..., 1:, :-1], err[..., :-1, 1:], err[..., 1:, 1:])
    numerator = (sum(blocks)/4).square().sum()
    den = sum(x.square().sum() for x in blocks)/4
    return torch.stack((numerator, den))


def path(codec, frames, ref, labels=None, start=None, targets=None):
    err, clean, metrics = [], [], []
    for h, frame in enumerate(frames):
        keep = torch.ones_like(frame.encoded.code, dtype=torch.bool)
        if h == 0 and labels is not None:
            keep[:labels.numel()] = (labels.ravel()-start) % 10 >= 3
        ref = decode(codec, frame, keep, True, ref)
        metrics.append(mse(frame.original, ref))
        if labels is None:
            require(torch.allclose(ref, frame.clean, rtol=0, atol=1e-5), "clean sequence mismatch")
            clean.append(ref)
        else:
            e = ref.double()-targets[h].double()
            err.append(e.square().mean())
            if h == 0:
                terms = smooth(e)
    if labels is None:
        return clean, torch.stack(metrics).double().cpu().numpy()
    return torch.cat((torch.stack(err), terms, torch.stack(metrics).double()))


def masks_and_energy(e, q):
    require(np.all(np.isfinite(e)) and not (e < 0).any() and q.shape == e.shape[:-1]+(2,),
            "wrong disturbance energy")
    first = e[..., 0]
    zero = first == 0
    require(not e[..., 1:][zero].any() and np.array_equal(zero, q[..., 1] == 0),
            "inconsistent zero perturbation")
    smoothness = np.divide(q[..., 0], q[..., 1], out=np.zeros_like(first), where=~zero)
    require((smoothness >= 0).all() and (smoothness <= 1+1e-12).all(), "invalid smoothing")
    ratios = np.divide(e[..., 1:], first[..., None], out=np.zeros_like(e[..., 1:]), where=~zero[..., None])
    metrics = np.stack((smoothness, ratios[..., 1], e[..., 2], ratios[..., 0]), -1)
    return metrics


def matched(e):
    a, b = e[..., 0, 0], e[..., 1, 0]
    return (np.minimum(a, b) > 0) & (np.maximum(a, b) <= 1.1*np.minimum(a, b))


def average(values, mask):
    n = mask.sum((1, 2))
    present = n > 0
    averages = (values*mask[..., None]).sum((1, 2))[present]/n[present, None]
    return dict(count=int(n.sum()), sources=int(present.sum()), per_source_count=n.tolist(),
                by_source=averages.tolist(), supporting=(averages > 0).sum(0).tolist(),
                mean=averages.mean(0).tolist() if present.any() else None,
                loo=((averages.sum(0)-averages)/(len(averages)-1)).tolist() if len(averages) > 1 else [])


def contrast(e, q):
    values = masks_and_energy(e, q)
    diff = values[..., 1, :]-values[..., 0, :]
    eligible = matched(e)
    full = values.mean((1, 2))
    energy = e.sum((1, 2))
    full[..., 1] = np.divide(energy[..., 2], energy[..., 0],
                             out=np.zeros_like(energy[..., 0]), where=energy[..., 0] > 0)
    each = full[:, 1]-full[:, 0]
    delta = each.mean(0)
    larger = e[..., 1, 0] > e[..., 0, 0]
    return dict(matched=average(diff, eligible), unmatched=average(diff, ~eligible),
                larger=average(diff, eligible & larger), other=average(diff, eligible & ~larger),
                all=delta.tolist(), all_sources=each.tolist(),
                all_loo=((each.sum(0)-each)/(len(each)-1)).tolist())


def first_gate(r):
    m = r["matched"]
    return dict(coverage=m["count"] >= 150 and m["sources"] >= 13,
                smoothing=m["mean"] is not None and m["mean"][0] >= .03,
                propagation=m["mean"] is not None and m["mean"][1] >= .05 and m["supporting"][1] >= 13,
                unconditional=min(r["all"][:3]) > 0)


def observe(source, base, templates, repeat=False):
    records = []
    for i in range(SOURCES):
        frames, sha = source.get(i)
        errors = np.array([clean_error(f) for f in frames])
        check_traces(base, i, sha, ("EP6",), errors)
        for j in (0, 5, 10):
            clip = frames[j:j+3]
            ref = source.codec.initial if not j else frames[j-1].clean
            target, clean = path(source.codec, clip, ref)
            s = spec(clip[0], j+1, "EP6")
            observations, hashes = [], []
            tail = None
            for k in templates:
                ids, outside = positions(s, k, repeat)
                if tail is None:
                    tail = ids[:, outside]
                require(np.array_equal(tail, ids[:, outside]), "tail moved")
                hashes.append(hashlib.sha256(ids.astype("<i4").tobytes()).hexdigest())
                code = torch.tensor(ids, device=ref.device)
                observations.append(torch.stack([path(source.codec, clip, ref, code, start, target)
                                                 for start in range(10)]))
            values = torch.stack(observations, dim=1).cpu().numpy()
            records.append(dict(seed=np.uint64(s.seed), time=j+1, index=i, shape=s.planes[0],
                                clean=errors[j:j+3], replay=clean, layout_sha=hashes,
                                tail=tail.size, energy=values[..., :3], smooth=values[..., 3:5],
                                mse=values[..., 5:], passed=values[..., 5:] <= 2*errors[j:j+3]))
        print("OBSERVED", i, templates, flush=True)
    return {key: np.array([v[key] for v in records]).reshape(SOURCES, 3, *np.shape(item))
            for key, item in records[0].items()}


def measure(source):
    base, _ = inputs(source)
    x = observe(source, base, (0, 1, 2))
    x["match"] = matched(x["energy"])
    return x


def summarize(x):
    require(x["energy"].shape == (25, 3, 10, 3, 3) and
            np.array_equal(x["time"], np.tile([1, 6, 11], (25, 1))) and
            np.array_equal(x["index"], np.repeat(np.arange(25)[:, None], 3, 1)) and
            np.array_equal(x["match"], matched(x["energy"])), "panel mismatch")
    require(np.all(np.isfinite(x["mse"])) and
            np.array_equal(x["passed"], x["mse"] <= 2*x["clean"][:, :, None, None]), "bad flags")
    e, q = x["energy"], x["smooth"]
    main = contrast(e, q)
    first = e[..., 0]
    positive = first[first > 0]
    gates = first_gate(main)
    return dict(decision=all(gates.values()), checks=gates, H_L=main, clean_frames=225,
                measured=int(x["mse"].size), axes=["Q", "E2_over_E0", "E2", "E1_over_E0"],
                smallest=float(positive.min()) if positive.size else None, zero=int((first == 0).sum()),
                tiny=int((first < 1e-10).sum()), quantiles=np.percentile(first, [5, 25, 50, 75, 95]).tolist(),
                mean_Q_R2_E2_R1=masks_and_energy(e, q).mean((0, 1, 2)).tolist(),
                rates=(x["passed"].mean((0, 1, 2))*100).tolist())
