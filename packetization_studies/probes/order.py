"""idea_004: measure fixed member losses before testing any sending order."""
import hashlib
from itertools import combinations

import numpy as np
import torch

from packetization.metrics.quality import mse
from packetization_studies.audit import require
from . import clean_error, decode, mask_on, public, spec

SOURCES = 8
TIMES = (1, 6, 11)
PAIRS = np.array(list(combinations(range(10), 2)))
LOSS = [(), *((i,) for i in range(10)), *map(tuple, PAIRS)]


def observe(codec, frame, ref, t):
    ids = public(frame, t, "channel_interleave")
    layout = mask_on(frame, ids)
    capacities = spec(frame, t).sizes
    values = np.concatenate([np.abs(x.astype(float).ravel()) for x in frame.planes])
    activity = np.bincount(ids, weights=values, minlength=10) / capacities
    errors = []
    for erased in LOSS:
        keep = torch.ones_like(layout, dtype=torch.bool)
        for k in erased:
            keep &= layout != int(k)
        image = decode(codec, frame, keep, True, ref)
        if not erased:
            require(torch.allclose(frame.clean, image, atol=1e-5, rtol=0), "clean mismatch")
        errors.append(mse(frame.original, image))
    identity = hashlib.sha256(ids.astype("<i4").tobytes()).hexdigest()
    return dict(mse=torch.stack(errors).cpu().numpy().astype(float), clean=clean_error(frame),
                activity=activity, capacity=capacities, layout_sha=identity)


def measure(source):
    rows = []
    for i in range(SOURCES):
        frames, _ = source.get(i)
        for t in TIMES:
            ref = source.codec.initial if t == 1 else frames[t-2].clean
            rows.append(observe(source.codec, frames[t-1], ref, t))
        print("OBSERVED", source.items[i][0].name, flush=True)
    out = {k: np.array([r[k] for r in rows]).reshape(SOURCES, len(TIMES), *np.shape(v))
           for k, v in rows[0].items()}
    out["erasures"] = np.array([[j in z for j in range(10)] for z in LOSS])
    out["passed"] = out["mse"] <= 2*out["clean"][..., None]
    out["failed"] = np.zeros_like(out["passed"])
    out["frames"] = np.array(TIMES)
    out.update(paired(out))
    return out


def slots(a, b, sizes, activity):
    def legal(x, y):
        return sizes[a] == sizes[x] and sizes[b] == sizes[y]
    choices = [(2, 3, 6, 7)] + [(x, x+1, y, y+1)
                               for x in range(1, 8) for y in range(x+3, 8)]
    eligible = next((s for s in choices if legal(*s[:2]) and legal(*s[2:])), None)
    order = [int(i) for i in np.argsort(activity, kind="stable") if i not in (a, b)]
    uv = next(((u, v) for u in order for v in order if u != v and legal(u, v)), None)
    if eligible is None or uv is None:
        return (-1,) * 6
    return (*uv, *eligible)


def paired(data):
    error = ~data["passed"]
    require(not error[..., 0].any(), "intact reconstruction failed")
    f = error[..., 1:11]
    two = error[..., 11:]
    i, j = PAIRS.T
    flags = np.zeros_like(two, dtype=np.int8)
    flags[two & ~f[..., i] & ~f[..., j]] = 1
    flags[two & f[..., i] & f[..., j]] = -1
    reversal = ~two & (f[..., i] | f[..., j])
    controls = np.full((*flags.shape, 6), -1, dtype=int)
    cross = np.zeros_like(flags)
    additive = np.zeros_like(flags)
    for key in np.ndindex(flags.shape[:-1]):
        costs = np.zeros((10, 10), dtype=int)
        costs[i, j] = costs[j, i] = two[key]
        d = data["mse"][key][1:11] / data["clean"][key]
        proxy = ((d[:, None] + d[None, :] - 1) > 2).astype(int)
        for k, (a, b) in enumerate(PAIRS):
            s = slots(a, b, data["capacity"][key], data["activity"][key])
            controls[key][k] = s
            u, v = s[:2]
            if u < 0:
                continue
            for matrix, result in ((costs, cross), (proxy, additive)):
                result[key][k] = matrix[a,b] + matrix[u,v] - matrix[a,v] - matrix[u,b]
    return dict(category=flags, nonmonotone=reversal, controls=controls,
                crossing=cross, additive_crossing=additive)


def coefficient(length):
    if length is None:
        return 0.0
    ratio = (length - 1) * (9*length - 1)
    return (ratio - 1) / (7*ratio + 21)


def summarize(data):
    require(data["mse"].shape == (SOURCES, 3, 56) and not data["failed"].any(),
            "incomplete anchors")
    require(np.array_equal(data["passed"], data["mse"] <= 2*data["clean"][..., None]),
            "pass flags changed")
    for name, x in paired(data).items():
        require(np.array_equal(data[name], x), "recomputation failed")
    category = data["category"]
    eligible = data["controls"][..., 0] >= 0
    both = int(((category == 1).any(-1) & (category == -1).any(-1)).sum())
    enough, effect = [both >= 4], []
    groups = {}
    for name, sign in (("separate", 1), ("cluster", -1)):
        subset = category == sign
        n = int(subset.sum())
        by_source = subset.sum(axis=(1, 2))
        totals = (data["crossing"] * subset).sum(axis=(1, 2))
        predicted = (data["additive_crossing"] * subset).sum(axis=(1, 2))
        support = int((by_source > 0).sum())
        same_direction = int((sign*totals > 0).sum())
        delta = {str(k): 100 * coefficient(k) * int(totals.sum()) / n if n else None
                 for k in (None, 2, 8)}
        groups[name] = dict(n=n, eligible=int((eligible & subset).sum()),
                            sources=support, supporting_sources=same_direction,
                            counts=by_source.tolist(), raw_four_slot_difference=totals.tolist(),
                            additive_proxy=predicted.tolist(), clustered_minus_separated_pp=delta)
        enough.append(n >= 54 and support >= 4)
        effect.append(same_direction >= 4 and n > 0 and
                      min(sign*delta[k] for k in ("2", "8")) >= 2)
    return dict(decision=all(enough) and all(effect), frequency=all(enough),
                separated_effect=effect[0], clustered_effect=effect[1],
                cooccurrence=both, groups=groups, pairs=int(category.size),
                nonmonotone=int(data["nonmonotone"].sum()), not_swappable=int((~eligible).sum()))
