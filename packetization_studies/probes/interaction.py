"""idea_001: signed motion-channel contrasts with disjoint calibration sources."""
import hashlib
from itertools import combinations

import numpy as np
import torch

from packetization.metrics.quality import mse
from packetization.network import derive_seed
from packetization_studies.audit import require
from . import clean_error, decode, mask_on


SOURCES, CAL = 25, 10
TIMES = (1, 6, 11)
LOSS = (20, 30)
PAIRS = np.array(list(combinations(range(12), 2)))


def intervention(frame, channels, number, t, rate):
    _, h, w = frame.geometry[0]
    seed = derive_seed(17001, number, t, rate)
    gen = np.random.default_rng(seed)
    phase = int(gen.integers(10))
    y, x = np.indices((h, w))
    colors = (x + 3*y) % 10
    sites = [np.flatnonzero(colors == r) for r in (phase, (phase + 5) % 10)]
    n = min(map(len, sites))
    require(n > 0, "empty intervention group")
    blocks = (np.array(channels)[:, None, None] * (h*w)
              + np.array([a[:n] for a in sites])[None])
    keep = gen.random(sum(a.size for a in frame.planes)) >= rate/100
    keep[blocks] = True
    values = frame.planes[0].reshape(-1)[blocks].astype(np.float64)
    return keep, blocks, values, phase, seed


def covariance(v):
    a = v.reshape(12, -1)
    active = a != 0
    zeroed = a - a.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(zeroed, axis=1, keepdims=True)
    unit = np.divide(zeroed, norms, out=np.zeros_like(a), where=norms > 0)
    return (active[PAIRS[:, 0]] & active[PAIRS[:, 1]]).mean(1), (unit @ unit.T)[tuple(PAIRS.T)]


def observe(codec, frame, reference, channels, number, t, rate):
    keep, blocks, values, phase, seed = intervention(frame, channels, number, t, rate)
    mask = torch.tensor(keep, device=frame.original.device)
    index = mask_on(frame, blocks)
    errors = []

    def predict(*erase):
        delivered = mask.clone()
        for i, a in erase:
            delivered[index[i, a]] = False
        out = decode(codec, frame, delivered, True, reference)
        errors.append(mse(frame.original, out))
        return out

    base = predict().float()
    singles = torch.stack([(predict((i, a)).float() - base).reshape(-1)
                           for i in range(12) for a in range(2)])
    gram = ((singles @ singles.T) / singles.shape[1]).cpu().numpy()
    del singles
    for i, j in PAIRS:
        for a in range(2):
            for b in range(2):
                predict((i, a), (j, b))
    freq, corr = covariance(values)
    key = hashlib.sha256(keep.tobytes() + blocks.astype("<i8").tobytes()).hexdigest()
    return dict(seed=np.uint64(seed), identifier=key, phase=phase, n=blocks.shape[-1],
                clean=clean_error(frame), mse=torch.stack(errors).cpu().numpy().astype(float),
                gram=gram.astype(float), nz=(values != 0).sum(-1), activation=freq, correlation=corr)


def top_channels(activity):
    require(activity.shape == (CAL, len(TIMES), 128), "wrong calibration dimensions")
    return np.sort(np.argsort(-activity.mean(axis=(0, 1)), kind="stable")[:12])


def measure(source):
    activity = np.empty((CAL, len(TIMES), 128))
    for i in range(CAL):
        frames, _ = source.get(i)
        for j, t in enumerate(TIMES):
            activity[i, j] = (frames[t-1].planes[0] != 0).mean(axis=(1, 2))
    channels = top_channels(activity)
    rows = []
    for i in range(SOURCES):
        frames, _ = source.get(i)
        number = int(source.items[i][0].stem.split("-")[-1])
        for t in TIMES:
            ref = source.codec.initial if t == 1 else frames[t-2].clean
            for p in LOSS:
                rows.append(observe(source.codec, frames[t-1], ref, channels, number, t, p))
        print("OBSERVED", number, len(rows), flush=True)
    shape = (SOURCES, len(TIMES), len(LOSS))
    result = {k: np.asarray([r[k] for r in rows]).reshape(*shape, *np.shape(v))
              for k, v in rows[0].items()}
    result.update(activity=activity, channels_selected=channels, pairs=channels[PAIRS],
                  frames=np.array(TIMES), rates=np.array(LOSS))
    result["passed"] = result["mse"] <= 2*result["clean"][..., None]
    result["failed"] = np.zeros_like(result["passed"])
    result.update(contrasts(result))
    return result


def contrast(matrix):
    return (matrix[..., 0, 0] + matrix[..., 1, 1]
            - matrix[..., 0, 1] - matrix[..., 1, 0]) * .5


def contrasts(a):
    clean, gram = a["clean"], a["gram"]
    d = a["mse"] / clean[..., None]
    shape = d.shape[:-1]
    require(d.shape[-1] == 289 and (clean > 0).all() and np.isfinite(d).all(),
            "wrong intervention table")
    base = d[..., 0, None, None, None]
    single = d[..., 1:25].reshape(*shape, 12, 2)
    double = d[..., 25:].reshape(*shape, 66, 2, 2)
    i, j = PAIRS.T
    first, second = single[..., i, :, None], single[..., j, None, :]
    interaction = double - first - second + base
    avg = .5*(interaction[..., 0, 0] + interaction[..., 1, 1])
    scale = (abs(first-base).sum(-2)[..., 0] + abs(second-base).sum(-1)[..., 0]) * .5
    linear = 2 * gram.reshape(*shape, 12, 2, 12, 2)[..., i, :, j, :]
    # Nonconsecutive advanced indices move the pair axis to the front.
    linear = np.moveaxis(linear, 0, -3) / clean[..., None, None, None]
    require(np.allclose(contrast(interaction), contrast(double), rtol=1e-9, atol=1e-10),
            "main effects failed to cancel")
    positive = (first <= 2) & (second <= 2) & (double > 2)
    rescue = double < np.maximum(first, second)
    return dict(I=interaction, J=contrast(double), J_linear=contrast(linear), U=scale,
                single_product=abs(first-base).mean((-2, -1)) * abs(second-base).mean((-2, -1)),
                aligned_I=avg, aligned_linear=np.diagonal(linear, axis1=-2, axis2=-1).mean(-1),
                both_cross=np.diagonal(positive, axis1=-2, axis2=-1).sum(-1),
                improves_worst=np.diagonal(rescue, axis1=-2, axis2=-1).sum(-1),
                threshold=contrast((double > 2).astype(float)),
                all_double_ok=(double <= 2).all((-2, -1)))


def summarize(a):
    require(a["mse"].shape == (SOURCES, 3, 2, 289) and not a["failed"].any(),
            "incomplete observations")
    require(np.array_equal(top_channels(a["activity"]), a["channels_selected"]),
            "channel selection changed")
    for name, x in contrasts(a).items():
        require(np.allclose(x, a[name]), "recomputation failed")
    trained = a["J"][:CAL].mean((0, 1, 2))
    val = a["J"][CAL:].mean((0, 1, 2))
    groups, checks, ctrls = {}, {}, {}
    for label, sign in (("positive", 1), ("negative", -1)):
        ids = np.argsort(-sign*trained, kind="stable")[:6]
        groups[label] = dict(selected=a["pairs"][ids].tolist())
        cur = groups[label]
        u = a["U"][CAL:, ..., ids].sum()
        j = a["J"][CAL:, ..., ids]
        cur.update(fit=float(trained[ids].mean()), verification=float(j.mean()),
                   by_rate=j.mean((0, 1, 3)).tolist(), by_source=j.mean((1, 2, 3)).tolist(),
                   relative=float(sign*j.sum()/u) if u > 0 else None)
        for name in ("aligned_I", "aligned_linear", "J_linear", "threshold", "U"):
            cur[name] = float(a[name][CAL:, ..., ids].mean())
        for name in ("both_cross", "improves_worst", "all_double_ok"):
            cur[name] = int(a[name][CAL:, ..., ids].sum())
        checks[label + "_sign"] = bool(sign*cur["fit"] > 0 and
                                      np.all(sign*np.array(cur["by_rate"]) > 0))
        checks[label + "_magnitude"] = bool(u > 0 and cur["relative"] >= .05)
    pos, neg = groups["positive"], groups["negative"]
    gap = np.array(pos["by_source"]) - neg["by_source"]
    checks.update(aligned_negative=neg["aligned_I"] < 0, direction=int((gap > 0).sum()) >= 10)
    for key in ("J", "J_linear", "single_product", "activation", "correlation"):
        x = a[key][:CAL].mean((0, 1, 2))
        # Average ranks include ties in sparse co-activations.
        def ranks(b):
            c = b[:, None] - b[None, :]
            return (c > 0).sum(1) + .5*(c == 0).sum(1)
        ra, rb = ranks(x), ranks(val)
        ctrls[key] = dict(spearman=float(np.corrcoef(ra, rb)[0, 1])
                          if ra.std() and rb.std() else None,
                          sign_matches=int((np.sign(x) == np.sign(val)).sum()),
                          calibration=x.tolist())
    return dict(decision=all(checks.values()), checks=checks, groups=groups, controls=ctrls,
                positive_sources=int((gap > 0).sum()), heldout_dev_J=val.tolist(),
                backgrounds=int(a["clean"].size), evaluations=int(a["mse"].size))
