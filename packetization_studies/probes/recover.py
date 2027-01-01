"""010 B. Fixed layouts and joint three-repeat ceilings for deployment."""
import hashlib

import numpy as np
import torch

from packetization.configs import root
from packetization.metrics.quality import mse
from packetization.network import derive_seed
from packetization.strategies import validate
from packetization.strategies.baselines import qlds
from packetization_studies.audit import require
from packetization_studies.offline import aligned, load_controls, paired
from packetization_studies.offline.prefix import verify
from packetization_studies.offline.prefix_fit import choices, RULES, features, ridge
from . import spec, decode, clean_error
from .coupling import CHANNELS
from .devmap import inputs, check_traces
from .fixed import shape, channel_values
from .focal import CORE
from .lifeline import MV, variants
from .lifecases import contrast

SOURCES = 25
ARMS = ("B", "R", "P", "C", "G", "Q", "U", "H")


def manual(s, b, arm):
    n = shape(s)
    other = np.delete(np.arange(10), b)
    values = np.full((224, n), -1, np.int32)
    if arm == "H":
        slots = np.sort(np.array(CORE))[:, None]*n+np.arange(n)
        ix = np.random.default_rng(derive_seed("idea010-H", s.seed)).permutation(slots.ravel())
        values.flat[ix[:11*n]] = b
        values.flat[ix[11*n:]] = np.repeat(other, np.diff(np.arange(10)*11*n//9))
    else:
        require(arm in ("C", "U"), "invalid control")
        values[list(CORE)] = b
        if arm == "U":
            for c in MV:
                order = np.random.default_rng(derive_seed("idea010-U", s.seed, c)).permutation(n)
                values[c, order] = np.repeat(np.arange(10), np.diff(np.arange(11)*n//10))
    spare = np.random.default_rng(derive_seed("idea010-fill", s.seed)).permutation(
        np.flatnonzero(values < 0))
    free = s.sizes-np.bincount(values[values >= 0], minlength=10)
    values.flat[spare] = np.repeat(np.arange(10), free)
    return validate(s, values.ravel())


def policies(s):
    n = shape(s)
    b, brp, quotas = variants(s)
    other = np.delete(np.arange(10), b)
    y, x = np.indices(s.planes[0][1:])
    orders = (np.argsort((x % 3 + 3*(y % 3)).ravel(), kind="stable"), qlds(*x.shape))
    same = []
    for scan in orders:
        raw = brp[0].copy().reshape(224, n)
        for c, count in zip(MV, quotas):
            z = scan[raw[c, scan] != b]
            raw[c, z] = np.repeat(other, count[other])
        valid = validate(s, raw.ravel())
        require(np.array_equal(valid == b, brp[0] == b), "changed main")
        same.append(valid)
    return b, np.stack([*brp, manual(s, b, "C"), *same,
                        manual(s, b, "U"), manual(s, b, "H")])


def play(codec, frames, events, original):
    refs = {}
    result = np.empty((len(ARMS), 3, 15))
    rows = []
    for j, frame in enumerate(frames):
        if j % 5 == 0:
            refs.clear()
        s = spec(frame, j+1)
        b, ids = policies(s)
        hashes = [hashlib.sha256(a.astype("<i4").tobytes()).hexdigest() for a in ids]
        if j % 5 == 0:
            require(np.array_equal(hashes[:3], original[j//5]), "changed layout")
        z = channel_values(frame.planes)[0].ravel()
        stats = [[np.bincount(a, weights=w, minlength=10) for w in (z != 0, z*z)] for a in ids]
        rows.append(dict(layout_sha=hashes, main=b, snapshots=stats))
        maps = torch.as_tensor(ids, device=frame.original.device)
        ref = codec.initial if not j else frames[j-1].clean
        for r, state in enumerate(events[:, j]):
            keep = torch.as_tensor(state[:10], device=ref.device)
            for a in range(len(ARMS)):
                y = decode(codec, frame, keep[maps[a]], state[-1], refs.get((a, r), ref))
                refs[a, r] = y
                result[a, r, j] = float(mse(frame.original, y))
    require(np.isfinite(result).all(), "nonfinite play")
    return dict(mse=result, **{k: np.stack([v[k] for v in rows]) for k in rows[0]})


def verify_controls(counts, masks):
    # 667 stored [pooled, C0, C1]. Both physical directions enter 010, pooled does not.
    require(counts.shape == (8, 2, 25) and masks.shape == (8, 25, 3) and
            hashlib.sha256(counts.astype("<i8").tobytes()).hexdigest() ==
            "24e7615c0a792a6a686f66bb14c08c7987fbe62dcd4e355705e560edd15a80a2" and
            hashlib.sha256(masks.astype("u1").tobytes()).hexdigest() ==
            "197f08577adc9c4a5d5eaeb61c8e69af72d944cd7d0612e57966fe1943fbfc9f",
            "changed 667 outcomes or actions")


def fit_prefix(x, i, summary):
    names = list(x["methods"])
    y = x["passed"][:, :, i].reshape(len(names), 25, 3, 3, 5)
    d = y[names.index("element_random")].sum((1, 3))
    c = y[[names.index("global_energy"), names.index("global_energy_rev")]].sum((2, 4))
    masks = choices(summary, d, c, .3)[:len(RULES)]
    counts = (d + masks[:, None]*(c-d)[None]).sum(-1)
    verify_controls(counts, masks)
    return counts, masks


def measure(source):
    base, _ = inputs(source)
    combined, support = paired(root())
    verify(base, combined, support)
    old, original = load_controls(root(), "lifeline-669")
    new, paired_arms = load_controls(root(), "lifecases-671")
    aligned(old, new)
    require(old["inputs"] == base.info["sources"] and old["model_sha"] == source.codec.model_sha
            and contrast(original, paired_arms, {k[7:]: v for k, v in paired_arms.items()
                                                 if k.startswith("triple_")})["decision"],
            "no matching controls")
    i = CHANNELS.index("iid30")
    summary = features(support)
    counts, selectors = fit_prefix(combined, i, summary)
    rows = []
    for j in range(SOURCES):
        frames, sha = source.get(j)
        clean = np.array([clean_error(f) for f in frames])
        events = check_traces(base, j, sha, ("iid30",), clean)[0]
        require(np.array_equal(events, combined["events"][j, i]) and
                np.array_equal(original["clean"][j], clean[np.arange(15).reshape(3, 5)[:, :2]]),
                "changed event or frame")
        rows.append(play(source.codec, frames, events, original["layout_sha"][j]))
        print("OBSERVED", j, flush=True)
    x = {k: np.stack([v[k] for v in rows]) for k in rows[0]}
    mse_values = np.concatenate((x.pop("mse").swapaxes(0, 1), combined["mse"][:, :, i]))
    return dict(**x, mse=mse_values, clean=combined["clean"],
                passed=mse_values <= 2*combined["clean"][None, :, None, :],
                controls=counts, selectors=selectors, events=combined["events"][:, i],
                features=summary[0], methods=np.array([*ARMS, *combined["methods"]]))


def select(values, actions, f):
    data = values[actions]
    target = (data[1:]-data[0]).reshape(len(actions)-1, -1).T
    weights = (1-np.eye(25)).repeat(3, axis=1)
    pred, params = ridge(f.reshape(75, 4), target, weights, f)
    m = np.concatenate((np.zeros_like(pred[..., :1]), pred), axis=2).argmax(2)
    return np.array(actions)[m], dict(**{k: v.tolist() for k, v in params.items()},
                                      choice=m.tolist(), predictions=pred.tolist())


def assess(y, mse_values, names, inputs, controls):
    d, c = names.index("element_random"), names.index("C")
    win = y.reshape(len(y), 25, 3, 3, 5).sum((2, 4))
    fixed = win.sum(-1)
    pool = {name: value for name, value in zip(names, fixed)}
    for key, arms in zip(RULES, controls):
        for i, vals in enumerate(arms):
            pool[key+"-C"+str(i)] = vals
    upper = win[[d, c, 0]].max(0)
    ceiling = int(upper.sum())
    result = dict(decision=False, oracle=ceiling, upper=upper.tolist(),
                  measured=8*1125, sets=win[:8].sum((1, 2)).tolist(),
                  fixed={k: int(v.sum()) for k, v in pool.items()})
    best = max(result["fixed"].values())
    result["known_best"] = best
    if ceiling-best < 57:
        return result
    labels = win/15
    err = -mse_values.reshape(len(y), 25, 3, 3, 5).mean((2, 4))
    fits = {}
    choices_main = None
    for key, target in (("hit", labels), ("mse", err)):
        for item in ("B", "R", "P", "G", "Q", "U", "H", "binary"):
            actions = [d, c] if item == "binary" else [d, c, names.index(item)]
            name = key+"-"+item
            choice, fits[name] = select(target, actions, inputs)
            total = win[choice, np.arange(25)[:, None], np.arange(3)].sum(-1)
            if name == "hit-B":
                choices_main = choice
                candidate = total
            else:
                pool[name] = total
    source_count = int((choices_main == 0).any(1).sum())
    other = np.stack(list(pool.values()))
    top = int(other.sum(1).max())
    checks = dict(ceiling=ceiling-top >= 57, coverage=source_count >= 5,
                  improvements=int(candidate.sum())-top >= 23)
    sample = np.random.default_rng(314159).integers(0, 25, size=(10000, 25))
    boot = candidate[sample].sum(1)-other[:, sample].sum(-1).max(0)
    result.update(decision=all(checks.values()), checks=checks, source_count=source_count,
                  main=candidate.tolist(), fits=fits, top=top,
                  opponents={k: row.tolist() for k, row in pool.items()},
                  ci=np.percentile(boot*(100/1125), [2.5, 97.5]).tolist())
    return result


def summarize(x):
    names = x["methods"].tolist()
    y = x["passed"]
    require(tuple(names[:8]) == ARMS and y.shape == (34, 25, 3, 15) and
            np.array_equal(y, x["mse"] <= 2*x["clean"][None, :, None, :]), "invalid replay")
    return assess(y, x["mse"], names, x["features"], x["controls"])
