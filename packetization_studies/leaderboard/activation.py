"""Replay registered 020 decisions from complete development paths only."""
from hashlib import sha256
from math import erf

import numpy as np

from packetization_studies.offline.prefix_fit import features, ridge
from .data import CHANNELS, check, pick, read

SHAPES = ("AAAAA", "BBBBB", "AABBB", "BBAAA", "ABABA", "BABAB")


def first_max(scores):
    check(np.isfinite(scores).all(), "finite predictions")
    return (scores >= scores.max(-1, keepdims=True)-1e-12).argmax(-1)


def fit(f, labels):
    # The three windows belonging to a source are held out together.
    n, k, p = f.shape
    folds = np.repeat(1.-np.eye(n), k, axis=1)
    return ridge(f.reshape(n*k, p), labels.reshape(n*k, -1), folds, f)[0]


def activation(f, totals):
    d, c = totals[-2:]
    y = np.stack((c-d, totals[:-2].mean(0)-d), -1)/15
    est = fit(f, y)
    return first_max(np.concatenate([np.zeros_like(est[..., :1]), est], -1))


def opportunity(totals, schedule):
    d, c = totals[-2:]
    selected = schedule == 2
    outside = int(d[schedule == 0].sum()+c[schedule == 1].sum())
    shape = totals[:-2, selected]
    fixed = shape.sum(1)
    inside = int(shape.max(0).sum())
    extra = totals[:-2].max(0) > np.maximum(d, c)
    return dict(enabled=int(selected.sum()), outside=outside, added=int((selected & extra).sum()),
                best=outside+inside, worst=outside+int(shape.min(0).sum()),
                ceiling=inside-int(fixed.max()), substitutions=(outside+fixed).tolist(),
                actions_sha=sha256(schedule.astype("u1").tobytes()).hexdigest())


def other_rules(f, raw, clean, counts, z):
    """Whole-window choices in D, C0, six fixed sequences order."""
    gains = np.moveaxis((counts-counts[0])/15, 0, -1)
    estimate = fit(f, gains)
    yield "direct8", first_max(estimate)
    use = z == 2
    yield "J-direct", np.where(use, first_max(estimate[..., 2:])+2, z)
    for i, name in enumerate(SHAPES, 2):
        yield "J-"+name, np.where(use, i, z)
        group = np.array([0, 1, i])
        yield "direct3-"+name, group[first_max(estimate[..., group])]
    neg_mse = -raw.reshape(8, 25, 3, 3, 5).mean((2, 4))
    yield "mse8", first_max(fit(f, neg_mse.transpose(1, 2, 0)))
    ratio = (raw/clean[None]).reshape(8, 25, 3, 3, 5)
    def moments(x):
        y = x.mean(2).transpose(1, 2, 0, 3)
        return fit(f, y).reshape(y.shape)
    mu = np.maximum(0, moments(ratio))
    var = np.maximum(0, moments(ratio**2)-mu**2)
    normal = np.where(var > 0, (1+np.vectorize(erf)((2-mu)/np.sqrt(2*np.where(var > 0, var, 1))))/2,
                      mu <= 2)
    yield "ratio8", first_max(-mu.sum(3))
    yield "normal8", first_max(normal.sum(3))


def extend(root, v, clean, arms, ssim):
    x = read(root, "moments-697/controls.npz")
    support = read(root, "support-652/controls.npz")
    raw = x["mse"]
    c = CHANNELS.index("iid30")
    check(np.array_equal(x["samples"], v["samples"]) and
          all(np.array_equal(x[k], support[k]) for k in ("samples", "clean", "profiles"))
          and np.array_equal(np.broadcast_to(x["clean"][:, None], clean.shape), clean)
          and np.array_equal(x["events"] @ (2**np.arange(10, -1, -1)), v["events"][:, c]),
          "020 sample, channel or reference")
    check(x["methods"].tolist() == [*SHAPES, "D", "C0"] and raw.shape == (8, 25, 3, 15)
          and np.isfinite(raw).all() and (raw > 0).all()
          and np.array_equal(x["passed"], raw <= 2*clean)
          and np.array_equal(raw[-2], arms["element_random"])
          and np.array_equal(raw[-1], arms["global_energy"])
          and np.array_equal(x["known"], (arms["006/direct·C0"] <= 2*clean).sum((1, 2))),
          "020 paired anchors")
    check(x["ssim"].shape == (25, 6, 3, 15) and np.isfinite(x["ssim"]).all(), "020 SSIM")
    counts = x["passed"].reshape(8, 25, 3, 3, 5).sum((2, 4))
    f = features(support)[0]
    z = activation(f, counts)
    bound = opportunity(counts, z)
    check(bound["actions_sha"] == "e493c8bdea298eeaa94fbbb36083d47a5afbb8edb0f570d45f383fcec0d81e1c"
          and bound["best"] == 590 and bound["ceiling"] == 1, "020 activation bound")
    for i, name in enumerate(SHAPES):
        arms["020/"+name] = raw[i]
        ssim["020/"+name] = x["ssim"][:, i]
    order = [6, 7, *range(6)]
    for rule, choice in other_rules(f, raw[order], clean, counts[order], z):
        arms["020/"+rule] = pick(raw[order], choice)
        # 650 did not record C0 SSIM. No imputation or partial average.
        if not (choice == 1).any():
            available = np.stack([ssim["element_random"], *(ssim["020/"+k] for k in SHAPES)])
            ssim["020/"+rule] = pick(available, np.maximum(0, choice-1))
    return bound
