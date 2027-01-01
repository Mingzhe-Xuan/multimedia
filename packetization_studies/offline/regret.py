"""016 B0: unique held-out sequences and a conservative remaining-suffix bound."""
import hashlib

import numpy as np

from packetization_studies.audit import require
from packetization_studies.probes.variance import ARMS, summarize
from . import aligned, load_controls
from .prefix_fit import ridge

EPS = 1e-12
D, M, R, C, U = range(5)


def fitted(x, y):
    require(x.shape == (25, 15, 6) and y.shape == (25, 3, 3, 2, 5, 2), "wrong design")
    means = y.mean(2)
    expected = .2*means[:, :, 0]+.8*means[:, :, 1]
    target = np.column_stack((means.reshape(75, 20), expected.reshape(75, 10)))
    weight = (1-np.eye(25)).repeat(3, axis=1)
    p, params = ridge(x[:, ::5].reshape(75, 6), target, weight, x)
    clipped = np.clip(p, 0, 1)
    return (clipped[..., :20].reshape(25, 15, 2, 5, 2),
            clipped[..., 20:].reshape(25, 15, 5, 2), params)


def first(cost, choices):
    return np.array(choices)[(cost <= cost.min(-1, keepdims=True)+EPS).argmax(-1)]


def decide(p, direct):
    # The fifth frame of every reset window has no dependent frame.
    now = p[..., 0]
    value = p.mean(-1)
    value[:, 4::5] = now[:, 4::5]
    expected = direct.mean(-1)
    expected[:, 4::5] = direct[:, 4::5, :, 0]

    def treat(scores, choices, *, mean=False, gate=True):
        eligible = scores[..., choices].copy()
        if len(choices) == 3 and gate:
            valid = ((eligible[..., 1, 2]-eligible[..., 1, 0] > EPS) &
                     (eligible[..., 0, 2]-eligible[..., 0, 1] > EPS))
            eligible[..., 2] = np.where(valid[..., None], eligible[..., 2], -np.inf)
        regret = (eligible.max(-1, keepdims=True)-eligible)*np.array([.2, .8])[:, None]
        return first(regret.sum(-2) if mean else regret.max(-2), choices)

    tri = [D, C, R]
    original = [D, C, U]
    main = treat(value, tri)
    four = tri+[M]
    return dict(main=main, binary=treat(value, [D, C]), window=main[:, ::5].repeat(5, axis=1),
                weighted=treat(value, tri, mean=True), direct=first(-expected[..., tri], tri),
                four=first(-expected[..., four], four), original=first(-expected[..., original], original),
                now=treat(now, tri), u_gate=treat(value, original),
                ungated=treat(value, tri, gate=False))


def compare(a, b):
    neq = a.reshape(25, 3, 5) != b.reshape(25, 3, 5)
    tau = np.where(neq.any(-1), neq.argmax(-1)+1, 6)
    count = 3*int((6-tau).sum())
    require(count == 3*int(np.maximum.accumulate(neq, axis=-1).sum()), "incorrect suffix length")
    return dict(ceiling=count, different=int(neq.sum()), windows=int((tau < 6).sum()),
                first=tau.tolist())


REGISTERED = ("binary", "window", "weighted", "direct", "four", "original", "now")
ABLATIONS = ("u_gate", "ungated")


def inspect(choices):
    main = choices["main"]
    compare_to = {k: compare(main, v) for k, v in choices.items() if k != "main"}
    data = main.reshape(25, 3, 5)
    steps = (data[..., 1:] != data[..., :-1])
    n = int((main == R).any(1).sum())
    m = int(steps.any((1, 2)).sum())
    require(set(compare_to) == set(REGISTERED + ABLATIONS), "incomplete B0")
    smallest = min(compare_to[name]["ceiling"] for name in REGISTERED)
    trans = np.zeros((5, 5), int)
    np.add.at(trans, (data[..., :-1][steps], data[..., 1:][steps]), 1)
    checks = dict(coverage=n >= 5, switching=m >= 5, sufficient=smallest >= 57)
    return dict(decision=all(checks.values()), checks=checks, n_r=n, n_switch=m,
                minimum=smallest, expanded_minimum=min(r["ceiling"] for r in compare_to.values()),
                registered=REGISTERED, ablations=ABLATIONS,
                transitions=trans.tolist(), summaries=compare_to,
                multiple=int((steps.sum(2) > 1).sum()),
                counts={k: np.bincount(v.ravel(), minlength=5).tolist() for k, v in choices.items()})


def run(root):
    meta, x = load_controls(root, "variance-680")
    other, s = load_controls(root, "support-652")
    aligned(meta, other)
    clean = s["clean"][:, np.arange(15).reshape(3, 5)[:, :2]]
    require(np.array_equal(x["clean"], clean) and np.array_equal(x["profiles"], s["profiles"])
            and tuple(x["methods"]) == ARMS and summarize(x)["decision"], "stopped at A")
    p, direct, params = fitted(x["features"], x["passed"])
    strategies = decide(p, direct)
    locked = {**params, **strategies}
    hashes = {k: hashlib.sha256(v.astype("<f8" if k in params else "u1").tobytes()).hexdigest()
              for k, v in locked.items()}
    return dict(**inspect(strategies), methods=ARMS, hashes=hashes,
                coefficients={k: v.tolist() for k, v in params.items()},
                decisions={k: v.tolist() for k, v in strategies.items()})
