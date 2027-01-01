"""009 C1. Assess causal selectors using the pinned complete playback."""
import numpy as np

from packetization.strategies.baselines import NAMES
from packetization_studies.audit import DEV, digest, load, require
from packetization_studies.probes.devmap import ARCHIVE
from packetization_studies.probes.focal import pattern
from packetization_studies.probes.sequence import ARMS, D, PATTERNS, contrasts
from . import aligned, load_controls
from .prefix_fit import features, ridge

ACTIONS = {"adaptive": [[6, 7], [0, 1]], "far": [[6, 7], [2, 3]],
           "near": [[4, 5], [0, 1]], "binary": [[0, 1]],
           "distortion": [[6, 7], [0, 1]], "prefix": [[0, 1]]}


def align(root):
    folder = root / "reports" / "vid-main-636"
    require(digest(folder / "audit.tar.gz") == ARCHIVE, "changed primary")
    public = load(folder)
    meta, b = load_controls(root, "sequence-670")
    for key in ("model_sha", "environment_sha", "code_sha", "design", "upstream", "protocol"):
        require(public.info[key] == meta[key], "unpaired "+key)
    require(public.info["sources"] == meta["inputs"], "changed sources")
    sm, s = load_controls(root, "support-652")
    fm, a = load_controls(root, "focal-668")
    aligned(sm, meta)
    aligned(fm, meta)
    ix = public.design["channels"].index("EP6")
    ev = (b["events"].astype(np.int64) << np.arange(10, -1, -1)).sum(-1)
    require(np.array_equal(ev, public.events[:, ix]) and
            np.array_equal(b["mse"][8:], public.mse[:, :, ix]) and
            np.array_equal(b["clean"], s["clean"]) and tuple(b["patterns"]) == PATTERNS and
            tuple(b["methods"]) == ARMS+tuple(NAMES) and
            np.array_equal(b["table"], a["table"]) and
            contrasts(b["passed"])["decision"], "wrong replay")
    pairs = np.arange(15).reshape(3, 5)[:, :2]
    require(np.array_equal(b["events"][:, :, pairs].swapaxes(1, 2), a["packets"]) and
            np.array_equal(b["seed"][:, pairs], a["seed"]) and
            np.array_equal(b["clean"][:, pairs], a["clean"]), "wrong anchor")
    return b, s, a


def fit(x, play, name):
    pairs = np.array(ACTIONS[name])
    y = play.reshape(len(play), 25, 3, 3, 5).mean((2, 4))
    base = y[D]
    target = (base[None] if name == "prefix" else y[pairs].mean(1)-base)
    w = (1-np.eye(25)).repeat(3, axis=1)
    raw, params = ridge(x.reshape(75, 4), target.reshape(len(pairs), -1).T, w, x)
    if name == "prefix":
        choose = (raw[..., 0].clip(0, 1) < .3958577125).astype(int)
    else:
        choose = np.concatenate([np.zeros_like(raw[..., :1]), raw], -1).argmax(2)
    deployed = np.r_[D, pairs[:, 0]][choose]
    mirror = np.r_[D, pairs[:, 1]][choose]
    return deployed, mirror, dict(choices=deployed.tolist(), raw=raw.tolist(),
                                  **{k: v.tolist() for k, v in params.items()})


def select(panel, actions):
    require(actions.shape == (25, 3), "one act per window")
    data = panel.reshape(len(panel), 25, 3, 3, 5).swapaxes(2, 3)
    return data[actions, np.arange(25)[:, None], np.arange(3)[None]].swapaxes(1, 2).reshape(25, 3, 15)


def compare(panel, methods, chosen):
    c = panel[chosen]
    scores = panel.sum((1, 2, 3))
    index = np.arange(len(scores)) != chosen
    best = int(np.flatnonzero(index)[scores[index].argmax()])
    delta = c.astype(int)-panel[best]
    totals = panel.sum((2, 3))
    loo = scores[:, None]-totals
    return dict(best=methods[best], hits=int(scores[chosen]), ref=int(scores[best]),
                net=int(delta.sum()), wins=int((delta > 0).sum()), losses=int((delta < 0).sum()),
                margin=float(100*delta.mean()), repeat=delta.sum((0, 2)).tolist(),
                phase=delta.reshape(-1, 5).sum(0).tolist(), source=delta.sum((1, 2)).tolist(),
                omit=(loo[chosen]-loo[index].max(0)).tolist(), scores=dict(zip(methods, scores.tolist())))


def observations(y, a, b):
    severe, mild, _ = pattern(a["passed"])
    flip = severe[..., 0] & mild[..., 1]
    ev = b["events"]
    groups = {}

    def diagnostic(label, key):
        subset = np.broadcast_to(key, y.shape[1:])
        rows = {}
        for value in np.unique(subset):
            data = y[:, subset == value].sum(1)
            rows[str(value)] = [int((subset == value).sum()), data.tolist()]
        groups[label] = rows

    diagnostic("flip", np.repeat(flip, 5, axis=1)[:, None])
    diagnostic("lost", (~ev[..., :10]).sum(-1))
    diagnostic("patch", ev[..., -1])
    diagnostic("window", np.arange(15)//5)
    diagnostic("phase", np.arange(15) % 5)
    return groups


def assess(b, s, a):
    x = features(s)[0]
    passed = b["passed"]
    fits, results, mirrors = {}, [], []
    for name in ACTIONS:
        target = -b["mse"] if name == "distortion" else passed
        chosen, reflected, fits[name] = fit(x, target, name)
        results.append(select(passed, chosen))
        mirrors.append(select(passed, reflected))
    names = list(b["methods"].tolist())+list(fits)
    y = np.concatenate((passed, results), axis=0)
    main = len(passed)
    stat = compare(y, names, main)
    d = np.array(fits["adaptive"]["choices"])
    counts = [int((d == i).sum()) for i in [D, 6, 0]]
    sources = [int((d == i).any(1).sum()) for i in [D, 6, 0]]
    checks = dict(coverage=min(counts[1:]) >= 4, sources=min(sources[1:]) >= 2,
                  superior=stat["net"] > 0)
    members = np.array([int(sid.split("-")[1].split(".")[0]) not in (0, 1, 5, 6, 10)
                        for sid in DEV])
    require(members.sum() == 20, "calibration sources")
    sub = y[:, members]
    return dict(decision=all(checks.values()), checks=checks, counts=counts, sources=sources,
                native=stat, rest=compare(sub, names, main), fits=fits,
                mirror=dict(zip(fits, np.stack(mirrors).sum((1, 2, 3)).tolist())),
                by_group=observations(y, a, b), order=names)


def run(root):
    return assess(*align(root))
