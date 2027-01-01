"""016 B1: replay locked development actions with their actual decoded prefixes."""
import hashlib
import json

import numpy as np
import torch

from packetization.configs import root
from packetization.metrics.quality import Quality, mse
from packetization.strategies.baselines import NAMES
from packetization_studies.audit import digest, require
from packetization_studies.leaderboard.data import audit, pick
from packetization_studies.offline import aligned, load_controls, regret
from packetization_studies.offline.prefix_fit import RULES, choices, features, ridge
from . import clean_error, decode, spec
from .devmap import inputs, check_traces
from .fixed import channel_values, header, layout, mirror
from .coupling import packet_stats
from .variance import ARMS, grids, inputs_for_frame

SOURCES = 25
LOCK = "bda08f19c14f04869c36e85041cca1864bffa02bea2d4aa1552605991fa462e1"
FIXED = (*ARMS, "global_energy", "global_energy_rev")
TRIALS = ("main", *regret.REGISTERED, *regret.ABLATIONS)
BASE = (*NAMES, "idea_901")


def frozen():
    old = root() / "jobs" / "offline-regret-691.json"
    require(digest(old) == LOCK, "changed 691")
    prior = json.loads(old.read_bytes())
    current = regret.run(root())
    for name in ("hashes", "decisions", "summaries", "counts", "transitions"):
        require(current[name] == prior[name], "changed 691 outcomes: " + name)
    require(current["decision"] and current["minimum"] == 276 and current["expanded_minimum"] == 0,
            "invalid B0 comparison")
    acts = np.array([prior["decisions"][k] for k in TRIALS], dtype=int)
    require(acts.shape == (10, 25, 15) and acts.min() >= 0 and acts.max() < len(ARMS), "actions")
    return np.concatenate((acts, np.broadcast_to(np.arange(len(FIXED))[:, None, None],
                                                (len(FIXED), 25, 15))))


def paths(actions):
    """A prefix key includes all earlier actions in this window, even after a reconvergence."""
    for j in range(actions.shape[1]):
        yield [tuple(row) for row in actions[:, j-j%5:j+1]]


def maps_for(s, frame):
    b, common = grids(s)
    z, nz, energy = channel_values(frame.planes)
    h = header(nz, energy, "global_energy")
    c = layout(s, "global_energy", h)
    maps = np.vstack((common, c, mirror(s, c, 1, 1)))
    hashes = np.array([hashlib.sha256(ids.astype("<i4").tobytes()).hexdigest() for ids in maps])
    require(len(h) <= 16 and maps.shape == (7, s.units), "wire control")
    entropy = np.zeros((7, 10))
    split = 128*z.shape[1]
    for block in (slice(0, split), slice(split, None)):
        data = z.ravel()[block]
        levels, inverse = np.unique(data, return_inverse=True)
        for i, ids in enumerate(maps):
            entropy[i] += packet_stats(data, ids[block], inverse, len(levels))[:, -1]
    return b, maps, hashes, entropy, h.hex()


def play(codec, quality, frames, events, actions, prior):
    raw = np.zeros((len(actions), 3, 15, 3))
    received = np.zeros((3, 15), int)
    cache = {}
    info = []
    for j, (f, keys) in enumerate(zip(frames, paths(actions))):
        require(np.array_equal(inputs_for_frame(f), prior["features"][j]), "inputs")
        s = spec(f, j+1, "iid20")
        b, maps, hashes, bits, h = maps_for(s, f)
        if j % 5 == 0:
            require(np.array_equal(prior["layout_sha"][j//5], hashes[:5])
                    and np.array_equal(prior["events"][j//5], events[:, j]), "anchor")
        info.append(dict(main=b, layout_sha=hashes, information=bits, selector=h,
                         nodes=len(set(keys)), seed=np.uint64(s.seed)))
        start = codec.initial if j == 0 else frames[j-1].clean
        ids = torch.as_tensor(maps, device=start.device)
        updated = {}
        for r, mask in enumerate(events[:, j]):
            keep = torch.as_tensor(mask[:10], device=start.device)[ids]
            received[r, j] = (f.encoded.code*keep[2] != f.encoded.code*keep[4]).sum().item()
            scores = {}
            for a, key in enumerate(keys):
                if key not in scores:
                    prev = start if j % 5 == 0 else cache[r, key[:-1]]
                    out = decode(codec, f, keep[key[-1]], mask[-1], prev)
                    updated[r, key] = out
                    v = quality.ssim(f.original.float()[None], out.float()[None], data_range=1.)
                    scores[key] = (float(mse(f.original, out)), float(v),
                                   float((out.double()-f.clean.double()).square().mean()))
                raw[a, r, j] = scores[key]
        cache = updated
    order = list(TRIALS+FIXED)
    same = np.logical_and.accumulate((received == 0).reshape(3, 3, 5), -1).reshape(3, 15)
    require(np.array_equal(raw[order.index("R")][same], raw[order.index("U")][same]),
            "U diverged before changed observations")
    return dict(raw=raw, received=received, events=events,
                **{k: np.stack([entry[k] for entry in info]) for k in info[0]})


def window_controls(err, clean, vectors, summary):
    wins = (err <= 2*clean[None, :, None]).reshape(len(err), 25, 3, 3, 5).sum((2, 4))
    names = list(TRIALS+FIXED+BASE)
    get = names.index
    masks = choices(summary, wins[get("element_random")],
                    wins[[get("global_energy"), get("global_energy_rev")]], .2)[:len(RULES)]
    picks, weights = [], {}
    for rule, rows in zip(RULES, masks):
        for h, key in enumerate(("global_energy", "global_energy_rev")):
            names.append(f"006/{rule}·C{h}")
            picks.append(np.where(rows, get(key), get("element_random")))
    w = (1-np.eye(25)).repeat(3, 1)
    for third in ("R", "U"):
        indices = np.array([get("D"), get("C"), get(third)])
        target = wins[indices].reshape(3, 75).T/15
        pred, params = ridge(vectors.reshape(75, 6), target, w, vectors)
        names.append("tri-" + third)
        picks.append(indices[pred.argmax(2)])
        weights["pred_"+third] = pred
        weights.update({k+"_"+third: v for k, v in params.items()})
    return np.array(names), np.stack(picks), weights


def measure(source):
    actions = frozen()
    base, profiles = inputs(source)
    q = audit(root() / "reports", "quota-check-661", True, BASE)
    c = q["channels"].tolist().index("iid20")
    require(np.array_equal(q["mse"][:-1, :, c], base.mse[:, :, c])
            and np.array_equal(q["events"][:, c], base.events[:, c])
            and np.array_equal(q["clean_mse"][:, c], base.clean[:, c]), "quota controls")
    meta, a = load_controls(root(), "variance-680")
    other, support = load_controls(root(), "support-652")
    aligned(meta, other)
    require(meta["inputs"] == base.info["sources"] and meta["model_sha"] == source.codec.model_sha
            and np.array_equal(profiles, a["profiles"]), "study changed")
    rows = []
    quality = Quality()
    for i in range(SOURCES):
        frames, sha = source.get(i)
        clean = np.array([clean_error(f) for f in frames])
        events = check_traces(base, i, sha, ("iid20",), clean)[0]
        require(np.array_equal(clean, support["clean"][i]), "different clean frames")
        prior = {k: a[k][i] for k in ("layout_sha", "features", "events")}
        rows.append(play(source.codec, quality, frames, events, actions[:, i], prior))
        print("OBSERVED", i, flush=True)
    x = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    raw = x.pop("raw").swapaxes(0, 1)
    clean = support["clean"]
    data = {key: np.concatenate((raw[..., i], q[key][:, :, c]))
            for i, key in enumerate(("mse", "ssim"))}
    names, picks, params = window_controls(data["mse"], clean, a["features"][:, ::5], features(support))
    for key, values in data.items():
        data[key] = np.concatenate((values, np.stack([pick(values, v) for v in picks])))
    return dict(**x, **data, **params, clean=clean, passed=data["mse"] <= 2*clean[None, :, None],
                profiles=profiles, methods=names, window_ids=picks, actions=actions,
                perturbation=raw[..., 2], bpp=q["bpp"][0, :, c])


def summarize(x):
    names = x["methods"].tolist()
    y = x["passed"]
    check_names = TRIALS + FIXED + BASE
    require(tuple(names[:len(check_names)]) == check_names and len(names) == len(set(names)) == 50
            and y.shape == (50, 25, 3, 15) and x["ssim"].shape == y.shape and
            np.array_equal(y, x["mse"] <= 2*x["clean"][None, :, None]), "missing paths")
    require(np.array_equal(x["mse"][0], x["mse"][names.index("ungated")])
            and np.array_equal(x["mse"][names.index("direct")], x["mse"][names.index("four")]),
            "identical choices diverged")
    scores = y.sum((2, 3))
    indices = [i for i, name in enumerate(names) if name not in ("main", *regret.ABLATIONS)]
    totals = scores.sum(1)
    top = max(indices, key=totals.__getitem__)
    delta = int(totals[0] - totals[top])
    ids = np.random.default_rng(314159).integers(0, 25, size=(10000, 25))
    frequency = np.stack([(ids == i).sum(1) for i in range(25)])
    repl = scores @ frequency
    l, h = np.percentile((repl[0]-repl[indices].max(0))*(100/1125), [2.5, 97.5])
    return dict(decision=bool(delta >= 57 and l > 0), checks=dict(net=delta >= 57, ci=bool(l > 0)),
                measured=int(3*x["nodes"].sum()), ci=[float(l), float(h)], top=names[top], net=delta,
                source=(scores[0]-scores[top]).tolist(), totals=dict(zip(names, totals.tolist())),
                ablations=list(regret.ABLATIONS), lock=LOCK)
