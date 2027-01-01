"""024. Complete paired five-decision trees with the actual GRACE reference at each node."""
import numpy as np
import torch

from packetization.configs import root
from packetization.metrics.quality import Quality, mse
from packetization_studies.audit import require
from packetization_studies.offline import paired
from packetization_studies.offline.prefix import verify
from . import clean_error, decode, public, spec
from .devmap import inputs, check_traces
from .fixed import channel_values, header, layout, mirror, positions, shape
from .phase import checksum


SOURCES = 25
PATHS = np.array(list(np.ndindex((2,)*5)), dtype=np.int64)
TIME = np.repeat(np.arange(5), 2**np.arange(1, 6))
INDICES = (2**np.arange(1, 6)-2)[None]+(np.arange(32)[:, None] >> np.arange(4, -1, -1))
GROUPS = ((1, 1), (0, 0), (1, 0), (0, 1))


def tree_maps(f, t, side):
    s = spec(f, t+1)
    _, nz, mass = channel_values(f.planes)
    label = header(nz, mass, "global_energy")
    c = layout(s, "global_energy", label)
    b = positions(s)[side]
    if side:
        c = mirror(s, c, 1, 1)
    leaders = np.argsort(-mass, kind="stable")[:22]
    require((c.reshape(224, -1)[leaders] == b).all(), "not the registered endpoint")
    d = public(f, t+1, "element_random")
    signals = np.array([nz[:128].sum(), nz[128:].sum(), mass[:128].sum(), mass[128:].sum()])
    return np.stack([d, c]), dict(feature=np.log1p(signals/shape(s)), seed=np.uint64(s.seed),
            main=b, layout_sha=[checksum(d), checksum(c)], choice=label.hex(), sizes=s.sizes)


def walk(step, initial):
    """Keep a single reference per true prefix. Later identical actions never merge histories."""
    prev = [initial]
    for t in range(5):
        current = []
        for h, parent in enumerate(prev):
            for arm in range(2):
                j = 2**(t+1)-2+2*h+arm
                value = step(t, j, arm, parent)
                current.append(value)
        prev = current


def play(codec, quality, frames, events, side):
    outputs = np.empty((3, 3, 62, 3))
    attrs = []
    for w in range(3):
        start = codec.initial if not w else frames[5*w-1].clean
        block = frames[5*w:5*w+5]
        masks = []
        for j, f in enumerate(block):
            t = 5*w+j
            ids, record = tree_maps(f, t, side)
            full = torch.ones_like(f.encoded.code, dtype=torch.bool)
            clean_ref = start if not j else block[j-1].clean
            full_rgb = decode(codec, f, full, True, clean_ref)
            diff = float((full_rgb-f.clean).abs().max())
            require(diff <= 1e-5, "unpaired clean frame")
            attrs.append(dict(**record, error=diff))
            keep = torch.as_tensor(events[:, t, :10], device=start.device)
            masks.append(keep[:, torch.as_tensor(ids, device=start.device)])
        for r in range(3):
            def step(t, node, arm, ref):
                f = block[t]
                y = decode(codec, f, masks[t][r, arm], events[r, 5*w+t, -1], ref)
                v = quality.ssim(f.original.float()[None], y.float()[None], data_range=1.)
                outputs[w, r, node] = (float(mse(f.original, y)), float(v),
                                       float((y.double()-f.clean.double()).square().mean()))
                return y
            walk(step, start)
    return dict(**{k: np.stack([a[k] for a in attrs]) for k in attrs[0]},
                raw=outputs[..., 0], structural=outputs[..., 1], deviation=outputs[..., 2])


def unfold(nodes):
    """Return one consistent five-frame path per leaf in [arm,source,repetition,time] order."""
    require(nodes.ndim == 4 and nodes.shape[1:] == (3, 3, 62), "node axes")
    return nodes[..., INDICES].transpose(3, 0, 2, 1, 4).reshape(32, len(nodes), 3, 15)


def measure(source, side=0):
    base, profiles = inputs(source)
    controls, support = paired(root())
    verify(base, controls, support)
    j = list(controls["channels"]).index("iid30")
    names = list(controls["methods"])
    end = [names.index(a) for a in ("element_random", ("global_energy", "global_energy_rev")[side])]
    quality = Quality()
    rows = []
    for i in range(SOURCES):
        frames, sha = source.get(i)
        clean = np.array([clean_error(f) for f in frames])
        trace = check_traces(base, i, sha, ("iid30",), clean)[0]
        require(np.array_equal(controls["events"][i, j], trace) and
                np.array_equal(support["clean"][i], clean), "sample identity")
        row = play(source.codec, quality, frames, trace, side)
        require(np.array_equal(unfold(row["raw"][None])[[0, -1], 0],
                               controls["mse"][end, i, j]), "endpoint path mismatch")
        rows.append(dict(**row, events=trace, clean=clean))
        print("OBSERVED", i, "direction", side, flush=True)
    x = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
    expected = np.stack([support[k][..., a:b].sum(2)/support["sites"]
                         for k in ("nonzero", "energy") for a, b in ((0, 128), (128, 224))], -1)
    require(np.array_equal(x["feature"], np.log1p(expected)), "changed features")
    ref = x["clean"].reshape(25, 3, 5)[:, :, None, TIME]
    flags = x["raw"] <= 2*ref
    arrival = np.take_along_axis(x["events"], x["main"][:, None, :, None], axis=-1)[..., 0]
    return dict(**x, profiles=profiles, side=np.array(side), indices=INDICES, paths=PATHS,
                time=TIME, main_received=arrival, failed=np.zeros_like(flags), passed=flags,
                mse=unfold(x["raw"]), ssim=unfold(x["structural"]))


def replication(count, ids):
    """Choose from two repetitions and read only the third when scoring."""
    w = count[..., ids]
    others = w.sum(axis=2, keepdims=True)-w
    actions = ids[others.argmax(3)]
    score = np.take_along_axis(count, actions[..., None], axis=3)[..., 0].sum((0, 1))
    equal = actions.min(axis=2) == actions.max(axis=2)
    bits = PATHS[actions]
    stable = (bits.min(2) == bits.max(2)).mean((0, 1))
    return dict(scores=score.tolist(), total=int(score.sum()), stable=int(equal.sum()),
                bit_stability=stable.tolist(), actions=actions.tolist())


def opportunity(y, baseline=620):
    require(y.ndim == 5 and y.shape[1:] == (3, 3, 32, 5), "wrong leaf panel")
    count = y.sum(4)
    joint = count.sum(2)
    all_paths = np.arange(32)
    two = np.array([0, 31])
    best, end = joint.max(2), joint[..., two].max(2)
    full, endpoints = (replication(count, ids) for ids in (all_paths, two))
    limit = int(best.sum())
    return dict(upper=limit, endpoints=int(end.sum()), controls=joint.sum((0, 1)).tolist(),
                extra=(best-end).tolist(), improved=int((best > end).sum()), best=best.tolist(),
                check=limit >= baseline+57, track=full, track_end=endpoints,
                track_gap=full["total"]-endpoints["total"], optimism=limit-full["total"])


def interventions(y, err):
    """One row for each earlier history and common suffix, with the previous reward excluded."""
    contributions, masses, details, budgets = [], [], [], []
    for i in range(1, 5):
        dim = (*y.shape[:3], 2**(i-1), 4, 2**(4-i), 5)
        v, z = y.reshape(dim).astype(float), err.reshape(dim)
        require(np.array_equal(v[..., :i-1], np.broadcast_to(v[..., :1, :1, :i-1],
                v[..., :i-1].shape)), "shared history mismatch")
        prev = v[..., i-1]
        prev_mse = z[..., i-1]
        for a in (0, 2):
            for data in (prev, prev_mse):
                part = data[..., a:a+2, :]
                require(np.all(part == part[..., :1, :1]), "previous score depends on future")
        dd, dc, cd, cc = np.moveaxis(v[..., i:], 4, 0)
        left, right = dc-dd, cc-cd
        each = left-right
        # Multiply by 12 to preserve exact signs across remaining lengths 1, 2, 3, 4.
        delta = each.sum(-1)*(12//(5-i))
        a, b = prev[..., 0, :], prev[..., 2, :]
        m = np.stack([(a == p) & (b == q) for p, q in GROUPS])
        require((m.sum(0) == 1).all(), "non-disjoint strata")
        layer = (m*delta).sum((2, 3, 4, 5))
        require(np.array_equal(layer.sum(0), delta.sum((1, 2, 3, 4))), "lost contrasts")
        contributions.append(layer)
        masses.append(m.sum((1, 2, 3, 4, 5)))
        reserve = prev_mse[..., 0, :]-prev_mse[..., 2, :]
        budgets.append(float((m[0]*reserve).mean()))
        u, v2 = left.sum(-1), right.sum(-1)
        switch, fixed = (u > 0) & (v2 < 0), (u < 0) & (v2 > 0)
        eligible = m[0]
        by_sign = []
        for sign in (1, 0, -1):
            sel = eligible & (np.sign(reserve) == sign)
            by_sign.append([int(sel.sum()), int((sel & switch).sum()), int((sel & fixed).sum())])
        details.append(dict(t=i+1, distinct=m[..., 0].sum((1, 2, 3, 4)).tolist(),
                            direction=by_sign, suffix=[float((eligible[..., k]*delta[..., k]).mean()/12)
                                                       for k in (0, -1)],
                            contributions=[(each*u[..., None]).mean((0, 1, 2, 3, 4)).tolist() for u in m]))
    layers = np.stack(contributions)
    denom = 3*3*8*12
    full = layers.sum((0, 2))/(denom*4*len(y))
    n = int((layers[:, 0].sum(0) > 0).sum())
    return dict(raw=layers.astype(int).tolist(), layers=full.tolist(), J=float(full[0]),
                coverage=(np.stack(masses)/(len(y)*3*3*8)).tolist(), total=float(full.sum()),
                total_raw=int(layers.sum()), J_raw=int(layers[:, 0].sum()),
                denominator=denom*4*len(y), positive=n, budget=float(np.mean(budgets)),
                margins=budgets, details=details)


def summarize(x):
    clean = x["clean"].reshape(25, 3, 5)[:, :, None, None, :]
    y = x["passed"][..., INDICES]
    require(y.shape == (25, 3, 3, 32, 5) and np.array_equal(y, x["raw"][..., INDICES] <= 2*clean)
            and not x["failed"].any() and np.array_equal(x["indices"], INDICES)
            and np.array_equal(x["paths"], PATHS) and np.array_equal(x["mse"], unfold(x["raw"]))
            and np.array_equal(x["ssim"], unfold(x["structural"])), "unpaired windows")
    bound = opportunity(y)
    checks = {"opportunity": bool(bound["check"])}
    obs = None
    if checks["opportunity"]:
        obs = interventions(y, x["raw"][..., INDICES]/clean)
        checks.update(margin=obs["budget"] > 0, total=obs["total_raw"] > 0,
                      joint=obs["J_raw"]*50 >= obs["denominator"], sources=obs["positive"] >= 10)
    return dict(decision=all(checks.values()), checks=checks, bound=bound, strata=obs,
                measured=x["raw"].size, error=float(x["error"].max()))
