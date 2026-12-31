"""005 gate 2. Paired six-arm replay, without an adaptive selector."""
import hashlib

import numpy as np
import torch

from packetization.configs import root
from packetization.metrics.quality import mse
from packetization.network import derive_seed
from packetization.strategies import validate
from packetization_studies.audit import require
from packetization_studies.offline import aligned, load_controls
from . import clean_error, decode, spec, width
from .devmap import check_traces, inputs
from .fixed import channel_values, shape

SOURCES = 25
KS = (22, 44, 66)
SLOTS = np.array([[3, 4, 5, 0, 1, 2, 6, 7, 8, 9], [6, 5, 4, 9, 8, 7, 3, 2, 1, 0]])


def orders(s, table):
    n = shape(s)
    require(table.shape == (112,) and np.unique(table).size == 112 and
            table.min() >= 0 and table.max() < 224, "bad table")

    def shuffle(domain, items):
        return np.random.default_rng(derive_seed("idea005-"+domain, s.seed)).permutation(items)

    outside = np.ones(224, bool)
    outside[table] = False
    tail = shuffle("tail", np.flatnonzero(outside.repeat(n)))[:s.units % 10]
    return tail, shuffle("core", s.units), shuffle("perimeter", s.units)


def control(s, ordered, selected):
    n = shape(s)
    k = len(selected)
    require(k in KS and np.unique(selected).size == k and
            min(selected) >= 0 and max(selected) < 224, "invalid share membership")
    tail, order, rest = ordered
    main = s.units//10
    mask = np.zeros((224, n), bool)
    mask[selected] = True
    mask = mask.ravel()
    require(not mask[tail].any(), "tail inside core")
    members = order[mask[order]]
    edge = mask.copy()
    edge[tail] = True
    filler = rest[~edge[rest]]
    sizes = np.zeros(10, int)
    sizes[:3] = np.diff(np.arange(4)*len(members)//3)
    require(len(members) == k*n and max(sizes) <= main, "invalid sizes")
    body = np.full(s.units, -1, dtype=np.int8)
    body[members] = np.repeat(np.arange(10), sizes)
    body[filler] = np.repeat(np.arange(10), main-sizes)
    require(np.array_equal(np.flatnonzero(body < 0), np.sort(tail)), "missing symbols")
    ids = SLOTS[:, body]
    ids[:, tail] = np.flatnonzero(s.sizes > main)
    arms = np.stack([validate(s, v) for v in ids])
    return arms, mask, members


def describe(frame, t, table):
    s = spec(frame, t, "EP6")
    x, nz, energy = channel_values(frame.planes)
    order = orders(s, table)
    values = x.ravel()
    ranking = table[np.lexsort((table, -nz[table]))][:max(KS)]
    active = np.flatnonzero(values)
    w = np.stack([np.ones(len(active)), values[active]**2])
    layouts, hashes, stats, moves = [], [], [], []
    prior = None
    for k in KS:
        arms, mask, members = control(s, order, ranking[:k])
        side = mask[active].astype(np.int64)
        packet = np.stack([[np.bincount(side*10+a[active], weights=z, minlength=20)
                            .reshape(2, 10) for z in w] for a in arms])
        stats.append(packet)
        if prior is not None:
            moves.append([[z[(a != b) & common].sum() for z in w]
                          for a, b in zip(arms[:, active], prior)])
        common = side.astype(bool)
        prior = arms[:, active]
        layouts.append(arms)
        hashes.append([hashlib.sha256(v.astype("<i4").tobytes()).hexdigest() for v in arms])
    require(np.array_equal(stats[-1].sum((2, 3)), np.broadcast_to(
        [nz.sum(), energy.sum()], (2, 2))), "packet stats")
    return np.stack(layouts), dict(
        sites=x.shape[1], seed=np.uint64(s.seed), selected=ranking, tail_nz=np.count_nonzero(values[order[0]]),
        parts=[width.digest(v) for v in members.reshape(3, -1)], layout_sha=hashes,
        packet=stats, moved=moves, nonzero=nz, energy=energy)


def run_one(source, base, i, table):
    codec = source.codec
    frames, sha = source.get(i)
    clean = np.array([clean_error(f) for f in frames])
    events = check_traces(base, i, sha, ("EP6",), clean)[0]
    runs = np.empty((3, 2, 3, 15))
    rows = []
    refs = {}
    for j, frame in enumerate(frames):
        if j % 5 == 0:
            refs.clear()
        layouts, row = describe(frame, j+1, table)
        rows.append(row)
        allocation = torch.as_tensor(layouts, dtype=torch.int32, device=frame.original.device)
        previous = codec.initial if j == 0 else frames[j-1].clean
        for r, state in enumerate(events[:, j]):
            kept = torch.tensor(state[:-1], dtype=torch.bool, device=frame.original.device)
            for a, d in np.ndindex((3, 2)):
                key = a, d, r
                output = decode(codec, frame, kept[allocation[a, d]], state[-1], refs.get(key, previous))
                refs[key] = output
                runs[key+(j,)] = float(mse(frame.original, output))
    require(np.isfinite(runs).all(), "nonfinite output")
    out = {name: np.array([r[name] for r in rows]) for name in rows[0]}
    out.update(clean=clean, mse=runs, events=events, passed=runs <= 2*clean)
    return out


def measure(source):
    base, _ = inputs(source)
    meta, anchors = load_controls(root(), "width-653")
    require(width.summarize(anchors)["decision"], "first gate not met")
    other, support = load_controls(root(), "support-652")
    aligned(meta, other)
    require(meta["model_sha"] == source.codec.model_sha, "new model")
    table = anchors["table"]
    rows = []
    for i in range(width.CALIBRATION, SOURCES):
        rows.append(run_one(source, base, i, table))
        print("OBSERVED", source.items[i][0].name, flush=True)
    data = {key: np.array([r[key] for r in rows]) for key in rows[0]}
    data.update(bpp=base.bpp[0, 5:, 0, 0])
    for key in ("sites", "nonzero", "energy", "clean", "bpp"):
        require(np.array_equal(data[key], support[key][5:]), "changed input "+key)
    for key in ("parts", "sites", "clean", "seed", "nonzero"):
        require(np.array_equal(data[key][:, ::5], anchors[key]), "anchor mismatch "+key)
    require(np.array_equal(np.sort(data["selected"][:, ::5], axis=-1), anchors["selected"]),
            "changed anchor dictionary")
    data.update(table=table, slots=SLOTS, widths=np.array(KS),
                source_index=np.arange(5, 25), anchor_mse=anchors["mse"])
    return data


def decision(passed):
    require(passed.shape == (20, 3, 2, 3, 15) and passed.dtype == np.bool_, "incomplete panel")
    counts = passed.sum((2, 3, 4))
    total = counts.sum(0)
    best = int(np.argmax(total[1:]))+1
    margin = int(total[best]-total[0])
    sources = int((counts[:, best] >= counts[:, 0]).sum())
    checks = {"minimum": margin >= 54, "nonnegative": sources >= 10}
    return dict(decision=all(checks.values()), checks=checks, best=KS[best],
                gain_pp=margin/18, gain_frames=margin, nonnegative=sources,
                by_source=counts.tolist(), total=total.tolist(),
                by_direction=passed.sum((0, 3, 4)).tolist(),
                discordant=[dict(wins=int((a & ~b).sum()), losses=int((~a & b).sum()))
                            for i, j in ((1, 0), (2, 0), (2, 1))
                            for a, b in [(passed[:, i], passed[:, j])]])


def crosscheck(data):
    events = data["events"][:, :, ::5]
    bits = events[..., SLOTS[:, :3]]
    subset = (bits @ np.array([4, 2, 1])).transpose(0, 3, 1, 2)
    observed = data["mse"][:, :, :, :, ::5]
    expected = data["anchor_mse"][np.arange(len(events))[:, None, None, None],
                                  np.arange(3), subset]
    patch = np.broadcast_to(events[:, None, :, :, -1], subset.shape)
    require(np.array_equal(observed[:, 2][patch], expected[patch]), "653 replay mismatch")
    extreme = (subset == 0) | (subset == 7)
    require(np.array_equal(observed[:, 1][extreme], observed[:, 2][extreme]),
            "unexpected shift without changing active inputs")
    return dict(anchor_exact=int(patch.sum()), endpoint_exact=int(extreme.sum()),
                endpoints_22_changed=int((extreme & (observed[:, 0] != observed[:, 1])).sum()))


def summarize(x):
    require(np.array_equal(x["widths"], KS) and np.array_equal(x["slots"], SLOTS)
            and np.array_equal(x["source_index"], np.arange(5, 25)), "wrong study")
    require(np.isfinite(x["mse"]).all() and np.array_equal(
        x["passed"], x["mse"] <= 2*x["clean"][:, None, None, None]), "outcome mismatch")
    require(not x["tail_nz"].any() and not x["packet"][:, :, 1:, :, :, 0, :].any(),
            "previously silent channels became active")
    totals = x["packet"].sum((-2, -1))
    target = np.stack([x[k].sum(-1) for k in ("nonzero", "energy")], -1)
    require(np.all(totals == target[:, :, None, None]), "wrong activity")
    result = decision(x["passed"])
    result.update(crosscheck(x))
    # Sums over the two directions and all three actual trajectories.
    result.update(measured=int(x["mse"].size), packet_axes=["source", "frame", "k",
                  "direction", "count_or_energy", "outer_or_inner", "slot"],
                  lost=np.einsum("ntkdwbp,nrtp->kwb", x["packet"],
                                 ~x["events"][..., :-1]).tolist(),
                  volume=(6*x["packet"][:, :, :, 0].sum((0, 1, -1))).tolist(),
                  moved=x["moved"][:, :, :, 0].sum((0, 1)).tolist())
    return result
