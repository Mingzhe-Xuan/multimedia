"""idea_002: four fixed joint erasure controls and independent competing rules."""
import hashlib
from itertools import groupby

import numpy as np
import torch

from packetization.metrics.quality import mse
from packetization.strategies.baselines import NAMES
from packetization_studies.audit import require
from . import DESIGN, spec, clean_error, decode
from .devmap import check_traces, inputs
from .fixed import channel_values, header, layout, mirror, positions, recover

SOURCES = 25
CHANNELS = ("iid10", "iid30")
ARMS = ("00", "01", "10", "11", "global_nz", "global_nz_rev", "global_energy",
        "global_energy_rev", "random_channels", "random_channels_rev", "contiguous", "quota")


def arms(s, nz, energy):
    h = header(nz, energy, "nz")
    core = layout(s, "nz", h)
    for x, y in ((0, 0), (0, 1), (1, 0), (1, 1)):
        yield h, mirror(s, core, x, y)
    for mode in ("global_nz", "global_energy", "random", "contiguous", "quota"):
        h = header(nz, energy, mode)
        ids = layout(s, mode, h)
        yield h, ids
        if mode not in ("contiguous", "quota"):
            yield h, mirror(s, ids, 1, 1)


def packet_stats(x, ids, symbols, width):
    """Counts, nonzeros, squared norm and empirical symbol information in bits."""
    values = x.ravel()
    joint = np.bincount(ids.astype(np.int64)*width+symbols, minlength=10*width).reshape(10, width)
    count = joint.sum(1, keepdims=True)
    bits = -(joint*np.log2(np.maximum(joint, 1)/np.maximum(count, 1))).sum(1)
    return np.column_stack((count.ravel(), np.bincount(ids, weights=values != 0, minlength=10),
                            np.bincount(ids, weights=values*values, minlength=10), bits))


def describe(frame, t):
    s = spec(frame, t)
    x, nz, energy = channel_values(frame.planes)
    a, b = positions(s)
    m, r = recover(s, "nz", header(nz, energy, "nz"))
    tops = (m, 128+r)
    coverage = np.array([[v[sel].sum()/max(float(v[span].sum()), 1e-20)
                          for v in (nz, energy)] for sel, span in
                         zip(tops, (slice(128), slice(128, None)))])
    symbols = []
    for plane in frame.planes:
        levels, inverse = np.unique(plane.ravel(), return_inverse=True)
        symbols.append((inverse.reshape(-1), len(levels)))
    layouts, stats, keys, headers = [], [], [], []
    split = 128*x.shape[1]
    for hdr, ids in arms(s, nz, energy):
        layouts.append(torch.tensor(ids, dtype=torch.int32, device=frame.original.device))
        stats.append([packet_stats(x[:128], ids[:split], *symbols[0]),
                      packet_stats(x[128:], ids[split:], *symbols[1])])
        keys.append(hashlib.sha256(ids.astype("<i4").tobytes()).hexdigest())
        headers.append(hdr.hex())
    require(len(layouts) == len(ARMS), "arm mismatch")
    return layouts, dict(packet=np.array(stats), layout_sha=keys, header=headers,
                         focused=[a, b], coverage=coverage)


def run_one(source, base, i):
    codec = source.codec
    frames, sha = source.get(i)
    clean = np.array([clean_error(f) for f in frames])
    events = check_traces(base, i, sha, CHANNELS, clean)
    runs = np.empty((len(ARMS), 2, 3, 15))
    rows = []
    differentiated = np.zeros((2, 3), dtype=bool)
    refs = {}
    for j, frame in enumerate(frames):
        if j % 5 == 0:
            refs.clear()
            differentiated.fill(False)
        layouts, row = describe(frame, j+1)
        rows.append(row)
        a, b = row["focused"]
        previous = codec.initial if j == 0 else frames[j-1].clean
        for c, r in np.ndindex((2, 3)):
            state = events[c, r, j]
            differentiated[c, r] |= state[a] != state[b]
            bits = torch.tensor(state[:-1], dtype=torch.bool, device=frame.original.device)
            for arm, allocation in enumerate(layouts):
                ref = refs.get((arm, c, r), previous)
                keep = bits[allocation]
                out = decode(codec, frame, keep, state[-1], ref)
                if arm == 0:
                    first_keep, first_output = keep, out
                if 0 < arm < 4 and not differentiated[c, r]:
                    require(torch.equal(keep, first_keep) and torch.equal(out, first_output),
                            "pixel mismatch before first distinguishing exposure")
                refs[arm, c, r] = out
                runs[arm, c, r, j] = float(mse(frame.original, out))
    require(np.isfinite(runs).all(), "decode failure")
    result = {name: np.array([r[name] for r in rows]) for name in rows[0]}
    result.update(mse=runs, clean=clean, events=events)
    return result


def measure(source):
    base, profiles = inputs(source)
    rows = []
    for i in range(SOURCES):
        rows.append(run_one(source, base, i))
        print("OBSERVED", source.items[i][0].name, flush=True)
    a = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    order = [DESIGN.channels.index(c) for c in CHANNELS]
    a["mse"] = np.concatenate((a["mse"].swapaxes(0, 1), base.mse[:, :, order]), axis=0)
    a.update(methods=np.array(ARMS+tuple(NAMES)), profiles=profiles, channels=np.array(CHANNELS),
             bpp=base.bpp[0, :, 0, 0], failed=~np.isfinite(a["mse"]))
    a["passed"] = a["mse"] <= 2*a["clean"][None, :, None, None]
    require(np.array_equal(a["passed"][len(ARMS):], base.flags[:, :, order]),
            "mismatched public scores")
    a["erased_totals"] = np.einsum("ntabpk,ncrtp->ancrtbk", a["packet"],
                                   ~a["events"][..., :-1])
    return a


def opportunities(events, focus):
    slots = np.broadcast_to(focus[:, None, None], (*events.shape[:-1], 2))
    ab = np.take_along_axis(events, slots, axis=-1)
    different = ab[..., 0] != ab[..., 1]
    remaining = (~events[..., :-1]).sum(-1) - (~ab).sum(-1)
    prior = np.zeros_like(different)
    for t in range(15):
        if t % 5:
            prior[..., t] = prior[..., t-1] | different[..., t-1]
    return different, remaining, prior


def longest_failure(s):
    return max((len(list(g)) for v, g in groupby(s) if not v), default=0)


def fourway(y, ratio, events, focus):
    different, rest, prior = opportunities(events, focus)
    anchored = np.broadcast_to(np.arange(15) % 5 == 0, different.shape)
    require(np.all(y[:4, ~(different | prior)] == y[:1, ~(different | prior)]),
            "unexpected difference before first exchange")
    def effect(x):
        return x[0]+x[3]-x[1]-x[2]
    win = effect(y.astype(int))
    cost = effect(ratio)

    def group(take):
        n = int(take.sum())
        if not n:
            return dict(n=0)
        return dict(n=n, delta_pp=float(50*win[take].mean()),
                    mean_interaction=float(win[take].mean()),
                    mse_ratio_interaction=float(cost[take].mean()))
    out = []
    for channel in range(2):
        def sub(take):
            return group(take & (np.arange(2)[None, :, None, None] == channel))
        groups = dict(first=sub(anchored), later=sub(~anchored), affected=sub(different & anchored),
                      same_until_now=sub(~different & ~prior), first_distinct=sub(different & ~prior),
                      after=sub(prior), refresh=sub(events[..., -1]), no_refresh=sub(~events[..., -1]))
        groups["other_count_on_affected_first"] = [sub(anchored & different & (rest == k))
                                                    for k in range(9)]
        groups["loss_count"] = [sub((~events[..., :-1]).sum(-1) == k) for k in range(11)]
        out.append(groups)
    return out


def decision(y, methods):
    require(len(set(methods)) == len(methods), "duplicate method labels")
    require(tuple(methods) == ARMS+tuple(NAMES), "missing anchor or control")
    require(y.dtype == np.bool_ and y.shape == (len(methods), SOURCES, 2, 3, 15),
            "incomplete paired axes")
    by_source = y.mean(axis=(-1, -2))*100
    scores = by_source.mean(1)
    delta_source = (by_source[0]+by_source[3]-by_source[1]-by_source[2])/2
    gap = delta_source.mean(0)
    overlap = (by_source[0, :, 1]+by_source[3, :, 1])/2
    best_per_source = np.maximum(overlap, by_source[list(methods).index("element_random"), :, 1])
    winner = int(scores[:, 1].argmax())
    potential = float(best_per_source.mean()-scores[winner, 1])
    mirror_delta = [float(scores[x, 1]-scores[z, 1]) for x, z in [(0, 1), (3, 2)]]
    gates = dict(overlap=bool(gap[1] >= 3-1e-10), increase=bool(gap[1]-gap[0] >= 2-1e-10),
                 both_positions=min(mirror_delta) > 1e-10, opportunity=potential >= 5-1e-10)
    return dict(decision=all(gates.values()), checks=gates, winner=str(methods[winner]),
                by_source_pp=delta_source.tolist(), delta_pp=gap.tolist(),
                oracle=float(best_per_source.mean()), oracle_gain=potential, mirror=mirror_delta,
                scores={str(name): values.tolist() for name, values in zip(methods, scores)})


def summarize(a):
    require(not a["failed"].any(), "missing result")
    y = a["passed"]
    r = a["mse"] / a["clean"][None, :, None, None]
    require(np.array_equal(y, r <= 2), "incorrect pass flags")
    result = decision(y, a["methods"])
    result["conditions"] = fourway(y, r, a["events"], a["focused"])
    metrics = {}
    for i, name in enumerate(a["methods"]):
        x = -10*np.log10(np.maximum(a["mse"][i].transpose(1, 0, 2, 3), 1e-16))
        lengths = np.array([longest_failure(v) for v in y[i].transpose(1, 0, 2, 3).reshape(-1, 15)])
        metrics[str(name)] = dict(psnr=x.mean((1,2,3)).tolist(),
                                  variance=x.var((1,2,3)).tolist(),
                                  p05=np.percentile(x, 5, axis=(1,2,3)).tolist(),
                                  longest_mean=lengths.reshape(2, -1).mean(1).tolist(),
                                  longest_max=lengths.reshape(2, -1).max(1).tolist())
    z = a["packet"]  # source, time, arm, branch, slot, measurement
    require(np.allclose(z.sum(4)[:, :, :, :, :3], z.sum(4)[:, :, :1, :, :3]),
            "amount of data changed")
    slot = z.sum(3)
    require(np.all(slot[..., 0] == slot[:, :, :1, :, 0]), "capacity mismatch")
    pooled = slot[..., 3]
    result.update(metrics=metrics, entropy_peak_over_mean=dict(zip(ARMS,
        (pooled.max(-1)/np.maximum(pooled.mean(-1), 1e-20)).mean((0, 1)).tolist())))
    groups = {}
    delta = np.array(result["by_source_pp"])
    for key, values in (("spatial", a["profiles"][:, 0]), ("temporal", a["profiles"][:, 1]),
                        ("bpp", a["bpp"].mean(-1))):
        ids = np.argsort(values, kind="stable")
        groups[key] = dict(low=delta[ids[:12]].mean(0).tolist(), high=delta[ids[12:]].mean(0).tolist())
    result["groups"] = groups
    result["leave_one_out_delta"] = ((delta.sum(0)-delta)/(SOURCES-1)).tolist()
    result["net_frames"] = (delta.sum(0)*.45).tolist()
    result["by_frame"] = ((y[0].astype(float)+y[3]-y[1]-y[2]).mean((0, 2))*50).tolist()
    return result
