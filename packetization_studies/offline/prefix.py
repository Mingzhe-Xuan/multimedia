"""Independent 006 diagnostic using only pinned development records."""
import json
from itertools import groupby

import numpy as np

from packetization.benchmark.plan import public_seed
from packetization.strategies import Spec
from packetization.strategies.baselines import NAMES
from packetization_studies.audit import DEV, digest, load, require
from packetization_studies.probes.coupling import ARMS, CHANNELS
from packetization_studies.probes.devmap import ARCHIVE
from packetization_studies.probes.fixed import positions
from . import load_controls, paired
from .prefix_fit import (DEPLOY, ENDPOINTS, PRIVILEGED, RULES, assign, blind, choices,
                         features, placebo, reference, refit, resample)

N = len(DEV)
D = "element_random"
FOCUS = ("global_energy", "global_energy_rev")


def publish(path, obj):
    with path.open("x", encoding="utf-8") as file:
        json.dump(obj, file, allow_nan=False, sort_keys=True)
        file.write("\n")
    sha = digest(path)
    print("ARCHIVE", path, path.stat().st_size, sha, flush=True)
    return sha


def windows(y):
    return y.reshape(*y.shape[:-1], 3, 5)


def prepare(root, job):
    folder = root / "reports" / "vid-main-636"
    require(digest(folder / "audit.tar.gz") == ARCHIVE, "changed primary reference")
    base = load(folder)
    meta, support = load_controls(root, "support-652")
    for key in ("model_sha", "environment_sha", "code_sha", "design", "upstream", "protocol"):
        require(base.info[key] == meta[key], "unpaired "+key)
    require(base.info["sources"] == meta["inputs"], "changed development sources")
    inputs = features(support)
    locked = {}
    for ch in CHANNELS:
        flags = base.flags[NAMES.index(D), :, base.design["channels"].index(ch)]
        counts = windows(flags).sum((1, 3))
        locked[ch] = blind(inputs[0], counts, float(ch[3:])/100)
    sha = publish(root/"jobs"/f"prefix-lock-{job}.json",
                  dict(sources=DEV, fits=locked, primary=ARCHIVE, support=meta["sha256"]))
    return base, locked, sha


def verify(base, x, s):
    require(list(x["methods"]) == list(ARMS)+list(NAMES) and
            tuple(x["channels"]) == CHANNELS, "unrecognized interventions")
    ix = [base.design["channels"].index(ch) for ch in CHANNELS]
    events = (x["events"].astype(np.int64) << np.arange(10, -1, -1)).sum(-1)
    require(np.array_equal(base.events[:, ix], events) and
            np.array_equal(base.flags[:, :, ix], x["passed"][len(ARMS):]) and
            np.array_equal(base.mse[:, :, ix], x["mse"][len(ARMS):]), "public cells changed")
    for i, sites in enumerate(s["sites"]):
        for j, n in enumerate(sites):
            spec = Spec(((128, 1, int(n)), (96, 1, int(n))), 10, public_seed(10, j+1), j+1, "iid30")
            require(np.array_equal(positions(spec), x["focused"][i, j]), "core position mismatch")


def exposure(x, idx):
    ev = x["events"][:, idx]
    slots = np.broadcast_to(x["focused"][:, None], (*ev.shape[:-1], 2))
    receipt = np.take_along_axis(ev, slots, -1).transpose(3, 0, 1, 2)
    lost = (~windows(receipt)).cumsum(-1)
    refresh = (~windows(ev[..., -1])).cumsum(-1) > 0
    erased = x["erased_totals"][[ARMS.index(m) for m in FOCUS], :, idx, ..., 1].sum(-1)
    weak = windows((erased > 0) & receipt).cumsum(-1) > 0
    return lost, refresh, weak


def table(h, y, mask):
    valid = np.broadcast_to(mask, y.shape)
    yy, hh = y[valid], h[valid]
    n = np.bincount(hh.astype(int)*2 + yy, minlength=4)
    gap = None
    if hh.any() and (~hh).any():
        gap = float(100*(yy[hh].mean()-yy[~hh].mean()))
    return dict(count=int(n.sum()), H0Y0_H0Y1_H1Y0_H1Y1=n.tolist(), gap_pp=gap,
                mismatch_pp=float((n[1]+n[2])*100/n.sum()) if valid.any() else None)


def mechanistic(y, d, hard, lost, refresh, weak, p):
    results = {}
    h = lost == 0
    groups = {"hard": hard, "easy": ~hard, "all": np.ones_like(hard)}
    for name, subset in groups.items():
        active = subset[:, None, :, None]
        idx = np.broadcast_to(active, d.shape)
        r = dict(windows=int(subset.sum()), sources=int(subset.any(1).sum()),
                 combined=table(h, y, active))
        r["arms"] = [table(a, b, active) for a, b in zip(h, y)]
        r["frames"] = [table(h[..., j], y[..., j], active[..., 0]) for j in range(5)]
        r["by_arm_and_frame"] = [[table(a[..., j], b[..., j], active[..., 0]) for j in range(5)]
                                 for a, b in zip(h, y)]
        r["refresh_dropped"] = [table(h, y, active & (refresh == a)) for a in (0, 1)]
        r["weak_exposure"] = [table(h, y, active & (weak == a)) for a in (0, 1)]
        if idx.any():
            r["mirror_pp"] = (100*(y[:, idx].mean(1)-d[idx].mean())).tolist()
            r["delta_pp"] = float(np.mean(r["mirror_pp"]))
            r["per_repeat"] = [float(100*(y[:, :, k][:, idx[:, k]].mean()-
                                          d[:, k][idx[:, k]].mean())) for k in range(3)]
            r["prefix"] = {}
            for t in (1, 3, 5):
                sel = np.broadcast_to(active, y.shape)[..., :t]
                r["prefix"][t] = [reference(p, t), float(h[..., :t][sel].mean()),
                                  float(y[..., :t][sel].mean())]
        results[name] = r
    return results


def gains(fixed, mixed):
    """Both inputs contain absolute numbers of successes per resample."""
    best = fixed.max(-1)
    lead = mixed[..., 0, :]
    prior = mixed[..., 1:1+len(DEPLOY), :].max(-2)
    all_prior = mixed[..., 1:, :].max(-2)
    return 100*np.stack((lead[..., 0]-best, lead[..., 0]-mixed[..., 1, 0],
                        lead[..., 2]-np.maximum(best, prior[..., 2]),
                        lead[..., 1]-np.maximum(best, prior[..., 1]),
                        lead[..., 2]-np.maximum(best, all_prior[..., 2])), -1)/(N*45)


def intervals(a):
    return np.percentile(a, [2.5, 97.5], axis=0).T.tolist()


def boot(inputs, fixed, d, c, p, observed):
    weights, discarded = resample(N)
    totals = weights@fixed.T
    static = np.einsum("bn,ren->bre", weights, observed[:len(RULES)])
    fitted = refit(inputs, d, c, p, weights)
    return dict(discarded=discarded, draws=len(weights), seed=314159,
                gain_names=["avg_vs_fixed", "avg_vs_single", "C1_vs_30", "C0_vs_30", "C1_vs_extended"],
                point=gains(fixed.sum(-1), observed[:len(RULES)].sum(-1)).tolist(),
                frozen=intervals(gains(totals, static)), refit=intervals(gains(totals, fitted)))


def gates(g, boot):
    h, e = g["hard"], g["easy"]
    t = h["combined"]
    enough = min(h["windows"], e["windows"]) >= 15 and min(h["sources"], e["sources"]) >= 6
    effect, repeats = False, 0
    if h["windows"] and e["windows"]:
        effect = (h["delta_pp"] >= 10-1e-12 and e["delta_pp"] <= -10+1e-12 and
                  min(h["mirror_pp"]) > 0 and max(e["mirror_pp"]) < 0)
        repeats = sum(x > 0 > y for x, y in zip(h["per_repeat"], e["per_repeat"]))
    a, b, c = boot["point"][:3]
    checks = dict(coverage=enough, prefix=t["gap_pp"] is not None and
                  t["mismatch_pp"] <= 15 and t["gap_pp"] >= 60-1e-12,
                  signs=effect, repetitions=repeats >= 2, fixed=a >= 5 and boot["frozen"][0][0] > 0,
                  duration=b >= 2, deployed=c >= 5 and boot["frozen"][2][0] > 0)
    return dict(checks=checks, decision=all(checks.values()), supporting_repeats=repeats)


def describe(y, d, choose, active):
    valid = np.broadcast_to(active, d.shape)
    hard = np.broadcast_to(choose[:, None, :, None], d.shape)
    if not valid.any():
        return [0, 0, None, None, None]
    err = y[:, valid].mean(0)-d[valid]
    return [int(valid.sum()), int(hard[valid].sum()), float(100*err.mean()),
            float(100*(err*hard[valid]).mean()), float(100*d[valid].mean())]


def strata(x, s, idx, y, d, choose, lost):
    z = features(s)[-1]
    out = {}
    for k, key in enumerate(("bpp", "clean", "temporal", "sites")):
        if k == 0:
            groups = z[..., k].argsort(axis=None, kind="stable").argsort().reshape(N, 3)//25
        elif k == 1:
            groups = (z[..., k] > np.median(z[..., k])).astype(int)
        elif k == 2:
            # P3 sorts complete videos, putting the middle of 25 in the high group.
            order = np.argsort(s["profiles"][:, 1], kind="stable")
            high = np.argsort(order) >= len(order)//2
            groups = np.broadcast_to(high[:, None].astype(int), (len(high), 3))
        else:
            groups = s["sites"][:, ::5]
        out[key] = {str(i): describe(y, d, choose, (groups == i)[:, None, :, None])
                    for i in np.unique(groups)}
    out["frame"] = [describe(y, d, choose, np.arange(5) == t) for t in range(5)]
    patch = windows(x["events"][:, idx, ..., -1])
    drop = windows((~x["events"][:, idx, ..., :-1]).sum(-1))
    first = np.arange(5) == 0
    out["events"] = {f"{lost_count},{ok},{start}": describe(
                     y, d, choose, (drop == lost_count) & (patch == ok) & (first == start))
                     for lost_count, ok, start in np.ndindex(11, 2, 2)}
    previous = np.concatenate((np.zeros_like(lost[..., :1]), lost[..., :-1]), axis=-1)
    out["prior_core_misses"] = [[describe(y[a:a+1], d, choose, previous[a] == n)
                                for n in range(5)] for a in range(2)]
    out["columns"] = ["frames", "hard_frames", "CminusD_pp", "gain_over_D_pp", "D_percent"]
    return out


def quality(mse, passed, payload):
    def streak(a):
        return max((len(list(g)) for v, g in groupby(a) if not v), default=0)

    require(np.all(mse > 0), "PSNR undefined")
    psnr = -10*np.log10(mse)

    def report(db, y, header):
        return dict(psnr=float(db.mean()), p05=float(np.percentile(db, 5)),
                    variance=float(db.var()), rate=float(100*y.mean()),
                    longest=max(streak(z) for z in y.reshape(-1, 15)),
                    within=max(streak(z) for z in y.reshape(-1, 5)),
                    meaningful_bytes=float(header.mean())*10, reserved_bytes=160)
    return dict(all=report(psnr, passed, payload),
                sources=[report(*row) for row in zip(psnr, passed, payload)])


def replay_quality(x, idx, masks):
    names = list(x["methods"])
    errors = windows(x["mse"][:, :, idx])
    passed = windows(x["passed"][:, :, idx])
    d = names.index(D)
    result = {}
    for j, label in enumerate(names):
        if j < len(ARMS):
            header = windows(np.char.str_len(x["header"][:, :, j])//2)
        else:
            header = np.zeros((N, 3, 5))
        result[label] = quality(errors[j], passed[j], header)
    for k, rule in enumerate(RULES+PRIVILEGED):
        active = masks[k, :, None, :, None]
        fields = np.broadcast_to(1+14*masks[k, :, :, None], (N, 3, 5))
        for c in FOCUS:
            a = names.index(c)
            result[rule+"_"+c] = quality(np.where(active, errors[a], errors[d]),
                                         np.where(active, passed[a], passed[d]), fields)
    return result


def evaluate(x, s, idx, locked, diagnostic=False):
    p = locked["channel"]
    names = list(x["methods"])
    inputs = features(s)
    y = windows(x["passed"][:, :, idx])
    fixed = y.sum((2, 3, 4))
    spread = y[names.index(D)]
    concentrated = y[[names.index(label) for label in FOCUS]]
    d = spread.sum((1, 3))
    c = concentrated.sum((2, 4))
    masks = choices(inputs, d, c, p)
    require(np.array_equal(masks[0], locked["choose"]), "D-only decision changed")
    actual = assign(masks, d, c)
    lost, refresh, weak = exposure(x, idx)
    groups = mechanistic(concentrated, spread, masks[0], lost, refresh, weak, p)
    scores = actual.mean(-1)*100/45
    ceiling = [dict(window=float(np.maximum(v, d).mean()*100/15),
                    source=float(np.maximum(v.sum(1), d.sum(1)).mean()*100/45))
               for v in (c.mean(0), *c)]
    result = dict(groups=groups, fixed_names=names, selector_names=RULES+PRIVILEGED,
                  endpoints=ENDPOINTS, masks=masks.tolist(), rates=scores.tolist(),
                  fixed_rates=(fixed.mean(-1)*100/45).tolist(), counts=actual.tolist(),
                  fixed_counts=fixed.tolist(), ceiling=ceiling, D=d.tolist(), C=c.tolist(),
                  discordant=int((concentrated[0] != concentrated[1]).sum()),
                  quality=replay_quality(x, idx, masks),
                  splits=strata(x, s, idx, concentrated, spread, masks[0], lost))
    if not diagnostic:
        stats = boot(inputs, fixed, d, c, p, actual)
        shuffled = placebo(inputs[0], d, c, inputs[-1][..., 0], p)
        delta = 100*(shuffled-fixed.sum(-1).max())/(N*45)
        result.update(**gates(groups, stats), bootstrap=stats, shuffled=dict(
            n=len(delta), median=float(np.median(delta)), p95=float(np.percentile(delta, 95)),
            ge=int((shuffled >= actual[0, 0].sum()).sum()), gains=delta.tolist()))
    return result


def run(root, job):
    base, locked, sha = prepare(root, job)
    controls, support = paired(root)
    verify(base, controls, support)
    data = {ch: evaluate(controls, support, i, locked[ch], ch == "iid10")
            for i, ch in enumerate(CHANNELS)}
    print("GATES", data["iid30"]["checks"], flush=True)
    print("GAINS", data["iid30"]["bootstrap"]["point"], flush=True)
    return dict(decision=data["iid30"]["decision"], sources=DEV, lock_sha=sha,
                primary=ARCHIVE, channels=data)
