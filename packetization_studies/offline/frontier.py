"""028 stage A. Score sealed quota predictions on the pinned response grid."""
import numpy as np

from packetization_studies.audit import digest, require
from packetization_studies.probes.boundary import aggregate, weights
from packetization_studies.probes.focal import CORE
from . import load_controls, aligned
from .frontier_grid import (COMMON, DOSE, EPS, FAMILY, H, INDEPENDENT, MASKS,
                            MINIMA, OBS, QUOTA, REORDER, STEPS, check_space, integrate, orbits,
                            tables, winner)
from .frontier_fit import write_lock
from .prefix_fit import features


def prepared(root):
    bm, data = load_controls(root, "boundary-733")
    sm, support = load_controls(root, "support-652")
    wm, width = load_controls(root, "width-653")
    aligned(bm, sm)
    aligned(bm, wm)
    require(np.array_equal(MASKS, data["masks"]) and np.array_equal(width["table"][:22], CORE)
            and np.array_equal(width["table"], data["table"])
            and np.array_equal(support["clean"][:, ::5], data["clean"])
            and np.array_equal(support["profiles"], data["profiles"])
            and np.array_equal(support["sites"][:, ::5], data["sites"])
            and np.array_equal(data["weights"], weights())
            and np.array_equal(data["mse"][..., -1], data["clean"]) and data["intact"].max() <= 1e-5,
            "wrong branch masks or identities")
    for key in ("nonzero", "energy"):
        require(np.array_equal(data[key].sum(-1), support[key][:, ::5].sum(-1)), "mass changed")
    verified = data.copy()
    aggregate(verified)
    require(all(np.array_equal(v, data[k]) for k, v in verified.items()), "cell audit failed")
    require(data["passed"].shape == (25, 3, 256) and not data["failed"].any(), "incomplete grid")
    return data, features(support)[0]


def extract(locked, group, kind):
    prefix = group+"_"+kind+"_"
    return {k[len(prefix):]: v.ravel() for k, v in locked.items() if k.startswith(prefix)}


def readback(out, sha):
    require(digest(out) == sha, "different choice archive")
    with np.load(out, allow_pickle=False) as f:
        lock = dict(f)
    for k, v in lock.items():
        if "_act_" in k:
            time = lock[k.replace("_act_", "_header_")].astype(np.int64)
            require(np.array_equal(time @ [256, 1], v), "different header")
    return lock


def picked(values, acts):
    return {k: values[np.arange(len(a)), a] for k, a in acts.items()}


def distinct(a, b):
    return np.any(QUOTA[a] != QUOTA[b], axis=(1, 2))


def gains(scores):
    benefit = scores["main"]-np.maximum(scores["C"], scores["I"])
    avg = benefit.reshape(-1, 3).mean(-1)
    return dict(pp=float(100*avg.mean()), positive=int((avg > EPS).sum()),
                drop_pp=(100*(avg.sum()-avg)/(len(avg)-1)).tolist(),
                gaps=benefit.tolist(), source_pp=(avg*100).tolist())


def average(scores):
    return {name: float(100*x.mean()) for name, x in scores.items()}


def mechanism(locked, y, t, w):
    acts, rows = (extract(locked, "A1", key) for key in ("act", "tab"))
    f, lt = integrate(y, w), integrate(t, w, DOSE)
    oracle = {"F": winner(f), "F_C": winner(f, COMMON), "F_I": winner(f, INDEPENDENT)}
    acts.update(oracle)
    variability, orbit = orbits(f, lt)
    scores = {k: picked(f[:, ids], acts) for k, ids in zip(
        ("original", "both", "motion", "residual"), REORDER)}
    scores["average"] = picked(lt, acts)
    delta = {name: gains(s) for name, s in scores.items()}
    r = rows["main"]
    minima = MINIMA[r].sum(1)
    affected = ((minima >= 2) & ~FAMILY["linear"][r] & ~FAMILY["rectangle"][r]
                & distinct(acts["main"], acts["linear"]) & distinct(acts["main"], acts["rectangle"]))
    test = delta["both"]
    checks = dict(margin=test["pp"] >= 1.5, spread=test["positive"] >= 8, nontrivial=bool(affected.any()))
    shape_diff = distinct(acts["main"], acts["I"])
    require(not INDEPENDENT[acts["main"][shape_diff]].any(), "unexpected I disagreement")
    gap_signs = np.stack([v["gaps"] for v in delta.values()])
    bound_diff = {}
    opt = integrate(H[r], w, DOSE)
    for name in ("linear", "rectangle", "raw", "motion_first", "residual_first", "C", "I"):
        diff = distinct(acts["main"], acts[name])
        tie = abs(picked(opt, {"a": acts["main"]})["a"] - picked(opt, {"b": acts[name]})["b"]) <= EPS
        bound_diff[name] = dict(quota=int(diff.sum()), tied_main=int((diff & tie).sum()),
                                rows=int((rows[name] != r).sum()) if name in rows else None,
                                members=int(((acts["main"] != acts[name]) & ~diff).sum()))
    return dict(checks=checks, passed=all(checks.values()), delta=delta, rows=STEPS[r].tolist(),
                minimum_hist=np.bincount(minima, minlength=6).tolist(), intersection=np.flatnonzero(affected).tolist(),
                main_mse=float(((t-H[r])**2).mean()), family_size={k: int(v.sum()) for k, v in FAMILY.items()},
                alternatives=bound_diff, action_rates={k: average(s) for k, s in scores.items()},
                oracle_actions={k: a.tolist() for k, a in oracle.items()},
                signed_flips=int(((gap_signs.min(0) < -EPS) & (gap_signs.max(0) > EPS)).sum()),
                variant_cells=int((variability[..., 2] > EPS).sum()),
                selected_variability=variability[np.arange(len(r)), orbit[acts["main"]]].tolist(),
                max_orbit_gap=float(np.max(variability[..., 1]-variability[..., 0])))


def disagreement(a, b, difference, active, flags):
    change = distinct(a, b)
    members = (a != b) & ~change
    obs = ((MASKS[OBS[a]] != MASKS[OBS[b]]) & (active[:, None, :] > 0)).any(-1)
    seen = np.take_along_axis(obs, flags, axis=1)
    win, loss = difference > EPS, difference < -EPS

    def report(q):
        return [int(q.sum()), int((q & win).sum()), int((q & ~win & ~loss).sum()), int((q & loss).sum())]
    return dict(different=report(a != b), quota=report(change), members=report(members),
                observation=report(obs.any(1)), native=report(seen.any(1)), scoring=report(win | loss),
                missed=np.flatnonzero(loss).tolist(), gaps=difference.tolist())


def predict(locked, group, data, start):
    acts, rows = (extract(locked, group, k) for k in ("act", "tab"))
    w, mirror, _, *native = data["weights"]
    y = data["passed"][start:].reshape(-1, 256)
    f = integrate(y, w)
    scores = picked(f, acts)
    reverse = picked(f[:, REORDER[1]], acts)
    physical = picked(integrate(y, mirror), acts)
    init = np.stack([integrate(y[t::3], rate) for t, rate in enumerate(native)], axis=1).reshape(f.shape)
    active = data["nonzero"][start:, :, :8].reshape(-1, 8)
    flags = data["events"][start:, :, ::5][:, :, :, [0, 4, 9]].transpose(0, 2, 1, 3).reshape(-1, 3, 3)
    sampled = flags @ [4, 2, 1]
    comparisons = {}
    for k, a in acts.items():
        if k != "main":
            comparisons[k] = disagreement(acts["main"], a, scores["main"]-scores[k], active, sampled)
    gains = {}
    for name in ("linear", "rectangle"):
        diff = (rows["main"] != rows[name]) & distinct(acts["main"], acts[name])
        gains[name] = dict(count=int(diff.sum()), sum=float((scores["main"]-scores[name])[diff].sum()))
    comparable = [k for k in acts if k != "main"]
    best = max(comparable, key=lambda k: scores[k].mean())
    rev = reverse["main"].mean()-max(reverse[k].mean() for k in ("C", "I"))
    checks = dict(strongest=bool(scores["main"].mean()-scores[best].mean() > EPS),
                  reverse=bool(rev > EPS), strict=all(q["sum"] > EPS for q in gains.values()))
    main = acts["main"]
    diff_i = distinct(main, acts["I"])
    require(not INDEPENDENT[main[diff_i]].any(), "I disagreement in an allowed common optimum")
    groups = {k: average(v) for k, v in (("original", scores), ("reverse", reverse), ("physical", physical),
              ("native", picked(init, acts)), ("members", picked(integrate(tables(y, DOSE), w, DOSE), acts)))}
    return dict(checks=checks, passed=all(checks.values()), comparisons=comparisons, strict=gains,
                best=best, leader_delta_pp=float(100*(scores["main"].mean()-scores[best].mean())),
                branch_310=int(diff_i.sum()), reverse_pp=float(100*rev), rates=groups,
                scores={k: v.tolist() for k, v in scores.items()},
                error=max(float(locked[group+"_diff_"+k].max()) for k in ("direct", "loss", "dose")))


def run(root, job):
    check_space()
    data, x = prepared(root)
    true = data["rates"].reshape(-1, 25)
    y = data["passed"].astype(float)
    loss = np.where(data["failed"], 1., data["mse"])
    out = root / "jobs" / f"offline-frontier-{job}.npz"
    sha = write_lock(out, true, x, y, loss, data["weights"], data["samples"])
    locked = readback(out, sha)
    a1 = mechanism(locked, y.reshape(-1, 256), true, data["weights"][0])
    a2 = predict(locked, "all", data, 0)
    sensitivity = predict(locked, "excluding", data, 5)
    return dict(decision=a1["passed"] and a2["passed"], a1=a1, a2=a2, excluding=sensitivity,
                coefficients=out.name, sha256=sha, samples=locked["samples"].tolist())
