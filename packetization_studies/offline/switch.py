"""024. Train each development decision on other sources and score intact causal paths."""
from hashlib import sha256
import numpy as np

from packetization.metrics import bootstrap
from packetization_studies.audit import require
from packetization_studies.leaderboard.activation import extend, first_max
from packetization_studies.leaderboard.data import (CHANNELS, NAMES, audit, check_pairs,
                                                    panels, pick)
from packetization_studies.leaderboard.schedules import schedules
from . import aligned, load_controls
from .prefix_fit import ridge


PATHS = np.array(list(np.ndindex((2,)*5)))
GROUPS = ((1, 1), (0, 0), (1, 0), (0, 1))
EPS = 1e-12
NAMES24 = ("joint", "direct", "noJ", "reverse", "G00", "G10", "G01",
           "shrink", "instant", "nohistory", "backward")
OPEN = dict(all32=np.arange(32), endpoints=np.array([0, 31]), onechange=2**np.arange(6)-1)


def contrasts(y, t):
    """Outcomes [windows, replicates, paths, time]. t is zero based."""
    n, r = y.shape[:2]
    q = 2**(4-t)
    if t == 0:
        v = y.mean((1, 3)).reshape(n, 2, q).mean(-1)
        effect = v[:, 1:]-v[:, :1]
        return effect, np.zeros((n, 1, 4)), np.zeros_like(effect), np.zeros_like(effect), effect
    h = 2**(t-1)
    block = y.reshape(n, r, h, 4, q, 5)
    dd, dc, cd, cc = np.moveaxis(block[..., t:].mean(-1), 3, 0)
    left, right = dc-dd, cc-cd
    delta = left-right
    prev = block[..., t-1]
    for a in (0, 2):
        require(np.all(prev[:, :, :, a:a+2] == prev[:, :, :, a:a+1, :1]), "future changed prefix")
    groups = np.stack([(prev[..., 0, :] == a) & (prev[..., 2, :] == b) for a, b in GROUPS], -1)
    layer = (groups*delta[..., None]).mean((1, 3))
    common = groups[..., 0].mean((1, 3))
    M = ((left+right)*.5).mean((1, 3))
    I = delta.mean((1, 3))
    require(np.max(abs(layer.sum(-1)-I)) < 1e-12, "missing stratum")
    diff = np.stack([left, right], 3).mean((1, 4)).reshape(n, h*2)
    return M, layer, I, common, diff


def design(features, train):
    # A held-out source supplies neither cutpoints nor historical inputs for training.
    values = np.sort(features[train].reshape(-1, 4), axis=0)
    cuts = values[(np.arange(1, 8)*len(values)+7)//8-1]
    levels = (features[..., None, :] > cuts).sum(-2)
    windows = features.reshape(-1, 5, 4)
    x = [np.concatenate((windows[:, t], levels.reshape(-1, 5, 4)[:, :t].reshape(len(windows), 4*t)), 1)
         for t in range(5)]
    return x, cuts


def fit_fold(feature, outcomes, hold, archive):
    n = len(feature)
    train = np.flatnonzero(np.arange(n) != hold)
    rows = (3*train[:, None]+np.arange(3)).ravel()
    test = 3*hold+np.arange(3)
    y = outcomes[rows]
    x, cuts = design(feature, train)
    archive.update(train=train, cuts=cuts, held_input=feature[hold])
    steps, error = {}, 0.

    def fit(tag, matrix, labels):
        pred, coeff = ridge(matrix[rows], labels, np.ones((1, len(rows))), matrix)
        for k, u in coeff.items():
            archive[f"{tag}_{k}"] = u[0]
        return pred[0]

    # For each prefix, a leaf ID after decisions at later positions, learned on this fold.
    follow = np.broadcast_to(np.arange(32), (len(rows), 32))
    return_by_path = y.mean(1)
    for t in range(4, -1, -1):
        nprev = 2**t
        length = 5-t
        M, layer, I, common, direct = contrasts(y, t)
        h = M.shape[1]
        immediate = return_by_path[..., t].reshape(len(rows), nprev, 2, -1).mean(-1)
        future = np.take_along_axis(return_by_path[..., t:].mean(-1), follow, 1)
        later = (future[:, 1::2]-future[:, ::2])
        target = np.column_stack((M, I, layer.reshape(len(rows), -1), direct,
                                  immediate[..., 1]-immediate[..., 0], later))
        raw = fit(f"step{t}", x[t], target)
        archive[f"input{t}"] = x[t][test]
        m, all_i, restricted, full, now, backward = np.split(
            raw, [h, 2*h, 6*h, 6*h+nprev, 6*h+2*nprev], axis=1)
        shrink = common.mean(0)
        archive[f"coverage{t}"] = shrink
        sign = np.array([0.]) if not t else np.tile([1., -1.], h)

        def expand(a):
            return a if t == 0 else np.repeat(a, 2, axis=1)

        def score(a):
            return expand(m)+.5*sign*expand(a)

        error = max(error, float(np.max(abs(full-score(all_i)))))
        require(error <= 1e-10, "direct prefix regression identity")
        g11, g00, g10, g01 = np.moveaxis(restricted.reshape(len(raw), h, 4), 2, 0)
        nohist = fit(f"history{t}", x[t][:, :4], direct.mean(1, keepdims=True))
        steps[t] = np.stack([score(g11), full, expand(m), score(-g11), score(g00), score(g10),
                             score(g01), score(all_i*shrink), now, np.broadcast_to(nohist, full.shape),
                             backward])[:, test]
        archive[f"scores{t}"] = steps[t]
        chosen = 2*np.arange(nprev)+(backward[rows] > EPS)
        follow = np.take_along_axis(follow, chosen, 1)

    loc = np.zeros((len(NAMES24), 3), dtype=np.int64)
    for t in range(5):
        delta = np.take_along_axis(steps[t], loc[..., None], 2)[..., 0]
        loc = 2*loc+(delta > EPS)
    result = dict(zip(NAMES24, loc))
    fitted = fit("open", x[0], return_by_path.mean(2))[test]
    archive["open_scores"] = fitted
    for name, subset in OPEN.items():
        result[name] = subset[first_max(fitted[:, subset])]
    return result, error


def learn(feature, outcome):
    require(feature.shape == (25, 15, 4) and outcome.shape == (75, 6, 32, 5), "incomplete panel")
    results, archive, errors = [], [], []
    for hold in range(len(feature)):
        data = {}
        choice, residual = fit_fold(feature, outcome, hold, data)
        results.append(choice)
        errors.append(residual)
        archive.append(data)
    chosen = {k: np.stack([result[k] for result in results]) for k in results[0]}
    saved = {k: np.stack([fold[k] for fold in archive]) for k in archive[0]}
    return chosen, saved, float(max(errors))


def possible(a, b):
    changed = PATHS[a] != PATHS[b]
    lengths = np.where(changed.any(-1), 5-changed.argmax(-1), 0)
    return dict(frames=int(3*lengths.sum()), windows=int((lengths > 0).sum()),
                first=np.bincount(6-lengths.ravel(), minlength=7)[1:].tolist())

def breakdown(x, held):
    """Cross-tabs are diagnostic only. Equal suffix weights within each decision time."""
    y = x["passed"][..., x["indices"]].reshape(75, 3, 32, 5)
    ratio = (x["raw"][..., x["indices"]]/x["clean"].reshape(25, 3, 1, 1, 5)).reshape(y.shape)
    got = x["main_received"].reshape(25, 3, 3, 5).swapaxes(1, 2).reshape(75, 3, 5)
    ev = x["events"].reshape(25, 3, 3, 5, 11).swapaxes(1, 2).reshape(75, 3, 5, 11)
    loss = (~ev[..., :10]).sum(-1)
    high = (np.argsort(np.argsort(x["profiles"], 0, kind="stable"), 0, kind="stable") >= 12)
    bins = {}
    times = []
    for t in range(1, 5):
        n, q = 2**(t-1), 2**(4-t)
        shape = (75, 3, n, 4, q, 5)
        a = y.reshape(shape)
        dd, dc, cd, cc = np.moveaxis(a[..., t:].mean(-1), 3, 0)
        delta = (dc-dd)-(cc-cd)
        prev = a[..., t-1]
        d, c = prev[..., 0, :], prev[..., 2, :]
        selected = (held.ravel() >> (6-t))[:, None, None, None] == np.arange(n)[None, None, :, None]
        m = ratio.reshape(shape)[..., t-1]
        cross = (dc-dd)*(cc-cd) < 0
        mask = d & c
        time = dict(t=t+1, reached=float((mask*delta*np.broadcast_to(selected, delta.shape)).mean()*n),
                    reached_n=int(selected.sum()), reached_I=float((delta*selected).mean()*n),
                    suffix=[float((mask[..., j]*delta[..., j]).mean()) for j in (0, -1)])
        time["strata"] = []
        for p, r in GROUPS:
            group = (d == p) & (c == r)
            time["strata"].append([int(group[..., 0].sum()), int((group & cross).sum()),
                                   int(group.sum()), float((group*delta).mean()),
                                   float(delta[group].mean()) if group.any() else None])
        times.append(time)
        for key, field in dict(core=2*got[..., t-1]+got[..., t],
                               refresh=2*ev[..., t-1, 10]+ev[..., t, 10],
                               previous=loss[..., t-1], current=loss[..., t],
                               spatial=high[:, 0].repeat(3)[:, None],
                               temporal=high[:, 1].repeat(3)[:, None],
                               sign=np.sign(m[..., 0, :]-m[..., 2, :])).items():
            field = np.broadcast_to(field[..., None, None] if field.ndim == 2 else field, mask.shape)
            for val in np.unique(field):
                label = key+"_"+str(int(val))
                ix = field == val
                z = ix & mask
                old = bins.setdefault(label, np.zeros(6))
                old += [ix.sum(), z.sum(), (z & cross).sum(), delta[ix].sum(), delta[z].sum(),
                        ((dc-dd > 0) & (cc-cd < 0) & z).sum()]
    return dict(times=times, bins={k: v.tolist() for k, v in bins.items()})


def assess(scores, choice, upper, profiles):
    method = "024/joint·C0"
    mirror = "024/joint·C1"
    # Keep the mirror of the proposed method as an ablation only.
    refs = sorted(set(scores)-{method, mirror})
    total = {k: int(a.sum()) for k, a in scores.items()}
    n = max(total[k] for k in refs)
    top = [k for k in refs if total[k] == n]
    repeated = {k: (scores[method].astype(int)-scores[k]).sum((0, 2)).tolist() for k in top}
    by_source = np.stack([scores[k].sum((1, 2)) for k in (method, *refs)])
    interval = bootstrap(by_source*100/45, method, refs)
    loo = by_source.sum(1, keepdims=True)-by_source
    changes = np.diff(PATHS[choice["joint"]], axis=-1)
    switched = int((changes != 0).any((1, 2)).sum())
    gaps = {k: possible(choice["joint"], choice[k]) for k in ("direct", "noJ")}
    checks = dict(disagreement=min(g["frames"] for g in gaps.values()) >= 57,
                  switches=switched >= 5, upper=upper-n >= 57, score=total[method]-n >= 23,
                  repeat=all(sum(v > 0 for v in a) >= 2 for a in repeated.values()),
                  mirror=all(total[mirror] > total["024/"+k+"·C1"] for k in gaps))
    by_group = {}
    for d, name in enumerate(("spatial", "temporal")):
        order = np.argsort(profiles[:, d], kind="stable")
        for label, ix in [("low", order[:12]), ("high", order[12:])]:
            counts = by_source[:, ix].sum(1)
            j = int(np.argmax(counts[1:]))
            by_group[name+"_"+label] = [int(counts[0]), refs[j], int(counts[1+j])]
    return dict(checks=checks, decision=all(checks.values()), totals=total, strongest=top,
                upper=upper, repeated=repeated, interval=interval, groups=by_group,
                sources={k: scores[k].sum((1, 2)).tolist() for k in (method, *top)},
                windows={k: scores[k].reshape(25, 3, 3, 5).sum((0, 1, 3)).tolist() for k in (method, *top)},
                loo=(loo[0]-loo[1:].max(0)).tolist(), gaps=gaps, switches=switched,
                dc=int((changes == 1).sum()), cd=int((changes == -1).sum()),
                returns=int(((changes != 0).sum(-1) > 1).sum()))


def inputs(root):
    folder = root / "reports"
    jobs = root / "jobs"
    v = audit(folder, "quota-check-661", True, (*NAMES, "idea_901"))
    check_pairs(audit(folder, "vid-main-636", True, NAMES), v, NAMES)
    clean, arms = next((u, a) for k, u, a in panels(folder, v, prefix_root=jobs) if k == "iid30")
    ssim = {k: v["ssim"][i, :, CHANNELS.index("iid30")] for i, k in enumerate(v["methods"])}
    trees = schedules(folder, v, clean, arms, ssim, prefix_root=jobs)
    extend(folder, v, clean, arms, ssim)
    meta, z = load_controls(root, "support-652")
    for x, name in zip(trees, ("decision-706", "decision_rev-708")):
        info, original = load_controls(root, name)
        aligned(meta, info)
        require(np.array_equal(x["profiles"], z["profiles"]) and
                all(np.array_equal(x[k], original[k]) for k in original), "unpaired tree")
    return clean, arms, trees


def run(root, job):
    clean, arms, trees = inputs(root)
    parts = [x["passed"][..., x["indices"]].reshape(75, 3, 32, 5) for x in trees]
    upper = int(parts[0].sum((1, 3)).max(1).sum())
    require(upper == 789 and len(arms) == 133, "024 C0 or comparison set changed")
    choice, saved, error = learn(trees[0]["feature"], np.concatenate(parts, 1))
    out = root / "jobs" / f"offline-switch-{job}.npz"
    with out.open("xb") as w:
        np.savez_compressed(w, **saved, **{"path_"+k: a for k, a in choice.items()})
    scores = {k: v <= 2*clean for k, v in arms.items()}
    for side, x in enumerate(trees):
        for key, which in choice.items():
            scores[f"024/{key}·C{side}"] = pick(x["mse"], which) <= 2*clean
    return dict(**assess(scores, choice, upper, trees[0]["profiles"]),
                choices={k: a.tolist() for k, a in choice.items()}, samples=trees[0]["samples"].tolist(),
                details=[breakdown(x, choice["joint"]) for x in trees], equivalence=error,
                coefficients=out.name, sha256=sha256(out.read_bytes()).hexdigest())
