"""Nested source-wise calibration for 029, on paired GRACE development prefixes."""
import numpy as np

from packetization_studies.audit import require
from .prefix_fit import ridge
from .switch import PATHS, contrasts, EPS

MIX = ("aligned", "rotated", "shifted", "angular", "endpoint", "energy", "rough", "negative", "gradient")
LINEAR = ("direct", "instant", "joint", "grad_direct")
METHODS = (*MIX, *LINEAR, "nohistory")
GRID = np.arange(65)/64
WEIGHT = np.array([16, 8, 4, 2, 1])


def covariates(a, explicit=False):
    d = a["explicit" if explicit else "d"][..., 0]
    rough = a["reference_rough" if explicit else "rough"][..., 0]
    v = np.log1p(d.mean(2))
    energy = np.log1p(a["energy"][..., 0])
    signals = np.stack((*np.moveaxis(v[..., :5], 2, 0), energy, np.log1p(rough),
                        -v[..., 0], v[..., 5]), -1)
    require(np.isfinite(signals).all() and a["methods"].tolist() ==
            ["aligned", "rotated", "shifted", "angular", "endpoint", "gradient"], "bad signals")
    return signals.reshape(-1, 3, 5, len(MIX))


def labels(paths):
    n = len(paths)
    points = []
    for t in range(5):
        y = paths.reshape(n*3, 6, 32, 5)
        val = contrasts(y, t)[-1].mean(1)
        now = y[..., t].mean(1).reshape(n*3, 2**t, 2, -1).mean((1, 3))
        points.append(np.stack([val, now[:, 1]-now[:, 0]], -1))
    return np.stack(points, 1).reshape(n, 3, 5, 2)


def normalized(q, test):
    mu = q.mean(0)
    sd = np.where(np.ptp(q, axis=0) > 0, q.std(0), 1.)
    require((sd > 0).all(), "invalid scale")
    return (test-mu)/sd, np.stack((mu, sd))


def blend(base, u, lam):
    return (1-lam)*(base[..., None]-EPS)+.10*lam*u


def fit(x, y, query):
    out, coeff = ridge(x, y, np.ones((1, len(x))), query[None])
    saved = np.concatenate((coeff["mean"].ravel(), coeff["scale"].ravel(), coeff["intercept"].ravel(),
                            coeff["slope"].ravel()))
    return out[0], saved


def baseline(x, q, y, train, hold):
    fitted = []
    for t in range(5):
        b, coefficients = fit(x[train, :, t].reshape(-1, 4), y[train, :, t, 0].reshape(-1, 1), x[hold, :, t])
        u, scale = normalized(q[train, :, t].reshape(-1, len(MIX)), q[hold, :, t])
        fitted.append((b[:, 0], u, coefficients, scale))
    return tuple(np.stack(a, axis=0) for a in zip(*fitted))


def direct(x, q, y, train, hold):
    # The common alternative uses exactly seven specified proxy columns.
    saved = {}
    predictions = []
    for key, cols in (("direct", [0]), ("joint", list(range(7))), ("grad_direct", [8])):
        data = np.concatenate((x, q[..., cols]), axis=-1)
        terms = []
        for t in range(5):
            a, coef = fit(data[train, :, t].reshape(-1, data.shape[-1]),
                          y[train, :, t].reshape(-1, 2), data[hold, :, t])
            terms.append((a, coef))
        saved["coef_"+key] = np.stack([v for _, v in terms])
        raw = np.stack([u for u, _ in terms])
        predictions.append(raw if key == "direct" else raw[..., :1])
    return np.concatenate(predictions, -1), saved


def tune(x, q, y, totals, train, log):
    counts = np.zeros((len(GRID), len(MIX)), dtype=np.int64)
    trace = []
    for hold in train:
        inner = train[train != hold]
        b, u, coef, scale = baseline(x, q, y, inner, hold)
        pct = blend(b[None], u[None], GRID[:, None, None, None])
        actions = np.einsum("ltna,t->lna", pct > 0, WEIGHT)
        counts += totals[hold][np.arange(3)[:, None], actions].sum(1)
        trace.append((inner, coef, scale, b, u))
    for name, attr in zip(("train", "coef", "scale", "base", "standard"), zip(*trace)):
        log["inner_"+name] = np.stack(attr)
    log["counts"] = counts
    return counts.argmax(0)


def fold(x, q, paths, hold):
    n = len(x)
    train = np.delete(np.arange(n), hold)
    # Construct outcomes only on training inputs. Positions are preserved for source indexing.
    y = np.zeros((n, 3, 5, 2))
    totals = np.zeros((n, 3, 32), dtype=np.int64)
    y[train] = labels(paths[train])
    totals[train] = paths[train].sum((2, 4))
    log = dict(train=train)
    chosen = tune(x, q, y, totals, train, log)
    b, u, base_coef, scale = baseline(x, q, y, train, hold)
    primary = blend(b, u, GRID[chosen])
    pred, extra = direct(x, q, y, train, hold)
    scores = np.concatenate((primary, pred-EPS, b[..., None]-EPS), -1)
    require(np.isfinite(scores).all(), "invalid decision")
    ids = np.einsum("tnk,t->kn", scores > 0, WEIGHT)
    return dict(**log, **extra, levels=chosen, raw=b, u=u, base_coef=base_coef, scale=scale,
                scores=scores, ids=ids)


def learn(a, paths):
    x = a["feature"].reshape(-1, 3, 5, 4)
    q, explicit = covariates(a), covariates(a, True)
    require(np.max(abs(q-explicit)) < 1e-8, "different signal")
    require(paths.shape == (len(x), 3, 6, 32, 5), "unexpected path panel")
    output = []
    for hold in range(len(x)):
        fit = fold(x, q, paths, hold)
        alt = paths.copy()
        alt[hold] = ~alt[hold]
        replay = fold(x, q, alt, hold)
        require(all(np.array_equal(replay[k], fit[k]) for k in fit), "labels leaked")
        crosscheck = fold(x, explicit, paths, hold)
        require(np.array_equal(crosscheck["ids"], fit["ids"]) and
                np.array_equal(crosscheck["levels"], fit["levels"]), "reference action drift")
        output.append(fit)
    saved = {k: np.stack([r[k] for r in output]) for k in output[0]}
    saved.update(methods=np.array(METHODS), signals=q, explicit=explicit)
    return saved


def opportunity(a, b, counts):
    a, b = a.ravel(), b.ravel()
    require(counts.shape == (len(a), 32) and len(a) == len(b), "bad schedule counts")
    same = a == b
    cut = np.where(same, 5, (PATHS[a] != PATHS[b]).argmax(1))
    shift = np.maximum(0, 4-cut)[:, None]
    mask = (np.arange(32) >> shift) == (a[:, None] >> shift)
    row = np.arange(len(a))
    delta = counts[row, a]-counts[row, b]
    best = np.where(mask, counts, -1).max(1)
    bound = best-counts[row, b]
    require(np.all(bound >= delta) and not bound[same].any(), "incorrect prefix restriction")
    return dict(same=int(same.sum()), tied=int((~same & (delta == 0)).sum()),
                wins=int((delta > 0).sum()), losses=int((delta < 0).sum()),
                gap=int(delta.sum()), upper=int(bound.sum()), first=(cut+1).tolist(),
                by_source=delta.reshape(-1, 3).sum(1).tolist(), individual=bound.tolist())


def read_data(root):
    from packetization_studies.leaderboard.policies import decisions
    from packetization_studies.probes.textures import validate
    from . import aligned, load_controls
    from .switch import inputs
    clean, arms, trees = inputs(root)
    history = decisions(root/"reports", trees, clean, arms, {}, job_root=root/"jobs")
    m, a = load_controls(root, "textures-740")
    n, anchors = load_controls(root, "texture-734")
    prior, _ = load_controls(root, "decision-706")
    aligned(m, n)
    aligned(m, prior)
    validate(a, anchors, trees)
    values = [x["passed"][..., x["indices"]].reshape(25, 3, 3, 32, 5) for x in trees]
    paths = np.concatenate(values, 2)
    totals = paths.sum((2, 4))
    require([int(v.sum()) for v in (values[0][..., 0, :], values[0][..., -1, :],
            values[1][..., -1, :])] == [504, 486, 460] and
            values[0].sum((2, 4)).max(-1).sum() == 789 and totals.shape == (25, 3, 32),
            "024 path scores changed")
    return a, paths, trees, history, clean, arms


def validate_lock(log, expected):
    records = log["ids"]
    require(np.array_equal(records[:, -1], expected), "nohistory did not replay")
    require(np.array_equal(log["levels"], log["counts"].argmax(1)), "wrong calibration grid")
    s = np.einsum("ntwk,t->nkw", log["scores"] > 0, WEIGHT)
    require(np.array_equal(records, s), "invalid score decisions")
    return {k: records[:, j] for j, k in enumerate(METHODS)}


def run(root, job):
    from packetization.metrics import bootstrap
    from packetization_studies.audit import digest
    from packetization_studies.leaderboard.data import pick
    a, paths, trees, history, clean, arms = read_data(root)
    log = learn(a, paths)
    name = root/"jobs"/f"offline-direction-{job}.npz"
    with name.open("xb") as f:
        np.savez_compressed(f, **log, samples=a["samples"], header=a["choice"],
                            layout_sha=a["layout_sha"], events=a["events"], seed=a["seed"])
    sha = digest(name)
    print("LOCKED", name.name, sha, flush=True)
    with np.load(name, allow_pickle=False) as f:
        actions = validate_lock(dict(f), history["choices"]["nohistory"])
    require(digest(name) == sha, "changed decisions")
    counts = paths[:, :, :3].sum((2, 4)).reshape(75, 32)
    candidate = actions["aligned"]
    possible = {k: opportunity(candidate, b, counts) for k, b in actions.items() if k != "aligned"}
    available = {k: v <= 2*clean for k, v in arms.items()}
    for k, choice in actions.items():
        for side, x in enumerate(trees):
            flag = pick(x["mse"], choice) <= 2*clean
            if k == "nohistory":
                require(np.array_equal(flag, available[f"024/nohistory·C{side}"]), "baseline drift")
            else:
                available[f"029/{k}·C{side}"] = flag
    main, reverse = "029/aligned·C0", "029/aligned·C1"
    scores = {k: int(v.sum()) for k, v in available.items()}
    opponents = [k for k in scores if k not in (main, reverse)]
    best = max(opponents, key=lambda k: scores[k])
    delta = available[main].astype(int)-available[best]
    mirror = [f"029/{k}·C1" for k in ("rotated", "shifted", "direct")] + ["024/nohistory·C1"]
    ci = bootstrap(np.stack([available[k].mean((1, 2))*100 for k in [main, *opponents]]), main, opponents)
    keep = [k for k in possible if k not in ("gradient", "grad_direct")]
    checks = dict(bound=all(possible[k]["upper"] >= 57 for k in keep),
                  enough=scores[main]-scores[best] >= 57, ci=bool(ci["ci95_pp"][0] > 0),
                  mirrored=all(scores[reverse] > scores[k] for k in mirror))
    split = {}
    for j, key in enumerate(("space", "time")):
        ids = np.argsort(a["profiles"][:, j], kind="stable")
        split[key] = [[int(available[k][group].sum()) for k in (main, best)] for group in (ids[:12], ids[12:])]
    return dict(decision=all(checks.values()), checks=checks, best=best, interval=ci, totals=scores,
                opportunities=possible, split=split, delta_source=delta.sum((1, 2)).tolist(),
                delta_repeat=delta.sum((0, 2)).tolist(), delta_time=delta.reshape(-1, 5).sum(0).tolist(),
                drop=(delta.sum()-delta.sum((1, 2))).tolist(), levels=log["levels"].tolist(),
                choices={k: v.tolist() for k, v in actions.items()}, coefficients=name.name,
                sha256=sha, samples=a["samples"].tolist())
