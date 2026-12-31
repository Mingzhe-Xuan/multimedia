"""Source-level fits for the pre-registered two-arm intervention in 006."""
import numpy as np

from packetization_studies.audit import require


def reference(p, length=5):
    return float(np.mean((1-p)**np.arange(1, length+1)))


def features(support):
    s = support["sites"][:, ::5]
    q = []
    for key in ("nonzero", "energy"):
        v = support[key][:, ::5]
        q += [v[..., :128].sum(-1)/s, v[..., 128:].sum(-1)/s]
    values = np.stack(q, -1)
    z = np.stack((support["bpp"][:, ::5], support["clean"][:, ::5],
                  np.broadcast_to(support["profiles"][:, 1, None], s.shape)), -1)
    return (np.log1p(values), np.log1p(values[..., :2].sum(-1)),
            np.log1p(values[..., 2:].sum(-1)), z)


def ridge(x, y, weights, test):
    """Weighted sum of squares. Columns of y use the same design."""
    count = weights.sum(1, keepdims=True)
    require(np.all(count > 0) and np.min(weights) >= 0, "no training sources")
    mu = weights@x/count
    centered = x-mu[:, None]
    sd = np.sqrt((weights[..., None]*centered**2).sum(1)/count)
    hi = np.where(weights[..., None] > 0, x, -np.inf).max(1)
    lo = np.where(weights[..., None] > 0, x, np.inf).min(1)
    sd = np.where((sd == 0) | (hi == lo), 1, sd)
    z = centered/sd[:, None]
    xw = (z*weights[..., None]).transpose(0, 2, 1)
    ym = (weights[..., None]*y).sum(1)/count
    coef = np.linalg.solve(xw@z + 4*np.eye(x.shape[-1]), xw@(y-ym[:, None]))
    pred = ((test-mu[:, None])/sd[:, None])@coef + ym[:, None]
    return pred, dict(mean=mu, scale=sd, intercept=ym, slope=coef)


def cut(x, reward, weights, test):
    """All legal cutpoints using integer C0+C1-2D success counts."""
    batch, n = weights.shape
    require(np.all(weights.sum(1) > 0) and np.min(weights) >= 0, "empty threshold fold")
    delta = np.broadcast_to(np.asarray(reward, dtype=np.int64), weights.shape)
    sent = np.where(weights > 0, x, np.inf)
    order = sent.argsort(axis=1, kind="stable")

    def sorted_rows(v):
        return np.take_along_axis(v, order, axis=1)

    v = sorted_rows(sent)
    left = np.column_stack((np.full(batch, -np.inf), v))
    right = np.column_stack((v, np.full(batch, np.inf)))
    split = left*0.5+right*0.5
    wt = sorted_rows(weights)
    c = np.column_stack((np.zeros(batch, int), wt.cumsum(1)))
    u = np.column_stack((np.zeros(batch, int), (wt*sorted_rows(delta)).cumsum(1)))
    # Greater-than direction first, then ascending split within each direction.
    value = np.concatenate((u[:, -1:]-u, u), 1)
    many = np.concatenate((c[:, -1:]-c, c), 1)
    score = value*(weights.sum(1, keepdims=True)+1)-many
    score[~np.tile(left < right, (1, 2))] = np.iinfo(np.int64).min
    best = score.argmax(1)
    greater = best < n+1
    threshold = split[np.arange(batch), best % (n+1)]
    choose = np.where(greater[:, None], test > threshold[:, None], test < threshold[:, None])
    return choose, threshold, greater


def blind(x, d, p):
    """The caller saves the fitted decisions before loading concentrated outcomes."""
    n = len(x)
    pred = np.empty_like(d, dtype=float)
    folds = []
    for i in range(n):
        train = np.arange(n) != i
        observed = x[train].reshape(-1, x.shape[-1])
        r, params = ridge(observed, d[train].reshape(-1, 1)/15,
                          np.ones((1, len(observed)), int), x[i])
        pred[i] = r[0, :, 0].clip(0, 1)
        folds.append(dict(held=i, **{key: arr[0].tolist() for key, arr in params.items()}))
    return dict(folds=folds, estimate=pred.tolist(), threshold=reference(p),
                choose=(pred < reference(p)).tolist(), channel=p)


DEPLOY = ("one_frame", "energy", "nonzero", "direct")
EXTRA = ("empirical_C", "calibrated_D", "three_frame")
PRIVILEGED = ("source_bpp", "source_clean", "source_temporal")
RULES = ("prefix",) + DEPLOY + EXTRA
ENDPOINTS = ("pooled", "C0", "C1")


def fold(inputs, d, c, p, w, i, extra=False):
    """Leave out a whole source, including every repeated copy of it."""
    train = np.arange(len(d)) != i
    weight = np.repeat(w[:, train], d.shape[1], 1)
    x, nonzero, energy, z = inputs
    y = d[train].ravel()
    reward = (c.sum(0)-2*d)[train].ravel()
    fit = x[train].reshape(len(y), x.shape[-1])
    targets = np.stack((y/15, reward/30), -1)
    pred, info = ridge(fit, targets, weight, x[i])
    estimate = np.clip(pred[..., 0], 0, 1)
    masks = [estimate < reference(p), estimate < 1-p]
    for feature in (energy, nonzero):
        masks.append(cut(feature[train].ravel(), reward, weight, feature[i])[0])
    masks.append(pred[..., 1] > 0)
    c_mean = weight@c.sum(0)[train].ravel() / (30*weight.sum(1))
    masks.append(estimate < c_mean[:, None])
    fitted = ((fit-info["mean"][:, None])/info["scale"][:, None]) @ info["slope"]
    estimated_train = (fitted[..., 0]+info["intercept"][:, :1]).clip(0, 1)
    masks.append(cut(estimated_train, reward, weight, estimate)[0])
    masks.append(estimate < reference(p, 3))
    if extra:
        masks.extend(cut(v[train].ravel(), reward, weight, v[i])[0] for v in z.transpose(2, 0, 1))
    return np.stack(masks, 1)


def choices(inputs, d, c, p):
    n = len(d)
    weights = np.ones((1, n), int)
    return np.stack([fold(inputs, d, c, p, weights, i, True)[0] for i in range(n)], 1)


def resample(n, size=10000, seed=314159):
    gen = np.random.default_rng(seed)
    ids = gen.integers(n, size=(size, n))
    rejected = 0
    while (invalid := (ids == ids[:, :1]).all(1)).any():
        rejected += int(invalid.sum())
        ids[invalid] = gen.integers(n, size=(invalid.sum(), n))
    return (ids[:, :, None] == np.arange(n)).sum(1), rejected


def assign(masks, d, c):
    diff = np.stack((c.mean(0), *c))-d
    return (masks[:, None]*diff+d).sum(-1)


def refit(inputs, d, c, p, weights, batch_size=320):
    """Sum numbers of successes. Never combine endpoints within a window."""
    out = np.zeros((len(weights), len(RULES), 3))
    for lo in range(0, len(weights), batch_size):
        w = weights[lo:lo+batch_size]
        for i in range(len(d)):
            rows = np.flatnonzero(w[:, i])
            if not len(rows):
                continue
            mask = fold(inputs, d, c, p, w[rows], i)
            diff = np.stack((c[:, i].mean(0), *c[:, i]))-d[i]
            wins = (mask[:, :, None, :]*diff+d[i]).sum(-1)
            out[lo+rows] += w[rows, i, None, None]*wins
    return out


def placebo(x, d, c, bpp, p, size=1000):
    """Draw 3 whole-source permutations in each training fold and repetition."""
    gen = np.random.default_rng(6006)
    n = len(d)
    require(n == 25 and bpp.shape == (25, 3), "wrong calibration panel")
    draws = np.array([[np.concatenate([gen.permutation(8)+k for k in (0, 8, 16)])
                       for _ in range(n)] for _ in range(size)])
    gains = np.zeros(size)
    for i in range(n):
        indices = np.flatnonzero(np.arange(n) != i)
        t = indices[np.argsort(bpp[indices].mean(1), kind="stable")]
        target = d[t[draws[:, i]]].reshape(size, 72, 1)/15
        pred, _ = ridge(x[t].reshape(72, -1), target, np.ones((size, 72), int), x[i])
        masks = pred[..., 0] < reference(p)
        gains += np.where(masks, c[:, i].mean(0), d[i]).sum(1)
    return gains
