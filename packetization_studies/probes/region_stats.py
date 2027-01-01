"""Spatial response measurements and source-level held-out predictions for 007."""
import numpy as np

from packetization_studies.audit import require

TILES = np.arange(64).reshape(8, 8)
COLOR = ((TILES//8 % 2)*2 + TILES % 2).ravel()
TIMES = (1, 6, 11)
SIMPLE = ("random", "E+", "E-", "V+", "V-", "Z+", "Z-", "EZ+", "EZ-", "full+", "full-")
ORDER = ("H", "L")+SIMPLE+("partial+", "partial-")


def grid(m):
    c, h, w = m.shape
    require(h > 0 and w > 0 and h % 8 == w % 8 == 0, "incompatible tile geometry")
    return m.reshape(c, 8, h//8, 8, w//8).transpose(1, 3, 0, 2, 4).reshape(64, c, h//8, w//8)


def features(motion, residual):
    m = grid(motion.astype(np.float64))
    r = grid(residual)
    require(m.shape[2:] == r.shape[2:], "motion and residual geometry")
    energy = (m*m).sum((1, 2, 3))
    var = sum((np.diff(m, axis=ax)**2).sum((1, 2, 3)) for ax in (2, 3))
    v = np.divide(var, energy, out=np.zeros(64), where=energy != 0)
    return np.column_stack((energy/m[0].size, v, (r != 0).mean((1, 2, 3))))


def ranks(size, *parts):
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(parts)))
    perm = rng.permutation(size)
    result = np.empty(size, np.int64)
    result[perm] = np.arange(size)
    return result


def labels(shape, seed, official_id, frame):
    c, h, w = shape
    require(h % 8 == w % 8 == 0, "incompatible motion geometry")
    tiles = np.empty((64, c*h*w//64), np.int8)
    for i in range(64):
        tiles[i] = 10*COLOR[i]+ranks(tiles.shape[1], seed, official_id, frame, i) % 10
    return tiles.reshape(8, 8, c, h//8, w//8).transpose(2, 0, 3, 1, 4).reshape(shape)


def fit_predict(x, y):
    """Train the quantile cuts inside each fold. The last axis enumerates targets."""
    n = len(x)
    pred = np.empty_like(y, float)
    cuts, tables = [], []
    for i in range(n):
        train = np.arange(n) != i
        q = np.quantile(x[train], [1/3, 2/3], axis=(0, 1, 2), method="linear")
        idx = ((x[..., None, :] > q).sum(-2) @ np.array([9, 3, 1]))
        other = y[train].reshape(n-1, -1, y.shape[-1])
        fallback = other.mean(1).mean(0)
        bins = idx[train].reshape(n-1, -1)
        out = np.empty((27, y.shape[-1]))
        for cell in range(27):
            present = bins == cell
            nonempty = present.any(1)
            out[cell] = fallback
            if nonempty.any():
                weights = present[nonempty].sum(1)
                sums = np.einsum("ij,ijk->ik", present[nonempty], other[nonempty])
                out[cell] = (sums/weights[:, None]).mean(0)
        pred[i] = out[idx[i]]
        tables.append(out)
        cuts.append(q)
    return pred, np.stack(tables), np.stack(cuts)


def normalized(a, m):
    return np.divide(a, m, out=np.zeros_like(a, float), where=m > 0)


def selection(x, y, ids):
    pred, table, cuts = fit_predict(x, y)
    tie = np.array([[ranks(64, 700703, int(s), t) for t in TIMES] for s in ids])
    e, v, z = x.transpose(3, 0, 1, 2)

    def pair(value):
        ranking = np.lexsort((tie, -value), axis=-1)
        return ranking[..., :10], ranking[..., -10:]

    indices = [*pair(pred[..., 0]), np.argsort(tie)[..., :10]]
    for value in (e, v, z, e*z, pred[..., 1], pred[..., 2]):
        indices.extend(pair(value))
    return dict(assignment=np.array(indices), predicted=pred, table=table, cuts=cuts)


def opportunity(lo, hi):
    best = np.sort(hi, axis=-1)[..., -10:].sum(-1)/64
    worst = np.sort(lo, axis=-1)[..., :10].sum(-1)/64
    bad = int((best.mean(-1) < -1e-10).sum())
    return dict(upper=float(best.mean()), lower=float(worst.mean()), impossible=bad,
                stop=bool(best.mean() < .05-1e-10 or worst.mean() > -.05+1e-10 or bad >= 11))


def summarize_arm(y, ids, center, outer, clean, repeat):
    def contribution(field):
        return np.take_along_axis(field[None], ids, axis=-1).sum(-1)/64
    val = contribution(y)
    avg = val.mean((1, 2))
    simple = int(np.argmax(avg[2:2+len(SIMPLE)]))+2
    h, l = val[:2].mean(2)
    loo = (h.sum()-h)/(len(h)-1), (l.sum()-l)/(len(l)-1)
    margin = float(avg[0]-avg[simple])
    both = (val[0] > 0) & (val[1] < 0)
    oracle = opportunity(y, y)
    angle = {k: float(contribution(z)[0].mean()) for k, z in
             (("center", center), ("with_ring", y+outer), ("clean_target", clean))}
    if repeat:
        checks = dict(direction=avg[0] > 0 > avg[1], advantage=margin > 0)
    else:
        checks = dict(extremes=avg[0] >= .05 and avg[1] <= -.05,
                      support=(h > 0).sum() >= 15,
                      stable=loo[0].min() > 0 > loo[1].max(),
                      advantage=margin >= .02, locality=min(angle.values()) > 0,
                      oracle=oracle["upper"] >= avg[simple]+.02)
    require(abs(float(val[0].mean())-float(h.mean())) < 1e-10, "source aggregation")
    return dict(decision=all(checks.values()), checks={k: bool(v) for k, v in checks.items()},
                mean=dict(zip(ORDER, avg.tolist())), best_simple=ORDER[simple], gain=margin,
                available=oracle, locality=angle, positive=int((h > 0).sum()),
                same_frame=int(both.sum()), same_source=int(both.any(1).sum()),
                loo_HL=np.array(loo).tolist(), by_source=val.mean(-1).tolist(),
                both=both.tolist(), by_frame=val.tolist())
