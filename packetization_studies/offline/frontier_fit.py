"""Blind training and serialization, without evaluation on the held-out source."""
from hashlib import sha256

import numpy as np

from packetization_studies.audit import require
from .frontier_grid import (COMMON, INDEPENDENT, DOSE, FAKE, choose, controls, tables,
                            integrate, winner)
from .prefix_fit import ridge


def fingerprint(*arrays):
    h = sha256()
    for a in arrays:
        h.update(str((a.shape, a.dtype)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def train(x, target, loss, test, w, iid):
    n, m = len(x), len(test)
    t = tables(target, DOSE)
    f = integrate(target, w)
    bad = integrate(-loss, w)
    lt = integrate(t, w, DOSE)
    labels = np.column_stack((t, tables(target, FAKE), target, -loss))
    pred, params = ridge(x, labels, np.ones((1, n)), test[None])
    raw, fake = pred[0, :, :25], pred[0, :, 25:50]
    z = np.clip(raw, 0., 1.)
    choices, rows = controls(z, w, iid)
    choices["pseudo"], rows["pseudo"] = choose(np.clip(fake, 0., 1.), w, cell=FAKE)
    choices["fixed_table"] = choose(np.tile(t.mean(0), (m, 1)), w)[0]
    choices["fixed"] = winner(np.tile(f.mean(0), (m, 1)))
    saved = {key: val[0] for key, val in params.items()}
    saved.update(training_sha=np.array(fingerprint(x, target, loss)), x=test, pred=pred[0],
                 fixed_table=t.mean(0), clipped=z)
    coef = np.vstack([saved["intercept"], saved["slope"]])
    # Save a factored coefficient matrix and check it against the direct regression
    # of every action. Both uses of the ridge estimator have identical training rows.
    for name, y, block, cell in (("direct", f, slice(50, 306), None),
                                 ("loss", bad, slice(306, 562), None),
                                 ("dose", lt, slice(0, 25), DOSE)):
        raw_pred, full = ridge(x, y, np.ones((1, n)), test[None])
        observed = raw_pred[0]
        coefs = np.vstack([full["intercept"][0], full["slope"][0]])
        errors = [np.max(abs(observed-integrate(pred[0, :, block], w, cell))),
                  np.max(abs(coefs-integrate(coef[:, block], w, cell)))]
        require(max(errors) < 1e-10, "failed linear identity")
        saved["diff_"+name] = np.array(errors)
        saved["direct_sha_"+name] = np.array(fingerprint(coefs, observed))
        if name == "direct":
            choices["direct_C"] = winner(observed, COMMON)
            choices["direct_I"] = winner(observed, INDEPENDENT)
        choices[name] = winner(observed)
        require(np.array_equal(choices[name], winner(integrate(pred[0, :, block], w, cell))),
                "coefficient compression changed action")
    return {**saved, **{"act_"+k: a for k, a in choices.items()}, **{"tab_"+k: a for k, a in rows.items()}}


def fit_fold(x, y, loss, pool, i, w, iid):
    train_ids = pool[pool != i]
    fit = train(x[train_ids].reshape(-1, 4), y[train_ids].reshape(-1, 256),
                loss[train_ids].reshape(-1, 256), x[i], w, iid)
    return dict(train=train_ids, test=np.array(i), **fit)


def folds(x, y, loss, pool, w, iid):
    require(np.array_equal(pool, np.unique(pool)) and x.shape[1:] == (3, 4)
            and y.shape == loss.shape == (len(x), 3, 256), "bad source blocks")
    out = []
    for i in pool:
        row = fit_fold(x, y, loss, pool, i, w, iid)
        masked, blank = y.astype(float), loss.astype(float)
        masked[i], blank[i] = np.nan, np.nan
        replay = fit_fold(x, masked, blank, pool, i, w, iid)
        require(all(np.array_equal(row[k], replay[k]) for k in row), "held source leakage")
        out.append(row)
    return {k: np.stack([r[k] for r in out]) for k in out[0]}


def write_lock(out, true_tables, x, y, loss, weights, names):
    from packetization_studies.audit import digest
    w, _, iid = weights[:3]
    oracle, boundaries = controls(true_tables, w)
    save = {"A1_act_"+k: v for k, v in oracle.items()}
    save.update({"A1_tab_"+k: v for k, v in boundaries.items()})
    for group, start in (("all", 0), ("excluding", 5)):
        pool = np.arange(start, len(x))
        saved = folds(x, y, loss, pool, w, iid)
        save.update({group+"_"+k: v for k, v in saved.items()})
    for k, v in list(save.items()):
        if "_act_" in k:
            require(np.all((0 <= v) & (v < 6561)), "illegal layout word")
            save[k.replace("_act_", "_header_")] = np.stack((v//256, v % 256), -1).astype(np.uint8)
    save.update(samples=names, weights=weights)
    with out.open("xb") as f:
        np.savez_compressed(f, **save)
    sha = digest(out)
    print("LOCKED", out.name, sha, flush=True)
    return sha
