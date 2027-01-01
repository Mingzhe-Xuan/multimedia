import numpy as np
import pytest

from .direction import (PATHS, MIX, EPS, blend, fold, labels, learn, normalized,
                        opportunity, validate_lock)


def test_tie_signs_and_early_action():
    q = np.ones((3, 2))
    u, stats = normalized(q, q+1)
    assert (u == 1).all() and (stats[1] == 1).all()
    base = np.array([0., EPS, 1.5*EPS])
    assert (blend(base, np.ones((3, 2)), 0.)[:, 0] > 0).tolist() == [False, False, True]
    x = np.array([[1., -1.]])
    assert np.array_equal(blend(np.zeros(1), x, 1.) > 0, x > 0)


def test_effect_views_and_prefix():
    p = np.broadcast_to(PATHS, (4, 3, 6, 32, 5)).astype(bool)
    result = labels(p)
    assert np.allclose(result[..., 0], 1/np.arange(5, 0, -1))
    assert np.allclose(result[..., 1], 1.)
    # First change must be kept. A better path before the changed prefix is ineligible.
    c = np.zeros((3, 32), int)
    c[0, [1, 5, 6, 13, 18]] = [10, 2, 7, 15, 11]
    c[1, [0, 28, 29]] = [12, 3, 8]
    r = opportunity(np.array([5, 29, 7]), np.array([1, 28, 7]), c)
    assert r["same"] == 1 and r["gap"] == -3 and r["upper"] == 2
    assert r["individual"] == [-3, 5, 0] and r["first"] == [3, 5, 6]


def test_nested_isolation():
    rng = np.random.default_rng(29)
    x = rng.normal(size=(5, 3, 5, 4))
    q = rng.normal(size=(5, 3, 5, len(MIX)))
    p = np.broadcast_to(PATHS, (5, 3, 6, 32, 5)).astype(bool)
    p ^= rng.random((5, 3, 6, 1, 5)) < .5
    row = fold(x, q, p, 3)
    p[3] = ~p[3]
    new = fold(x, q, p, 3)
    for k in row:
        assert np.array_equal(row[k], new[k])
    for i, source in enumerate(row["train"]):
        assert source not in row["inner_train"][i] and 3 not in row["inner_train"][i]
    assert row["coef_joint"].shape == (5, 46)


def test_null_choice_lock():
    rng = np.random.default_rng(2)
    p = np.zeros((4, 3, 6, 32, 5), bool)
    d = rng.random((4, 15, 10, 6, 2))
    a = dict(feature=rng.random((4, 15, 4)), d=d, explicit=d, rough=d[:, :, 0, 0],
             reference_rough=d[:, :, 0, 0], energy=d[:, :, 1, 0],
             methods=np.array(["aligned", "rotated", "shifted", "angular", "endpoint", "gradient"]))
    log = learn(a, p)
    assert not log["levels"].any() and not log["ids"].any()
    validate_lock(log, np.zeros((4, 3), int))
    log["ids"][0, 0, 0] = 1
    with pytest.raises(ValueError):
        validate_lock(log, np.zeros((4, 3), int))
