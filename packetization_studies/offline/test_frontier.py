from itertools import permutations

import numpy as np
import pytest

from packetization_studies.probes.boundary import weights
from .frontier_grid import (check_space, project, ACTIONS, BITS, DOSE, FAKE, FAMILY, H, MASKS,
                            MINIMA, OBS, QUOTA, REORDER, scrambled, winner, tables,
                            orbits, integrate, choose, INDEPENDENT, COMMON)
from .frontier_fit import fit_fold, write_lock
from .frontier import mechanism, readback, predict


def test_grid_and_priority_sets():
    check_space()
    assert len(H) == 252 and FAMILY["rectangle"].sum() == 26
    assert FAMILY["motion_first"].sum() == FAMILY["residual_first"].sum()
    assert np.all(MINIMA[FAMILY["rectangle"]].sum(-1) <= 1)
    assert np.array_equal(project(H, FAMILY["main"]), np.arange(len(H)))
    tie = np.full((1, 25), .5)
    assert project(tie, FAMILY["main"])[0] == 0
    three = np.eye(5)[::-1]
    test = np.maximum.accumulate(np.maximum.accumulate(three, axis=0), axis=1)
    j = project(test.reshape(1, 25), FAMILY["main"])[0]
    assert FAMILY["linear"][j] and not FAMILY["rectangle"][j]
    assert MINIMA[j].sum() == 5
    test[2, 2] = 0
    j = project(test.reshape(1, 25), FAMILY["main"])[0]
    assert not FAMILY["linear"][j] and not FAMILY["rectangle"][j]
    assert not FAMILY["motion_first"][j] and not FAMILY["residual_first"][j]
    assert np.all((QUOTA[~INDEPENDENT] == 3).any((1, 2)))


def test_actions_and_ties():
    assert np.array_equal(MASKS[OBS], BITS[:, ACTIONS].transpose(1, 0, 2))
    assert np.array_equal(ACTIONS[REORDER[1]], ACTIONS[:, [3, 2, 1, 0, 7, 6, 5, 4]])
    w = weights()[0]
    assert np.ptp(scrambled(w)[[1, 2, 4]]) < 1e-13
    for cell in (DOSE, FAKE):
        assert winner(np.zeros((1, 6561)))[0] == 0
        assert choose(np.zeros((1, 25)), w, cell=cell)[0][0] == 0
    f = np.zeros((1, 6561))
    f[0, 1] = 9e-13
    assert winner(f)[0] == 0 and winner(f, secondary=3*f)[0] == 1
    assert winner(3*f, COMMON)[0] == 0


def test_full_relabeling_average():
    rng = np.random.default_rng(728)
    y = rng.integers(0, 2, size=(3, 256))
    w = weights()[0]
    f = integrate(y, w)
    avg = integrate(tables(y, DOSE), w, DOSE)
    groups, ids = orbits(f, avg)
    p = list(permutations(range(4)))
    for k in (0, 1771, 4321):
        actions = np.array([[*ACTIONS[k, list(i)], *ACTIONS[k, 4+np.array(j)]] for i in p for j in p])
        values = f[:, actions @ (3**np.arange(7, -1, -1))]
        assert values.shape == (3, 576)
        np.testing.assert_allclose(avg[:, k], values.mean(1))
        np.testing.assert_allclose(groups[:, ids[k], 2], values.std(1), atol=1e-12)


def test_blind_regression_and_seal(tmp_path):
    n = 4
    rng = np.random.default_rng(725)
    x = rng.normal(size=(n, 3, 4))
    x[:, :, -1] = 1
    y = rng.integers(0, 2, size=(n, 3, 256)).astype(float)
    loss = 1-y
    w = weights()
    one = fit_fold(x, y, loss, np.arange(n), 1, w[0], w[2])
    alt = y.copy()
    alt[1] = 1-y[1]
    two = fit_fold(x, alt, 1-alt, np.arange(n), 1, w[0], w[2])
    for k in one:
        assert np.array_equal(one[k], two[k])
    assert one["scale"][-1] == 1 and 1 not in one["train"]
    y = np.ones((7, 3, 256))
    x = np.ones((7, 3, 4))
    t = tables(y.reshape(-1, 256), DOSE)
    out = tmp_path / "lock.npz"
    sha = write_lock(out, t, x, y, 1-y, w, np.arange(7))
    lock = readback(out, sha)
    answer = mechanism(lock, y.reshape(-1, 256), t, w[0])
    assert not answer["passed"] and answer["delta"]["both"]["positive"] == 0
    data = dict(passed=y, weights=w, nonzero=np.ones((7, 3, 9)), events=np.ones((7, 3, 15, 11), bool))
    assert not predict(lock, "all", data, 0)["passed"]
    assert not predict(lock, "excluding", data, 5)["passed"]
    with pytest.raises(ValueError):
        readback(out, "bad")
