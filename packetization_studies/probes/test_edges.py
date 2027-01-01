import numpy as np
import pytest
from packetization.strategies import Spec
from .edges import (laws, integrity, report, FLIP, SAME, PSEUDO, tensor_counts, effects,
                    layouts, ACTIVE, POLES, CELLS)


def test_identity():
    w = laws()
    assert w.shape == (4, 3, 16) and np.allclose(w.sum(-1), 1)
    assert np.allclose(w[0, 0, 12]-w[0, 0, 10], .09673588327715756)
    assert not np.allclose(w[2, 0], w[0, 0])
    assert np.allclose(w[1, 0, FLIP], w[1, 0])
    assert np.array_equal(POLES[FLIP], POLES[:, [0, 2, 1, 3]])
    m = np.full((12, 3, 6, 16), 3.)
    m[:, :, 0, 12] = 1
    m[:, :, 1] = m[:, :, 0, FLIP]
    m[:, :, 2, SAME] = m[:, :, 0, SAME]
    x = dict(mse=m, passed=m < 2, clean=np.ones((12, 3)), source_ids=np.arange(12))
    out = report(x, "", w)
    assert np.isclose(out["pp"][0][0], 100*.09673588327715756)
    assert out["groups"][0] == [0, 0, 0.] and out["pseudo"] == 0
    assert abs(effects(x["passed"], w)[1].mean(0)[0]) < 1e-10
    m[0, 0, 1, 10] = 3
    with pytest.raises((ValueError, RuntimeError, AssertionError)):
        integrity(m)


@pytest.mark.parametrize("n", [8, 18, 127])
def test_labels_and_accounting(n):
    s = Spec(((128, 1, n), (96, 1, n)), 10, 384, 1, "EP6")
    labels = ACTIVE < 128
    assert PSEUDO.sum() == labels.sum() == 11 and not np.array_equal(PSEUDO, labels)
    grid = np.arange(224*n).reshape(224, n).astype(float)
    x = np.zeros_like(grid)
    x[ACTIVE] = grid[ACTIVE]+1
    a, b = layouts(s), layouts(s, labels=PSEUDO)
    m = tensor_counts(x, np.concatenate([a, b]))
    assert np.array_equal(m[:4, :, 0].sum(1), m[4:, :, 0].sum(1))
    assert np.all(m[:, :, 0].sum((1, 2)) == 34*n)
    for u, v in zip(a, b):
        for pl in [slice(0, 128*n), slice(128*n, None)]:
            assert np.array_equal(np.bincount(u[pl]), np.bincount(v[pl]))
    clean = np.ones((16, 10), bool)
    clean[:, [0, 1, 8, 9]] = POLES
    hit = np.einsum("agbt,kt->agbk", m, clean[CELLS].astype(float))
    assert np.array_equal(hit[0, ..., :2].sum(-1), hit[0, ..., 2:].sum(-1))
