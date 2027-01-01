import numpy as np
import pytest
from packetization.strategies import Spec
from .neighbor import layouts, partners, weights, gate, ACTIVE, POINTS


@pytest.mark.parametrize("n", range(8, 16))
def test_balance(n):
    s = Spec(((128, 1, n), (96, 1, n)), 10, 297, 1, "EP6")
    a, b = layouts(s), layouts(s, True)
    groups = partners()
    assert len(groups) == len(set(groups.values())) == 34
    assert set(groups).isdisjoint(groups.values())
    assert all((k < 128) == (v < 128) for k, v in groups.items())
    assert np.array_equal(a, layouts(s))
    assert np.all(np.count_nonzero(a != b, axis=1) == 68*(n//8))
    for panel in (a, b):
        for k, ids in enumerate(panel):
            assert np.array_equal(np.bincount(ids), s.sizes)
            z = ids.reshape(224, n)
            for c in ACTIVE:
                target = np.array([[3, 0, 2, 1], [3, 2, 0, 1], [2, 1, 1, 2], [3, 1, 1, 1]])[k]
                if c >= 128:
                    target = target[::-1]
                assert np.array_equal(np.bincount(z[c], minlength=10)[POINTS], (n//8)*target)
        for u, v in zip(a, b):
            for c, d in zip(u.reshape(224, n), v.reshape(224, n)):
                assert np.array_equal(np.bincount(c, minlength=10), np.bincount(d, minlength=10))


def test_equilibrium_contrast():
    w, cut = weights()
    assert np.isclose(w[12]-w[10], .0967358833, rtol=1e-7)
    assert np.isclose(w[12], w[3]) and np.isclose(w[5], w[10])
    y = np.arange(16, dtype=float)**2
    z = y.reshape((2,)*4).swapaxes(1, 2).ravel()
    assert abs((y-z) @ cut) < 1e-12
    assert np.isclose((y-z) @ w, (w[12]-w[10])*(y[12]+y[3]-y[10]-y[5]))
    a = np.zeros((12, 3, 4), bool)
    a.reshape(-1, 4)[:7, 0] = True
    assert not gate(a)["decision"]
    a[4, 0, 1] = True
    assert gate(a)["decision"] and gate(a)["net"] == 8
