from types import SimpleNamespace

import numpy as np
import pytest
import torch

from packetization.strategies import Spec
from .checker import (ACTIVE, LOSS, SIZE, INTACT, G, X, pieces, materialize, weights, integrate,
                      anchor, neighbors)


def test_iid_and_stationary():
    p = weights()
    assert np.allclose(p[:, 0] @ INTACT, [.8728155, .6690655])
    assert np.allclose(p[:, 1] @ INTACT, .761856)
    assert np.allclose(p[:, 0] @ LOSS, .2)
    assert np.allclose(p[:, 3] @ LOSS[:, 0], 8/15)
    index = LOSS[:, np.searchsorted(G, X)] @ (1 << np.arange(6))
    assert np.allclose(p[0, [0, 1, 3, 4, 5]], p[1, [0, 1, 3, 4, 5]][:, index])
    assert not np.allclose(p[0, 2], p[1, 2, index])
    check = integrate(np.tile(INTACT, (25, 3, 1)), p)
    assert check["numerator"] == 1350 and check["decision"]
    assert np.isclose(check["steady_pp"], 20.375)
    for n, a in zip((2, 3, 4), (.11385, .0899, .0201)):
        y = ((SIZE == n) & ((LOSS if n == 4 else ~LOSS).reshape(64, 2, 3).all(2).any(1)))
        r = integrate(np.tile(y, (25, 3, 1)), p)
        assert np.isclose(r["orbit_pp"], 100*a)
    assert not integrate(np.ones((25, 3, 64), bool), p)["decision"]


@pytest.mark.parametrize("h,w", [(8, 8), (9, 10), (10, 10), (31, 64)])
def test_even_width(h, w):
    s = Spec(((128, h, w), (96, h, w)), 10, 31, 1, "EP5")
    tags = pieces(s)
    g, x = (materialize(s, tags, slots).reshape(224, -1) for slots in (G, X))
    for i in ACTIVE:
        assert np.array_equal(np.bincount(g[i]), np.bincount(x[i]))
    q = h*w//6
    assert (g[ACTIVE, 6*q:] == 4).all()
    for k in range(6):
        ids = g[ACTIVE, :6*q]
        assert np.all(((ids < k) | (ids >= k+5)).sum(0) >= 2)
    stats = neighbors(s, tags, np.ones((4, h, w)))
    assert (stats[INTACT, 0] == stats[INTACT, 2]).all()


def test_fixed_nonmotion():
    f = SimpleNamespace(original=torch.zeros(3, 2, 2), clean=torch.ones(3, 2, 2),
                        geometry=((128, 9, 10), (96, 9, 10)),
                        planes=(np.ones((128, 9, 10)), np.ones((96, 9, 10))),
                        encoded=SimpleNamespace(code=torch.zeros(224*9*10)))
    codec = SimpleNamespace(decode=lambda frame, bits, patch, ref: ref*bits.float().mean())
    row = anchor(codec, f, f.clean, 1)
    assert np.isclose(row["mse"][-1], (1-4/224)**2)
    assert row["error"] == 0
