import numpy as np
import pytest

from packetization.strategies import Spec
from .complement import ACTIVE, allocations, ceiling


@pytest.mark.parametrize("h,w", [(4, 6), (24, 32), (24, 40), (48, 80)])
def test_twin_phases(h, w):
    s = Spec(((128, h, w), (96, h, w)), 10, 333, 3, "EP6")
    out = allocations(s)
    assert np.array_equal(out, allocations(s))
    assert all(np.array_equal(np.bincount(row), s.sizes) for row in out)
    z = out.reshape(3, 224, h, w)
    assert np.array_equal(z[:, ACTIVE[0]], z[:, ACTIVE[2]])
    assert (z[:, ACTIVE[0]]+z[:, ACTIVE[1]] == 9).all()
    assert np.all((z[:, ACTIVE[:4]] == 0).sum((2, 3)) == h*w//2)
    assert np.all((z[:, ACTIVE[4:]] >= 1) & (z[:, ACTIVE[4:]] <= 8))
    assert (np.delete(z, ACTIVE[:4], 1) == np.delete(z, ACTIVE[:4], 1)[:1]).all()
    yy, xx = np.indices((h, w))
    for i, k in enumerate((xx, yy, xx+yy)):
        np.testing.assert_array_equal(z[i, ACTIVE[0]], 9*(k % 2))
    with pytest.raises(ValueError):
        allocations(Spec(((128, 5, 6), (96, 5, 6)), 10, 13, 1, "EP6"))


def test_max_gain_and_fixed_phase_bound():
    base = np.full((25, 3), 7)
    arms = np.zeros((3, 25, 3), int)
    for i in range(3):
        arms[i, :, i] = 10
    stats = ceiling(arms, base, 693)
    assert stats["decision"] and stats["net"] == 57
    assert not ceiling(arms, base, 694)["decision"]
    assert stats["mean_numerator"] == 3*stats["fixed_cap"] == 1500
    arms[0, :, :] = 9
    q = ceiling(arms, base, 515)
    assert q["checks"]["mean"] and not q["checks"]["fixed"]
    assert q["fixed_cap"] == 50
    assert sum(q["upper_delta"]) == q["plus"] == q["upper"]-base.sum()
    for i in range(12):
        enable = np.random.default_rng(i).integers(0, 2, size=(25, 3)).astype(bool)
        best = arms[:, enable].max(0).sum()
        assert best-arms[:, enable].sum(1).max() <= q["fixed_cap"]


def test_common_choice_per_window():
    x = np.zeros((3, 25, 3, 3, 5), bool)
    for i in range(3):
        x[i, :, i] = True
    stat = ceiling(x.sum((2, 4)), np.full((25, 3), 5), 0)
    assert stat["upper"] == 375 and stat["fixed_cap"] == 0
    assert x.max(0).sum() == 1125
    assert not stat["decision"]
