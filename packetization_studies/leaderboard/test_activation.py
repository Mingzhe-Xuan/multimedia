import numpy as np
import pytest

from .activation import activation, first_max, fit, opportunity
from .__main__ import detail


def test_tie_and_exclusion():
    assert first_max(np.array([0., 1e-12, -1.])) == 0
    assert first_max(np.array([0., 2e-12, -1.])) == 1
    with pytest.raises(ValueError):
        first_max(np.array([np.nan, 1]))
    f = np.arange(3*3*4).reshape(3, 3, 4).astype(float)
    y = np.arange(9).reshape(3, 3, 1).astype(float)
    baseline = fit(f, y)
    y[1] -= 31
    assert np.array_equal(baseline[1], fit(f, y)[1])
    assert not np.array_equal(baseline[2], fit(f, y)[2])


def test_enabled_bounds():
    a = np.ones((8, 4, 3), int)
    a[0] = 6
    a[1] = 7
    f = np.zeros((4, 3, 4))
    assert (activation(f, a) == 2).all()
    a[0, 0, 0] = 9
    s = np.zeros((4, 3), int)
    s[:1] = 2
    check = opportunity(a, s)
    assert check["best"] == 9+9+7+7 and check["worst"] == 12
    assert check["ceiling"] == 2 and check["enabled"] == check["added"] == 3
    assert opportunity(a, np.zeros_like(s))["ceiling"] == 0
    assert (activation(f, np.ones_like(a)) == 0).all()


def test_partial_ssim_not_imputed():
    v = np.ones((2, 3, 15))
    row = detail("dev", v, {"a": v, "b": v}, {"b": v*.5})
    assert "| — |" in row and "| 0.50000 |" in row
    with pytest.raises(ValueError):
        detail("dev", v, {"a": v}, {"b": v})
    with pytest.raises(ValueError):
        detail("dev", v, {"a": v}, {"a": v[0]})
