import numpy as np
import pytest

from .lifecases import FIXED, contrast
from .lifeline import exposures


def panel(arm, wins):
    keep = exposures(3, arm)
    n = len(keep)
    a = {key: np.zeros((25, 3), int) for key in FIXED}
    y = np.zeros((25, 3, 3, n, 9, 2), bool)
    y[:, :, 0, :, :, 1] = np.arange(25*3*n*9).reshape(25, 3, n, 9) % 75 < wins
    m = np.where(y, .19, .21)
    a.update(kept=np.tile(keep, (25, 3, 1, 1, 1)), main=np.full((25, 3), 3),
             reference=np.zeros((25, 3, 2)), geometry=np.zeros((25, 3, 3, n, 9, 6)),
             time=np.tile([1, 6, 11], (25, 1)), raw=np.concatenate((m, m), -1),
             passed=y, clean=np.full((25, 3, 2), .1))
    return a


def test_paired():
    d, r, t = panel("lost", 15), panel("received", 12), panel("triple", 14)
    assert contrast(d, r)["A1"]
    assert contrast(d, r, t)["decision"]
    assert not contrast(d, r, panel("triple", 15))["decision"]
    assert not contrast(d, panel("received", 13))["A1"]
    t["kept"][0, 0, 0, 2, 3] = False
    with pytest.raises(ValueError, match="equal-count"):
        contrast(d, r, t)


def test_balanced_cases():
    for b in range(10):
        y = exposures(b, "received")
        z = exposures(b, "triple")
        assert y[..., b].all() and z[..., b].all()
        assert ((~y).sum(-1) == 2).all() and ((~z).sum(-1) == 3).all()
        assert (np.delete((~z).sum((0, 1)), b) == 3).all()
