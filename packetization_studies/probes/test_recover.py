import numpy as np
import pytest

from packetization.strategies import Spec
from .lifeline import CORE, MV, variants
from .recover import ARMS, policies, assess, verify_controls


@pytest.mark.parametrize("h,w", [(3, 3), (7, 11), (8, 10)])
def test_arms(h, w):
    s = Spec(((128, h, w), (96, h, w)), 10, 194, 1, "iid30")
    n = h*w
    b, maps = policies(s)
    assert np.array_equal(maps[:3], variants(s)[1])
    v = maps.reshape(8, 224, n)
    assert (v[3, list(CORE)] == b).all()
    assert (v[7, list(CORE)] == b).sum() == 11*n
    for k in MV:
        assert np.array_equal(np.bincount(v[6, k], minlength=10), np.diff(np.arange(11)*n//10))
        for i in (4, 5):
            assert np.array_equal(v[0, k] == b, v[i, k] == b)
            assert np.array_equal(np.bincount(v[0, k], minlength=10),
                                  np.bincount(v[i, k], minlength=10))
    outside = np.setdiff1d(np.arange(224), MV)
    assert (v[[1, 2, 4, 5]][:, outside] == v[0, outside]).all()


def test_shared_three_path_choice():
    names = list(ARMS)+["element_random"]
    y = np.zeros((9, 25, 3, 15), bool)
    for a, index in enumerate((0, 3, 8)):
        y[index, :, a] = True
    f = np.ones((25, 3, 4))
    ctl = np.zeros((8, 2, 25), int)
    assert assess(y, y, names, f, ctl)["oracle"] == 375
    y[:] = False
    for i, idx in enumerate((0, 3, 8)):
        y[idx, :, :, i*5:(i+1)*5] = True
    result = assess(y, y.astype(float), names, f, ctl)
    assert result["oracle"] == 1125
    assert not result["decision"] and len(result["fits"]) == 16


@pytest.mark.parametrize("peak", [607, 620])
def test_correct_total_cannot_hide_source_mismatch(peak):
    counts = np.zeros((8, 2, 25), int)
    counts[4, 0, :] = peak//25
    counts[4, 0, :peak % 25] += 1
    assert counts.sum(-1).max() == peak
    with pytest.raises(ValueError, match="667"):
        verify_controls(counts, np.zeros((8, 25, 3)))
