import numpy as np
import pytest

from packetization.strategies import Spec
from packetization.strategies.baselines import NAMES
from .focal import CORE, halves
from .sequence import allocations, contrasts, D, PATTERNS


@pytest.mark.parametrize("h,w", [(2, 2), (5, 5), (9, 17)])
def test_schedule(h, w):
    s = Spec(((128, h, w), (96, h, w)), 10, 19, 10, "EP6")
    t = np.array(list(CORE)+[v for v in range(224) if v not in CORE][:90])
    ids, tail = allocations(s, t)
    masks, r, core, f = halves(s, t)
    assert np.array_equal(tail, r)
    assert np.all(ids[:, r] == np.flatnonzero(s.sizes > s.units//10))
    body = np.ones(s.units, bool)
    body[r] = False
    assert np.all(ids[0::2, body]+ids[1::2, body] == 9)
    assert np.all((ids[::2, body] != 0) == masks[:, body])
    assert (ids[0] != ids[2]).sum() == 22*h*w
    assert np.array_equal(ids[0, f], ids[2, core[1]])
    assert (ids[0, core[0]] == 0).all()
    assert PATTERNS == ("RLRLR", "LRLRL", "RRRRR", "LLLLL")


def test_three_choices_by_window():
    a = np.zeros((len(NAMES)+8, 25, 3, 15), bool)
    a[0, :, :, 1:5] = True
    a[6, :, :, 6:10] = True
    a[D, :, :, 10:] = True
    assert contrasts(a)["oracle"] == 975
    assert contrasts(a)["decision"]
    a[6, :, :, 10:] = True
    with pytest.raises(ValueError, match="unpaired anchors"):
        contrasts(a)
    a[4, :, :, 10] = True
    assert contrasts(a)["oracle"] == 975
    a[0, :, :, 1:5] = False
    assert not contrasts(a)["checks"]["ceiling"]
