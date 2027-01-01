from types import SimpleNamespace

import numpy as np
import pytest
import torch

from packetization.strategies import Spec
from .fixed import positions
from .spatial import ACTIVE, groups, exterior, selected, exchange, anchor, effect, summarize


@pytest.mark.parametrize("h,w", [(8, 8), (13, 15), (24, 41)])
def test_spill_and_payload(h, w):
    s = Spec(((128, h, w), (96, h, w)), 10, 30, 1, "iid30")
    z = np.zeros((224, h*w))
    grid, _, choice = groups(s, z)
    assert np.array_equal(choice[0], choice[1])
    assert choice[0, 0].tolist() == [0, 1, 2, 3, 8, 9, 10, 11]
    n = h*w
    z[23, grid[40]] = 9
    grid, m, pick = groups(s, z)
    assert m[0].sum() == 0 and m[1, 40] > 0
    assert 40 in pick[1, 0] and 40 not in pick[0, 0]
    base, swaps, spare = exterior(s, grid)
    assert len(spare) == 190*n
    assert not set(positions(s)) & set(base.reshape(224, n)[ACTIVE].ravel())
    for area in pick:
        ids = selected(grid, n, area)
        assert ids.shape == (2, 8*(h//8)*(w//8)*34)
        for mode in np.ndindex(2, 2):
            a = exchange(s, base, swaps, ids, mode)
            assert np.all(a[ids] == np.array(positions(s))[list(mode), None])
            assert np.array_equal(np.bincount(a), s.sizes)
            assert np.count_nonzero(a != base) == ids.size*2


def test_marginal():
    y = np.zeros((25, 3, 2, 3, 2, 2), bool)
    y[:, :, 0, :, 1, 1] = True
    assert effect(y)["decision"]
    y[:, :, 0, :, 1, 1] = False
    y[:, :, 0, :, 0, 0] = True
    assert effect(y)["checks"]["net"] and not effect(y)["checks"]["monotone"]


def test_true_masks():
    f = SimpleNamespace(original=torch.zeros(3, 2, 3), clean=torch.ones(3, 2, 3),
                        geometry=((128, 13, 17), (96, 13, 17)),
                        planes=[np.zeros((128, 13, 17)), np.zeros((96, 13, 17))])
    codec = SimpleNamespace(decode=lambda frame, keep, patch, ref: ref * keep.float().mean())
    events = np.array([[False]*11, [True, False]*5+[True], [True]*11])
    row = anchor(codec, f, f.clean, 1, events)
    a, b = row["primary"]
    for l, r in np.ndindex(2, 2):
        assert (row["masks"][:, l, r, a] == l).all()
        assert (row["masks"][:, l, r, b] == r).all()
        assert np.array_equal(row["masks"][:, l, r, -1], events[:, -1])
    x = {k: np.tile(v, (25, 3)+((1,)*np.ndim(v))) for k, v in row.items()}
    x.update(passed=x["mse"] <= 2, profiles=np.zeros((25, 2)))
    stats = summarize(x)
    assert not stats["decision"] and stats["measured"] == 1800
    assert stats["groups"]["exterior_lost"]["8"][0] == 75
