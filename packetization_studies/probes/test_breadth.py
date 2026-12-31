from types import SimpleNamespace

import numpy as np
import pytest

from packetization.strategies import Spec
from . import breadth as b, width


@pytest.mark.parametrize("sites", [4, 5, 6, 7, 8, 13, 19])
def test_same_order_tail_reflection_and_653(sites):
    s = Spec(((128, 1, sites), (96, 1, sites)), 10, 456, 1, "EP6")
    table = np.arange(112)
    ordered = b.orders(s, table)
    tail, raw, outer = ordered
    rest = np.setdiff1d(np.arange(s.units), tail)
    assert len(tail) == s.units % 10 and (tail >= 112*sites).all()
    for k in b.KS:
        ids, mask, members = b.control(s, ordered, table[:k])
        assert np.all(ids[:, tail] == np.flatnonzero(s.sizes > s.units//10))
        assert np.all(ids[0, rest]+ids[1, rest] == 9)
        np.testing.assert_array_equal(members, raw[raw < k*sites])
        assert np.all(mask == (np.arange(s.units) < k*sites))
        fill = outer[(outer >= k*sites) & ~np.isin(outer, tail)]
        for i in range(2):
            np.testing.assert_array_equal(np.bincount(ids[i], minlength=10), s.sizes)
            inv = np.argsort(b.SLOTS[i])
            assert np.all(np.diff(inv[ids[i, fill]]) >= 0)
            expected = np.diff(np.arange(4)*k*sites//3)
            np.testing.assert_array_equal(inv[ids[i, members]], np.repeat(np.arange(3), expected))
    _, anchor = width.membership(table, np.zeros(224, int), sites, s.seed)
    np.testing.assert_array_equal(anchor.ravel(), members)
    with pytest.raises(ValueError):
        b.control(s, ordered, np.zeros(22, int))


def test_decision_uses_one_global_choice_and_inclusive_cutoffs():
    p = np.zeros((20, 3, 2, 3, 15), bool)
    p[0, 1:].reshape(2, 90)[:, :53] = True
    assert not b.decision(p)["decision"]
    p[0, 1:].reshape(2, 90)[:, 53] = True
    out = b.decision(p)
    assert out["best"] == 44 and out["decision"] and out["gain_pp"] == 3
    p[0, 2].reshape(-1)[54:70] = True
    p[1:11, 0, 0, 0, 0] = True
    assert b.decision(p)["decision"] and b.decision(p)["best"] == 66
    p[11, 0, 0, 0, 0] = True
    assert not b.decision(p)["decision"]
    with pytest.raises(ValueError):
        b.decision(p[1:])


def test_active_mass_and_bit_order():
    s = ((128, 2, 5), (96, 2, 5))
    planes = [np.zeros(a) for a in s]
    planes[0][:34] = 3
    f = SimpleNamespace(geometry=s, planes=planes)
    _, row = b.describe(f, 1, np.arange(112))
    packet = np.asarray(row["packet"])
    np.testing.assert_array_equal(packet[:, 0, 0, 0].sum(-1), [120, 0, 0])
    np.testing.assert_array_equal(packet[:, 0, 1, 1].sum(-1), [1980, 3060, 3060])
    assert np.all(row["selected"] == np.arange(66))
    x = dict(slots=b.SLOTS, widths=np.array(b.KS), source_index=np.arange(5, 25),
             clean=np.ones((20, 15)), events=np.ones((20, 3, 15, 11), bool),
             mse=np.full((20, 3, 2, 3, 15), 7.), anchor_mse=np.tile(np.arange(8), (20, 3, 1)))
    for key in ("tail_nz", "packet", "nonzero", "energy", "moved"):
        x[key] = np.broadcast_to(row[key], (20, 15)+np.shape(row[key]))
    x["events"][1, 1, 0, 3] = False
    x["events"][1, 1, 0, 5] = False
    x["mse"][1, 2, :, 1, 0] = [2, 5]
    x["passed"] = x["mse"] <= 2
    r = b.summarize(x)
    assert r["anchor_exact"] == 360 and r["endpoint_exact"] == 358
    assert np.asarray(r["volume"])[0, 0, 0] == 120*1800
    assert np.asarray(r["lost"])[0, 0].sum() > 0
    x["mse"][1, 2, 1, 1, 0] = 4
    with pytest.raises(ValueError, match="653 replay mismatch"):
        b.summarize(x)
