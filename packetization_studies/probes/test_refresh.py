from types import SimpleNamespace as Obj

import numpy as np
import pytest
import torch

from packetization.strategies import Spec
from .refresh import CODE, SINGLE, OFF, ACTIVE, maps, verify_patch, weights, anchor, evidence


@pytest.mark.parametrize("h,w,t", [(8, 16, 2), (16, 16, 2), (24, 32, 13), (48, 80, 11)])
def test_balance_and_geometry(h, w, t):
    s = Spec(((128, h, w), (96, h, w)), 10, 7821, t, "EP6")
    a = maps(s, t)
    assert all(np.array_equal(np.bincount(row), s.sizes) for row in a)
    mask = a.reshape(4, 224, h, w)
    assert (mask[:, OFF] == mask[:1, OFF]).all()
    assert ((mask[:, ACTIVE] == 9).sum((2, 3)) == h*w//2).all()
    if (t-1) % 5 and h*w >= 256:
        assert np.count_nonzero(a[0] != a[1]) == 128*34
        assert np.count_nonzero(a[0] != a[2]) == 64*34
        assert np.count_nonzero(a[0] != a[3]) == 128*34
    else:
        assert (a == a[:1]).all()


def test_cut_and_conditionals():
    w = weights(1)
    p = w[0]
    assert np.allclose(p @ ~CODE, .32399726)
    assert np.isclose(p[~CODE[:, 5] & ~CODE[:, 3]].sum(), .105893, atol=1e-6)
    assert np.isclose(p[~CODE[:, 5] & ~CODE[:, 4]].sum(), .204280, atol=1e-6)
    assert np.isclose(p[SINGLE].sum(), .434973, atol=1e-6)
    assert np.allclose(w[1], w[6])
    assert not np.allclose(w[0], w[2])
    assert np.allclose(weights(11)[2], p)
    q = weights(6, {2: True, 9: False, 20: False})
    assert not np.allclose(q[1], q[6])
    assert np.allclose(q[0]@CODE, q[6]@CODE)
    assert np.isclose(q[6]@(CODE[:, 3]&CODE[:, 2]), (q[0]@CODE[:, 3])*(q[0]@CODE[:, 2]))
    assert np.allclose(w[3]@CODE, .7)
    with pytest.raises(ValueError):
        weights(1, {10: True})


def test_scoring_gate():
    # Synthetic response that is good whenever the current patch or its substitute arrives.
    x = np.tile(CODE[:, 5] | CODE[:, 4], (12, 3, 3, 4, 1))
    x[..., 0, :] = CODE[:, 5] | CODE[:, 3]
    probs = np.tile(weights(1), (12, 3, 3, 1, 1))
    r = evidence(x, probs)
    assert r["decision"] and r["positive"] == 12
    assert abs(r["gains"][1][0]) < 1e-12 and r["gains"][0][0] > 9
    assert not evidence(np.ones_like(x), probs)["decision"]
    x[0, 0, 0, 0, 0] = True
    with pytest.raises(ValueError):
        evidence(x, probs)


def test_prefix_reuse_and_region_accounting():
    calls = []

    def frame(dx):
        z = np.zeros((224, 16, 16))
        z[ACTIVE[0], 0, 0] = 1
        return Obj(planes=[z[:128], z[128:]], geometry=((128, 16, 16), (96, 16, 16)),
                   original=torch.zeros(3, 256, 256), clean=torch.ones(3, 256, 256),
                   encoded=Obj(code=torch.tensor(z.ravel()), ipart=Obj(
                       shapex=128, shapey=128, offset_width=dx, offset_height=0)))

    def play(f, keep, refresh, ref):
        calls.append(1)
        return .5*ref+.5*keep[ACTIVE[0]*256].float()

    f, g = frame(0), frame(128)
    assert verify_patch(g, 2).tolist() == [0, 128]
    with pytest.raises(ValueError):
        verify_patch(g, 3)
    x = anchor(Obj(decode=play, initial=f.clean), [f, g], 0, np.ones(2),
               np.ones((3, 2, 11), bool))
    assert len(calls) == 170 and x["unique"] == 1
    assert np.allclose(x["raw"][..., 2:5].sum(-1), x["raw"][..., 5])
    assert (x["raw"][..., 0] == x["raw"][..., 5]).all()
    assert x["raw"].shape == (3, 4, 64, 6)
