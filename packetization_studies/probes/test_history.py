from types import SimpleNamespace as Obj

import numpy as np
import pytest
import torch

from packetization.strategies import Spec
from .history import (KR, O, EMPTY, tile_ids, choices, plans, similarity, panel,
                      effects, sign_totals, summarize)


@pytest.mark.parametrize("h,w", [(4, 4), (12, 28), (24, 32), (72, 120)])
def test_fixed_swaps(h, w):
    s = Spec(((128, h, w), (96, h, w)), 10, 7911, 2, "iid30")
    t = tile_ids(s)
    assert np.array_equal(np.sort(t.ravel()), np.sort((np.array(KR)[:, None]*h*w+
                                                       np.arange(h*w)).ravel()))
    flags = np.vstack([np.arange(16) % 2 == 0, np.arange(16) % 2 != 0, EMPTY])
    a, eligible, b = plans(s, flags)
    assert all(np.array_equal(np.bincount(row), s.sizes) for row in a)
    assert np.all(a[:, ~eligible] == a[0, ~eligible])
    assert not eligible.reshape(224, -1)[O].any()
    assert not eligible[:128*h*w].any()
    assert (a[0, t[flags[0]]] == b).all()
    assert np.all(a[1, t[flags[0]]] == a[2, t[flags[0]]])
    assert np.array_equal(np.bincount(a[0, t].ravel()), np.bincount(a[1, t].ravel()))


def test_header_and_control():
    un = np.array([0, 1, 0, 63], dtype=np.uint8)
    other = np.array([0, 1, 99, 64], dtype=np.uint8)
    assert similarity(un, other).tolist() == [0, 1, 0, -1]
    s = Spec(((128, 8, 16), (96, 8, 16)), 10, 77, 3, "iid30")
    v = np.random.default_rng(179).normal(size=(16, 144))
    v[3] = 0
    x = choices(s, v, v)
    assert x["signed"][0, 0, 3] == 0
    assert (x["headers"] & 127 == x["signed"][0, 1]).all()
    assert (x["headers"] >> 7 == x["picked"][0]).all()
    same = choices(Spec(s.planes, 10, 111, 4, "iid30"), v, v)
    assert np.array_equal(x["signed"], same["signed"])
    z = choices(s, v*0, v*0)
    assert np.array_equal(z["headers"][0], z["headers"][1])
    assert z["headers"][0].tolist() == [128, 0]*8


def test_threshold_integer_and_signs():
    pairs = np.tile(np.arange(16).reshape(8, 2), (12, 3, 1, 1))
    scores = np.tile(np.arange(16), (12, 3, 4, 1))
    scores[:, :, 1] *= -1
    t = np.tile(np.arange(16), (12, 3, 3, 1))
    value = sign_totals(scores, t, pairs)
    assert np.all(value[:, 0] == 72) and np.all(value[:, 1] == -72)
    assert not sign_totals(scores, t*0, pairs).any()
    y = np.zeros((12, 3, 3, 2, 2, 2), bool)
    y[:5, 0, 0, 1, 0, 1] = True
    v = np.full((12, 3, 3, 2), .1)
    c = np.ones((12, 3))
    e = effects(value, v, y, c)
    assert e["decision"] and e["numerator"] == 35
    y[0, 0, 0, 1, 1, 0] = True
    assert not effects(value, v, y, c)["checks"]["gain"]


def test_branching():
    calls = []
    z = np.random.default_rng(831).integers(0, 2, size=(224, 8, 8))
    from .variance import V
    z[V] = 0
    code = Obj(code=torch.tensor(z.ravel()), ipart=Obj(
        shapex=1, shapey=1, offset_height=0, offset_width=0))
    f = Obj(geometry=((128, 8, 8), (96, 8, 8)), original=torch.zeros(3, 4, 4),
            clean=torch.ones(3, 4, 4), planes=[z[:128], z[128:]], encoded=code)
    net = Obj(warpnet=torch.nn.Identity(), resDecoder=torch.nn.Identity())

    def play(frame, bits, fresh, ref):
        calls.append(1)
        def ratio(a, b):
            v = code.code[a:b]
            return (v*bits[a:b]).sum().float()/v.sum()

        part = .25*ref[None]*ratio(0, 128*64)
        pred = net.warpnet(part)+part
        res = net.resDecoder(torch.ones_like(pred)*.5*ratio(128*64, None))
        y = (pred+res)[0].clamp(0, 1)
        if fresh:
            y[:, 0, 0] = 1
        return y

    codec = Obj(initial=f.clean, decode=play, model=Obj(grace_coder=Obj(gracemodel=Obj(model=net))))
    events = np.random.default_rng(781).random((3, 2, 11)) > .5
    row = panel(codec, [f, f], 0, events, np.ones(2))
    assert len(calls) == 40
    assert np.max(row["error"]) == 0
    x = {k: np.tile(v, (12, 3)+(1,)*np.ndim(v)) for k, v in row.items()}
    x["passed"] = x["raw"][..., 0] <= 2
    result = summarize(x)
    assert not result["decision"] and result["measured"] == 1296
