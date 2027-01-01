from types import SimpleNamespace as Obj

import numpy as np
import pytest
import torch

from packetization.strategies import Spec
from .fixed import positions
from .phase import (MV, RES, CASES, anchor, cells_and_choices, joint_effect, maps,
                    observe, summarize)


@pytest.mark.parametrize("h,w", [(24, 32), (32, 24), (35, 47), (65, 71)])
def test_payload(h, w):
    z = np.zeros((224, h, w))
    s = Spec(((128, h, w), (96, h, w)), 10, 987, 1, "iid30")
    grid, _, _, choice = cells_and_choices(z, s.seed)
    assert (choice[:3] == np.arange(12)).all()
    assert len(np.unique(grid)) == grid.size
    at = grid[52, 1, 0]
    z.reshape(224, -1)[[MV[0], RES[0]], at] = [3, 2]
    pts, score, mass, choice = cells_and_choices(z, s.seed)
    assert score[0, 52] == 6 and score[2].sum() == 0
    assert choice[0, 0] == choice[1, 0] == 52 and mass[:, 52].sum() == 13
    a, b, m, r = maps(s, pts, choice[0])
    assert len(MV) == 11 and len(RES) == 23
    assert np.array_equal(a[m], b[m]) and np.array_equal(a[r], b[r[::-1]])
    for i, j in enumerate(positions(s)):
        assert np.all(a[m[i]] == j) and np.all(a[r[i]] == j)
        assert np.array_equal(a[128*h*w:] == j, b[128*h*w:] == positions(s)[1-i])
    assert np.array_equal(np.bincount(a), np.bincount(b))
    assert np.array_equal(np.bincount(a), s.sizes)


def test_require_both_parities():
    with pytest.raises(ValueError):
        cells_and_choices(np.zeros((224, 16, 16)), 12)


def test_cancellation_and_refresh():
    z = torch.zeros(3, 2, 2)
    u = torch.ones_like(z)
    p = [z if i < 0 else u*(1-2*i) for i, j in CASES]
    r = [z if j < 0 else -u*(1-2*j) for i, j in CASES]
    images = [a+b for a, b in zip(p, r)]
    t, e = joint_effect(p, r, images, images, images, (slice(None), slice(1), slice(None)))
    assert t[0, 4:8].tolist() == [-1, 1, 1, -1]
    assert torch.equal(t[0]/2, t[1])
    assert torch.equal(e[0, 5:], t[0, 8:])


def test_noninvasive_hooks_and_counts():
    net = Obj(warpnet=torch.nn.Identity(), resDecoder=torch.nn.Identity())
    frame = Obj(original=torch.zeros(3, 4, 4), clean=torch.ones(3, 4, 4),
                geometry=((128, 24, 24), (96, 24, 24)),
                planes=[np.zeros((128, 24, 24)), np.zeros((96, 24, 24))],
                encoded=Obj(code=torch.zeros(224*24**2),
                            ipart=Obj(shapex=2, shapey=2, offset_height=1, offset_width=1)))
    frame.planes[0][MV[0]] = 1
    frame.planes[1][RES[0]-128] = -1
    frame.encoded.code = torch.tensor(np.concatenate(frame.planes).ravel())
    calls = []

    def decode(f, bits, refresh, ref):
        calls.append(1)
        z = (f.encoded.code*bits).reshape(224, -1)
        a = (ref[None].float()*.2+z[MV[0]].mean()*.1).float()
        p = net.warpnet(a) + a
        r = net.resDecoder(torch.full_like(p, z[RES[0]].mean()*.2))
        y = (p+r)[0].clamp(0, 1)
        if refresh:
            y[:, 1:3, 1:3] = 1
        return y

    codec = Obj(initial=frame.clean, model=Obj(grace_coder=Obj(gracemodel=Obj(model=net))),
                decode=decode)
    events = np.array([[False]*11, [True, False]*5+[True], [True]*11])
    row = anchor(codec, [frame, frame], 0, events, np.ones(2))
    assert len(calls) == 56 and np.max(row["error"]) == 0
    assert not net.warpnet._forward_hooks and not net.resDecoder._forward_hooks
    assert np.all(row["terms"][:, 1, 4:8] < 0)
    x = {k: np.tile(v, (25, 3)+(1,)*np.ndim(v)) for k, v in row.items()}
    x.update(profiles=np.zeros((25, 2)), passed=x["raw"][..., :2] <= 2)
    y = summarize(x)
    assert y["low"] == list(range(12)) and y["net"] == 0 and not y["decision"]
    assert y["measured"] == 4050
    x["raw"][:12, :, :, 6:8, :2] = 4
    x["raw"][:12, :, :, [5, 8], :2] = 0
    x["passed"] = x["raw"][..., :2] <= 2
    assert summarize(x)["net"] == 432 and summarize(x)["low_pp"] == 42
    codec.decode = lambda *args: None
    with pytest.raises(ValueError):
        observe(codec, frame, None, False, codec.initial)
    assert not net.warpnet._forward_hooks and not net.resDecoder._forward_hooks
