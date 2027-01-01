import numpy as np
import pytest
import torch

from packetization.strategies import Spec
from .area import (M, SLOTS, basis, rotate, pack, greedy, triangles, geometry, gradient,
                   bins, selection, reception, compare, NAMES, summarize)


@pytest.mark.parametrize("h,w", [(8, 8), (16, 16), (24, 40), (32, 56)])
def test_balanced_movable_classes(h, w):
    s = Spec(((128, h, w), (96, h, w)), 10, 19, 1, "iid30")
    base = basis(s)
    region, j, move, raw = base
    a = np.arange(64) % 3
    result = rotate(s, base, pack(a))
    assert np.array_equal(np.bincount(result), s.sizes)
    assert np.array_equal(raw.ravel(), rotate(s, base, pack(np.zeros(64, int))))
    ids = result.reshape(raw.shape)
    fixed = np.ones_like(ids, dtype=bool)
    fixed[M] = ~move
    assert np.array_equal(ids[fixed], raw[fixed])
    for u in range(64):
        cell = np.flatnonzero(region == u)
        n = len(cell)//3
        for k in range(4):
            ch = M[k]
            for g in range(3):
                src = cell[j[k, cell] == g]
                assert np.array_equal(move[k, src], np.arange(len(src)) < n)
                assert np.all(ids[ch, src[:n]] == SLOTS[(g+a[u]) % 3])
                assert (ids[ch, cell] == SLOTS[g]).sum() == len(src)
    for bad in (b"", bytes([255])*16):
        with pytest.raises((RuntimeError, AssertionError, ValueError)):
            rotate(s, base, bad)


def test_rotation_sign_and_ties():
    d = np.zeros((64, 3))
    d[:3] = [[8, 1, 2], [7, 1, 0], [2, 1, 3]]
    sel, load = greedy(d)
    assert sel[0] == 0
    assert np.array_equal(load, sum(np.roll(row, k) for row, k in zip(d, sel)))
    assert load.max() < d.sum(0).max()
    assert not greedy(np.ones_like(d))[0].any()


def test_four_directions_and_actual_grid():
    y, x = torch.meshgrid(torch.arange(24).double(), torch.arange(16).double(), indexing="ij")
    base = torch.stack([x, y])
    flow = torch.zeros_like(base)
    for field, value in ((flow+2, 1), (base, 4), (torch.stack([-2*x, 0*y]), -1),
                         (torch.stack([3*y, 0*x]), 1)):
        count = 0
        for (v, u, a), (_, _, b) in zip(triangles(field), triangles(base+field, displacement=False)):
            assert torch.equal(a, b) and torch.all(a == value)
            count += a.numel()
        assert count == 4*23*15
    area, endpoint, flip = geometry(flow+1, flow)
    assert not area.any() and not flip.any() and torch.all(endpoint == 2)
    assert not gradient(flow+1).any()
    _, den = bins(flow)
    assert den[0, 0] == 4*23*15
    assert torch.equal(den[0], den[1]+den[2]) and torch.equal(den[0], den[3]+den[4])


def test_mock_mv_and_reception():
    h = w = 16
    s = Spec(((128, h, w), (96, h, w)), 10, 19, 1, "iid30")
    inp = torch.arange(128*h*w).reshape(1, 128, h, w).float() % 9
    def net(a):
        return a[:, M[:2]].repeat_interleave(16, 2).repeat_interleave(16, 3)
    maps, full, attrs = selection(inp, net, s)
    assert torch.equal(full, net(inp))
    assert maps.shape == (len(NAMES), s.units)
    assert attrs["costs"].shape == (4, 64, 3)
    assert np.all(np.array([np.bincount(layout) for layout in maps]) == s.sizes)
    ev = np.ones((13, 3, 15, 11), bool)
    ev[:, :, 0, 0] = False
    y = np.zeros((len(NAMES), 13, 3, 15), bool)
    y[0, :, :, 0] = True
    assert reception(y, ev)[2][0] == [39, 39, 0]
    assert reception(y, ev)[3][1] == [156, 0, 0]
    assert compare(y[0], y[1])["net"] == 39
    x = dict(passed=y, failed=np.zeros_like(y), clean=np.ones((13, 15)), mse=np.where(y, 1., 3.),
             actual=np.ones((13, 15, len(NAMES), 3, 5, 5)), events=ev, prior_names=np.array(["prior"]),
             prior_passed=y[1:2], source_ids=np.arange(13), choices=np.zeros((13, 15, len(NAMES), 64)),
             changed=np.zeros_like(y), select_seconds=np.ones((13, 15)))
    x["actual"][:, :, 0, :, 0, 0] = .8
    assert summarize(x)["checks"] == dict(geometry=True, endpoint=True, opportunity=False)
    x["passed"][0] = True
    x["mse"][0] = 1.
    assert summarize(x)["decision"]
