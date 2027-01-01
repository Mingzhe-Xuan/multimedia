import numpy as np
import pytest
import torch
from packetization.strategies import Spec, baselines
from .transport import (M, cells, choose, coordinates, gate, grid_at, mapping, mix, nominal, pack,
                        sample, statistics, strength, summarize, weighted, LOW)


def layout_spec(h, w, frame=2):
    return Spec(((128, h, w), (96, h, w)), 10, 638, frame, "iid30")


@pytest.mark.parametrize("h,w", [(8, 8), (16, 24), (48, 80)])
def test_layout(h, w):
    x = np.zeros((128, h, w), np.float32)
    pairs, mask, energy = choose(x)
    keys, den = nominal(h, w)
    assert min(keys) >= den/4 and max(keys) <= den
    assert all(keys[a] < keys[b] or (keys[a] == keys[b] and a < b) for a, b in pairs)
    assert np.array_equal(np.sort(pairs, axis=1), np.arange(64).reshape(32, 2))
    assert all(mask[pairs[:, 0]]) and not mask[pairs[:, 1]].any()
    assert len(pack(mask)) == 8
    x[M[1], :h//8, :w//8] = -4
    pairs, mask, energy = choose(x)
    assert pairs[-1].min() == 0 and energy[0] == h*w/4
    s = layout_spec(h, w)
    a, b = (mapping(s, pack(c)).reshape(224, -1) for c in (mask, ~mask))
    assert np.array_equal(a[M] == 0, b[M] != 0)
    assert np.array_equal(np.delete(a, M, axis=0), np.delete(b, M, axis=0))
    for u in (a, b):
        assert np.array_equal(np.bincount(u.ravel()), s.sizes)
        assert np.array_equal(np.bincount(u[M].ravel())[1:], np.diff(2*h*w*np.arange(10)//9))
    assert np.array_equal(mapping(s, pack(mask)), a.ravel())
    for head in (b"", bytes(8), bytes([255])*8):
        with pytest.raises((ValueError, RuntimeError, AssertionError)):
            mapping(s, head)


def test_public_fallback():
    for s in (layout_spec(8, 9), layout_spec(7, 8), layout_spec(8, 8, 6)):
        assert np.array_equal(mapping(s, b""), baselines.layout("element_random", s))


def test_coordinates():
    h, w = 128, 256
    row, col = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
    base = torch.stack([col, row])[None]
    grid = grid_at(base, torch.zeros_like(base))
    keys, den = nominal(h//16, w//16)
    assert np.allclose(cells(strength(grid)).numpy(), np.array(keys)/den, atol=1e-5)
    x, y = coordinates(grid)
    assert (x[0, 0], y[0, 0], x[-1, -1], y[-1, -1]) == (0, 0, w-1, h-1)
    flow = torch.ones_like(base)
    assert not torch.equal(grid_at(base, flow), grid)


def test_crossed_mixture():
    error = torch.tensor([-.25, .25, .75], dtype=torch.double)[None, None, None].expand(1, 3, 2, 3)
    def at(t):
        return torch.tensor([(2*t+1)/3-1, -.5])[None, None, None].expand(1, 2, 3, 2)
    a, b = at(.5), at(1)
    panels = torch.stack([mix(error, n, g) for n in (a, b) for g in (a, b)])
    assert np.allclose(panels[:, 1], [0, 1/16, 1/4, 1/16], atol=1e-7)
    assert np.allclose(panels[:, 2], [1/16, 0, 1/16, 0], atol=1e-7)
    for i, g in enumerate((a, b)):
        assert torch.allclose(panels[i*3], weighted(error, g), atol=1e-7)
        assert mix(torch.ones_like(error), g, a)[2].abs() < 1e-14
    assert np.isclose(mix(error, at(4), a)[1], .75**2)
    assert np.isclose(sample(error.float(), at(-2)).mean(), -.25)


def test_gate_and_denominators():
    n = (12, 12, 3)
    x = dict(events=np.ones((12, 3, 15, 11), bool), clean=np.ones((12, 15)),
             frame=np.tile(np.arange(1, 16)[np.arange(15)%5 != 0], (12, 1)),
             effects=np.zeros((*n, 2, 10)), raw=np.full((*n, 2, 2), 3.),
             crossed=np.zeros((*n, 2, 2, 3)), pairs=np.tile(np.arange(64).reshape(32, 2),
             (12, 12, 1, 1)), bias=np.zeros((12, 12, 3, 64)), numbers=np.array(LOW),
             source_ids=np.arange(12), diagonal=np.zeros(1), error=np.zeros(1), bias_diff=np.zeros(1))
    x["events"][:, 0, 1, 0] = False
    x["effects"][:, 0, 0, 0, :6] = [.4, .2, .6, .96, .8, .6]
    x["effects"][:, 0, 0, 1, :6] = [.43, .1, .7, 1, .8, .7]
    x["raw"][:9, 2, 1, 0, 1] = 2
    x["passed"] = x["raw"] <= 2
    report = summarize(x)
    assert report["decision"] and report["focus"]["n"] == 12 and report["full"]["n"] == 432
    assert report["focus"]["zero"] == 12 and report["full"]["interaction"] == 9
    assert not gate(report["focus"], dict(interaction=8))["decision"]
    empty = statistics(x["effects"], x["passed"], x["crossed"], np.zeros(n, bool))
    assert not gate(empty, report["full"])["decision"]
