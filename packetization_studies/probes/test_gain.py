import numpy as np
import pytest
import torch
from torch import nn

from packetization.strategies import Spec
from .gain import (R, SLOTS, grid, templates, wire, choose, stitch, synthesis, bands,
                   score_maps, pool, weighted, evaluate)


@pytest.mark.parametrize("h,w", [(2, 3), (8, 8), (16, 24), (17, 23)])
def test_per_site_template(h, w):
    s = Spec(((128, h, w), (96, h, w)), 10, 101, 1, "iid30")
    code = templates(h, w)
    choice = np.arange(64) % 4
    table, head = stitch(code, choice)
    assert list(head) == [228]*16
    u, _, _ = grid(h, w)
    for y, x in np.ndindex(h, w):
        assert np.array_equal(table[:, y, x], code[choice[u[y, x]], :, y, x])
        assert sorted(np.bincount(table[R, y, x])) == [7, 8, 8]
        assert np.array_equal(code[0, R, y, x], code[1, R[::-1], y, x])
    ids = wire(s, table).reshape(224, h, w)
    assert np.array_equal(ids[R+128], SLOTS[table[R]])
    assert np.array_equal(np.bincount(ids.ravel()), s.sizes)
    ext = np.setdiff1d(np.arange(224), R+128)
    assert all(np.array_equal(ids[ext], wire(s, p).reshape(ids.shape)[ext]) for p in code)


class Gain(nn.Module):
    inverse = True
    pedestal = 0.
    gamma_bound = 0.
    beta_bound = .001

    def __init__(self):
        super().__init__()
        self.gamma = nn.Parameter(.05*torch.eye(2))
        self.beta = nn.Parameter(torch.ones(2))

    def forward(self, x):
        return x*torch.sqrt(1+(.05*x)**2)


def test_locked_not_derivative():
    model = nn.Sequential()
    for i in range(1, 5):
        model.add_module(f"deconv{i}", nn.ConvTranspose2d(2, 2, 3, stride=2, padding=1, output_padding=1))
        if i < 4:
            model.add_module(f"igdn{i}", Gain())
    x = torch.arange(8.).reshape(1, 2, 2, 2)
    full, gains = synthesis(model, x)
    fixed = lambda value: synthesis(model, value, gains)[0]
    assert torch.allclose(full, model(x), atol=1e-6)
    assert torch.equal(full, fixed(x))
    targets = []
    for j in range(3):
        w = torch.where(x % 3 == j, 0., x)
        targets.append(full-fixed(w))
    assert (torch.stack(targets).sum(0)-(full-fixed(0*x))).abs().max() < 1e-5


@pytest.mark.parametrize("h,w", [(8, 8), (9, 13), (48, 48)])
def test_score_decomposition_and_seams(h, w):
    d, r = torch.randn(2, 3, 1, 3, h*16, w*16, dtype=torch.double)
    edge = bands(h, w)
    maps = score_maps(d, r)
    v, count = pool(maps, edge)
    m, b, ml, bl, dr, rr, dm, rm = v.transpose(2, 0, 1)
    assert np.max(abs(m-ml-2*dr-rr)) < 1e-10
    assert np.max(abs(b-bl-2*dm-rm)) < 1e-10
    z = weighted(v, count)
    assert np.allclose(z[0], maps.mean((-1, -2)).numpy())
    for i, mask in enumerate([edge, ~edge], 1):
        if mask.any():
            assert np.allclose(z[i], maps.numpy()[:, mask].mean(1))
        else:
            assert not z[i].any()


def test_selections_and_thresholds():
    v = np.ones((4, 64, 8))
    v[1, :, 2] -= .1
    v[2, :, 1] -= .2
    v[3, :, 0] -= .1
    assert np.array_equal(choose(v)[:, 0], [2, 1, 3])
    assert not choose(np.zeros_like(v)).any()
    data = np.ones((12, 3, 3, 8))
    data[:, :, 0, 1] = .9
    y = np.zeros((12, 3, 3, 3, 3), bool)
    y[0, 0, 0] = True
    assert not evaluate(data, y)["decision"]
    y[0, 1, 0, 0, 0] = True
    assert evaluate(data, y)["decision"]
    data[:, :, 0, 3] = .92
    assert not evaluate(data, y)["checks"]["interaction"]
