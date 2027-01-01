import numpy as np
import pytest
import torch

from . import assignments, ste
from .data import TRAIN, TEST, batch, traces


@pytest.mark.parametrize("channels", (224, 384))
def test_layouts(channels):
    q = torch.arange(channels, 0, -1).float()[None, :, None, None].expand(2, -1, 8, 12)
    maps = assignments(q, 27)
    assert torch.equal(maps, assignments(q, 27))
    assert not torch.equal(maps, assignments(q, 28))
    n = channels*96
    sizes = torch.diff(torch.arange(11)*n//10)
    top = (channels//10)*96
    for random, c0, ranked, multi in maps:
        for v in (random, c0, ranked, multi):
            assert torch.equal(v.bincount().sort().values, sizes.sort().values)
        assert random[:top].unique().numel() == 10
        assert c0[:top].unique().numel() == 1
        assert c0[0] == ranked[0]
        assert torch.equal(ranked.unique_consecutive(return_counts=True)[1], sizes)
        assert torch.equal(multi[:top].bincount().sort().values[-3:], torch.full((3,), top//3))


def test_paired():
    assert all(d % 128 == 0 for d in TRAIN+TEST)
    train = [torch.zeros(16, 3, 256, 256, dtype=torch.uint8)]*12
    a, b = [batch(train, 9, 22, device="cpu") for _ in range(2)]
    assert tuple(a[0].shape[-2:]) == TRAIN
    assert np.array_equal(a[-1], b[-1])
    assert not np.array_equal(a[-1], batch(train, 10, 22, device="cpu")[-1])
    x, y, z = traces("b"*64)
    assert (x <= y).all() and np.array_equal(x.sum((1, 2)), z.sum((1, 2)))


def test_gradient():
    x = torch.linspace(-3, 3, 21, requires_grad=True)
    assert torch.equal(ste(x), x.round())
    ste(x).sum().backward()
    assert torch.equal(x.grad, torch.ones_like(x))
