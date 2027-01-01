import numpy as np
import pytest
import torch

from packetization.strategies import Spec
from . import spectrum as s


@pytest.mark.parametrize("hw", [(2, 5), (3, 5), (5, 8), (7, 3), (8, 80), (6, 13)])
def test_quotas_tail_and_channel_balance(hw):
    h, w = hw
    spec = Spec(((128, h, w), (96, h, w)), 10, 28, 6, "EP6")
    first, mask = s.positions(spec, 0)
    hh, ww = h//2*2, w//5*5
    assert mask.sum() == h*w-hh*ww
    for k in range(16):
        ids, _ = s.positions(spec, k)
        assert np.array_equal(ids[:, mask], first[:, mask])
        assert np.array_equal(np.bincount(ids.ravel()), np.diff(np.arange(11)*128*h*w//10))
        b = ids[:, :hh, :ww].reshape(128, hh//2, 2, ww//5, 5).transpose(0, 1, 3, 2, 4)
        assert (np.sort(b.reshape(-1, 10), axis=1) == np.arange(10)).all()
        for plane in ids:
            assert np.ptp(np.bincount(plane.ravel(), minlength=10)) <= 1
    if ww:
        alt, _ = s.positions(spec, 1)
        for m, x, y in ((first, 4, 5), (alt, 2, 1)):
            assert ((m[:, 0, 1:5]-m[:, 0, :4]) % 10 == x).all()
            assert ((m[:, 1, :5]-m[:, 0, :5]) % 10 == y).all()
            count = sum(((m-r) % 10 < 3).astype(int) for r in range(10))
            assert (count == 3).all()
    alt, _ = s.positions(spec, 0, True)
    assert np.array_equal(alt[:, mask], first[:, mask])


def test_smoothing_excludes_edges_but_counts_overlap():
    a = torch.arange(36, dtype=torch.float64).view(3, 3, 4)-9
    x = a.unfold(1, 2, 1).unfold(2, 2, 1)
    q = s.smooth(a)
    assert q[0] == x.mean((-2, -1)).square().sum()
    assert q[1] == x.square().mean((-2, -1)).sum()
    assert s.smooth(torch.tensor([[[1., -1.], [-1., 1.]]])).tolist() == [0, 1]
    assert s.smooth(torch.ones(1, 2, 2)).tolist() == [1, 1]


def test_three_frame_gate_includes_zeros_without_dividing_by_them():
    e = np.ones((25, 3, 10, 3, 3), float)
    q = np.ones(e.shape[:-1]+(2,), float)
    e[..., 0, 2] = .5
    q[..., 0, 0] = .6
    e[0], q[0] = 0, 0
    e[1, ..., 1, 0] = 1.11
    e[2, ..., 1, 0] = 1.10
    result = s.contrast(e, q)
    assert all(s.first_gate(result).values())
    assert result["matched"]["count"] == 23*30
    assert result["matched"]["mean"][0] == pytest.approx(.4)
    e[1, ..., 0, 2] = 100
    assert not s.first_gate(s.contrast(e, q))["unconditional"]
    e[0, ..., 0, 2] = 1
    with pytest.raises(ValueError):
        s.contrast(e, q)
