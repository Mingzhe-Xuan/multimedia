"""Tests for the fixed coverage intervention and paired denominator."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from packetization.strategies import Spec
from .lifeline import MV, cases, variants, coverage, anchor, split, summarize


@pytest.mark.parametrize("h,w", [(3, 3), (5, 8), (7, 11), (12, 35)])
def test_motion(h, w):
    s = Spec(((128, h, w), (96, h, w)), 10, 123, 1, "iid30")
    b, layouts, quotas = variants(s)
    assert np.array_equal(layouts, variants(s)[1])
    arm = layouts.reshape(3, 224, h, w)
    assert np.all((arm[0, MV[0]] == b) ^ (arm[0, MV[1]] == b))
    assert np.array_equal(arm[0] == b, arm[2] == b)
    assert np.all((arm[0, MV] == b).sum(0) == 2)
    assert np.array_equal(arm[:, 0], np.broadcast_to(arm[0, 0], arm[:, 0].shape))
    assert quotas[:, b].sum() == 2*h*w
    keep = cases(b)
    assert not keep[..., b].any()
    for d, j in np.ndindex(2, 9):
        lost = [~keep[d, j][a[MV]] for a in arm]
        for other in lost[1:]:
            assert np.array_equal(lost[0].sum((1, 2)), other.sum((1, 2)))
        stats = coverage(arm[0, MV], np.ones((4, h, w)), keep[d, j])
        assert stats[:4] == [14, 14, d, d]
        assert stats[4]/(h*w) == stats[5]


def test_observations_and_pairs():
    frames = [SimpleNamespace(original=torch.zeros(3, 2, 3), clean=torch.ones(3, 2, 3),
                              geometry=((128, 5, 7), (96, 5, 7)),
                              planes=[np.ones((128, 5, 7)), np.ones((96, 5, 7))]) for _ in range(2)]
    codec = SimpleNamespace(initial=frames[0].clean,
                            decode=lambda f, keep, p, ref: ref * keep.float().mean())
    row = anchor(codec, frames, 0, np.ones(2))
    assert np.allclose(row["raw"][..., 0], row["raw"][..., 1])
    x = {k: np.tile(v, (25, 3)+((1,)*np.ndim(v))) for k, v in row.items()}
    x["time"] = np.tile([1, 6, 11], (25, 1))
    assert not summarize(x)["decision"]
    y = np.zeros((25, 3, 3, 2, 9, 2), bool)
    y[0, :, 0, :, :, 1] = True
    y[1, 0, 1, 1, 1, :] = True
    d = split(y)["R"]
    assert d["net"] == [-1, 53] and d["offset"] == [27, 26]
    assert d["contributions"] == [54, -1, 0, 0]
