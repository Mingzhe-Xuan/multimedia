import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from packetization.codecs import Frame
from packetization_studies.external import events
from packetization_studies.probes.decision import PATHS, tree_maps
from packetization_studies.probes import spec
from . import concentrated, layouts
from .__main__ import replay
from .adapters import SSF


def test_ssf_erased_symbols_use_conditional_means():
    codec = object.__new__(SSF)
    codec.net = SimpleNamespace(motion_decoder=lambda x: x,
                                forward_prediction=lambda ref, mv: ref+mv,
                                res_decoder=lambda x: 2*x[:, :1])
    q = torch.tensor([3., -2.]).reshape(2, 1, 1)
    means = torch.tensor([.5, .125]).reshape_as(q)
    mask = torch.tensor([[True, True], [True, False], [False, True], [False, False]])
    f = SimpleNamespace(encoded=(q, means))
    y = codec.batch(f, mask, None, torch.zeros(4, 1, 1, 1))
    assert y.flatten().tolist() == [-.25, 3.75, -3.25, .75]


def example(channels):
    rng = np.random.default_rng(42)
    planes = tuple(rng.integers(-4, 4, (c, 2, 3)) for c in channels)
    x = torch.zeros(3, 2, 3)
    return Frame(x, x+.3, None, planes, tuple(p.shape for p in planes))


@pytest.mark.parametrize("channels", [(128, 96), (192, 192), (64, 128)])
def test_layout(channels):
    f = example(channels)
    s = spec(f, 1)
    maps, feature, selector = layouts(f, 0, True)
    assert math.comb(sum(channels), sum(channels)//10).bit_length() <= 176
    assert np.array_equal(maps[1:], concentrated(s, bytes.fromhex(selector)))
    assert np.array_equal(layouts(f, 0, False)[0][:2], maps[:2])
    for m in maps:
        assert np.array_equal(np.bincount(m), s.sizes)
    if channels == (128, 96):
        for side in range(2):
            ids, meta = tree_maps(f, 0, side)
            assert np.array_equal(ids, maps[[0, 1+side]])
            assert np.array_equal(meta["feature"], feature)


def test_history():
    f = example((64, 128))
    def step(frame, mask, refresh, ref):
        return ref/2+mask[:, 0, None, None, None]*.25+refresh[:, None, None, None]*.1
    codec = SimpleNamespace(initial=f.clean, batch=step)
    ev = events("test")[0, :3]
    _, flags = replay(codec, [f]*15, ev, None)
    for w in range(3):
        for side in range(2):
            for r in range(3):
                value = np.full(32, .3)
                for i in range(5):
                    t = w*5+i
                    maps = layouts(f, t, True)[0]
                    value = value/2+ev[r, t, maps[(side+1)*PATHS[:, i], 0]]*.25+ev[r, t, 10]*.1
                    assert np.array_equal(flags[w, side*3+r, :, i], value**2 <= .18)
