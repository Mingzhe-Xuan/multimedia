import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from packetization.codecs import Frame
from packetization_studies.external import events
from packetization_studies.probes.decision import PATHS, tree_maps
from packetization_studies.probes import spec
from . import WEIGHTS, concentrated, layouts
from .__main__ import replay
from .adapters import SSF
from .dcvc import INTRA, restore
from .report import best_gap, intervals, measures, resample, subsets
from .pixels import verify


def test_pixels():
    rgb = np.arange(256, dtype=np.uint8)
    x = rgb.astype(np.float32)/255
    assert verify(rgb, x, rgb*np.float32(1/255)) <= np.finfo(np.float32).eps
    for altered in (x+1e-5, x+1/255):
        with pytest.raises(ValueError):
            verify(rgb, x, altered)


def test_weight_pins():
    hashes = [INTRA, *WEIGHTS.values()]
    assert len(set(hashes)) == 7
    assert all(len(bytes.fromhex(v)) == 32 for v in hashes)
    for level, sha in [(3, "9c8b998d"), (5, "1dd7d574"), (7, "4d867411")]:
        assert WEIGHTS[f"ssf{level}"].startswith(sha)


def test_summary():
    e = np.full((2, 1, 1, 5, 15), .001)
    e[1, 0, 0, 0, :4] = .01
    x = measures(dict(mse=e, ssim=1-e, clean=np.full((2, 15), .0005)))
    np.testing.assert_allclose(x[:, 0, 0, 0], [100, 7100/75])
    np.testing.assert_allclose(x[:, 0, 0, 3], [30, 20])
    w = resample(np.array(["a", "a", "b", "b"]), 100)
    np.testing.assert_allclose(w[:, :2].sum(1), .5)
    np.testing.assert_allclose(intervals(np.array([[1], [1], [-1], [-1]]), w), 0)


def test_best_reselects_and_dedup_keeps_first():
    x = np.zeros((2, 1, 11, 6))
    x[:, :, 2:4] = .6
    x[0, :, 4] = 1
    x[1, :, 5] = 1
    result = best_gap(x, np.eye(2))
    np.testing.assert_allclose(result[0, 0], [-.1, .4, .4])
    v = dict(dataset=np.array(["a", "a", "b"]), pixels=["x", "y", "x"])
    assert dict(subsets(v))["UNIQUE"].tolist() == [True, True, False]


def test_dcvc_spatial_prior():
    q = torch.arange(16.).reshape(1, 4, 2, 2)
    obj = SimpleNamespace(separate_prior=lambda p: p.chunk(3, 1),
                          get_mask_four_parts=lambda *args: torch.eye(4).reshape(4, 1, 1, 2, 2),
                          prior=lambda x: torch.cat([x, x], 1))
    for i in range(1, 4):
        setattr(obj, "prior_adaptor_"+str(i), lambda x, i=i: x[:, :4]*0+i)
    y = restore(obj, q, torch.zeros(1, 12, 2, 2), "prior")
    order = torch.tensor([[0, 3, 2, 1], [3, 0, 1, 2], [2, 1, 0, 3], [1, 2, 3, 0]])
    assert torch.equal(y, (q+order.reshape_as(q))*.5)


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
    def cached_step(frame, mask, refresh, ref):
        y = step(frame, mask, refresh, ref["history"])
        return dict(ref_frame=y, history=y)
    f.state = dict(ref_frame=f.clean[None], history=f.clean[None])
    cached = SimpleNamespace(initial=f.clean, start=f.state, batch=cached_step)
    assert np.array_equal(flags, replay(cached, [f]*15, ev, None)[1])
    for w in range(3):
        for side in range(2):
            for r in range(3):
                value = np.full(32, .3)
                for i in range(5):
                    t = w*5+i
                    maps = layouts(f, t, True)[0]
                    value = value/2+ev[r, t, maps[(side+1)*PATHS[:, i], 0]]*.25+ev[r, t, 10]*.1
                    assert np.array_equal(flags[w, side*3+r, :, i], value**2 <= .18)
