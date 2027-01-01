import numpy as np
import pytest
import torch
from .texture import (triples, scores, concordance, summarize, coordinates, corners, bilinear,
                      differences, NAMES)


def test_triples_cover_motion_only():
    data = np.array([0, 1, 2, 9, 3, 4, 5, 6, 7, 8, 0, 1, 9])
    m = triples(data, 10)
    assert (~m[:, :10]).sum() == 30
    assert np.all(m[:, 10:]) and np.array_equal(~m[9, :10], np.isin(data[:10], [9, 0, 1]))
    with pytest.raises(ValueError):
        triples(np.array([-1, 1, 2]), 2)


def test_borders_and_fractional_pixels():
    r = torch.arange(6, dtype=torch.float64).view(1, 2, 3)
    x, y = coordinates(r)
    for f in (corners, bilinear):
        assert torch.allclose(f(r, x, y), r)
        result = f(r, x+.5, y-.25)
        assert torch.allclose(result, torch.tensor([[[.5, 1.5, 2.], [2.75, 3.75, 4.25]]], dtype=r.dtype))
        assert torch.equal(f(r, x+9, y-8), torch.full_like(r, 2))


def test_texture_degenerate_sign_and_direction():
    r = torch.arange(7, dtype=torch.float64).repeat(3, 8, 1)
    e = torch.zeros(2, 8, 7, dtype=r.dtype)
    e[0] = .5
    xy = coordinates(r)
    a, b = scores(r, e, xy, crop=2)
    torch.testing.assert_close(a, b, atol=1e-14, rtol=1e-14)
    assert a[0, 0] > a[1, 0] and a[1, 0] < 1e-28
    assert torch.allclose(a[0, 1], a[-1, 1])
    assert torch.equal(differences(r, e, xy, 2, corners), differences(r, -e, xy, 2, corners))
    assert differences(r*0, e, xy, 2, corners).sum() == 0
    torch.testing.assert_close(scores(r, -e, xy, 2)[0], a)


def test_explicit_random_shifted_and_angled():
    g = torch.Generator().manual_seed(29)
    for size in (7, 8):
        r = torch.randn(3, 5, size, generator=g, dtype=torch.float64)
        e = torch.randn(2, 5, size, generator=g, dtype=torch.float64)*4
        a, b = scores(r, e, coordinates(r), 1)
        torch.testing.assert_close(a, b, rtol=0, atol=1e-12)


def test_rank_ties_sources_and_fixed_denominator():
    actual = np.broadcast_to(np.arange(10.)[None, None, :, None], (25, 3, 10, 2)).copy()
    d = np.repeat(actual[..., None, :], len(NAMES), axis=-2)
    d[..., 1, :] = 9-d[..., 1, :]
    d[..., 2, :] *= 0
    d[0, 0, 1, 0, :] = 1e-12
    pairs = concordance(d, actual)
    assert pairs.shape == (25, 3, 45, 6, 2)
    assert np.all(pairs[..., 1, :] == -1) and np.all(pairs[..., 2, :] == 0)
    assert pairs[..., 0, 0].sum() == 25*3*45-1
    x = dict(d=d, explicit=d, actual=actual, errors=np.zeros(1), intact=np.zeros(1))
    out = summarize(x)
    assert out["decision"] and out["wins"][1][0] == 25
    d[..., 2, :] = d[..., 0, :]
    assert not summarize(x)["decision"]
    d[0, 0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        concordance(d, actual)
