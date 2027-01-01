import numpy as np
import pytest
from .pulse import (CHOICES, BITMAPS, METHODS, capacity, energies, sums, matcher, select,
                    convolution, directed)


def test_full_convolution():
    h = np.zeros((3, 4, 5))
    h[0, 0, 0] = 1.
    assert convolution(h, [.5, .5]).shape == (3, 5, 6)
    assert np.allclose(energies(h)[:4], [1, 1/4, 1/4, 1/16])
    h[0, 0, 1] = 1.
    assert np.allclose(energies(h)[:3], [2, 26/36, 3/4])
    h[0, 0, 1] = -1.
    assert np.allclose(energies(h)[:3], [2, 5/18, 1/4])
    assert not energies(0*h).any()


def test_no_subtraction_and_ties():
    assert len(CHOICES) == 48620 and np.array_equal(BITMAPS, ~BITMAPS[::-1])
    e = np.ones(18)
    a = np.ones(18)
    t = np.linspace(.1, .95, 18)
    table = np.stack((a, t, np.ones_like(t)), 1)
    b = select(e, table, 10)
    assert b["identified"] and b["directed"] and b["gap"] >= .05
    assert np.array_equal(b["masks"][0], BITMAPS[0])
    assert np.array_equal(b["masks"][1], BITMAPS[-1])
    assert np.array_equal(b["masks"][15], BITMAPS[0])
    assert np.array_equal(b["masks"], select(e, table, 10)["masks"])
    e[0] = 1e18
    assert sums(e)[-1] == 9
    assert not select(e, table, 8)["identified"]
    for z in (np.zeros(18), np.eye(18)[0]):
        row = select(z, table, 7)
        assert not row["directed"] and not row["identified"]
        assert (row["masks"][:6] == BITMAPS[0]).all()
    t[:] = 1
    idx, count = matcher(sums(a))
    assert count == len(CHOICES) and directed(sums(a), sums(t), idx) == (0, 0, 0.)


def test_fallback_and_contrast_ties():
    idx, count = matcher(np.array([8., 8., 1., 1.]))
    assert idx.tolist() == [0, 3] and count == 0
    j, k, contrast = directed(np.ones(4), np.array([0., 0., .0500000000001, .0499999999999]),
                              np.arange(4))
    assert (j, k) == (0, 3) and contrast == .0499999999999 < .05


def test_pair_matching_and_capacity():
    a = np.array([7., 5., 10., 10., 11., 11., 4., 3.])
    i, n = matcher(a)
    assert n == 4 and i.tolist() == [2, 3, 4, 5]
    e = np.zeros((25, 15, 18))
    z = np.broadcast_to(BITMAPS[0], (25, 15, len(METHODS), 18)).copy()
    z[0, :, 1] = BITMAPS[-1]
    e[0, [3, 4, 5, 14], 1] = 1
    count, effective = capacity(z, e)
    assert count[0] == (2+5+1)*3 and count[1:].sum() == 0 and effective.sum() == 4
    with pytest.raises((ValueError, RuntimeError, AssertionError)):
        capacity(z[:, :-1], e)
