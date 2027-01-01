from itertools import product
import numpy as np
import pytest

from packetization.strategies import Spec
from .moments import ACTIVE, GROUPS, PLAN, choose, positions, bounds


@pytest.mark.parametrize("size", [(3, 3), (7, 9), (8, 8), (8, 16), (11, 13)])
def test_positions(size):
    s = Spec(((128, *size), (96, *size)), 10, 91, 2, "iid30")
    ids, order, g, tail, spare = positions(s)
    n = np.prod(size)
    q, r = divmod(34*n, 9)
    assert len(tail) == r and g.shape == (11, q)
    assert np.array_equal(np.sort(order), np.arange(9))
    assert np.array_equal(np.sort(np.r_[g[:9].ravel(), tail, spare]), np.arange(s.units))
    assert np.isin(g[:9]//n, ACTIVE).all() and not np.isin(spare//n, ACTIVE).any()
    assert np.array_equal(ids[:, g], np.broadcast_to(GROUPS[:, :, None], (2, 11, q)))
    assert np.all(ids[:, tail] == 8)
    assert np.array_equal(np.flatnonzero(ids[0] != ids[1]), np.sort(g[[4, 7, 9, 10]].ravel()))
    for row in ids:
        assert np.array_equal(np.bincount(row), s.sizes)
        for state in (np.ones(10), np.zeros(10), np.eye(10)[0], np.arange(10)%2):
            assert np.sum(state[row]) == s.sizes @ state
    assert np.array_equal(positions(s)[0], ids)
    changed = positions(s, 1)
    assert not np.array_equal(changed[0], ids)
    assert np.array_equal(changed[3], tail) and np.array_equal(changed[4], spare)


def test_lost_third_order():
    counts, probs = [], []
    for mapping in GROUPS[:, :9]:
        _, a = np.unique(mapping, return_counts=True)
        counts.append([a.sum(), (a*a).sum(), (a*(a-1)).sum(), (a*(a-1)*(a-2)).sum()])
        freq = np.zeros(10, int)
        for b in product([0, 1], repeat=3):
            freq[a @ b] += 3**sum(b)*7**(3-sum(b))
        probs.append(freq)
    assert counts == [[9, 33, 24, 48], [9, 33, 24, 60]]
    w = probs[1]-probs[0]
    assert np.array_equal(w, [0, -147, 294, 0, -231, 21, 0, 126, -63, 0])
    assert not (w @ np.vander(np.arange(10), 3)).any()


def test_sequences_and_invalid_codes():
    for i, seq in enumerate(PLAN):
        assert "".join("AB"[choose(bytes([i+2]), t)] for t in range(1, 16)) == seq*3
    for value in (b"", b"\x08", b"\x01", b"\x02\x01", 0):
        with pytest.raises(ValueError):
            choose(value, 1)


def test_both_bounds_with_integer_cutoffs():
    w = np.zeros((8, 25, 3), int)
    w[0, :10, 0] = 10
    w[1, 10:20, 0] = 10
    other = np.zeros(25, int)
    other[:5] = [30, 30, 30, 30, 23]
    assert bounds(w, other)["net"] == 57 and bounds(w, other)["decision"]
    other[4] += 1
    assert not bounds(w, other)["checks"]["overall"]
    fixed = np.full_like(w, 12)
    fixed[0, :4, 0] = 0
    fixed[0, 4, 0] = 3
    fixed[1:6] = np.roll([fixed[0]]*5, 6, axis=1)
    assert bounds(fixed, other)["mean_numerator"] == 342
    fixed[0, 4, 0] += 1
    assert bounds(fixed, other)["mean_numerator"] == 341
    assert not bounds(fixed, other)["checks"]["allocation"]
