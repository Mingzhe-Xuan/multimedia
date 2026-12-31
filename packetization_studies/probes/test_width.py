from itertools import product

import numpy as np
import pytest

from packetization.network import EP
from .width import (BITS, COUNT, TIMES, balanced, classify, dictionary, enough, masks, membership,
                    probabilities, summarize)


def test_hidden_state_projection_and_tail_gaps():
    law = EP["EP6"]
    prob = law.equilibrium()
    transition = law.transition()
    c, d = probabilities((4, 5, 6)), probabilities((1, 5, 9))
    for slots, computed in [((0, 1, 2), c), ((0, 4, 8), d)]:
        check = np.zeros(8)
        for path in product(range(3), repeat=slots[-1]+1):
            p = prob[path[0]]
            for a, b in zip(path, path[1:]):
                p *= transition[a, b]
            idx = sum(int(path[t] != 1) << (2-i) for i, t in enumerate(slots))
            check[idx] += p
        np.testing.assert_allclose(computed, check, atol=1.e-12)
    np.testing.assert_allclose([(c-d)[COUNT >= k].sum() for k in (1, 2, 3)],
                               [-.08049637, -.05152916, .13202553], atol=1.e-7)
    with pytest.raises(ValueError):
        probabilities((1, 1, 3))


def test_separated_calibration_and_ties():
    activity = np.zeros((5, 15, 224))
    activity[4, 10, -1] = .1
    public = dictionary(activity)
    assert public.tolist() == [223, *range(111)]
    with pytest.raises(ValueError):
        dictionary(np.zeros((6, 15, 224)))
    nz = np.zeros(224, dtype=int)
    nz[119] = 4
    chosen, _ = membership(public, nz, 5, 9)
    assert chosen.tolist() == list(range(66))


def test_perimeter_and_member_counts():
    for n in (1, 6, 13):
        public = np.arange(112)
        nz = np.arange(224)
        chosen, members = membership(public, nz, n, 97)
        assert chosen.tolist() == list(range(46, 112))
        assert members.shape == (3, 22*n)
        assert np.array_equal(np.sort(members.ravel()), np.arange(46*n, 112*n))
        x, u = masks(members, n, 97, "A")
        y, v = masks(members, n, 97, "B")
        assert len(u) == len(v) == 158*n//3 and not np.array_equal(u, v)
        assert not x[:, u].any() and not y[:, v].any()
        for z in (x, y):
            for j, group in enumerate(members):
                assert (z[:, group] == BITS[:, j, None]).all()
            assert np.array_equal(z.sum(-1), COUNT*22*n + 158*n-len(u))
        assert np.array_equal(x, masks(members, n, 97, "A")[0])


def test_gates_require_all_subsets_and_use_original_classes():
    target = np.array([COUNT >= k for k in (4, 3, 2, 1, 0)])
    mixed = np.array([False, True, False, True, False, True, False, True])
    y = np.vstack((target, mixed, COUNT == 1))
    assert classify(y).tolist() == ["never", "G3", "G2", "G1", "always", "mixed", "nonmonotone"]
    a = np.ones((20, 3))
    data = dict(activity=np.zeros((5, 15, 224)), table=np.arange(112),
                times=np.tile(TIMES, (20, 1)), source_index=np.repeat(np.arange(5, 25)[:, None], 3, 1),
                bits=BITS, full=a, clean=a, sites=a, lost_outside=a*(158//3))
    first = np.zeros((20, 3, 8), bool)
    first[0:2] = COUNT == 3
    first[2:4] = COUNT >= 2
    category = classify(first)
    assert enough(category)
    data.update(category=category, passed=first, mse=3-first.astype(int), failed=first & False,
                B_failed=first & False, perimeter=a, B_perimeter=a+1,
                mask_sha=a, B_mask_sha=a+1)
    for invert in (False, True):
        other = first.copy()
        if invert:
            other[:4] = first[:4][::-1]
        data.update(B_passed=other, B_mse=3-other.astype(int))
        result = summarize(data)
        assert result["decision"] == (not invert)
        assert result["interventions"] == 960
    first[0, 0, -1] = False
    data.update(category=classify(first), mse=3-first.astype(int))
    assert not enough(data["category"])
    with pytest.raises(ValueError):
        summarize(data)
    result = summarize({k: v for k, v in data.items() if not k.startswith("B_")})
    assert not result["decision"] and result["interventions"] == 480


def test_marginal_slots_and_reshuffled_shares():
    for spread, positions in [(False, (1, 2, 3)), (True, (1, 4, 7))]:
        p, h = balanced(spread)
        assert h.shape == (3, 10) and (h == [1] + [2]*8 + [1]).all()
        assert np.isclose(p.sum(), 1.)
        for k in range(4):
            target = probabilities(positions)[COUNT == k].sum()
            group = p[COUNT == k]
            np.testing.assert_allclose(group, target/len(group))
