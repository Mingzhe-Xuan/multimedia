import hashlib
import math

import numpy as np
import pytest

from packetization.benchmark.plan import public_seed
from packetization.strategies import Spec, Strategy
from packetization_studies.probes import fixed


@pytest.mark.parametrize("shape", [(1, 4), (3, 3), (4, 5), (7, 13), (32, 40), (72, 128)])
def test_quota_matches_fixed_study(shape):
    m, r = [(c, *shape) for c in (128, 96)]
    policy = Strategy("idea_901")
    spec = Spec((m, r), 10, public_seed(10, 3), 3, "iid30")
    ids, header = policy.packetize(spec, (np.zeros(m, np.int8), np.ones(r, np.int8)))
    assert header == b""
    expected = fixed.layout(spec, "quota", b"")
    assert np.array_equal(ids, expected)
    motion = math.prod(m)
    for j in range(1, 11):
        assert (ids[:motion] < j).sum() == motion*j//10
    keep = np.arange(10) % 3 != 0
    restored, actual = policy.restore_layout(spec, b"", keep)
    assert np.array_equal(ids, restored)
    assert np.array_equal(actual, keep[ids])
    assert hashlib.sha256(ids.astype("<i4").tobytes()).digest() == hashlib.sha256(
        expected.astype("<i4").tobytes()).digest()
    other = Spec((m, r), 10, public_seed(10, 3), 3, "EP6")
    assert np.array_equal(policy.layout(other, b""), ids)
    with pytest.raises(ValueError):
        policy.layout(spec, b"x")


def test_wrong_quota_geometry():
    policy = Strategy("idea_901")
    for planes, n in [(((1, 4, 8),), 10), (((128, 4, 8), (96, 4, 8)), 9),
                      (((128, 4, 8), (96, 4, 7)), 10), (((128, 4, 8), (95, 4, 8)), 10)]:
        with pytest.raises(ValueError):
            policy.layout(Spec(planes, n, 0, 1, "iid30"), b"")
