import numpy as np
import pytest

from packetization.strategies import Spec
from . import focal as a


TABLE = np.r_[a.CORE, [i for i in range(224) if i not in a.CORE][:90]]


@pytest.mark.parametrize("n", [4, 5, 6, 7, 8])
def test_focal_swap_geometry(n):
    spec = Spec(((128, n, 1), (96, n, 1)), 10, 123, 1, "EP6")
    m, tail, (x, y), f = a.halves(spec, TABLE)
    assert len(tail) == n*224 % 10 and m[:, tail].all()
    assert not m[:, x].any()
    assert len(x) == len(y) == len(f) == 11*n
    assert m[0, f].all() and not m[0, y].any()
    assert m[1, y].all() and not m[1, f].any()
    assert set(np.r_[x, y]//n) == set(a.CORE)
    assert not set(f//n) & set(TABLE)
    assert (~m).sum(1).tolist() == [n*224//10]*2
    with pytest.raises(ValueError):
        a.halves(spec, TABLE[::-1])


def test_stationary_and_mirror():
    assert a.marginal(2) == pytest.approx(.513710, abs=1e-6)
    assert a.marginal(11) == pytest.approx(.457529, abs=1e-6)
    assert a.marginal(20) == pytest.approx(.456985, abs=1e-6)
    for pattern in range(16):
        y = np.array([pattern >> i & 1 for i in (3, 2, 1, 0)]).reshape(2, 2)
        for combo in range(16):
            l, r, p, q = [combo >> i & 1 for i in range(4)]
            actual = .5*(y[r, p]+y[l, q]-y[r, q]-y[l, p])
            assert actual == .5*(r-l)*(p-q)*a.interaction(y)


def test_paired_threshold_uses_same_video_and_window():
    raw = np.ones((25, 3, 2, 2, 3))
    a0 = np.array([[4, 4, 4], [1, 4, 1]])
    b0 = np.array([[1, 4, 1], [1, 1, 1]])
    raw[:4, :2] = [a0, b0]
    def evaluate():
        return a.summarize(dict(mse=raw, passed=raw <= 2, clean=np.ones((25, 3, 2)),
                                packets=np.ones((25, 3, 3, 2, 11), bool), table=TABLE,
                                time=np.tile([1, 6, 11], (25, 1))))
    assert evaluate()["decision"] and evaluate()["flip"] == 8
    raw[3, 1] = 1
    assert not evaluate()["decision"]
    raw[3, 1] = [a0, b0]
    raw[5] = [b0, a0]
    assert not evaluate()["checks"]["interaction"]
    raw[0, 0, 0, 1, 2] = 4
    with pytest.raises(ValueError):
        evaluate()
