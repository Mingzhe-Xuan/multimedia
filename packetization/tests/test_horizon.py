import numpy as np
import pytest

from packetization.benchmark.plan import traces
from packetization.configs import Design
from packetization.network import EP, rates, trace
from packetization.network.diagnostics import describe, marginals


@pytest.mark.parametrize("name", tuple(EP))
def test_finite_marginals(name):
    p = EP[name]
    first = (1-p.good_stay + min(1-p.bad_exit_good, p.bad_stay) + 1-p.intermediate_stay)/3
    expected = marginals(name, 15, 11)
    assert first == pytest.approx(expected[0, 0])
    assert np.allclose(marginals("steady_" + name, 15, 11), rates(name)[0])
    assert abs(expected[-1, -1] - rates(name)[0]) < 1e-8
    for seed in range(6):
        a = trace(name, seed, 15, 11).ravel()
        b = trace("steady_" + name, seed, 15, 11).ravel()
        # Once the same state is reached, the remaining draws agree.
        shared_loss = np.flatnonzero((~a) & (~b))
        if len(shared_loss):
            assert np.array_equal(a[shared_loss[0]:], b[shared_loss[0]:])


def test_initialization_bias():
    assert marginals("EP1", 3, 10).mean() == pytest.approx(.133875, abs=1e-6)
    assert marginals("EP1", 15, 11).mean() == pytest.approx(.026199, abs=1e-6)
    for name in ("burst2", "burst8", "iid10"):
        assert np.allclose(marginals(name, 15, 11), .1)
    assert marginals("single", 2, 10).sum() == 2
    d = Design("grace", "dev", 10, "2048", 2, ("EP4", "steady_EP4"), "diagnostic")
    a, b = [traces(d, "abc", ch) for ch in d.channels]
    assert np.array_equal(a[0].ravel()[-50:], b[0].ravel()[-50:])


def test_burst_edges():
    groups = [[("1", np.array([[True, False]])), ("2", np.array([[False, True]]))]]
    assert describe("iid10", groups, "grace")["bursts"] == 2
    assert describe("iid10", groups, "resicomp")["mean_run"] == 2
    assert describe("clean", [[("x", np.ones((3, 2), bool))]], "grace")["mean_run"] is None
