import numpy as np
import pytest

from packetization.strategies import Spec
from .twins import (XZ, ALL, MAIN, POLES, ACTIVE, weights, contrast, layout, groups, integrate,
                    margins, opportunity, stages, summarize)


@pytest.mark.parametrize("h,w", [(8, 8), (16, 24), (48, 80)])
def test_masks(h, w):
    spec = Spec(((128, h, w), (96, h, w)), 10, 128, 1, "EP6")
    p, q = (groups(spec, phase) for phase in (0, 1))
    assert np.array_equal(p == 0, q != 0)
    for code in (p, q):
        for group, count in enumerate((4, 2, 1, 1)):
            assert np.all((code.reshape(34, h, w) == group).sum(2) == count*w//8)
        for slots in ALL:
            ids = layout(spec, code, slots)
            assert np.array_equal(np.bincount(ids), spec.sizes)
            assert np.array_equal(ids.reshape(224, -1)[ACTIVE], np.array(slots)[code]-1)
        x, z = (layout(spec, code, a) for a in XZ)
        assert np.count_nonzero(x != z) == 4*34*h*w//8
        assert np.array_equal(x == 1, z == 1)
        assert np.array_equal(x == 8, z == 8)


def test_mass_and_complement():
    d = contrast()
    assert np.allclose(d, [-.072818, -.023918, -.019297, .116033], atol=1e-6)
    quota = POLES @ [4, 2, 1, 1]
    x, z = map(weights, XZ)
    assert np.allclose((x @ (quota >= 4), z @ (quota >= 4)), [.70599, .82203], atol=1e-5)
    assert np.allclose((x @ (quota >= 6), z @ (quota >= 6)), [.60730, .49127], atol=1e-5)
    assert np.max(abs(weights(XZ[0], 1)-x)) > 1e-5
    assert np.max(abs(weights(XZ[1], 11)-z)) < 1e-12
    threshold = np.where(np.arange(25) < 12, 4, 6)[:, None, None]
    y = np.broadcast_to(quota >= threshold, (2, 25, 3, 16))
    raw = y[..., MAIN]
    assert all(stages(raw).values())
    assert np.isclose(opportunity(margins(raw[0])["g"]), 100*12/25*d[-1])
    r = summarize(dict(full=y, passed=raw, **{k: np.stack([v, v]) for k, v in margins(raw[0]).items()}))
    assert r["decision"] and r["measured"] == 2400
    assert r["marginal"][0]["counts"]["both"] == [39, 36]
    assert not stages(np.zeros_like(raw[:1]))["primary"]


def test_random_response_and_nonlinearity():
    y = np.random.default_rng(125).random((2, 25, 3, 16)) > .25
    ans = integrate(y)
    assert ans["native"].shape == ans["stationary"].shape == (2, 25, 3, 16)
    assert np.any(abs(ans["native"]-ans["stationary"]) > 1e-4)
    sole_c = np.broadcast_to(POLES[MAIN, 2] & POLES[MAIN, 0], (25, 3, 8))
    r = margins(sole_c)
    assert (r["second"] > 0).all()
    assert (r["interaction"] == 0).all()
    assert np.max(abs(r["avg"]-r["additive"])) < 1e-12
