import numpy as np
import pytest

from packetization.strategies import Spec
from .carry import (laws, membership, outcomes, effects, summarize, FLAGS, CORE)


@pytest.mark.parametrize("h,w", [(1, 4), (2, 5), (8, 6), (24, 40), (72, 128)])
def test_tails(h, w):
    s = Spec(((128, h, w), (96, h, w)), 10, 1, 1, "EP5")
    a, cnt = membership(s)
    assert np.all(cnt.sum(1) == h*w) and np.ptp(cnt, 1).max() <= 1
    a = a.reshape(224, h, w)
    assert np.all(np.delete(a, CORE, axis=0) == 3)
    for j, k in enumerate(CORE):
        for i in range(h):
            for t in [0, w-1]:
                d = t+5*i if t < w-w % 6 else i*(w % 6)+t-(w-w % 6)
                assert a[k, i, t] == (d+j) % 3


def test_interventions():
    w = laws()
    assert w.shape == (6, 10, 10)
    assert np.allclose(w[0, :2, :2].sum(-1), [.2, .8])
    assert np.max(abs(w[0]-w[4])) > 0.01
    assert np.max(abs(w[3]-w[0])) <= 1e-10
    rng = np.random.default_rng(30)
    p = rng.random((2, 3, 10))
    q = rng.random((2, 3, 10, 10))
    f, v = outcomes(p, q, w[1:4])
    assert f.shape == (2, 3, 2) and v.shape == (2, 3, 2, 2)
    assert v[0, 0, 1, 0] == pytest.approx((q[0, 0, 2:, :2]*w[1, 2:, :2]).sum())
    y2 = np.tile(q[..., :1, :], (1, 1, 10, 1))
    g, a, d, c = effects(outcomes(p, y2, w[0])[1])
    assert g.max() < 1e-12 and (a <= 1e-12).all()


def test_signed_reversal():
    v = np.array([[[0., 1.], [.8, .2]], [[1., 0.], [0., 1.]], [[1., 1.], [0., .8]]])
    g, a, d, c = effects(v)
    assert c.tolist() == [0, 3, 4]
    np.testing.assert_allclose(g, [.3, .5, 0])
    np.testing.assert_allclose(a, [.3, -.5, -.4])
    rates = 1-FLAGS.mean(-1)
    f, q = outcomes((rates <= 1/3+1e-10), (rates[:, None]+rates <= 1/3+1e-10), laws()[-1])
    np.testing.assert_allclose(q, [[.64, .7168], [.7168, .65536]])
    assert ((f[:, None]+q)/2).max() == pytest.approx(.8064)


def test_constant_panel():
    mass = np.zeros((25, 3, 2, 10, 3))
    mass[..., 0] = (3-FLAGS.sum(1))*22
    p = np.ones((25, 3, 10))
    q = np.ones((25, 3, 10, 10))
    x = dict(y1=p.astype(bool), y2=q.astype(bool), first=p, second=q, clean=np.ones((25, 3, 2)),
             weights=laws(), missing=mass, sites=np.full((25, 3, 2), 3), filler=mass[..., 0, :],
             profiles=np.zeros((25, 2)), intact=np.zeros((25, 3)), failed=np.zeros(1, bool))
    out = summarize(x)
    assert not out["decision"] and not out["checks"]["g"]
    assert out["results"]["steady"]["upper_pct"] == pytest.approx(100)
