import numpy as np
import pytest

from .twfit import project, direction, contrast, fit, net, summary


def test_probability_and_signs():
    d = contrast()
    assert np.allclose(d, [-.072818, -.023918, -.019297, .116033], atol=1e-6)
    h = np.array([[0, 0, 1, 1, 1], [0, 0, 0, 0, 1]])
    assert np.allclose(direction(h, d), [-d[3], d[3]])
    assert net(np.array([-1, 1]), direction(h, d)) == pytest.approx(50*d[3])


def test_isotonic_projection():
    x = np.array([[-1., .3, .6, .1, 1.2], [1., .7, .5, .2, -.4]])
    assert np.allclose(project(x), [[0., .3, .35, .35, 1.], [.4]*5])
    assert np.array_equal(project(project(x)), project(x))


def test_isolation_and_projection():
    rng = np.random.default_rng(526)
    x = rng.normal(size=(25, 3, 4))
    y = rng.random((2, 25, 3, 8)) > .5
    y[1, ..., [0, 7]] = y[0, ..., [7, 0]]
    y[0, 2, 2, 7] ^= True
    with pytest.raises((ValueError, RuntimeError, AssertionError)):
        fit(x, y, contrast())
    y[0, 2, 2, 7] ^= True
    p = fit(x, y, contrast())
    y[:, 7] = ~y[:, 7]
    q = fit(x, y, contrast())
    assert np.array_equal(p["predictions"][7], q["predictions"][7])
    assert p["error"] < 1e-10 and (np.diff(p["projected"], axis=-1) >= 0).all()
    assert summary(p)["X"] == int((p["margin"] > 1e-12).sum())
    z = fit(x, np.ones_like(y), contrast())
    assert not summary(z)["decision"] and np.all(z["signs"] == -1)
