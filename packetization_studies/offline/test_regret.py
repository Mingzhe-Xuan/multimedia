import numpy as np

from .regret import C, D, M, R, U, fitted, decide, compare, inspect


def test_holdout_and_logical_prediction():
    r = np.random.default_rng(5981)
    x = r.normal(size=(25, 15, 6))
    x[..., -1] = 4
    y = r.random((25, 3, 3, 2, 5, 2)) > .6
    a, b, params = fitted(x, y)
    assert a.shape == (25, 15, 2, 5, 2) and b.shape == (25, 15, 5, 2)
    assert np.all(params["scale"][:, -1] == 1)
    y[2] = ~y[2]
    u, v, _ = fitted(x, y)
    assert np.array_equal(u[2], a[2]) and np.array_equal(v[2], b[2])
    assert not np.array_equal(u[1], a[1])


def test_gate_and_regret_ties():
    p = np.zeros((25, 15, 2, 5, 2))
    assert all((a == D).all() for a in decide(p, p[:, :, 0]).values())
    p[:, :, 0, D] = 1.
    p[:, :, 1, C] = .25
    p[:, :, 0, R] = .3
    p[:, :, 1, R] = .1
    p[:, :, 0, U] = .3
    p[:, :, 1, U] = .1
    direct = .2*p[:, :, 0]+.8*p[:, :, 1]
    direct[:, :, M] = 1
    values = decide(p, direct)
    assert (values["main"] == R).all() and (values["weighted"] == D).all()
    assert (values["four"] == M).all() and (values["u_gate"] == U).all()
    assert (values["direct"] == D).all()
    p[:, :, :, R, 0] = 0
    p[:, :, :, R, 1] = 1
    choices = decide(p, direct)
    assert (choices["main"][:, 4::5] == D).all() and (choices["now"] == D).all()
    assert (choices["window"] == R).all()


def test_suffix():
    a = np.zeros((25, 15), int)
    b = a.copy()
    b[0, [0, 2, 5, 10]] = C
    b[1, 1] = R
    assert compare(a, b)["ceiling"] == 57
    assert compare(a, a)["ceiling"] == 0
    assert compare(a, b)["windows"] == 4
    b[0, 0] = D
    assert compare(a, b)["ceiling"] == 51
    from .regret import REGISTERED, ABLATIONS
    controls = {k: b for k in REGISTERED}
    extras = {k: a for k in ABLATIONS}
    evidence = inspect(dict(main=a, **controls, **extras))
    assert not evidence["decision"] and evidence["minimum"] == 51
    a[:5, 0] = R
    observed = inspect(dict(main=a, **controls, **extras))
    assert observed["decision"] and observed["minimum"] >= 57
    assert observed["expanded_minimum"] == 0
    assert not inspect(dict(main=a, **controls, **extras) | {"weighted": a})["decision"]
