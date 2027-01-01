import numpy as np

from .sequencer import D, fit, select, compare, ACTIONS


def test_four_schedules_and_no_peeking():
    y = np.zeros((22, 25, 3, 15))
    x = np.ones((25, 3, 4))
    y[[6, 7]] = .8
    y[[0, 1]] = .6
    y[[2, 3]] = .9
    y[D] = .5
    y[6, 0] = -100.
    actions, mirror, _ = fit(x, y, "adaptive")
    assert (actions[0] == 6).all() and (mirror[0] == 7).all()
    assert (actions[1:] == 0).all() and (mirror[1:] == 1).all()
    assert (fit(x, y, "far")[0] == 2).all()
    assert (fit(x, y, "near")[0] == 0).all()
    assert (fit(x, y, "prefix")[0] == D).all()
    for name in ACTIONS:
        tied = fit(x, np.zeros_like(y), name)[0]
        assert (tied == (0 if name == "prefix" else D)).all()


def test_all_repeats_share_action():
    y = np.arange(22*25*45).reshape(22, 25, 3, 15)
    z = select(y, np.tile([D, 6, 0], (25, 1)))
    for i, k in enumerate([D, 6, 0]):
        assert np.array_equal(z[..., i*5:i*5+5], y[k, ..., i*5:i*5+5])
    b = np.ones((3, 25, 3, 15), bool)
    b[0, :3] = False
    b[2, 1] = False
    out = compare(b, ["A", "B", "C"], 1)
    assert out["net"] == 45 and out["best"] == "C"
    assert out["omit"][1] == 0 and out["omit"][0] == 45
