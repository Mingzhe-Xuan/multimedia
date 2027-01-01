import numpy as np
import pytest

from .switch import contrasts, design, fit_fold, PATHS, possible, assess, breakdown


def tree(n=25):
    rng = np.random.default_rng(13)
    ids = (2**np.arange(1, 6)-2)[None]+(np.arange(32)[:, None] >> np.arange(4, -1, -1))
    d = rng.uniform(.5, 3, (n, 3, 3, 62))
    return dict(indices=ids, raw=d, passed=d <= 2, events=rng.random((n, 3, 15, 11)) > .3,
                main_received=rng.random((n, 3, 15)) > .3, clean=np.ones((n, 15)),
                profiles=rng.normal(size=(n, 2)))


def test_design_ties_and_window_reset():
    x = np.broadcast_to(np.arange(375)[:, None], (375, 4)).copy().reshape(25, 15, 4)
    x[24] = 44
    mats, cuts = design(x, np.arange(24))
    assert np.array_equal(cuts[:, 1], np.arange(45, 360, 45)-1)
    assert [k.shape[-1] for k in mats] == [4, 8, 12, 16, 20]
    assert np.all(mats[4][-1, 4:] == 0)
    assert np.all(mats[1][9, 4:] == 1)


def test_individual_histories():
    x = tree(2)
    y = x["passed"][..., x["indices"]].reshape(6, 3, 32, 5)
    for t in range(1, 5):
        M, g, I, coverage, direct = contrasts(y, t)
        for h in range(2**(t-1)):
            weights = np.arange(2**(4-t))
            d = (4*h+np.arange(4)[:, None])*len(weights)+weights
            v = y[:, :, d, t:].mean(-1)
            a, b = v[:, :, 1]-v[:, :, 0], v[:, :, 3]-v[:, :, 2]
            mask = y[:, :, d[0], t-1] & y[:, :, d[2], t-1]
            assert np.allclose(direct[:, 2*h], a.mean((1, 2)))
            assert np.allclose(M[:, h], ((a+b)/2).mean((1, 2)))
            assert np.allclose(I[:, h], (a-b).mean((1, 2)))
            assert np.allclose(g[:, h, 0], ((a-b)*mask).mean((1, 2)))
            assert np.allclose(coverage[:, h], mask.mean((1, 2)))


def test_no_held_out_outcomes_or_future_information():
    x = tree(5)
    rng = np.random.default_rng(4)
    f = rng.normal(size=(5, 15, 4))
    y = x["passed"][..., x["indices"]].reshape(15, 3, 32, 5)
    params = {}
    a, err = fit_fold(f, y, 2, params)
    y[6:9] = ~y[6:9]
    b, _ = fit_fold(f, y, 2, {})
    assert err <= 1e-10 and all(np.array_equal(a[k], b[k]) for k in a)
    f[2, 2:5] += 1000
    c, _ = fit_fold(f, y, 2, {})
    for key in a:
        assert np.array_equal(PATHS[a[key]][0, :2], PATHS[c[key]][0, :2])
        assert np.array_equal(a[key][1:], c[key][1:])
    assert len(a) == 14
    assert set(a["endpoints"]) <= {0, 31}
    assert set(a["onechange"]) <= {0, 1, 3, 7, 15, 31}
    assert params["scores4"].shape == (11, 3, 16)


def test_disagreement_and_mirror_ablation():
    x = tree()
    methods = ["joint", "direct", "noJ"]
    choices = dict(joint=np.full((25, 3), 17), direct=np.full((25, 3), 16), noJ=np.zeros((25, 3), int))
    assert possible(choices["joint"], choices["direct"])["frames"] == 225
    info = breakdown(x, choices["joint"])
    assert len(info["times"]) == 4
    assert sum(a[0] for a in info["times"][2]["strata"]) == 75*3*4
    assert sum(v[0] for k, v in info["bins"].items() if k.startswith("core_")) == 75*3*8*4
    scores = {f"024/{k}·C{i}": np.zeros((25, 3, 15), bool) for i in range(2) for k in methods}
    scores["024/joint·C1"][:] = True
    scores["024/joint·C0"][:, :, 0] = True
    result = assess(scores, choices, 789, x["profiles"])
    assert result["decision"] and len(result["strongest"]) == 4
    assert result["interval"]["delta_pp"] == pytest.approx(100/15)
    scores["fixed"] = np.ones((25, 3, 15), bool)
    assert not assess(scores, choices, 789, x["profiles"])["decision"]
