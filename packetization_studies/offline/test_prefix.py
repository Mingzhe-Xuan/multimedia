import numpy as np
import pytest

from packetization.strategies.baselines import NAMES
from packetization_studies.probes.coupling import ARMS
from . import prefix as a, prefix_fit as f


def brute_cut(x, reward, wt, test):
    v = np.unique(x[wt > 0])
    best = None
    for t in [-np.inf, *((v[:-1]+v[1:])/2), np.inf]:
        for gt in (True, False):
            m = x > t if gt else x < t
            key = (-np.sum(wt*m*reward), sum(wt*m), not gt, t)
            if best is None or key < best:
                best, choice = key, (test > t if gt else test < t, t, gt)
    return choice


def test_counts_tie_and_replicates():
    r = np.random.default_rng(567)
    x = r.integers(6, size=24)
    wt = r.integers(4, size=(41, 24))
    test = np.arange(7)+.5
    for reward in (r.integers(-4, 5, 24), np.zeros(24, int), np.ones(24, int)):
        z = f.cut(x, reward, wt, test)
        for i in range(len(wt)):
            y = brute_cut(x, reward, wt[i], test)
            for obs, expected in zip(z, y):
                np.testing.assert_array_equal(obs[i], expected)
    with pytest.raises(ValueError):
        f.cut(x, reward, wt*0, test)


def test_weighted_regression_omits_absent_source():
    r = np.random.default_rng(1)
    x = r.normal(size=(7, 4))
    x[:, -1] = .4
    y = r.normal(size=(7, 2))
    w = np.array([[3, 0, 2, 1, 4, 0, 1], [0, 1, 2, 3, 4, 5, 6]])
    pred, params = f.ridge(x, y, w, x[:3])
    assert np.all(params["scale"][:, -1] == 1)
    for i, row in enumerate(w):
        v = x.repeat(row, 0)
        m, sd = v.mean(0), v.std(0)
        sd[-1] = 1
        design = np.column_stack((np.ones(len(v)), (v-m)/sd))
        ref = np.linalg.solve(design.T@design + np.diag([0, 4, 4, 4, 4]), design.T@y.repeat(row, 0))
        np.testing.assert_allclose(pred[i], np.column_stack((np.ones(3), (x[:3]-m)/sd))@ref, atol=1e-11)


def test_source_held_out_and_bootstrap_with_refit():
    r = np.random.default_rng(314)
    x = r.normal(size=(6, 3, 4))
    y = r.integers(0, 16, (3, 6, 3))
    d, c = y[0], y[1:]
    features = (x, x[..., 1], x[..., 3], x[..., :3])
    masks = f.choices(features, d, c, .3)
    np.testing.assert_array_equal(f.blind(x, d, .3)["choose"], masks[0])
    scores = f.assign(masks, d, c)
    weights = np.array([[1]*6, [0, 2, 3, 1, 0, 0]])
    refit = f.refit(features, d, c, .3, weights)
    np.testing.assert_array_equal(refit[0], scores[:len(f.RULES)].sum(-1))
    for i, k in enumerate(weights[1]):
        if k == 0:
            continue
        keep = weights[1].copy()
        keep[i] = 0
        ix = np.r_[i, np.arange(6).repeat(keep)]
        ft = tuple(v[ix] for v in features)
        q = f.choices(ft, d[ix], c[:, ix], .3)
        refit[1] -= k*f.assign(q, d[ix], c[:, ix])[:len(f.RULES), :, 0]
    assert (refit[1] == 0).all()
    y[:, 2] = 15-y[:, 2]
    np.testing.assert_array_equal(masks[:, 2], f.choices(features, d, c, .3)[:, 2])
    weights, rejected = f.resample(2, 50)
    assert rejected > 0 and (weights == 1).all()


def test_mechanism_and_trajectory_axes(monkeypatch):
    r = np.random.default_rng(511)
    assert f.reference(.3) == pytest.approx(.388234)
    assert f.reference(.1) == pytest.approx(.737118)
    shape = (25, 15)
    s = dict(nonzero=r.integers(0, 4, shape+(224,)), energy=r.integers(0, 10, shape+(224,)),
             sites=np.full(shape, 11), profiles=r.random((25, 2)), bpp=r.random(shape), clean=r.random(shape))
    x = dict(methods=np.array(ARMS+tuple(NAMES)), events=r.random((25, 2, 3, 15, 11)) < .7,
             erased_totals=r.random((12, 25, 2, 3, 15, 2, 4)), focused=r.integers(0, 10, shape+(2,)),
             mse=r.random((26, 25, 2, 3, 15)), header=np.full((25, 15, 12), "ff"))
    x["passed"] = x["mse"] < .44
    lost, refresh, weak = a.exposure(x, 1)
    assert lost.shape == weak.shape == (2, 25, 3, 3, 5)
    for i, j, k in np.ndindex(2, 3, 3):
        ev = x["events"][2, 1, j, 5*k:5*k+5]
        core = x["focused"][2, 5*k:5*k+5, i]
        np.testing.assert_array_equal(lost[i, 2, j, k], (~ev[np.arange(5), core]).cumsum())
    d = a.windows(x["passed"][list(x["methods"]).index(a.D), :, 1]).sum((1, 3))
    locked = f.blind(f.features(s)[0], d, .3)
    monkeypatch.setattr(a, "resample", lambda n: f.resample(n, 8))
    monkeypatch.setattr(a, "placebo", lambda *args: f.placebo(*args, size=5))
    result = a.evaluate(x, s, 1, locked)
    assert result["shuffled"]["n"] == 5 and not result["decision"]
    assert result["groups"]["all"]["combined"]["count"] == 2250
    assert sum(z[0] for z in result["splits"]["events"].values()) == 1125
    assert len(result["quality"]) == 48
    assert sum(z[0] for z in result["splits"]["bpp"].values()) == 1125
    assert [result["splits"]["temporal"][str(i)][0] for i in range(2)] == [540, 585]
    tied = dict(s, profiles=np.zeros_like(s["profiles"]))
    dmask = np.zeros((25, 3, 3, 5), bool)
    chosen = np.zeros((25, 3), bool)
    chosen[12] = True
    res = a.strata(x, tied, 1, np.stack([dmask, dmask]), dmask, chosen, lost)
    assert res["temporal"]["1"][:2] == [585, 45] and res["temporal"]["0"][:2] == [540, 0]
    assert result["quality"]["prefix_global_energy_rev"]["all"]["rate"] == pytest.approx(result["rates"][0][2])
    a.json.dumps(result, allow_nan=False)
    locked["choose"][0][1] = not locked["choose"][0][1]
    with pytest.raises(ValueError, match="D-only"):
        a.evaluate(x, s, 1, locked)


def test_thresholds_use_the_deployment_mirror():
    hard = dict(sources=6, windows=15, delta_pp=10., mirror_pp=[19, 1],
                combined=dict(gap_pp=60., mismatch_pp=15.), per_repeat=[15, 20, -5])
    easy = dict(hard, delta_pp=-10., mirror_pp=[-15, -5], per_repeat=[-16, -16, 2])
    g = dict(hard=hard, easy=easy)
    stats = dict(point=[5, 2, 5, 2, 1], frozen=[[.01, 10]]*5)
    assert a.gates(g, stats)["decision"]
    stats["point"][2] = 4.99
    assert not a.gates(g, stats)["decision"]
    stats["point"][2] = 6
    stats["frozen"][2] = [0, 12]
    assert not a.gates(g, stats)["decision"]
