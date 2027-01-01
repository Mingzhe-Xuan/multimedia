from types import SimpleNamespace

import numpy as np
import pytest

from packetization.strategies import Spec
from packetization_studies.offline import regret
from .branches import BASE, FIXED, TRIALS, paths, maps_for, window_controls, summarize
from .coupling import arms
from .fixed import channel_values


def test_reset_never_merges_prefixes_before_boundary():
    actions = np.zeros((3, 10), int)
    actions[1, :2] = 2
    actions[2, 1] = 2
    items = list(paths(actions))
    assert [len(set(keys)) for keys in items] == [2, 3, 3, 3, 3, 1, 1, 1, 1, 1]
    assert items[4][2] == (0, 2, 0, 0, 0)


def test_matches_energy_endpoints():
    spec = Spec(((128, 8, 11), (96, 8, 11)), 10, 299, 1, "iid20")
    p = [np.random.default_rng(k).integers(-3, 4, size=shape) for k, shape in enumerate(spec.planes)]
    b, maps, sha, info, selector = maps_for(spec, SimpleNamespace(planes=p))
    old = list(arms(spec, *channel_values(p)[1:]))
    assert b in range(10) and sha.shape == (7,) and info.shape == (7, 10)
    assert np.all(info > 0) and selector == old[6][0].hex()
    assert np.array_equal(maps[5:], np.stack([old[6][1], old[7][1]]))


def test_window_controls_are_held_out_and_use_whole_windows():
    rng = np.random.default_rng(202701)
    err = rng.uniform(0, 4, (32, 25, 3, 15))
    clean = np.ones((25, 15))
    x = rng.normal(size=(25, 3, 6))
    summary = (x[..., :4], x[..., 0], x[..., 1], x[..., :3])
    names, ids, q = window_controls(err, clean, x, summary)
    assert len(names) == 50 and ids.shape == (18, 25, 3)
    assert names[-2:].tolist() == ["tri-R", "tri-U"]
    assert set(names[ids[-2]].ravel()) <= {"D", "C", "R"}
    err[:, 4] = 4-err[:, 4]
    _, new, other = window_controls(err, clean, x, summary)
    assert np.array_equal(new[:, 4], ids[:, 4])
    assert np.array_equal(q["pred_U"][4], other["pred_U"][4])


def test_ablations_preserved_and_strongest_reselected():
    names = [*TRIALS, *FIXED, *BASE, *map(str, range(18))]
    y = np.zeros((50, 25, 3, 15), bool)
    y[[0, names.index("ungated")], :, 0, :3] = True
    y[names.index("u_gate")] = True
    x = dict(methods=np.array(names), passed=y, clean=np.ones((25, 15)),
             mse=np.where(y, .1, 3.), nodes=np.ones((25, 15)), ssim=y.astype(float))
    r = summarize(x)
    assert r["decision"] and r["net"] == 75 and r["totals"]["u_gate"] == 1125
    y[-1, :, 0, 0] = True
    x["mse"] = np.where(y, .1, 3.)
    assert not summarize(x)["decision"] and summarize(x)["net"] == 50
    y[-1] = False
    y[-1, :3, :2, :3] = True
    x["mse"] = np.where(y, .1, 3.)
    state = summarize(x)
    assert state["net"] == 57 and state["decision"]
    y[-1, 3, 0, 0] = True
    with pytest.raises(ValueError):
        summarize(x)
    x["mse"] = np.where(y, .1, 3.)
    assert summarize(x)["net"] == 56 and not summarize(x)["decision"]


def test_all_registered_and_no_ablation_removed():
    assert set(TRIALS) == set(regret.REGISTERED + regret.ABLATIONS + ("main",))
