import json
from pathlib import Path

import numpy as np
import pytest

from . import METHODS, R, burst, events, fit, predict, stats, training


def test_traces():
    for i in range(24):
        e = events(str(i))
        assert e.shape == (6, R, 15, 11)
        assert np.array_equal(e, events(str(i)))
        assert (e[3] >= e[4]).all() and (e[4] >= e[0]).all()
        for j, length in ((1, 2), (2, 8)):
            assert np.array_equal(e[j, :, :, 10], e[0, :, :, 10])
            for a, b in zip(e[0], e[j]):
                keep = b[:, :10].ravel()
                assert a[:, :10].sum() == keep.sum()
                assert (keep & ~np.roll(keep, 1)).sum() == round((~keep).sum()/length)
    for v in (True, False):
        a = np.full((15, 11), v)
        assert np.array_equal(a, burst(a, 2, None))


def test_stats():
    errors = np.ones((3, len(METHODS), R, 15))*2
    errors[:, 3, :, 0] += 1
    out = stats(np.ones((3, 15)), errors, errors*.2)
    assert out["contrasts"][0]["delta_pp"] == pytest.approx(100/15)
    assert out["contrasts"][1]["delta_pp"] == 0
    assert out["methods"]["D"]["count"] == 3*R*15


def verify(root, jobs):
    x, y, _ = training(root)
    a = json.loads((jobs/"offline-prefix-667.json").read_bytes())["channels"]["iid30"]
    b = json.loads((jobs/"offline-switch-712.json").read_bytes())["choices"]
    for i in range(25):
        other = np.arange(25) != i
        model = fit(x[other], y[np.repeat(other, 3)])
        result = predict(model, x[i])
        for k in (2, 3):
            name = METHODS[k].split("/")[1]
            expected = a["masks"][a["selector_names"].index(name)][i]
            assert np.array_equal(result[k], np.repeat(expected, 5))
        for k in range(4, 8):
            name = METHODS[k].split("/")[1]
            assert np.array_equal(result[k].reshape(3, 5) @ (2**np.arange(4, -1, -1)), b[name][i])
    model = fit(x, y)
    z = x[0].copy()
    z[3:] = 0
    assert np.array_equal(predict(model, z)[:, :3], predict(model, x[0])[:, :3])


def test_pinned_choices(tmp_path):
    import os
    if "PACKET_ROOT" in os.environ:
        root = Path(os.environ["PACKET_ROOT"])
        verify(root, root/"jobs")
    else:
        import shutil
        src = Path(".packetlab/reports")
        if not (src/"offline-switch-712.json").exists():
            pytest.skip("development archives not present")
        for name in ("decision-706", "decision_rev-708"):
            target = tmp_path/"reports"/name
            target.mkdir(parents=True)
            shutil.copyfile(src/(name+".tar.gz"), target/"controls.tar.gz")
        verify(tmp_path, src)


def test_replay_audit():
    from .report import audit, compare
    rng = np.random.default_rng(21)
    features = rng.normal(size=(3, 15, 4))
    y = np.zeros((9, 6, 32, 5))
    model = fit(features, y)
    a = predict(model, features[0])
    e = events("test")
    row = dict(dataset="sample", sample="a", feature=features[0], actions=a, events=e,
               clean=np.ones(15), layout=np.zeros((15, 2)), sha="test",
               mse=np.ones((6, 8, R, 15)), ssim=np.ones((6, 8, R, 15)))
    audit(row, ["sample", "a"], model)
    table = compare({k: np.stack([v, v]) for k, v in row.items()})
    assert table["matched8"]["gap_change_pp"] == [0., 0., 0.]
    assert table["matched8"]["mean_run"] > table["matched2"]["mean_run"]
    row["mse"][0, 4, 0, 0] += 1
    with pytest.raises(ValueError, match="prefix changed"):
        audit(row, ["sample", "a"], model)
