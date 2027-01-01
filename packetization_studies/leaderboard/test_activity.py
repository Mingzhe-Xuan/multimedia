import numpy as np
import pytest
from .activity import HIGH, NAMES, high_activity


def test_high_activity_pairing():
    rng = np.random.default_rng(27)
    samples = np.array([f"video-{i}.mp4" for i in range(61) if i % 5 < 2])
    ids = np.array([i for i, s in enumerate(samples) if int(s[6:-4]) in HIGH])
    p = np.zeros((25, 2))
    p[ids, 1] = 1
    events = np.zeros((25, 3, 15, 11), bool)
    seed = np.zeros((25, 15), int)
    clean = rng.uniform(.05, .1, (25, 15))
    repeated = np.repeat(clean[:, None], 3, 1)
    v = dict(samples=samples, events=np.zeros((25, 9, 3, 15), int))
    panel = (repeated, {"a": repeated}, {})
    ref = dict(profiles=p, events=events, seed=seed)
    shape = (len(NAMES), 13, 3, 15)
    x = dict(samples=samples, source_ids=ids, profiles=p, historical=repeated[ids], clean=clean[ids],
             events=events[ids], seed=seed[ids], prior_names=np.array(["a"]),
             prior_passed=np.ones((1, 13, 3, 15), bool), methods=np.array(NAMES),
             mse=np.ones(shape), failed=np.zeros(shape, bool), passed=np.zeros(shape, bool),
             rgb_sha=np.zeros(shape, int), ref_sha=np.zeros(shape, int), ssim=np.ones(shape),
             choices=np.zeros((13, 15, len(NAMES), 64), int),
             heads=np.full((13, 15, len(NAMES)), "00"*16))
    actual, table, sim = high_activity(v, panel, x, ref)
    assert actual.size == 585 and len(table) == 1+len(NAMES) and len(sim) == len(NAMES)
    for key in ("prior_passed", "events", "passed", "failed", "source_ids", "choices", "rgb_sha"):
        changed = x[key].copy()
        changed.flat[0] = 1-changed.flat[0]
        with pytest.raises(ValueError):
            high_activity(v, panel, dict(x, **{key: changed}), ref)
