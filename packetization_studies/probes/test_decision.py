from types import SimpleNamespace

import numpy as np
import pytest

from .decision import (PATHS, INDICES, TIME, walk, unfold, opportunity,
                       interventions, summarize, tree_maps)
from .fixed import positions
from . import spec


def test_decode_once_per_real_prefix():
    seen = {}
    def step(t, node, b, history):
        assert len(history) == t and node not in seen
        seen[node] = history+(b,)
        return seen[node]
    walk(step, ())
    assert len(seen) == 62
    for path, keys in zip(PATHS, INDICES):
        for t, node in enumerate(keys):
            assert TIME[node] == t and seen[node] == tuple(path[:t+1])
    assert INDICES[8, 4] != INDICES[0, 4]
    values = np.arange(2*3*3*62).reshape(2, 3, 3, 62)
    result = unfold(values)
    assert result.shape == (32, 2, 3, 15)
    for i, j in np.ndindex(32, 15):
        assert np.array_equal(result[i, :, :, j], values[:, j//5, :, INDICES[i, j%5]])


@pytest.mark.parametrize("n", [11, 17, 64])
def test_matched_mirror(n):
    geom = ((128, 1, n), (96, 1, n))
    f = SimpleNamespace(geometry=geom, planes=tuple(np.ones(g) for g in geom))
    maps = [tree_maps(f, 6, i) for i in range(2)]
    s = spec(f, 7)
    assert np.array_equal(maps[0][0][0], maps[1][0][0])
    assert maps[0][1]["choice"] == maps[1][1]["choice"]
    assert len(maps[0][1]["choice"]) == 28
    for (layout, record), slot in zip(maps, positions(s)):
        assert record["main"] == slot and (layout[1, :22*n] == slot).all()
        assert all(np.array_equal(np.bincount(a, minlength=10), s.sizes) for a in layout)


def test_holdout_and_bound():
    y = np.zeros((1, 3, 3, 32, 5), bool)
    for r in range(3):
        y[0, :, r, r] = True
    a = opportunity(y)
    assert a["upper"] == 15 and a["track"]["total"] == 0 and a["track_end"]["total"] == 15
    assert a["track"]["actions"][0][0] == [1, 0, 0]
    assert a["upper"] < y.max(3).sum()


def test_hand_contrast_and_timing():
    raw = np.ones((2, 3, 3, 62))
    raw[..., TIME == 4] = 3
    raw[..., INDICES[1::4, 4]] = 1
    raw[..., INDICES[0::4, 3]] = 1.25
    v = raw[..., INDICES]
    result = interventions(v <= 2, v)
    assert result["positive"] == 2 and np.isclose(result["J"], .25)
    assert np.isclose(result["budget"], .25/4)
    assert result["J"] == result["total"]
    assert np.array_equal(result["details"][-1]["distinct"], [2*3*3*8, 0, 0, 0])
    v[..., 3, 0] = 1.5
    with pytest.raises((ValueError, RuntimeError, AssertionError)):
        interventions(v <= 2, v)


def test_contributions_against_scalar_paths():
    rng = np.random.default_rng(3)
    raw = rng.random((25, 3, 3, 62))*3
    scores = raw <= 2
    results = summarize(dict(clean=np.ones((25, 15)), raw=raw, passed=scores, indices=INDICES,
                             paths=PATHS, mse=unfold(raw), structural=raw/3, ssim=unfold(raw/3),
                             failed=np.zeros_like(raw, bool), error=np.zeros(1)))
    obs = results["strata"]
    assert not results["decision"]
    contributions = []
    for t in range(1, 5):
        for path in range(32):
            if PATHS[path, t] or PATHS[path, t-1]:
                continue
            dc, cd = path+2**(4-t), path+2**(5-t)
            cc = dc+cd-path
            mask = scores[..., INDICES[path, t-1]] & scores[..., INDICES[cd, t-1]]
            v = [scores[..., INDICES[i, t:]].mean(-1) for i in (path, dc, cd, cc)]
            contributions.append((v[1]+v[2]-v[0]-v[3])*mask)
    assert np.isclose(np.mean(contributions), obs["J"])
    assert np.isclose(np.sum(obs["layers"]), obs["total"])
