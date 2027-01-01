import numpy as np
import pytest

from .decision import PATHS, INDICES, TIME, unfold
from .decision_rev import summarize, thresholds


@pytest.mark.parametrize("field", ["budget", "total_raw", "J_raw"])
def test_mirror_sign_only(field):
    obs = dict(budget=1e-8, total_raw=1, J_raw=1, positive=1)
    assert all(thresholds(obs).values())
    for v in (0, -1):
        obs[field] = v
        assert sum(thresholds(obs).values()) == 2


def test_no_second_development_opportunity_gate():
    raw = np.full((25, 3, 3, 62), 3.)
    raw[..., TIME == 3] = 1
    raw[..., INDICES[1::4, 4]] = 1
    raw[..., INDICES[0::4, 3]] = 1.25
    x = dict(side=np.array(1), clean=np.ones((25, 15)), raw=raw, passed=raw <= 2, indices=INDICES,
             paths=PATHS, mse=unfold(raw), structural=raw/3, ssim=unfold(raw/3),
             failed=np.zeros_like(raw, bool), error=np.zeros(1))
    result = summarize(x)
    assert result["decision"] and result["bound"]["upper"] == 450
    with pytest.raises((ValueError, RuntimeError, AssertionError)):
        summarize(dict(x, side=np.array(0)))
    with pytest.raises((ValueError, RuntimeError, AssertionError)):
        summarize(dict(x, indices=INDICES[::-1]))
