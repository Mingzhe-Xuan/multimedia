import numpy as np
import pytest

from packetization.analysis.exposure import diagnose, exposures
from packetization.metrics import Panel


def test_refresh_is_distinct_from_data():
    # Two data bits, then the intra patch bit. A dropped patch alone never
    # introduces a layout decision. An earlier partial reception can persist.
    events = np.array([7, 6, 1, 2, 0, 7, 4, 3, 7, 1, 1])
    partial, prior = exposures(events, 2, True)
    assert np.flatnonzero(partial).tolist() == [3, 6, 7]
    assert np.flatnonzero(prior).tolist() == [4, 7, 8, 9]
    p, r = exposures(np.array([0, 1, 2, 3]), 2, False)
    assert p.tolist() == [False, True, True, False] and not r.any()
    with pytest.raises(ValueError):
        exposures(np.array([8]), 2, True)


def test_bound_and_invariance():
    panel = Panel(("a", "b"), ("v",), ("EP1",), 1, 5)
    design = {"codec": "grace", "packets": 2}
    arrays = dict(events=np.array([[[[0, 1, 7, 2, 1]]]]),
                  passed=np.array([[0, 0, 1, 0, 0], [0, 0, 1, 1, 0]], bool).reshape(2,1,1,1,5))
    summary = diagnose(panel, arrays, design)
    assert summary["max_possible"] == 60.
    assert summary["by_channel"]["EP1"]["max_gain_pp"] == 20.
    assert summary["groups"]["history_only"]["count"] == 1
    assert sum(v["count"] for v in summary["groups"].values()) == 5
    arrays["mse"] = np.array([[1, 1, .1, 1, 1], [2, 1, .1, .1, 1]]).reshape(2,1,1,1,5)
    with pytest.raises(ValueError, match="different reconstructions"):
        diagnose(panel, arrays, design)
    arrays["passed"][1, 0, 0, 0, 0] = True
    with pytest.raises(ValueError, match="pass flags"):
        diagnose(panel, arrays, design)
