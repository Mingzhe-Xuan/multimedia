import numpy as np
import pytest
from .zero_prefix import GATES, D_COUNT, potential


def test_upper():
    y = np.zeros((12, 3, 15), bool)
    e = np.zeros((12, 3, 15, 11), bool)
    e[..., -1] = True
    m = np.array(GATES)
    assert potential(m, e, y)["upper"] == 0
    assert potential(m, ~e, y)["upper"] == 0
    e[..., 0] = True
    q = potential(m, e, y)
    assert sum(q["affected"]) == q["upper"] == 495 and q["use_d"] == D_COUNT
    assert potential(m, e, ~y)["upper"] == 540
    assert potential(m, e, ~y)["recoverable"] == [0]*12
    wrong = m.copy()
    wrong[0, 2] = 32
    with pytest.raises(ValueError):
        potential(wrong, e, y)


def test_last_only_and_reset():
    y = np.zeros((1, 3, 15), bool)
    e = np.zeros((1, 3, 15, 11), bool)
    e[0, 2, 4, 3] = True
    actions = np.array([[30, 31, 0]])
    out = potential(actions, e, y)
    assert out["tau"][0][2] == [5, 6, 6]
    assert out["upper"] == 1
