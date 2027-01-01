import numpy as np
import pytest
from .policies import replay, RULES


def test_own_history_and_tie_threshold():
    frozen = {f"scores{t}": np.zeros((2, len(RULES), 3, 2**t)) for t in range(5)}
    frozen["open_scores"] = np.zeros((2, 3, 32))
    frozen["open_scores"][0, :, 31] = 1e-12
    frozen["open_scores"][1, :, 31] = 2e-12
    frozen["scores0"][0, 0] = 2e-12
    frozen["scores1"][0, :, :, 1] = 1.
    frozen["scores3"][0, :, :, 6] = 1.
    answers = replay(frozen)
    assert np.all(answers["joint"][0] == 26)
    assert not answers["direct"].any()
    assert not answers["all32"][0].any()
    assert np.all(answers["onechange"][1] == 31)
    frozen["scores0"][1, 0] = np.nan
    with pytest.raises(ValueError):
        replay(frozen)
