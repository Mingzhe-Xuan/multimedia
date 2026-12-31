from itertools import product

import numpy as np
import pytest

from packetization.metrics import Panel, accepted, bootstrap, scores


def test_budget_and_failure():
    assert accepted(.1, .2)
    assert not accepted(.1, .20001)
    assert accepted(0., 0.) and not accepted(0., 1e-20)
    assert not scores(.01, None, reason="no frame")["passed"]
    assert scores(.01, .001)["psnr"] == pytest.approx(30.)
    for bad in [float("nan"), -1, float("inf"), None]:
        with pytest.raises(ValueError):
            scores(.1, bad)


def test_bootstrap_reselects_winner():
    result = bootstrap([[60, 60], [100, 0], [0, 100]], "c", ["a", "b"])
    assert result["delta_pp"] == 10.
    assert result["ci95_pp"] == [-40., 10.]
    assert not result["clears_numerical_gate"]
    assert bootstrap([[55]*8, [50]*8], "c", ["b"])["clears_numerical_gate"]
    assert not bootstrap([[54]*8, [50]*8], "c", ["b"])["clears_numerical_gate"]


def test_completeness_and_oracles():
    panel = Panel(("a", "b"), (1, 2), ("x", "y"), 2, 1)
    rows = []
    for m, s, c, r in product(panel.methods, panel.samples, panel.channels, range(2)):
        passed = (m == "a") == (r == 1)
        rows.append(dict(strategy=m, sample=s, channel=c, repeat=r, frame=1,
                         source_sha=str(s), events="01", trace=str(r),
                         **scores(.01, .01 if passed else None, reason=None if passed else "failure")))
    values = panel.matrix(rows)
    summary = panel.summary(values)
    assert summary["score"] == {"a": 50., "b": 50.}
    assert summary["oracle"] == dict(source=50., channel=50., source_channel=50., trace=100.)
    assert panel.compare(values, "b", ["a"], ["x"])["delta_pp"] == 0.
    for invalid in (rows[:-1], rows + rows[:1], [dict(rows[0], events="00"), *rows[1:]],
                    [dict(rows[0], passed=True), *rows[1:]]):
        with pytest.raises(ValueError):
            panel.matrix(invalid)
    with pytest.raises(ValueError):
        panel.compare(values, "a", ["a"])
