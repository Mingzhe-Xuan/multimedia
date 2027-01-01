import numpy as np
import pytest

from .__main__ import BEGIN, END, quality, ranking, update
from .data import check_pairs, pick, read


def test_rank_by_count_before_rounding():
    assert list(ranking({"a": 1, "z": 2, "b": 2})) == [(1, "b"), (1, "z"), (3, "a")]
    assert list(ranking({"a": 7265, "b": 7266})) == [(1, "b"), (2, "a")]


def test_mean_of_psnr_and_population_variance():
    assert quality(np.array([1., .01])) == ["505.0000", "10.000", "1.000", "100.000"]


def test_window_replay_uses_common_action_not_best_repetition():
    m = np.arange(2*2*3*10).reshape(2, 2, 3, 10)
    out = pick(m, [[0, 1], [1, 0]])
    for s in range(2):
        assert np.array_equal(out[s, :, :5], m[s, s, :, :5])
        assert np.array_equal(out[s, :, 5:], m[1-s, s, :, 5:])


@pytest.mark.parametrize("bad", [[[-1]], [[2]], [[0.1]], [[0, 1]], [[[0], [1]]]])
def test_action_checks(bad):
    with pytest.raises(ValueError, match="window actions"):
        pick(np.ones((2, 1, 3, 5)), bad)


@pytest.mark.parametrize("key", ("samples", "channels", "events", "clean_mse", "ssim", "passed"))
def test_common_paired_inputs_fail_closed(key):
    fields = ["samples", "channels", "events", "clean_mse", "ssim", "passed",
              "mse", "psnr", "bpp", "selector_bytes"]
    a = dict({k: np.array([0]) for k in fields}, methods=np.array(["grid"]))
    check_pairs(a, a, ["grid"])
    with pytest.raises(ValueError, match=key):
        check_pairs(a, dict(a, **{key: np.array([1])}), ["grid"])


def test_stale_archive_and_scoped_update(tmp_path):
    (tmp_path/"input.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="input.json"):
        read(tmp_path, "input.json", "0"*64)
    block = BEGIN + "\nsame\n" + END
    doc = "scope\n" + block + "\nresults"
    assert update(doc, block) == doc
    assert update(doc, block.replace("same", "new")) == doc.replace("same", "new")
    for bad in [doc + END, doc + BEGIN, "", END + BEGIN]:
        with pytest.raises(ValueError, match="markers"):
            update(bad, block)
