import numpy as np
import pytest

from .support import BUDGETS, observe, summarize, top_coverage


def test_support_uneven_counts_and_capacity():
    a = np.zeros((3, 1, 3), dtype=np.int8)
    b = np.zeros((2, 1, 3), dtype=np.int8)
    a[1, 0] = [0, -2, 1]
    b[0, 0] = [-3, 0, -1]
    r = observe((a, b))
    assert r["active_sites"] == 3
    assert r["nonzero"].tolist() == [0, 2, 0, 2, 0]
    assert r["energy"].tolist() == [0, 5, 0, 10, 0]
    assert r["capacity"].tolist() == [1, 3, 4, 7, 15]
    assert r["ideal_energy"].tolist() == [9, 14, 15, 15, 15]
    assert r["ideal_nonzero"].tolist() == [1, 3, 4, 4, 4]
    with pytest.raises(ValueError):
        observe((a, b[:, :, :1]))


def test_orders_hold_out_entire_source_and_use_one_past_frame():
    v = np.zeros((3, 3, 10))
    v[1:, :, 9] = 2
    v[0] = np.eye(10)[[1, 9, 9]]*1.e10
    r = top_coverage(v, np.ones((3, 3)))
    assert r["current"][0, :, 0].tolist() == [1, 1, 1]
    assert r["other_sources"][0, :, 0].tolist() == [0, 1, 1]
    assert r["previous"][0, :, 0].tolist() == [0, 0, 1]
    with pytest.raises(ValueError):
        top_coverage(v[:1], np.ones((1, 3)))


@pytest.mark.parametrize("value", [0, 3])
def test_summaries_include_zero_or_fully_dense_frames(value):
    r = observe((np.full((128, 1, 2), value), np.full((96, 1, 2), -value)))
    a = {k: np.broadcast_to(x, (25, 15, *np.shape(x))) for k, x in r.items()}
    s = summarize(a)
    assert s["frames"] == 375
    assert s["nonzero"]["zero_frames"] == (0 if value else 375)
    assert s["fits_one"] == (0 if value else 375)
    data = s["energy"]["coverage"]
    if value:
        np.testing.assert_allclose(data["current"], np.array(BUDGETS)*224//10/224)
        np.testing.assert_allclose(data["symbol_oracle"], np.array(BUDGETS)*448//10/448)
        np.testing.assert_allclose(data["other_sources"], data["current"])
    else:
        assert all(v is None for v in data.values())
