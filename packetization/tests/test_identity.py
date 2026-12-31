import numpy as np
import pytest

from packetization.datasets.video_identity import compare_signatures


def test_screen_similar_and_distinct():
    rng = np.random.default_rng(88)
    a, b = [rng.integers(16, 235, size=(12, 16, 24, 3), dtype=np.uint8) for i in range(2)]
    assert not compare_signatures(a, b)["flag"]
    b[3:6] = a[4:7] + 3
    result = compare_signatures(a, b)
    assert result["flag"] and result["hits"] >= 3
    assert not compare_signatures(np.zeros_like(a), np.zeros_like(a))["flag"]
    with pytest.raises(ValueError):
        compare_signatures(a, b[:, :, :12])
