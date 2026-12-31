import numpy as np
import pytest

from packetization.datasets.video_identity import (compare_signatures, content_profile,
                                                    development_groups, inspect)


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


def test_development_profiles_and_numeric_ties():
    seq = np.zeros((16, 3, 4), dtype=np.uint8)
    assert content_profile(seq) == {"temporal": 0., "spatial": 0.}
    seq[1::2] = 128
    assert content_profile(seq) == {"temporal": 128., "spatial": 0.}
    seq.fill(0)
    seq[:, :, 1::2] = 100
    assert content_profile(seq) == {"temporal": 0., "spatial": 50.}
    with pytest.raises(ValueError):
        content_profile(seq[:-1])
    rows = {f"video-{k}.mp4": dict(split="dev", profile=dict(spatial=0., temporal=30-k))
            for k in (10, 5, 20)}
    rows["video-3.mp4"] = dict(split="test")
    groups = development_groups(rows)
    assert groups["spatial"] == {"low": ["video-5.mp4"], "high": ["video-10.mp4", "video-20.mp4"]}
    assert groups["temporal"]["low"] == ["video-20.mp4"]


def test_inspection_uses_profiles_only_on_request(monkeypatch):
    import sys
    from types import SimpleNamespace
    calls = []
    def capture(path):
        seq = iter([(True, np.ones((3, 4, 3), np.uint8))] * 16)
        return SimpleNamespace(read=lambda: next(seq, (False, None)), get=lambda attr: 16,
                               release=lambda: None)
    def gray(frame, conversion):
        calls.append(True)
        return frame[..., 0]
    fake = SimpleNamespace(VideoCapture=capture, CAP_PROP_FRAME_COUNT=0, INTER_AREA=1,
                           COLOR_BGR2GRAY=2, cvtColor=gray, resize=lambda im, *a, **kw: im)
    monkeypatch.setitem(sys.modules, "cv2", fake)
    assert inspect("prefix")[3] is None and not calls
    assert inspect("prefix", development=True)[3] == {"spatial": 0., "temporal": 0.}
    assert len(calls) == 16
