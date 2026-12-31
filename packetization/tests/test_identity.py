import numpy as np
import pytest

from packetization.datasets import video_identity
from packetization.datasets.video_identity import (compare_signatures, content_profile,
                                                    development_groups, inspect, verify_frame_count)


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


def test_edit_list_requires_two_matching_counts(monkeypatch):
    calls = []

    def count(path, *, ignore_edits):
        calls.append((path, ignore_edits))
        return 140 if ignore_edits else 139

    monkeypatch.setattr(video_identity, "decoded_frames", count)
    verify_frame_count("plain", 140, 140)
    with pytest.raises(ValueError, match="incomplete"):
        verify_frame_count("short", 15, 140)
    assert not calls
    verify_frame_count("video-5.mp4", 139, 140)
    assert calls == [("video-5.mp4", False), ("video-5.mp4", True)]
    with pytest.raises(ValueError, match="unexplained"):
        verify_frame_count("truncated", 138, 140)
    with pytest.raises(ValueError, match="unexplained"):
        verify_frame_count("bad declaration", 139, 141)


def test_strict_display_count_and_decode_errors(monkeypatch):
    import subprocess
    import sys
    from types import SimpleNamespace
    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", SimpleNamespace(get_ffmpeg_exe=lambda: "ffmpeg"))
    replies = iter(["frame=1\nprogress=continue\nframe=139\nprogress=end\n",
                    "frame=139\nprogress=continue\n", "progress=end\n", None])

    def run(cmd, **kwargs):
        assert "-xerror" in cmd and kwargs["check"]
        assert cmd[cmd.index("-fps_mode") + 1] == "passthrough"
        assert cmd[cmd.index("-ignore_editlist") + 1] == "0"
        answer = next(replies)
        if answer is None:
            raise subprocess.CalledProcessError(1, cmd)
        return SimpleNamespace(stdout=answer)

    monkeypatch.setattr(video_identity.subprocess, "run", run)
    assert video_identity.decoded_frames("video-5.mp4", ignore_edits=False) == 139
    for _ in range(2):
        with pytest.raises(RuntimeError, match="final decoder count"):
            video_identity.decoded_frames("bad", ignore_edits=False)
    with pytest.raises(subprocess.CalledProcessError):
        verify_frame_count("corrupt", 139, 140)
