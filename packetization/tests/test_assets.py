from collections import Counter
from dataclasses import replace
import io
import tarfile
import zipfile

import pytest

from packetization.configs import Design, PRIMARY, split_video
from packetization.datasets import ASSETS, digest, prepare, samples
from packetization.datasets.assemble import combine


def bundle(tmp, key):
    path = tmp / "inputs" / (ASSETS[key] + ".upload")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def archive(path, names):
    with tarfile.open(path, "w") as result:
        for name in names:
            raw = name.encode("ascii")
            entry = tarfile.TarInfo(name)
            entry.size = len(raw)
            result.addfile(entry, io.BytesIO(raw))


def test_split_and_protocol():
    assert Counter(split_video(i) for i in range(61)) == {"dev": 25, "val": 12, "test": 24}
    for item in [-1, 61, 1.2, True]:
        with pytest.raises(ValueError):
            split_video(item)
    d = Design("grace", "dev", 10, "2048", 3, PRIMARY)
    d.check()
    replace(d, codec="resicomp", model="0.0017").check()
    for bad in (dict(run="other"), dict(packets=11), dict(repeats=1), dict(model="512"),
                dict(channels=("ep1",)), dict(channels=PRIMARY + PRIMARY),
                dict(split="test", run="diagnostic"), dict(split="test")):
        with pytest.raises(ValueError):
            replace(d, **bad).check()


def test_verify_and_publish(tmp_path):
    path = bundle(tmp_path, "kodak")
    archive(path, [f"kodim{i:02d}.png" for i in range(1, 25)])
    sha = digest(path)
    for bad in ["00", "0" * 64]:
        with pytest.raises(ValueError):
            prepare(tmp_path, "kodak", bad)
        assert path.is_file()
    manifest = prepare(tmp_path, "kodak", sha)
    assert manifest == prepare(tmp_path, "kodak", sha)
    assert not path.exists()
    assert len(samples(tmp_path, "resicomp", "val")) == 8
    dev = samples(tmp_path, "resicomp", "dev")
    assert len(dev) == 16
    dev[0][0].write_bytes(b"changed")
    with pytest.raises(ValueError, match="published"):
        prepare(tmp_path, "kodak", sha)


@pytest.mark.parametrize("entry", ["../escape.npy", "kodim01.png", "/abs"])
def test_invalid_tar(tmp_path, entry):
    path = bundle(tmp_path, "kodak")
    archive(path, [entry])
    with pytest.raises(ValueError):
        prepare(tmp_path, "kodak", digest(path))
    assert not (tmp_path / "assets" / "kodak").exists()
    assert not (tmp_path / "assets" / "escape.npy").exists()


@pytest.mark.parametrize("n,duplicate", [(61, False), (60, False), (61, True)])
def test_videos(tmp_path, n, duplicate):
    path = bundle(tmp_path, "videos")
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("user-study-videos/foo.mp4", "ignore")
        for i in range(n):
            z.writestr(f"testvideos/video-{i}.mp4", str(0 if duplicate else i))
    if n != 61 or duplicate:
        with pytest.raises(ValueError):
            prepare(tmp_path, "videos", digest(path))
    else:
        assert len(prepare(tmp_path, "videos", digest(path))["files"]) == n
        dev = samples(tmp_path, "grace", "dev")
        assert [p.stem for p, _ in dev][:4] == ["video-0", "video-1", "video-5", "video-6"]
        assert all(digest(p) == h for p, h in dev)


def test_segmented_intake(tmp_path):
    from hashlib import sha256

    first, last = b"012345", b"6789"
    data = first + last
    expected = sha256(data).hexdigest()
    names = ["resicomp.pth.tar", "resicomp.pth.tar.part1"]
    segments = [(n, len(raw), sha256(raw).hexdigest()) for n, raw in zip(names, (first, last))]
    head, tail = [tmp_path / (n + ".upload") for n in names]
    head.write_bytes(data[:7])
    for payload in [last[:-1], last + b"0", last[::-1]]:
        tail.write_bytes(payload)
        with pytest.raises(ValueError):
            combine(tmp_path, names[0], expected, segments)
        assert not (tmp_path / names[0]).exists()
    tail.write_bytes(last)
    with pytest.raises(ValueError):
        combine(tmp_path, names[0], "0"*64, segments)
    with pytest.raises(ValueError):
        combine(tmp_path, names[0], expected, [("../escape", 1, expected)])
    for _ in range(2):
        assert combine(tmp_path, names[0], expected, segments).read_bytes() == data
    assert head.read_bytes() == data[:7]
