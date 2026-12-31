"""Verified asset intake. Only Slurm jobs unpack or validate large inputs."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tarfile
import tempfile
import zipfile

from packetization.configs import split_video

ASSETS = {
    "kodak": "kodak.tar",
    "clic": "professional_valid_2020.zip",
    "videos": "GraceVideos.zip",
    "grace": "grace-selected.tar",
    "resicomp": "resicomp.pth.tar",
    "wheels": "wheels.tar",
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


def verified_upload(folder, filename, expected):
    if not re.fullmatch("[0-9a-f]{64}", expected):
        raise ValueError("invalid SHA-256")
    path = folder / filename
    pending = folder / (filename + ".upload")
    source = path if path.exists() else pending
    if digest(source) != expected:
        raise ValueError(f"wrong upload SHA-256: {source}")
    if source == pending:
        # Publish without replacing an existing artifact from a concurrent run.
        if os.name == "nt":
            pending.rename(path)  # Windows rename fails if the destination exists.
        else:
            os.link(pending, path)
            pending.unlink()
    return path


def _save(stream, dest):
    dest.parent.mkdir(exist_ok=True, parents=True)
    with dest.open("xb") as f:
        shutil.copyfileobj(stream, f)


def _unpack(src, name, tmp):
    if name == "resicomp":
        (shutil.copyfile if os.name == "nt" else os.link)(src, tmp / ASSETS[name])
        return
    if name in ("clic", "videos"):
        with zipfile.ZipFile(src) as archive:
            for m in archive.infolist():
                if m.is_dir():
                    continue
                if name == "videos" and not re.fullmatch(r"testvideos/video-\d+\.mp4", m.filename):
                    continue
                if name == "clic" and not re.fullmatch(r"(?:[\w.-]+/)*[\w-][\w.-]*\.png", m.filename):
                    continue
                with archive.open(m) as f:
                    _save(f, tmp / Path(m.filename).name)
        return
    allow = {
        "grace": r"(?:grace/(?:2048|512)_freeze\.model|other/[\w.-]+\.npy)",
        "kodak": r"kodim\d\d\.png",
        "wheels": r"[\w.+-]+\.whl",
    }[name]
    with tarfile.open(src) as archive:
        for entry in archive:
            if not entry.isfile() or not re.fullmatch(allow, entry.name):
                raise ValueError(f"unexpected {name} entry: {entry.name}")
            dest = tmp / "models" if name == "grace" else tmp
            with archive.extractfile(entry) as f:
                _save(f, dest / entry.name)


def records(folder, name):
    out = []
    seen = set()
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path == folder / "manifest.json":
            continue
        split = None
        if name == "videos":
            split = split_video(int(path.stem.split("-")[-1]))
        elif name == "kodak":
            split = "dev" if int(path.stem[-2:]) <= 16 else "val"
        elif name == "clic":
            split = "test"
        sha = digest(path)
        if split and sha in seen:
            raise ValueError(f"duplicate source: {path}")
        seen.add(sha)
        out.append(dict(path=path.relative_to(folder).as_posix(), split=split,
                        bytes=path.stat().st_size, sha256=sha))
    files = {r["path"] for r in out}
    if not files:
        raise ValueError(f"empty {name} input")
    if name == "videos" and files != {f"video-{i}.mp4" for i in range(61)}:
        raise ValueError("incomplete GRACE archive")
    if name == "kodak" and files != {f"kodim{i:02d}.png" for i in range(1, 25)}:
        raise ValueError("incomplete Kodak")
    if name == "grace":
        if not {"models/grace/2048_freeze.model", "models/grace/512_freeze.model"} <= files:
            raise ValueError("missing video models")
        if not any(x.startswith("models/other/") for x in files):
            raise ValueError("missing SpyNet initialization")
    return out


def prepare(root, name, sha256):
    dst = root / "assets" / name
    dst.parent.mkdir(parents=True, exist_ok=True)
    src = verified_upload(root / "inputs", ASSETS[name], sha256)
    if dst.exists():
        meta = json.loads((dst / "manifest.json").read_text())
        if meta["sha256"] != sha256 or meta["files"] != records(dst, name):
            raise ValueError("published files differ")
        return meta
    staging = Path(tempfile.mkdtemp(prefix=f"{name}.", dir=dst.parent))
    try:
        _unpack(src, name, staging)
        meta = dict(archive=src.name, sha256=sha256, files=records(staging, name))
        (staging / "manifest.json").write_text(json.dumps(meta, sort_keys=True, indent=2))
        staging.rename(dst)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return meta


def samples(root, codec, split):
    name = "videos" if codec == "grace" else ("clic" if split == "test" else "kodak")
    folder = root / "assets" / name
    items = json.loads((folder / "manifest.json").read_text())["files"]
    subset = [row for row in items if row["split"] == split]
    if name == "videos":
        subset.sort(key=lambda r: int(Path(r["path"]).stem.split("-")[-1]))
    if not subset:
        raise ValueError("empty split")
    return [(folder / r["path"], r["sha256"]) for r in subset]
