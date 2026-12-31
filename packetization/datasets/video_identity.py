"""Split hygiene only. No learned quality evaluation or publication of source frames."""
from itertools import combinations
import hashlib
import json
import os
import subprocess

import numpy as np

from packetization.configs import root
from . import digest, records


def compare_signatures(left, right):
    """A screening rule for repeated material; flagged pairs need inspection."""
    a, b = np.stack(left), np.stack(right)
    if a.ndim != 4 or b.ndim != 4 or a.shape[1:] != b.shape[1:]:
        raise ValueError("inconsistent thumbnail shapes")
    def features(x):
        color = x.reshape(len(x), -1).astype(np.float32)
        gray = x.astype(np.float32).mean(axis=-1).reshape(len(x), -1)
        centered = gray - gray.mean(axis=1, keepdims=True)
        norm = np.linalg.norm(centered, axis=1, keepdims=True)
        return color, centered / np.maximum(norm, 1e-6), gray.std(axis=1)
    ca, ga, sa = features(a)
    cb, gb, sb = features(b)
    # RMS error in 8-bit units and centered correlation. Avoid matching black titles.
    diff = ((ca*ca).sum(1)[:, None] + (cb*cb).sum(1)[None, :] - 2 * ca @ cb.T)
    rms = np.sqrt(np.maximum(diff / ca.shape[1], 0))
    corr = ga @ gb.T
    usable = (sa[:, None] >= 5.) & (sb[None, :] >= 5.)
    near = ((rms <= 14.) & (corr >= .94) | (rms <= 4.)) & usable
    hits = min(int(near.any(0).sum()), int(near.any(1).sum()))
    return dict(hits=hits, minimum_rms=float(rms.min()),
                peak_correlation=float(corr.max()), flag=hits >= 2)


def content_profile(gray):
    """Descriptive measurements on the first sixteen development frames."""
    x = np.stack(gray).astype(np.float32)
    if x.ndim != 3 or len(x) != 16 or min(x.shape[1:]) < 2 or not np.isfinite(x).all():
        raise ValueError("expected 16 finite grayscale frames")
    def variation(axis):
        return float(np.abs(np.diff(x, axis=axis)).mean(dtype=np.float64))
    return {"spatial": (variation(1) + variation(2)) / 2, "temporal": variation(0)}


def decoded_frames(path, *, ignore_edits):
    from imageio_ffmpeg import get_ffmpeg_exe
    result = subprocess.run(
        [get_ffmpeg_exe(), "-nostdin", "-v", "error", "-xerror", "-threads", "2",
         "-ignore_editlist", str(int(ignore_edits)), "-i", str(path), "-map", "0:v:0",
         "-an", "-fps_mode", "passthrough", "-progress", "pipe:1", "-f", "null", "-"],
        stdout=subprocess.PIPE, text=True, check=True)
    lines = result.stdout.splitlines()
    counts = [line[6:].strip() for line in lines if line.startswith("frame=")]
    if not counts or not counts[-1].isdigit() or lines[-1] != "progress=end":
        raise RuntimeError(f"missing final decoder count for {path}")
    return int(counts[-1])


def verify_frame_count(path, displayed, reported):
    if displayed < 16:
        raise ValueError(f"incomplete video {path}: {displayed}/{reported}")
    if reported and reported != displayed:
        # MP4 can count coded samples excluded from presentation by its edit list.
        if (decoded_frames(path, ignore_edits=False) != displayed or
                decoded_frames(path, ignore_edits=True) != reported):
            raise ValueError(f"unexplained frame count for {path}: {displayed}/{reported}")


def inspect(path, *, development=False):
    import cv2
    capture = cv2.VideoCapture(str(path))
    images = []
    gray = []
    first = hashlib.sha256()
    position = 0
    try:
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if position < 16:
                first.update(frame.tobytes())
                if development:
                    preview = cv2.resize(frame, (256, 144), interpolation=cv2.INTER_AREA)
                    gray.append(cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY))
            if position in (0, 5, 10, 15) or position % max(1, total // 20) == 0:
                images.append(cv2.resize(frame, (24, 16), interpolation=cv2.INTER_AREA))
            position += 1
    finally:
        capture.release()
    verify_frame_count(path, position, total)
    profile = content_profile(gray) if development else None
    return first.hexdigest(), position, images, profile, total


def development_groups(summaries):
    dev = [name for name, row in summaries.items() if row["split"] == "dev"]
    middle = len(dev) // 2
    out = {}
    for metric in ("spatial", "temporal"):
        names = sorted(dev, key=lambda name: (summaries[name]["profile"][metric],
                                             int(name.split("-")[1].split(".")[0])))
        out[metric] = {"low": names[:middle], "high": names[middle:]}
    return out


def scan(base):
    import cv2
    cv2.setNumThreads(1)
    folder = base / "assets" / "videos"
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest["files"] != records(folder, "videos"):
        raise RuntimeError("changed video manifest")
    signatures = {}
    summaries = {}
    for item in manifest["files"]:
        name = item["path"]
        first, count, images, profile, reported = inspect(
            folder / name, development=item["split"] == "dev")
        summaries[name] = dict(split=item["split"], first16=first, frames=count,
                               reported_frames=reported)
        if profile is not None:
            summaries[name]["profile"] = profile
        signatures[name] = images
    flags = []
    checked = 0
    for a, b in combinations(summaries, 2):
        x, y = summaries[a], summaries[b]
        result = compare_signatures(signatures[a], signatures[b])
        duplicate = x["first16"] == y["first16"]
        if duplicate or result["flag"]:
            flags.append(dict(a=a, b=b, cross_split=x["split"] != y["split"],
                              exact_prefix=duplicate, **result))
        checked += 1
    return dict(opencv=cv2.__version__, source_sha=manifest["sha256"], pairs=checked,
                items=summaries, flags=flags, development_groups=development_groups(summaries))


if __name__ == "__main__":
    job = os.environ["SLURM_JOB_ID"]
    base = root()
    result = scan(base)
    path = base / "jobs" / f"sources-{job}.json"
    with path.open("x") as f:
        json.dump(result, f, allow_nan=False)
    print("SOURCE CHECK", result["source_sha"], len(result["items"]), result["pairs"])
    print("REVIEW", result["flags"])
    print("REPORT", path, digest(path))
