import argparse
from hashlib import sha256
import io
from itertools import chain
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image

from .event_vision import Observations
from .progressive import PREVIEW_MAX_BYTES
from .shot_qa import Clip


PREVIEW = ((104, 38), (80, 32), (64, 25), (48, 20), (32, 16))
MEDIUM = ((224, 58), (192, 51), (160, 44), (128, 37), (96, 30))
CAPS = (PREVIEW_MAX_BYTES, 2200)


def encode_view(image, ladder, cap):
    # A noisy image may require smaller fallback views after the normal ladder.
    for width, quality in chain(ladder, ((80, 30), (64, 24), (32, 16), (16, 10))):
        resized = image.copy()
        resized.thumbnail((width, width), Image.Resampling.LANCZOS)
        output = io.BytesIO()
        resized.save(output, format="WEBP", quality=quality, method=2)
        encoded = output.getvalue()
        if len(encoded) <= cap:
            return encoded
    raise ValueError(f"No thumbnail met its {cap}-byte bound")


def fidelity_bytes(source):
    with Image.open(io.BytesIO(source)) as frame:
        image = frame.convert("RGB")
    return encode_view(image, PREVIEW, CAPS[0]), encode_view(image, MEDIUM, CAPS[1]), source


def fingerprint(path):
    stat = path.stat()
    return f"{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}"


def cache_file(cache, source, weights):
    model = fingerprint(weights / "model.safetensors")
    codecs = f"webp-v1:{PREVIEW}:{MEDIUM}:{CAPS}"
    key = sha256(f"{fingerprint(source)}:{model}:{codecs}".encode()).hexdigest()
    return cache / f"{key}.npz"


def prepare(source, output, encoder):
    observation = Observations.load(source)
    views = list(zip(*(fidelity_bytes(frame) for frame in observation.wire_images), strict=True))
    sizes = np.asarray([[len(frame) for frame in level] for level in views], dtype=np.int32)
    features = np.stack([encoder.images(level) for level in views])
    temp = NamedTemporaryFile(dir=output.parent, suffix=".npz.part", delete=False)
    partial = Path(temp.name)
    try:
        with temp:
            np.savez(temp, times=observation.times, sizes=sizes, features=features)
        if not output.is_file():
            try:
                partial.replace(output)
            except PermissionError:
                if not output.is_file():
                    raise
    finally:
        partial.unlink(missing_ok=True)


def sources(replays, split, dataset):
    seen = set()
    for replay_file in replays:
        replay = json.loads(replay_file.read_text(encoding="utf-8"))
        for row in replay["videos"]:
            if (split and row["split"] != split) or (dataset and row["dataset"] != dataset):
                continue
            source = Path(row["source_features"])
            if source not in seen:
                seen.add(source)
                yield row, source


def main():
    parser = argparse.ArgumentParser(description="Encode mixed-fidelity views of already sampled raw video.")
    parser.add_argument("replays", nargs="+", type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--cache", type=Path, default=Path(__file__).parent / "cache/progressive_features")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--split", choices=("discovery", "holdout"))
    parser.add_argument("--dataset", choices=("herbench", "meminstream"))
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    model = None
    for row, source in sources(args.replays, args.split, args.dataset):
        output = cache_file(args.cache, source, args.weights)
        if not output.is_file():
            if model is None:
                model = Clip(args.weights, args.threads)
            prepare(source, output, model)
        with np.load(output, allow_pickle=False) as data:
            print(row["dataset"], row["split"], row["frames"], data["sizes"].mean(axis=1).round().tolist(),
                  Path(row["video"]).name, flush=True)


if __name__ == "__main__":
    main()
