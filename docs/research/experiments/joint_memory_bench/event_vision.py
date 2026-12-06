from dataclasses import dataclass
from hashlib import sha256
import io
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps
import torch
from transformers import Dinov2Model

from ..joint_memory_pilot.replay import Candidate
from ..joint_memory_pilot.run_video import frames, visual_bytes


class VisualFeatures:
    def __init__(self, weights, threads):
        torch.set_num_threads(threads)
        self.model = Dinov2Model.from_pretrained(weights, local_files_only=True).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
        weight = Path(weights) / "model.safetensors"
        stat = weight.stat()
        self.identity = f"{weight.resolve()}:{stat.st_size}:{stat.st_mtime_ns}"

    @torch.inference_mode()
    def describe(self, images, size):
        resized = np.stack([
            np.asarray(ImageOps.pad(image, (size, size), method=Image.Resampling.BILINEAR,
                                    color=(124, 116, 104)), dtype=np.float32)
            for image in images
        ])
        pixels = torch.from_numpy(resized).permute(0, 3, 1, 2) / 255
        features = self.model(pixel_values=(pixels - self.mean) / self.std).last_hidden_state
        global_feature = torch.nn.functional.normalize(features[:, 0], dim=-1)
        patch_mean = torch.nn.functional.normalize(features[:, 1:].mean(dim=1), dim=-1)
        return torch.cat([0.8 * global_feature, 0.6 * patch_mean], dim=-1).numpy()


@dataclass
class Observations:
    times: np.ndarray
    low: np.ndarray
    high: np.ndarray
    pixel_motion: np.ndarray
    wire_images: list[bytes]
    low_seconds: float
    high_seconds: float
    cache_path: Path | None = None

    def save(self, path):
        offsets = np.cumsum([0, *map(len, self.wire_images)], dtype=np.int64)
        wire = np.frombuffer(b"".join(self.wire_images), dtype=np.uint8)
        output = NamedTemporaryFile(dir=path.parent, suffix=".npz.part", delete=False)
        part = Path(output.name)
        try:
            with output:
                np.savez(output, times=self.times, low=self.low, high=self.high, pixel_motion=self.pixel_motion,
                         wire=wire, offsets=offsets, low_seconds=self.low_seconds, high_seconds=self.high_seconds)
            if not path.is_file():
                try:
                    part.replace(path)
                except PermissionError:
                    if not path.is_file():
                        raise
        finally:
            part.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            blob = data["wire"].tobytes()
            offsets = data["offsets"]
            wire = [blob[start:end] for start, end in zip(offsets, offsets[1:])]
            return cls(data["times"], data["low"], data["high"], data["pixel_motion"], wire,
                       float(data["low_seconds"]), float(data["high_seconds"]), path)


def observe(path, stride, horizon, model, cache):
    identity = f"{path.resolve()}:{path.stat().st_mtime_ns}:{path.stat().st_size}:{stride}:{horizon}:{model.identity}"
    key = sha256(identity.encode()).hexdigest()
    dest = cache / f"{key}.npz"
    if dest.is_file():
        return Observations.load(dest)
    times, low, high, pixel_motion, wire = [], [], [], [], []
    low_seconds = high_seconds = 0.0
    previous = None
    iterator = iter(frames(path, stride, horizon))
    while batch := list(islice(iterator, 8)):
        images = [image for _, _, image in batch]
        payload = [visual_bytes(image) for image in images]
        wire.extend(payload)
        times.extend(moment for _, moment, _ in batch)
        for image in images:
            gray = np.asarray(image.convert("L").resize((24, 24)), dtype=np.float32) / 255
            pixel_motion.append(float(np.abs(gray - previous).mean()) if previous is not None else 0.0)
            previous = gray
        start = perf_counter()
        low.append(model.describe(images, 84))
        low_seconds += perf_counter() - start
        transmitted = [Image.open(io.BytesIO(data)).convert("RGB") for data in payload]
        start = perf_counter()
        high.append(model.describe(transmitted, 224))
        high_seconds += perf_counter() - start
    if not low:
        raise ValueError(f"No sampled frames in {path.name}")
    observations = Observations(np.array(times), np.concatenate(low), np.concatenate(high),
                                np.array(pixel_motion), wire, low_seconds, high_seconds, dest)
    cache.mkdir(parents=True, exist_ok=True)
    observations.save(dest)
    return observations


def candidates(observation):
    stream, episode, state = [], -1, 0
    preceding = anchor = None
    for tick, (low, motion, jpeg) in enumerate(zip(observation.low, observation.pixel_motion,
                                                    observation.wire_images, strict=True)):
        distance = float(1 - low @ preceding) if preceding is not None else 0.0
        cut = preceding is None or distance > 0.42 or motion > 0.37
        if cut:
            episode += 1
            state = 0
            anchor = low
        changed = cut or 1 - low @ anchor > 0.22
        if changed and not cut:
            state += 1
            anchor = low
        cue = "open" if cut else "change" if distance > 0.15 else "check"
        score = float(max(distance, motion) + 0.10 * changed)
        stream.append([Candidate(tick, "video", episode, cue, str(state), score, changed, jpeg)])
        preceding = low
    return stream
