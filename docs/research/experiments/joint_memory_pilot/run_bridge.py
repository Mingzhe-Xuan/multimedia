import argparse
from dataclasses import replace
from functools import lru_cache
import io
from itertools import product
import json
from pathlib import Path
import random

import av
import numpy as np
from PIL import Image

from .replay import Candidate, Config, Reading, replay


STEP = 0.5
HORIZON = 5.0
TASKS = ("drawer", "pnp", "unseen_pnp")
SPLITS = {"discovery": ("gcbc", "ddpm"), "holdout": ("act", "crl")}

# Marked from the official clips before replay. Only the scorer uses these times.
VISIBLE_OPEN_SECONDS = {"gcbc": 3.9, "ddpm": 3.3, "act": 3.9, "crl": 4.2}


def video_path(root, task, policy):
    status = "fail" if (task, policy) == ("unseen_pnp", "ddpm") else "success"
    return root / f"{task}_{policy}_{status}.mp4"


def regions(image):
    hsv = np.asarray(image.convert("HSV"))
    height, width = hsv.shape[:2]

    def ratio(bounds, color):
        left, top, right, bottom = bounds
        hue, saturation, brightness = np.moveaxis(
            hsv[int(top * height):int(bottom * height), int(left * width):int(right * width)], -1, 0
        )
        return float((color(hue) & (saturation > 100) & (brightness > 55)).mean())

    red = ratio((0.00, 0.32, 0.22, 0.74), lambda hue: (hue >= 232) | (hue <= 20))
    blue = ratio((0.10, 0.35, 0.26, 0.60), lambda hue: (hue >= 117) & (hue <= 165))
    return red, blue


def interpret(candidate):
    with Image.open(io.BytesIO(candidate.jpeg)) as image:
        red, blue = regions(image)
    if blue >= 0.29:
        return Reading(fact="drawer-open", resolves="check")
    if red >= 0.06 and blue >= 0.08:
        return Reading(fact="drawer-present", needs="check")
    return Reading()


def load_clip(path):
    samples = []
    previous = None
    signature = "0"
    with av.open(str(path)) as container:
        for raw in container.decode(video=0):
            if raw.time is None or raw.time + 0.001 < len(samples) * STEP:
                continue
            if raw.time > HORIZON + 0.001:
                break
            image = raw.to_image()
            small = image.resize((16, 12), Image.Resampling.BOX)
            gray = np.asarray(small.convert("L"), dtype=np.float32)
            movement = 0.05 if previous is None else float(np.abs(gray - previous).mean() / 255)
            changed = previous is None or movement > 0.027
            if changed:
                signature = str(len(samples))
            red, blue = regions(small)
            _, native_blue = regions(image)
            jpeg = io.BytesIO()
            image.save(jpeg, "JPEG", quality=66)
            samples.append((signature, movement, changed, jpeg.getvalue(), red, blue, native_blue))
            previous = gray
    return samples


def make_stream(clips, seed):
    rng = random.Random(seed)
    ordered = list(clips)
    rng.shuffle(ordered)
    arrivals = [rng.randrange(2) for _ in ordered]
    samples = [[] for _ in range(int(HORIZON / STEP) + 4)]
    streams = {"A": samples, "B": samples, "local-need": samples, "C": samples}
    for label in ("local-color", "local-color-filter", "local-native-filter"):
        streams[label] = [[] for _ in samples]
    target = None
    for index, ((task, policy), offset) in enumerate(zip(ordered, arrivals, strict=True)):
        entity = str(index)
        if task == "drawer":
            target = entity, offset, policy
        for capture, obs in enumerate(clips[task, policy]):
            signature, movement, changed, jpeg, red, blue, native_blue = obs
            tick = offset + capture
            candidate = Candidate(tick, entity, 0, "open" if capture == 0 else "check",
                                  signature, movement, changed, jpeg)
            samples[tick].append(candidate)
            # An edge-only color baseline uses the same detectable region at 16x12.
            drawer_score = 0.4 if blue >= 0.29 or (red >= 0.06 and blue >= 0.08) else 0
            streams["local-color"][tick].append(replace(candidate, priority=movement + drawer_score))
            if blue >= 0.29:
                streams["local-color-filter"][tick].append(candidate)
            if native_blue >= 0.29:
                streams["local-native-filter"][tick].append(candidate)
    if target is None:
        raise ValueError("Each replay must include one drawer clip")
    return streams, target


def measure(result, target, read):
    entity, offset, policy = target
    marked = VISIBLE_OPEN_SECONDS[policy]
    visible = [item for item in result.evidence
               if item.entity == entity and (item.tick - offset) * STEP >= marked]
    correct = any(read(item).fact == "drawer-open" for item in visible)
    other = int(any(camera != entity and fact == "drawer-open"
                    for camera, _, fact in result.accepted_facts))
    return {"confirmed": int(correct), "interval": int(bool(visible)), "false_camera": other,
            "bytes": result.total_bytes, "uplink": len(result.uptimes),
            "downlink": len(result.downtimes), "needs": result.needs_sent,
            "matched": result.needs_matched, "fulfilled": result.needs_fulfilled}


def main():
    parser = argparse.ArgumentParser(description="Replay official BridgeData demo clips as parallel cameras.")
    parser.add_argument("clips", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", choices=SPLITS, required=True)
    args = parser.parse_args()
    policies = SPLITS[args.split]
    clips = {(task, policy): load_clip(video_path(args.clips, task, policy))
             for task, policy in product(TASKS, policies)}
    cached_read = lru_cache(maxsize=None)(interpret)
    rows = []
    for budget, cache, delay in product((42_000, 66_000, 90_000), (2, 5), (0, 4, 8)):
        config = Config(cache=cache, downlink_delay=delay, ttl=12,
                        total_bytes=budget, total_messages=18)
        totals = {}
        for pair in product(policies, repeat=len(TASKS)):
            same_workload = {(task, policy): clips[task, policy]
                             for task, policy in zip(TASKS, pair, strict=True)}
            for seed in range(6):
                streams, target = make_stream(same_workload, seed)
                for label, stream in streams.items():
                    policy = {"local-color": "B", "local-color-filter": "A",
                              "local-native-filter": "A"}.get(label, label)
                    metrics = measure(replay(stream, cached_read, config, policy), target, cached_read)
                    totals.setdefault(label, {key: 0 for key in metrics})
                    for key, value in metrics.items():
                        totals[label][key] += value
        rows.append({"bytes": budget, "cache": cache, "delay": delay,
                     "replays": len(policies) ** len(TASKS) * 6, "policy": totals})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"split": args.split, "rows": rows}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
