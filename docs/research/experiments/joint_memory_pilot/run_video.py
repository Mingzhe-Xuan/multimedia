import argparse
from collections import Counter
from dataclasses import asdict, replace
from functools import lru_cache
import io
from itertools import islice
import json
from math import ceil
from pathlib import Path
from time import perf_counter

import av
import numpy as np
from PIL import Image
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from .replay import Candidate, Config, Reading, WindowBudget, replay


PHASE_PROMPT = (
    "In this image, A means an operation is currently being performed, "
    "B means a result or completed state is visible, and C means the image "
    "does not show either clearly. Classify the image. Answer A, B, or C."
)
CLOUD_PROMPT = (
    "Is there visual evidence of (A) an operation under way whose outcome "
    "is missing, (B) a visible outcome or completed state, or (C) neither? "
    "Return A, B, or C using only the image."
)
CAPTION_PROMPT = "Name one concrete visible result or state in at most eight words."
PHASES = ("open", "check", "other")


class Model:
    def __init__(self, path):
        self.model = AutoModelForImageTextToText.from_pretrained(
            path, local_files_only=True, dtype=torch.float32
        ).eval()
        self.processor = AutoProcessor.from_pretrained(
            path, local_files_only=True, use_fast=True
        )
        self.processor.image_processor.do_image_splitting = False
        tokenizer = self.processor.tokenizer
        self.options = [tokenizer.encode(letter, add_special_tokens=False)[0] for letter in "ABC"]

    @lru_cache(maxsize=8)
    def prompt(self, question):
        message = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
        return self.processor.apply_chat_template(message, add_generation_prompt=True)

    @torch.inference_mode()
    def scores(self, image, question):
        inputs = self.processor(text=self.prompt(question), images=[image], return_tensors="pt")
        logits = self.model(**inputs, logits_to_keep=1, use_cache=False).logits[0, -1]
        return logits[self.options]

    @lru_cache(maxsize=2)
    def prior(self, question):
        # Remove fixed answer-letter bias measured on a content-free image.
        return self.scores(Image.new("RGB", (128, 128), (127, 127, 127)), question)

    def classify(self, image, question):
        return PHASES[(self.scores(image, question) - self.prior(question)).argmax().item()]

    @torch.inference_mode()
    def classify_batch(self, images, question):
        inputs = self.processor(text=[self.prompt(question)] * len(images),
                                images=[[image] for image in images], padding=True, return_tensors="pt")
        logits = self.model(**inputs, logits_to_keep=1, use_cache=False).logits[:, -1, self.options]
        return [PHASES[index] for index in (logits - self.prior(question)).argmax(dim=-1).tolist()]

    @torch.inference_mode()
    def caption(self, image):
        inputs = self.processor(text=self.prompt(CAPTION_PROMPT), images=[image], return_tensors="pt")
        output = self.model.generate(**inputs, max_new_tokens=10, do_sample=False)
        tokens = output[0, inputs.input_ids.shape[1]:]
        return self.processor.tokenizer.decode(tokens, skip_special_tokens=True).strip()


def visual_bytes(image):
    for max_size, quality in ((640, 77), (512, 66), (384, 60), (224, 50), (112, 45)):
        thumbnail = image.copy()
        thumbnail.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
        output = io.BytesIO()
        thumbnail.save(output, format="JPEG", quality=quality)
        if output.tell() <= 12_000:
            return output.getvalue()
    raise ValueError("A frame exceeds the pilot JPEG budget at the minimum resolution")


def frames(path, stride, horizon):
    with av.open(str(path)) as container:
        video = container.streams.video[0]
        first = (video.start_time or 0) * float(video.time_base)
        tick = 0
        for raw in container.decode(video):
            if raw.pts is None:
                continue
            moment = raw.time - first
            if moment > horizon:
                break
            if moment + 0.001 < tick * stride:
                continue
            image = raw.to_image()
            image.thumbnail((640, 480), Image.Resampling.LANCZOS)
            yield tick, moment, image
            tick += 1


def make_stream(path, query, stride, edge):
    samples = []
    times = []
    prior = None
    prior_cue = "other"
    scene = 0
    episode = 0
    source = iter(frames(path, stride, query))
    while batch := list(islice(source, 4)):
        reduced = [frame.resize((128, 128), Image.Resampling.BOX) for _, _, frame in batch]
        cues = edge.classify_batch(reduced, PHASE_PROMPT)
        for (tick, timestamp, frame), miniature, cue in zip(batch, reduced, cues, strict=True):
            summary = np.asarray(miniature.convert("L").resize((12, 12)), dtype=np.float32)
            delta = float(np.mean(np.abs(summary - prior)) / 255) if prior is not None else 0.5
            if delta > 0.24 and prior is not None:
                scene += 1
                episode = 0
                prior_cue = "other"
            if cue == "open" and prior_cue != "open":
                episode += 1
            signature = bytes(np.rint(summary.ravel() / 32).astype(np.uint8)).hex()
            changed = delta > 0.075 or cue != prior_cue
            samples.append([Candidate(tick, str(scene), episode, cue, signature, delta, changed,
                                      visual_bytes(frame))])
            times.append(timestamp)
            prior = summary
            prior_cue = cue
    return samples, times


def assess(row, times, result):
    captures = [times[evidence.tick] for evidence in result.evidence]
    intervals = [any(start <= moment <= end for moment in captures)
                 for start, end in row["intervals"]]
    return {
        "intervals_present": sum(intervals),
        "intervals": len(intervals),
        "all_intervals_present": all(intervals),
        "uplink_bytes": result.uplink_bytes,
        "downlink_bytes": result.downlink_bytes,
        "uplink_messages": len(result.uptimes),
        "downlink_messages": len(result.downtimes),
        "needs_sent": result.needs_sent,
        "needs_received": result.needs_received,
        "needs_matched": result.needs_matched,
        "needs_fulfilled_by_cloud": result.needs_fulfilled,
        "uplinks_in_flight": result.uplinks_in_flight,
        "captures": captures,
    }


def interval_ceiling(intervals, samples):
    return sum(any(start <= time <= end for time in samples)
               for start, end in intervals)


def main():
    parser = argparse.ArgumentParser(description="Run frozen small VLMs on chronological raw-video inputs.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("edge_model", type=Path)
    parser.add_argument("cloud_model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stride", type=float, default=4.0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--include-group", action="append")
    parser.add_argument("--also-window-seconds", type=float, default=0)
    args = parser.parse_args()
    if min(args.stride, args.threads) <= 0 or min(args.limit, args.also_window_seconds) < 0:
        parser.error("Stride and threads must be positive, limits and budget window nonnegative")
    torch.set_num_threads(args.threads)
    rows = json.loads(args.manifest.read_text(encoding="utf-8"))
    if args.include_group:
        rows = [row for row in rows if row.get("group") in args.include_group]
    if args.limit:
        rows = rows[:args.limit]
    edge, cloud = Model(args.edge_model), Model(args.cloud_model)
    runs = []
    for row in rows:
        video = args.manifest.parent / row["local_video"]
        started = perf_counter()
        samples, times = make_stream(video, row["query"], args.stride, edge)
        edge_seconds = perf_counter() - started
        cloud_roles = Counter()
        cloud_seconds = []

        @lru_cache(maxsize=None)
        def interpret(jpeg):
            started = perf_counter()
            with Image.open(io.BytesIO(jpeg)) as frame:
                image = frame.convert("RGB")
            role = cloud.classify(image, CLOUD_PROMPT)
            cloud_roles[role] += 1
            if role == "other":
                cloud_seconds.append(perf_counter() - started)
                return Reading()
            caption = cloud.caption(image)
            cloud_seconds.append(perf_counter() - started)
            if role == "open":
                return Reading(fact=caption or None, needs="check")
            return Reading(fact=caption or None, resolves="check")

        window_seconds = 120 if row.get("group") in {"transition", "specified"} else 30
        config = Config(cache=max(1, int(window_seconds / args.stride)),
                        uplink_period=2, downlink_period=2, uplink_delay=1, downlink_delay=1,
                        ttl=max(1, int(window_seconds / args.stride)),
                        total_bytes=max(1, len(samples) // 4) * 14_000,
                        total_messages=max(4, len(samples) // 2))
        query_tick = int(row["query"] // args.stride)
        first_pull_tick = max(0, query_tick + config.downlink_delay - config.cache)
        configs = {"": config}
        if args.also_window_seconds:
            ticks = ceil(args.also_window_seconds / args.stride)
            windows = ceil((query_tick + 1) / ticks)
            configs["-paced"] = replace(config, window_budget=WindowBudget(
                ticks, ceil(config.total_bytes / windows), ceil(config.total_messages / windows)
            ))
        policies = {}
        for suffix, replay_config in configs.items():
            for policy in ("A", "B", "local-need", "C"):
                result = replay(samples, lambda candidate: interpret(candidate.jpeg),
                                replay_config, policy, close_tick=query_tick)
                outcomes = assess(row, times, result)
                outcomes["trace"] = result.trace
                outcomes["cloud_facts"] = [
                    {"key": list(key), "capture": times[tick]} for key, tick in result.accepted_facts.items()
                ]
                outcomes["wire"] = result.wire
                policies[policy + suffix] = outcomes
        runs.append({
            "id": row["source_id"], "task": row["task"], "group": row.get("group"),
            "frames": len(samples), "edge_roles": dict(Counter(c.cue for row in samples for c in row)),
            "cloud_roles": dict(cloud_roles), "config": asdict(config), "policies": policies,
            "paced_config": asdict(configs["-paced"]) if "-paced" in configs else None,
            "edge_wall_seconds": edge_seconds, "unique_cloud_wall_seconds": sum(cloud_seconds),
            "sampled_interval_ceiling": interval_ceiling(row["intervals"], times),
            "pull_interval_ceiling": interval_ceiling(
                row["intervals"], times[first_pull_tick:]
            ),
        })
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"stride_seconds": args.stride, "runs": runs}, indent=2),
                               encoding="utf-8")
        print(f"{row['source_id']} {len(samples)} frames "
              f"{ {k: v['intervals_present'] for k, v in policies.items()} }", flush=True)


if __name__ == "__main__":
    main()
