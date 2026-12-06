import argparse
from collections import defaultdict
from dataclasses import replace
from functools import lru_cache
from itertools import product
import json
from math import ceil, floor
from pathlib import Path

from ..joint_memory_pilot.replay import Config, WindowBudget, json_bytes, replay, uplink_size
from .ocr import Ocr, cloud_read, normalize, observe


def scored(questions, rows):
    measurements = []
    for question in questions:
        normalized = {normalize(answer) for answer in question["answers"]}
        references = {ref for ref in normalized if ref}
        evidence = question.get("evidence")
        visible = {text for time, text in rows[question["id"]]
                   if (not evidence or any(start <= time <= end for start, end in evidence))}
        matches = sum(any(f" {ref} " in f" {text} " for text in visible) for ref in references)
        measurements.append({"id": question["id"], "hits": matches, "references": len(references),
                             "all": bool(references) and matches == len(references),
                             "visible": len(visible)})
    return measurements


def score_replay(result, questions, times, stride, config, read, verify):
    receipts = defaultdict(list)
    for event in result.trace:
        if event["action"] == "upload":
            receipts[tuple(event["key"]), event["captured"]].append(event["time"] + config.uplink_delay)
    rows = defaultdict(list)
    for candidate in result.evidence:
        text, confidence = read(candidate.jpeg)
        if confidence < verify or len(text.replace(" ", "")) < 2:
            continue
        received = min(receipts[candidate.scope, candidate.tick])
        for question in questions:
            if received * stride <= question["query"] and times[candidate.tick] <= question["query"]:
                rows[question["id"]].append((times[candidate.tick], text))
    return scored(questions, rows)


def all_candidate_ceiling(stream, questions, times, read, verify):
    rows = defaultdict(list)
    for batch in stream:
        for candidate in batch:
            text, confidence = read(candidate.jpeg)
            timestamp = times[candidate.tick]
            if confidence >= verify and len(text.replace(" ", "")) >= 2:
                for question in questions:
                    if timestamp <= question["query"]:
                        rows[question["id"]].append((timestamp, text))
    return scored(questions, rows)


def local_variants(stream, local, read):
    ranked = {"local-ocr": [], "native-ocr": [], "uniform": []}
    seen = {"local-ocr": {}, "native-ocr": {}}
    for batch in stream:
        variants = {label: [] for label in ranked}
        for candidate in batch:
            variants["uniform"].append(replace(candidate, priority=0.0))
            for label, prediction in (("local-ocr", local.get((candidate.scope, candidate.tick))),
                                      ("native-ocr", read(candidate.jpeg))):
                text, confidence = prediction
                previous = seen[label].get(candidate.scope)
                fresh = bool(text) and (previous is None or previous != text)
                if confidence >= 0.55:
                    seen[label][candidate.scope] = text
                priority = candidate.priority * 0.30 + confidence * 0.45 + (0.50 if fresh else 0)
                variants[label].append(replace(candidate, priority=priority))
        for label, items in variants.items():
            ranked[label].append(items)
    return ranked


def query_pull(stream, local, questions, times, stride, config, read, verify):
    rows = defaultdict(list)
    actual_bytes = actual_messages = 0
    for question in sorted(questions, key=lambda r: r["query"]):
        evidence = question.get("evidence")
        query = question["query"]
        query_tick = ceil(query / stride)
        arrives = (ceil(query_tick / config.downlink_period) * config.downlink_period
                   + config.downlink_delay)
        cost = len(json_bytes([question["id"], question["question"], evidence]))
        if actual_bytes + cost > config.total_bytes or actual_messages >= config.total_messages:
            continue
        actual_bytes += cost
        actual_messages += 1
        deadline = arrives + ceil(5 / stride)
        candidates = [
            candidate for batch in stream[max(0, arrives - config.cache):query_tick + 1]
            for candidate in batch
            if times[candidate.tick] <= query and
            (not evidence or any(start <= times[candidate.tick] <= end for start, end in evidence))
        ]
        unique = set()
        for send in range(ceil(arrives / config.uplink_period) * config.uplink_period,
                          deadline + 1 - config.uplink_delay, config.uplink_period):
            choices = [candidate for candidate in candidates
                       if candidate.scope not in unique and candidate.tick + config.cache >= send
                       and actual_bytes + uplink_size(candidate) <= config.total_bytes
                       and actual_messages < config.total_messages]
            if not choices:
                break
            candidate = max(choices, key=lambda item: (local[item.scope, item.tick][1], item.priority))
            unique.add(candidate.scope)
            actual_bytes += uplink_size(candidate)
            actual_messages += 1
            text, confidence = read(candidate.jpeg)
            if confidence >= verify and len(text.replace(" ", "")) >= 2:
                rows[question["id"]].append((times[candidate.tick], text))
    return {"bytes": actual_bytes, "messages": actual_messages, "queries": scored(questions, rows)}


def evaluate(stream, local, times, questions, stride, uplink_seconds, ocr):
    read = lru_cache(maxsize=None)(ocr.read)
    variants = local_variants(stream, local, read)
    duration = max(q["query"] for q in questions)
    rows = []
    ceiling = {verify: all_candidate_ceiling(stream, questions, times, read, verify)
               for verify in (0.78, 0.88)}
    for seconds, rate, delay, verify in product((2, 6), (1200, 3600), (0, 0.5, 1.5), (0.78, 0.88)):
        period = max(1, round(uplink_seconds / stride))
        bucket = round(5 / stride)
        messages = ceil((duration + 1) / 0.5) * 2
        config = Config(
            cache=ceil(seconds / stride), uplink_period=period, downlink_period=period * 2,
            uplink_delay=ceil(0.25 / stride), downlink_delay=ceil(delay / stride),
            ttl=ceil(10 / stride), total_bytes=ceil((duration + 1) * rate), total_messages=messages,
            window_budget=WindowBudget(bucket, 5 * rate, 20)
        )
        codes = {"uniform": "A", "visual": "A", "local-ocr": "A", "native-ocr": "A",
                 "coverage": "B", "local-followup": "local-need", "joint": "C",
                 "local-priority": "local-need", "joint-priority": "C"}
        modes = {}
        for label, policy in codes.items():
            case = replace(config, need_before_deadline=True) if label.endswith("-priority") else config
            output = replay(variants.get(label, stream),
                            lambda c: cloud_read(c, read, verify, 0.16),
                            case, policy, close_tick=floor(duration / stride))
            modes[label] = {
                "bytes": output.total_bytes, "messages": output.total_messages,
                "needs_sent": output.needs_sent, "needs_received": output.needs_received,
                "needs_matched": output.needs_matched,
                "needs_fulfilled": output.needs_fulfilled,
                "queries": score_replay(output, questions, times, stride, config, read, verify),
            }
        modes["query-pull"] = query_pull(stream, local, questions, times, stride,
                                        replace(config, window_budget=None), read, verify)
        rows.append({"cache_seconds": seconds, "bytes_per_second": rate, "delay_seconds": delay,
                     "verify": verify, "modes": modes})
    return rows, ceiling


def main():
    parser = argparse.ArgumentParser(description="Compare causal OCR evidence exchange at matched budgets.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", choices=("holdout", "discovery"), default="discovery")
    parser.add_argument("--limit", type=int, default=0, help="Maximum videos per dataset, zero means all")
    parser.add_argument("--stride", type=float, default=0.5)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--detector-size", type=int, default=384)
    parser.add_argument("--uplink-seconds", type=float, default=0.5)
    args = parser.parse_args()
    if min(args.stride, args.threads, args.detector_size, args.uplink_seconds) <= 0 or args.limit < 0:
        parser.error("Time intervals, threads and detector size must be positive and limit nonnegative")
    ocr = Ocr(args.threads, args.detector_size)
    payload = {"split": args.split, "stride": args.stride, "detector_size": args.detector_size,
               "uplink_seconds": args.uplink_seconds, "videos": []}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    visited = defaultdict(int)
    for video in json.loads(args.manifest.read_text(encoding="utf-8")):
        dataset = video["dataset"]
        if video["split"] != args.split or (args.limit and visited[dataset] >= args.limit):
            continue
        visited[dataset] += 1
        questions = video["questions"]
        horizon = max(q["query"] for q in questions)
        before = ocr.seconds.copy()
        stream, local, times = observe(args.manifest.parent / video["local_video"], horizon, args.stride, ocr)
        settings, ceiling = evaluate(stream, local, times, questions, args.stride, args.uplink_seconds, ocr)
        payload["videos"].append({
            "dataset": dataset, "subset": video["subset"], "video_id": video["video_id"],
            "frames": len(times), "last_capture": times[-1] if times else None,
            "candidates": sum(len(items) for items in stream), "settings": settings,
            "all_candidate_ceiling": ceiling,
            "seconds": {key: seconds - before[key] for key, seconds in ocr.seconds.items()},
        })
        partial = args.output.with_suffix(args.output.suffix + ".part")
        partial.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        partial.replace(args.output)
        print(dataset, video["subset"], video["video_id"], len(times), sum(map(len, stream)), flush=True)


if __name__ == "__main__":
    main()
