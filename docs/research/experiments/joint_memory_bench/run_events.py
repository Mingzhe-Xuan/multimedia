import argparse
from bisect import bisect_left
from collections import deque
from dataclasses import replace
from itertools import product
import json
from math import ceil, floor
from pathlib import Path

import numpy as np

from ..joint_memory_pilot.replay import Config, Reading, WindowBudget, replay
from .event_vision import VisualFeatures, candidates, observe


SETTINGS = tuple(product((12, 30), (1400, 2800), (0, 3)))


class SenderMemory:
    def __init__(self, features, recency=32):
        self.features = features
        self.sent_ticks = deque(maxlen=recency)

    def rank(self, candidate):
        if not self.sent_ticks:
            return candidate.priority
        previous = self.features[list(self.sent_ticks)]
        novelty = 1 - float((previous @ self.features[candidate.tick]).max())
        return novelty + 0.25 * candidate.priority

    def sent(self, candidate):
        self.sent_ticks.append(candidate.tick)


class ReceiverMemory:
    def __init__(self, high, trigger, ttl):
        self.high = high
        self.trigger = trigger
        self.ttl = ttl
        self.last = {}
        self.pending = {}
        self.confirmed = {}

    def read(self, candidate):
        vector = self.high[candidate.tick]
        scope = candidate.scope
        previous = self.last.get(scope)
        if previous is not None and candidate.tick <= previous.tick:
            return Reading()
        self.last[scope] = candidate
        pending = self.pending.get(scope)
        if pending is not None and candidate.tick > pending + self.ttl:
            self.pending.pop(scope)
            pending = None
        if pending is not None and candidate.cue == "check":
            later = candidate.tick > pending + 1
            different = 1 - self.high[pending] @ vector > 0.055
            if later and different:
                self.pending.pop(scope)
                return self.confirm(candidate, "check")
        if previous is not None and pending is None and self.trigger is not None:
            shift = 1 - self.high[previous.tick] @ vector > 0.15
            if self.trigger == "transition":
                ask = shift and candidate.cue == "change"
            else:
                ask = shift and previous.signature == candidate.signature
            if ask:
                self.pending[scope] = candidate.tick
                return Reading(needs="check")
        if pending is not None:
            return Reading()
        return self.confirm(candidate)

    def confirm(self, candidate, resolves=None):
        scope = candidate.scope
        vector = self.high[candidate.tick]
        gallery = self.confirmed.setdefault(scope, [])
        nearest = int(np.argmax(self.high[gallery] @ vector)) if gallery else None
        if nearest is None or 1 - self.high[gallery[nearest]] @ vector > 0.09:
            gallery.append(candidate.tick)
            nearest = len(gallery) - 1
        return Reading(fact=f"state-{nearest}", resolves=resolves)


class GapMemory(ReceiverMemory):
    def __init__(self, high, config, min_shift):
        super().__init__(high, None, config.ttl)
        self.cache = config.cache
        self.min_shift = min_shift
        self.gaps = {}

    def read(self, candidate):
        scope = candidate.scope
        previous = self.last.get(scope)
        gap = self.gaps.get(scope)
        if previous is not None and candidate.tick <= previous.tick:
            if gap is None or candidate.cue != "check" or not gap[0] < candidate.tick < gap[1]:
                return Reading()
            distances = 1 - self.high[list(gap)] @ self.high[candidate.tick]
            if float(distances.min()) <= 0.055:
                return self.confirm(candidate)
            self.gaps.pop(scope)
            return self.confirm(candidate, "check")
        self.last[scope] = candidate
        observed = self.confirm(candidate)
        if gap is not None and gap[1] - 1 + self.cache >= candidate.tick:
            return observed
        if previous is None or candidate.tick <= previous.tick + 1:
            return observed
        if 1 - self.high[previous.tick] @ self.high[candidate.tick] < self.min_shift:
            return observed
        self.gaps[scope] = (previous.tick, candidate.tick)
        return Reading(fact=observed.fact, needs="check", capture_window=(previous.tick + 1, candidate.tick - 1))


def span_matching(windows, selected_times, tolerance):
    """Maximum cardinality matching of timestamps to annotated intervals."""
    ordered = sorted(selected_times)
    hits = 0
    expanded = [(start - tolerance, end + tolerance) if start == end else (start, end)
                for start, end in windows]
    for start, end in sorted(expanded, key=lambda pair: pair[1]):
        index = bisect_left(ordered, start)
        if index < len(ordered) and ordered[index] <= end:
            hits += 1
            ordered.pop(index)
    return hits


def summarize(questions, per_question_selection, tolerance):
    scores = []
    for question, points in zip(questions, per_question_selection, strict=True):
        targets = question["evidence"]
        hits = span_matching(targets, points, tolerance)
        scores.append({"id": question["id"], "hits": hits, "targets": len(targets),
                       "all": hits == len(targets), "task": question["task"]})
    return scores


def uploaded_times(output, questions, times, uplink_delay, stride):
    receipts = [(event["captured"], (event["time"] + uplink_delay) * stride)
                for event in output.trace if event["action"] == "upload"]
    expected = len(output.evidence) + output.uplinks_in_flight
    if len(receipts) != expected:
        raise ValueError("Every transmission must be accounted for")
    return [[float(times[frame]) for frame, arrived in receipts
             if arrived <= q["query"] and times[frame] <= q["query"]] for q in questions]


def make_config(stride, ticks, cache_s, rate, delay_s):
    uplink_period = max(1, ceil(5200 / (rate * stride)))
    block = max(1, round(20 / stride))
    return Config(
        cache=ceil(cache_s / stride), uplink_period=uplink_period, downlink_period=1,
        uplink_delay=1, downlink_delay=ceil(delay_s / stride), ttl=ceil(12 / stride),
        total_bytes=ceil(ticks / block) * block * round(rate * stride),
        total_messages=ticks * 2, batch_records=4,
        window_budget=WindowBudget(block, block * round(rate * stride), block * 2),
        need_before_deadline=True,
    )


def comparison(stream, observed, questions, stride, config):
    rows = {}
    soft = replace(config, need_before_deadline=False, need_bonus=0.12, space_retries=True)
    for label, policy, features, request, settings in (
        ("uniform", "A", None, "disagreement", config),
        ("uniform-latest", "A", None, "disagreement", config),
        ("pixel-change", "A", None, "disagreement", config),
        ("edge-novelty", "A", observed.low, "disagreement", config),
        ("native-novelty", "A", observed.high, "disagreement", config),
        ("edge-followup", "local-need", observed.low, "disagreement", config),
        ("edge-followup-soft", "local-need", observed.low, "disagreement", soft),
        ("coverage", "B", observed.low, "disagreement", config),
        ("coverage-direct", "B", observed.low, None, config),
        ("joint-transition", "C", observed.low, "transition", config),
        ("joint-disagreement", "C", observed.low, "disagreement", config),
        ("joint-transition-soft", "C", observed.low, "transition", soft),
        ("joint-disagreement-soft", "C", observed.low, "disagreement", soft),
        ("joint-backfill-always", "C", observed.low, "gap-always", soft),
        ("joint-backfill", "C", observed.low, "gap", soft),
    ):
        chooser = SenderMemory(features) if features is not None else None
        if request in {"gap-always", "gap"}:
            receiver = GapMemory(observed.high, config, 0.15 if request == "gap" else -1.0)
        else:
            receiver = ReceiverMemory(observed.high, request, config.ttl)
        if label == "uniform":
            edge_priority = lambda _: 0.0
        elif label == "uniform-latest":
            edge_priority = lambda item: float(item.tick)
        elif label == "pixel-change":
            edge_priority = lambda item: float(observed.pixel_motion[item.tick])
        else:
            edge_priority = chooser.rank
        close_tick = floor(max(q["query"] for q in questions) / stride)
        outcome = replay(stream, receiver.read, settings, policy, close_tick=close_tick,
                         edge_priority=edge_priority, sent=chooser.sent if chooser else None)
        selections = uploaded_times(outcome, questions, observed.times, config.uplink_delay, stride)
        rows[label] = {
            "bytes": outcome.total_bytes, "uplink_bytes": outcome.uplink_bytes,
            "downlink_bytes": outcome.downlink_bytes, "messages": outcome.total_messages,
            "sent": outcome.needs_sent, "received": outcome.needs_received,
            "matched": outcome.needs_matched, "fulfilled": outcome.needs_fulfilled,
            "arrivals": [[e["captured"], e["time"] + config.uplink_delay]
                         for e in outcome.trace if e["action"] == "upload"],
            "need_arrivals": [[e["captured"], e["time"] + config.uplink_delay]
                              for e in outcome.trace if e["action"] == "upload" and e["matched"]],
            "questions": summarize(questions, selections, stride / 2),
        }
    return rows


def evaluate(asset, observed, stride, regimes=SETTINGS):
    questions = asset["questions"]
    stream = candidates(observed)
    sample_upper = [[float(t) for t in observed.times if t <= q["query"]] for q in questions]
    settings = []
    for cache, rate, delay in regimes:
        config = make_config(stride, len(stream), cache, rate, delay)
        retained = [[float(t) for t in observed.times
                     if q["query"] + (config.downlink_delay - config.cache) * stride <= t <= q["query"]]
                    for q in questions]
        settings.append({
            "cache_seconds": cache, "rate": rate, "requested_delay_seconds": delay,
            "actual_delay_seconds": config.downlink_delay * stride, "window_bytes": config.window_budget.bytes,
            "pull_upper": summarize(questions, retained, stride / 2),
            "modes": comparison(stream, observed, questions, stride, config),
        })
    return {
        "dataset": asset["dataset"], "video": asset["video"], "split": asset["split"],
        "frames": len(stream), "scenes": 1 + stream[-1][0].episode,
        "source_features": str(observed.cache_path.resolve()) if observed.cache_path else None,
        "edge_seconds": observed.low_seconds, "full_seconds": observed.high_seconds,
        "sample_upper": summarize(questions, sample_upper, stride / 2),
        "settings": settings,
    }


def main():
    parser = argparse.ArgumentParser(description="Replay asymmetric event evidence selection on real videos.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--feature-cache", type=Path, default=Path(__file__).parent / "cache/event_features")
    parser.add_argument("--stride", type=float, default=2.0)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--split", choices=("discovery", "holdout"))
    parser.add_argument("--dataset", choices=("herbench", "meminstream"))
    parser.add_argument("--max-query", type=float, default=float("inf"))
    parser.add_argument("--features-only", action="store_true", help="Cache sampled frames without replaying policies")
    parser.add_argument("--setting", nargs=3, type=int, metavar=("CACHE", "BPS", "DELAY"), action="append",
                        help="Replay one specified setting from the standard grid")
    args = parser.parse_args()
    if min(args.stride, args.threads, args.max_query) <= 0:
        parser.error("Stride, threads and maximum query time must be positive")
    regimes = tuple(map(tuple, args.setting)) if args.setting else SETTINGS
    if len(set(regimes)) != len(regimes) or any(r not in SETTINGS for r in regimes):
        parser.error("Use distinct settings from cache [12,30], rate [1400,2800], delay [0,3]")
    model = VisualFeatures(args.weights, args.threads)
    assets = json.loads(args.manifest.read_text(encoding="utf-8"))
    output = {"stride": args.stride, "split": args.split, "videos": []}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for asset in assets:
        horizon = max(q["query"] for q in asset["questions"])
        if (horizon > args.max_query or (args.split and asset["split"] != args.split)
                or (args.dataset and asset["dataset"] != args.dataset)):
            continue
        observed = observe(Path(asset["path"]), args.stride, horizon, model, args.feature_cache)
        if args.features_only:
            record = {"dataset": asset["dataset"], "video": asset["video"], "split": asset["split"],
                      "frames": len(observed.times), "scenes": None,
                      "source_features": str(observed.cache_path.resolve())}
        else:
            record = evaluate(asset, observed, args.stride, regimes)
        output["videos"].append(record)
        partial = args.output.with_suffix(args.output.suffix + ".part")
        partial.write_text(json.dumps(output, indent=2), encoding="utf-8")
        partial.replace(args.output)
        print(record["dataset"], record["split"], record["frames"], record["scenes"], flush=True)


if __name__ == "__main__":
    main()
