import argparse
from dataclasses import asdict
from functools import lru_cache
import json

from .fixture import PERIOD, interpret, sequence
from .replay import Config, replay


POLICIES = ("A", "B", "local-need", "C")
PULL_OFFSETS = (11, 15)


def score(result, truth):
    outcomes = {key for key in result.accepted_facts if key[2] in {"ready", "fault"}}
    return {
        "correct": len(outcomes & truth),
        "wrong": len(outcomes - truth),
        "outcomes": len(truth),
        "uplink_bytes": result.uplink_bytes,
        "downlink_bytes": result.downlink_bytes,
        "uplink_messages": len(result.uptimes),
        "downlink_messages": len(result.downtimes),
        "needs_sent": result.needs_sent,
        "needs_received": result.needs_received,
        "needs_matched": result.needs_matched,
        "needs_fulfilled": result.needs_fulfilled,
    }


def evaluate(seeds, cycles, conditions, max_bytes, max_messages):
    rows = []
    for distractors in sorted({condition[0] for condition in conditions}):
        results = [
            (cache, delay, {policy: [] for policy in (*POLICIES, *(f"pull-{t}" for t in PULL_OFFSETS))})
            for count, cache, delay in conditions if count == distractors
        ]
        for seed in seeds:
            samples, truth = sequence(seed, cycles, distractors)
            query_targets = {
                offset: {cycle * PERIOD + offset: [(station, episode, "check")]
                         for cycle, (station, episode, _) in enumerate(truth)}
                for offset in PULL_OFFSETS
            }
            truth = set(truth)
            cached = lru_cache(maxsize=None)(interpret)
            for cache, delay, measurements in results:
                config = Config(cache=cache, downlink_delay=delay,
                                total_bytes=max_bytes, total_messages=max_messages)
                for policy in POLICIES:
                    metrics = score(replay(samples, cached, config, policy), truth)
                    measurements[policy].append(metrics)
                for offset, queries in query_targets.items():
                    result = replay(samples, cached, config, "query-pull", query_needs=queries)
                    measurements[f"pull-{offset}"].append(score(result, truth))
        for cache, delay, measurements in results:
            rows.append({
                "distractors": distractors,
                "cache_ticks": cache,
                "feedback_delay_ticks": delay,
                "policy": {
                    policy: {
                        metric: sum(trial[metric] for trial in trials)
                        for metric in trials[0]
                    }
                    for policy, trials in measurements.items()
                },
            })
    return rows


def main():
    parser = argparse.ArgumentParser(description="Replay a controlled visual panel workload.")
    parser.add_argument("--heldout", action="store_true")
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--cycles", type=int, default=5)
    parser.add_argument("--bytes", type=int, default=62_000)
    parser.add_argument("--messages", type=int, default=80)
    args = parser.parse_args()
    if args.seeds < 1 or args.cycles < 1:
        parser.error("seeds and cycles must be positive")
    start = 10_000 if args.heldout else 0
    seeds = range(start, start + args.seeds)
    conditions = (
        [(3, 3, 0), (3, 3, 10), (0, 3, 0), (3, 9, 10), (1, 3, 2)]
        if args.heldout else
        [(decoys, cache, delay) for decoys in (0, 1, 3)
         for cache in (2, 3, 6, 9) for delay in (0, 2, 6, 10)]
    )
    rows = evaluate(seeds, args.cycles, conditions, args.bytes, args.messages)
    config = asdict(Config(total_bytes=args.bytes, total_messages=args.messages))
    print(json.dumps({"config": config, "seeds": list(seeds), "cycles": args.cycles,
                      "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
