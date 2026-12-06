import argparse
from collections import Counter
from dataclasses import replace
from functools import lru_cache
from itertools import product
import json

from .fixture import PERIOD, interpret, sequence
from .replay import Config, WindowBudget, replay


TICKS_PER_SECOND = 2
WINDOW = WindowBudget(ticks=60 * TICKS_PER_SECOND, bytes=62_000, messages=80)
MINUTES = (2, 10, 30)
POLICIES = ("A", "B", "local-need", "C", "pull-11", "pull-15")


def run_policy(samples, truth, read, config, variant):
    if not variant.startswith("pull-"):
        return replay(samples, read, config, variant)
    offset = int(variant.removeprefix("pull-"))
    queries = {cycle * PERIOD + offset: [(station, episode, "check")]
               for cycle, (station, episode, _) in enumerate(truth)}
    return replay(samples, read, config, "query-pull", query_needs=queries)


def summary(result, truth):
    remembered = [fact in result.accepted_facts for fact in truth]
    third = len(truth) // 3
    half = len(truth) // 2
    return {
        "outcomes": len(truth),
        "correct": sum(remembered),
        "first_correct": sum(remembered[:third]),
        "middle_correct": sum(remembered[third:2 * third]),
        "last_correct": sum(remembered[2 * third:]),
        "pairs": half,
        "pairs_retained": sum(left and right for left, right in zip(remembered[:half], remembered[half:])),
        "bytes": result.total_bytes,
        "messages": result.total_messages,
        "need_matched": result.needs_matched,
        "need_fulfilled": result.needs_fulfilled,
    }


def continuous(seeds):
    totals = {(minutes, budget, policy): Counter()
              for minutes, budget, policy in product(
                  MINUTES, ("fixed-once", "scaled-total", "per-minute", "per-minute-slow"), POLICIES
              )}
    for seed in seeds:
        samples, outcomes = sequence(seed, cycles=MINUTES[-1] * WINDOW.ticks // PERIOD, distractors=3)
        read = lru_cache(maxsize=None)(interpret)
        for minutes in MINUTES:
            ticks = minutes * WINDOW.ticks
            prefix = samples[:ticks]
            truth = outcomes[:ticks // PERIOD]
            fixed = Config(cache=3, downlink_delay=0,
                           total_bytes=WINDOW.bytes, total_messages=WINDOW.messages)
            scaled = replace(fixed, total_bytes=minutes * WINDOW.bytes,
                             total_messages=minutes * WINDOW.messages)
            periodic = replace(scaled, window_budget=WINDOW)
            configs = {"fixed-once": fixed, "scaled-total": scaled,
                       "per-minute": periodic, "per-minute-slow": replace(periodic, downlink_delay=10)}
            for label, config in configs.items():
                for policy in POLICIES:
                    result = run_policy(prefix, truth, read, config, policy)
                    totals[minutes, label, policy].update(summary(result, truth))
    return [{"minutes": minutes, "budget": budget, "policy": policy, **row}
            for (minutes, budget, policy), row in totals.items()]


def delayed_followup(seeds):
    waits = (0, 10, 60, 300)
    totals = {(wait, lifetime, policy): Counter()
              for wait, lifetime, policy in product(waits, ("default", "long"), ("local-need", "C"))}
    for seed in seeds:
        samples, truth = sequence(seed, cycles=1, distractors=3)
        for wait in waits:
            shift = wait * TICKS_PER_SECOND
            stream = samples[:6] + [[] for _ in range(shift)]
            stream.extend([replace(item, tick=item.tick + shift) for item in row] for row in samples[6:])
            for lifetime, ttl in (("default", Config.ttl), ("long", Config.ttl + shift)):
                config = Config(cache=3, downlink_delay=0, ttl=ttl,
                                total_bytes=WINDOW.bytes, total_messages=WINDOW.messages)
                for policy in ("local-need", "C"):
                    result = replay(stream, interpret, config, policy)
                    totals[wait, lifetime, policy].update(summary(result, truth))
    return [{"added_wait_seconds": wait, "need_lifetime": lifetime, "policy": policy, **row}
            for (wait, lifetime, policy), row in totals.items()]


def main():
    parser = argparse.ArgumentParser(description="Run continuous visual replay and long-gap diagnostics.")
    parser.add_argument("--seeds", type=int, default=8)
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("seeds must be positive")
    seeds = range(20_000, 20_000 + args.seeds)
    print(json.dumps({"seeds": list(seeds), "continuous": continuous(seeds),
                      "delayed_followup": delayed_followup(seeds)}, indent=2))


if __name__ == "__main__":
    main()
