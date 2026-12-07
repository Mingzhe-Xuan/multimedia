import argparse
from collections import Counter, defaultdict
import json
from math import ceil
from pathlib import Path

from .progressive import Setting


def steps(source):
    return [(" ".join(row["label"].split()).casefold(), *row["segment"])
            for row in sorted(source["annotation"], key=lambda item: item["segment"])]


def priors(database, excluded):
    counts = defaultdict(Counter)
    for video, source in database.items():
        if source["subset"] != "training" or video in excluded:
            continue
        goal = source["class"]
        labels = [label for label, _, _ in steps(source)]
        for i, label in enumerate(labels[1:], 1):
            counts[goal, ()][label] += 1
            for length in range(1, min(i, 3) + 1):
                counts[goal, tuple(labels[i - length:i])][label] += 1
    return counts


def predict(counts, goal, observed, width):
    for length in range(min(len(observed), width), -1, -1):
        context = tuple(observed[-length:]) if length else ()
        candidates = counts.get((goal, context))
        if candidates:
            label, _ = min(candidates.items(), key=lambda pair: (-pair[1], pair[0]))
            return label
    return None


def first_feedback(capture, setting):
    arrives = setting.next_uplink(capture) + setting.uplink_ticks
    tick = arrives + (-arrives % setting.feedback_ticks)
    return tick, tick + setting.cloud_ticks + setting.downlink_ticks


def evaluate(database, grounded, setting):
    counts = priors(database, {asset["video"] for asset in grounded})
    for asset in grounded:
        source = database[asset["video"]]
        q, = asset["questions"]
        origin = asset["clip"][0]
        if origin != 0:
            continue
        sequence = steps(source)
        for at, (target, start, end) in enumerate(sequence[1:], 1):
            left, right = max(start, q["window_start"]), min(end, q["query"])
            if [left, right] not in q["evidence"] or ceil(left) > right:
                continue
            _, preceding_start, preceding_end = sequence[at - 1]
            first = ceil(preceding_start)
            if first > preceding_end:
                continue
            decision, ready = first_feedback(first, setting)
            observed = [label for label, a, b in sequence[:at]
                        if ceil(a) <= b and setting.next_uplink(ceil(a)) + setting.uplink_ticks <= decision]
            predicted = {name: predict(counts, source["class"], observed, width)
                         for name, width in (("goal", 0), ("last", 1), ("prefix", 3))}
            initial = ceil(left)
            send = setting.next_uplink(max(ready, initial))
            _, reactive_ready = first_feedback(initial, setting)
            reactive_send = setting.next_uplink(reactive_ready)
            yield {"video": asset["video"], "goal": source["class"], "target": target,
                   "matches": {name: guess == target for name, guess in predicted.items()},
                   "ready_before_step": ready <= initial,
                   "ready_before_step_ends": ready <= right,
                   "first_frame_possible": send <= initial + setting.cache_ticks
                   and send + setting.uplink_ticks <= q["query"],
                   "reactive_first_frame_possible": reactive_send <= initial + setting.cache_ticks
                   and reactive_send + setting.uplink_ticks <= q["query"],
                   "signed_lead_seconds": initial - ready}


def main():
    parser = argparse.ArgumentParser(description="Measure a standing-need upper bound with annotated phase history.")
    parser.add_argument("coin", type=Path)
    parser.add_argument("grounded", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache-seconds", type=int, default=12)
    parser.add_argument("--feedback-period", type=int, default=12)
    parser.add_argument("--cloud-seconds", type=float, default=2)
    args = parser.parse_args()
    data = json.loads(args.coin.read_text(encoding="utf-8"))["database"]
    grounded = json.loads(args.grounded.read_text(encoding="utf-8"))
    setting = Setting(1, args.cache_seconds, 850, 4, 4, args.feedback_period, 2, args.cloud_seconds)
    rows = list(evaluate(data, grounded, setting))
    args.output.write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
