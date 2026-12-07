import argparse
from collections import deque
import json
from math import ceil
from pathlib import Path

import numpy as np

from .progressive import NEED_PACKET, Policy, Setting, replay
from .progressive_batch_eval import read_records
from .progressive_eval import CONCEPTS, fit, known_history, load_row
from .shot_qa import Clip
from .standing_need_audit import predict, priors, steps


def form_requests(scores, vocabulary, arrivals, length, goal, counts, setting, margin, *, fixed_cadence=False):
    """Make standing requests on feedback slots from already received classifications."""
    requests = {"goal": [], "last": [], "prefix": []}
    seen = []
    votes = deque(maxlen=3)
    history = []
    pending = iter(arrivals)
    arrival = next(pending, None)
    validity = 2 * setting.feedback_ticks
    for tick in range(0, length, setting.feedback_ticks):
        while arrival is not None and arrival.arrives <= tick:
            ranked = np.argsort(scores[arrival.capture], kind="stable")[-2:]
            runner_up, best = map(int, ranked)
            score = scores[arrival.capture, best] - scores[arrival.capture, runner_up]
            label = vocabulary[best] if score >= margin else None
            votes.append(label)
            if label is not None and votes.count(label) >= 2 and (not history or label != history[-1]):
                history.append(label)
                seen.append((arrival.capture, label))
            arrival = next(pending, None)
        for name, width in (("goal", 0), ("last", 1), ("prefix", 3)):
            prediction = predict(counts, goal, history, width)
            if prediction is None:
                continue
            active = tick + setting.cloud_ticks + setting.downlink_ticks
            previous = requests[name]
            if (not fixed_cadence and previous and prediction == previous[-1][1]
                    and active < previous[-1][0] + validity):
                continue
            previous.append((active, prediction))
    return requests, seen


def evaluate(requests, confirmed, sequence, times, question, setting):
    intervals = {(max(a, question["window_start"]), min(b, question["query"])): label
                 for label, a, b in sequence}
    targets = [(ceil(a), intervals[a, b]) for a, b in question["evidence"] if ceil(a) <= b]
    labeled = [(label, next((step for step, a, b in sequence if a <= times[i] <= b), None))
               for i, label in confirmed]
    validity = 2 * setting.feedback_ticks
    policies = {}
    for name, guesses in requests.items():
        hits = 0
        for capture, target in targets:
            eligible = [label for start, label in guesses if start <= capture < start + validity]
            if eligible and eligible[-1] == target:
                hits += 1
        policies[name] = {"requests": len(guesses), "bytes": len(guesses) * NEED_PACKET.size,
                          "forecasts": hits, "targets": len(targets)}
    return {"confirmed": len(confirmed), "confirmed_labeled": sum(step is not None for _, step in labeled),
            "correct_confirmations": sum(guess == step for guess, step in labeled), "policies": policies}


def main():
    parser = argparse.ArgumentParser(description="Test proactive COIN stage predictions from causal visual previews.")
    parser.add_argument("coin", type=Path)
    parser.add_argument("assets", type=Path)
    parser.add_argument("index", type=Path)
    parser.add_argument("training", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    database = json.loads(args.coin.read_text(encoding="utf-8"))["database"]
    assets = {asset["video"]: asset for asset in json.loads(args.assets.read_text(encoding="utf-8"))}
    counts = priors(database, assets)
    vocabularies = {}
    for video, source in database.items():
        if source["subset"] == "training" and video not in assets:
            vocabularies.setdefault(source["class"], set()).update(label for label, _, _ in steps(source))
    model = Clip(args.weights, 2)
    concepts = model.text(CONCEPTS)
    training = [load_row(record) for row, _, record in read_records(args.training, args.cache, args.weights)
                if row["split"] == "discovery"]
    fitted = fit(training, concepts)
    setting = Setting(1, 12, 850, 4, 4, 12, 2, 2)
    results = []
    for row, stride, record in read_records(args.index, args.cache, args.weights):
        if stride != 1 or row["video"] not in assets:
            raise ValueError("The probe requires the one-second development records")
        source = database[row["video"]]
        goal = source["class"]
        vocabulary = sorted(vocabularies[goal])
        if len(vocabulary) < 2:
            raise ValueError(f"Missing alternatives for {goal}")
        language = model.text(vocabulary)
        prepared = load_row(record)
        observation, frames, _ = prepared
        known, _ = known_history(prepared, fitted, concepts)
        preview = replay(known, setting, Policy("preview", fixed=0))
        sequence = steps(source)
        question, = assets[row["video"]]["questions"]
        for quality in (0, 1):
            scores = frames[quality] @ language.T
            for margin in (0, 0.025):
                for fixed_cadence in (False, True):
                    selected, seen = form_requests(scores, vocabulary, preview.arrivals, len(frames[quality]), goal,
                                                   counts, setting, margin, fixed_cadence=fixed_cadence)
                    diagnostics = evaluate(selected, seen, sequence, observation.times, question, setting)
                    results.append({"source": row["video"], "goal": goal, "quality": quality, "margin": margin,
                                    "fixed_cadence": fixed_cadence, **diagnostics})
        print(row["video"], flush=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
