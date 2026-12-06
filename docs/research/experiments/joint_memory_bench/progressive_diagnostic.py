import argparse
import json
from pathlib import Path

import numpy as np

from .progressive import POLICIES, Setting, latest_versions, replay
from .progressive_eval import CONCEPTS, fit, known_history, load_row, qa_similarity
from .progressive_features import cache_file
from .run_events import span_matching
from .shot_qa import Clip, choose


def answer(problem, selected, reader=choose):
    sim, orders, null = problem
    frames = np.asarray([i for i, _ in selected], dtype=int)
    quality = np.asarray([level for _, level in selected], dtype=int)
    return reader(sim[:, quality, frames], orders, null, 0.08)


def diagnostic(question, problem, times, known, setting, fixed):
    query = question["query"]
    slack = setting.stride / 2
    eligible = np.flatnonzero(times <= query)
    membership = np.zeros(times.shape, dtype=bool)
    for lo, hi in question["evidence"]:
        margin = slack if lo == hi else 0
        membership |= (times >= lo - margin) & (times <= hi + margin)
    arrival = 1 + np.arange(len(times))
    decision = arrival + arrival % 2
    requested = decision + setting.downlink_ticks
    timely = ((requested <= np.arange(len(times)) + setting.cache_ticks)
              & ((requested + 1) * setting.stride <= query))
    candidates = membership & timely
    scores = np.where(candidates, 0.75 + 0.24 * known.native_gap, 0.0)
    policy = next(p for p in POLICIES if p.name == "joint-progressive")
    receipt = replay(known, setting, policy, request_scores=scores)
    chosen = latest_versions(receipt, times, setting.stride, query)
    without = latest_versions(receipt, times, setting.stride, query, include_needs=False)
    predictions = {name: answer(problem, latest_versions(r, times, setting.stride, query))
                   for name, r in fixed.items()}
    actual = fixed["joint-progressive"]
    actual_chosen = latest_versions(actual, times, setting.stride, query)
    actual_without = latest_versions(actual, times, setting.stride, query, include_needs=False)
    predictions["joint-fixed-deletion"] = answer(problem, actual_without)
    for name, level in (("all-preview", 0), ("all-medium", 1), ("all-detail", 2)):
        predictions[name] = answer(problem, [(i, level) for i in eligible])
    predictions["annotated-detail"] = answer(problem, [(i, 2) for i in eligible if membership[i]])
    predictions["oracle-request"] = answer(problem, chosen)
    predictions["oracle-fixed-deletion"] = answer(problem, without)

    def refined(items):
        return span_matching(question["evidence"], [float(times[i]) for i, level in items if level >= 1], slack)

    return {"answer": question["answer_index"], "predictions": predictions,
            "oracle_bytes": receipt.uplink + receipt.downlink,
            "control_traffic": {name: {"bytes": r.uplink + r.downlink,
                                        "messages": r.up_messages + r.down_messages, "matched": r.matched_needs}
                                for name, r in fixed.items()},
            "joint_refined": refined(actual_chosen), "joint_refined_without_requested": refined(actual_without),
            "joint_matched": actual.matched_needs,
            "timely_labels": span_matching(question["evidence"], times[candidates], slack),
            "targets": len(question["evidence"]), "requested": receipt.matched_needs,
            "oracle_refined": refined(chosen), "oracle_refined_without_requested": refined(without)}


def main():
    parser = argparse.ArgumentParser(description="Check individual assumptions on existing development video only.")
    parser.add_argument("discovery", type=Path)
    parser.add_argument("secondary_development", type=Path)
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assets = {}
    for file in args.manifest:
        for asset in json.loads(file.read_text(encoding="utf-8")):
            assets[asset["dataset"], asset["video"]] = asset

    def load(entry):
        source = Path(entry["source_features"])
        return load_row({"source": source, "encoded": cache_file(args.cache, source, args.weights)})

    model = Clip(args.weights, 2)
    language = model.text(CONCEPTS)
    discovery = json.loads(args.discovery.read_text(encoding="utf-8"))
    secondary = json.loads(args.secondary_development.read_text(encoding="utf-8"))
    calibration = fit((load(entry) for entry in discovery["videos"]), language)
    output = []
    for source in (discovery, secondary):
        for row in source["videos"]:
            # Use development trailers and previously played long action clips, with no new test videos.
            if (source is discovery) != (row["dataset"] == "herbench"):
                continue
            asset = assets[row["dataset"], row["video"]]
            record = load(row)
            known, _ = known_history(record, calibration, language)
            observation, frames, _ = record
            problems = qa_similarity(asset, frames, model)
            if not problems:
                continue
            for cache in (12, 30):
                setting = Setting(source["stride"], cache, 850, 4)
                controls = {p.name: replay(known, setting, p) for p in POLICIES if p.name in
                            {"edge-medium", "edge-progressive", "edge-progressive-fill", "cloud-progressive",
                             "joint-novelty", "joint-progressive"}}
                for question in asset["questions"]:
                    identifier = question["id"]
                    if identifier in problems:
                        result = diagnostic(question, problems[identifier], observation.times, known, setting, controls)
                        output.append({"dataset": asset["dataset"], "source": asset["video"], "question": identifier,
                                       "cache": cache, **result})
            print(row["dataset"], Path(row["video"]).name, len(problems), flush=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
