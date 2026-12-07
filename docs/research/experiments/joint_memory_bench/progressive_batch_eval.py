import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from .progressive import Policy, Setting, latest_versions, replay
from .progressive_diagnostic import answer
from .progressive_eval import CONCEPTS, fit, known_history, load_row, qa_similarity, score
from .progressive_features import cache_file
from .run_events import span_matching
from .shot_qa import Clip, choose_specific


EDGE = Policy("edge", local=True, max_fidelity=1)
CLOUD = Policy("cloud", cloud=True, max_fidelity=1)
JOINT = replace(EDGE, name="joint", cloud=True)
MARGINAL = replace(JOINT, name="marginal-joint", marginal_need=True)
CONTROLS = (
    Policy("preview", fixed=0),
    Policy("uniform-medium", fixed=1),
    Policy("edge-medium", fixed=1, local=True),
    Policy("native-medium", fixed=1, local=True, oracle=True),
    EDGE,
    replace(EDGE, name="edge-fill", fill=True),
    CLOUD,
    JOINT,
    MARGINAL,
    replace(MARGINAL, name="marginal-no-history", cloud_history=False),
    replace(MARGINAL, name="marginal-cloud-only", local=False),
    replace(MARGINAL, name="scoped-joint", request_scope=4),
    replace(MARGINAL, name="scoped-cloud-only", local=False, request_scope=4),
    replace(EDGE, name="local-dedup", local_dedup=True),
    replace(EDGE, name="coverage-only", coverage_feedback=True),
    replace(MARGINAL, name="coverage-and-need", coverage_feedback=True),
)


def label_opportunity(times, question, setting):
    """Return optimistic request feasibility from the timing grid and then apply the labels."""
    captures = np.arange(len(times))
    packet = setting.packet_ticks
    interval = setting.feedback_ticks
    to_cloud = captures // packet * packet + packet - 1 + setting.uplink_ticks
    decision = ((to_cloud + interval - 1) // interval) * interval
    on_edge = decision + setting.cloud_ticks + setting.downlink_ticks
    departure = on_edge // packet * packet + packet - 1
    arrives = (departure + setting.uplink_ticks) * setting.stride
    reachable = ((departure <= captures + setting.cache_ticks) & (arrives <= question["query"])
                 & (times <= question["query"]))
    label = np.zeros(len(times), dtype=bool)
    for start, end in question["evidence"]:
        margin = setting.stride / 2 if start == end else 0
        label |= (times >= start - margin) & (times <= end + margin)
    return label & reachable


def diagnose_requests(asset, problems, record, exchange, setting):
    times, known = record
    rows = []
    for question in asset["questions"]:
        identifier = question["id"]
        problem = problems[identifier]
        eligible = label_opportunity(times, question, setting)
        priorities = np.where(eligible, 0.75 + 0.24 * known.native_gap, 0.0)
        reference = replay(known, setting, MARGINAL, request_scores=priorities)
        query = question["query"]
        window_start = question.get("window_start", 0)
        selected = latest_versions(reference, times, setting.stride, query, window_start=window_start)
        dropped = latest_versions(reference, times, setting.stride, query, include_needs=False,
                                  window_start=window_start)
        actual = latest_versions(exchange, times, setting.stride, query, window_start=window_start)
        actual_without = latest_versions(exchange, times, setting.stride, query, include_needs=False,
                                         window_start=window_start)
        labels = question["evidence"]
        margin = setting.stride / 2
        rows.append({"id": identifier, "answer": question["answer_index"], "targets": len(labels),
                     "timely_labels": span_matching(labels, times[eligible], margin),
                     "oracle_answer": answer(problem, selected), "oracle_deletion": answer(problem, dropped),
                     "specific_oracle_answer": answer(problem, selected, choose_specific),
                     "specific_oracle_deletion": answer(problem, dropped, choose_specific),
                     "oracle_requests": reference.sent_needs, "oracle_matched": reference.matched_needs,
                     "actual_answer": answer(problem, actual), "actual_deletion": answer(problem, actual_without),
                     "oracle_bytes": reference.uplink + reference.downlink})
    return rows


def readout_ceiling(asset, problems, times, stride):
    rows = []
    for question in asset["questions"]:
        identifier = question["id"]
        query = question["query"]
        allowed = (times >= question.get("window_start", 0)) & (times <= query)
        annotated = np.zeros(times.shape, dtype=bool)
        for start, end in question["evidence"]:
            margin = stride / 2 if start == end else 0
            annotated |= (times >= start - margin) & (times <= end + margin)
        masks = {"all-preview": (0, allowed), "all-medium": (1, allowed), "all-detail": (2, allowed),
                 "annotated-detail": (2, allowed & annotated), "recent-detail": (2, allowed & (times >= query - 30))}
        references = {name: [(i, level) for i in np.flatnonzero(mask)] for name, (level, mask) in masks.items()}
        problem = problems[identifier]
        rows.append({"id": identifier, "answer": question["answer_index"],
                     "total_evidence": len(question["evidence"]),
                     "sampled_evidence": span_matching(question["evidence"], times[allowed], stride / 2),
                     "predictions": {name: answer(problem, selected) for name, selected in references.items()},
                     "specific_predictions": {name: answer(problem, selected, choose_specific)
                                              for name, selected in references.items()}})
    return rows


def read_records(path, cache, weights):
    data = json.loads(path.read_text(encoding="utf-8"))
    for row in data["videos"]:
        source = Path(row["source_features"])
        yield row, data["stride"], {"source": source, "encoded": cache_file(cache, source, weights)}


def main():
    parser = argparse.ArgumentParser(description="Compare sparse batched policies on prior development videos.")
    parser.add_argument("replay", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", choices=("herbench", "meminstream"))
    parser.add_argument("--cloud-latency", type=float, default=0)
    parser.add_argument("--rate", type=int, default=850)
    parser.add_argument("--packet-period", type=float, default=4)
    parser.add_argument("--feedback-period", type=float, default=4)
    parser.add_argument("--raw-cache-seconds", type=int, default=30)
    parser.add_argument("--readout-ceiling", action="store_true", help="Add frame-based readout references")
    args = parser.parse_args()

    def key(row):
        return row["dataset"], row["video"]

    assets = {key(row): row for row in json.loads(args.manifest.read_text(encoding="utf-8"))}
    network = Clip(args.weights, 2)
    language = network.text(CONCEPTS)
    training = [record for row, _, record in read_records(args.training, args.cache, args.weights)
                if row["split"] == "discovery"]
    models = fit((load_row(record) for record in training), language)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results = []
    for row, stride, item in read_records(args.replay, args.cache, args.weights):
        if args.dataset and row["dataset"] != args.dataset:
            continue
        if stride != 1:
            raise ValueError("This development protocol compares identical one-second samples")
        original = assets[key(row)]
        record = load_row(item)
        observation, frames, _ = record
        known, _ = known_history(record, models, language)
        problems = qa_similarity(original, frames, network)
        if not problems:
            raise ValueError(f"No supported original questions for {row['video']}")
        asset = {**original, "questions": [q for q in original["questions"] if q["id"] in problems]}
        setting = Setting(stride, args.raw_cache_seconds, args.rate, 4, args.packet_period, args.feedback_period,
                          2, args.cloud_latency)
        per_frame = replace(setting, uplink_period=1)
        dense = replay(known, per_frame, CONTROLS[0])
        receipts = {policy.name: replay(known, setting, policy) for policy in CONTROLS}
        controls = {}
        for name, result in receipts.items():
            base = score(asset, problems, result, observation.times, setting)
            specific = score(asset, problems, result, observation.times, setting, choose_specific)
            controls[name] = {**base, "scoped_matches": len(result.scoped_matches),
                              "coverage_sent": result.sent_coverage, "skipped_upgrades": result.skipped_upgrades,
                              "specific_predictions": {q["id"]: q["prediction"] for q in specific["questions"]}}
        comparisons = diagnose_requests(asset, problems, (observation.times, known), receipts[MARGINAL.name], setting)
        results.append({"dataset": row["dataset"], "source": row["video"],
                        "settings": {"stride": stride, "cache": setting.cache, "rate": setting.rate,
                                     "uplink_latency": setting.uplink_ticks * stride,
                                     "downlink_latency": setting.downlink_ticks * stride,
                                     "cloud_latency": setting.cloud_ticks * stride,
                                     "uplink_period": setting.packet_ticks * stride,
                                     "feedback_period": setting.feedback_ticks * stride},
                        "per_frame_preview": score(asset, problems, dense, observation.times, per_frame),
                        "policies": controls, "diagnosis": comparisons})
        if args.readout_ceiling:
            results[-1]["readout_ceiling"] = readout_ceiling(asset, problems, observation.times, stride)
        partial = args.output.with_suffix(".part")
        partial.write_text(json.dumps(results, indent=2), encoding="utf-8")
        partial.replace(args.output)
        print(row["dataset"], row["video"], len(problems), flush=True)


if __name__ == "__main__":
    main()
