import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from .event_vision import Observations
from .progressive import History, POLICIES, Setting, latest_versions, replay
from .progressive_features import cache_file
from .run_events import span_matching
from .shot_qa import Clip, choose, parse, parse_actions


CONCEPTS = (
    "a close-up of a label, printed words, or a screen with text",
    "a person visible from the face",
    "hands manipulating a tool or a small object",
    "an unattended small object lying on a surface",
    "someone opening or closing an object",
    "a person changing their position or posture",
    "people interacting in the same place",
    "someone carrying or moving an object",
    "an assembled or completed object",
    "an outdoor scene with a person or a vehicle",
    "a view showing an entire room or scene",
    "a view of a specific object detail",
)


def ridge(inputs, labels):
    mean = inputs.mean(axis=0)
    centers = inputs - mean
    regularization = 0.1 * np.eye(centers.shape[1])
    weights = np.linalg.solve(centers.T @ centers + regularization, centers.T @ (labels - labels.mean()))
    return mean, weights, float(labels.mean())


def predict(model, inputs, scale):
    mean, weights, intercept = model
    return np.clip(((inputs - mean) @ weights + intercept) / scale, 0, 1)


def fit(records, language):
    low, cloud, truth = [], [], []
    for record in records:
        edge, preview, target, _ = feature_rows(record, language)
        low.append(edge)
        cloud.append(preview)
        truth.append(target)
    values = np.concatenate(truth)
    scale = max(1e-6, float(np.quantile(values, 0.9)))
    return ridge(np.concatenate(low), values), ridge(np.concatenate(cloud), values), scale


def feature_rows(record, language):
    observation, features, sizes = record
    low, _, high = features
    pixels = observation.pixel_motion[:, None]
    cost = sizes[0, :, None] / 720
    states = low @ language.T
    edge = np.column_stack((observation.low, pixels, cost))
    cloud = np.column_stack((low, states, cost))
    label = (0.72 * (1 - np.einsum("ij,ij->i", low, high))
             + 0.28 * np.linalg.norm((low - high) @ language.T, axis=1))
    return edge, cloud, np.maximum(label, 0), states.argmax(axis=1)


def known_history(record, models, vocabulary):
    observation, frames, sizes = record
    low, medium, high = frames
    edge, cloud, target, categories = feature_rows(record, vocabulary)
    change = np.zeros(len(observation.times))
    cosine = np.einsum("ij,ij->i", observation.low[:-1], observation.low[1:])
    change[1:] = np.clip(2 * np.maximum(1 - cosine, observation.pixel_motion[1:]), 0, 1)
    edge_model, cloud_model, scale = models
    concepts = np.sort(medium @ vocabulary.T, axis=1)
    medium_confidence = concepts[:, -1] - concepts[:, -2]
    known = History(sizes, observation.low @ observation.low.T, low @ low.T,
                    np.stack((low @ medium.T, low @ high.T)), high @ high.T, change,
                    predict(edge_model, edge, scale), predict(cloud_model, cloud, scale),
                    np.clip(target / scale, 0, 1), categories, medium_confidence)
    return known, target / scale


def qa_similarity(asset, frames, network):
    if asset["dataset"] == "herbench":
        task, parser = "Temporal Shot Ordering", parse
    else:
        task, parser = "Sequential Action Integration", parse_actions
    problems = {}
    view_count, count, dim = frames.shape
    for question in asset["questions"]:
        if question["task"] != task or question["answer_index"] is None:
            continue
        parsed = parse_actions(question, mixed_options=True) if asset["dataset"] == "ovbench" else parser(question)
        if parsed is not None:
            descriptions, answers, none = parsed
            words = network.text(descriptions)
            score = (words @ frames.reshape(-1, dim).T).reshape(len(words), view_count, count)
            problems[question["id"]] = (score, answers, none)
    return problems


def score(asset, problems, receipt, times, setting, reader=choose):
    questions = []
    for question in asset["questions"]:
        window_start = question.get("window_start", 0)
        selected = latest_versions(receipt, times, setting.stride, question["query"], window_start=window_start)
        unrequested = latest_versions(receipt, times, setting.stride, question["query"], include_needs=False,
                                      window_start=window_start)
        labels = question["evidence"]
        keep = [float(times[i]) for i, _ in selected]
        refined = [float(times[i]) for i, q in selected if q >= 1]
        natural = [float(times[i]) for i, q in unrequested if q >= 1]
        prediction = None
        if question["id"] in problems:
            sim, alternatives, none = problems[question["id"]]
            capture = np.asarray([i for i, _ in selected], dtype=int)
            fidelity = np.asarray([q for _, q in selected], dtype=int)
            prediction = reader(sim[:, fidelity, capture], alternatives, none, 0.08)
        questions.append({"id": question["id"], "targets": len(labels),
                          "hits": span_matching(labels, keep, setting.stride / 2),
                          "refined": span_matching(labels, refined, setting.stride / 2),
                          "refined_without_needs": span_matching(labels, natural, setting.stride / 2),
                          "has_reader": question["id"] in problems, "prediction": prediction,
                          "answer": question["answer_index"] if question["id"] in problems else None})
    return {"uplink": receipt.uplink, "downlink": receipt.downlink, "up_messages": receipt.up_messages,
            "down_messages": receipt.down_messages, "needs": receipt.sent_needs,
            "matched": receipt.matched_needs,
            "fidelity_transfers": [sum(a.fidelity == q for a in receipt.arrivals) for q in range(3)],
            "questions": questions}


def load_row(item):
    path, obs_path = item["encoded"], item["source"]
    with np.load(path, allow_pickle=False) as data:
        observation = Observations.load(obs_path)
        if not np.array_equal(observation.times, data["times"]):
            raise ValueError(f"Fidelity cache does not match capture times: {path.name}")
        return observation, data["features"], data["sizes"]


def main():
    parser = argparse.ArgumentParser(description="Compare a causal progressive edge–cloud memory exchange.")
    parser.add_argument("replays", type=Path, nargs="+")
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path(__file__).parent / "cache/progressive_features")
    parser.add_argument("--split", choices=("discovery", "holdout"), required=True)
    parser.add_argument("--dataset", choices=("herbench", "meminstream"))
    parser.add_argument("--setting", type=int, nargs=3, action="append", metavar=("CACHE", "BPS", "DELAY"))
    args = parser.parse_args()
    manifest = {}
    for file in args.manifest:
        for row in json.loads(file.read_text(encoding="utf-8")):
            manifest[(row["dataset"], row["video"])] = row
    rows = {}
    for file in args.replays:
        data = json.loads(file.read_text(encoding="utf-8"))
        for row in data["videos"]:
            identity = (row["dataset"], row["video"])
            if identity in manifest:
                source = Path(row["source_features"])
                rows.setdefault(identity, {"row": row, "source": source, "stride": data["stride"],
                                           "encoded": cache_file(args.cache, source, args.weights)})
    discovery = [v for v in rows.values() if v["row"]["split"] == "discovery"]
    if not discovery:
        parser.error("Replay paths must include discovery video for the question-free quality model")
    network = Clip(args.weights, 2)
    vocabulary = network.text(CONCEPTS)
    models = fit((load_row(v) for v in discovery), vocabulary)
    regimes = args.setting or list(product((12, 30), (450, 850, 1400), (0, 4)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output = {"training_sources": [v["row"]["video"] for v in discovery], "results": []}
    for identity, item in rows.items():
        row = item["row"]
        if row["split"] != args.split or (args.dataset and row["dataset"] != args.dataset):
            continue
        asset = manifest[identity]
        record = load_row(item)
        known, target = known_history(record, models, vocabulary)
        observation, frames, _ = record
        problems = qa_similarity(asset, frames, network)
        output["results"].append({"dataset": row["dataset"], "source": row["video"], "split": row["split"],
                                  "quality_rmse": {"edge": float(np.sqrt(np.mean((known.edge_gap-target)**2))),
                                                   "cloud": float(np.sqrt(np.mean((known.cloud_gap-target)**2)))},
                                  "settings": {}})
        for cache, rate, delay in regimes:
            setting = Setting(item["stride"], cache, rate, delay)
            scores = {}
            for policy in POLICIES:
                result = replay(known, setting, policy)
                scores[policy.name] = score(asset, problems, result, observation.times, setting)
            output["results"][-1]["settings"][f"{cache}/{rate}/{delay}"] = scores
        temporary = args.output.with_suffix(".part")
        temporary.write_text(json.dumps(output, separators=(",", ":")), encoding="utf-8")
        temporary.replace(args.output)
        print(row["dataset"], row["split"], Path(row["video"]).name, len(problems), flush=True)


if __name__ == "__main__":
    main()
