import argparse
from collections import Counter, defaultdict
import io
from itertools import islice
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image
import torch
from transformers import CLIPModel, CLIPProcessor

from .event_vision import Observations


DESCRIPTION = re.compile(r"^ *([0-9]+)\.\s+(.+?)(?=^ *[0-9]+\.\s+|^ *Select\b|\Z)", re.M | re.S)
ORDER = re.compile(r"\d+(?:\s*(?:->|→)\s*\d+)+")


def parse(question):
    matches = DESCRIPTION.findall(question["question"])
    texts = {int(number): " ".join(text.split()) for number, text in matches}
    if not texts or sorted(texts) != list(range(1, len(texts) + 1)):
        return None
    options = {}
    null = []
    for i, choice in enumerate(question["choices"]):
        expression = re.sub(r"^[A-E][.)]\s+", "", choice.strip())
        if ORDER.fullmatch(expression):
            order = tuple(int(n) for n in re.findall(r"\d+", expression))
            if sorted(order) == sorted(texts):
                options[i] = order
        elif "do not accurately reflect" in expression.lower():
            null.append(i)
    if len(null) > 1 or len(options) + len(null) != len(question["choices"]):
        return None
    return [texts[n] for n in sorted(texts)], options, null[0] if null else None


def parse_actions(question, *, mixed_options=False):
    lists = [re.split(r"\s*(?:->|→)\s*", re.sub(r"^[A-E][.)]\s*", "", text).strip())
             for text in question["choices"]]
    if not lists or len(lists[0]) < 2:
        return None
    if mixed_options:
        if any(len(parts) < 2 or not all(parts) for parts in lists):
            return None
        actions = [" ".join(part.split()).casefold() for parts in lists for part in parts]
        texts = list(dict.fromkeys(actions))
        vocabulary = {text: i for i, text in enumerate(texts, 1)}
        orders = {i: tuple(vocabulary[" ".join(p.split()).casefold()] for p in parts)
                  for i, parts in enumerate(lists)}
        return texts, orders, None
    vocabulary = {part.casefold(): i for i, part in enumerate(lists[0], 1)}
    if len(vocabulary) != len(lists[0]):
        return None
    if any(len(parts) != len(vocabulary) or {p.casefold() for p in parts} != set(vocabulary)
           for parts in lists):
        return None
    orders = {i: tuple(vocabulary[p.casefold()] for p in parts) for i, parts in enumerate(lists)}
    return lists[0], orders, None


def alignment(similarity, order):
    """Maximum matching score along strictly increasing frame positions."""
    if similarity.shape[1] < len(order):
        return float("-inf")
    running = similarity[order[0] - 1]
    for n in order[1:]:
        before = np.concatenate(([-np.inf], np.maximum.accumulate(running[:-1])))
        running = before + similarity[n - 1]
    return float(running.max())


def choose(similarity, orders, null, threshold):
    if similarity.shape[1] < min((len(order) for order in orders.values()), default=len(similarity)):
        return None
    if null is not None and int((similarity.max(axis=1) < threshold).sum()) >= 2:
        return null
    return choose_order(similarity, orders)


def choose_specific(similarity, orders, null, threshold):
    if similarity.shape[1] < min((len(order) for order in orders.values()), default=len(similarity)):
        return None
    if null is not None and int((similarity.max(axis=1) < threshold).sum()) >= 2:
        return null
    # Remove a capture's shared affinity to all the competing descriptions.
    distinctive = similarity - similarity.mean(axis=0, keepdims=True)
    return choose_order(distinctive, orders)


def choose_order(similarity, orders):
    if not orders:
        return None
    if len({len(order) for order in orders.values()}) == 1:
        return max(orders, key=lambda i: alignment(similarity, orders[i]))
    return max(orders, key=lambda i: alignment(similarity, orders[i]) / len(orders[i]))


class Clip:
    def __init__(self, weights, threads):
        torch.set_num_threads(threads)
        self.model = CLIPModel.from_pretrained(weights, local_files_only=True).eval()
        self.processor = CLIPProcessor.from_pretrained(weights, local_files_only=True)

    @torch.inference_mode()
    def images(self, jpeg):
        features = []
        source = iter(jpeg)
        while batch := list(islice(source, 12)):
            images = [Image.open(io.BytesIO(encoded)).convert("RGB") for encoded in batch]
            pixels = self.processor(images=images, return_tensors="pt")["pixel_values"]
            values = self.model.get_image_features(pixel_values=pixels)
            features.append(torch.nn.functional.normalize(values, dim=-1).numpy())
        return np.concatenate(features)

    @torch.inference_mode()
    def text(self, descriptions):
        inputs = self.processor(text=descriptions, return_tensors="pt", padding=True, truncation=True,
                                max_length=self.model.config.text_config.max_position_embeddings)
        values = self.model.get_text_features(**inputs)
        return torch.nn.functional.normalize(values, dim=-1).numpy()


def selected_frames(question, times, stride, modes):
    query = question["query"]
    prequery = times <= query
    result = {"full-prefix": np.flatnonzero(prequery),
              "recent-30s": np.flatnonzero(prequery & (times >= query - 30))}
    membership = np.zeros(times.shape, dtype=bool)
    for a, b in question["evidence"]:
        slack = stride / 2 if a == b else 0
        membership |= (times >= a - slack) & (times <= b + slack)
    result["annotated-windows"] = np.flatnonzero(prequery & membership)
    for name, record in modes.items():
        result[name] = [capture for capture, arrival in record["arrivals"]
                        if arrival * stride <= query and prequery[capture]]
    return result


def main():
    parser = argparse.ArgumentParser(description="Read temporal ordering answers from retained video frames.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("replays", type=Path, nargs="+")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--threshold", type=float, help="Reuse a threshold calibrated on discovery data")
    parser.add_argument("--action-only", action="store_true",
                        help="Read MemInStream options that encode permutations of the same actions")
    args = parser.parse_args()
    if args.action_only and args.threshold is not None:
        parser.error("Action permutations have no rejection option")
    dataset = "meminstream" if args.action_only else "herbench"
    task = "Sequential Action Integration" if args.action_only else "Temporal Shot Ordering"
    index = {asset["video"]: asset for asset in json.loads(args.manifest.read_text(encoding="utf-8"))
             if asset["dataset"] == dataset}
    network = Clip(args.weights, args.threads)
    thresholds = np.arange(0.08, 0.301, 0.01) if args.threshold is None else np.array([args.threshold])
    threshold = 0 if args.action_only or args.threshold is not None else None
    records = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for replay_file in args.replays:
        data = json.loads(replay_file.read_text(encoding="utf-8"))
        stride = data["stride"]
        for v in data["videos"]:
            if v["dataset"] != dataset or v["video"] not in index:
                continue
            asset = index[v["video"]]
            questions = []
            for q in asset["questions"]:
                if q["task"] != task:
                    continue
                instruction = parse_actions(q) if args.action_only else parse(q)
                if instruction is not None and q["answer_index"] is not None:
                    questions.append((q, instruction))
            if not questions:
                continue
            observed = Observations.load(Path(v["source_features"]))
            images = network.images(observed.wire_images)
            configs = {(row["cache_seconds"], row["rate"], row["requested_delay_seconds"]): row["modes"]
                       for row in v["settings"]}
            for q, (descriptions, permutations, null) in questions:
                similarity = network.text(descriptions) @ images.T
                chosen = {"id": q["id"], "split": v["split"], "video": v["video"],
                          "truth": int(q["answer_index"]), "settings": {}}
                for values, modes in configs.items():
                    ids = selected_frames(q, observed.times, stride, modes)
                    predictions = {name: [choose(similarity[:, selected], permutations, null, margin)
                                          for margin in thresholds] for name, selected in ids.items()}
                    chosen["settings"]["/".join(map(str, values))] = predictions
                records.append(chosen)
            print(v["split"], Path(v["video"]).name, len(questions), flush=True)
            args.output.write_text(json.dumps({"thresholds": thresholds.tolist(), "questions": records},
                                            indent=2), encoding="utf-8")
        discovery = [q for q in records if q["split"] == "discovery"]
        if discovery and threshold is None:
            threshold = max(range(len(thresholds)), key=lambda i: (
                sum(next(iter(q["settings"].values()))["full-prefix"][i] == q["truth"] for q in discovery), -i
            ))
    if threshold is None:
        raise ValueError("Provide at least one discovery replay to set the rejection threshold")
    pooled = defaultdict(Counter)
    for q in records:
        for setting, modes in q["settings"].items():
            for label, values in modes.items():
                tally = pooled[q["split"], setting, label]
                tally["questions"] += 1
                tally["right"] += values[threshold] == q["truth"]
                tally["abstained"] += values[threshold] is None
    payload = {"dataset": dataset, "threshold": None if args.action_only else float(thresholds[threshold]),
               "questions": records,
               "summary": [{"split": subset, "setting": setting, "mode": mode, **counts}
                           for (subset, setting, mode), counts in pooled.items()]}
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
