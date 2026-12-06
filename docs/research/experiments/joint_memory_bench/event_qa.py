import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import re
from time import perf_counter

import av
import torch
from PIL import Image

from ..joint_memory_pilot.run_video import Model


CHOICE_PREFIX = re.compile(r"^[A-E][.)]\s*")


def evenly(values, count):
    if count >= len(values):
        return list(values)
    return [values[min(len(values) - 1, (2 * i + 1) * len(values) // (2 * count))]
            for i in range(count)]


class Reader:
    def __init__(self, weights, threads):
        torch.set_num_threads(threads)
        network = Model(weights)
        self.processor = network.processor
        self.model = network.model
        self.labels = []
        for symbol in "ABCDE":
            tokens = self.processor.tokenizer.encode(symbol, add_special_tokens=False)
            if len(tokens) != 1:
                raise ValueError(f"Answer symbol is not a single token: {symbol}")
            self.labels.append(tokens[0])

    @torch.inference_mode()
    def predict(self, question, timed):
        labels = "ABCDE"[:len(question["choices"])]
        answers = [f"{label}. {CHOICE_PREFIX.sub('', option)}"
                   for label, option in zip(labels, question["choices"], strict=True)]
        content = []
        for time, _ in timed:
            content.extend([{"type": "text", "text": f"Video time {time:.1f} seconds:"}, {"type": "image"}])
        text = question["question"] + "\n" + "\n".join(answers) + "\nAnswer only with the option letter."
        content.append({"type": "text", "text": text})
        prompt = self.processor.apply_chat_template([{"role": "user", "content": content}],
                                                    add_generation_prompt=True)
        if timed:
            inputs = self.processor(text=prompt, images=[image for _, image in timed], return_tensors="pt")
        else:
            inputs = self.processor(text=prompt, return_tensors="pt")
        scores = self.model(**inputs, logits_to_keep=1, use_cache=False).logits[0, -1, self.labels[:len(labels)]]
        return int(scores.argmax().item()), scores.tolist()


class VideoFrames:
    def __init__(self, file):
        self.container = av.open(str(file))
        self.video = self.container.streams.video[0]
        self.time_base = float(self.video.time_base)
        self.origin = (self.video.start_time or 0) * self.time_base

    def close(self):
        self.container.close()
        self.at.cache_clear()

    @lru_cache(maxsize=48)
    def at(self, target, limit):
        self.container.seek(int((target + self.origin) / self.time_base), stream=self.video,
                            backward=True, any_frame=False)
        before = None
        for raw in self.container.decode(self.video):
            if raw.pts is None:
                continue
            moment = raw.time - self.origin
            if moment > limit:
                break
            if moment < -0.01:
                continue
            before = moment, raw
            if moment >= target:
                break
        if before is None:
            raise ValueError(f"No frame before {limit:.3f} near {target:.3f}")
        moment, raw = before
        image = raw.to_image()
        image.thumbnail((416, 416), Image.Resampling.BILINEAR)
        return moment, image


def contexts(question, count, recent_window):
    query = question["query"]
    anchors = sorted((start + end) / 2 for start, end in question["evidence"] if start <= end <= query)
    count = min(count, len(anchors))
    if count < 1:
        raise ValueError("Question needs at least one evidence time")
    boundary = max(0, query - recent_window)
    return {
        "text-only": [],
        "annotated-midpoints": evenly(anchors, count),
        "uniform-prefix": [query * (i + 0.5) / count for i in range(count)],
        "recent": [boundary + (query - boundary) * (i + 0.5) / count for i in range(count)],
    }


def main():
    parser = argparse.ArgumentParser(description="Compare a fixed QA reader on annotated and recent video views.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--videos-per-dataset", type=int, default=3)
    parser.add_argument("--questions-per-video", type=int, default=2)
    parser.add_argument("--images", type=int, default=6)
    parser.add_argument("--recent-window", type=float, default=30)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    if min(args.videos_per_dataset, args.questions_per_video, args.images, args.recent_window, args.threads) < 1:
        parser.error("Sampling and threads must be positive")
    reader = Reader(args.weights, args.threads)
    assets = json.loads(args.manifest.read_text(encoding="utf-8"))
    cases = {"weights": args.weights.name, "recent_window": args.recent_window,
             "images": args.images, "videos": []}
    included = Counter()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for asset in assets:
        dataset = asset["dataset"]
        if included[dataset] >= args.videos_per_dataset:
            continue
        questions = [q for q in asset["questions"] if len(q["evidence"]) >= 2
                     and q["question"] and 2 <= len(q["choices"]) <= 5 and q["answer_index"] is not None]
        if not questions:
            continue
        selected = sorted(questions, key=lambda q: sha256(q["id"].encode()).digest())[:args.questions_per_video]
        video = VideoFrames(asset["path"])
        try:
            evaluations = []
            for q in selected:
                result = {}
                for mode, times in contexts(q, args.images, args.recent_window).items():
                    started = perf_counter()
                    shots = [video.at(target, q["query"]) for target in times]
                    prediction, scores = reader.predict(q, shots)
                    result[mode] = {"selected_times": [t for t, _ in shots], "prediction": prediction,
                                    "correct": prediction == int(q["answer_index"]), "scores": scores,
                                    "seconds": perf_counter() - started}
                evaluations.append({"id": q["id"], "task": q["task"], "modes": result})
        finally:
            video.close()
        cases["videos"].append({"dataset": dataset, "video": asset["video"], "split": asset["split"],
                                "questions": evaluations})
        included[dataset] += 1
        part = args.output.with_suffix(".part")
        part.write_text(json.dumps(cases, indent=2), encoding="utf-8")
        part.replace(args.output)
        print(dataset, "QA diagnostics", len(evaluations), asset["split"], flush=True)


if __name__ == "__main__":
    main()
