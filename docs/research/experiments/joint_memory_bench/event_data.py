import argparse
import json
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from .screen_herbench import intervals


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def herbench(cache):
    sample = cache / "herbench_sample"
    sources_file = sample / "event_sources.json"
    sources = load(sources_file) if sources_file.exists() else [load(sample / "source.json")]
    rows = pq.read_table(cache / "herbench_lite_v2.parquet").to_pylist()
    grouped = defaultdict(list)
    for row in rows:
        duration = float(row["duration"])
        ranges = intervals(json.loads(row["metadata_json"]), duration)
        if ranges:
            grouped[row["video_path"].removeprefix("videos/")].append({
                "id": row["question_id"], "question": row["question"], "choices": row["choices"],
                "answer_index": row["answer_index"], "query": duration, "evidence": ranges,
                "task": row["task_type"],
            })
    for index, source in enumerate(sources):
        filename = sample / source["local_video"]
        if filename.is_file() and grouped[source["source"]]:
            yield {"dataset": "herbench", "video": source["source"],
                   "split": source.get("split", "discovery" if index == 0 else "holdout"),
                   "path": str(filename.resolve()), "questions": grouped[source["source"]]}


def meminstream(cache, annotations, samples=()):
    lookup = {row["source_id"]: row for row in load(annotations)}
    grouped = {}
    folders = [(path, "holdout") for path in samples] if samples else [
        (cache / "discovery", "discovery"), (cache / "holdout", "holdout"),
        (cache / "long_real", "holdout"), (cache / "long_real_20", "holdout"),
    ]
    for here, split in folders:
        manifest = here / "manifest.json"
        if not manifest.is_file():
            continue
        for item in load(manifest):
            source = item["source_id"]
            question = lookup.get(source)
            filename = here / item["local_video"]
            if not filename.is_file():
                continue
            plan = grouped.setdefault(item["video"], {
                "dataset": "meminstream", "video": item["video"],
                "split": split,
                "path": str(filename.resolve()), "questions": [],
            })
            plan["questions"].append({
                "id": source, "query": item["query"], "evidence": item["intervals"], "task": item["task"],
                "question": question["question"] if question else None,
                "choices": question["options"] if question else [],
                "answer_index": question["correct_index"] if question else None,
            })
    return list(grouped.values())


def main():
    parser = argparse.ArgumentParser(description="Match locally verified videos to released event annotations.")
    parser.add_argument("output", type=Path)
    parser.add_argument("--bench-cache", type=Path, default=Path(__file__).parent / "cache")
    parser.add_argument("--pilot-cache", type=Path,
                        default=Path(__file__).parent.parent / "joint_memory_pilot" / "cache")
    parser.add_argument("--mem-annotations", type=Path,
                        default=Path(__file__).parent.parent / "hbf_pilot" / "cache" / "annotations.json")
    parser.add_argument("--mem-sample", action="append", type=Path, default=[],
                        help="Read this MemInStream folder as holdout instead of the default pilot folders")
    args = parser.parse_args()
    assets = [*herbench(args.bench_cache), *meminstream(args.pilot_cache, args.mem_annotations, args.mem_sample)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(assets, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Prepared {len(assets)} videos with {sum(len(row['questions']) for row in assets)} annotated questions")


if __name__ == "__main__":
    main()
