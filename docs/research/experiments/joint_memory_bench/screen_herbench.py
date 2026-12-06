import argparse
from collections import defaultdict
import json
from pathlib import Path

import pyarrow.parquet as pq


def timestamp(value):
    components = value.strip().split(":")
    if len(components) == 2:
        minutes, seconds = components
        return 60 * int(minutes) + float(seconds)
    if len(components) == 3:
        first, second, third = components
        if len(third) == 3 and third.isdigit():
            return 60 * int(first) + int(second) + int(third) / 1000
        return 3600 * int(first) + 60 * int(second) + float(third)
    raise ValueError(f"Unsupported timestamp: {value}")


def intervals(metadata, duration):
    labels = metadata.get("required_timestamps", metadata.get("timestamps"))
    if labels == "All" or not labels:
        return ()
    if isinstance(labels, str):
        labels = [labels]
    dates = set()
    for text in labels:
        if not isinstance(text, str):
            continue
        values = text.split("-")
        if len(values) not in {1, 2}:
            continue
        try:
            start = timestamp(values[0])
            end = timestamp(values[-1])
        except ValueError:
            continue
        if 0 <= start <= end <= duration + 1:
            dates.add((start, end))
    return tuple(sorted(dates))


def summarize(rows):
    instances = []
    for row in rows:
        query = float(row["duration"])
        ranges = intervals(json.loads(row["metadata_json"]), query)
        if ranges:
            instances.append((query, ranges))
    report = {"questions": len(rows), "videos": len({row["video_id"] for row in rows}),
              "timestamped_questions": len(instances),
              "three_or_more_intervals": sum(len(ranges) >= 3 for _, ranges in instances)}
    for window in (30, 120):
        counts = defaultdict(int)
        for query, ranges in instances:
            cutoff = query + 5 - window
            first_end = min(end for _, end in ranges)
            last_end = max(end for _, end in ranges)
            last_start = max(start for start, _ in ranges)
            counts["all_expired"] += last_end < cutoff
            counts["some_expired"] += first_end < cutoff <= last_end
            counts["early_feedback_opportunity"] += first_end < cutoff <= last_end and first_end + 5 <= last_start
        report[str(window)] = dict(counts)
    return report


def main():
    parser = argparse.ArgumentParser(description="Audit HERBench timestamp opportunity with a query at video end.")
    parser.add_argument("annotations", type=Path)
    args = parser.parse_args()
    rows = pq.read_table(args.annotations).to_pylist()
    groups = {"all": rows}
    for field in ("task_type", "source_dataset"):
        for name in sorted({row[field] for row in rows}):
            groups[f"{field}/{name}"] = [row for row in rows if row[field] == name]
    print(json.dumps({name: summarize(items) for name, items in groups.items()}, indent=2))


if __name__ == "__main__":
    main()
