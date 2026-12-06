import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
from statistics import median


WINDOWS = (15, 30, 60)
PILOT_TASKS = {
    "Action / Event Recall",
    "Attribute Recall",
    "Entity / Object Recall",
    "Latest-State Retrieval",
    "Spatial / Location Recall",
    "State Transition Tracking",
}


@dataclass(frozen=True)
class Case:
    source_id: str
    video: str
    task: str
    query: float
    intervals: tuple[tuple[float, float], ...]
    source: str | None = None

    @property
    def latest_evidence_gap(self):
        return self.query - max(end for _, end in self.intervals)


def timestamp(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"Invalid timestamp: {value!r}")
    return float(value)


def load_cases(path):
    rows = json.loads(path.read_bytes())
    if not isinstance(rows, list):
        raise ValueError("Expected a list of annotation records")
    cases = []
    for row in rows:
        query = timestamp(row["query_time"])
        intervals = tuple(
            (timestamp(start), timestamp(end)) for start, end in row["evidence"]
        )
        if not intervals or any(start > end or end > query for start, end in intervals):
            raise ValueError(f"Invalid evidence intervals for {row['source_id']}")
        cases.append(Case(
            row["source_id"], row["video_path"], row["level2"], query, intervals, row.get("source_video_dataset")
        ))
    return cases


def summarize(cases, windows=WINDOWS):
    by_window = {}
    for window in windows:
        by_window[window] = {
            "any_annotated_part_expired": sum(
                c.query - min(start for start, _ in c.intervals) > window for c in cases
            ),
            "any_whole_interval_expired": sum(
                c.query - min(end for _, end in c.intervals) > window for c in cases
            ),
            "all_intervals_expired": sum(c.latest_evidence_gap > window for c in cases),
        }
    return {
        "questions": len(cases),
        "videos": len({case.video for case in cases}),
        "median_latest_evidence_gap_s": median(c.latest_evidence_gap for c in cases) if cases else None,
        "windows_s": by_window,
    }


def main():
    parser = argparse.ArgumentParser(description="Audit query and evidence timestamps in MemInStream.")
    parser.add_argument("annotations", type=Path)
    args = parser.parse_args()
    cases = load_cases(args.annotations)
    singles = [c for c in cases if len(c.intervals) == 1]
    pilot_cases = [c for c in singles if c.task in PILOT_TASKS]
    result = {
        "all_questions": summarize(cases),
        "single_interval": summarize(singles),
        "single_interval_pilot_tasks": summarize(pilot_cases),
        "s_ember_source": summarize([c for c in cases if c.source == "S-EMBER"]),
        "s_ember_single_interval_pilot_tasks": summarize([c for c in pilot_cases if c.source == "S-EMBER"]),
        "pilot_tasks_by_type": dict(sorted(Counter(c.task for c in pilot_cases).items())),
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
