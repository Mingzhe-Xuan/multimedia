import argparse
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

from docs.research.experiments.hbf_pilot.audit import Case, load_cases


CACHE_WINDOWS = (15, 30, 60, 120)
DELAYS = (0, 2, 5, 10, 30)


@dataclass(frozen=True)
class EvidenceTiming:
    query: float
    first_end: float
    last_end: float
    later_start: float | None

    @classmethod
    def from_case(cls, case: Case):
        first = min(case.intervals, key=lambda interval: (interval[1], interval[0]))
        last = max(case.intervals)
        # Require a distinct, non-overlapping pair for a prospective feedback window.
        later_start = None
        if first[0] < last[0] and first[1] <= last[0]:
            later_start = last[0]
        return cls(
            query=case.query,
            first_end=first[1],
            last_end=max(end for _, end in case.intervals),
            later_start=later_start,
        )

    def expired_intervals(self, window: int, pull_delay: int):
        cutoff = self.query + pull_delay - window
        return self.first_end < cutoff, self.last_end < cutoff

    def feedback_can_precede_later_evidence(self, feedback_delay: int):
        return self.later_start is not None and self.first_end + feedback_delay <= self.later_start


def partition_for(video: str):
    bucket = int.from_bytes(sha256(video.encode("utf-8")).digest()[:4], "big") % 5
    return "holdout" if bucket == 0 else "discovery"


def summarize(cases: list[Case]):
    timings = [EvidenceTiming.from_case(case) for case in cases]
    grid = []
    for window in CACHE_WINDOWS:
        for delay in DELAYS:
            all_expired = 0
            partly_expired = 0
            split_with_feedback_opportunity = 0
            for timing in timings:
                first_expired, last_expired = timing.expired_intervals(window, delay)
                all_expired += last_expired
                if first_expired and not last_expired:
                    partly_expired += 1
                    split_with_feedback_opportunity += timing.feedback_can_precede_later_evidence(delay)
            grid.append({
                "cache_seconds": window,
                "delay_seconds": delay,
                "all_intervals_expired": all_expired,
                "some_but_not_all_intervals_expired": partly_expired,
                "partly_expired_with_prospective_feedback_window": split_with_feedback_opportunity,
            })
    return {
        "questions": len(cases),
        "unique_videos": len({case.video for case in cases}),
        "questions_with_disjoint_first_last": sum(timing.later_start is not None for timing in timings),
        "feedback_before_later_evidence": {
            delay: sum(timing.feedback_can_precede_later_evidence(delay) for timing in timings)
            for delay in DELAYS
        },
        "grid": grid,
    }


def screen(cases: list[Case], partition: str):
    grouped = defaultdict(list)
    video_counts = defaultdict(set)
    for case in cases:
        case_partition = partition_for(case.video)
        video_counts[case_partition].add(case.video)
        if case_partition != partition:
            continue
        source = case.source or "Unknown"
        grouped["all"].append(case)
        grouped[f"task/{case.task}"].append(case)
        grouped[f"source/{source}"].append(case)
        grouped[f"source-task/{source}/{case.task}"].append(case)

    return {
        "partition": partition,
        "video_counts_by_partition": {
            name: len(videos) for name, videos in sorted(video_counts.items())
        },
        "groups": {name: summarize(group) for name, group in sorted(grouped.items())},
    }


def main():
    parser = argparse.ArgumentParser(description="Screen cache and feedback timing in MemInStream.")
    parser.add_argument("annotations", type=Path)
    parser.add_argument("--partition", choices=("discovery", "holdout"), default="discovery")
    args = parser.parse_args()
    print(json.dumps(screen(load_cases(args.annotations), args.partition), indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
