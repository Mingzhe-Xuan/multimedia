import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import shutil
from zipfile import ZipFile

import requests

from docs.research.experiments.hbf_pilot.audit import load_cases
from docs.research.experiments.hbf_pilot.fetch_sample import RemoteZip
from docs.research.experiments.joint_memory_screen.screen import EvidenceTiming, partition_for


CATEGORIES = {
    "repeat": {"Counting", "Occurrence Verification"},
    "transition": {"State Transition Tracking", "Cross-Time Comparison", "Correction / Revision Memory"},
}


def group(case):
    timing = EvidenceTiming.from_case(case)
    for label, tasks in CATEGORIES.items():
        if case.task in tasks:
            window = 30 if label == "repeat" else 120
            first, last = timing.expired_intervals(window, 5)
            if first and not last and timing.feedback_can_precede_later_evidence(5):
                return label
    if case.task == "Attribute Recall" and timing.expired_intervals(30, 5)[1]:
        return "attribute"
    return None


def select(cases, archive, excluded, max_megabytes, partition, per_group, case_ids=()):
    remaining = {label: per_group for label in (*CATEGORIES, "attribute")}
    ordered = sorted(cases, key=lambda c: sha256(c.source_id.encode()).digest())
    for case in ordered:
        if case_ids:
            if case.source_id.casefold() not in case_ids:
                continue
            label = "specified"
        else:
            if case.video in excluded or case.query > 360 or partition_for(case.video) != partition:
                continue
            label = group(case)
            if not remaining.get(label, 0):
                continue
        try:
            member = archive.getinfo(case.video.removeprefix("./"))
        except KeyError:
            continue
        if member.file_size > max_megabytes * 1024 ** 2:
            continue
        if not case_ids:
            remaining[label] -= 1
            excluded.add(case.video)
        yield case, member, label


def main():
    parser = argparse.ArgumentParser(description="Download bounded samples for chronological video replay.")
    parser.add_argument("annotations", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("archives", nargs="+")
    parser.add_argument("--partition", choices=("discovery", "holdout"), default="discovery")
    parser.add_argument("--per-group", type=int, default=2)
    parser.add_argument("--max-megabytes", type=int, default=16)
    parser.add_argument("--case-id", action="append", default=[],
                        help="Acquire this exact annotation independently of automatic sampling")
    args = parser.parse_args()
    if min(args.per_group, args.max_megabytes) < 1:
        parser.error("per-group and max-megabytes must be positive")
    cases = load_cases(args.annotations)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "manifest.json"
    rows = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else []
    case_ids = {case_id.casefold() for case_id in args.case_id}
    pending = case_ids - {row["source_id"].casefold() for row in rows}
    excluded = {row["video"] for row in rows}
    checked_files = {row["local_video"] for row in rows}
    parent = args.annotations.parent
    if not case_ids:
        for sample in (parent / "sample" / "manifest.json", parent / "egocentric" / "manifest.json"):
            if sample.is_file():
                excluded.update(row["video"] for row in json.loads(sample.read_text(encoding="utf-8")))
    with requests.Session() as session:
        for url in args.archives:
            if case_ids and not pending:
                break
            with RemoteZip(session, url) as remote, ZipFile(remote) as archive:
                for case, member, label in select(
                    cases, archive, excluded, args.max_megabytes, args.partition, args.per_group, pending.copy()
                ):
                    target = args.output / Path(member.filename).name
                    if (target.name not in checked_files or not target.is_file()
                            or target.stat().st_size != member.file_size):
                        partial = target.with_suffix(".part")
                        remote.prefetch_member(member, archive.start_dir)
                        with archive.open(member) as source, partial.open("wb") as output:
                            shutil.copyfileobj(source, output)
                        partial.replace(target)
                        checked_files.add(target.name)
                    rows.append({**asdict(case), "group": label, "local_video": target.name, "archive": url})
                    manifest.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
                    pending.discard(case.source_id.casefold())
                    print(f"{args.partition}: {label} {case.source_id} ({member.file_size} bytes)", flush=True)
    if pending:
        parser.error(f"Requested cases not acquired: {', '.join(sorted(pending))}")


if __name__ == "__main__":
    main()
