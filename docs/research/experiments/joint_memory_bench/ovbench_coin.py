import argparse
from collections import defaultdict
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
import shutil
from zipfile import ZipFile

import requests

from docs.research.experiments.hbf_pilot.fetch_sample import RemoteZip


ARCHIVE = "https://hf-mirror.com/datasets/MCG-NJU/OVBench/resolve/4d9ddfa/COIN.zip?download=true"
WINDOW = re.compile(r"in sequence in the last (\d+) seconds\?", re.I)
PREFIX = re.compile(r"^[A-E][.)]\s*")


def choice_actions(choice):
    return tuple(" ".join(part.split()).casefold() for part in re.split(r"\s*(?:->|→)\s*", PREFIX.sub("", choice)))


def grounded_questions(ovbench, coin):
    for row in ovbench:
        video = Path(row["video_id"]).stem
        if not row["video_id"].startswith("COIN/") or video not in coin:
            continue
        for question in row["questions"]:
            match = WINDOW.search(question["question"])
            if question["answer_type"] != "Past Memory" or not match:
                continue
            lookback = int(match[1])
            query = float(question["middle_frame_timestamp"])
            first, last = row["clip"]
            if not first <= query <= last:
                continue
            start = max(first, query - lookback)
            options = [choice_actions(text) for text in question["options"]]
            if len(options) != 4 or question["answer"] not in tuple("ABCD"):
                continue
            if len(set(options)) != 4 or any(len(sequence) < 2 or not all(sequence) for sequence in options):
                continue
            correct = "ABCD".index(question["answer"])
            segments = []
            for annotation in sorted(coin[video]["annotation"], key=lambda item: item["segment"]):
                left, right = annotation["segment"]
                a, b = max(start, left), min(query, right)
                if a < b:
                    action = " ".join(annotation["label"].split()).casefold()
                    segments.append((action, a - first, b - first))
            if tuple(action for action, _, _ in segments) != options[correct]:
                continue
            evidence = [[a, b] for _, a, b in segments]
            yield {"dataset": "ovbench", "video": video, "split": "discovery", "lookback": lookback,
                   "clip": row["clip"], "questions": [{"id": f"ovbench/{video}", "question": question["question"],
                   "choices": question["options"], "answer_index": correct, "query": query - first,
                   "window_start": start - first, "evidence": evidence, "task": "Sequential Action Integration"}]}


def sample_assets(rows, archive, per_band, max_mib):
    buckets = defaultdict(list)
    seen = set()
    for row in sorted(rows, key=lambda asset: sha256(asset["video"].encode()).digest()):
        video = row["video"]
        if row["clip"][0] != 0 or video in seen:
            continue
        member = archive.getinfo(f"coin/{video}.mp4")
        q = row["questions"][0]
        if member.file_size > max_mib * 2**20 or all(q["query"] - b <= 12 for _, b in q["evidence"]):
            continue
        band = "at_most_30s" if row["lookback"] <= 30 else "over_30s"
        if len(buckets[band]) < per_band:
            buckets[band].append((row, member))
            seen.add(video)
    return [entry for band in sorted(buckets) for entry in buckets[band]]


def main():
    parser = argparse.ArgumentParser(description="Ground OVBench sequence recall in independent COIN step labels.")
    parser.add_argument("ovbench", type=Path)
    parser.add_argument("coin", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--per-band", type=int, default=4)
    parser.add_argument("--max-mib", type=int, default=24)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    if min(args.per_band, args.max_mib) < 1:
        parser.error("Sample counts and sizes must be positive")
    inputs = [json.loads(path.read_text(encoding="utf-8")) for path in (args.ovbench, args.coin)]
    rows = list(grounded_questions(inputs[0], inputs[1]["database"]))
    args.destination.mkdir(parents=True, exist_ok=True)
    (args.destination / "grounded.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Grounded questions: {len(rows)}", flush=True)
    if args.audit_only:
        return
    with requests.Session() as session, RemoteZip(session, ARCHIVE) as remote, ZipFile(remote) as archive:
        results = []
        for row, member in sample_assets(rows, archive, args.per_band, args.max_mib):
            path = args.destination / Path(member.filename).name
            temporary = path.with_suffix(".part")
            remote.prefetch_member(member, archive.start_dir)
            with archive.open(member) as source, temporary.open("wb") as output:
                shutil.copyfileobj(source, output, length=2**20)
            if temporary.stat().st_size != member.file_size:
                raise OSError(f"Archive length mismatch for {member.filename}")
            with temporary.open("rb") as source:
                digest = file_digest(source, "sha256").hexdigest()
            temporary.replace(path)
            results.append({**row, "path": str(path.resolve()), "archive": ARCHIVE,
                            "sha256": digest, "crc32": member.CRC})
            output = args.destination / "manifest.json"
            partial = output.with_suffix(".part")
            partial.write_text(json.dumps(results, indent=2), encoding="utf-8")
            partial.replace(output)
            print(row["video"], row["lookback"], member.file_size, flush=True)


if __name__ == "__main__":
    main()
