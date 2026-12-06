import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import file_digest, sha256
from itertools import zip_longest
import json
from pathlib import Path
import re

import requests


EGO = "ShengZhou97/EgoTextVQA"
VID = "sy1998/VidText"
REVISIONS = {EGO: "213a1573dbf9b16539024f14caa3c4892cd8af7f",
             VID: "60b3341e53fbca1020ef40e854369dfd0b0b8157"}
TIME_RANGE = re.compile(r"between\s*([\d.]+)\s*seconds?\s*and\s*([\d.]+)\s*seconds?", re.I)


def time_range(question):
    match = TIME_RANGE.search(question)
    return tuple(map(float, match.groups())) if match else None


def get(url):
    response = requests.get(url, timeout=(10, 30))
    response.raise_for_status()
    return response


def directory(base, repo, folder):
    rows = get(f"{base}/api/datasets/{repo}/tree/{REVISIONS[repo]}/{folder}?limit=1000").json()
    return {Path(row["path"]).stem: row for row in rows if row["path"].endswith(".mp4")}


def load_ego(base):
    for subset, category, minimum in (("Indoor", "book-related", 12), ("Outdoor", "description", 5)):
        root = f"{base}/datasets/{EGO}/resolve/{REVISIONS[EGO]}"
        text = get(f"{root}/egotextvqa_{subset.lower()}_annotation.jsonl").text
        files = directory(base, EGO, f"EgoTextVQA-{subset}")
        for line in text.splitlines():
            row = json.loads(line)
            video_id = str(row["video_id"])
            if row["question_type"] != category or float(row["timestamp"]) < minimum or video_id not in files:
                continue
            yield "egotextvqa", subset, video_id, root, files[video_id], {
                "id": str(row["question_id"]), "question": row["question"],
                "answers": [row["correct_answer"]], "query": float(row["timestamp"]),
            }


def load_vid(base):
    root = f"{base}/datasets/{VID}/resolve/{REVISIONS[VID]}"
    rows = get(f"{root}/LocalOCR/LocalOCRtest.json").json()
    files = directory(base, VID, "LocalOCR/videos")
    for row in rows:
        interval = time_range(row["question"])
        video_id = row["video_id"]
        if (interval is None or interval[0] < 4 or interval[1] > 90
                or video_id not in files):
            continue
        yield "vidtext", "LocalOCR", video_id, root, files[video_id], {
            "id": str(row["question_id"]), "question": row["question"],
            "answers": row["answer"], "query": interval[1] + 4, "evidence": [interval],
            "source": row.get("source"),
        }


def sample(rows, per_split, size_limit):
    videos = {}
    groups = defaultdict(list)
    for dataset, subset, video_id, root, file, question in rows:
        if file["size"] > size_limit:
            continue
        key = f"{dataset}/{subset}/{video_id}"
        if key not in videos:
            digest = sha256(key.encode()).digest()
            split = "holdout" if digest[0] % 3 == 0 else "discovery"
            videos[key] = {"dataset": dataset, "subset": subset, "video_id": video_id,
                           "root": root, "file": file, "split": split, "questions": []}
            groups[dataset, subset, split].append((digest, videos[key]))
        videos[key]["questions"].append(question)
    grouped = [sorted(group)[:per_split] for group in groups.values()]
    return [pair[1] for rank in zip_longest(*grouped) for pair in rank if pair is not None]


def fetch(row, destination):
    file = row["file"]
    name = f'{row["dataset"]}_{row["subset"]}_{row["video_id"]}.mp4'
    target = destination / name
    expected = file.get("lfs", {}).get("oid")
    if not verified(target, file["size"], expected):
        tmp = target.with_suffix(".part")
        route = row["root"].split("/datasets/", 1)[1]
        errors = []
        for origin in dict.fromkeys(("https://huggingface.co", row["root"].split("/datasets/", 1)[0])):
            try:
                with requests.get(f'{origin}/datasets/{route}/{file["path"]}?download=true',
                                  headers={"Accept-Encoding": "identity"}, timeout=(10, 35),
                                  stream=True) as response:
                    response.raise_for_status()
                    with tmp.open("wb") as out:
                        for chunk in response.iter_content(1024 * 1024):
                            out.write(chunk)
                if verified(tmp, file["size"], expected):
                    tmp.replace(target)
                    break
                errors.append(f"{origin}: received {tmp.stat().st_size} bytes, expected {file['size']}")
            except requests.RequestException as exc:
                errors.append(f"{origin}: {type(exc).__name__}")
        else:
            raise OSError(f"{file['path']}: {'; '.join(errors)}")
    print(f'{row["dataset"]} {row["subset"]} {row["split"]} {row["video_id"]}', flush=True)
    return {**row, "local_video": name}


def verified(file, size, expected):
    if not file.is_file() or file.stat().st_size != size:
        return False
    if not expected:
        return True
    with file.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest() == expected


def main():
    parser = argparse.ArgumentParser(description="Sample public video OCR QA with video-level partitioning.")
    parser.add_argument("destination", type=Path)
    parser.add_argument("--base", default="https://hf-mirror.com")
    parser.add_argument("--per-split", type=int, default=6)
    parser.add_argument("--max-mib", type=int, default=30)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if min(args.per_split, args.max_mib, args.workers) < 1:
        parser.error("Counts and size limits must be positive")
    args.destination.mkdir(parents=True, exist_ok=True)
    rows = sample((*load_ego(args.base), *load_vid(args.base)), args.per_split, args.max_mib * 1024 ** 2)
    if {row["dataset"] for row in rows} != {"egotextvqa", "vidtext"}:
        raise ValueError("Both datasets must contribute samples")
    manifest = args.destination / "manifest.json"
    failures = {}
    results = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        indexed = {pool.submit(fetch, row, args.destination): index for index, row in enumerate(rows)}
        for job in as_completed(indexed):
            index = indexed[job]
            try:
                results[index] = job.result()
            except OSError as exc:
                failures[index] = str(exc)
                print(str(exc), flush=True)
            selected = [result for _, result in sorted(results.items())]
            partial = manifest.with_suffix(".part")
            partial.write_text(json.dumps(selected, indent=2, ensure_ascii=False), encoding="utf-8")
            partial.replace(manifest)
    (args.destination / "selection.json").write_text(
        json.dumps({"planned": rows, "failed": failures}, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if failures:
        parser.exit(1, f"{len(failures)} of {len(rows)} videos could not be verified\n")


if __name__ == "__main__":
    main()
