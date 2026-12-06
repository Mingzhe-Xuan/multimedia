import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import tarfile

import pyarrow.parquet as pq
import requests


PART = 10 * 1024 ** 3
MIB = 1024 ** 2
BLOCK = 512
BASE = "https://hf-mirror.com/datasets/DanBenAmi/HERBench/resolve/main/videos"


def candidates(metadata, annotations, max_mib):
    targets = set(pq.read_table(annotations, columns=["video_path"]).column(0).to_pylist())
    rows = sorted((asset for asset in metadata["videos"] if asset["video_path"] in targets),
                  key=lambda row: row["video_path"])
    offset = 0
    for row in rows:
        name = row["video_path"].removeprefix("videos/")
        if row["source_dataset"] == "trailers" and row["file_size_mb"] <= max_mib:
            if len(name.encode("utf-8")) <= 100:
                yield name, offset
        offset += BLOCK * (1 + ceil(row["file_size_mb"] * MIB / BLOCK))


def ranged(session, archive, start, end):
    response = session.get(archive, headers={"Range": f"bytes={start}-{end}",
                                             "Accept-Encoding": "identity"},
                           stream=True, timeout=(10, 30))
    if response.status_code != 206 or not response.headers.get(
        "Content-Range", ""
    ).startswith(f"bytes {start}-{end}/"):
        response.close()
        raise OSError(f"Unverified byte range {start}-{end}")
    return response


def find_member(session, path, estimate, probe):
    part, local = divmod(estimate, PART)
    archive = f"{BASE}/videos.tar.part.{part:02d}"
    start = max(0, local - probe)
    end = min(PART, local + probe) - 1
    with ranged(session, archive, start, end) as response:
        data = response.raw.read(end - start + 1)
    if len(data) != end - start + 1:
        raise OSError(f"Incomplete header probe for {path}")
    for offset in range(0, len(data) - BLOCK + 1, BLOCK):
        header = data[offset:offset + BLOCK]
        if header[257:262] != b"ustar":
            continue
        try:
            member = tarfile.TarInfo.frombuf(header, "utf-8", "strict")
        except (tarfile.HeaderError, UnicodeError):
            continue
        if member.isfile() and member.name == path:
            return archive, start + offset + BLOCK, member.size
    raise OSError(f"Checked probe contains no verified header for {path}")


def acquire(destination, path, estimate, split, size_limit):
    with requests.Session() as session:
        archive, start, size = find_member(session, path, estimate, MIB)
        if size > size_limit or start + size > PART:
            raise OSError(f"Member exceeds the permitted single-part transfer: {path}")
        end = start + size - 1
        name = Path(path).name
        final = destination / name
        temporary = final.with_suffix(".part")
        digest = sha256()
        with ranged(session, archive, start, end) as response, temporary.open("wb") as stream:
            for chunk in response.iter_content(1024 * 1024):
                digest.update(chunk)
                stream.write(chunk)
        if temporary.stat().st_size != size:
            raise OSError(f"Member length does not match its TAR header: {path}")
        temporary.replace(final)
    print(split, name, size, flush=True)
    return {"source": path, "archive": archive, "range": [start, end], "sha256": digest.hexdigest(),
            "local_video": name, "split": split}


def main():
    parser = argparse.ArgumentParser(description="Extract named HERBench trailer members with checked range reads.")
    parser.add_argument("cache", type=Path)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--max-mib", type=int, default=70)
    args = parser.parse_args()
    if min(args.count, args.max_mib) < 1:
        parser.error("Count and size limit must be positive")
    output = args.cache / "herbench_sample"
    output.mkdir(parents=True, exist_ok=True)
    meta = json.loads((args.cache / "herbench_video_metadata.json").read_text(encoding="utf-8"))
    planned = list(candidates(meta, args.cache / "herbench_lite_v2.parquet", args.max_mib))
    planned.sort(key=lambda row: sha256(row[0].encode()).digest())
    plan = [(name, offset, "discovery" if i % 3 == 0 else "holdout")
            for i, (name, offset) in enumerate(planned[:args.count])]
    manifest = output / "event_sources.json"
    if manifest.exists():
        records = json.loads(manifest.read_text(encoding="utf-8"))
    else:
        records = [json.loads((output / "source.json").read_text(encoding="utf-8"))]
    cached = {row["source"] for row in records if (output / row["local_video"]).is_file()}
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = {pool.submit(acquire, output, *row, args.max_mib * MIB): row[0]
                for row in plan if row[0] not in cached}
        failures = []
        for job in as_completed(jobs):
            try:
                result = job.result()
                records = [row for row in records if row["source"] != result["source"]]
                records.append(result)
                part = manifest.with_suffix(".part")
                part.write_text(json.dumps(records, indent=2), encoding="utf-8")
                part.replace(manifest)
            except (OSError, requests.RequestException) as error:
                failures.append(jobs[job])
                print(f"{jobs[job]}: {error}", flush=True)
    if failures:
        parser.exit(1, f"{len(failures)} of {len(plan)} planned trailers were not acquired\n")


if __name__ == "__main__":
    main()
