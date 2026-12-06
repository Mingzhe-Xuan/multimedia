import argparse
from dataclasses import asdict
import io
import json
from pathlib import Path
import re
import shutil
import zipfile

import requests

if __package__:
    from .audit import PILOT_TASKS, load_cases
else:
    from audit import PILOT_TASKS, load_cases


class RemoteZip(io.RawIOBase):
    def __init__(self, session, url):
        self.session = session
        self.url = url
        self.position = 0
        self.cache_start = 0
        self.cache = b""
        self._request("bytes=-1")

    def _request(self, range_header):
        with self.session.get(
            self.url,
            headers={"Range": range_header, "Accept-Encoding": "identity"},
            timeout=(12, 45),
            stream=True,
        ) as response:
            response.raise_for_status()
            extent = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
            if response.status_code != 206 or extent is None:
                raise OSError("The video archive did not return a verifiable byte range")
            start, end, total = map(int, extent.groups())
            expected = f"bytes={start}-{end}" if range_header != "bytes=-1" else "bytes=-1"
            if range_header != expected or (range_header == "bytes=-1" and start != total - 1):
                raise OSError("The archive returned a different byte range")
            if total != getattr(self, "size", total):
                raise OSError("The archive length changed")
            self.size = total
            data = response.raw.read(end - start + 2)
            if len(data) != end - start + 1:
                raise OSError("The archive returned an incomplete or oversized range")
            return data

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        position = base + offset
        if position < 0:
            raise OSError("Cannot seek before the start of the archive")
        self.position = position
        return position

    def tell(self):
        return self.position

    def readable(self):
        return True

    def seekable(self):
        return True

    def prefetch_member(self, member, central_directory_start):
        start = member.header_offset
        end = min(start + 30 + 2 * 65535 + member.compress_size, central_directory_start) - 1
        self.cache = self._request(f"bytes={start}-{end}")
        self.cache_start = start

    def read(self, count=-1):
        remaining = self.size - self.position
        length = remaining if count < 0 else min(count, remaining)
        if length <= 0:
            return b""
        end = self.position + length - 1
        offset = self.position - self.cache_start
        if 0 <= offset and offset + length <= len(self.cache):
            data = self.cache[offset : offset + length]
        else:
            data = self._request(f"bytes={self.position}-{end}")
        self.position = end + 1
        return data


def select_videos(archive, cases, per_band, max_bytes):
    options = []
    for case in cases:
        if len(case.intervals) != 1 or case.task not in PILOT_TASKS:
            continue
        member = case.video.removeprefix("./")
        try:
            info = archive.getinfo(member)
        except KeyError:
            continue
        if info.file_size <= max_bytes and case.latest_evidence_gap > 15:
            options.append((info, case))

    seen = set()
    ordered = sorted(options, key=lambda pair: (pair[0].file_size, pair[1].source_id))
    for low, high in ((15, 30), (30, 60), (60, float("inf"))):
        selected = 0
        for info, case in ordered:
            if info.filename in seen or not low < case.latest_evidence_gap <= high:
                continue
            seen.add(info.filename)
            yield info, case
            selected += 1
            if selected == per_band:
                break


def main():
    parser = argparse.ArgumentParser(description="Extract a small candidate sample via HTTPS byte ranges.")
    parser.add_argument("annotations", type=Path)
    parser.add_argument("archive_url")
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--per-band", type=int, default=2)
    parser.add_argument("--max-mib", type=int, default=24)
    parser.add_argument("--source", help="Match the source_video_dataset field exactly")
    args = parser.parse_args()
    if args.per_band <= 0 or args.max_mib <= 0:
        parser.error("--per-band and --max-mib must be positive")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cases = load_cases(args.annotations)
    if args.source:
        cases = [case for case in cases if case.source == args.source]
    with requests.Session() as session, RemoteZip(session, args.archive_url) as remote, zipfile.ZipFile(remote) as archive:
        manifest = []
        for info, case in select_videos(archive, cases, args.per_band, args.max_mib * 1024**2):
            target = args.output_dir / Path(info.filename).name
            temporary = target.with_suffix(".part")
            remote.prefetch_member(info, archive.start_dir)
            with archive.open(info) as source, temporary.open("wb") as output:
                shutil.copyfileobj(source, output, length=8 * 1024**2)
            temporary.replace(target)
            manifest.append({**asdict(case), "local_video": target.name})
            print(f"Extracted sample {len(manifest)} ({info.file_size:,} bytes)", flush=True)
        (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
