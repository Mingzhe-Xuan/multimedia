"""Fetch the official Video-MME media for a selected duration split."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import shutil
from time import sleep
from zipfile import ZipFile
from zlib import crc32

import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

from ..hbf_pilot.fetch_sample import RemoteZip
from .benchmarks import load_questions


REVISION = 'ead1408f75b618502df9a1d8e0950166bf0a2a0b'
ANNOTATION_SHA256 = '7fffab8ed38ecc2f9f0eca4c44d8a11636f0ee96116ede83580c8b9ae0faf986'
ORIGIN = f'https://huggingface.co/datasets/lmms-eval/Video-MME/resolve/{REVISION}'
ARCHIVES = [f'videos_chunked_{i:02}.zip' for i in range(1, 21)]
ARCHIVE_RANGE_SIZE = 8 * 1024**2


class BoundedRemoteZip(RemoteZip):
    def _request(self, range_header):
        if range_header.startswith('bytes=-'):
            return self._read_range(range_header)
        start, end = map(int, range_header.removeprefix('bytes=').split('-'))
        return b''.join(self._read_range(f'bytes={position}-{min(end, position + ARCHIVE_RANGE_SIZE - 1)}')
                        for position in range(start, end + 1, ARCHIVE_RANGE_SIZE))

    def _read_range(self, range_header):
        for attempt in range(3):
            try:
                return super()._request(range_header)
            except OSError as error:
                if attempt == 2 or 'incomplete or oversized range' not in str(error):
                    raise
                sleep(attempt + 1)


def archive_entries(archive, selected):
    entries = {}
    for entry in archive.infolist():
        name = PurePosixPath(entry.filename).name
        if entry.is_dir() or name not in selected:
            continue
        if name in entries:
            raise ValueError(f'Duplicate Video-MME file name {name} in the archive')
        entries[name] = entry
    return entries


@contextmanager
def open_archive(name):
    retry = Retry(total=4, backoff_factor=0.5, status_forcelist=(429, 502, 503, 504), allowed_methods={'GET'})
    with requests.Session() as session:
        session.mount('https://', HTTPAdapter(max_retries=retry))
        with BoundedRemoteZip(session, f'{ORIGIN}/{name}') as remote, ZipFile(remote) as archive:
            yield remote, archive


def scan_archive(name, selected):
    with open_archive(name) as (_, archive):
        return [dict(video=video, archive=name, member=entry.filename, bytes=entry.file_size, crc32=entry.CRC)
                for video, entry in archive_entries(archive, selected).items()]


def fetch_archive(name, entries, output):
    with open_archive(name) as (remote, archive):
        for record in entries:
            target = output / record['video']
            if target.is_file() and target.stat().st_size == record['bytes']:
                digest, crc = file_checksums(target)
                if crc == record['crc32'] and digest == record.get('sha256', digest):
                    record['sha256'] = digest
                    continue
            entry = archive.getinfo(record['member'])
            if (entry.file_size, entry.CRC) != (record['bytes'], record['crc32']):
                raise ValueError(f"Video-MME archive index changed for {record['video']}")
            remote.prefetch_member(entry, archive.start_dir)
            temporary = target.with_suffix('.mp4.part')
            with archive.open(entry) as source, temporary.open('wb') as handle:
                shutil.copyfileobj(source, handle, length=1024**2)
            if temporary.stat().st_size != record['bytes']:
                raise OSError(f'Truncated ZIP member {entry.filename}')
            digest, crc = file_checksums(temporary)
            if crc != record['crc32']:
                raise OSError(f'ZIP checksum mismatch for {entry.filename}')
            record['sha256'] = digest
            temporary.replace(target)
        print(f'{name}: {len(entries)} videos available', flush=True)


def file_checksums(path):
    digest = sha256()
    crc = 0
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024**2), b''):
            digest.update(chunk)
            crc = crc32(chunk, crc)
    return digest.hexdigest(), crc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('annotations', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--split', choices=('short', 'medium', 'long'), required=True)
    parser.add_argument('--index-only', action='store_true')
    args = parser.parse_args()
    if sha256(args.annotations.read_bytes()).hexdigest() != ANNOTATION_SHA256:
        raise ValueError(f'Expected the original Video-MME parquet at revision {REVISION}')
    videos = {q.video.name for q in load_questions('video-mme', args.annotations, args.output) if q.split == args.split}
    args.output.mkdir(parents=True, exist_ok=True)
    index = args.output / f'{args.split}-assets.json'
    indexed = {}
    if index.is_file():
        previous = json.loads(index.read_text(encoding='utf-8'))
        if previous['revision'] == REVISION and previous['split'] == args.split:
            indexed = previous['archives']

    def write_index():
        temporary = index.with_suffix('.json.part')
        payload = dict(revision=REVISION, split=args.split, archives=indexed)
        temporary.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
        temporary.replace(index)

    missing = [name for name in ARCHIVES if name not in indexed]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for name, entries in zip(missing, pool.map(lambda name: scan_archive(name, videos), missing)):
            indexed[name] = entries
            write_index()
    records = [item for name in ARCHIVES for item in indexed[name]]
    located = {item['video'] for item in records}
    if len(located) != len(records) or located != videos:
        raise ValueError(f'Video-MME archive match incomplete: expected {len(videos)}, matched {len(located)} unique')
    total = sum(item['bytes'] for item in records)
    print(f'Video-MME {args.split}: {len(records)} videos, {total} extracted bytes', flush=True)
    if args.index_only:
        return
    for name in ARCHIVES:
        entries = indexed[name]
        if entries:
            fetch_archive(name, entries, args.output)
            write_index()


if __name__ == '__main__':
    main()
