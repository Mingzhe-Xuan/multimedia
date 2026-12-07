"""Fetch the official Video-MME or StreamingBench videos selected by the main benchmark."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import shutil
from ssl import SSLWantReadError
from time import sleep
from zipfile import ZipFile
from zlib import crc32

import requests
from requests.adapters import HTTPAdapter
from urllib3.exceptions import ProtocolError, ReadTimeoutError, SSLError
from urllib3.util import Retry

from ..hbf_pilot.fetch_sample import RemoteZip
from .benchmarks import load_questions


REVISION = 'ead1408f75b618502df9a1d8e0950166bf0a2a0b'
ANNOTATION_SHA256 = '7fffab8ed38ecc2f9f0eca4c44d8a11636f0ee96116ede83580c8b9ae0faf986'
ORIGIN = f'https://huggingface.co/datasets/lmms-eval/Video-MME/resolve/{REVISION}'
ARCHIVES = [f'videos_chunked_{i:02}.zip' for i in range(1, 21)]
STREAM_REVISION = '48872fa707124474ce4c5172ddc58efb8bc88058'
STREAM_ANNOTATION_SHA256 = '64ca14052205a240ccc5391dd6d1784dac3c11ed86e0f0aa2eac3176ab56329a'
STREAM_ORIGIN = f'https://huggingface.co/datasets/mjuicem/StreamingBench/resolve/{STREAM_REVISION}'
STREAM_ARCHIVES = [f'Real-Time Visual Understanding_{start}-{start + 49}.zip' for start in range(1, 501, 50)]
ARCHIVE_RANGE_SIZE = 8 * 1024**2


class BoundedRemoteZip(RemoteZip):
    member_start = member_end = 0
    member_file = None

    def prefetch_member(self, member, central_directory_start):
        self.member_start = member.header_offset
        self.member_end = min(member.header_offset + 30 + 2 * 65535 + member.compress_size,
                              central_directory_start)
        self.cache = b''

    def read(self, count=-1):
        if (self.member_file is not None and count >= 0
                and self.member_start <= self.position <= self.position + count <= self.member_end):
            self.member_file.seek(self.position - self.member_start)
            data = self.member_file.read(count)
            self.position += len(data)
            return data
        if (0 < count <= ARCHIVE_RANGE_SIZE
                and self.member_start <= self.position
                and self.position + count <= self.member_end):
            offset = self.position - self.cache_start
            if offset < 0 or offset + count > len(self.cache):
                end = min(self.position + ARCHIVE_RANGE_SIZE, self.member_end) - 1
                self.cache = self._read_range(f'bytes={self.position}-{end}')
                self.cache_start = self.position
        return super().read(count)

    @contextmanager
    def stage_member(self, member, central_directory_start, target):
        self.prefetch_member(member, central_directory_start)
        identity = (self.url, member.filename, self.member_start, self.member_end,
                    member.compress_size, member.file_size, member.CRC)
        key = sha256(json.dumps(identity).encode('utf-8')).hexdigest()[:16]
        staged = target.with_suffix(f'.{key}.zip-range.part')
        size = staged.stat().st_size if staged.exists() else 0
        if size > self.member_end - self.member_start:
            raise OSError(f'Oversized staged ZIP member: {staged.name}')
        with staged.open('ab') as handle:
            for start in range(self.member_start + size, self.member_end, ARCHIVE_RANGE_SIZE):
                end = min(start + ARCHIVE_RANGE_SIZE, self.member_end) - 1
                handle.write(self._read_range(f'bytes={start}-{end}'))

        with staged.open('rb') as handle:
            self.member_file = handle
            try:
                yield
            finally:
                self.member_file = None
        staged.unlink()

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
            except (ProtocolError, ReadTimeoutError, requests.ConnectionError, requests.Timeout):
                if attempt == 2:
                    raise
            except SSLError as error:
                if attempt == 2 or not any(isinstance(arg, SSLWantReadError) for arg in error.args):
                    raise
            except OSError as error:
                if attempt == 2 or 'incomplete or oversized range' not in str(error):
                    raise
            sleep(attempt + 1)


def video_name(member, layout):
    path = PurePosixPath(member)
    if layout == 'basename':
        return path.name
    if '__MACOSX' not in path.parts and path.suffix == '.mp4' and not path.name.startswith('.'):
        return f'{path.parent.name}_real.mp4'
    return ''


def archive_entries(archive, selected, layout='basename'):
    entries = {}
    for entry in archive.infolist():
        name = video_name(entry.filename, layout)
        if entry.is_dir() or name not in selected:
            continue
        if name in entries:
            raise ValueError(f'Duplicate video name {name} in the archive')
        entries[name] = entry
    return entries


@contextmanager
def open_archive(origin, name):
    retry = Retry(total=4, backoff_factor=0.5, status_forcelist=(429, 502, 503, 504), allowed_methods={'GET'})
    with requests.Session() as session:
        session.mount('https://', HTTPAdapter(max_retries=retry))
        with BoundedRemoteZip(session, f'{origin}/{name}') as remote, ZipFile(remote) as archive:
            yield remote, archive


def scan_archive(origin, name, selected, layout):
    with open_archive(origin, name) as (_, archive):
        return [dict(video=video, archive=name, member=entry.filename, bytes=entry.file_size, crc32=entry.CRC)
                for video, entry in archive_entries(archive, selected, layout).items()]


def fetch_archive(origin, name, entries, output):
    with open_archive(origin, name) as (remote, archive):
        for record in entries:
            target = output / record['video']
            if target.is_file() and target.stat().st_size == record['bytes']:
                digest, crc = file_checksums(target)
                if crc == record['crc32'] and digest == record.get('sha256', digest):
                    record['sha256'] = digest
                    continue
            entry = archive.getinfo(record['member'])
            if (entry.file_size, entry.CRC) != (record['bytes'], record['crc32']):
                raise ValueError(f"Archive index changed for {record['video']}")
            temporary = target.with_suffix('.mp4.part')
            with remote.stage_member(entry, archive.start_dir, target):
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
    parser.add_argument('--benchmark', choices=('video-mme', 'streamingbench'), default='video-mme')
    parser.add_argument('--split', choices=('short', 'medium', 'long'))
    parser.add_argument('--index-only', action='store_true')
    args = parser.parse_args()
    if args.benchmark == 'streamingbench':
        if args.split is not None:
            parser.error('StreamingBench uses the real-time split')
        revision, expected, origin, archives = STREAM_REVISION, STREAM_ANNOTATION_SHA256, STREAM_ORIGIN, STREAM_ARCHIVES
        split, layout = 'real-time', 'streamingbench-real'
    else:
        if args.split is None:
            parser.error('Video-MME requires --split')
        revision, expected, origin, archives = REVISION, ANNOTATION_SHA256, ORIGIN, ARCHIVES
        split, layout = args.split, 'basename'
    if sha256(args.annotations.read_bytes()).hexdigest() != expected:
        raise ValueError(f'Expected the pinned {args.benchmark} annotation SHA-256 {expected}')
    videos = {q.video.name for q in load_questions(args.benchmark, args.annotations, args.output) if q.split == split}
    args.output.mkdir(parents=True, exist_ok=True)
    index = args.output / f'{split}-assets.json'
    indexed = {}
    if index.is_file():
        previous = json.loads(index.read_text(encoding='utf-8'))
        if (previous['revision'], previous['split'], previous.get('layout', 'basename')) == (revision, split, layout):
            indexed = previous['archives']

    def write_index():
        temporary = index.with_suffix('.json.part')
        payload = dict(revision=revision, split=split, layout=layout, archives=indexed)
        temporary.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
        temporary.replace(index)

    missing = [name for name in archives if name not in indexed]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for name, entries in zip(missing, pool.map(lambda name: scan_archive(origin, name, videos, layout), missing)):
            indexed[name] = entries
            write_index()
    records = [item for name in archives for item in indexed[name]]
    located = {item['video'] for item in records}
    if len(located) != len(records) or located != videos:
        raise ValueError(f'Archive match incomplete: expected {len(videos)}, matched {len(located)} unique')
    total = sum(item['bytes'] for item in records)
    print(f'{args.benchmark} {split}: {len(records)} videos, {total} extracted bytes', flush=True)
    if args.index_only:
        return
    for name in archives:
        entries = indexed[name]
        if entries:
            fetch_archive(origin, name, entries, args.output)
            write_index()


if __name__ == '__main__':
    main()
