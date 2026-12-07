"""Prepare authorized official LongVideoBench validation assets."""

import argparse
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import accumulate
from json import dumps, loads
from pathlib import Path, PurePosixPath
import shutil
import tarfile

import requests

from .benchmarks import load_questions
from .fetch_model import download_file, file_hash


REPO = 'longvideobench/LongVideoBench'
REVISION = '60d1c89c1919a198b73be39c2babb213b29d6a5c'
PART_NAMES = tuple(f'videos.tar.part.{chr(97 + i // 26)}{chr(97 + i % 26)}' for i in range(31))
BUFFER_SIZE = 1024**2
HEADER_BLOCK = 4096
MEDIA_BLOCK = 256 * 1024


class SplitTarStream:
    def __init__(self, parts):
        self.parts = iter(parts)
        self.current = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.current is not None:
            self.current.close()

    def read(self, count):
        chunks = []
        while count > 0:
            if self.current is None:
                path = next(self.parts, None)
                if path is None:
                    break
                self.current = path.open('rb')
            block = self.current.read(count)
            if block:
                chunks.append(block)
                count -= len(block)
            else:
                self.current.close()
                self.current = None
        return b''.join(chunks)


class SplitTarRanges:
    """Seek through a raw split TAR, keeping only the header blocks on disk."""

    def __init__(self, sizes, fetch, cache):
        self.ends = tuple(accumulate(sizes, initial=0))
        self.size = self.ends[-1]
        self.fetch = fetch
        self.cache = cache
        self.cache.mkdir(parents=True, exist_ok=True)
        self.position = 0

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        position = (0, self.position, self.size)[whence] + offset
        if position < 0:
            raise OSError('Cannot seek before the TAR start')
        self.position = position
        return position

    def ranges(self, offset, size, *, block_size=MEDIA_BLOCK):
        if offset < 0 or size < 0 or offset + size > self.size:
            raise OSError('TAR byte range extends beyond the pinned parts')
        while size:
            i = bisect_right(self.ends, offset) - 1
            count = min(size, self.ends[i + 1] - offset, block_size)
            chunk = self.fetch(i, offset - self.ends[i], count)
            if len(chunk) != count:
                raise OSError('Received an incomplete TAR byte range')
            yield chunk
            offset += count
            size -= count

    def read(self, count):
        wanted = min(max(0, self.size - self.position), count)
        if wanted < 0:
            raise OSError('Unbounded TAR read')
        chunks = []
        while wanted:
            start = self.position // HEADER_BLOCK * HEADER_BLOCK
            size = min(HEADER_BLOCK, self.size - start)
            cache = self.cache / f'{start:016x}.block'
            if cache.is_file() and cache.stat().st_size == size:
                data = cache.read_bytes()
            else:
                data = b''.join(self.ranges(start, size))
                temporary = cache.with_suffix('.part')
                temporary.write_bytes(data)
                temporary.replace(cache)
            offset = self.position - start
            consumed = min(wanted, size - offset)
            chunks.append(data[offset:offset + consumed])
            self.position += consumed
            wanted -= consumed
        return b''.join(chunks)


def fetch_tar_range(session, url, size, offset, count):
    end = offset + count - 1
    headers = {'Range': f'bytes={offset}-{end}', 'Accept-Encoding': 'identity'}
    try:
        with session.get(url, headers=headers, stream=True, timeout=(12, 40)) as response:
            if response.status_code != 206:
                raise OSError(f'Expected a TAR range response, got HTTP {response.status_code}')
            if response.headers.get('Content-Range') != f'bytes {offset}-{end}/{size}':
                raise OSError('Unexpected Content-Range for pinned TAR part')
            data = bytearray()
            for chunk in response.iter_content(chunk_size=HEADER_BLOCK):
                data.extend(chunk)
                if len(data) > count:
                    raise OSError('Received an oversized TAR byte range')
    except requests.RequestException as error:
        raise OSError(f'TAR range at byte {offset} lost its route: {type(error).__name__}') from None
    if len(data) != count:
        raise OSError('Received an incomplete TAR byte range')
    return bytes(data)


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.part')
    temporary.write_text(dumps(value, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def selective_validation(root, sizes, fetch, layout):
    questions, selected = validation_files(root)
    fingerprint = sha256(dumps([REVISION, file_hash(root/'lvb_val.json'), layout]).encode()).hexdigest()
    work = root / '.validation-ranges' / fingerprint
    source = SplitTarRanges(sizes, fetch, work/'headers')
    verified = {}
    with tarfile.open(fileobj=source, mode='r:') as archive:
        for member in archive:
            name = PurePosixPath(member.name)
            if name not in selected:
                continue
            if name in verified or not member.isfile() or member.issparse():
                raise ValueError(f'Invalid or repeated validation media entry: {member.name}')
            destination = selected[name]
            destination.parent.mkdir(parents=True, exist_ok=True)
            staged = work / f'{member.offset_data:016x}.mp4.part'
            record_path = staged.with_suffix('.json')
            ready = record_path.is_file()
            if destination.exists():
                if not ready:
                    raise ValueError(f'Existing video lacks a verification record: {name}')
                record = loads(record_path.read_text(encoding='utf-8'))
                if (record['video'] != name.as_posix() or record['bytes'] != member.size
                        or destination.stat().st_size != member.size or file_hash(destination) != record['sha256']):
                    raise OSError(f'Existing validation video differs from its verification record: {name}')
            else:
                present = staged.stat().st_size if staged.exists() else 0
                if present > member.size:
                    raise OSError(f'Staged validation video is too long: {name}')
                with staged.open('ab') as output:
                    for chunk in source.ranges(member.offset_data + present, member.size - present):
                        output.write(chunk)
                record = {'video': name.as_posix(), 'bytes': member.size, 'sha256': file_hash(staged)}
                write_json(record_path, record)
                staged.replace(destination)
                print(f'LongVideoBench validation video {len(verified) + 1}/{len(selected)}: {name}', flush=True)
            verified[name] = record
    publish_media(root, questions, selected, verified, 'pinned-tar-ranges')


def download_assets(root, *, annotations_only, selective=False):
    from huggingface_hub import HfApi, get_token, hf_hub_download, hf_hub_url
    from huggingface_hub.hf_api import RepoFile

    token = get_token()
    if not token:
        raise RuntimeError('LongVideoBench requires an authorized Hugging Face token in HF_HOME')
    annotation = hf_hub_download(REPO, 'lvb_val.json', repo_type='dataset', revision=REVISION,
                                 local_dir=root, token=token)
    print(f'Authorized LongVideoBench annotation: {annotation}', flush=True)
    if annotations_only:
        return

    files = {file.path: file for file in HfApi().list_repo_tree(REPO, repo_type='dataset', revision=REVISION,
                                                            token=token) if isinstance(file, RepoFile)}
    if any(name not in files or files[name].lfs is None for name in PART_NAMES):
        raise ValueError('Missing LFS metadata for the pinned LongVideoBench media parts')
    if selective:
        parts = [files[name] for name in PART_NAMES]
        urls = [hf_hub_url(REPO, p.path, repo_type='dataset', revision=REVISION) for p in parts]
        layout = [(p.path, p.size, p.lfs.sha256) for p in parts]
        with requests.Session() as session:
            session.headers['Authorization'] = f'Bearer {token}'
            def fetch(i, offset, count):
                return fetch_tar_range(session, urls[i], parts[i].size, offset, count)
            selective_validation(root, [part.size for part in parts], fetch, layout)
        return

    directory = root / 'tar-parts'
    directory.mkdir(exist_ok=True)

    def download_part(name):
        file = files[name]
        with requests.Session() as session:
            session.headers['Authorization'] = f'Bearer {token}'
            url = hf_hub_url(REPO, name, repo_type='dataset', revision=REVISION)
            download_file(session, url, directory / name, file.size, file.lfs.sha256)

    with ThreadPoolExecutor(max_workers=2) as pool:
        for _ in pool.map(download_part, PART_NAMES):
            pass


def validation_files(root):
    videos = root / 'videos'
    questions = load_questions('longvideobench', root / 'lvb_val.json', videos)
    selected = {PurePosixPath(q.video.relative_to(root).as_posix()): q.video for q in questions}
    return questions, selected


def extract_validation(root, parts):
    questions, selected = validation_files(root)
    verified = {}
    with SplitTarStream(parts) as source, tarfile.open(fileobj=source, mode='r|', bufsize=BUFFER_SIZE) as archive:
        for member in archive:
            name = PurePosixPath(member.name)
            if name not in selected:
                continue
            if name in verified or not member.isfile():
                raise ValueError(f'Invalid or repeated validation media entry: {member.name}')
            destination = selected[name]
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(destination.name + '.part')
            with archive.extractfile(member) as media, temporary.open('wb') as output:
                shutil.copyfileobj(media, output, length=BUFFER_SIZE)
            if temporary.stat().st_size != member.size:
                raise OSError(f'Truncated validation media: {member.name}')
            verified[name] = {'video': name.as_posix(), 'bytes': member.size, 'sha256': file_hash(temporary)}
            temporary.replace(destination)
    publish_media(root, questions, selected, verified, 'complete-tar')


def publish_media(root, questions, selected, verified, source):
    if set(verified) != selected.keys():
        missing = sorted(set(selected) - verified.keys())
        raise FileNotFoundError(f'{len(missing)} validation videos missing from the archive, first: {missing[0]}')
    write_json(root/'validation-media.json',
               {'revision': REVISION, 'media_source': source, 'videos': list(verified.values())})
    print(f'LongVideoBench validation: {len(questions)} questions across {len(verified)} verified videos', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('annotations', 'download', 'extract', 'validation'))
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.phase == 'extract':
        extract_validation(args.output, [args.output / 'tar-parts' / name for name in PART_NAMES])
    else:
        download_assets(args.output, annotations_only=args.phase == 'annotations', selective=args.phase == 'validation')


if __name__ == '__main__':
    main()
