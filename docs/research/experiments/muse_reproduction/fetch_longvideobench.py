"""Prepare authorized official LongVideoBench validation assets."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from json import dumps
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


def download_assets(root, *, annotations_only):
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


def extract_validation(root, parts):
    videos = root / 'videos'
    questions = load_questions('longvideobench', root / 'lvb_val.json', videos)
    selected = {PurePosixPath(q.video.relative_to(root).as_posix()): q.video for q in questions}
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
    if set(verified) != selected.keys():
        missing = sorted(set(selected) - verified.keys())
        raise FileNotFoundError(f'{len(missing)} validation videos missing from the archive, first: {missing[0]}')
    manifest = root / 'validation-media.json'
    temporary = manifest.with_suffix('.json.part')
    temporary.write_text(dumps({'revision': REVISION, 'videos': list(verified.values())}, indent=2) + '\n',
                         encoding='utf-8')
    temporary.replace(manifest)
    print(f'LongVideoBench validation: {len(questions)} questions across {len(verified)} verified videos', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('annotations', 'download', 'extract'))
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.phase == 'extract':
        extract_validation(args.output, [args.output / 'tar-parts' / name for name in PART_NAMES])
    else:
        download_assets(args.output, annotations_only=args.phase == 'annotations')


if __name__ == '__main__':
    main()
