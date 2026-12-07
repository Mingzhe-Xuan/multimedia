"""Download an official Muse backbone with verified, resumable byte ranges."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import sleep

import requests


MODELS = {
    'qwen2-vl': ('Qwen/Qwen2-VL-7B-Instruct', 'eed13092ef92e448dd6875b2a00151bd3f7db0ac'),
    'videollama3': ('DAMO-NLP-SG/VideoLLaMA3-7B', 'd5b763e368861e7f5096e7ff1b49f92fbccf8ae6'),
}
MIB = 1024 ** 2
STREAM_BLOCK = 128 * 1024


def file_hash(path):
    digest = sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(4 * MIB), b''):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(session, url, path, size, expected_hash, range_size=32 * MIB):
    if path.exists():
        if path.stat().st_size != size or file_hash(path) != expected_hash:
            raise OSError(f'Existing file differs from the pinned source: {path.name}')
        return

    partial = path.with_name(path.name + '.part')
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > size:
        raise OSError(f'Temporary file is larger than the pinned source: {partial.name}')
    last_report = offset
    failures = 0
    window = min(MIB, range_size)
    min_window = min(STREAM_BLOCK, range_size)
    with partial.open('ab') as output:
        while offset < size:
            start = offset
            end = min(offset + window, size) - 1
            headers = {'Range': f'bytes={start}-{end}', 'Accept-Encoding': 'identity'}
            problem = None
            try:
                with session.get(url, headers=headers, stream=True, timeout=(12, 40)) as response:
                    if response.status_code in (401, 403, 404):
                        raise OSError(f'HTTP {response.status_code} accessing {path.name}')
                    if response.status_code != 206:
                        problem = f'HTTP {response.status_code}'
                        raise requests.RequestException
                    if response.headers.get('Content-Range') != f'bytes {start}-{end}/{size}':
                        problem = 'unexpected Content-Range'
                        raise requests.RequestException
                    for block in response.iter_content(chunk_size=STREAM_BLOCK):
                        if offset + len(block) > end + 1:
                            raise OSError(f'Overlong range response for {path.name}')
                        output.write(block)
                        offset += len(block)
                    if offset != end + 1:
                        problem = 'incomplete response body'
                        raise requests.RequestException
            except requests.RequestException as error:
                failures = failures + 1 if offset == start else 0
                reason = problem or type(error).__name__
                if failures >= 4 and (window == min_window or isinstance(error, requests.ConnectTimeout)):
                    raise OSError(f'Transfer stalled for {path.name} at byte {offset}: {reason}') from None
                window = max(min_window, window // 2)
                print(f'{path.name}: retry at byte {offset} after {reason}, window={window}', flush=True)
                sleep(min(8, 2 ** failures))
            else:
                failures = 0
                window = min(range_size, 2 * window)
            if offset == size or offset - last_report >= 128 * MIB:
                print(f'{path.name}: {offset // MIB}/{(size + MIB - 1) // MIB} MiB', flush=True)
                last_report = offset

    if file_hash(partial) != expected_hash:
        raise OSError(f'SHA-256 mismatch for {partial.name}')
    partial.replace(path)


def main():
    from huggingface_hub import HfApi, hf_hub_url, snapshot_download
    from huggingface_hub.hf_api import RepoFile

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=MODELS)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    repo, revision = MODELS[args.model]
    snapshot_download(repo, revision=revision, local_dir=args.output, token=False, max_workers=2,
                      allow_patterns=['*.json', '*.txt', '*.jinja', '*.py'])
    weights = [file for file in HfApi().list_repo_tree(repo, revision=revision, token=False)
               if isinstance(file, RepoFile) and file.path.endswith('.safetensors')]
    if not weights or any(file.lfs is None for file in weights):
        raise ValueError(f'Missing pinned weight hashes for {repo}@{revision}')

    def fetch(file):
        with requests.Session() as session:
            url = hf_hub_url(repo, file.path, revision=revision)
            download_file(session, url, args.output / file.path, file.size, file.lfs.sha256)

    with ThreadPoolExecutor(max_workers=2) as pool:
        for _ in pool.map(fetch, weights):
            pass
    print(f'Verified {len(weights)} weight files for {repo}@{revision}', flush=True)


if __name__ == '__main__':
    main()
