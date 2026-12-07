"""Create and use a verified official-source manifest for the Linux wheels."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
from urllib.parse import unquote, urldefrag, urljoin, urlparse

import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

from .fetch_model import download_file, file_hash


INDEX = 'official-wheel-urls.json'
HOSTS = {'files.pythonhosted.org', 'download.pytorch.org', 'download-r2.pytorch.org'}


def read_checksums(directory):
    entries = {}
    for row in (directory / 'SHA256SUMS').read_text(encoding='ascii').splitlines():
        digest, name = row.split('  ', maxsplit=1)
        if (not re.fullmatch(r'[0-9a-f]{64}', digest) or not re.fullmatch(r'[a-zA-Z0-9_.+-]+\.whl', name)
                or name in entries):
            raise ValueError(f'Invalid or duplicate wheel checksum entry: {name}')
        entries[name] = digest
    if not entries:
        raise ValueError('The wheel checksum manifest is empty')
    return entries


def supported_url(url, name):
    source = urlparse(url)
    return (source.scheme == 'https' and source.netloc in HOSTS
            and unquote(source.path.rsplit('/', 1)[-1]) == name)


def official_url(session, name, digest):
    package, version, *_ = name.split('-')
    if '+cu128' in version:
        base = f'https://download.pytorch.org/whl/cu128/{package}/'
        response = session.get(base, timeout=(12, 30))
        response.raise_for_status()
        for href in re.findall(r'href="([^"<>]+)"', response.text):
            url, checksum = urldefrag(urljoin(base, href))
            if supported_url(url, name) and checksum == f'sha256={digest}':
                return url
    else:
        response = session.get(f'https://pypi.org/pypi/{package}/{version}/json', timeout=(12, 30))
        response.raise_for_status()
        for record in response.json()['urls']:
            if record['filename'] == name and record['digests']['sha256'] == digest:
                if supported_url(record['url'], name):
                    return record['url']
    raise ValueError(f'No official source matches the verified hash of {name}')


def build_index(directory, entries):
    def index(item):
        name, digest = item
        path = directory / name
        if file_hash(path) != digest:
            raise ValueError(f'Wheel checksum mismatch: {name}')
        with requests.Session() as session:
            retry = Retry(total=4, backoff_factor=0.5, status_forcelist=(429, 500, 502, 503, 504))
            session.mount('https://', HTTPAdapter(max_retries=retry))
            url = official_url(session, name, digest)
        return name, {'url': url, 'sha256': digest, 'size': path.stat().st_size}

    with ThreadPoolExecutor(max_workers=2) as pool:
        records = dict(pool.map(index, entries.items()))
    tmp = directory / (INDEX + '.part')
    tmp.write_text(json.dumps(records, indent=2) + '\n', encoding='utf-8')
    tmp.replace(directory / INDEX)


def fetch_wheels(directory, entries):
    records = json.loads((directory / INDEX).read_text(encoding='utf-8'))
    if records.keys() != entries.keys():
        raise ValueError('Official wheel URLs and the verified checksum list cover different files')
    for name, digest in entries.items():
        record = records[name]
        if (record['sha256'] != digest or record['size'] <= 0 or not supported_url(record['url'], name)):
            raise ValueError(f'Invalid official wheel record: {name}')

    def fetch(item):
        name, record = item
        with requests.Session() as session:
            download_file(session, record['url'], directory / name, record['size'], record['sha256'])

    with ThreadPoolExecutor(max_workers=2) as pool:
        for _ in pool.map(fetch, records.items()):
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('index', 'fetch'))
    parser.add_argument('wheelhouse', type=Path)
    args = parser.parse_args()
    entries = read_checksums(args.wheelhouse)
    if args.phase == 'index':
        build_index(args.wheelhouse, entries)
    else:
        fetch_wheels(args.wheelhouse, entries)
    print(f'{args.phase}: {len(entries)} verified wheels', flush=True)


if __name__ == '__main__':
    main()
