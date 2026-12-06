import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import shutil

import requests


FILES = {
    "config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json",
    "special_tokens_map.json", "added_tokens.json", "preprocessor_config.json",
    "processor_config.json", "chat_template.json", "chat_template.jinja",
}
CHUNK = 16 * 1024 * 1024


def download_part(url, dst, start, end, size):
    part = dst.with_name(f"{dst.name}.{start}.chunk")
    length = end - start + 1
    if part.is_file() and part.stat().st_size == length:
        return part
    temporary = part.with_suffix(".tmp")
    expected_range = f"bytes {start}-{end}/{size}"
    for attempt in range(3):
        try:
            with requests.get(url, headers={"Range": f"bytes={start}-{end}",
                                           "Accept-Encoding": "identity"},
                              timeout=(12, 40), stream=True) as response:
                if response.status_code != 206 or response.headers.get("Content-Range") != expected_range:
                    raise OSError(f"Unverified range at {start}: {response.status_code} "
                                  f"{response.headers.get('Content-Range')}")
                with temporary.open("wb") as output:
                    for data in response.iter_content(1024 * 1024):
                        output.write(data)
            if temporary.stat().st_size != length:
                raise OSError(f"Incomplete chunk at {start}")
            temporary.replace(part)
            print(f"{dst.parent.name}: acquired {start}-{end}", flush=True)
            return part
        except (OSError, requests.RequestException):
            if attempt == 2:
                raise


def digest(path):
    with path.open("rb") as contents:
        checksum = sha256()
        for data in iter(lambda: contents.read(1024 * 1024), b""):
            checksum.update(data)
        return checksum.hexdigest()


def download(base, name, destination, workers, revision):
    repo = f"HuggingFaceTB/{name}"
    response = requests.get(f"{base}/api/models/{repo}/revision/{revision}?blobs=true", timeout=(12, 30))
    response.raise_for_status()
    metadata = response.json()
    revision = metadata["sha"]
    release = f"{base}/{repo}/resolve/{revision}"
    folder = destination / name
    folder.mkdir(parents=True, exist_ok=True)
    files = {item["rfilename"]: item for item in metadata["siblings"]}
    for filename in sorted(FILES & files.keys()):
        target = folder / filename
        if target.is_file() and target.stat().st_size == files[filename]["size"]:
            continue
        response = requests.get(f"{release}/{filename}", timeout=(12, 30))
        response.raise_for_status()
        if len(response.content) != files[filename]["size"]:
            raise OSError(f"Incomplete {filename}")
        target.write_bytes(response.content)
    weight = folder / "model.safetensors"
    info = files[weight.name]
    expected = info["lfs"]["sha256"]
    size = info["size"]
    if not weight.is_file() or weight.stat().st_size != size or digest(weight) != expected:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            tasks = [
                pool.submit(download_part, f"{release}/{weight.name}", weight, start,
                            min(start + CHUNK, size) - 1, size)
                for start in range(0, size, CHUNK)
            ]
            parts = [task.result() for task in tasks]
        temporary = weight.with_suffix(".assembling")
        with temporary.open("wb") as output:
            for part in parts:
                with part.open("rb") as source:
                    shutil.copyfileobj(source, output, 1024 * 1024)
        if temporary.stat().st_size != size or digest(temporary) != expected:
            raise OSError("Model SHA-256 or byte length failed")
        temporary.replace(weight)
        for part in parts:
            part.unlink()
    (folder / "revision.txt").write_text(revision + "\n", encoding="ascii")
    print(f"Verified {repo} {revision}: {size} bytes SHA-256 {expected}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Acquire pinned model files with verified byte ranges.")
    parser.add_argument("destination", type=Path)
    parser.add_argument("model", choices=("SmolVLM-256M-Instruct", "SmolVLM-500M-Instruct"))
    parser.add_argument("--base", default="https://hf-mirror.com")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--revision", default="main")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    download(args.base.rstrip("/"), args.model, args.destination, args.workers, args.revision)


if __name__ == "__main__":
    main()
