"""Assemble verified transport segments without modifying a resumable source."""
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

from . import ASSETS, digest, prepare


def combine(folder, filename, expected, segments):
    if filename not in ASSETS.values() or not segments or not re.fullmatch("[0-9a-f]{64}", expected):
        raise ValueError("invalid transport manifest")
    for i, (file, size, sha) in enumerate(segments):
        if (file != filename + (f".part{i}" if i else "") or type(size) is not int or size < 1
                or not re.fullmatch("[0-9a-f]{64}", sha)):
            raise ValueError("invalid segment")
    target = folder / filename
    if target.exists():
        if digest(target) != expected:
            raise ValueError("published file differs")
        return target
    fd, name = tempfile.mkstemp(prefix=filename + ".", dir=folder)
    staging = Path(name)
    try:
        with os.fdopen(fd, "wb") as writer:
            for i, (file, size, sha) in enumerate(segments):
                source = folder / (file + ".upload")
                # The initial transfer can extend beyond the first segment.
                with source.open("rb") as f:
                    remaining = size
                    h = hashlib.sha256()
                    while remaining:
                        block = f.read(min(remaining, 1024**2))
                        if not block:
                            raise ValueError(f"short segment {source.name}")
                        writer.write(block)
                        h.update(block)
                        remaining -= len(block)
                    if i and f.read(1):
                        raise ValueError(f"unexpected trailing bytes in {file}")
                if h.hexdigest() != sha:
                    raise ValueError(f"segment SHA-256 differs: {file}")
        if digest(staging) != expected:
            raise ValueError("whole-file SHA-256 differs")
        if os.name == "nt":
            staging.rename(target)
        else:
            os.link(staging, target)
    finally:
        staging.unlink(missing_ok=True)
    return target


def assemble(root, name, expected):
    manifest = json.loads(Path(__file__).with_name("segments.json").read_text())
    filename = ASSETS[name]
    combine(root / "inputs", filename, expected, manifest[filename])
    return prepare(root, name, expected)
