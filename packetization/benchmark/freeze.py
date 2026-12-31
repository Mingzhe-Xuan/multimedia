"""Prepare one exact held-out run manifest on a CPU node without loading the codec."""
import os

from packetization.codecs import model_files
from packetization.configs import root
from packetization.datasets import digest, samples
from .cli import allocate, lock_metadata, parse
from .report import write_json


def freeze(base, job, revision, argv=None):
    args, names, design = parse(argv, freezing=True)
    chosen = samples(base, design.codec, design.split)
    _, model_sha = model_files(base, design.codec)
    meta = lock_metadata(base, revision, design, names, chosen, model_sha)
    folder = allocate(base / "locks", args.run_id, job)
    path = folder / "lock.json"
    write_json(path, meta)
    return path


if __name__ == "__main__":
    result = freeze(root(), os.environ["SLURM_JOB_ID"], os.environ["PACKET_REV"])
    print("LOCK", result, digest(result), flush=True)
