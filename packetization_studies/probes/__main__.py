"""A single, versioned diagnostic on explicitly selected development inputs."""
import argparse
import importlib
import json
import os
import tarfile
import time

import numpy as np
import torch

from packetization.benchmark.cli import allocate, lock_metadata
from packetization.configs import root, GRACE_VERSION
from packetization.datasets import digest
from . import Source, DESIGN


def write(folder, meta, summary, arrays):
    if not arrays or not all(isinstance(a, np.ndarray) and a.dtype.kind in "biufUS"
                             and a.size and (a.dtype.kind != "f" or np.isfinite(a).all())
                             for a in arrays.values()):
        raise ValueError("invalid diagnostic arrays")
    mat = folder / "controls.npz"
    np.savez_compressed(mat, **arrays)
    meta.update(sha256=digest(mat), shape={k: list(v.shape) for k, v in arrays.items()})
    (folder / "summary.json").write_text(
        json.dumps(dict(metadata=meta, findings=summary), sort_keys=True, allow_nan=False),
        encoding="utf-8")
    archive = folder / "controls.tar.gz"
    with tarfile.open(archive, "x:gz") as out:
        for name in ("summary.json", "controls.npz"):
            out.add(folder / name, arcname=name)
    print("ARCHIVE", archive, archive.stat().st_size, digest(archive), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=(
        "interaction", "order", "coupling", "drift", "support", "width", "breadth", "regions", "spectrum", "focal", "lifeline", "sequence", "lifecases", "spatial", "recover", "compass", "checker", "phase", "complement", "variance", "refresh", "history", "branches", "moments", "neighbor", "transport", "edges", "pulse", "decision", "twins", "decision_rev", "gain", "gainlock", "area", "boundary", "texture", "textures", "carry", "symbols"))
    experiment = parser.parse_args().experiment
    start = time.monotonic()
    job = os.environ["SLURM_JOB_ID"]
    rev = os.environ["PACKET_REV"]
    folder = allocate(root() / "reports", experiment, job)
    control = importlib.import_module("." + experiment, package=__package__)
    source = Source(root())
    items = source.items[:control.SOURCES]
    meta = lock_metadata(root(), rev, DESIGN, (), items, source.codec.model_sha)
    meta.update(job=job, upstream=GRACE_VERSION, experiment=experiment,
                gpu=torch.cuda.get_device_name(), torch=str(torch.__version__))
    with torch.no_grad():
        arrays = control.measure(source)
    arrays.update(samples=np.array([p.name for p, _ in items]))
    summary = control.summarize(arrays)
    meta.update(seconds=time.monotonic()-start, peak_bytes=torch.cuda.max_memory_allocated())
    print("SUMMARY", summary["decision"], flush=True)
    write(folder, meta, summary, arrays)


if __name__ == "__main__":
    main()
