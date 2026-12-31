"""Read only complete jobs and export a small lossless results archive."""
import argparse
import os
import re
import tarfile

import numpy as np

from packetization.benchmark.cli import allocate
from packetization.benchmark.report import write_json
from packetization.configs import root
from packetization.datasets import digest
from . import combine, compare

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--runs", required=True, nargs="+")
parser.add_argument("--run-id", default="analysis")
parser.add_argument("--candidate")
parser.add_argument("--extra", default="")
parser.add_argument("--channels")
args = parser.parse_args()
if not all(re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*-[0-9]+", x) for x in args.runs):
    raise ValueError("use only job output IDs")
if not args.candidate and (args.channels or args.extra):
    raise ValueError("an explicit candidate is required for a scoped comparison")
base = root()
dest = allocate(base / "reports", args.run_id, os.environ["SLURM_JOB_ID"])
p, arrays, report = combine([base / "runs" / name for name in args.runs])
if args.candidate:
    compare(p, arrays, report, args.candidate, tuple(filter(None, args.extra.split(","))),
            args.channels.split(",") if args.channels else None)
np.savez_compressed(dest / "matrix.npz", **arrays)
report["matrix_sha256"] = digest(dest / "matrix.npz")
write_json(dest / "results.json", report)
archive = dest / "audit.tar.gz"
with tarfile.open(archive, "x:gz") as out:
    for filename in ("matrix.npz", "results.json"):
        out.add(dest / filename, arcname=filename)
print("AUDITED", report["rows"], report["score"], report.get("comparison"), flush=True)
print("ARCHIVE", archive, archive.stat().st_size, digest(archive), flush=True)
