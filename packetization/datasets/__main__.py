import argparse
import os

from packetization.configs import root
from . import ASSETS, prepare
from .assemble import assemble

if not os.environ.get("SLURM_JOB_ID"):
    raise SystemExit("Use a Slurm job to verify and unpack.")
parser = argparse.ArgumentParser()
parser.add_argument("asset", choices=ASSETS)
parser.add_argument("sha256")
parser.add_argument("--segments", action="store_true")
args = parser.parse_args()
result = (assemble if args.segments else prepare)(root(), args.asset, args.sha256)
print("VERIFIED", result["archive"], result["sha256"], len(result["files"]))
