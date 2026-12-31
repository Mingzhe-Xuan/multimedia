import argparse
import os

from packetization.configs import root
from . import ASSETS, prepare

if not os.environ.get("SLURM_JOB_ID"):
    raise SystemExit("Use a Slurm job to verify and unpack.")
parser = argparse.ArgumentParser()
parser.add_argument("asset", choices=ASSETS)
parser.add_argument("sha256")
args = parser.parse_args()
result = prepare(root(), args.asset, args.sha256)
print("VERIFIED", result["archive"], result["sha256"], len(result["files"]))
