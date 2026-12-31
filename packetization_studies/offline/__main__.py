"""Run one source-locked CPU study in an isolated Slurm snapshot."""
import argparse
import json
import os
from pathlib import Path

from packetization_studies.audit import digest
from . import PINS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="study", required=True)
    sub.add_parser("quota").add_argument("run")
    args = parser.parse_args()
    root = Path(os.environ["PACKET_ROOT"])
    if args.study == "quota":
        from .quota import run
        result = run(root, args.run)
    job = os.environ["SLURM_JOB_ID"]
    result.update(study=args.study, job=job, revision=os.environ["STUDY_REV"], pins=PINS)
    out = root / "jobs" / f"offline-{args.study}-{job}.json"
    with out.open("x", encoding="utf-8") as file:
        json.dump(result, file, allow_nan=False, sort_keys=True, indent=2)
        file.write("\n")
    print("SUMMARY", result.get("decision", result.get("matched_decodes")))
    print("ARCHIVE", out, out.stat().st_size, digest(out))


if __name__ == "__main__":
    main()
