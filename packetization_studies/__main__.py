"""Run on the CPU through Slurm after the individual report jobs finish."""
import argparse
import json
import os
from pathlib import Path

from .audit import audit, digest, load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--main", type=Path, required=True)
    parser.add_argument("--diagnostics", nargs=7, type=Path, required=True)
    args = parser.parse_args()
    result = audit(load(args.main), [load(x) for x in args.diagnostics], args.sources)
    result["revision"] = os.environ["STUDY_REV"]
    result["job"] = os.environ["SLURM_JOB_ID"]
    out = Path(os.environ["PACKET_ROOT"]) / "jobs" / f"strata-{result['job']}.json"
    with out.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    print("P3", result["primary"]["winner"], result["primary"]["oracle"])
    print("SUMMARY", out, digest(out))


if __name__ == "__main__":
    main()
