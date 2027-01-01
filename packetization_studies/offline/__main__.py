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
    sub.add_parser("prefix")
    sub.add_parser("cutpoint")
    sub.add_parser("sequencer")
    sub.add_parser("regret")
    sub.add_parser("twfit")
    sub.add_parser("switch")
    sub.add_parser("frontier")
    sub.add_parser("zero_prefix")
    sub.add_parser("direction")
    args = parser.parse_args()
    root = Path(os.environ["PACKET_ROOT"])
    if args.study == "quota":
        from .quota import run
        result = run(root, args.run)
    job = os.environ["SLURM_JOB_ID"]
    pins = ["coupling-650"]
    if args.study == "prefix":
        from .prefix import run
        pins.append("support-652")
        result = run(root, job)
    if args.study == "cutpoint":
        from .cutpoint import run
        pins = ["support-652"]
        result = run(root)
    if args.study == "sequencer":
        from .sequencer import run
        pins = ["support-652","focal-668","sequence-670"]
        result = run(root)
    if args.study == "regret":
        from .regret import run
        pins = ["variance-680","support-652"]
        result = run(root)
    if args.study == "twfit":
        from .twfit import run
        pins = ["twins-709","support-652"]
        result = run(root)
    if args.study == "switch":
        from .switch import run
        pins = ["decision-706","decision_rev-708","support-652"]
        result = run(root, job)
    if args.study == "frontier":
        from .frontier import run
        pins = ["boundary-733","width-653","support-652"]
        result = run(root, job)
    if args.study == "zero_prefix":
        from .zero_prefix import run
        pins = ["decision-706","decision_rev-708","support-652"]
        result = run(root)
    if args.study == "direction":
        from .direction import run
        pins = ["decision-706","decision_rev-708","support-652","texture-734","textures-740"]
        result = run(root, job)
    result.update(study=args.study, job=job, revision=os.environ["STUDY_REV"],
                  pins={k: PINS[k] for k in pins})
    out = root / "jobs" / f"offline-{args.study}-{job}.json"
    with out.open("x", encoding="utf-8") as file:
        json.dump(result, file, allow_nan=False, sort_keys=True, indent=2)
        file.write("\n")
    print("SUMMARY", result.get("decision", result.get("matched_decodes")))
    print("ARCHIVE", out, out.stat().st_size, digest(out))


if __name__ == "__main__":
    main()
