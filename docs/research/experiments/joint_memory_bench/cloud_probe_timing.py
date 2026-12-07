import argparse
import json
from math import ceil, isfinite
from pathlib import Path


OPTIONS = "ABCDE"


def request_slack(times, decision, cache, cloud_seconds, downlink, period):
    """Measure raw-frame lifetime left at the first response upload opportunity."""
    if min(cache, period) <= 0 or min(downlink, cloud_seconds) < 0:
        raise ValueError("Cache and period must be positive and delays must be nonnegative")
    if len(times) != 4 or any(not isfinite(t) or t > decision for t in times):
        raise ValueError("Expected four causal capture times per contact sheet")
    phase = period - 1
    edge_ready = decision + cloud_seconds + downlink
    departure = phase + period * ceil((edge_ready - phase) / period)
    return [capture + cache - departure for capture in times]


def selected_position(choice):
    if choice not in tuple(OPTIONS):
        raise ValueError(f"Unknown candidate choice {choice!r}")
    return OPTIONS.index(choice)


def timing_rows(labels, probes, cache, sample_stride, downlink, period, cloud_seconds, visual=None):
    cases = {row["case"]: row for row in probes}
    if len(cases) != len(probes) or cases.keys() != labels.keys():
        raise ValueError("Probe and label cases must match one-to-one")
    for identifier, label in labels.items():
        candidate_hits = [*label["hit"], False]
        content = None if visual is None or identifier not in visual else [*visual[identifier], False]
        control = selected_position(label["control"])
        if len(candidate_hits) != 5 or control == 4 or (content is not None and len(content) != 5):
            raise ValueError(f"Invalid reference labels for {identifier}")
        for prompt, request in cases[identifier]["model"].items():
            elapsed = request["seconds"] if cloud_seconds is None else cloud_seconds
            slack = request_slack(label["times"], label["tick"] * sample_stride,
                                  cache, elapsed, downlink, period)
            eligible = [margin >= 0 for margin in slack] + [True]
            position = selected_position(request["choice"])
            raw = selected_position(request["raw"])
            scores = request.get("logits")
            ranked = None
            if scores is not None:
                if len(scores) != 5 or not all(isfinite(x) for x in scores):
                    raise ValueError(f"Expected five finite calibrated scores for {identifier}")
                ranked = max((i for i, valid in enumerate(eligible) if valid), key=scores.__getitem__)
            yield {"case": identifier, "prompt": prompt, "slack": slack,
                   "opportunity": any(candidate_hits),
                   "reachable": any(valid and hit for valid, hit in zip(eligible, candidate_hits, strict=True)),
                   "motion": candidate_hits[control] and eligible[control],
                   "raw": candidate_hits[raw] and eligible[raw],
                   "model": candidate_hits[position] and eligible[position],
                   "deadline_ranked": None if ranked is None else candidate_hits[ranked],
                   "content_model": None if content is None else content[position] and eligible[position],
                   "content_motion": None if content is None else content[control] and eligible[control],
                   "false_request": not any(candidate_hits) and position < 4 and eligible[position]}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description="Audit the timeliness of frozen cloud request predictions.")
    parser.add_argument("sealed", type=Path)
    parser.add_argument("probes", nargs="+", type=Path)
    parser.add_argument("--visual-labels", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-seconds", type=float, nargs="+", default=[12, 20, 30])
    parser.add_argument("--cloud-seconds", type=float, nargs="+", default=[0, 2, 8, 16])
    parser.add_argument("--sample-stride", type=float, default=2)
    parser.add_argument("--downlink", type=float, default=4)
    parser.add_argument("--uplink-period", type=int, default=4)
    args = parser.parse_args()
    labels = {row["case"]: row for row in read_json(args.sealed)}
    visual = None if args.visual_labels is None else read_json(args.visual_labels)
    results = []
    for path in args.probes:
        probe = read_json(path)
        for cache in args.cache_seconds:
            for latency in [*args.cloud_seconds, None]:
                rows = list(timing_rows(labels, probe["cases"], cache, args.sample_stride, args.downlink,
                                        args.uplink_period, latency, visual))
                results.append({"probe": path.stem, "cache": cache, "cloud_seconds": latency, "cases": rows})
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
