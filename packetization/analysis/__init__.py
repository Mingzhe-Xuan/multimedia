"""Independent receiver replay and matched, cross-job statistics."""
from functools import lru_cache
import hashlib
import json

import numpy as np

from packetization.benchmark.cli import module_hash
from packetization.benchmark.plan import public_seed
from packetization.benchmark.report import panel, read_run, read_rows
from packetization.datasets import digest
from packetization.metrics import Panel
from packetization.strategies import Spec, Strategy, baselines, validate
from .exposure import diagnose


@lru_cache(maxsize=8192)
def replay_layout(method, geometry, k, frame, channel, header):
    seed = public_seed(k, frame)
    spec = Spec(geometry, k, seed, frame, channel)
    strategy = Strategy(method)
    ids = validate(spec, strategy.layout(spec, bytes.fromhex(header)))
    return hashlib.sha256(ids.astype("<i4", copy=False).tobytes()).hexdigest()


def audit_layout(row, k):
    geometry = tuple(tuple(dim) for dim in row["geometry"])
    if row["public_seed"] != public_seed(k, row["frame"]):
        raise ValueError("wrong public seed")
    method = row["strategy"]
    # Only the common fixed rules ignore the channel. The cache never uses
    # the purported layout hash, source identity, latent or erased payloads.
    channel = row["channel"] if method not in baselines.NAMES else "clean"
    identity = replay_layout(method, geometry, k, row["frame"], channel, row["header"])
    if identity != row["layout"]:
        raise ValueError("receiver-only reconstruction failed")


def compatible(first, other):
    for key in ("protocol", "design", "inputs", "upstream", "model_sha", "environment_sha",
                "torch", "gpu", "code_sha"):
        if first[key] != other[key]:
            raise ValueError(f"mismatched {key}")
    if first["job"] == other["job"]:
        raise ValueError("duplicate Slurm job")


def indexed_arrays(folder, meta, matrix):
    p = panel(meta)
    arrays = {key: np.full(matrix.shape, np.nan, dtype=np.float64)
              for key in ("mse", "psnr", "ssim", "bpp", "lpips", "selection_ms", "receive_ms",
                          "selector_bytes", "crop_mse")}
    arrays["passed"] = (matrix == 100)
    clean = np.full(matrix.shape[1:], np.nan, dtype=np.float64)
    masks = np.zeros(matrix.shape[1:], dtype=np.uint64)
    fingerprints = {m: hashlib.sha256() for m in p.methods}
    packets = meta["design"]["packets"]
    if packets > 63:
        raise ValueError("compact archive supports up to 63 data packets")
    for row in read_rows(folder):
        audit_layout(row, packets)
        m = row["strategy"]
        idx = (p.methods.index(m), p.samples.index(row["sample"]), p.channels.index(row["channel"]),
               row["repeat"], row["frame"] - 1)
        for field, data in arrays.items():
            if field != "passed" and row.get(field) is not None:
                data[idx] = row[field]
        clean[idx[1:]] = row["clean_mse"]
        masks[idx[1:]] = int(row["events"], 2)
        semantic = {k: v for k, v in row.items() if k not in ("selection_ms", "receive_ms")}
        fingerprints[m].update(json.dumps(semantic, sort_keys=True, allow_nan=False).encode())
    return arrays, clean, masks, {m: h.hexdigest() for m, h in fingerprints.items()}


def combine(folders):
    """Share no data with the sender. Exact repeats can validate determinism."""
    if not folders:
        raise ValueError("empty run list")
    reference = None
    methods = {}
    jobs = {}
    evidence = {}
    signatures = {}
    replicate = {}
    aux = {}
    errors = {}
    clean, events = None, None
    for folder in folders:
        meta, summary, matrix = read_run(folder)
        if meta["code_sha"] != module_hash():
            raise ValueError("use the frozen evaluation implementation")
        for name, sha in meta["strategy_shas"].items():
            if module_hash(name) != sha:
                raise ValueError("strategy has changed")
        if reference is None:
            reference = meta
        else:
            compatible(reference, meta)
        if meta["job"] in jobs:
            raise ValueError("duplicate job")
        jobs[meta["job"]] = folder.name
        complete = json.loads((folder / "complete.json").read_text())
        if complete["job"] != meta["job"] or complete["revision"] != meta["revision"]:
            raise ValueError("provenance mismatch")
        evidence[folder.name] = dict(revision=meta["revision"], job=meta["job"],
                                     sha256=digest(folder / "complete.json"),
                                     files=complete["files"], seconds=complete["seconds"],
                                     audit=complete["audit"], strategy_shas=meta["strategy_shas"])
        arrays, truth, bits, fps = indexed_arrays(folder, meta, matrix)
        if clean is not None and (not np.array_equal(truth, clean) or not np.array_equal(bits, events)):
            raise ValueError("cross-job pairing failure")
        clean, events = truth, bits
        for i, name in enumerate(meta["strategies"]):
            if name in methods:
                if signatures[name] != fps[name]:
                    raise ValueError(f"non-reproducible run: {name}")
                replicate.setdefault(name, []).append(meta["job"])
            else:
                methods[name] = {k: v[i] for k, v in arrays.items()}
                signatures[name] = fps[name]
                aux[name] = summary["auxiliary"][name]
                errors[name] = summary["failures"][name]
    base = panel(reference)
    p = Panel(tuple(methods), base.samples, base.channels, base.repeats, base.frames)
    arrays = {k: np.stack([data[k] for data in methods.values()])
              for k in next(iter(methods.values()))}
    arrays.update(clean_mse=clean, events=events, methods=np.array(p.methods),
                  samples=np.array(p.samples), channels=np.array(p.channels))
    scores = arrays["passed"].astype(float) * 100
    report = p.summary(scores)
    report["exposure"] = diagnose(p, arrays, reference["design"])
    report.update(design=reference["design"], sources=reference["inputs"], methods=p.methods,
                  protocol=reference["protocol"], code_sha=reference["code_sha"],
                  environment_sha=reference["environment_sha"], model_sha=reference["model_sha"],
                  upstream=reference["upstream"], gpu=reference["gpu"], evidence=evidence,
                  auxiliary=aux, failures=errors, repeats_verified=replicate,
                  outcome_hash=signatures, observed_event_loss=summary["observed_event_loss"],
                  event_profiles=summary["event_profiles"], rows=int(scores.size))
    return p, arrays, report


def compare(p, arrays, report, candidate, extra=(), scope=None):
    common = baselines.NAMES if report["design"]["codec"] == "grace" else baselines.SPATIAL
    opponents = (*common, *extra)
    if set(p.methods) != {candidate, *opponents} or candidate in opponents:
        raise ValueError("compare requires a single candidate and all relevant baselines")
    points = arrays["passed"].astype(float) * 100
    selected = tuple(scope or p.channels)
    report["scope"] = selected
    report["comparison"] = p.compare(points, candidate, opponents, selected)
    report["channel_comparisons"] = {
        ch: p.compare(points, candidate, opponents, [ch]) for ch in p.channels
    }
    other = [ch for ch in p.channels if ch not in selected]
    if other:
        report["out_of_scope"] = p.compare(points, candidate, opponents, other)
    indices = [p.methods.index(n) for n in opponents]
    others = Panel(tuple(opponents), p.samples, p.channels, p.repeats, p.frames)
    report["baselines_only"] = others.summary(points[indices])
    return report
