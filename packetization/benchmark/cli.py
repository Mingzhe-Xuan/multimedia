"""Single strategy argument, single output namespace, no in-place public edits."""
import argparse
from dataclasses import asdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import re
import time

import numpy as np
import torch

from packetization.codecs import build
from packetization.configs import (Design, GRACE_VERSION, REPEATS, RESICOMP_VERSION,
                                   VERSION, root)
from packetization.datasets import digest, samples
from packetization.metrics.quality import Quality
from packetization.network import CONTROLS, PRIMARY, derive_seed
from packetization.strategies import Strategy, baselines
from . import evaluate_sample
from .report import read_rows, summarize, write_json


def parse(argv=None, *, freezing=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", required=True)
    parser.add_argument("--codec", choices=("grace", "resicomp"), default="grace")
    parser.add_argument("--split", choices=REPEATS, default="dev")
    parser.add_argument("--mode", choices=("primary", "smoke", "diagnostic"), default="primary")
    parser.add_argument("--protocol", default=VERSION, choices=[VERSION])
    parser.add_argument("--model")
    parser.add_argument("--packets", type=int, default=10)
    parser.add_argument("--channels")
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--run-id", default="packet")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--lock", type=Path)
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}", args.run_id):
        raise ValueError("invalid run ID")
    public = baselines.NAMES if args.codec == "grace" else baselines.SPATIAL
    names = public if args.strategy == "public" else tuple(args.strategy.split(","))
    if (not names or len(set(names)) != len(names) or
            any(n not in public and not re.fullmatch(r"idea_[0-9]{3,}", n) for n in names)):
        raise ValueError("unknown, duplicate or incompatible strategy")
    smoke = args.mode == "smoke"
    if args.start < 0 or (args.limit is not None and args.limit < 1):
        raise ValueError("bad sample bounds")
    if args.mode == "primary" and (args.limit is not None or args.start):
        raise ValueError("primary runs require the complete split")
    channels = (*CONTROLS, "iid20", "EP4") if smoke else PRIMARY
    repeats = 1 if smoke else REPEATS[args.split]
    if smoke:
        if args.channels or args.repeats is not None or args.packets != 10:
            raise ValueError("smoke controls are fixed")
        args.limit = args.limit or 1
    if freezing and (args.split != "test" or args.lock is not None):
        raise ValueError("freeze requires --split test and no input lock")
    if args.split == "test" and not args.lock and not freezing:
        raise ValueError("held-out split requires a preregistered final lock")
    if args.split != "test" and args.lock:
        raise ValueError("locks apply only to the held-out split")
    design = Design(args.codec, args.split, args.packets,
                    args.model or ("2048" if args.codec == "grace" else "0.0017"),
                    args.repeats if args.repeats is not None else repeats,
                    tuple(args.channels.split(",")) if args.channels else channels, args.mode)
    design.check()
    return args, names, design


def module_hash(name=None):
    pkg = Path(__file__).resolve().parents[1]
    folder = pkg if name is None else pkg / "strategies" / name
    out = hashlib.sha256()
    files = 0
    relevant = {".py", ".c", ".sh", ".json", ".toml", ".yaml", ".yml"}
    for path in sorted(p for p in folder.rglob("*") if p.suffix in relevant and p.is_file()):
        rel = path.relative_to(pkg)
        if name is None and any(piece.startswith("idea_") for piece in rel.parts):
            continue
        if rel.parts[0] == "tests":
            continue
        out.update(rel.as_posix().encode() + b"\0")
        out.update(path.read_bytes().replace(b"\r\n", b"\n"))
        files += 1
    if not files:
        raise ValueError(f"missing source: {folder}")
    return out.hexdigest()


def allocate(parent, run_id, job_id):
    if not re.fullmatch("[0-9]+", job_id) or not re.fullmatch("[A-Za-z][A-Za-z0-9_-]{0,63}", run_id):
        raise ValueError("unsafe run path")
    folder = parent / f"{run_id}-{job_id}"
    folder.mkdir(parents=True, exist_ok=False)
    return folder


def lock_metadata(base, revision, d, names, chosen, model_sha):
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("unresolved Git revision")
    return dict(protocol=VERSION, revision=revision, code_sha=module_hash(),
                strategy_shas={n: module_hash(n) for n in names if n.startswith("idea_")},
                design=asdict(d), strategies=names, model_sha=model_sha,
                inputs=[dict(sample=p.name, source_sha=sha) for p, sha in chosen],
                environment_sha=digest(base / "env.freeze"))


def check_lock(path, meta):
    keys = ("revision", "protocol", "design", "strategies", "inputs", "model_sha",
            "code_sha", "strategy_shas", "environment_sha")
    expected = json.loads(json.dumps({k: meta[k] for k in keys}))
    if not path.is_file() or json.loads(path.read_text()) != expected:
        raise ValueError("evaluation does not match the precommitted final lock")


def main(argv=None):
    args, names, d = parse(argv)
    base = root()
    job = os.environ["SLURM_JOB_ID"]
    revision = os.environ["PACKET_REV"]
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("unresolved Git revision")
    folder = allocate(base / "runs", args.run_id, job)
    print("OUTPUT", folder, flush=True)
    start = time.monotonic()
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    chosen = samples(base, d.codec, d.split)[args.start:][:args.limit]
    if not chosen or (args.limit is not None and len(chosen) != args.limit):
        raise ValueError("bad split range")
    strategies = [Strategy(name) for name in names]
    codec = build(base, d)
    meta = lock_metadata(base, revision, d, names, chosen, codec.model_sha)
    if d.split == "test":
        check_lock(args.lock, meta)
        meta["lock_sha"] = digest(args.lock)
    meta.update(job=job, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                upstream=GRACE_VERSION if d.codec == "grace" else RESICOMP_VERSION)
    write_json(folder / "meta.json", meta)
    metric = Quality(d.split == "test")
    audits = {}
    with torch.no_grad(), gzip.open(folder / "records.jsonl.gz", "xt", encoding="utf-8",
                                   compresslevel=3) as f:
        for path, sha in chosen:
            if digest(path) != sha:
                raise ValueError("source file changed")
            seed = derive_seed(VERSION, "encoder", sha)
            np.random.seed(seed % 2**32)
            torch.manual_seed(seed)
            random.seed(seed)
            audit = audits.setdefault(path.name, {}) if d.run == "smoke" else None
            for row in evaluate_sample(d, strategies, codec, metric, path, sha, audit):
                f.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
            if audit is not None and set(audit) != {"codec", "intact", "loss"}:
                raise RuntimeError("incomplete real-model audit")
            f.flush()
            print("SAMPLE", path.name, round(time.monotonic()-start, 2), flush=True)
    report, _ = summarize(meta, read_rows(folder))
    write_json(folder / "report.json", report)
    if d.run == "smoke" and any(report["failures"].values()):
        raise RuntimeError("decoder failure during smoke")
    complete = dict(files={name: digest(folder / name) for name in
                           ("meta.json", "records.jsonl.gz", "report.json")},
                    audit=audits, seconds=time.monotonic()-start,
                    peak_gpu_bytes=torch.cuda.max_memory_allocated(), job=job, revision=revision)
    write_json(folder / "complete.json", complete)
    print("VERIFIED", report["n_rows"], json.dumps(report["score"]), "AUDIT", audits, flush=True)
