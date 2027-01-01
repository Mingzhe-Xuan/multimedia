"""Slurm-only external paired replay, with no held-out GRACE data access."""
import hashlib
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from packetization.configs import root, VERSION
from packetization.datasets import digest
from packetization.metrics.quality import Quality, mse
from packetization.network import derive_seed
from packetization_studies.audit import require
from packetization_studies.probes import Source, clean_error
from packetization_studies.probes.decision import tree_maps

from . import CHANNELS, DATASETS, METHODS, N, R, events, fit, predict, training


def selection(base):
    items = []
    names = set()
    for dataset in DATASETS:
        folder = base/dataset
        if dataset != "StreamingBench":
            folder = folder/"videos"
        pattern = "sample_*_real.mp4" if dataset == "StreamingBench" else "*.mp4"
        pool = [p for p in folder.glob(pattern) if p.stem not in names]
        order = sorted(pool, key=lambda p: hashlib.sha256(
            f"external-v1/{dataset}/{p.name}".encode()).digest())
        require(len(order) >= N, dataset)
        items.append([(dataset, p) for p in order[:N]])
        names.update(p.stem for p in order[:N])
    return [item for group in zip(*items) for item in group]


def evaluate(codec, frames, q, model, sha):
    clean = np.array([clean_error(f) for f in frames])
    ev = events(sha)
    maps, attrs = zip(*(tree_maps(frame, t, 0) for t, frame in enumerate(frames)))
    feature = np.stack([a["feature"] for a in attrs])
    actions = predict(model, feature)
    result = np.zeros((len(CHANNELS), len(METHODS), R, 15, 2))
    result[..., 0] = np.inf
    for start in (0, 5, 10):
        initial = codec.initial if not start else frames[start-1].clean
        ids = [torch.tensor(a, device=initial.device, dtype=torch.long)
               for a in maps[start:start+5]]
        for t in range(start, start+5):
            f = frames[t]
            ref = frames[t-1].clean if t else initial
            full = codec.decode(f, torch.ones_like(f.encoded.code, dtype=torch.bool), True, ref)
            require(float((full-f.clean).abs().max()) <= 1e-5, "clean path")
        for c, channel in enumerate(ev):
            for r, bits in enumerate(channel):
                parents = {(): initial}
                for t in range(start, start+5):
                    f = frames[t]
                    keep = torch.tensor(bits[t, :10], device=initial.device)[ids[t-start]]
                    children = {}
                    values = {}
                    for j, actions_j in enumerate(actions):
                        key = tuple(actions_j[start:t+1])
                        if key not in children:
                            ref = parents[key[:-1]]
                            y = None if ref is None else codec.decode(
                                f, keep[key[-1]], bool(bits[t, 10]), ref)
                            if y is not None:
                                v = q.ssim(f.original.float()[None], y.float()[None], data_range=1.)
                                pair = torch.stack([mse(f.original, y), v]).tolist()
                                if np.isfinite(pair).all():
                                    values[key] = pair
                                else:
                                    y = None
                            children[key] = y
                        if key in values:
                            result[c, j, r, t] = values[key]
                    parents = children
    return dict(clean=clean, events=ev, feature=feature, actions=actions,
                mse=result[..., 0], ssim=result[..., 1],
                layout=np.array([a["layout_sha"] for a in attrs]))


@torch.no_grad()
def main():
    job = os.environ["SLURM_JOB_ID"]
    rev = os.environ["PACKET_REV"]
    out = root()/"reports"/("external-"+job)
    out.mkdir(exist_ok=False)
    features, labels, meta = training(root())
    model = fit(features, labels)
    source = Source(root())
    require(source.codec.model_sha == meta["model_sha"], "model changed")
    quality = Quality()
    selected = selection(Path("/data/xmz/muse_reproduction/datasets"))
    config = dict(job=job, rev=rev, model=model, model_sha=source.codec.model_sha,
                  channels=CHANNELS, methods=METHODS, repeats=R,
                  names=[(d, p.name) for d, p in selected])
    (out/"lock.json").write_text(json.dumps(config, allow_nan=False))
    print("LOCK", digest(out/"lock.json"))
    seen = {item["source_sha"] for item in meta["inputs"]}
    for i, (dataset, p) in enumerate(selected):
        start = time.monotonic()
        sha = digest(p)
        require(sha not in seen, "duplicate media")
        seen.add(sha)
        seed = derive_seed(VERSION, "encoder", sha)
        np.random.seed(seed % 2**32)
        torch.manual_seed(seed)
        random.seed(seed)
        frames = source.codec.encode(p)
        row = evaluate(source.codec, frames, quality, model, sha)
        row.update(dataset=dataset, sample=p.name, sha=sha)
        part = out/f"{i:03d}.part"
        with part.open("xb") as file:
            np.savez_compressed(file, **row)
        part.rename(part.with_suffix(".npz"))
        print("DONE", i, dataset, p.name, round(time.monotonic()-start, 2))
        del frames, row
    print("COMPLETE", job)


if __name__ == "__main__":
    main()
