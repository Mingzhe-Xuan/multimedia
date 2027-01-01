"""Slurm-only cross-codec training and paired external replay."""
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

from packetization.codecs import deterministic_inference
from packetization.configs import root, VERSION
from packetization.datasets import digest
from packetization.metrics.quality import Quality
from packetization.network import derive_seed
from packetization_studies.audit import require
from packetization_studies.external import CHANNELS, R, events, fit
from packetization_studies.external.report import LOCK
from packetization_studies.offline import load_controls
from packetization_studies.probes import source_list
from packetization_studies.probes.decision import PATHS
from . import NAMES, WEIGHTS, actions, layouts
from .adapters import Grace, SSF
from .dcvc import DCVC


def encode(codec, path, sha):
    require(digest(path) == sha, "media changed")
    seed = derive_seed(VERSION, "encoder", sha)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    random.seed(seed)
    frames = codec.encode(path)
    require(len(frames) == 15, "clip length")
    ref = getattr(codec, "start", codec.initial[None])
    for f in frames:
        ones = torch.ones((1, sum(a.size for a in f.planes)), dtype=torch.bool, device="cuda")
        y = codec.batch(f, ones, ones[:, 0], ref)
        ref = getattr(f, "state", f.clean[None])
        if isinstance(ref, dict):
            f.diff = max(float((y[k]-v).abs().max()) for k, v in ref.items())
        else:
            f.diff = float((y-ref).abs().max())
        require(f.diff <= 1e-5, f"clean decode {f.diff}")
    return frames


def replay(codec, frames, ev, quality, model=None):
    dev = model is None
    maps, z, labels = zip(*(layouts(f, t, dev) for t, f in enumerate(frames)))
    z = np.stack(z)
    seq = np.tile(PATHS, (1, 3)) if dev else actions(model, z)
    device = codec.initial.device
    loss = torch.tensor(ev.reshape(-1, 15, 11), device=device)
    n = len(loss)
    if dev:
        seq = np.vstack([seq, 2*seq])
    clean = np.array([float((f.original-f.clean.clamp(0, 1)).square().mean()) for f in frames])
    require(np.isfinite(clean).all() and clean.min() > 0, "clean error")
    scores = np.empty((n, len(seq), 15, 2))
    for start in (0, 5, 10):
        initial = frames[start-1].clean if start else codec.initial
        parents = {(): 0}
        states = initial[None].expand(n, *initial.shape)
        multi = hasattr(codec, "start")
        if multi:
            initial = frames[start-1].state if start else codec.start
            states = {k: None if v is None else v.expand(n, -1, -1, -1) for k, v in initial.items()}
        for t in range(start, start+5):
            f = frames[t]
            ids = torch.tensor(maps[t], dtype=torch.long, device=device)
            keys = [tuple(a) for a in seq[:, start:t+1]]
            unique = dict.fromkeys(keys)
            prior = torch.tensor([parents[k[:-1]] for k in unique], device=device)
            arm = torch.tensor([k[-1] for k in unique], device=device)
            idx = torch.arange(n, device=device).repeat(len(unique))
            keep = loss[idx, t, :10].gather(1, ids[arm.repeat_interleave(n)])
            rows = prior.repeat_interleave(n)*n+idx
            decoded = []
            values = []
            size = 6 if multi else 24
            for i in range(0, len(idx), size):
                sl = slice(i, i+size)
                if multi:
                    refs = {k: None if v is None else v[rows[sl]] for k, v in states.items()}
                else:
                    refs = states[rows[sl]]
                output = codec.batch(f, keep[sl], loss[idx[sl], t, 10], refs)
                decoded.append(output)
                y = (output["ref_frame"] if multi else output).float().clamp(0, 1)
                x = f.original.float()[None].expand_as(y)
                e = (x-y).square().mean((1, 2, 3))
                s = torch.zeros_like(e) if dev else quality.ssim(
                    x, y, data_range=1., size_average=False)
                values.append(torch.stack([e, s], -1))
            if multi:
                states = {k: torch.cat([x[k] for x in decoded]) for k in decoded[0]}
            else:
                states = torch.cat(decoded)
            parents = {k: i for i, k in enumerate(unique)}
            v = torch.cat(values).view(-1, n, 2).cpu().numpy()
            scores[:, :, t] = v[[parents[k] for k in keys]].transpose(1, 0, 2)
    require(np.isfinite(scores).all(), "nonfinite score")
    if dev:
        passed = (scores[..., 0] <= 2*clean).reshape(n, 2, 32, 3, 5)
        return z, passed.transpose(3, 1, 0, 2, 4).reshape(3, 2*n, 32, 5)
    data = scores.reshape(len(CHANNELS), R, len(seq), 15, 2).transpose(0, 2, 1, 3, 4)
    return dict(actions=seq, feature=z, clean=clean, mse=data[..., 0], ssim=data[..., 1],
                events=ev, selector=np.array(labels), geometry=frames[0].geometry,
                diff=[f.diff for f in frames], rate=[f.rate for f in frames],
                pixels=hashlib.sha256(torch.stack([f.original for f in frames]).cpu().numpy().tobytes()).hexdigest())


@torch.no_grad()
def main():
    name = sys.argv[1]
    job = os.environ["SLURM_JOB_ID"]
    ref = root()/"reports/external-756"
    require(digest(ref/"lock.json") == LOCK, "reference")
    names = json.loads((ref/"lock.json").read_text())["names"]
    out = root()/"reports"/("cross-"+job)
    out.mkdir(exist_ok=False)
    deterministic_inference()
    train = source_list(root())
    meta, a = load_controls(root(), "decision-706")
    require([sha for _, sha in train] == [x["source_sha"] for x in meta["inputs"]], "train")
    adapter = DCVC if name == "dcvc" else SSF if name.startswith("ssf") else Grace
    codec = adapter(root(), name)
    quality = Quality()
    seen = {sha for _, sha in train}
    dev = []
    for i, (path, sha) in enumerate(train):
        start = time.monotonic()
        dev.append(replay(codec, encode(codec, path, sha), a["events"][i], quality))
        print("FIT", i, round(time.monotonic()-start, 2))
    features = np.stack([r[0] for r in dev])
    labels = np.concatenate([r[1] for r in dev])
    model = fit(features, labels)
    np.savez_compressed(out/"dev.npz", feature=features, labels=labels, sha=sorted(seen))
    lock = dict(codec=name, weight=WEIGHTS[name], job=job, rev=os.environ["PACKET_REV"],
                methods=NAMES, channels=CHANNELS, model=model, names=names)
    (out/"lock.json").write_text(json.dumps(lock, allow_nan=False))
    print("LOCK", digest(out/"lock.json"))
    for i, (dataset, sample) in enumerate(names):
        start = time.monotonic()
        path = Path("/data/xmz/muse_reproduction/datasets")/dataset
        if dataset != "StreamingBench":
            path = path/"videos"
        with np.load(ref/f"{i:03d}.npz", allow_pickle=False) as old:
            sha = str(old["sha"])
            ev = events(sha)
            require(sha not in seen and np.array_equal(ev, old["events"]), "external pairing")
        seen.add(sha)
        frames = encode(codec, path/sample, sha)
        row = replay(codec, frames, ev, quality, model)
        np.savez_compressed(out/f"{i:03d}.npz", dataset=dataset, sample=sample, sha=sha, **row)
        print("DONE", i, dataset, round(time.monotonic()-start, 2))
        del frames, row
    print("COMPLETE", job)


if __name__ == "__main__":
    main()
