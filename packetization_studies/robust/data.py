"""Freeze training crops, loss draws and test clips independently of each model."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from packetization.datasets import digest
from packetization_studies.audit import require
from packetization_studies.crosscodec.adapters import inputs
from packetization_studies.external import burst, events
from packetization_studies.external.report import LOCK
from packetization_studies.probes import source_list
from . import BATCH, REPS

TRAIN = (128, 256)
TEST = (256, 256)


def signature(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def traces(sha):
    e = events(sha)
    base = e[0, :REPS, 10:, :10]
    light = e[3, :REPS, 10:, :10]
    rng = np.random.default_rng(int(sha[:16], 16))
    long = np.stack([burst(row, 8, rng) for row in base])
    return np.stack((base, light, long))


def images(frames):
    return torch.from_numpy(np.stack([np.asarray(im) for im in frames])).permute(0, 3, 1, 2).contiguous()


def load(root):
    dev = source_list(root)
    base = root/"reports/external-756"
    require(digest(base/"lock.json") == LOCK, "manifest")
    names = json.loads((base/"lock.json").read_text())["names"]
    seen = set()
    train, test, records, ev = [], [], [], []
    for p, sha in dev:
        require(digest(p) == sha and sha not in seen, "train")
        seen.add(sha)
        train.append(images(inputs(p)))
    print("TRAIN SOURCES", len(train))
    for i, (dataset, sample) in enumerate(names):
        with np.load(base/f"{i:03d}.npz") as data:
            sha = str(data["sha"])
        folder = Path("/data/xmz/muse_reproduction/datasets")/dataset
        if dataset != "StreamingBench":
            folder = folder/"videos"
        p = folder/sample
        require(sha not in seen and digest(p) == sha, "test")
        seen.add(sha)
        frames = inputs(p)[10:]
        # Keep the aspect ratio by taking the central region of the aligned source.
        w, h = frames[0].size
        left, top = (w-TEST[1])//2, (h-TEST[0])//2
        clip = images([im.crop((left, top, left+TEST[1], top+TEST[0])) for im in frames])
        records.append((sha, dataset, signature(clip.numpy())))
        test.append(clip)
        ev.append(traces(sha))
        if i % 16 == 15:
            print("TEST SOURCES", i+1)
    require(len(train) == 25 and len(test) == 96, "sources")
    return train, torch.stack(test).cuda().float()/255, np.stack(ev), records, [sha for _, sha in dev]


def batch(train, seed, step, device="cuda"):
    rng = np.random.default_rng([seed, step])
    clips, rec = [], []
    for idx in rng.choice(len(train), BATCH, replace=False):
        seq = train[idx]
        t = rng.integers(len(seq)-2)
        y = rng.integers(seq.size(2)-TRAIN[0]+1)
        x = rng.integers(seq.size(3)-TRAIN[1]+1)
        flip = rng.integers(2)
        patch = seq[t:t+3, :, y:y+TRAIN[0], x:x+TRAIN[1]]
        clips.append(patch.flip(3) if flip else patch)
        rec.append([idx, t, y, x, flip])
    keep = rng.random((2, BATCH, 10)) >= .3
    salt = int(rng.integers(2**31))
    return (torch.stack(clips).to(device).float()/255, torch.tensor(keep, device=device),
            salt, np.r_[np.ravel(rec), keep.ravel(), salt].astype(np.int64))
