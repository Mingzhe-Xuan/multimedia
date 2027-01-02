"""Freeze training crops, loss draws and test clips independently of each model."""
import hashlib
import json
import io

from PIL import Image
from pathlib import Path

import numpy as np
import torch

from packetization.datasets import digest
from packetization_studies.audit import require
from packetization_studies.crosscodec.adapters import inputs
from packetization_studies.external import burst, events
from packetization_studies.external.report import LOCK
from .vimeo import read_clip, selection, COUNT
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
    folder = root/"inputs/vimeo90k/sept"
    dev = selection((folder/"vimeo.lists").read_bytes())
    base = root/"reports/external-756"
    require(digest(base/"lock.json") == LOCK, "manifest")
    names = json.loads((base/"lock.json").read_text())["names"]
    seen = set()
    train, test, records, ev = [], [], [], []
    sources = []
    for i, key in enumerate(dev):
        buf = (folder/f"{i:04d}.chunk").read_bytes()
        sha = hashlib.sha256(buf).hexdigest()
        require(sha not in seen, "duplicate")
        seen.add(sha)
        frames = [Image.open(io.BytesIO(frame)) for frame in read_clip(buf, key)]
        require(all(im.size == (448, 256) and im.mode == "RGB" for im in frames), "Vimeo")
        train.append(images(frames))
        sources.append((key, sha))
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
    require(len(train) == COUNT and len(test) == 96, "sources")
    return train, torch.stack(test).cuda().float()/255, np.stack(ev), records, sources


def delivery(rng, batch_size):
    lost = np.maximum(0, rng.integers(30, size=(2, batch_size))-23)
    return rng.random((2, batch_size, 10)).argsort(2) >= lost[..., None]


def draws(size, seed, step):
    rng = np.random.default_rng([seed, step])
    # Replay the 512-arm RNG consumption before all non-ID draws.
    indices = rng.choice(512 if size == 2048 else size, BATCH, replace=False)
    if size == 2048:
        indices = np.random.default_rng([seed, step, 2048]).choice(size, BATCH, replace=False)
    rec = []
    for idx in indices:
        rec.append([idx, rng.integers(5), rng.integers(257-TRAIN[0]),
                    rng.integers(449-TRAIN[1]), rng.integers(2)])
    keep = delivery(rng, BATCH)
    salt = int(rng.integers(2**31))
    return rec, keep, salt, np.r_[np.ravel(rec), keep.ravel(), salt].astype(np.int64)


def batch(train, seed, step, device="cuda"):
    rec, keep, salt, record = draws(len(train), seed, step)
    clips = []
    for idx, t, y, x, flip in rec:
        patch = train[idx][t:t+3, :, y:y+TRAIN[0], x:x+TRAIN[1]]
        clips.append(patch.flip(3) if flip else patch)
    return torch.stack(clips).to(device).float()/255, torch.tensor(keep, device=device), salt, record
