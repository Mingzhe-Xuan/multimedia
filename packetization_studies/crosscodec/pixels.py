"""Reproduce the two model input conversions from every original 8-bit frame."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from packetization.configs import root
from packetization.datasets import digest
from packetization_studies.audit import require
from packetization_studies.external.report import LOCK
from packetization_studies.probes import source_list
from .adapters import inputs, tensors


def verify(rgb, a, b):
    for f in (a, b):
        require(f.dtype == np.float32 and f.shape == rgb.shape and
                np.array_equal(np.rint(f*255), rgb), "8-bit input differs")
    err = float(np.max(np.abs(a-b)))
    require(err <= np.finfo(np.float32).eps, "float input differs")
    return err


def hash_pixels(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def main():
    from torchvision.transforms.functional import to_tensor
    job = os.environ["SLURM_JOB_ID"]
    base = root()/"reports/external-756"
    require(digest(base/"lock.json") == LOCK, "manifest")
    samples = list(source_list(root()))
    for i, (name, filename) in enumerate(json.loads((base/"lock.json").read_text())["names"]):
        folder = Path("/data/xmz/muse_reproduction/datasets")/name
        if name != "StreamingBench":
            folder = folder/"videos"
        with np.load(base/f"{i:03d}.npz") as f:
            samples.append((folder/filename, str(f["sha"])))
    rows = []
    for i, (path, sha) in enumerate(samples):
        require(digest(path) == sha, "changed source")
        images = inputs(path)
        rgb = np.stack([np.asarray(im) for im in images]).transpose(0, 3, 1, 2)
        cpu = torch.stack([to_tensor(im) for im in images]).numpy()
        gpu = torch.stack(tensors(images)).cpu().numpy()
        err = verify(rgb, cpu, gpu)
        rows.append(dict(sha=sha, cpu=hash_pixels(cpu[1:]), gpu=hash_pixels(gpu[1:]),
                         rgb=hash_pixels(rgb[1:]), err=err))
        if i >= 25:
            for key, other in (("cpu", 770), ("gpu", 772)):
                with np.load(root()/f"reports/cross-{other}/{i-25:03d}.npz") as ref:
                    require(str(ref["pixels"]) == rows[-1][key], "cannot reproduce "+key)
        print("OK", i, err)
    result = dict(job=job, rev=os.environ["PACKET_REV"], rows=rows)
    (root()/"reports"/f"pixels-{job}.json").write_text(json.dumps(result))


if __name__ == "__main__":
    main()
