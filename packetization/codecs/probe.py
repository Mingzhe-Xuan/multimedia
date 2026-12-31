"""Isolated CPU BPG check and one byte-identical official development clip."""
import argparse
import faulthandler
import hashlib
import os

import numpy as np
import torch

from packetization.codecs import deterministic_inference, model_files, upstream
from packetization.codecs.grace import VideoCodec, driver_directory, load_driver
from packetization.configs import root
from packetization.datasets import verified_upload
from packetization.metrics.quality import Quality, mse, verify_pixels


def check_bpg_driver(driver, sizes=((128, 128), (768, 1280))):
    for height, width in sizes:
        frame = torch.arange(3 * height * width).reshape(3, height, width).remainder(251).float() / 250
        hashes = []
        for _ in range(2):
            stream, h, w, size = driver.bpg_encode(frame)
            if (h, w) != (height, width) or not stream or len(stream) != size:
                raise RuntimeError("invalid upstream BPG result")
            hashes.append(hashlib.sha256(stream).hexdigest())
        if hashes[0] != hashes[1]:
            raise RuntimeError("repeated BPG encodes differ")
        if (height, width) == (128, 128) and hashes[0] != (
                "5c26274306fac31329c575254f030e3fbd430579d4a406eec10ae781a06dadf0"):
            raise RuntimeError("BPG refresh differs from unmodified control")
        print("BPG", height, width, size, hashes[0], flush=True)


def bpg_probe(base):
    repo = upstream(base, "grace")
    folder, _ = model_files(base, "grace")
    with driver_directory(repo, folder):
        driver = load_driver(repo / "grace-gpu.py")
        print("BPG CPU", os.cpu_count(), len(os.sched_getaffinity(0)), flush=True)
        check_bpg_driver(driver)


def probe(base):
    deterministic_inference()
    source = verified_upload(base / "inputs", "video-0.mp4",
                             "e942bbeb3f77e111d7c1f27ca8183bc7baae1dbf023db2eb8fd09dacc42addcc")
    metric = Quality()
    for model in ("2048", "512"):
        np.random.seed(0)
        torch.manual_seed(0)
        print("LOAD", model, flush=True)
        codec = VideoCodec(base, model)
        print("ENCODE", model, flush=True)
        frames = codec.encode(source)
        print("AUDIT", model, flush=True)
        evidence = codec.audit()
        frame = frames[0]
        clean = mse(frame.original, frame.clean).item()
        result = metric.measure(frame, frame.clean, clean)
        print("PROBE ONLY", model, evidence, verify_pixels(frame.original, frame.clean, result),
              flush=True)
        del frames, frame, codec


if __name__ == "__main__":
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("submit via Slurm")
    parser = argparse.ArgumentParser()
    parser.add_argument("--bpg-cpu", action="store_true")
    args = parser.parse_args()
    faulthandler.dump_traceback_later(60, exit=True)
    try:
        with torch.no_grad():
            (bpg_probe if args.bpg_cpu else probe)(root())
    finally:
        faulthandler.cancel_dump_traceback_later()
