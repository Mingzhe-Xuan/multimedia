"""Infrastructure control on one byte-identical official development clip only."""
import os

import numpy as np
import torch

from packetization.codecs.grace import VideoCodec
from packetization.configs import root
from packetization.datasets import verified_upload
from packetization.metrics.quality import Quality, mse, verify_pixels


def probe(base):
    source = verified_upload(base / "inputs", "video-0.mp4",
                             "e942bbeb3f77e111d7c1f27ca8183bc7baae1dbf023db2eb8fd09dacc42addcc")
    metric = Quality()
    for model in ("2048", "512"):
        np.random.seed(0)
        torch.manual_seed(0)
        codec = VideoCodec(base, model)
        frames = codec.encode(source)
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
    with torch.no_grad():
        probe(root())
