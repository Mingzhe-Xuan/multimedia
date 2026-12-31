"""Development-only controls on the frozen GRACE codec."""
import random

import numpy as np
import torch

from packetization.benchmark.cli import module_hash
from packetization.benchmark.plan import public_seed
from packetization.codecs import build, deterministic_inference
from packetization.configs import Design, VERSION
from packetization.datasets import digest, samples
from packetization.metrics.quality import mse
from packetization.network import PRIMARY, derive_seed
from packetization.strategies import Spec, baselines, validate
from packetization_studies.audit import DEV, CORE, require


DESIGN = Design("grace", "dev", 10, "2048", 3, PRIMARY)
ENVIRONMENT = "8b088902a552638d4b99c77327f0ee1e41f4921659eed69e9db74c6e80a00052"


def spec(frame, t, channel="iid30"):
    return Spec(frame.geometry, 10, public_seed(10, t), t, channel)


def public(frame, t, name):
    s = spec(frame, t)
    return validate(s, baselines.layout(name, s))


def mask_on(frame, ids):
    return torch.tensor(ids, dtype=torch.long, device=frame.original.device)


def clean_error(frame):
    v = float(mse(frame.original, frame.clean))
    require(0 < v < float("inf"), "need a positive clean distortion")
    return v


def decode(codec, frame, keep, patch, ref):
    image = codec.decode(frame, keep, bool(patch), ref)
    require(image is not None, "decoder failure in mechanistic probe")
    return image


def score(frame, image, denominator):
    value = float(mse(frame.original, image)) / denominator
    require(0 <= value < float("inf"), "nonfinite output")
    return value


def source_list(base):
    DESIGN.check()
    require(module_hash() == CORE, "benchmark changed")
    require(digest(base / "env.freeze") == ENVIRONMENT, "environment changed")
    chosen = samples(base, "grace", "dev")
    require([p.name for p, _ in chosen] == DEV, "development order changed")
    return chosen


class Source:
    def __init__(self, base):
        self.items = source_list(base)
        deterministic_inference()
        torch.manual_seed(0)
        np.random.seed(0)
        random.seed(0)
        self.codec = build(base, DESIGN)

    def get(self, index):
        require(0 <= index < len(DEV), "invalid development index")
        path, sha = self.items[index]
        require(digest(path) == sha, "input changed")
        seed = derive_seed(VERSION, "encoder", sha)
        np.random.seed(seed % 2**32)
        torch.manual_seed(seed)
        random.seed(seed)
        frames = self.codec.encode(path)
        require(len(frames) == 15, "incomplete frames")
        for f in frames:
            u, v = f.geometry
            require((u[0], v[0]) == (128, 96) and u[1:] == v[1:], "unsupported latent geometry")
        return frames, sha
