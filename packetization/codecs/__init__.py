"""Interfaces to pinned external model repositories; import one codec per worker."""
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys

from packetization.configs import GRACE_VERSION, RESICOMP_VERSION
from packetization.datasets import digest


def deterministic_inference():
    """Use identical numerical settings for upstream controls and benchmarks."""
    import torch
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


@dataclass
class Frame:
    original: object
    clean: object
    encoded: object
    planes: tuple
    geometry: tuple
    crop: tuple = (slice(None), slice(None))


def upstream(root, codec):
    repo_name, version = {"resicomp": ("ResiComp", RESICOMP_VERSION),
                          "grace": ("Grace", GRACE_VERSION)}[codec]
    folder = root / "third_party" / repo_name
    head = subprocess.check_output(["git", "-C", str(folder), "rev-parse", "HEAD"], text=True).strip()
    if head != version:
        raise RuntimeError(f"unexpected {codec} version {head}")
    subprocess.run(["git", "-C", str(folder), "diff", "--exit-code", "--quiet", "HEAD"], check=True)
    sys.path.insert(0, str(folder))
    return folder


def model_files(root, codec):
    folder = root / "assets" / codec
    manifest = json.loads((folder / "manifest.json").read_text())
    for item in manifest["files"]:
        if digest(folder / item["path"]) != item["sha256"]:
            raise RuntimeError(f"modified model: {item['path']}")
    return folder, manifest["sha256"]


def check_parameters(model, state):
    import torch
    params = dict(model.named_parameters())
    for key, value in params.items():
        if key not in state or value.shape != state[key].shape:
            raise RuntimeError(f"unmatched model parameter: {key}")
        # GRACE converts its network to half, then converts the priors back to float.
        original = state[key].cpu()
        actual = value.detach().cpu()
        if not (torch.equal(actual, original.to(actual.dtype))
                or torch.equal(actual, original.half().to(actual.dtype))):
            raise RuntimeError(f"model parameter values differ: {key}")
    if not params:
        raise RuntimeError("no trainable tensors found")
    return len(params)


def build(root: Path, design):
    if design.codec == "resicomp":
        from .resicomp import ImageCodec
        return ImageCodec(root)
    if design.codec == "grace":
        from .grace import VideoCodec
        return VideoCodec(root, design.model)
    raise ValueError(design.codec)
