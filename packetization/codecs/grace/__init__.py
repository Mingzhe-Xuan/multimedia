"""Packet erasure adapter to the pinned, separately installed GRACE distribution."""
import ast
from contextlib import contextmanager
import copy
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import ModuleType

import numpy as np
from PIL import Image
import torch

from packetization.codecs import Frame, check_parameters, model_files, upstream


@contextmanager
def driver_directory(repo, folder):
    # The GRACE import itself checks for models/other, even in the CPU-only probe.
    cwd = Path.cwd()
    with TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "libs").symlink_to(repo / "libs", target_is_directory=True)
        (tmp / "models").symlink_to(folder / "models", target_is_directory=True)
        try:
            os.chdir(tmp)
            yield
        finally:
            os.chdir(cwd)


def load_driver(path):
    """Import definitions without the script's two top-level evaluation calls."""
    module = ModuleType("_packet_grace")
    module.__file__ = str(path)
    tree = ast.parse(path.read_bytes(), filename=str(path))
    skipped = []
    nodes = []
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.Expr)) and isinstance(node.value, ast.Call):
            target = node.value.func
            if isinstance(target, ast.Name) and target.id in {"init_ae_model", "run_one_file"}:
                skipped.append(target.id)
                continue
        nodes.append(node)
    if skipped != ["init_ae_model", "run_one_file"]:
        raise RuntimeError("unexpected GRACE script structure")
    tree.body = nodes
    sys.modules[module.__name__] = module
    exec(compile(tree, str(path), "exec"), vars(module))
    return module


def load_frames(path):
    from imageio_ffmpeg import get_ffmpeg_exe
    frames = []
    with TemporaryDirectory() as tmp:
        subprocess.run([get_ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-threads", "2",
                        "-i", str(path), "-frames:v", "16", "-threads", "2",
                        str(Path(tmp) / "%03d.png")], check=True)
        for index in range(1, 17):
            with Image.open(Path(tmp) / f"{index:03d}.png") as im:
                target = tuple((value + 127) // 128 * 128 for value in im.size)
                frames.append(im.convert("RGB").resize(target))
    return frames


def planes(code):
    shapes = (tuple(code.shapex), tuple(code.shapey))
    if any(len(t) != 4 or t[0] != 1 for t in shapes):
        raise ValueError("expected a single MV and residual pair")
    geometry = tuple(t[1:] for t in shapes)
    data = code.code.detach().cpu().numpy()
    first = math.prod(geometry[0])
    return (data[:first].reshape(geometry[0]), data[first:].reshape(geometry[1])), geometry


class VideoCodec:
    def __init__(self, root, model):
        repo = upstream(root, "grace")
        folder, self.model_sha = model_files(root, "grace")
        checkpoint = folder / "models" / "grace" / f"{model}_freeze.model"
        with driver_directory(repo, folder):
            self.driver = load_driver(repo / "grace-gpu.py")
            model_obj = self.driver.GraceInterface(
                {"path": str(checkpoint)}, scale_factor={"2048": 1., "512": .5}[model])
            self.model = self.driver.AEModel(None, model_obj)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.parameter_count = check_parameters(model_obj.gracemodel.model, state)

    def encode(self, path):
        self.model.p_index = 0
        self.model.frame_counter = 0
        self.model.reference_frame = None
        originals, self.codes, self.clean = self.driver.encode_whole_video(load_frames(path), self.model)
        self.initial = self.clean[0]
        if len(self.codes) != 16 or self.codes[0].frame_type != "I":
            raise ValueError("incomplete clip")
        result = []
        for x, y, code in zip(originals[1:], self.clean[1:], self.codes[1:]):
            if code.frame_type != "P" or code.ipart is None:
                raise ValueError("missing P-frame or intra refresh")
            arrays, geometry = planes(code)
            result.append(Frame(x.cuda(), y, code, arrays, geometry))
        self.frames = result
        return result

    def decode(self, frame, present, patch, ref):
        code = copy.copy(frame.encoded)
        if present.shape != code.code.shape or ref is None:
            raise ValueError("bad erasure mask or reference")
        code.code = code.code * present
        if not patch:
            code.ipart = None
        self.model.update_reference(ref)
        return self.model.decode_frame(code)

    def bpp(self, frame, assignment, packets, seed):
        pixels = math.prod(frame.original.shape[-2:])
        return float(frame.encoded.tot_size) * 8. / pixels

    def audit(self):
        errors = []
        repeats = []
        for loss in (0., .2):
            def replay():
                torch.manual_seed(731)
                np.random.seed(731)
                out = self.driver.decode_with_loss(self.model, 1, [loss] * 5, self.clean, self.codes)
                if len(out) != 5:
                    raise RuntimeError("native replay returned incomplete window")
                return out
            native = replay()
            repeated = replay()
            same = [float((a - b).abs().max().item()) for a, b in zip(native, repeated)]
            if not all(v <= 1e-5 for v in same):
                raise RuntimeError(f"native repeated decode differs: {loss}, {same}")
            repeats.append(max(same))
            torch.manual_seed(731)
            np.random.seed(731)
            ref = self.initial
            err = 0.
            for index, (frame, expected) in enumerate(zip(self.frames, native), 1):
                data = frame.encoded.code
                received = (torch.rand(data.numel()) > loss).to(data.device)
                patch = np.random.random() >= loss
                ref = self.decode(frame, received, patch, ref)
                difference = float((ref - expected).abs().max().item())
                if not difference <= 1e-5:
                    raise RuntimeError(f"native element erasure mismatch: {loss}, frame {index}, {difference}")
                err = max(err, difference)
            errors.append(err)
        # Unconditional delivery also tests the clean sender reference chain.
        ref = self.initial
        absolute = []
        for frame in self.frames:
            present = torch.ones_like(frame.encoded.code, dtype=torch.bool)
            ref = self.decode(frame, present, True, ref)
            absolute.append(float((ref - frame.clean).abs().max().item()))
        if not all(e <= 1e-5 for e in absolute):
            raise RuntimeError(f"full delivery mismatch {absolute}")
        return dict(clean_max=max(absolute), native_element_max=errors, native_repeat_max=repeats,
                    reference_count=len(absolute), parameter_tensors=self.parameter_count,
                    first_geometry=self.frames[0].geometry)
