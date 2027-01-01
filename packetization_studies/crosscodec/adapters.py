"""Keep native clean references and expose the two quantized P-frame planes."""
import math
from unittest.mock import patch

import numpy as np
import torch

from packetization.codecs import Frame, check_parameters, model_files, upstream
from packetization.codecs import grace
from packetization.datasets import digest
from packetization_studies.audit import require
from . import WEIGHTS


def inputs(path):
    frames = grace.load_frames(path)
    w, h = frames[0].size
    target = tuple(max(2, round(4*d/max(w, h)))*128 for d in (w, h))
    return [im.resize(target) for im in frames]


def tensors(images):
    return [torch.from_numpy(np.array(im)).cuda().permute(2, 0, 1).float().contiguous()/255
            for im in images]


class Grace(grace.VideoCodec):
    def __init__(self, root, name):
        folder, _ = model_files(root, "grace")
        path = (folder/"models/grace/2048_freeze.model" if name == "grace"
                else root/"inputs/cross-v1/gracep.pt")
        require(digest(path) == WEIGHTS[name], "GRACE weight")
        repo = upstream(root, "grace")
        with grace.driver_directory(repo, folder):
            self.driver = grace.load_driver(repo/"grace-gpu.py")
            obj = self.driver.GraceInterface({"path": str(path)}, scale_factor=1.)
            self.model = self.driver.AEModel(None, obj)
        check_parameters(obj.gracemodel.model, torch.load(path, map_location="cpu", weights_only=True))

    def encode(self, path):
        with patch.object(grace, "load_frames", return_value=inputs(path)):
            frames = super().encode(path)
        for f in frames:
            f.rate = self.bpp(f, None, None, None)
            p = f.encoded.ipart
            f.patch = self.driver.bpg_decode(p.code, p.shapex, p.shapey)
        return frames

    def batch(self, f, masks, patches, refs):
        # Reuse the decoded BPG tile, retaining native single-image FP16 arithmetic.
        decoded = torch.stack([self.decode(f, mask, False, ref) for mask, ref in zip(masks, refs)])
        p = f.encoded.ipart
        y, x = p.offset_height, p.offset_width
        tile = decoded[:, :, y:y+128, x:x+128]
        tile.copy_(torch.where(patches[:, None, None, None], f.patch, tile))
        return decoded


class SSF:
    def __init__(self, root, name):
        from compressai.entropy_models import EntropyBottleneck
        from compressai.models.utils import remap_old_keys
        from compressai.models.video import ScaleSpaceFlow
        from compressai.zoo.pretrained import load_pretrained
        path = root/"inputs/cross-v1"/(name+".pt")
        require(digest(path) == WEIGHTS[name], "SSF weight")
        state = load_pretrained(torch.load(path, map_location="cpu", weights_only=True))
        self.net = ScaleSpaceFlow.from_state_dict(state).cuda().eval()
        for key, module in self.net.named_modules():
            if isinstance(module, EntropyBottleneck):
                state = remap_old_keys(key, state)
        check_parameters(self.net, state)

    def encode(self, path):
        x = tensors(inputs(path))
        net = self.net
        ref = net.forward_keyframe(x[0][None])[0]
        self.initial = ref[0]
        frames = []
        means, hat = [], []
        hooks = []
        for prior in (net.motion_hyperprior, net.res_hyperprior):
            hooks.append(prior.hyper_decoder_mean.register_forward_hook(
                lambda mod, args, output: means.append(output[0])))
            hooks.append(prior.register_forward_hook(
                lambda mod, args, output: hat.append(output[0][0])))
        try:
            for im in x[1:]:
                means.clear()
                hat.clear()
                ref, likelihood = net.forward_inter(im[None], ref)
                q = torch.cat([(v-m).round() for v, m in zip(hat, means)])
                planes = tuple(a.cpu().numpy() for a in q.chunk(2))
                f = Frame(im, ref[0], (q, torch.cat(means)), planes, tuple(a.shape for a in planes))
                bits = sum(-p.log2().sum() for group in likelihood.values() for p in group.values())
                f.rate = float(bits)/math.prod(im.shape[-2:])
                frames.append(f)
        finally:
            for hook in hooks:
                hook.remove()
        return frames

    def batch(self, f, masks, patches, refs):
        q, means = f.encoded
        mv, res = (q*masks.reshape(-1, *q.shape)+means).chunk(2, 1)
        pred = self.net.forward_prediction(refs, self.net.motion_decoder(mv))
        return pred+self.net.res_decoder(torch.cat([res, mv], dim=1))
