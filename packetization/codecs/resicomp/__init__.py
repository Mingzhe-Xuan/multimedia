"""ResiComp IntraSlice with exchangeable spatial packet assignments."""
import math
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from packetization.codecs import Frame, check_parameters, model_files, upstream
from packetization.datasets import ASSETS
from packetization.strategies.baselines import qlds


def padding(h, w):
    dh, dw = -h % 64, -w % 64
    return dw // 2, dw - dw // 2, dh // 2, dh - dh // 2


class ImageCodec:
    def __init__(self, root):
        upstream(root, "resicomp")
        folder, self.model_sha = model_files(root, "resicomp")
        from net.resicomp import ResiComp
        from layer.layer_utils import quantize_ste
        self.quantize = quantize_ste
        self.net = ResiComp().cuda().eval()
        data = torch.load(folder / ASSETS["resicomp"], weights_only=True, map_location="cpu")
        state = {k.removeprefix("module."): v for k, v in data.get("state_dict", data).items()
                 if "attn_mask" not in k}
        status = self.net.load_state_dict(state, strict=False)
        if status.unexpected_keys or any("attn_mask" not in k for k in status.missing_keys):
            raise RuntimeError(f"unexpected checkpoint keys: {status}")
        self.parameter_count = check_parameters(self.net, state)
        self.initial = None

    def encode(self, path):
        from torchvision.transforms.functional import to_tensor
        with Image.open(path) as im:
            x = to_tensor(im.convert("RGB")).unsqueeze(0).cuda()
        h, w = x.shape[-2:]
        pad = padding(h, w)
        x = F.pad(x, pad)
        y = self.quantize(self.net.g_a(x))
        clean = self.net.g_s(y)
        crop = slice(pad[2], pad[2] + h), slice(pad[0], pad[0] + w)
        self.frame = Frame(x[0], clean[0], y, (y[0].cpu().numpy(),),
                           ((1, *y.shape[-2:]),), crop)
        return [self.frame]

    def decode(self, frame, present, patch, ref):
        y = frame.encoded
        mask = present.to(dtype=y.dtype).reshape(1, 1, *y.shape[-2:]).expand_as(y)
        received = y * mask
        pred = self.net.mim.forward_with_given_mask(received, mask)[-1]
        return self.net.g_s(received + pred * (1 - mask))[0]

    def bpp(self, frame, assignment, packets, seed):
        y = frame.encoded
        idx = assignment.reshape(1, 1, *y.shape[-2:]).expand_as(y)
        total = 0.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            for p in range(packets):
                loc = idx == p
                probability = self.net.mim.encode_latents_with_multistep(
                    y, torch.zeros_like(y), loc, total_steps=4)
                total += -torch.log2(probability[loc]).sum().item() / math.prod(y.shape[-2:]) / 256
        if not math.isfinite(total):
            raise RuntimeError("invalid estimated BPP")
        return total

    def audit(self):
        from net.resicomp import get_qlds
        frame = self.frame
        h, w = frame.encoded.shape[-2:]
        device = frame.encoded.device
        rank = get_qlds(h, w, frame.encoded.get_device()).long().flatten()
        if not np.array_equal(rank.argsort().cpu().numpy(), qlds(h, w)):
            raise RuntimeError("QLDS order mismatch")
        patterns = ("1111111111", "0110011110", "0000000000")

        class Replay:
            def __init__(self):
                self.events = iter(patterns)

            def generate(self, n):
                value = next(self.events)
                if len(value) != n:
                    raise ValueError("wrong packet count")
                return value

        seed = 3141
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            psnr, bpp = self.net.inference_with_packet_loss(
                frame.original[None], Replay(), "IntraSlice", N=len(patterns), step=10, beta=2.2)
            torch.random.default_generator.manual_seed(seed)
            _, _, sizes, locations, context = self.net.mim.encode_latents_into_packets(
                frame.encoded, "IntraSlice", 2.2, packet_num=10, per_packet_step=4)
        if np.any(context):
            raise RuntimeError("expected independent packets")
        stack = torch.stack([loc[0, 0].flatten() for loc in locations])
        if not torch.all(stack.sum(0) == 1):
            raise RuntimeError("native partition is not exhaustive")
        native = stack.long().argmax(0)
        bpp_error = abs(float(bpp) - self.bpp(frame, native, 10, seed))
        values = []
        for pat in patterns:
            keep = torch.tensor([bit == "1" for bit in pat], device=device)[native]
            rebuilt = self.decode(frame, keep, False, None)
            if pat == patterns[0] and not torch.equal(rebuilt, frame.clean):
                raise RuntimeError("all-received reconstruction differs")
            values.append(-10 * math.log10((frame.original - rebuilt).square().mean().item()))
        psnr_error = abs(float(psnr) - float(np.mean(values)))
        if not (bpp_error <= 1e-5 and psnr_error <= 1e-3):
            raise RuntimeError(f"native ResiComp mismatch: {psnr_error}, {bpp_error}")
        return dict(native_psnr=float(psnr), native_bpp=float(bpp), psnr_error=psnr_error,
                    bpp_error=bpp_error, native_sizes=sizes.tolist(), patterns=patterns,
                    qlds_equal=True, parameter_tensors=self.parameter_count)
