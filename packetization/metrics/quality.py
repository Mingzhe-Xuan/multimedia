"""GPU RGB measurements with a separate CPU reference for the acceptance run."""
import math

import numpy as np
import torch

from . import scores


def mse(original, decoded):
    if original.shape != decoded.shape or original.ndim != 3 or original.size(0) != 3:
        raise ValueError("expected aligned CHW RGB tensors")
    return (original.float() - decoded.float()).square().mean()


def verify_pixels(original, decoded, quality):
    from skimage.metrics import structural_similarity
    x = original.detach().cpu().numpy().astype(np.float64)
    y = decoded.detach().cpu().numpy().astype(np.float64)
    reference = float(np.mean((x - y) ** 2))
    ssim = structural_similarity(x, y, gaussian_weights=True, sigma=1.5,
                                 use_sample_covariance=False, data_range=1., channel_axis=0)
    mse_err = abs(reference - quality["mse"]) / max(reference, np.finfo(float).tiny)
    if reference > 0:
        psnr_err = abs(-10 * np.log10(reference) - quality["psnr"])
    else:
        psnr_err = 0 if quality["psnr"] is None else math.inf
    ssim_err = abs(ssim - quality["ssim"])
    if not (mse_err <= 2e-5 and psnr_err <= 1e-3 and ssim_err <= 5e-4):
        raise ValueError(f"independent CPU metrics differ: {mse_err}, {psnr_err}, {ssim_err}")
    return dict(relative_mse=float(mse_err), psnr=float(psnr_err), ssim=float(ssim_err))


class Quality:
    def __init__(self, perceptual=False):
        from pytorch_msssim import ssim
        self.ssim = ssim
        self.perceptual = None
        if perceptual:
            import lpips
            self.perceptual = lpips.LPIPS(net="squeeze", version="0.1").cuda().eval()

    def measure(self, frame, reconstructed, clean):
        x = frame.original.float()
        y = reconstructed.float()
        err = mse(x, y)
        structural = self.ssim(x[None], y[None], data_range=1.)
        crop = (slice(None), *frame.crop)
        crop_mse = mse(x[crop], y[crop])
        err, structural, crop_mse = torch.stack([err, structural, crop_mse]).tolist()
        if not all(map(math.isfinite, (err, structural, crop_mse))):
            return scores(clean, None, reason="nonfinite_reconstruction")
        perceptual = None
        if self.perceptual is not None:
            perceptual = self.perceptual(x[None].clamp(0, 1), y[None].clamp(0, 1), normalize=True).item()
            if not math.isfinite(perceptual):
                raise RuntimeError("invalid LPIPS")
        return dict(**scores(clean, err, structural, perceptual), crop_mse=crop_mse)
