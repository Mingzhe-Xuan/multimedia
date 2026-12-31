"""Check the offline perceptual metric on synthetic RGB images in Slurm."""
import os
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter

from packetization.datasets import digest


def check_weights(checkpoint, calibration):
    if digest(checkpoint) != "b8a52dc049b60e4b6ab68ad0df457362afab8b6304b2febdc1650a5dab4d7e7b":
        raise ValueError("unexpected SqueezeNet 1.1 checkpoint")
    if digest(calibration) != "4a5350f23600cb79923ce65bb07cbf57dca461329894153e05a1346bd531cf76":
        raise ValueError("unexpected LPIPS 0.1 calibration")


def compare(identical, full, baseline, repetitions):
    if not abs(identical["lpips"]) <= 1e-7 or not 0 < full["lpips"] < float("inf"):
        raise ValueError("bad perceptual distance")
    if any(full[key] != value for key, value in baseline.items() if key != "lpips"):
        raise ValueError("perceptual metric changed the other metrics")
    if not repetitions or any(item != full for item in repetitions):
        raise ValueError("unstable perceptual result")


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("Submit this diagnostic through Slurm")
    import lpips
    import torch
    from packetization.metrics.quality import Quality
    from packetization.codecs import deterministic_inference
    check_weights(Path(torch.hub.get_dir()) / "checkpoints/squeezenet1_1-b8a52dc0.pth",
                  Path(lpips.__file__).parent / "weights/v0.1/squeeze.pth")
    deterministic_inference()
    torch.manual_seed(314159)
    with torch.no_grad():
        full, base = Quality(perceptual=True), Quality()
        for height, width in ((768, 1280), (1152, 1920)):
            torch.cuda.reset_peak_memory_stats()
            x = torch.rand(3, height, width, device="cuda")
            y = (x + .12 * torch.randn_like(x)).clamp(0, 1)
            frame = SimpleNamespace(original=x, crop=(slice(None), slice(None)))
            intact = full.measure(frame, x, 0.)
            expected = full.measure(frame, y, 0.)
            baseline = base.measure(frame, y, 0.)
            n = 32
            start = perf_counter()
            for _ in range(n):
                base.measure(frame, y, 0.)
            mid = perf_counter()
            repeated = [full.measure(frame, y, 0.) for _ in range(n)]
            stop = perf_counter()
            compare(intact, expected, baseline, repeated)
            print("PROFILE", height, width, intact["lpips"], expected["lpips"],
                  round(1000 * (mid-start)/n, 3), round(1000 * (stop-mid)/n, 3),
                  torch.cuda.max_memory_allocated())
    print("PREFLIGHT OK")


if __name__ == "__main__":
    main()
