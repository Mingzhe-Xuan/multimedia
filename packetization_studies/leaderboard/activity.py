"""Validate the high-activity development comparison against all older IID30 arms."""
import numpy as np

from .data import CHANNELS, check

AREA_FILE = "area-731/controls.npz"
NAMES = ("area", "endpoint", "energy", "zero", "gradient", "plus1", "plus2", "const1", "const2")
HIGH = [6, 11, 15, 16, 20, 21, 25, 26, 31, 40, 41, 55, 56]


def high_activity(v, panel, x, reference):
    clean, arms, ssim = panel
    indices = np.sort(np.argsort(reference["profiles"][:, 1], kind="stable")[12:])
    check(np.array_equal(indices, x["source_ids"]) and np.array_equal(x["profiles"], reference["profiles"])
          and np.array_equal(x["samples"], v["samples"]) and
          v["samples"][indices].tolist() == [f"video-{i}.mp4" for i in HIGH], "027 source order")
    active = clean[indices]
    c = CHANNELS.index("iid30")
    check(np.array_equal(active, x["historical"]) and
          np.array_equal(active, np.repeat(x["clean"][:, None], 3, 1)) and
          np.array_equal(x["events"] @ (2**np.arange(10, -1, -1)), v["events"][indices, c]) and
          np.array_equal(x["events"], reference["events"][indices]) and
          np.array_equal(x["seed"], reference["seed"][indices]), "027 trace or references")
    values = {name: arr[indices] for name, arr in arms.items()}
    structural = {name: arr[indices] for name, arr in ssim.items()}
    check(x["prior_names"].tolist() == sorted(values) and
          np.array_equal(x["prior_passed"], np.stack([values[name] <= 2*active for name in sorted(values)])),
          "027 historical pairing")
    shape = (len(NAMES), 13, 3, 15)
    check(x["methods"].tolist() == list(NAMES) and x["mse"].shape == x["ssim"].shape == shape and
          (x["mse"] > 0).all() and np.isfinite(x["mse"]).all() and np.isfinite(x["ssim"]).all()
          and x["failed"].shape == shape and not x["failed"].any() and
          np.array_equal(x["passed"], x["mse"] <= 2*active), "027 measurements")
    check(x["rgb_sha"].shape == x["ref_sha"].shape == shape and
          np.array_equal(x["ref_sha"].reshape(-1, 5)[:, 1:], x["rgb_sha"].reshape(-1, 5)[:, :-1]),
          "027 damaged reference")
    check(x["choices"].shape == (13, 15, len(NAMES), 64) and x["choices"].min() >= 0 and
          x["choices"].max() <= 2 and np.all(x["choices"][:, :, 3] == 0), "027 choices")
    headers = x["choices"].reshape(-1, 16, 4) @ (4**np.arange(4))
    enc = [row.astype(np.uint8).tobytes().hex() for row in headers]
    check(enc == x["heads"].ravel().tolist(), "027 headers")
    for i, name in enumerate(NAMES):
        values["027/"+name] = x["mse"][i]
        structural["027/"+name] = x["ssim"][i]
    return active, values, structural
