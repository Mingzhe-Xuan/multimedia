"""Compare 512 and 2048 paired archives at one fixed learning rate."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

from packetization_studies.audit import require
from packetization_studies.crosscodec.report import resample
from . import LAYOUTS, PLAN, SEEDS, STEPS
from .data import draws
from .report import early, own, paired, read


def schedule(count):
    out, coverage = {}, []
    for seed in SEEDS:
        digest = hashlib.sha256()
        seen = set()
        for step in range(1, STEPS[-1]+1):
            rec, _, _, record = draws(count, seed, step)
            seen.update(int(x[0]) for x in rec)
            digest.update(record.tobytes())
            if step in STEPS:
                out[seed, step] = digest.hexdigest()
        coverage.append(len(seen))
    print("coverage", count, coverage)
    return out


def load(folder, size):
    expected = schedule(size)
    rows = {}
    for line in (folder/"robust.sha256").read_text().splitlines():
        sha, file = line.split()
        cfg, actual, x, _ = read(folder/file, sha, size)
        require(actual == expected, "draw schedule")
        rows[cfg["codec"]] = cfg, x
    require(set(rows) == {"gracep", "ssf5"}, "paired codecs")
    for key in ("train", "samples", "rev"):
        require(rows["gracep"][0][key] == rows["ssf5"][0][key], key)
    return rows


def measures(x):
    # Keep seed and source axes paired. Subtract a control tested on the same layout.
    y = own(x)
    psnr = y[..., 0, 0]
    gain = psnr-psnr[0]
    control = psnr-np.moveaxis(x[:, 4, :, :, :, 0, 0], 3, 1)
    uniform = x[:, :4, :, :, :, 0, 0].mean(4)
    return dict(early=early(gain), end=psnr[-1], gain=gain[-1],
                control_early=early(control), control_end=control[-1],
                uniform=uniform[-1], uniform_early=early(uniform-uniform[0]),
                iid10=y[-1, ..., 1, 0], long30=y[-1, ..., 2, 0],
                ssim=y[-1, ..., 0, 2], tail=y[-1, ..., 0, 3],
                clean=y[-1, ..., 0, 5], bpp=y[-1, ..., 0, 6])


def contrasts(values):
    for k, arm in enumerate(LAYOUTS):
        yield arm, values[k]
        if k:
            yield "random-"+arm, values[0]-values[k]
    yield "concentration-ranked", values[1]-values[2]


def compare(base, large, dest):
    with dest.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["lr", "codec", "metric", "contrast", "512", "2048", "change",
                         "low", "high", *SEEDS, "unique512", "unique2048"])
        for codec, (cfg, x) in base.items():
            other, y = large[codec]
            for key in ("codec", "plan", "samples", "blocks", "parameters"):
                require(cfg[key] == other[key], "changed "+key)
            require(cfg["train"] == other["train"][:512], "non-nested training set")
            np.testing.assert_array_equal(x[0], y[0])
            _, labels, pixels = zip(*cfg["samples"])
            indices = np.unique(pixels, return_index=True)[1]
            w = resample(np.array(labels))
            sw = np.random.default_rng(912).multinomial(3, [1/3]*3, len(w))/3
            a, b = measures(x), measures(y)
            for name in a:
                new = dict(contrasts(b[name]))
                for key, v in contrasts(a[name]):
                    z = new[key]
                    writer.writerow([PLAN["lr"], codec, name, key, v.mean(), z.mean(),
                                     *paired(w, sw, z-v), v[:, indices].mean(), z[:, indices].mean()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("large", type=Path)
    args = parser.parse_args()
    compare(load(args.base, 512), load(args.large, 2048), args.large/"scale.csv")
