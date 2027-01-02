"""Audit both Slurm archives. All statistical units stay paired across arms."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import tarfile

import numpy as np

from packetization_studies.audit import require
from packetization_studies.crosscodec.report import resample
from packetization_studies.external import DATASETS
from .vimeo import COUNT
from . import ARMS, PLAN, BATCH, CHANNELS, LAYOUTS, REPS, SEEDS, STEPS
from .data import traces

METRICS = ("psnr", "mse", "ssim", "tail", "pass_pct", "clean_psnr", "bpp", "drop_db")


def psnr(x):
    return -10*np.log10(np.maximum(x, 1e-8))


def metrics(row, full):
    e = row["mse"].astype(float)
    ref = row["clean"].astype(float)
    n = len(CHANNELS) if full else 1
    require(e.shape == (96, 4, n, REPS, 5) and ref.shape == (96, 5, 2)
            and (ref >= 0).all() and np.isfinite(ref).all()
            and (e >= 0).all() and (e <= 1).all(), "score range")
    quality = psnr(e)
    clean = ref[:, :, 0]
    rate = ref[:, :, 1].mean(1)
    passed = e <= 2*clean[:, None, None, None]
    def avg(z):
        return z.mean((-1, -2))
    def copy(x):
        return np.broadcast_to(x[:, None, None], e.shape[:3])
    if full:
        require(row["ssim"].shape == e.shape and np.abs(row["ssim"]).max() < 1.001, "ssim")
        structural = avg(row["ssim"].astype(float))
    else:
        structural = np.full(e.shape[:3], np.nan)
    clean_db = copy(psnr(clean).mean(1))
    panel = np.stack([avg(quality), avg(e), structural, quality.min((-1, -2)),
                      avg(passed)*100, clean_db, copy(rate), clean_db-avg(quality)], -1)
    if not full:
        panel = np.pad(panel, ((0, 0), (0, 0), (0, 2), (0, 0)), constant_values=np.nan)
    return panel


def read(path, sha, count=COUNT):
    require(hashlib.sha256(path.read_bytes()).hexdigest() == sha, "archive digest")
    with tarfile.open(path) as ar:
        entries = [f for f in ar if f.isfile()]
        files = {Path(f.name).name: f for f in entries}
        require(len(files) == len(entries) == 62, "incomplete archive")
        cfg = json.load(ar.extractfile(files["lock.json"]))
        require(path.name == "robust-"+cfg["job"]+".tar.gz" and cfg["steps"] == list(STEPS)
                and cfg["plan"] == PLAN and cfg["arms"] == list(ARMS)
                and cfg["layouts"] == list(LAYOUTS) and cfg["seeds"] == list(SEEDS)
                and cfg["channels"] == list(CHANNELS), "lock")
        sources, labels, pixels = zip(*cfg["samples"])
        require(len(set(sources)) == 96 and len(cfg["train"]) == count
                and len({s[0] for s in cfg["train"]}) == count and
                np.array_equal(labels, np.tile(DATASETS, 32)), "sources")
        def arrays(name):
            raw = ar.extractfile(files[name+".npz"]).read()
            with np.load(io.BytesIO(raw), allow_pickle=False) as z:
                return dict(z)
        base = arrays("baseline")
        require(np.array_equal(base["events"], np.stack([traces(s) for s in sources])), "channel")
        panel = np.empty((len(STEPS), len(ARMS), 3, 96, 4, 3, len(METRICS)))
        panel[0] = metrics(base, True)
        schedules, checkpoints = {}, set()
        times = np.zeros(panel.shape[:3])
        errors = [float(base["diff"])]
        for a in range(len(ARMS)):
            for j, seed in enumerate(SEEDS):
                prev = np.empty((0, 4))
                for i, step in enumerate(STEPS[1:], 1):
                    row = arrays(f"{seed}-{a}-{step}")
                    hist = row["history"]
                    require(hist.shape == (step, 4) and np.isfinite(hist).all()
                            and np.array_equal(hist[:len(prev)], prev), "training prefix")
                    counts = row["counts"]
                    require(counts.sum() == 2*BATCH*step and row["peak"] > 0, "budget")
                    if ARMS[a] == "clean":
                        require(counts[1:].sum() == 0, "control")
                    elif i == len(STEPS)-1:
                        require(abs(counts[0]/counts.sum()-.8) < .02 and counts.min() > 0, "loss draws")
                    prev = hist
                    key = str(row["schedule"])
                    require(schedules.setdefault((seed, step), key) == key, "unpaired training")
                    checkpoints.add(str(row["checkpoint"]))
                    errors.append(float(row["diff"]))
                    times[i, a, j] = row["seconds"]
                    require((row["changed"] > 0).all(), "frozen block")
                    panel[i, a, j] = metrics(row, step == STEPS[-1])
        require(len(checkpoints) == 60 and len(set(schedules.values())) == 12
                and max(errors) <= 1e-5 and np.all(np.diff(times, axis=0) > 0), "checkpoints")
        print(cfg["codec"], cfg["rev"], "max_error", max(errors), "unique", len(set(pixels)))
    return cfg, schedules, panel, times


def early(gain):
    # Mean improvement over steps 0 to 128, using the measured checkpoints.
    return (16*gain[0]+64*gain[1]+48*gain[2])/128


def own(x):
    return np.stack([x[:, a, :, :, a] for a in range(4)], 1)


def paired(weights, seed_weights, delta):
    # delta is paired by training seed and test video, preserving every replay.
    sim = (weights@delta.T*seed_weights).sum(1)
    return [delta.mean(), *np.percentile(sim, [2.5, 97.5]), *delta.mean(1)]


def output(folder, runs):
    with (folder/"robust-scores.csv").open("w", newline="") as sf, \
            (folder/"robust-pairs.csv").open("w", newline="") as pf:
        scores, pairs = csv.writer(sf), csv.writer(pf)
        scores.writerow(["codec", "step", "train", "test", "trace", "seed", "seconds", *METRICS])
        pairs.writerow(["codec", "trace", "test", "metric", "a", "b", "mean", "low", "high", *SEEDS])
        for cfg, _, x, times in runs:
            model = cfg["codec"]
            labels = np.array([s[1] for s in cfg["samples"]])
            w = resample(labels)
            sw = np.random.default_rng(912).multinomial(3, [1/3]*3, len(w))/3
            for i, step in enumerate(STEPS):
                for a, arm in enumerate(ARMS):
                    for j, seed in enumerate(SEEDS):
                        for b, test in enumerate(LAYOUTS):
                            for t, trace in enumerate(CHANNELS):
                                v = x[i, a, j, :, b, t].mean(0)
                                if np.isfinite(v[0]):
                                    scores.writerow([model, step, arm, test, trace, seed,
                                                     times[i, a, j],
                                                     *[z if np.isfinite(z) else "" for z in v]])
            views = {"own": own(x), "uniform": x.mean(4)}
            views.update({key: x[:, :, :, :, b] for b, key in enumerate(LAYOUTS)})
            for view, values in views.items():
                for t, trace in enumerate(CHANNELS):
                    v = values[..., t, :]
                    contrasts = {k: v[-1, ..., j] for j, k in enumerate(METRICS)}
                    gain = v[..., 0]-v[0, ..., 0]
                    contrasts["gain512"] = gain[-1]
                    if t == 0:
                        contrasts.update(early=early(gain), gain32=gain[1], gain128=gain[2])
                    for key, stat in contrasts.items():
                        for a, arm in enumerate(ARMS):
                            for b in range(a+1, len(stat)):
                                pairs.writerow([model, trace, view, key, arm, ARMS[b],
                                                *paired(w, sw, stat[a]-stat[b])])


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("manifest", type=Path)
    args = cli.parse_args()
    runs = []
    for line in args.manifest.read_text().splitlines():
        sha, filename = line.split()
        runs.append(read(args.folder/filename, sha))
    require({r[0]["codec"] for r in runs} == {"gracep", "ssf5"} and len(runs) == 2, "models")
    for key in ("train", "samples", "rev"):
        require(runs[0][0][key] == runs[1][0][key], key)
    require(runs[0][1] == runs[1][1], "schedule")
    output(args.folder, runs)
    with (args.folder/"robust-scores.csv").open() as file:
        rows = list(csv.DictReader(file))
    require(len(rows) == 1080, "number of curve points")
    page = Path(__file__).with_name("curves.html").read_text(encoding="utf8")
    (args.folder/"robust.html").write_text(page.replace("__COUNT__", str(COUNT)).replace("__ROWS__", json.dumps(rows)).replace("__LR__", str(PLAN["lr"])), encoding="utf8")


if __name__ == "__main__":
    main()
