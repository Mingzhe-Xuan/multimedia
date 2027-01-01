"""Verify the paired exports and compute within-codec and cross-checkpoint contrasts."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import tarfile

import numpy as np

from packetization_studies.audit import require
from packetization_studies.external import CHANNELS, DATASETS, R, fit
from packetization_studies.external.report import LOCK, load as external
from . import NAMES, WEIGHTS, actions

REFERENCE = "3e73bf099476e6cbe68e1c3098e1a24e07b5f13decf3b01261f94a301dee2de2"
METRICS = ("pass_pct", "psnr", "ssim", "worst5", "psnr30_pct", "mse")
PAIRS = ((4, 3), (6, 2), (4, 0), (3, 0), (1, 0), (8, 0), (9, 0), (10, 0))


def audit_paths(row, model):
    a = actions(model, row["feature"])
    require(np.array_equal(a, row["actions"]), "actions")
    for key in ("mse", "ssim"):
        v = row[key]
        require(v.shape == (len(CHANNELS), len(NAMES), R, 15) and np.isfinite(v).all(), key)
        for t in range(15):
            per_path = {}
            for j, seq in enumerate(a):
                path = tuple(seq[t//5*5:t+1])
                y = v[:, j, :, t]
                require(np.array_equal(per_path.setdefault(path, y), y), "prefix")
    require((row["mse"] > 0).all() and (row["mse"] <= 1).all() and
            np.abs(row["ssim"]).max() < 1.001, "invalid quality")
    for key in ("clean", "diff", "rate"):
        v = row[key]
        require(v.shape == (15,) and np.isfinite(v).all() and v.min() >= 0, key)
    require(row["diff"].max() <= 1e-5 and row["clean"].min() > 0, "clean reconstruction")
    n = int(row["geometry"][:, 0].sum())
    require(len(row["selector"]) == 15 and all(
        len(s) == 44 and int.from_bytes(bytes.fromhex(s), "little") < math.comb(n, n//10)
        for s in row["selector"]), "selector")


def load(path, sha, ref, old):
    require(hashlib.sha256(path.read_bytes()).hexdigest() == sha, "sha")
    with tarfile.open(path) as archive:
        files = [m for m in archive if m.isfile()]
        lookup = {Path(m.name).name: m for m in files}
        require(len(files) == len(lookup) == 98, "members")

        def read(name):
            return archive.extractfile(lookup[name]).read()

        def arrays(name):
            with np.load(io.BytesIO(read(name)), allow_pickle=False) as z:
                return dict(z)

        cfg = json.loads(read("lock.json"))
        codec = cfg["codec"]
        require(cfg["weight"] == WEIGHTS[codec] and cfg["names"] == ref["names"] and
                cfg["methods"] == list(NAMES) and cfg["channels"] == list(CHANNELS)
                and path.name == "cross-"+cfg["job"]+".tar.gz", "config")
        dev = arrays("dev.npz")
        require(len(set(dev["sha"])) == 25 and not set(dev["sha"]).intersection(old["sha"]),
                "development leakage")
        model = fit(dev["feature"], dev["labels"])
        for k, entry in cfg["model"].items():
            if k == "cuts":
                np.testing.assert_allclose(model[k], entry, atol=1e-10)
            else:
                for p, value in entry.items():
                    np.testing.assert_allclose(model[k][p], value, atol=1e-10)
        rows = []
        for j in range(96):
            row = arrays(f"{j:03d}.npz")
            for key in ("sample", "dataset", "sha", "events"):
                require(np.array_equal(row[key], old[key][j]), key)
            audit_paths(row, cfg["model"])
            rows.append(row)
        values = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
        values["train"] = dev["sha"]
    return codec, values


def measures(data):
    e = data["mse"]
    p = -10*np.log10(e)
    lo = np.sort(p.reshape(*p.shape[:-2], -1), axis=-1)
    tail = lo[..., :math.ceil(.05*lo.shape[-1])].mean(-1)
    avg = lambda a: a.mean((-2, -1))
    return np.stack([avg(e <= 2*data["clean"][:, None, None, None])*100,
                     avg(p), avg(data["ssim"]), tail, avg(p >= 30)*100, avg(e)], axis=-1)


def resample(dataset, draws=10000):
    rng = np.random.default_rng(20270101)
    weights = np.zeros((draws, len(dataset)))
    for label in np.unique(dataset):
        ids = np.flatnonzero(dataset == label)
        weights[:, ids] = rng.multinomial(len(ids), np.full(len(ids), 1/len(ids)), draws)
    return weights/len(dataset)


def intervals(delta, weights):
    sample = weights@delta.reshape(len(delta), -1)
    ci = np.percentile(sample, [2.5, 97.5], axis=0).reshape(2, *delta.shape[1:])
    return np.stack([delta.mean(0), *ci], axis=-1)


def best_gap(x, weights):
    """Select by aggregate performance separately in every paired resample."""
    x = x[..., 2:8, :5]
    def choose(y):
        return y[..., 2:, :].max(-2)-y[..., :2, :].max(-2)
    sample = (weights@x.reshape(len(x), -1)).reshape(len(weights), *x.shape[1:])
    ci = np.percentile(choose(sample), [2.5, 97.5], axis=0)
    return np.stack([choose(x.mean(0)), *ci], axis=-1)


def subsets(v):
    labels = v["dataset"]
    yield "ALL", np.ones(len(labels), bool)
    keep = np.zeros(len(labels), bool)
    keep[np.unique(v["pixels"], return_index=True)[1]] = True
    yield "UNIQUE", keep
    for label in DATASETS:
        yield label, labels == label


def summarize(data, folder):
    with (folder/"cross-summary.csv").open("w", newline="", encoding="utf8") as tab, \
            (folder/"cross-paired.csv").open("w", newline="", encoding="utf8") as out:
        score, pairs = csv.writer(tab), csv.writer(out)
        score.writerow(["model", "dataset", "trace", "method", *METRICS,
                        "clean_psnr", "P_bpp_est", "C0_fraction"])
        pairs.writerow(["model", "reference", "dataset", "trace", "a", "b", "metric",
                        "difference", "low", "high"])
        measured = {k: measures(v) for k, v in data.items()}
        first = next(iter(data.values()))
        for dataset, sel in subsets(first):
            labels = first["dataset"]
            weights = resample(labels[sel])
            for name, v in data.items():
                clean = (-10*np.log10(v["clean"][sel])).mean()
                rate = v["rate"][sel].mean()
                a = v["actions"][sel]
                x = measured[name][sel]
                gap = best_gap(x, weights)
                for i, net in enumerate(CHANNELS):
                    for k, metric in enumerate(METRICS[:5]):
                        pairs.writerow([name, "", dataset, net, "024/best", "006/best", metric,
                                        *gap[i, k]])
                    for j, method in enumerate(NAMES):
                        score.writerow([name, dataset, net, method, *x[:, i, j].mean(0), clean,
                                        rate, (a[:, j] == 1).mean() if j < 8 else ""])
                rivals = [""]
                if name == "gracep" and "grace" in data:
                    rivals.append("grace")
                if name in ("ssf3", "ssf7") and "ssf5" in data:
                    rivals.append("ssf5")
                for base in rivals:
                    z = x-measured[base][sel] if base else x
                    raw = np.stack([z[:, :, i]-z[:, :, j] for i, j in PAIRS], axis=2)
                    change = raw[:, 2:3]-raw[:, :1]
                    stats = intervals(np.concatenate([raw, change], axis=1), weights)
                    for i, trace in enumerate((*CHANNELS, "matched8-iid30")):
                        for j, (left, right) in enumerate(PAIRS):
                            for k, m in enumerate(METRICS):
                                pairs.writerow([name, base, dataset, trace, NAMES[left], NAMES[right],
                                                m, *stats[i, j, k]])


def dashboard(folder, data):
    controls = [(NAMES[a], NAMES[b]) for a, b in PAIRS]
    controls.insert(1, ("024/best", "006/best"))
    metrics = METRICS[:5]
    models = [m for m in ("grace", "gracep", "ssf3", "ssf5", "ssf7", "dcvc") if m in data]
    values, deltas = {}, {}
    with (folder/"cross-summary.csv").open(encoding="utf8") as file:
        for row in csv.DictReader(file):
            key = ",".join(row[k] for k in ("dataset", "trace", "model", "method"))
            values[key] = [float(row[k]) for k in metrics]
    with (folder/"cross-paired.csv").open(encoding="utf8") as file:
        for row in csv.DictReader(file):
            if row["reference"] or row["trace"] not in CHANNELS or row["metric"] not in metrics:
                continue
            i = controls.index((row["a"], row["b"]))
            key = ",".join([row["dataset"], row["trace"], row["model"], str(i),
                            str(metrics.index(row["metric"]))])
            deltas[key] = [float(row[k]) for k in ("difference", "low", "high")]
    size = (2+len(DATASETS))*len(CHANNELS)*len(models)
    require(len(values) == size*len(NAMES) and len(deltas) == size*len(metrics)*len(controls),
            "incomplete dashboard")
    payload = json.dumps(dict(models=models, metrics=metrics, methods=NAMES, nets=CHANNELS,
                              values=values, deltas=deltas, contrasts=controls), allow_nan=False)
    template = Path(__file__).with_name("dashboard.html").read_text(encoding="utf8")
    (folder/"cross.html").write_text(template.replace("__RESULTS__", payload), encoding="utf8")


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("manifest", type=Path, help="SHA256 and archive basename per line")
    cli.add_argument("--pixels", type=Path)
    cli.add_argument("--pixel-sha")
    args = cli.parse_args()
    ref, old = external(args.folder/"external-756.tar.gz", REFERENCE, LOCK)
    values = {}
    evidence = None
    if args.pixels:
        raw = args.pixels.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == args.pixel_sha, "pixel proof")
        evidence = json.loads(raw)["rows"]
        require(len(evidence) == 121 and all(0 <= r["err"] <= np.finfo(np.float32).eps
                                            for r in evidence), "normalization")
        print("maximum input difference", max(r["err"] for r in evidence))
    for line in args.manifest.read_text().splitlines():
        sha, path = line.split()
        name, v = load(args.folder/path, sha, ref, old)
        require(name not in values, "repeated codec")
        if evidence:
            route = "cpu" if name.startswith("grace") else "gpu"
            require(sorted(r["sha"] for r in evidence[:25]) == list(v["train"]), "pixel dev")
            for k, label in (("sha", "sha"), ("pixels", route)):
                require(list(v[k]) == [r[label] for r in evidence[25:]], "pixel evidence "+k)
            v["pixels"] = np.array([r["rgb"] for r in evidence[25:]])
        if values:
            for key in ("pixels", "train", "events"):
                require(np.array_equal(v[key], next(iter(values.values()))[key]), key)
        values[name] = v
        print(name, "max clean error", v["diff"].max(), "unique pixels", len(set(v["pixels"])))
    summarize(values, args.folder)
    dashboard(args.folder, values)


if __name__ == "__main__":
    main()
