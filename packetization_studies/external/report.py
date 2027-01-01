"""Audit a transferred archive on CPU, comparing policies within each source."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import tarfile

import numpy as np

from packetization_studies.audit import require
from . import CHANNELS, DATASETS, METHODS, N, R, events, predict, stats

LOCK = "f3a3981d89e9c735c0fbd2f06175e3ca69349a5839dddd617f5a072c36a4ec77"


def audit(row, expected, model):
    require([str(row[k]) for k in ("dataset", "sample")] == expected, "order")
    a = predict(model, row["feature"])
    e = events(str(row["sha"]))
    require(np.array_equal(a, row["actions"]), "causality")
    require(np.array_equal(e, row["events"]), "loss traces")
    for j in (1, 2):
        require(np.array_equal(e[0, ..., -1], e[j, ..., -1])
                and np.array_equal(e[0, ..., :10].sum((1, 2)), e[j, ..., :10].sum((1, 2))),
                "different loss budget")
    for key in ("mse", "ssim"):
        data = row[key]
        require(data.shape == (len(CHANNELS), len(METHODS), R, 15), "axes")
        for t in range(15):
            seen = {}
            for k, actions in enumerate(a):
                path = tuple(actions[t//5*5:t+1])
                v = data[:, k, :, t]
                require(np.array_equal(seen.setdefault(path, v), v), "prefix changed")
    require(row["clean"].shape == (15,) and row["layout"].shape == (15, 2), "layout")


def load(path, checksum, lock_sha):
    require(hashlib.sha256(path.read_bytes()).hexdigest() == checksum, "archive")
    with tarfile.open(path) as archive:
        files = {Path(f.name).name: f for f in archive if f.isfile()}
        require(len(files) == 1+N*len(DATASETS), "incomplete archive")
        raw = archive.extractfile(files["lock.json"]).read()
        require(hashlib.sha256(raw).hexdigest() == lock_sha, "lock")
        lock = json.loads(raw)
        require(tuple(lock["channels"]) == CHANNELS and tuple(lock["methods"]) == METHODS
                and lock["repeats"] == R and len(lock["names"]) == N*len(DATASETS), "config")
        rows = []
        for i, expected in enumerate(lock["names"]):
            data = archive.extractfile(files[f"{i:03d}.npz"]).read()
            with np.load(io.BytesIO(data), allow_pickle=False) as z:
                row = dict(z)
            audit(row, expected, lock["model"])
            rows.append(row)
    all_rows = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    require(len(set(all_rows["sha"])) == len(rows), "repeated video")
    require(np.array_equal(all_rows["dataset"], np.tile(DATASETS, N)), "dataset balance")
    return lock, all_rows


def runs(e):
    received = e[..., :10].reshape(-1, 150)
    lost = ~received
    start = np.count_nonzero(lost[:, 0])+np.count_nonzero(received[:, :-1] & lost[:, 1:])
    return dict(data_loss_pct=float(100*lost.mean()), refresh_loss_pct=float(100*(~e[..., -1]).mean()),
                mean_run=float(lost.sum()/start) if start else 0.)


def interval(v):
    # v contains one paired contrast per video after averaging repeats.
    draws = np.random.default_rng(314159).integers(len(v), size=(10000, len(v)))
    return [float(v.mean()), *np.percentile(v[draws].mean(1), [2.5, 97.5]).tolist()]


def compare(a):
    clean, mse, ssim = a["clean"], a["mse"], a["ssim"]
    passed = mse <= 2*clean[:, None, None, None, :]
    points = passed.sum(-1)
    gap = points[:, :, 4]-points[:, :, 3]
    out = {}
    for c, channel in enumerate(CHANNELS):
        diff = gap[:, c]
        mean = diff.mean(1)*100/15
        baseline = gap[:, 0]
        item = stats(clean, mse[:, c], ssim[:, c])
        for j, name in enumerate(METHODS):
            delta = (points[:, c, j]-points[:, 0, j]).mean(1)*100/15
            item["methods"][name]["vs_iid30_pp"] = interval(delta)
        fixed = points[:, c, 1]-points[:, c, 0]
        fixed_base = points[:, 0, 1]-points[:, 0, 0]
        item["concentration_vs_spread_pp"] = interval(fixed.mean(1)*100/15)
        item["fixed_gap_change_pp"] = interval((fixed-fixed_base).mean(1)*100/15)
        item.update(runs(a["events"][:, c]))
        item.update(positive=int((mean > 0).sum()), negative=int((mean < 0).sum()),
                    flip_videos=int(((diff.min(1) < 0) & (diff.max(1) > 0)).sum()),
                    win_tie_loss=[int((np.sign(diff) == sign).sum()) for sign in (1, 0, -1)],
                    gap_change_pp=interval(mean-baseline.mean(1)*100/15),
                    flip_vs_iid30=int(((diff*baseline) < 0).sum()),
                    within_video_sd_pp=float(np.sqrt(diff.var(axis=1, ddof=1).mean())*100/15))
        out[channel] = item
    return out


def summarize(lock, rows):
    report = dict(job=lock["job"], revision=lock["rev"], datasets={})
    for dataset in (*DATASETS, "all"):
        which = np.ones(len(rows["sha"]), bool) if dataset == "all" else rows["dataset"] == dataset
        a = {k: v[which] for k, v in rows.items()}
        report["datasets"][dataset] = compare(a)
        report.setdefault("action_counts", {})[dataset] = a["actions"].sum((0, 2)).tolist()
    a = rows["actions"]
    changed = a[:, 3] != a[:, 4]
    report["different"] = dict(frames=int(changed.sum()),
                               windows=int(changed.reshape(-1, 5).any(1).sum()),
                               videos=int(changed.any(1).sum()))
    signature = np.column_stack((rows["feature"].reshape(len(a), -1), rows["clean"]))
    _, group, size = np.unique(signature, axis=0, return_inverse=True, return_counts=True)
    keep = size[group.ravel()] == 1
    if keep.any() and not keep.all():
        passed = rows["mse"] <= 2*rows["clean"][:, None, None, None, :]
        scores = passed[keep].mean((-1, -2))*100
        report["sensitivity"] = dict(n=int(keep.sum()), gaps={
            ch: interval(scores[:, c, 4]-scores[:, c, 3]) for c, ch in enumerate(CHANNELS)})
    return report


def export(rows, path):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        output = csv.writer(f)
        output.writerow(["dataset", "video", "sha256", "channel", "repeat", "data_lost_150",
                         "refresh_lost_15", "mean_data_loss_run", "method", "path",
                         "passed_15", "PSNR_dB", "SSIM", "MSE"])
        for i, dataset in enumerate(rows["dataset"]):
            for c, channel in enumerate(CHANNELS):
                for j, method in enumerate(METHODS):
                    actions = "".join("DC"[b] for b in rows["actions"][i, j])
                    for t, e in enumerate(rows["events"][i, c]):
                        err = rows["mse"][i, c, j, t]
                        passed = int((err <= 2*rows["clean"][i]).sum())
                        psnr = (-10*np.log10(err)).mean() if err.min() > 0 else None
                        output.writerow([dataset, rows["sample"][i], rows["sha"][i], channel,
                                         t+1, (~e[:, :10]).sum(), (~e[:, 10]).sum(),
                                         runs(e)["mean_run"], method, actions, passed, psnr,
                                         rows["ssim"][i, c, j, t].mean(), err.mean()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("sha")
    parser.add_argument("--lock", default=LOCK)
    args = parser.parse_args()
    lock, rows = load(args.archive, args.sha, args.lock)
    report = summarize(lock, rows)
    dest = args.archive.with_suffix(".json")
    dest.write_text(json.dumps(report, indent=2, allow_nan=False))
    export(rows, args.archive.with_suffix("").with_suffix(".csv"))
    for dataset, table in report["datasets"].items():
        for name, entry in table.items():
            print(dataset, name, [round(m["rate"], 2) for m in entry["methods"].values()],
                  entry["contrasts"][0]["ci95_pp"], entry["gap_change_pp"])
    print(dest)
