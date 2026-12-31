"""Validate complete paired records, regenerate loss events and report oracles."""
import gzip
import json
import math
from pathlib import Path

import numpy as np

from packetization.configs import Design, VERSION
from packetization.datasets import digest
from packetization.metrics import Panel, psnr
from packetization.network.diagnostics import describe
from packetization.strategies import HEADER_BYTES
from .plan import episodes, mask_id


def write_json(path, value):
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True)
        f.write("\n")
    tmp.rename(path)


def panel(meta):
    cfg = meta["design"]
    return Panel(tuple(meta["strategies"]), tuple(row["sample"] for row in meta["inputs"]),
                 tuple(cfg["channels"]), cfg["repeats"], 15 if cfg["codec"] == "grace" else 1)


def read_rows(folder):
    with gzip.open(folder / "records.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def verify(row, design, expected, hashes):
    if hashes[row["sample"]] != row["source_sha"]:
        raise ValueError("source mismatch")
    trace_sha, stream = expected[row["sample"]][row["channel"]][row["repeat"]]
    events = "".join("1" if x else "0" for x in stream[row["frame"]-1])
    if (row["trace"] != trace_sha or row["events"] != events or
            row["mask"] != mask_id(row["layout"], events)):
        raise ValueError("trace mismatch")
    n = len(bytes.fromhex(row["header"]))
    if (n > HEADER_BYTES or n * design.packets != row["selector_bytes"] or
            row["reserved_bytes"] != HEADER_BYTES * design.packets):
        raise ValueError("header mismatch")
    for name in ("", "clean_"):
        value = psnr(row[name+"mse"])
        obs = row[name+"psnr"]
        if (value is None) != (obs is None) or (value is not None and abs(value-obs) > 1e-8):
            raise ValueError("PSNR mismatch")
    for name in ("bpp", "selection_ms", "receive_ms"):
        if not math.isfinite(row[name]) or row[name] < 0:
            raise ValueError("bad nonnegative statistic")
    if not row["failure"] and not math.isfinite(row["ssim"]):
        raise ValueError("missing structural similarity")
    if design.split == "test" and not row["failure"] and not math.isfinite(row["lpips"]):
        raise ValueError("missing LPIPS")


def distribution(values):
    valid = np.asarray([x for x in values if x is not None])
    if not len(valid):
        return dict(n=0)
    return dict(n=len(valid), mean=float(valid.mean()), variance=float(valid.var()),
                p05=float(np.percentile(valid, 5)), p95=float(np.percentile(valid, 95)))


def summarize(meta, rows):
    design = Design(**{**meta["design"], "channels": tuple(meta["design"]["channels"])})
    design.check()
    if meta["protocol"] != VERSION:
        raise ValueError("wrong protocol")
    hashes = {item["sample"]: item["source_sha"] for item in meta["inputs"]}
    expected = {name: episodes(design, sha) for name, sha in hashes.items()}
    comparisons = panel(meta)
    fields = ("psnr", "ssim", "lpips", "bpp", "selection_ms", "receive_ms",
              "selector_bytes", "crop_mse", "clean_psnr")
    auxiliary = {m: {name: [] for name in fields} for m in comparisons.methods}
    failures = {m: 0 for m in comparisons.methods}

    def checked():
        for row in rows:
            verify(row, design, expected, hashes)
            m = row["strategy"]
            failures[m] += int(bool(row["failure"]))
            for name in fields:
                auxiliary[m][name].append(row.get(name))
            yield row

    matrix = comparisons.matrix(checked())
    result = comparisons.summary(matrix)
    result["auxiliary"] = {m: {k: distribution(values) for k, values in data.items()}
                           for m, data in auxiliary.items()}
    result["failures"] = failures
    result["observed_event_loss"] = {
        c: float(np.mean([1.-s.mean() for item in expected.values() for _, s in item[c]]))
        for c in design.channels
    }
    result["event_profiles"] = {
        c: describe(c, [item[c] for item in expected.values()], design.codec)
        for c in design.channels
    }
    result["n_rows"] = matrix.size
    return result, matrix


def read_run(folder):
    folder = Path(folder)
    complete = json.loads((folder / "complete.json").read_text())
    for name in ("meta.json", "records.jsonl.gz", "report.json"):
        if digest(folder / name) != complete["files"][name]:
            raise ValueError(f"changed run file: {name}")
    meta = json.loads((folder / "meta.json").read_text())
    derived, matrix = summarize(meta, read_rows(folder))
    if derived != json.loads((folder / "report.json").read_text()):
        raise ValueError("stored summary differs")
    return meta, derived, matrix
