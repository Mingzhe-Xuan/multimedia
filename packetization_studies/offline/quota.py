"""Check the raw benchmark records against the quota arm of study 002."""
import json
import re

import numpy as np

from packetization.benchmark.plan import mask_id
from packetization.benchmark.report import read_rows, read_run
from packetization_studies.audit import DEV, digest, require
from . import aligned, load_controls


def verify(rows, data, method="idea_901", arm="quota"):
    j = list(data["methods"]).index(arm)
    channels = list(data["channels"])
    sources = list(data["samples"])
    require(channels == ["iid10", "iid30"] and len(set(sources)) == len(sources), "wrong axes")
    seen = np.zeros(data["passed"][j].shape, dtype=bool)
    layouts = set()
    for r in rows:
        if r["channel"] not in channels or r["strategy"] != method:
            continue
        n, c, i, t = (sources.index(r["sample"]), channels.index(r["channel"]),
                      r["repeat"], r["frame"]-1)
        require(0 <= i < seen.shape[2] and 0 <= t < seen.shape[3] and not seen[n, c, i, t],
                "invalid or duplicate record")
        seen[n, c, i, t] = True
        layouts.add((n, t))
        bits = "".join("1" if x else "0" for x in data["events"][n, c, i, t])
        require(r["layout"] == data["layout_sha"][n, t, j] and
                r["header"] == data["header"][n, t, j] and
                r["events"] == bits and r["mask"] == mask_id(r["layout"], bits),
                "different assignment or trace")
        require(not r["failure"] and r["clean_mse"] == data["clean"][n, t] and
                r["bpp"] == data["bpp"][n, t] and
                r["mse"] == data["mse"][j, n, c, i, t] and
                r["passed"] == data["passed"][j, n, c, i, t], "different reconstruction")
    require(seen.all(), "incomplete comparison")
    return dict(strategy=method, arm=arm, matched_layouts=len(layouts),
                matched_decodes=int(seen.size), wins=data["passed"][j].sum((0, 2, 3)).tolist())


def run(root, run_id):
    require(bool(re.fullmatch(r"quota-[0-9]+", run_id)), "expected a development quota run")
    folder = root / "runs" / run_id
    meta, controls = load_controls(root, "coupling-650")
    before = json.loads((folder / "meta.json").read_text())
    aligned(meta, before)
    require([i["sample"] for i in before["inputs"]] == DEV and
            before["strategies"] == ["idea_901"], "changed study")
    checked, _, _ = read_run(folder)
    require(before == checked, "metadata changed")
    result = verify(read_rows(folder), controls)
    result.update(run=run_id, complete_sha=digest(folder/"complete.json"))
    return result
