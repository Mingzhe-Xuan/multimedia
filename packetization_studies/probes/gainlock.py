"""026 replication. Commit the entire development choice table before loading any network trace."""
import copy
from hashlib import sha256
import os

import numpy as np
import torch

from packetization.configs import root
from packetization_studies.audit import require
from packetization_studies.offline import aligned, load_controls
from . import clean_error
from .devmap import inputs, check_traces
from .gain import (ACTIVE, ANCHORS, FIELDS, NAMES, R, SOURCES, plan, replay,
                   summarize as original_summary)
from .transport import LOW


def seal(path, records):
    locked = {key: np.stack([row[key] for row in records]) for key in records[0]}
    with path.open("xb") as dst:
        np.savez_compressed(dst, **locked)
    stamp = sha256(path.read_bytes()).hexdigest()
    print("SEALED", stamp, flush=True)
    return stamp


def readback(path, stamp):
    require(sha256(path.read_bytes()).hexdigest() == stamp, "unsealed selection")
    with np.load(path, allow_pickle=False) as data:
        table = dict(data)
    return [{k: v[i] for k, v in table.items()} for i in range(len(table["heads"]))]


def measure(source):
    model = source.codec.model.grace_coder.gracemodel.model
    require(model.quantization_param == 1 and not model.resDecoder.training and
            not torch.backends.cudnn.allow_tf32, "diagnostic precision or quantization changed")
    reference = copy.deepcopy(model.resDecoder).float()
    net = copy.deepcopy(model.resDecoder).float()
    low = np.array([i for i, (p, _) in enumerate(source.items) if int(p.name[6:-4]) in LOW])
    require(len(low) == 12, "bad registration")
    records = []
    for i in low:
        frames, _ = source.get(int(i))
        for j in ANCHORS:
            records.append(plan(source.codec, net, reference, frames[j], j))
    path = root() / "jobs" / f"choices-gainlock-{os.environ['SLURM_JOB_ID']}.npz"
    stamp = seal(path, records)
    frozen = readback(path, stamp)
    del records
    public, profiles = inputs(source)
    meta, table = load_controls(root(), "width-653")
    info, support = load_controls(root(), "support-652")
    aligned(meta, info)
    require(np.array_equal(ACTIVE, table["table"][:34]) and meta["inputs"] == public.info["sources"]
            and meta["model_sha"] == source.codec.model_sha and np.array_equal(support["profiles"], profiles)
            and np.array_equal(low, np.sort(np.argsort(profiles[:, 1], kind="stable")[:12])),
            "profile or support changed")
    rows, traces = [], []
    for i in low:
        frames, sha = source.get(int(i))
        clean = np.array([clean_error(f) for f in frames])
        events = check_traces(public, i, sha, ("iid30",), clean)[0]
        traces.append(events)
        for j in ANCHORS:
            rows.append(replay(source.codec, frozen[len(rows)], frames, j, events))
        print("OBSERVED", int(i), flush=True)
    x = {k: np.stack([r[k] for r in rows]).reshape(12, 3, *np.shape(v)) for k, v in rows[0].items()}
    outer = np.setdiff1d(np.arange(128, 224), R+128)
    x.update(methods=np.array(NAMES), fields=np.array(FIELDS), events=np.array(traces),
             source_ids=low, profiles=profiles, units=R+128, lock_sha=np.array(stamp),
             outside_nonzero=support["nonzero"][low][:, ::5, outer],
             outside_energy=support["energy"][low][:, ::5, outer],
             passed=x["mse"] <= 2*x["clean"][..., None, None, None])
    prior, old = load_controls(root(), "gain-713")
    aligned(meta, prior)
    for k in old.keys()-{"samples", "seconds"}:
        require(np.array_equal(old[k], x[k]), "replication changed "+k)
    return x


def summarize(x):
    result = original_summary(x)
    projections = x["projections"][..., 0]
    result.update(same_as_original=True, both_positive=(projections > 0).all(-1).sum((0, 1)).tolist(),
                  individual=projections.mean((0, 1)).tolist(), background=x["background"].mean((0, 1)).tolist(),
                  template_means=x["cells"][:, :, :2, 0].mean((0, 1, 3)).tolist(),
                  outside_count=int(x["outside_nonzero"].sum()), lock_sha=str(x["lock_sha"]))
    return result
