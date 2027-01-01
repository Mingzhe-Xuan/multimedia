"""009 B. Replay synchronized and same-side core packet schedules."""
import hashlib

import numpy as np
import torch

from packetization.configs import root
from packetization.metrics.quality import mse
from packetization.network import derive_seed
from packetization.strategies import validate
from packetization.strategies.baselines import NAMES
from packetization_studies.audit import require
from packetization_studies.offline import load_controls
from . import DESIGN, clean_error, decode, spec
from .devmap import check_traces, inputs
from .fixed import shape
from .focal import halves

SOURCES = 25
PATTERNS = ("RLRLR", "LRLRL", "RRRRR", "LLLLL")
ARMS = tuple(scale+"-"+name for scale in ("C1", "H") for name in "NMRL")
D = 8 + tuple(NAMES).index("element_random")


def allocations(s, table):
    n = shape(s)
    masks, tail, core, swapped = halves(s, table)
    cap = s.units//10
    chunk = np.diff(np.arange(10)*11*n//9)
    extra = np.flatnonzero(s.sizes > cap)
    rest = masks.all(0)
    rest[tail] = False
    order = np.random.default_rng(derive_seed("idea009", s.seed, "rest"))
    fill = order.permutation(np.flatnonzero(rest))
    out = []
    for a, exchange in enumerate((swapped, core[1])):
        body = np.full(s.units, -1, np.int32)
        body[~masks[a]] = 0
        body[exchange] = np.repeat(np.arange(1, 10), chunk)
        body[fill] = np.repeat(np.arange(1, 10), cap-chunk)
        require(np.array_equal(np.flatnonzero(body < 0), np.sort(tail)), "lost units")
        direct, reflected = body.copy(), 9-body
        direct[tail] = reflected[tail] = extra
        out.extend((validate(s, direct), validate(s, reflected)))
    return np.stack(out), tail


def play(codec, frames, events, table):
    rows, refs = [], {}
    score = np.empty((8, 3, 15))
    for j, frame in enumerate(frames):
        if j % 5 == 0:
            refs.clear()
        s = spec(frame, j+1, "EP6")
        ids, tail = allocations(s, table)
        maps = torch.as_tensor(ids, device=frame.original.device)
        raw = np.concatenate(frame.planes).ravel().astype(float)
        hashes = [hashlib.sha256(a.astype("<i4").tobytes()).hexdigest() for a in ids]
        stats = [[np.bincount(a, weights=w, minlength=10) for w in (raw != 0, raw*raw)]
                 for a in ids]
        rows.append(dict(layout_sha=hashes, mass=stats, seed=np.uint64(s.seed),
                         tail=(len(tail), np.count_nonzero(raw[tail]))))
        initial = codec.initial if not j else frames[j-1].clean
        for r, bits in enumerate(events[:, j]):
            receive = torch.as_tensor(bits[:10], device=frame.original.device)
            for a in range(8):
                offset = (a//4)*2+int(PATTERNS[a % 4][j % 5] == "R")
                y = decode(codec, frame, receive[maps[offset]], bits[-1], refs.get((a, r), initial))
                refs[a, r] = y
                score[a, r, j] = float(mse(frame.original, y))
        if j % 5 == 0:
            for a in (0, 1, 4, 5):
                for r in range(3):
                    require(torch.equal(refs[a, r], refs[a+2, r]), "first frame divergence")
    require(np.isfinite(score).all(), "invalid score")
    info = {k: np.stack([z[k] for z in rows]) for k in rows[0]}
    return dict(**info, mse=score)


def measure(source):
    base, profiles = inputs(source)
    meta, controls = load_controls(root(), "width-653")
    table = controls["table"]
    require(meta["model_sha"] == source.codec.model_sha and meta["inputs"] == base.info["sources"],
            "calibration mismatch")
    rows = []
    for i in range(SOURCES):
        frames, sha = source.get(i)
        clean = np.array([clean_error(f) for f in frames])
        events = check_traces(base, i, sha, ("EP6",), clean)[0]
        rows.append(dict(**play(source.codec, frames, events, table), clean=clean, events=events))
        print("OBSERVED", i, flush=True)
    x = {k: np.stack([z[k] for z in rows]) for k in rows[0]}
    ep = DESIGN.channels.index("EP6")
    x["mse"] = np.concatenate((x["mse"].swapaxes(0, 1), base.mse[:, :, ep]), axis=0)
    passed = x["mse"] <= 2*x["clean"][None, :, None, :]
    require(np.array_equal(passed[8:], base.flags[:, :, ep]), "public scores changed")
    return dict(**x, passed=passed, profiles=profiles, table=table,
                methods=np.array(ARMS+tuple(NAMES)), patterns=np.array(PATTERNS))


def contrasts(passed):
    y = passed.astype(int).reshape(len(passed), SOURCES, 3, 3, 5)
    u = y[:8].reshape(2, 4, SOURCES, 3, 3, 5)
    require(np.array_equal(u[:, :2, ..., 0], u[:, 2:, ..., 0]), "unpaired anchors")
    effect = 50*(u[:, 0]+u[:, 1]-u[:, 2]-u[:, 3])
    windows = y.sum((2, 4))
    top = windows[[D, 6, 0]].max(0)
    count = windows.sum((1, 2))
    gap = int(top.sum()-count.max())
    delta = effect.mean((1, 2, 3, 4))
    diff = delta[0]-delta[1]
    checks = dict(direction=bool(delta[0] > 0), interaction=bool(diff >= 1-1e-12),
                  ceiling=gap >= 57)
    return dict(decision=all(checks.values()), checks=checks, scores=count.tolist(),
                best=(ARMS+tuple(NAMES))[int(count.argmax())], oracle=int(top.sum()),
                margin=100*gap/1125, measured=8*1125, delta=delta.tolist(), interaction=float(diff),
                by_phase=effect.mean((1, 2, 3)).tolist(), by_source=effect.mean((2, 3, 4)).tolist())


def summarize(x):
    y = x["passed"]
    require(y.shape == (8+len(NAMES), SOURCES, 3, 15) and y.dtype == np.bool_ and
            np.array_equal(y, x["mse"] <= 2*x["clean"][None, :, None, :]) and
            tuple(x["methods"]) == ARMS+tuple(NAMES), "invalid scores")
    return contrasts(y)
