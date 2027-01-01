"""011. Correlating two groups while conserving the exterior assignment."""
import hashlib

import numpy as np
import torch

from packetization.configs import root
from packetization.metrics.quality import mse
from packetization.network import derive_seed
from packetization.strategies import validate
from packetization_studies.audit import require
from packetization_studies.offline import load_controls
from . import clean_error, decode, spec
from .devmap import check_traces, inputs
from .fixed import positions, shape
from .focal import ANCHORS, CORE, interaction

SOURCES = 25
ACTIVE = np.array(CORE+(200, 177, 216, 203, 215, 43, 91, 22, 1, 81, 114, 70))


def groups(s, z):
    h, w = s.planes[0][1:]
    require(min(h, w) >= 8, "no interior grid")
    y, x = h//8, w//8
    # Relative site indices, with bottom and right remainders left outside.
    cells = (np.arange(h*w).reshape(h, w)[:8*y, :8*x]
             .reshape(8, y, 8, x).transpose(0, 2, 1, 3).reshape(64, y*x))
    motion = z[ACTIVE[ACTIVE < 128]][:, cells].astype(float)
    residual = z[ACTIVE[ACTIVE >= 128]][:, cells].astype(float)
    centered = motion - np.median(motion, axis=2, keepdims=True)
    mass = np.stack([(v*v).sum((0, 2)) for v in (centered, motion, residual)])
    total = mass.sum(1, keepdims=True)
    scaled = mass/np.where(total == 0, 1, total)
    score = .5*(scaled[:2]+scaled[2])
    side = np.arange(64).reshape(8, 2, 4).transpose(1, 0, 2).reshape(2, 32)
    order = np.argsort(-score[:, side], axis=-1, kind="stable")[:, :, :8]
    chosen = np.sort(np.take_along_axis(side[None], order, axis=2), axis=2)
    return cells, mass, chosen


def exterior(s, cells):
    n = shape(s)
    m = cells.shape[1]*16*len(ACTIVE)
    primary = positions(s)
    unused = np.setdiff1d(np.arange(224), ACTIVE)
    other = np.delete(np.arange(10), primary)
    spare = (unused[:, None]*n+np.arange(n)).ravel()
    labels = np.full(s.units, -1, dtype=np.int32)
    grid = np.random.default_rng(derive_seed("idea011-grid", s.seed))
    q = np.diff(np.arange(9)*34*n//8)
    labels.reshape(224, n)[ACTIVE] = grid.permutation(np.repeat(other, q)).reshape(34, n)
    swaps = spare[:2*m].reshape(2, 2, m//2)
    for j, v in enumerate(primary):
        labels[swaps[j]] = v
    free = s.sizes-np.bincount(labels[labels >= 0], minlength=10)
    fill = np.random.default_rng(derive_seed("idea011-fill", s.seed))
    labels[spare[2*m:]] = fill.permutation(np.repeat(np.arange(10), free))
    return validate(s, labels), swaps, spare


def selected(cells, n, choice):
    return np.array([(ACTIVE[:, None]*n + np.sort(cells[v].ravel())).ravel() for v in choice])


def exchange(s, background, swaps, ids, which=(0, 1)):
    result = background.copy()
    slots = positions(s)
    for side, focus in enumerate(which):
        i, j = ids[side], swaps[focus, side]
        result[i], result[j] = background[j], background[i]
        require((result[i] == slots[focus]).all(), "group divided")
    return validate(s, result)


def anchor(codec, frame, reference, t, events):
    s = spec(frame, t)
    n = shape(s)
    z = np.concatenate(frame.planes).reshape(224, n).astype(float)
    cells, money, choices = groups(s, z)
    background, swaps, spare = exterior(s, cells)
    require(not z.ravel()[spare].any(), "outside-active energy")
    primary = list(positions(s))
    masks = np.broadcast_to(events[:, None, None, :], (3, 2, 2, 11)).copy()
    for l, r in np.ndindex(2, 2):
        masks[:, l, r, primary] = [l, r]
    rows = []
    for choice in choices:
        ids = selected(cells, n, choice)
        mapping = exchange(s, background, swaps, ids)
        require(np.count_nonzero(mapping != background) == 2*ids.size, "unexpected exchanges")
        values = z.ravel()[ids]
        relevant = torch.tensor(mapping, device=reference.device)
        raw = []
        for i, l, r in np.ndindex((3, 2, 2)):
            state = masks[i, l, r]
            keep = torch.as_tensor(state[:10], device=reference.device)[relevant]
            y = decode(codec, frame, keep, state[-1], reference)
            raw.append(mse(frame.original, y))
        cross = np.intersect1d(choice[0][choice[0] % 8 == 3]+1, choice[1]).size
        rows.append(dict(mse=torch.stack(raw).cpu().numpy().reshape(3, 2, 2),
                         cross=cross, nz=(values != 0).sum(1), mass=money[:, choice].sum(-1),
                         units=ids.shape[1], layout_sha=hashlib.sha256(mapping.tobytes()).hexdigest()))
    row = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    overlap = np.array([np.intersect1d(*choices[:, side]).size for side in range(2)])
    return dict(**row, overlap=overlap, chosen=choices, masks=masks, cells=money, events=events,
                primary=primary, time=t, seed=np.uint64(s.seed), size=s.planes[0][1:],
                clean=clean_error(frame))


def measure(source):
    base, profiles = inputs(source)
    meta, controls = load_controls(root(), "width-653")
    require(np.array_equal(controls["table"][:34], ACTIVE) and
            meta["inputs"] == base.info["sources"] and meta["model_sha"] == source.codec.model_sha,
            "wrong support")
    result = []
    for i in range(SOURCES):
        frames, sha = source.get(i)
        clean = np.array([clean_error(f) for f in frames])
        events = check_traces(base, i, sha, ("iid30",), clean)[0]
        for j in ANCHORS:
            ref = source.codec.initial if j == 0 else frames[j-1].clean
            result.append(anchor(source.codec, frames[j], ref, j+1, events[:, j]))
        print("OBSERVED", i, flush=True)
    x = {k: np.stack([r[k] for r in result]).reshape(SOURCES, 3, *np.shape(v))
         for k, v in result[0].items()}
    return dict(**x, passed=x["mse"] <= 2*x["clean"][:, :, None, None, None, None],
                profiles=profiles, support=ACTIVE)


def effect(y):
    j = interaction(y)
    pattern = y.reshape(*y.shape[:-2], 4) @ np.array([8, 4, 2, 1])
    monotone = np.isin(pattern, [0, 1, 3, 5, 7, 15])
    net = j.sum((0, 1, 3))
    pos = (j.sum((1, 3)) > 0).sum(0)
    cleaned = (monotone*j).sum((0, 1, 3))
    checks = dict(net=bool(net[0] >= 54), count=bool(pos[0] >= 10),
                  energy=bool(net[0]-net[1] >= 22), monotone=bool(cleaned[0] >= 54))
    return dict(decision=all(checks.values()), checks=checks,
                patterns=[np.bincount(p.ravel(), minlength=16).tolist()
                          for p in np.moveaxis(pattern, 2, 0)], positive=pos.tolist(),
                net=net.tolist(), monotone=cleaned.tolist(), gain_pp=(21*net/225).tolist())


def summarize(x):
    y = x["passed"]
    require(y.shape == (25, 3, 2, 3, 2, 2) and np.isfinite(x["mse"]).all() and
            np.array_equal(y, x["mse"] <= 2*x["clean"][:, :, None, None, None, None]),
            "bad observations")
    ji = interaction(y)
    delta = 21*np.stack((ji[:, :, 0], ji[:, :, 1], ji[:, :, 0]-ji[:, :, 1]), axis=-1)
    source = delta.mean((1, 2))
    sample = np.random.default_rng(314159).integers(0, SOURCES, size=(10000, SOURCES))
    groups = {}

    def report(name, label):
        q = np.broadcast_to(label, (25, 3, 3))
        groups[name] = {str(key): [int((q == key).sum()), delta[q == key].mean(0).tolist()]
                        for key in np.unique(q)}

    report("repeat", np.arange(3))
    report("frame", x["time"][..., None])
    report("same", (x["overlap"].sum(-1) == 16)[..., None])
    for a, tag in enumerate(("I", "E")):
        report("cross_"+tag, x["cross"][:, :, a, None])
    report("refresh", x["events"][..., -1])
    report("exterior_lost", (~x["masks"][:, :, :, 1, 1, :10]).sum(-1))
    report("sites", x["size"].prod(-1)[..., None])
    for i, tag in enumerate(("spatial", "temporal")):
        order = x["profiles"][:, i].argsort(kind="stable")
        report(tag, (np.argsort(order) >= 12)[:, None, None])
    return dict(**effect(y), measured=int(y.size), groups=groups,
                continuous=interaction(x["mse"]).mean((0, 1, 3)).tolist(),
                source=source.tolist(), omitted=((source.sum(0)-source)/24).tolist(),
                ci=np.percentile(source[sample].mean(1), [2.5, 97.5], axis=0).tolist())
