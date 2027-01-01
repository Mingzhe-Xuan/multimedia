"""009. Paired branch-level interventions across two consecutive P frames."""
import hashlib

import numpy as np
import torch

from packetization.configs import root
from packetization.metrics.quality import mse
from packetization.network import EP, derive_seed
from packetization_studies.audit import require
from packetization_studies.offline import load_controls
from . import clean_error, decode, spec
from .devmap import check_traces, inputs
from .fixed import shape

SOURCES = 25
ANCHORS = np.array([0, 5, 10])
CORE = (23, 27, 125, 95, 178, 131, 193, 139, 182, 163, 198, 207,
        166, 187, 137, 158, 154, 134, 171, 164, 217, 150)


def marginal(gap):
    law = EP["EP6"]
    ok = np.array([1., 0., 1.])
    return float((law.equilibrium()*ok) @ np.linalg.matrix_power(law.transition(), gap) @ ok)


def halves(s, table):
    n = shape(s)
    require(len(table) == 112 and len(np.unique(table)) == 112 and
            tuple(table[:22]) == CORE and table.max() < 224 and table.min() >= 0, "wrong table")
    k = np.zeros(224, bool)
    k[table[:22]] = True
    v = np.ones(224, bool)
    v[table] = False

    def order(key, mask):
        return np.random.default_rng(derive_seed("idea009", s.seed, key)).permutation(
            np.flatnonzero(mask.repeat(n)))

    core = order("core", k).reshape(2, -1)
    filler = order("filler", v)
    cap, r = divmod(s.units, 10)
    offset = r+cap-22*n
    tail = filler[:r]
    base = filler[r:offset]
    swapped = filler[offset:offset+11*n]
    focal = np.stack([np.concatenate((core[0], base, value)) for value in (core[1], swapped)])
    masks = np.ones((2, s.units), bool)
    for a in range(2):
        masks[a, focal[a]] = False
    require(focal.shape == (2, cap) and masks[:, tail].all() and
            np.all((~masks).sum(1) == cap) and ((~masks[0]) & masks[1]).sum() == 11*n,
            "overlapping masses or tail lost")
    return masks, tail, core, swapped


def branch(codec, frames, previous, panel):
    out = []
    for a in range(2):
        values = []
        for b0 in range(2):
            x = decode(codec, frames[0], panel[0, a, b0], True, previous)
            if b0:
                require(torch.allclose(x, frames[0].clean, rtol=0, atol=1e-5), "first intact mismatch")
            values.append(float(mse(frames[0].original, x)))
            for b1 in range(2):
                y = decode(codec, frames[1], panel[1, a, b1], True, x)
                if b0 and b1:
                    require(torch.allclose(y, frames[1].clean, rtol=0, atol=1e-5), "pair intact mismatch")
                values.append(float(mse(frames[1].original, y)))
        out.append(values)
    return np.array(out).reshape(2, 2, 3)


def intervention(frame, t, table):
    s = spec(frame, t, "EP6")
    masks, tail, core, swapped = halves(s, table)
    z = np.concatenate(frame.planes).ravel().astype(float)

    def energy(a):
        return (len(a), np.count_nonzero(a), np.sum(a*a))

    def checksum(v):
        return hashlib.sha256(v.tobytes()).hexdigest()

    row = dict(sites=shape(s), seed=np.uint64(s.seed), mass=[energy(z[~m]) for m in masks],
               pieces=[energy(z[a]) for a in (*core, swapped, tail)],
               hashes=[checksum(np.packbits(m)) for m in masks])
    return np.stack((masks, np.ones_like(masks)), 1), row


def sample(source, base, index, table):
    frames, sha = source.get(index)
    clean = np.array([clean_error(f) for f in frames])
    events = check_traces(base, index, sha, ("EP6",), clean)[0]
    rows = []
    for j in ANCHORS:
        pair = frames[j:j+2]
        previous = source.codec.initial if not j else frames[j-1].clean
        masks, records = zip(*(intervention(f, j+h+1, table) for h, f in enumerate(pair)))
        panel = torch.as_tensor(np.stack(masks), device=previous.device)
        raw = branch(source.codec, pair, previous, panel)
        row = {k: np.stack([z[k] for z in records]) for k in records[0]}
        require(np.isfinite(raw).all(), "nonfinite output")
        target = clean[j:j+2]
        row.update(mse=raw, clean=target, packets=events[:, j:j+2], time=j+1,
                   passed=raw <= 2*target[[0, 1, 1]])
        rows.append(row)
    return rows


def measure(source):
    base, _ = inputs(source)
    meta, anchors = load_controls(root(), "width-653")
    table = anchors["table"]
    require(meta["model_sha"] == source.codec.model_sha and meta["inputs"] == base.info["sources"],
            "calibration mismatch")
    rows = []
    for i in range(SOURCES):
        rows.extend(sample(source, base, i, table))
        print("OBSERVED", i, flush=True)
    x = {k: np.array([row[k] for row in rows]).reshape(SOURCES, 3, *np.shape(item))
         for k, item in rows[0].items()}
    x["table"] = table
    return x


def interaction(y):
    x = y.astype(float)
    return x[..., 0, 0]+x[..., 1, 1]-x[..., 0, 1]-x[..., 1, 0]


def pattern(y):
    first, second = y[..., 0], y[..., 1:]
    require(first[..., 1].all() and second[..., 1, 1].all(), "full delivery failure")
    bits = second.reshape(*second.shape[:-2], 4) @ np.array([8, 4, 2, 1])
    severe = ~first[..., 0] & (bits == 1)
    moderate = first[..., 0] & (bits == 7)
    return severe, moderate, bits


def summarize(x):
    y = x["passed"]
    require(y.shape == (25, 3, 2, 2, 3) and y.dtype == np.bool_ and
            np.array_equal(x["time"], np.tile(ANCHORS+1, (SOURCES, 1))) and
            tuple(x["table"][:22]) == CORE, "wrong panel")
    clean = x["clean"][:, :, None, None, [0, 1, 1]]
    require(np.array_equal(y, x["mse"] <= 2*clean), "wrong score")
    severe, moderate, bits = pattern(y)
    flip = severe[..., 0] & moderate[..., 1]
    opposite = moderate[..., 0] & severe[..., 1]
    j = interaction(y[..., 1:])
    continuous = interaction(x["mse"][..., 1:]/clean[..., 1:])
    p2, p11, p20 = [marginal(i) for i in (2, 11, 20)]
    delta = p2-p11
    balanced = (p2+p20)/2-p11
    diff = j[..., 0]-j[..., 1]
    added = float(100*delta*diff.mean())
    passes = dict(frequency=int(flip.sum()) >= 8, coverage=int(flip.any(1).sum()) >= 4,
                  interaction=added >= 1)
    ev = x["packets"].astype(int)
    weights = (ev[..., 0, 9]-ev[..., 0, 0])*(ev[..., 1, 0]-ev[..., 1, 9])*.5
    return dict(decision=all(passes.values()), checks=passes, measured=int(y.size),
                arms=["C1", "H"], flip=int(flip.sum()), reverse=int(opposite.sum()),
                by_source=flip.sum(1).tolist(), sources=int(flip.any(1).sum()),
                severe=severe.sum((0, 1)).tolist(), moderate=moderate.sum((0, 1)).tolist(),
                patterns=[np.bincount(z.ravel(), minlength=16).tolist() for z in bits.transpose(2, 0, 1)],
                paired=diff.tolist(), J=j.mean((0, 1)).tolist(),
                relative_mse_interaction=continuous.mean((0, 1)).tolist(),
                raw_mse_interaction=interaction(x["mse"][..., 1:]).mean((0, 1)).tolist(),
                p=[p2, p11, p20], delta_pp=added, balanced_pp=float(100*balanced*diff.mean()),
                diagnostic_WJ_pp=float(100*(weights*diff[..., None]).mean()),
                zero_weight=int((weights == 0).sum()))
