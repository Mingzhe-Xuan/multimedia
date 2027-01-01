"""013 A. Change channel identities at equal received motion slot counts."""
import hashlib
import os

import numpy as np
import torch

from packetization.configs import root
from packetization.metrics.quality import mse
from packetization_studies.audit import require
from . import spec, clean_error, decode
from .devmap import inputs, check_traces
from .focal import ANCHORS, CORE
from .spectrum import positions

SOURCES = 25
CHANNELS = list(CORE[:4])
PAIRS = np.array([[0, 1, 2, 3], [0, 2, 1, 3], [0, 3, 1, 2]])
ARMS = ("best", "worst", "norm", "raw", "permuted", "dot", "q0", "q1", "q2")
KINDS = ("B", "S", "matched")


@torch.no_grad()
def responses(model):
    param = next(model.parameters())
    v = torch.zeros((1, 128, 17, 17), device=param.device, dtype=param.dtype)
    zero = model(v).double()
    require(tuple(zero.shape) == (1, 2, 272, 272) and not model.training,
            "unexpected synthesis output")
    vec, power, hashes = [], [], []
    for c in CHANNELS:
        for sign in (1, -1):
            v.zero_()
            v[0, c, 8, 8] = sign
            diff = (model(v).double()-zero).squeeze(0)
            hashes.append(hashlib.sha256(diff.cpu().numpy().tobytes()).hexdigest())
            vec.append((diff.sum((1, 2))/256).cpu().numpy())
            power.append(diff.square().sum((1, 2)).cpu().numpy())
    return dict(vector=np.array(vec).reshape(4, 2, 2), power=np.array(power).reshape(4, 2, 2),
                response_sha=np.array(hashes).reshape(4, 2))


def templates(s):
    base, tail = positions(s, 0)
    h, w = tail.shape
    y, x = np.indices((h, w))
    z = (4*(x % 5)+5*(y % 2)) % 10
    slots = (z[None]+np.array([0, 1, 5, 6])[:, None, None]) % 10
    table = np.tile(base[CHANNELS], (3, 1, 1, 1))
    for i, q in enumerate(PAIRS):
        table[i] = np.where(tail[None], base[CHANNELS], slots[q.argsort()])
    require(np.all(np.sort(table, axis=1) == np.sort(table[0], axis=0)), "slot mismatch")
    for k, c in enumerate(CHANNELS):
        counts = np.bincount(base[c].ravel(), minlength=10)
        for row in table[:, k]:
            require(np.array_equal(counts, np.bincount(row.ravel(), minlength=10)), "quota")
    return table, tail


def masks():
    indices = (np.arange(10)[:, None]-np.arange(10)) % 10
    return np.array([np.isin(indices, seq).T for seq in ([0, 1, 2], [0, 3, 6], [0, 4, 8])])


def permuted(vec):
    norm = np.linalg.norm(vec, axis=-1)
    out = vec.copy()
    for k in range(2):
        active = np.flatnonzero(norm[:, k])
        targets = np.roll(active, -1)
        out[active, k] = (vec[targets, k]/norm[targets, k, None])*norm[active, k, None]
    require(np.allclose(norm, np.linalg.norm(out, axis=-1)), "changed response magnitude")
    return out


def scores(motion, vec, interior):
    z = motion[:, interior].astype(float)
    unit = vec[np.arange(4)[:, None], (z < 0).astype(int)]
    b = np.abs(z[..., None])*unit
    power = (b*b).sum(-1)
    value = z*z
    fake = np.abs(z[..., None])*permuted(vec)[np.arange(4)[:, None], (z < 0).astype(int)]

    def pair(i, j):
        def minimum(x):
            m, n = x[i], x[j]
            a = m[:, 0]**2+n[:, 0]**2
            d = m[:, 1]**2+n[:, 1]**2
            c = m[:, 0]*m[:, 1]+n[:, 0]*n[:, 1]
            return np.maximum(0., (a+d-np.sqrt((a-d)**2+4*c**2))/2)
        return np.array([minimum(b).sum(), np.minimum(power[i], power[j]).sum(),
                         np.minimum(value[i], value[j]).sum(), minimum(fake).sum(),
                         -(b[i]*b[j]).sum()])

    u, v = power.sum(), value.sum()
    den = np.array([u, u, v, u, u])[:, None]
    table = np.stack([pair(i, j)+pair(k, l) for i, j, k, l in PAIRS], axis=1)
    table[:4] *= 2/np.where(den[:4] > 0, den[:4], 1)
    best = np.argmax(table >= table.max(1, keepdims=True)-1e-12, axis=1)
    worst = np.argmax(table[0] <= table[0].min()+1e-12)
    return table, np.r_[best[0], worst, best[1:], np.arange(3)]


def read_flow(model, codec, frame, keep, ref):
    recorded = []
    handle = model.register_forward_hook(lambda m, args, out: recorded.append(out.detach().clone()))
    try:
        image = decode(codec, frame, keep, True, ref)
    finally:
        handle.remove()
    require(len(recorded) == 1, "expected exactly one synthesis call")
    flow = recorded[0]
    h, w = frame.planes[0].shape[1:]
    require(tuple(flow.shape) == (1, 2, h*16, w*16), "wrong flow size")
    return image, flow[0].double()


def endpoint(err):
    sq = err.square()
    axes = sq.mean((1, 2))
    order = torch.sort(sq.sum(0).flatten()).values
    rank = (len(order)-1)*.95
    i = int(rank)
    p95 = torch.lerp(order[i].sqrt(), order[i+1].sqrt(), rank-i)
    return torch.stack((axes[0], axes[1], p95))


def anchor(codec, frame, t, ref, vector, path):
    s = spec(frame, t, "EP6")
    table, tail = templates(s)
    motion = frame.planes[0][CHANNELS].astype(float)
    score, choices = scores(motion, vector, ~tail)
    with path.open("xb") as stream:
        np.savez(stream, score=score, choices=choices, response=vector)
    pinned = hashlib.sha256(path.read_bytes()).hexdigest()
    model = codec.model.grace_coder.gracemodel.model.mvDecoder
    received = torch.ones_like(frame.encoded.code, dtype=torch.bool)
    full, flow = read_flow(model, codec, frame, received, ref)
    err = float((full-frame.clean).abs().max())
    require(err <= 1e-5, "clean mismatch")
    lost = masks()
    labels = torch.as_tensor(table, device=ref.device)
    erase = torch.as_tensor(lost, device=ref.device)
    mv = received[:frame.planes[0].size].view(frame.planes[0].shape)
    masses = np.empty((3, 3, 10, 4, 2))
    run = []
    for q, m, k in np.ndindex((3, 3, 10)):
        drop = lost[m, k][table[q]]
        mv[CHANNELS] = ~erase[m, k][labels[q]]
        masses[q, m, k, :, 0] = (drop & (motion != 0)).sum((1, 2))
        masses[q, m, k, :, 1] = ((motion**2)*drop).sum((1, 2))
        out, f = read_flow(model, codec, frame, received, ref)
        run.append(torch.cat((mse(frame.original, out).double().reshape(1), endpoint(f-flow))))
    raw = torch.stack(run).cpu().numpy().reshape(3, 3, 10, 4)
    expect = np.stack([(motion != 0).sum((1, 2)), (motion**2).sum((1, 2))], axis=1)
    require(np.all(masses.sum(2) == 3*expect), "exposure changed")
    return dict(choices=choices, score=score, lock=pinned, seed=np.uint64(s.seed), time=t,
                geometry=motion.shape, border=tail.sum(), exposure=masses, clean=clean_error(frame),
                error=err, mse=raw[..., 0], axes=raw[..., 1:3], p95=raw[..., 3],
                layout_sha=[hashlib.sha256(v.tobytes()).hexdigest() for v in table])


def measure(source):
    public, _ = inputs(source)
    model = source.codec.model.grace_coder.gracemodel.model.mvDecoder
    observed = responses(model)
    path = root() / "reports" / ("compass-"+os.environ["SLURM_JOB_ID"]) / "choices"
    path.mkdir()
    rows = []
    for i in range(SOURCES):
        frames, sha = source.get(i)
        check_traces(public, i, sha, ("EP6",), np.array([clean_error(f) for f in frames]))
        for j in ANCHORS:
            ref = source.codec.initial if not j else frames[j-1].clean
            rows.append(anchor(source.codec, frames[j], j+1, ref, observed["vector"],
                               path/f"{i}-{j+1}.npz"))
        print("OBSERVED", i, flush=True)
    data = {key: np.stack([r[key] for r in rows]).reshape(SOURCES, 3, *np.shape(v))
            for key, v in rows[0].items()}
    return dict(**observed, **data, masks=masks(),
                passed=data["mse"] <= 2*data["clean"][:, :, None, None, None])


def totals(x, key):
    i, j = np.indices((SOURCES, 3))
    return x[key][i[..., None], j[..., None], x["choices"]]


def summarize(x):
    raw, passed = x["mse"], x["passed"]
    require(raw.shape == (25, 3, 3, 3, 10) and
            np.array_equal(raw <= 2*x["clean"][:, :, None, None, None], passed) and
            np.array_equal(x["masks"], masks()), "mismatched compass panel")
    e = totals(x, "axes").sum(-1)
    y = totals(x, "passed").astype(int)
    by_source = e.mean((1, 4))
    mean = by_source.mean(0)
    base = float(mean[1, 0])
    best = float(mean[0, 0])
    rel = 1-best/base if base > 0 else None
    better = int((by_source[:, 0, 0] < by_source[:, 1, 0]).sum())
    gap = y[:, :, 0]-y[:, :, 1]
    counts = gap.sum((0, 1, 3))
    checks = dict(endpoint=bool(rel is not None and rel >= .1), sources=better >= 15,
                  gain=int(counts[0]) >= 23, selective=int(counts[0]-counts[1]) >= 15)
    diff = gap.mean((1, 3))*100
    draw = np.random.default_rng(314159).integers(0, 25, (10000, 25))
    return dict(decision=all(checks.values()), checks=checks, methods=list(ARMS),
                masks=list(KINDS), measured=int(passed.size), lower=better, reduction=rel,
                net=counts.tolist(), mean=mean.tolist(), source=by_source[:, :2].tolist(),
                scores=y.sum((0, 1, 4)).tolist(), same=int((x["choices"][..., 0] ==
                                                          x["choices"][..., 1]).sum()),
                differences=diff.tolist(), by_start=gap.sum((0, 1)).tolist(),
                omitted=((diff.sum(0)-diff)/24).tolist(),
                ci=np.percentile(diff[draw].mean(1), [2.5, 97.5], axis=0).tolist(),
                fractions=[float(1-a/b) if b > 0 else None
                           for a, b in by_source[:, :2, 0]])
