"""023 A0. Match immediate impulse energy and compare two-step retention."""
from itertools import combinations

import numpy as np
import torch

from packetization.benchmark.plan import public_seed
from packetization.configs import root
from packetization.network import derive_seed
from packetization_studies.audit import require
from packetization_studies.offline import load_controls, aligned
from . import clean_error, decode
from .devmap import inputs, check_traces
from .focal import CORE
from .phase import checksum
from .spatial import ACTIVE


SOURCES = 25
R = list(CORE[4:])
CHOICES = np.array(list(combinations(range(18), 9)), dtype=np.int32)
BITMAPS = np.zeros((len(CHOICES), 18), bool)
np.put_along_axis(BITMAPS, CHOICES, True, axis=1)
METHODS = ("F", "V", "I+", "I-", "E+", "E-", "topI", "bottomI", "topE", "bottomE",
           "first", "last", "static", "static_rev", "random", "box", "shift")
TOL = 1e-12


def convolution(x, v):
    """Full, zero-extended, separable 2D convolution for each color channel."""
    for axis in (-1, -2):
        s = np.moveaxis(x, axis, -1)
        y = np.zeros((*s.shape[:-1], s.shape[-1]+len(v)-1))
        for j, value in enumerate(v):
            y[..., j:j+s.shape[-1]] += value*s
        x = np.moveaxis(y, -1, axis)
    return x


def energies(x):
    box = convolution(x, [.5, .5])
    filt = convolution(x, [1/6, 4/6, 1/6])
    edge = x.copy()
    edge[..., 16:-16, 16:-16] = 0
    return np.array([np.square(z).sum() for z in (x, filt, box, box[..., 1:-1, 1:-1], edge)])


def pulse(model, size):
    param = next(model.resDecoder.parameters())
    require(not model.resDecoder.training, "decoder is in training mode")
    z = param.new_zeros((1, 96, size, size))
    def output():
        y = model.resDecoder(model.unround_values(z))
        require(y.shape == (1, 3, 16*size, 16*size) and bool(y.isfinite().all()), "pulse response")
        return y[0].detach().cpu().numpy()
    zero = output()
    response, digests = [], [checksum(zero)]
    for c in R:
        for sign in (-1, 1):
            z.zero_()
            z[0, c-128, size//2, size//2] = sign
            value = output()
            digests.append(checksum(value))
            response.append(value.astype(float)-zero.astype(float))
    signal = np.stack(response)
    values = np.stack([energies(v) for v in signal]).reshape(18, 2, -1)
    require((values >= 0).all() and np.all(values[:, :, 1:] <= values[:, :, :1]+1e-12),
            "invalid filtered response")
    return signal, values, np.array(digests)


def sums(x):
    # Keep both halves in table order. Complementation reverses the lexicographic list.
    y = np.zeros(len(CHOICES))
    for col in CHOICES.T:
        y += x[col]
    return y


def matcher(a, total=None):
    both = (a > 0) & (a[::-1] > 0)
    scale = a+a[::-1] if total is None else total
    eta = np.abs(a-a[::-1])/np.where(both, scale, 1.)
    matched = both & (eta <= 1/21)
    indices = np.flatnonzero(matched)
    if not len(indices) and both.any():
        j = np.flatnonzero(both & (eta <= eta[both].min()+TOL))[0]
        indices = np.array([j, len(a)-1-j])
    return indices, int(matched.sum())


def leader(values, idx, sign=1):
    if not len(idx):
        return 0
    v = sign*values[idx]
    return int(idx[np.argmax(v >= v.max()-TOL)])


def directed(a, t, idx):
    if not len(idx):
        return 0, 0, 0.
    gap = t[::-1][idx]/a[::-1][idx]-t[idx]/a[idx]
    best = gap.max()
    if best <= TOL:
        return 0, 0, best
    offset = np.argmax(gap >= best-TOL)
    j = int(idx[offset])
    return j, len(a)-1-j, gap[offset]


def select(e, table, seed):
    initial, later, box = table[:, :3].T
    ratios = np.divide(later, initial, out=np.ones_like(later), where=initial > 0)
    a, t, u = sums(initial*e), sums(later*e), sums(e)
    eligible, matched = matcher(a, np.add.accumulate(initial*e)[-1])
    f, v, gap = directed(a, t, eligible)
    one = directed(a, sums(box*e), eligible)[0]
    shift = directed(a, sums(np.roll(ratios, 1)*initial*e), eligible)[0]
    idx = [f, v]
    for ix in (eligible, np.arange(len(a))):
        idx.extend(leader(value, ix, d) for value in (a, u) for d in (1, -1))
    # Static and shuffled controls require nine items even when a channel is silent.
    rand = np.random.default_rng(derive_seed("idea023-random", seed)).permutation(18)
    lo = np.zeros(18, bool)
    lo[np.argsort(ratios, kind="stable")[:9]] = True
    masks = np.vstack((BITMAPS[idx], BITMAPS[0], BITMAPS[-1], lo, ~lo,
                       np.isin(np.arange(18), rand[:9]), BITMAPS[[one, shift]]))
    require(masks.shape == (len(METHODS), 18) and (masks.sum(1) == 9).all(), "illegal mask")
    return dict(masks=masks, candidates=[len(eligible), matched], gap=gap,
                doses=np.array([a[f], a[::-1][f], t[f], t[::-1][f]]),
                identified=bool(matched and gap >= .05), directed=bool(f != v),
                groups=np.stack([masks @ x for x in (initial*e, later*e, e)], axis=-1))


def capacity(masks, e):
    require(masks.shape[:2] == (25, 15) and masks.shape[-1] == 18 and
            e.shape == (25, 15, 18), "unexpected development shape")
    delta = masks[:, :, 1:] ^ masks[:, :, :1]
    effective = (delta & (e[:, :, None] > 0)).any(-1)
    active = np.maximum.accumulate(effective.reshape(25, 3, 5, -1), axis=2)
    count = active.sum((0, 1, 2))*3
    return count, effective


def audit_example(codec, f):
    model = codec.model.grace_coder.gracemodel.model
    data = []
    handle = model.resDecoder.register_forward_pre_hook(
        lambda mod, args: data.append(args[0].detach().clone()))
    try:
        y = decode(codec, f, torch.ones_like(f.encoded.code, dtype=torch.bool), True, codec.initial)
    finally:
        handle.remove()
    err = float((f.clean-y).abs().max())
    require(err <= 1e-5 and len(data) == 1, "unpaired clean decode")
    q = torch.as_tensor(f.planes[1], device=data[0].device).to(data[0])[None]
    require(torch.equal(data[0], model.unround_values(q)), "inverse quantization")
    return err, checksum(data[0])

def measure(source):
    base, profiles = inputs(source)
    meta, support = load_controls(root(), "support-652")
    table_meta, table = load_controls(root(), "width-653")
    seq_meta, seq = load_controls(root(), "sequence-670")
    aligned(meta, table_meta)
    aligned(meta, seq_meta)
    require(np.array_equal(ACTIVE, table["table"][:34]) and
            meta["model_sha"] == source.codec.model_sha and meta["inputs"] == base.info["sources"]
            and np.array_equal(profiles, support["profiles"]) and
            np.array_equal(seq["clean"], support["clean"]), "changed inputs")
    for i, (_, sha) in enumerate(source.items):
        events = check_traces(base, i, sha, ("EP6",), support["clean"][i])[0]
        require(np.array_equal(seq["events"][i], events), "unpaired traces")
    frames, _ = source.get(0)
    err, reference = audit_example(source.codec, frames[0])
    require(np.array_equal([clean_error(f) for f in frames], support["clean"][0]),
            "support alignment")
    model = source.codec.model.grace_coder.gracemodel.model
    small, v, h = pulse(model, 17)
    large, w, g = pulse(model, 25)
    match = np.abs(large[..., 64:-64, 64:-64]-small).max((1, 2, 3))
    del small, large
    e = support["energy"][:, :, R]
    seeds = np.array([public_seed(10, t+1) for t in range(15)], np.uint64)
    rows = []
    for i in range(25):
        for j, seed in enumerate(seeds):
            rows.append(select(e[i, j], v.mean(1), int(seed)))
        print("OBSERVED", i, flush=True)
    x = {k: np.stack([z[k] for z in rows]).reshape(25, 15, *np.shape(val))
         for k, val in rows[0].items()}
    outside = support["nonzero"][:, :, np.setdiff1d(np.arange(224), ACTIVE)].sum(2)
    values = np.stack([v, w])
    return dict(**x, methods=np.array(METHODS), channels=np.array(R), energy=e, power=values,
                hex=np.vectorize(float.hex, otypes=[str])(values.mean(2)),
                max_diff=match, impulse=np.stack([h, g]), seed=seeds, outside=outside,
                sites=support["sites"], reference=np.array(reference), error=np.array(err))


def summarize(x):
    require(np.array_equal(x["methods"], METHODS) and np.array_equal(x["channels"], R)
            and np.array_equal(x["seed"], [public_seed(10, j+1) for j in range(15)])
            and np.all(x["sites"] >= 16), "different mechanism or geometry")
    require(np.array_equal(x["power"].mean(2), np.vectorize(float.fromhex)(x["hex"])),
            "rounded pulse table")
    bits = x["masks"]
    require(bits.shape == (25, 15, len(METHODS), 18) and (bits.sum(-1) == 9).all(),
            "changed partition")
    limits, effective = capacity(bits, x["energy"])
    joint = (bits & bits[:, :, :1]).sum(3)
    ok = x["identified"]
    require(np.array_equal(ok, (x["candidates"][:, :, 1] > 0) & (x["gap"] >= .05)),
            "mismatched identification")
    checks = dict(frames=int(ok.sum()) >= 225, sources=int(ok.any(1).sum()) >= 15,
                  distinct=bool((limits >= 57).all()))
    table = x["power"].mean(2)
    rate = np.divide(table[:, :, 1], table[:, :, 0], out=np.ones((2, 18)), where=table[:, :, 0]>0)
    both = x["candidates"][:, :, 0] != 0
    matched = x["candidates"][:, :, 1] != 0
    return dict(decision=all(checks.values()), checks=checks, measured=375,
                count=int(ok.sum()), source=ok.sum(1).tolist(), sources=int(ok.any(1).sum()),
                without_calibration=int(ok[5:].sum()), rate=rate.tolist(),
                rank=np.argsort(rate, axis=1, kind="stable").tolist(),
                max_diff=float(x["max_diff"].max()), error=float(x["error"]),
                low=int((~both).sum()), unmatched=int((both & ~matched).sum()),
                undirected=int((~x["directed"]).sum()), outside=int(x["outside"].sum()),
                gap=np.quantile(x["gap"], [0., .25, .5, .75, 1.]).tolist(),
                overlap=(joint/(18-joint)).mean((0, 1)).tolist(),
                cases=effective.sum((0, 1)).tolist(), ceiling=limits.tolist())
