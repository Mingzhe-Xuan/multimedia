"""020 first gate: six matched-width paths, one choice per reset window."""
from hashlib import sha256

import numpy as np
import torch

from packetization.configs import root
from packetization.metrics.quality import Quality, mse
from packetization.network import derive_seed
from packetization.strategies import validate
from packetization_studies.audit import require
from packetization_studies.offline import paired
from packetization_studies.offline.prefix import verify
from packetization_studies.offline.prefix_fit import RULES, features
from . import clean_error, decode, spec
from .devmap import inputs, check_traces
from .fixed import shape
from .recover import fit_prefix
from .spatial import ACTIVE

SOURCES = 25
PLAN = ("AAAAA", "BBBBB", "AABBB", "BBAAA", "ABABA", "BABAB")
GROUPS = np.array([[0, 0, 0, 0, 4, 4, 4, 4, 9, 0, 9],
                   [0, 0, 0, 0, 0, 4, 4, 9, 9, 4, 4]], dtype=np.int32)


def positions(s, alt=0):
    n = shape(s)
    require(alt in (0, 1), "unknown order")

    def perm(key, rank, size):
        return np.random.Generator(np.random.PCG64(
            derive_seed("idea020", s.seed, key, rank))).permutation(size)

    core = (ACTIVE[:, None]*n+np.arange(n)).ravel()[perm("core", 0, 34*n)]
    outside = np.setdiff1d(np.arange(224), ACTIVE)
    spare = (outside[:, None]*n+np.arange(n)).ravel()[perm("fill", 0, 190*n)]
    q, r = divmod(34*n, 9)
    order = perm("order", alt, 9)
    groups = np.vstack((core[:9*q].reshape(9, q)[order], spare[:2*q].reshape(2, q)))
    tail = core[9*q:]
    ids = np.full((2, s.units), -1, dtype=np.int32)
    ids[:, groups] = GROUPS[:, :, None]
    ids[:, tail] = 8
    free = s.sizes - np.bincount(GROUPS[0], minlength=10)*q
    free[8] -= r
    ids[:, spare[2*q:]] = np.repeat(np.arange(10), free)
    require(np.count_nonzero(ids[0] != ids[1]) == 4*q, "changed support")
    return np.stack([validate(s, a) for a in ids]), order, groups, tail, spare


def choose(code, frame):
    require(isinstance(code, bytes) and len(code) == 1 and 2 <= code[0] < 8, "invalid fixed path")
    return int(PLAN[code[0]-2][(frame-1) % 5] == "B")


def matrix_bits(z, ids):
    result = np.zeros((2, 10))
    for sl in (slice(None, 128), slice(128, None)):
        data = z[sl].ravel()
        values, indices = np.unique(data, return_inverse=True)
        for k in range(2):
            labels = ids[k].reshape(224, -1)[sl].ravel()
            joint = np.bincount(labels*len(values)+indices, minlength=10*len(values)).reshape(10, -1)
            result[k] -= (joint*np.log2(np.maximum(1, joint)/np.maximum(1, joint.sum(1)[:, None]))).sum(1)
    return result


def play(codec, quality, frames, events):
    prev = {}
    rows = []
    errors = np.empty((6, 3, 15, 2))
    for j, f in enumerate(frames):
        start = codec.initial if not j else frames[j-1].clean
        s = spec(f, j+1)
        ids, order, groups, tail, spare = positions(s)
        z = np.concatenate(f.planes).reshape(224, -1).astype(float)
        stats = []
        for index in (*groups, tail, spare):
            values = z.ravel()[index]
            stats.append([np.count_nonzero(values), np.dot(values, values)])
        fresh = decode(codec, f, torch.ones_like(f.encoded.code, dtype=torch.bool), True, start)
        e = float((fresh-f.clean).abs().max())
        require(e <= 1e-5, "clean identity")
        index = torch.as_tensor(ids, device=start.device)
        actions = [choose(bytes([a+2]), j+1) for a in range(6)]
        rows.append(dict(order=order, stats=stats, layout_sha=[sha256(v.astype("<i4").tobytes()).hexdigest()
                         for v in ids], error=e, seed=np.uint64(s.seed), size=f.geometry[0][1:],
                         information=matrix_bits(z, ids), action=actions))
        if j % 5 == 0:
            prev.clear()
        for r, bits in enumerate(events[:, j]):
            keep = torch.as_tensor(bits[:10], device=start.device)[index]
            for a, choice in enumerate(actions):
                ref = prev.get((a, r), start)
                out = decode(codec, f, keep[choice], bits[-1], ref)
                prev[a, r] = out
                structural = quality.ssim(f.original.float()[None], out.float()[None], data_range=1.)
                errors[a, r, j] = (float(mse(f.original, out)), float(structural))
    return dict(**{k: np.stack([row[k] for row in rows]) for k in rows[0]},
                mse=errors[..., 0], ssim=errors[..., 1])


def measure(source):
    public, profiles = inputs(source)
    pair, support = paired(root())
    verify(public, pair, support)
    channel = pair["channels"].tolist().index("iid30")
    counts, selectors = fit_prefix(pair, channel, features(support))
    names = pair["methods"].tolist()
    d, c = names.index("element_random"), names.index("global_energy")
    endpoints = pair["mse"][[d, c], :, channel]
    known = counts[RULES.index("direct"), 0]
    require(known.sum() == 620 and counts.sum(2).max() == 620 and
            pair["passed"][:, :, channel].sum((1, 2, 3)).max() <= 620, "changed 006 comparison")
    quality = Quality()
    rows = []
    for i in range(SOURCES):
        frames, sha = source.get(i)
        events = check_traces(public, i, sha, ("iid30",), np.array([clean_error(f) for f in frames]))[0]
        require(np.array_equal(events, pair["events"][i, channel]), "unpaired event")
        rows.append(play(source.codec, quality, frames, events))
        print("OBSERVED", i, flush=True)
    x = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
    raw = np.concatenate((x.pop("mse").swapaxes(0, 1), endpoints))
    return dict(**x, mse=raw, clean=pair["clean"], methods=np.array([*PLAN, "D", "C0"]),
                passed=raw <= 2*pair["clean"][None, :, None], events=pair["events"][:, channel],
                selected=selectors[RULES.index("direct")], known=known, profiles=profiles, table=ACTIVE)


def bounds(w, competitor):
    require(w.shape == (8, 25, 3) and ((w >= 0) & (w <= 15)).all(), "bad window totals")
    base, m = w[6:].max(0), w[:6].max(0)
    upper = np.maximum(base, m)
    fixed = w.sum((1, 2))
    best = int(max(competitor.sum(), fixed.max()))
    margin = int(upper.sum())-best
    gap = int(6*m.sum()-fixed[:6].sum())
    cap = int(m.sum()-fixed[:6].max())
    require(gap >= 6*cap >= 0, "invalid opportunity")
    checks = dict(overall=margin >= 57, allocation=gap >= 342)
    return dict(decision=all(checks.values()), checks=checks, measured=6750,
                counts=fixed.tolist(), baseline=best, upper=int(upper.sum()), net=margin,
                endpoints=int(base.sum()), mean_numerator=gap, fixed_cap=cap,
                extra=(upper-base).tolist(), windows=int((upper > base).sum()),
                sources=int((upper > base).any(1).sum()),
                omit=int(upper[5:].sum()-max(competitor[5:].sum(), w[:, 5:].sum((1, 2)).max())))


def summarize(x):
    y = x["passed"]
    require(y.shape == (8, 25, 3, 15) and np.array_equal(y, x["mse"] <= 2*x["clean"][None, :, None])
            and tuple(x["methods"][:6]) == PLAN, "mismatched scores")
    w = y.reshape(8, 25, 3, 3, 5).sum((2, 4))
    known = np.where(x["selected"], w[7], w[6]).sum(1)
    require(np.array_equal(known, x["known"]), "selection mismatch")
    return dict(**bounds(w, known), repeat=y[:6].sum((1, 3)).tolist(),
                outside=float(x["stats"][:, :, -1, 0].sum()),
                tail=float(x["stats"][:, :, -2, 0].sum()), error=float(x["error"].max()))
