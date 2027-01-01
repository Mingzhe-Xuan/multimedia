"""015 A1. Six groups, stationary event integration and exact orbit controls."""
import hashlib
from itertools import permutations

import numpy as np
import torch

from packetization.metrics.quality import mse
from packetization.network import EP, derive_seed
from packetization.strategies import validate
from packetization_studies.audit import require
from . import spec, clean_error, decode
from .devmap import inputs, check_traces
from .fixed import shape, layout, capacities
from .focal import CORE, ANCHORS

SOURCES = 25
ACTIVE = list(CORE[:4])
G = np.array([0, 1, 2, 7, 8, 9])
X = np.array([0, 2, 8, 1, 7, 9])
LOSS = (np.arange(64)[:, None] & (1 << np.arange(6))) != 0
SIZE = LOSS.sum(1)
INTACT = (~LOSS[:, :3]).all(1) | (~LOSS[:, 3:]).all(1)
THREE = SIZE == 3
PAIR = SIZE == 2
FOUR = SIZE == 4
SAME = THREE & INTACT
MIXED = THREE & ~INTACT


def likelihood(slots, start=None):
    law = EP["EP5"]
    p = law.transition()
    init = law.equilibrium() if start is None else np.full(3, 1/3) @ np.linalg.matrix_power(
        p, 11*(start-1)+1)
    z = np.tile(init, (len(LOSS), 1))
    order = np.argsort(slots)
    for j, label in enumerate(order):
        if j:
            z = z @ np.linalg.matrix_power(p, int(slots[label]-slots[order[j-1]]))
        z *= LOSS[:, label, None] == np.array([False, True, False])
    return z.sum(1)


def weights():
    def average(slots):
        return np.mean([likelihood(np.array(a+b)) for a in permutations(slots[:3])
                        for b in permutations(slots[3:])], 0)

    def law(slots):
        return np.array([likelihood(slots), .2**SIZE*.8**(6-SIZE), average(slots),
                         *(likelihood(slots, a+1) for a in ANCHORS)])

    p = np.stack([law(G), law(X)])
    same_count = p @ (SIZE[:, None] == np.arange(7)).astype(float)
    require(np.max(abs(p.sum(-1)-1)) <= 1e-12 and np.all(p >= 0) and
            np.max(abs(same_count[0]-same_count[1])) <= 1e-12 and
            np.max(abs(p[:, :2] @ INTACT.astype(float)-np.array(
                [[.8728155, .761856], [.6690655, .761856]]))) <= 1e-12, "bad integration")
    return p


def pieces(s):
    n = shape(s)
    h, w = s.planes[0][1:]
    require(w % 2 == 0 and min(h, w) >= 8, "unsupported checkerboard shape")
    q = n//6
    site = np.arange(6*q)
    i = np.arange(4)[:, None]
    parity = (site//w+site % w+i) % 2
    component = (site//2+i//2) % 3
    tags = 3*parity+component
    require(np.all(np.diff(np.sort(tags, axis=0), axis=0) > 0) and all(
        np.all(np.bincount(v, minlength=6) == q) for v in tags), "body is not balanced")
    return tags


def materialize(s, tags, slots):
    n = shape(s)
    body = np.full((128, n), -1, np.int32)
    body[ACTIVE] = 4
    body[ACTIVE, :tags.shape[1]] = slots[tags]
    spare = np.random.default_rng(derive_seed("idea015-rest", s.seed)).permutation(
        np.flatnonzero(body < 0))
    free = capacities(s)[0]-np.bincount(body[body >= 0], minlength=10)
    body.flat[spare] = np.repeat(np.arange(10), free)
    residual = layout(s, "quota", b"")[128*n:]
    return validate(s, np.r_[body.ravel(), residual])


def neighbors(s, tags, values):
    h, w = s.planes[0][1:]
    r = h*w-tags.shape[1]
    chosen = np.arange(h*w).reshape(h, w) < tags.shape[1]
    core = np.zeros_like(chosen)
    core[1:-1, 1:-1] = chosen[2:, 1:-1]
    require(core.sum() == (h-2)*(w-2)-max(0, r-1), "neighbor support")
    lost = np.zeros((64, 4, h*w), bool)
    lost[..., :tags.shape[1]] = LOSS[:, tags]
    lost = lost.reshape(64, 4, h, w)
    active = values != 0
    centers = lost & active & core
    observed = (~lost).sum(1)
    empty = (active.any(0) & ~(active & ~lost).any(1))
    outside = ~core & chosen

    def around(z):
        return sum(np.roll(z, shift, axis=axis).astype(np.int8)
                   for shift in (-1, 1) for axis in (-2, -1))

    available = around(~lost)
    require((available[INTACT][(lost & core)[INTACT]] == 4).all() and
            (observed[INTACT] >= 2).all(), "intact half guarantee failed")

    def total(z):
        return z.reshape(64, -1).sum(1)

    return np.column_stack([total(lost & core), total(centers), total(centers & (available == 4)),
                            total(centers*around(active)), total(centers*around(~lost & active)),
                            total(empty & core), total(empty & outside), total(empty & ~chosen),
                            total(lost & active), total(lost*values**2)])


def anchor(codec, frame, ref, t):
    s = spec(frame, t, "EP5")
    n = shape(s)
    tags = pieces(s)
    g, x = (materialize(s, tags, slots) for slots in (G, X))
    rest = np.ones((224, n), bool)
    rest[ACTIVE, :tags.shape[1]] = False
    require(np.array_equal(g[rest.ravel()], x[rest.ravel()]), "outside mismatch")
    z = frame.planes[0][ACTIVE].astype(float)
    info = neighbors(s, tags, z)
    require(np.array_equal(9*info[SAME, -2:].sum(0), info[MIXED, -2:].sum(0)),
            "unequal weighted energy or nonzero exposure")
    keep = torch.ones_like(frame.encoded.code, dtype=torch.bool)
    erased = torch.as_tensor(LOSS[:, tags], device=ref.device)
    mask = keep[:128*n].view(128, n)
    runs = []
    for k in range(64):
        mask[ACTIVE, :tags.shape[1]] = ~erased[k]
        out = decode(codec, frame, keep, True, ref)
        if k == 0:
            err = float((out-frame.clean).abs().max())
            require(err <= 1e-5, "clean mismatch")
        runs.append(torch.stack((mse(frame.original, out).double(),
                                 (out.double()-frame.clean.double()).square().mean())))
    values = torch.stack(runs).cpu().numpy()
    return dict(mse=values[:, 0], perturbation=values[:, 1], error=err,
                clean=clean_error(frame), seed=np.uint64(s.seed), neighbors=info, time=t,
                layout_sha=[hashlib.sha256(a.tobytes()).hexdigest() for a in (g, x)],
                shape=s.planes[0][1:])


def measure(source):
    public, _ = inputs(source)
    rows = []
    p = weights()
    for i in range(SOURCES):
        frames, sha = source.get(i)
        clean = np.array([clean_error(f) for f in frames])
        check_traces(public, i, sha, ("EP5", "iid20"), clean)
        for j in ANCHORS:
            ref = source.codec.initial if not j else frames[j-1].clean
            rows.append(anchor(source.codec, frames[j], ref, j+1))
        print("OBSERVED", i, flush=True)
    x = {k: np.stack([r[k] for r in rows]).reshape(SOURCES, 3, *np.shape(v))
         for k, v in rows[0].items()}
    return dict(**x, probability=p, loss=LOSS, passed=x["mse"] <= 2*x["clean"][..., None])


def integrate(y, p):
    y = y.astype(int)
    j = 9*y[..., SAME].sum(-1)-y[..., MIXED].sum(-1)
    totals = y @ (p[0]-p[1]).T
    high = ((~LOSS[:, :3]).all(1) | (~LOSS[:, 3:]).all(1))
    keep = LOSS[:, :3].all(1) | LOSS[:, 3:].all(1)

    def difference(which, flag):
        return y[..., which & flag].mean(-1)-y[..., which & ~flag].mean(-1)

    values = np.stack((difference(PAIR, high), j/18, difference(FOUR, keep)), -1)
    approx = values @ np.array([.11385, .08990, .02010])
    require(np.max(abs(totals[..., 1])) <= 1e-12 and
            np.max(abs(totals[..., 2]-approx)) <= 1e-12, "integration identity")
    gain = 100*totals[..., 0].mean()
    npos = int((j.sum(1) > 0).sum())
    checks = dict(j3=bool(j.sum() >= 135), positives=npos >= 8, channel=bool(gain >= 1.5))
    index = LOSS[:, np.searchsorted(G, X)] @ (1 << np.arange(6))
    # The orbit average changes the layout at each draw. It has its own J2/J3/J4
    # identity above, not a single physical permutation.
    fixed = np.arange(p.shape[1]) != 2
    require(np.max(abs(p[0, fixed]-p[1, fixed][:, index])) <= 1e-12,
            "physical remap incorrect")
    physical = 100*(y-y[..., index])*p[0, 0]
    parts = [[float(physical[..., (SIZE == n) & (INTACT != INTACT[index] if different else
              INTACT == INTACT[index])].sum(-1).mean()) for different in (False, True)]
             for n in range(7)]
    require(abs(gain-np.sum(parts)) <= 1e-10, "physical decomposition")
    digest = totals[..., 0].mean(1)*100
    idx = np.random.default_rng(314159).integers(0, 25, size=(10000, 25))
    return dict(decision=all(checks.values()), checks=checks, measured=int(y.size),
                numerator=int(j.sum()), positive=npos,
                J234_pp=(values.mean((0, 1))*100).tolist(), source_j=j.sum(1).tolist(),
                steady_pp=float(gain), source_pp=digest.tolist(),
                ci=np.percentile(digest[idx].mean(1), [2.5, 97.5]).tolist(),
                iid_pp=float(100*totals[..., 1].mean()), orbit_pp=float(100*approx.mean()),
                steady_hits=(100*(y @ p[:, 0].T).mean((0, 1))).tolist(),
                initial_pp=(100*np.diagonal(totals[..., 3:], axis1=1, axis2=2).mean(0)).tolist(),
                decomposition_pp=parts)


def summarize(x):
    y = x["passed"]
    require(y.shape == (25, 3, 64) and
            np.array_equal(y, x["mse"] <= 2*x["clean"][..., None]) and
            np.array_equal(LOSS, x["loss"]) and np.array_equal(x["probability"], weights()),
            "invalid panel")
    return integrate(y, x["probability"])
