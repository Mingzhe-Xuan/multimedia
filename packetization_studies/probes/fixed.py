"""Fixed controls for causal measurements, with no receiver-side sample access."""
import math

import numpy as np

from packetization.network import derive_seed
from packetization.strategies import validate
from packetization_studies.audit import require


def rank(subset):
    ordered = sorted(map(int, subset))
    require(len(set(ordered)) == len(ordered) and ordered[0] >= 0, "bad subset")
    return sum(math.comb(x, k) for k, x in enumerate(ordered, 1))


def unrank(value, n, k):
    require(0 <= value < math.comb(n, k), "bad selector")
    out = []
    x = n-1
    for j in range(k, 0, -1):
        while math.comb(x, j) > value:
            x -= 1
        out.append(x)
        value -= math.comb(x, j)
        x -= 1
    return np.array(out[::-1], dtype=int)


def shape(s):
    mv, residual = s.planes
    require(s.packets == 10 and (mv[0], residual[0]) == (128, 96) and
            mv[1:] == residual[1:] and math.prod(mv[1:]) >= 4, "wrong control geometry")
    return math.prod(mv[1:])


def capacities(s, public=False):
    sites = shape(s)
    if public:
        motion = np.diff(np.arange(11) * s.units // 10 * 128 // 224)
    else:
        motion = np.diff(np.arange(11) * 128 * sites // 10)
    return motion, s.sizes - motion


def positions(s):
    classes = {}
    for i, pair in enumerate(zip(s.sizes, capacities(s)[0])):
        classes.setdefault(pair, []).append(i)
    group = max(classes.values(), key=len)
    k = s.seed % len(group)
    return group[k], group[(k+len(group)//2) % len(group)]


def rng(s, *salt):
    return np.random.default_rng(derive_seed("fixed-controls-v1", s.seed, *salt))


def channel_values(planes):
    x = np.concatenate([v.reshape(v.shape[0], -1) for v in planes]).astype(float)
    return x, (x != 0).sum(axis=1), (x*x).sum(axis=1)


def header(nonzero, energy, mode):
    if mode in ("random", "quota", "contiguous"):
        return b""
    require(mode in ("nz", "energy", "global_nz", "global_energy"), "unknown control")
    scores = nonzero if mode.endswith("nz") else energy
    if mode.startswith("global"):
        value = rank(np.argsort(-scores, kind="stable")[:22])
    else:
        mv = np.argsort(-scores[:128], kind="stable")[:12]
        re = np.argsort(-scores[128:], kind="stable")[:9]
        value = rank(mv) * math.comb(96, 9) + rank(re)
    return value.to_bytes(14, "little")


def recover(s, mode, selector):
    if mode == "random":
        require(selector == b"", "unexpected selector")
        return tuple(np.sort(rng(s, "random", n).choice(n, k, replace=False))
                     for n, k in ((128, 12), (96, 9)))
    require(len(selector) == 14, "invalid selector")
    value = int.from_bytes(selector, "little")
    if mode.startswith("global"):
        return (unrank(value, 224, 22),)
    mi, ri = divmod(value, math.comb(96, 9))
    return unrank(mi, 128, 12), unrank(ri, 96, 9)


def fill(s, part, size, channels, budget, k):
    focus = np.zeros(size, dtype=bool)
    focus[channels] = True
    focus = np.repeat(focus, shape(s))
    core = np.flatnonzero(focus)
    rest = np.flatnonzero(~focus)
    primary = positions(s)[0]
    alloc = np.zeros(10, dtype=int)
    if k == 1:
        alloc[primary] = len(core)
    elif k == 10:
        rng(s, part, "core").shuffle(core)
        alloc[:] = np.diff(np.arange(11) * len(core) // 10)
    else:
        raise ValueError("only precommitted fixed extremes")
    require((budget >= alloc).all(), "overflow")
    rng(s, part, "rest").shuffle(rest)
    labels = np.arange(10, dtype=np.int32)
    ids = np.empty(focus.shape, dtype=np.int32)
    ids[core] = np.repeat(labels, alloc)
    ids[rest] = np.repeat(labels, budget-alloc)
    return ids


def layout(s, mode, selector, public=False, k=1):
    caps = capacities(s, public)
    if mode in ("quota", "contiguous"):
        require(selector == b"", "unexpected selector")
        parts = []
        for j, capacity in enumerate(caps):
            ids = np.repeat(np.arange(10, dtype=np.int32), capacity)
            if mode == "quota":
                rng(s, j, "rest").shuffle(ids)
            parts.append(ids)
        return validate(s, np.concatenate(parts))
    active = recover(s, mode, selector)
    if len(active) == 1:
        ids = fill(s, 2, 224, active[0], s.sizes, k)
    else:
        ids = np.concatenate([fill(s, j, n, active[j], caps[j], k)
                              for j, n in enumerate((128, 96))])
    return validate(s, ids)


def mirror(s, ids, x, y):
    a, b = positions(s)
    key = np.arange(10, dtype=np.int32)
    key[a], key[b] = b, a
    point = 128 * shape(s)
    result = ids.copy()
    if x:
        result[:point] = key[result[:point]]
    if y:
        result[point:] = key[result[point:]]
    return validate(s, result)
