"""Public fixed layouts. Only integer packet capacities are shared by all layouts."""
from functools import lru_cache
import math

import numpy as np

SPATIAL = ("raster", "block", "row", "row_groups", "grid", "hilbert", "qlds",
           "random", "fixed_random")
VIDEO = ("element_random", "cross_channel", "channel_interleave", "flat_block",
         "flat_interleave")
NAMES = SPATIAL + VIDEO


@lru_cache(maxsize=32)
def qlds(height, width):
    # Quantized low-discrepancy sequence used by ResiComp (rank -> raster index).
    rho = 1.32471795724474602596
    a, b = 1 / rho, 1 / rho / rho
    used = set()
    order = []
    n = 0
    while len(order) != height * width:
        n += 1
        y = round(((.5 + n*a) % 1) * height) % height
        x = round(((.5 + n*b) % 1) * width) % width
        i = y*width + x
        if i not in used:
            order.append(i)
            used.add(i)
    return np.array(order)


def _hilbert(height, width):
    side = 1 << (max(height, width)-1).bit_length()
    d = np.arange(side**2)
    x = np.zeros_like(d)
    y = np.zeros_like(d)
    size = 1
    while size < side:
        rx = (d >> 1) & 1
        ry = (d ^ rx) & 1
        rotate = ry == 0
        reverse = rotate & (rx == 1)
        x, y = np.where(reverse, size-1-x, x), np.where(reverse, size-1-y, y)
        x, y = np.where(rotate, y, x) + size*rx, np.where(rotate, x, y) + size*ry
        d >>= 2
        size *= 2
    keep = (x < width) & (y < height)
    return y[keep]*width + x[keep]


def _factors(k):
    rows = math.isqrt(k)
    while k % rows:
        rows -= 1
    return rows, k // rows


@lru_cache(maxsize=128)
def _order(name, h, w, k):
    if name == "hilbert":
        return _hilbert(h, w)
    if name == "qlds":
        return qlds(h, w)
    if name == "raster":
        return np.arange(h*w)
    rows, cols = _factors(k)
    y, x = np.indices((h, w))
    if name == "grid":
        key = (y % rows) * cols + x % cols
    elif name == "block":
        key = (y * rows // h) * cols + x * cols // w
    elif name == "row":
        key = x % k
    elif name == "row_groups":
        key = y % k
    elif name == "fixed_random":
        permutation = np.random.default_rng(0).permutation(h*w)
        return np.argsort(permutation % k, kind="stable")
    else:
        raise ValueError(name)
    return key.ravel().argsort(kind="stable")


def _plane_order(name, c, h, w, k, rng):
    if name == "channel_interleave":
        channels = np.argsort(np.arange(c) % k, kind="stable")
        return (channels[:, None] * (h*w) + np.arange(h*w)).ravel()
    if name == "cross_channel":
        # Split channels of one site across packets, rotating the phase by site.
        site = np.arange(h*w)
        ids = (np.arange(c)[:, None] + site) % k
        return np.argsort(ids.ravel(), kind="stable")
    sites = rng.permutation(h*w) if name == "random" else _order(name, h, w, k)
    return (sites[:, None] + np.arange(c) * (h*w)).ravel()


@lru_cache(maxsize=24)
def _fixed(name, planes, packets):
    return _layout(name, planes, packets, 0)


def _layout(name, planes, packets, seed):
    n = sum(map(math.prod, planes))
    rng = np.random.default_rng(seed)
    if name in ("flat_block", "flat_interleave"):
        sizes = np.diff(np.arange(packets+1, dtype=np.int64)*n//packets)
        if name == "flat_block":
            return np.repeat(np.arange(packets, dtype=np.int32), sizes)
        # Complete cycles followed by exactly the packet IDs with an extra slot.
        cycles = n // packets
        order = np.tile(np.arange(packets, dtype=np.int32), cycles)
        return np.concatenate((order, np.flatnonzero(sizes > cycles).astype(np.int32)))
    if name == "element_random":
        indices = rng.permutation(n)
        ids = np.empty(n, dtype=np.int32)
        ids[indices] = np.repeat(np.arange(packets), np.diff(np.arange(packets+1)*n//packets))
        return ids
    if name in VIDEO and all(c == 1 for c, _, _ in planes):
        raise ValueError("channel rules require scalar feature planes")
    # Per-plane floor rounding is reconciled with the total budget at every cut.
    remaining = np.arange(packets+1, dtype=np.int64)*n//packets
    rem_units = n
    outputs = []
    for c, h, w in planes:
        m = c*h*w
        order = _plane_order(name, c, h, w, packets, rng)
        ends = remaining*m//rem_units
        remaining = remaining - ends
        rem_units -= m
        ids = np.empty(m, dtype=np.int32)
        ids[order] = np.repeat(np.arange(packets), np.diff(ends))
        outputs.append(ids)
    return np.concatenate(outputs)


def layout(name, spec):
    if name not in NAMES:
        raise ValueError(name)
    if name in ("random", "element_random"):
        return _layout(name, spec.planes, spec.packets, spec.seed)
    return _fixed(name, spec.planes, spec.packets)
