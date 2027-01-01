"""Codec-independent policy inputs and decodable layouts."""
import math

import numpy as np

from packetization.strategies import baselines, validate
from packetization_studies.audit import require
from packetization_studies.external import METHODS, predict
from packetization_studies.probes import spec
from packetization_studies.probes.fixed import channel_values, rank, rng, unrank

FIXED = ("grid", "qlds", "channel_interleave")
NAMES = METHODS + FIXED
WEIGHTS = {
    "dcvc": "acf5ede938dc5b680bf037f469a88f02e0039f016d6a39c3d6eeea8a0173de1a",
    "grace": "b46efb19ca89bf8d71a624c654ee8009a3b57ae079cfad22702162f2f2b7e72f",
    "gracep": "faba10f31a342856b2d7f5514bf673b8c10a41115a70106172cbbcc45dc02358",
    "ssf5": "1dd7d5744d5bfd46e0b1711ab74b94e5dce7e895421657ba0d58dc652440fdbf",
    "ssf3": "9c8b998d1fead5e03a36be0439a8942794de1216af16bdb5b0112ce1753c4273",
    "ssf7": "4d86741172c878c2d057bee92c2ff04a3358f3876621935c3aef89ae5104820f",
}


def concentrated(s, selector):
    (m, h, w), (r, y, x) = s.planes
    require((h, w) == (y, x) and s.packets == 10 and len(selector) == 22, "geometry")
    channels = unrank(int.from_bytes(selector, "little"), m+r, (m+r)//10)
    groups = {}
    for i, key in enumerate(zip(s.sizes, np.diff(np.arange(11)*m*h*w//10))):
        groups.setdefault(key, []).append(i)
    pool = max(groups.values(), key=len)
    j = s.seed % len(pool)
    a, b = pool[j], pool[(j+len(pool)//2) % len(pool)]
    focus = np.zeros(m+r, bool)
    focus[channels] = True
    focus = np.repeat(focus, h*w)
    rest = np.flatnonzero(~focus)
    rng(s, 2, "rest").shuffle(rest)
    ids = np.full(s.units, a, dtype=np.int32)
    budget = s.sizes.copy()
    budget[a] -= focus.sum()
    ids[rest] = np.repeat(np.arange(10), budget)
    swap = np.arange(10, dtype=np.int32)
    swap[a], swap[b] = b, a
    return validate(s, ids), validate(s, swap[ids])


def layouts(f, t, dev):
    s = spec(f, t+1)
    m = s.planes[0][0]
    _, nz, mass = channel_values(f.planes)
    signals = [v.sum() for z in (nz, mass) for v in (z[:m], z[m:])]
    feature = np.log1p(np.array(signals)/math.prod(s.planes[0][1:]))
    core = np.argsort(-mass, kind="stable")[:len(mass)//10]
    selector = rank(core).to_bytes(22, "little")
    c, rev = concentrated(s, selector)
    def standard(name):
        return validate(s, baselines.layout(name, s))
    extra = [rev] if dev else [standard(name) for name in FIXED]
    return np.stack([standard("element_random"), c, *extra]), feature, selector.hex()


def actions(model, features):
    extra = np.repeat(np.arange(2, 2+len(FIXED))[:, None], 15, 1)
    return np.vstack([predict(model, features), extra])
