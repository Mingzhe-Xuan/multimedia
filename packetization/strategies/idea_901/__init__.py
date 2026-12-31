"""Fixed GRACE control, independently permuted motion and residual quotas."""
import math
import numpy as np

from packetization.network import derive_seed


def select(spec, planes, history):
    return b""


def layout(spec, header):
    if header != b"" or spec.packets != 10 or len(spec.planes) != 2:
        raise ValueError("expected ten GRACE packets and an empty selector")
    motion, residual = spec.planes
    if (motion[0], residual[0]) != (128, 96) or motion[1:] != residual[1:]:
        raise ValueError("expected GRACE 2048 geometry")
    counts = np.diff(np.arange(11) * math.prod(motion) // 10)
    out = []
    for i, quota in enumerate((counts, spec.sizes-counts)):
        seed = derive_seed("fixed-controls-v1", spec.seed, i, "rest")
        ids = np.repeat(np.arange(10, dtype=np.int32), quota)
        np.random.default_rng(seed).shuffle(ids)
        out.append(ids)
    return np.concatenate(out)
