"""031. Extract only the preregistered motion planes for the blind CPU intervention."""
import numpy as np

from packetization.configs import root
from packetization_studies.audit import require
from packetization_studies.offline import aligned, load_controls
from packetization_studies.offline.zero_prefix import low_ids
from . import clean_error
from .decision import tree_maps
from .devmap import inputs, check_traces
from .phase import checksum

SOURCES = 25
MOTION = [23, 27, 125, 95]


def integers(z, nz, energy):
    v = z.astype(np.float64)
    require(v.ndim == 3 and v.shape[0] == 4 and np.isfinite(v).all() and abs(v).max() < 32768
            and np.array_equal(v, v.round()), "non-integral or unrepresentable symbol")
    require(np.array_equal(np.count_nonzero(v, axis=(1, 2)), nz)
            and np.array_equal((v*v).sum((1, 2)), energy), "changed motion statistics")
    return v.astype(np.int16)


def concatenate(rows):
    arrays = [row["symbols"].reshape(4, -1) for row in rows]
    result = np.concatenate(arrays, 1)
    end = np.cumsum([0]+[v.shape[1] for v in arrays])
    dimension = np.array([row["symbols"].shape[1:] for row in rows])
    for i, row in enumerate(rows):
        restored = result[:, end[i]:end[i+1]].reshape(4, *dimension[i])
        require(np.array_equal(restored, row["symbols"]), "lossy serialization")
    return dict(symbols=result, dimensions=dimension, offsets=end)


def measure(source, high=False):
    ref, profiles = inputs(source)
    z, support = load_controls(root(), "support-652")
    h, history = load_controls(root(), "decision-706")
    aligned(z, h)
    require(h["model_sha"] == source.codec.model_sha and h["inputs"] == ref.info["sources"]
            and np.array_equal(profiles, history["profiles"]), "wrong population")
    ids = low_ids(history)
    if high:
        ids = np.setdiff1d(np.arange(SOURCES), ids)
    rows = []
    for i in ids:
        frames, sha = source.get(int(i))
        clean = np.array([clean_error(f) for f in frames])
        check_traces(ref, i, sha, ("iid30",), clean)
        require(np.array_equal(clean, history["clean"][i])
                and np.array_equal(clean, support["clean"][i]), "changed clean input")
        for t, f in enumerate(frames):
            _, attrs = tree_maps(f, t, 0)
            require(all(np.array_equal(val, history[k][i, t]) for k, val in attrs.items()),
                    "024 layout or feature drift")
            a = integers(f.planes[0][MOTION], support["nonzero"][i, t, MOTION],
                         support["energy"][i, t, MOTION])
            rows.append(dict(symbols=a, symbol_sha=checksum(a), **attrs))
        print("OBSERVED", i, flush=True)
    x = {k: np.array([r[k] for r in rows]).reshape(len(ids), 15, *np.shape(v))
         for k, v in rows[0].items() if k != "symbols"}
    return dict(**x, **concatenate(rows), source_ids=ids, profiles=profiles,
                clean=support["clean"][ids], channels=np.array(MOTION))


def summarize(x):
    return dict(stage="feature extraction only", decision=False, frames=len(x["dimensions"]),
                sites=int(x["offsets"][-1]), counts=np.count_nonzero(x["symbols"], axis=1).tolist(),
                min=int(x["symbols"].min()), max=int(x["symbols"].max()))
