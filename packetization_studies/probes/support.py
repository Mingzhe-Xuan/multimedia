"""Descriptive summaries of quantized latent support, before any erasures."""
import numpy as np

from packetization_studies.audit import require
from . import clean_error
from .devmap import check_traces, inputs

SOURCES = 25
BUDGETS = (1, 2, 3, 5, 10)


def observe(planes):
    m, r = planes
    require(m.ndim == r.ndim == 3 and m.shape[1:] == r.shape[1:] and min(m.shape) > 0 and
            r.shape[0] > 0, "incompatible spatial supports")
    x = np.concatenate((m, r)).reshape(len(m)+len(r), -1).astype(float)
    require(np.isfinite(x).all(), "nonfinite symbols")
    nonzero = np.count_nonzero(x, axis=1)
    energy = (x*x).sum(axis=1)
    sites = x.shape[1]
    limits = np.array(BUDGETS)*x.size//10
    sorted_sq = np.sort((x*x).ravel())[::-1]
    best = np.r_[0., np.cumsum(sorted_sq)][limits]
    require(np.isclose(best[-1], energy.sum()), "missing energy")
    return dict(nonzero=nonzero, energy=energy, sites=sites,
                active_sites=int(np.any(x != 0, axis=0).sum()),
                capacity=limits, ideal_energy=best,
                ideal_nonzero=np.minimum(nonzero.sum(), limits))


def measure(source):
    base, profiles = inputs(source)
    rows = []
    for i in range(SOURCES):
        frames, sha = source.get(i)
        clean = np.array([clean_error(f) for f in frames])
        check_traces(base, i, sha, ("iid10", "iid30", "EP6"), clean)
        for f, c in zip(frames, clean):
            rows.append(dict(**observe(f.planes), clean=c))
        print("OBSERVED", source.items[i][0].name, flush=True)
    a = {k: np.array([r[k] for r in rows]).reshape(SOURCES, 15, *np.shape(v))
         for k, v in rows[0].items()}
    a.update(profiles=profiles, bpp=base.bpp[0, :, 0, 0])
    return a


def top_coverage(values, sites):
    n, t, c = values.shape
    require(n >= 2 and t > 0 and (values >= 0).all() and sites.shape == (n, t)
            and (sites > 0).all(), "invalid support table")
    totals = values.sum(-1, keepdims=True)
    normalized = values/np.where(totals > 0, totals, 1)
    def descending(v):
        return np.argsort(-v, axis=-1, kind="stable")
    global_order = np.stack([descending(np.delete(normalized, i, axis=0).mean((0, 1)))
                             for i in range(n)])
    current = descending(normalized)
    previous = np.concatenate((global_order[:, None, :], current[:, :-1]), axis=1)
    result = {}
    for name, order in (("current", current), ("other_sources", global_order[:, None, :]),
                        ("previous", previous)):
        ranked = np.take_along_axis(normalized, order, axis=2)
        prefix = np.concatenate((np.zeros((n, t, 1)), ranked.cumsum(-1)), axis=2)
        result[name] = prefix[:, :, np.array(BUDGETS)*c//10]
    require(np.all(result["current"]+1e-10 >= result["other_sources"])
            and np.all(result["current"]+1e-10 >= result["previous"]),
            "invalid addressable support")
    return result


def summarize(a):
    require(a["nonzero"].shape == a["energy"].shape == (SOURCES, 15, 224),
            "incomplete observations")
    sites = a["sites"]
    nz = a["nonzero"]
    require((nz <= sites[..., None]).all() and np.array_equal(nz > 0, a["energy"] > 0),
            "invalid nonzero counts")
    out = dict(decision=None, budgets=list(BUDGETS), frames=int(sites.size))
    for name in ("nonzero", "energy"):
        v = a[name]
        total = v.sum(-1)
        used = total > 0
        actual = top_coverage(v, sites)
        best = a["ideal_"+name]/np.where(used, total, 1)[..., None]
        require((best+1e-10 >= actual["current"]).all(), "bad ideal bound")
        out[name] = dict(zero_frames=int((~used).sum()),
                         mv_share=float((v[..., :128].sum(-1)[used]/total[used]).mean())
                         if used.any() else None,
                         complete_active_channels=int((v > 0).any((0, 1)).sum()),
                         coverage={k: x[used].mean(0).tolist() if used.any() else None
                                   for k, x in {**actual, "symbol_oracle": best}.items()})
    fraction = nz.sum(-1)/(224*sites)
    out.update(nonzero_percentiles=np.percentile(fraction, [0, 10, 50, 90, 100]).tolist(),
               fits_one=int((nz.sum(-1) <= a["capacity"][..., 0]).sum()),
               active_channels=np.percentile((nz > 0).sum(-1), [10, 50, 90]).tolist())
    return out
