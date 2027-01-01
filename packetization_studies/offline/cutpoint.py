"""012. Freeze cut predictions using only element_random and support."""
import numpy as np

from packetization.strategies.baselines import NAMES
from packetization_studies.audit import DEV, digest, load, require
from packetization_studies.probes.devmap import ARCHIVE
from . import load_controls
from .prefix_fit import features, ridge


def pick(values):
    require(values.shape[-1] == 6 and np.isfinite(values).all(), "invalid cut scores")
    ok = values >= values.max(-1, keepdims=True)-1e-12
    return 5-np.argmax(ok[..., ::-1], -1)


def prediction(y, q):
    require(y.shape[-1] == 5 and 0 < q < 1, "invalid horizon")
    g = np.clip(y, 0, 1)
    one = np.ones_like(g[..., :1])
    state = np.concatenate((one, g), -1)
    totals = np.concatenate((0*one, g.cumsum(-1)), -1)
    survival = q**np.arange(6)
    sums = np.r_[0., survival[1:].cumsum()]
    f = totals + state*sums[::-1]
    reverse = sums[::-1]+survival[::-1]*totals
    pure = totals + (sums[-1]-sums)
    k = pick(f)
    gap = np.take_along_axis(f, k[..., None], -1)[..., 0]-np.maximum(f[..., 0], f[..., -1])
    return dict(g=g, forward=f, reverse=reverse, pure=pure, choose=k, neutral=pick(pure),
                interior=(0 < k) & (k < 5), gain_pp=20*gap)


def lock(x, d, q):
    require(x.shape == (25, 3, 4) and d.shape == (25, 3, 15) and d.dtype == np.bool_,
            "wrong development panel")
    labels = d.reshape(25, 3, 3, 5).mean(1)
    weights = (1-np.eye(25)).repeat(3, axis=1)
    pred, params = ridge(x.reshape(75, 4), labels.reshape(75, 5), weights, x)
    panel = prediction(pred, q)
    k = panel["choose"]
    n, gain = int(panel["interior"].sum()), float(panel["gain_pp"].mean())
    return dict(q=q, decision=bool(n >= 15 and gain >= 2), n=n, mean_pp=gain,
                by_source=panel["gain_pp"].mean(1).tolist(), counts=np.bincount(
                    k.ravel(), minlength=6).tolist(),
                sources=[int((k == j).any(1).sum()) for j in range(6)],
                **{key: val.tolist() for key, val in dict(**panel, **params, labels=labels,
                                                         raw=pred).items()})


def run(root):
    folder = root / "reports" / "vid-main-636"
    require(digest(folder / "audit.tar.gz") == ARCHIVE, "changed primary reference")
    base = load(folder)
    meta, support = load_controls(root, "support-652")
    for key in ("model_sha", "environment_sha", "code_sha", "design", "upstream", "protocol"):
        require(base.info[key] == meta[key], "unpaired "+key)
    require(base.info["sources"] == meta["inputs"] and
            np.all(base.clean == support["clean"][:, None, None, :]), "changed input or frame")
    inputs = features(support)[0]
    channels = {}
    for ch, q in (("iid30", .7), ("iid10", .9)):
        flags = base.flags[NAMES.index("element_random"), :, base.design["channels"].index(ch)]
        channels[ch] = lock(inputs, flags, q)
    return dict(sources=DEV, primary=ARCHIVE, support=meta["sha256"], features=inputs.tolist(),
                decision=channels["iid30"]["decision"], channels=channels)
