"""025 A2 first gate. Freeze each held-out direction before any successor replay."""
import numpy as np

from packetization.network import EP
from packetization_studies.audit import require
from . import aligned, load_controls
from .prefix_fit import features, ridge


def project(values):
    """Equal-weight least-squares isotonic regression, then interval projection."""
    out = np.empty_like(values, dtype=np.float64)
    for row, result in zip(values.reshape(-1, 5), out.reshape(-1, 5)):
        blocks = []
        for v in row:
            blocks.append((float(v), 1))
            while len(blocks) >= 2:
                a, n = blocks[-2]
                b, m = blocks[-1]
                if a/n <= b/m:
                    break
                blocks[-2:] = [(a+b, n+m)]
        result[:] = np.repeat([a/n for a, n in blocks], [n for a, n in blocks])
    return np.clip(out, 0, 1)


def direction(h, d):
    h2, h3, h4, h5, h6 = np.moveaxis(h, -1, 0)
    return -d[0]*((h5-h4)-(h3-h2))+d[3]*((h6-h5)-(h4-h3))


def net(sign, g):
    return float(50*(np.mean(sign*g)-abs(np.mean(g))))


def labels(y):
    require(y.ndim == 4 and y.shape[0] == 2 and y.shape[-1] == 8, "two phases required")
    require(np.array_equal(y[0, ..., [0, 7]], y[1, ..., [7, 0]]), "unpaired complementary doses")
    r = y.mean(0)
    return np.stack([r[..., 4], r[..., 5:7].mean(-1), r[..., 7],
                     r[..., 1:3].mean(-1), r[..., 3]], -1)


def fit(x, y, d):
    n, w, p = x.shape
    target = labels(y)
    g = y[..., :4].astype(float)-y[..., 4:]
    fwd, rev = g @ d, g @ d[[0, 2, 1, 3]]
    v = ((fwd+rev)/2).mean(0)
    require(np.max(abs(direction(target, d)-v)) < 1e-12, "incorrect training response")
    train = np.repeat(1.-np.eye(n), w, axis=1)
    outputs = np.concatenate([target, v[..., None]], axis=-1)
    raw, coefs = ridge(x.reshape(n*w, p), outputs.reshape(n*w, 6), train, x)
    err = float(np.max(abs(direction(raw[..., :5], d)-raw[..., 5])))
    require(err < 1e-10, "linear control mismatch")
    smoothed = project(raw[..., :5])
    margin = direction(smoothed, d)
    signs = np.where(margin > 1e-12, 1, -1)
    return dict(signs=signs, margin=margin, projected=smoothed, direct=raw[..., 5],
                predictions=raw[..., :5], error=err, targets=target, training=train.astype(int),
                coef=coefs, fwd=fwd[0], rev=rev[0], v=v)


def contrast():
    # Independent four-slot stationary probability by enumerating group receive patterns.
    p = EP["EP6"]
    out = []
    for c, d in np.ndindex(2, 2):
        terms = []
        for steps, observed in [((1, 1, 6), (c, 1, d, 0)), ((6, 1, 1), (1, d, 0, c))]:
            z = p.equilibrium()
            for power, bit in zip((0, *steps), observed):
                z = (z @ np.linalg.matrix_power(p.transition(), power))*(np.array([1, 0, 1]) == bit)
            terms.append(z.sum())
        out.append(terms[0]-terms[1])
    return np.array(out)


def summary(result):
    signs = result["signs"]
    j = {k: net(signs, result[k]) for k in ("fwd", "rev", "v")}
    checks = dict(primary=j["fwd"] >= .5, reversed=j["rev"] > 0)
    def export(v):
        return v.tolist() if isinstance(v, np.ndarray) else v
    return dict(decision=all(checks.values()), checks=checks, net_pp=j,
                X=int((signs == 1).sum()), disagreement=int(((result["direct"] > 1e-12) !=
                                                           (signs == 1)).sum()),
                coefficients={k: v.tolist() for k, v in result["coef"].items()},
                **{k: export(v) for k, v in result.items() if k != "coef"})


def run(root):
    info, x = load_controls(root, "twins-709")
    meta, support = load_controls(root, "support-652")
    aligned(info, meta)
    d = contrast()
    require(np.array_equal(x["profiles"], support["profiles"]) and
            np.array_equal(x["clean"], np.broadcast_to(support["clean"][:, ::5], (2, 25, 3)))
            and np.array_equal(x["passed"], x["mse"] <= 2*x["clean"][..., None])
            and np.array_equal(x["passed"], x["full"][..., [8, 9, 10, 11, 4, 5, 6, 7]]),
            "unverified anchors")
    require(np.max(abs(d-(x["xz"][0]-x["xz"][1])[8:12])) < 1e-12, "joint mass")
    f = features(support)[0]
    result = fit(f, x["passed"], d)
    require(np.max(abs(result["fwd"]-x["g"][0])) < 1e-12 and
            np.max(abs(result["rev"]-x["rev"][0])) < 1e-12 and
            np.max(abs(result["v"]-x["avg"].mean(0))) < 1e-12, "unpaired signs")
    return dict(**summary(result), samples=x["samples"].tolist(), features=f.tolist(), d=d.tolist())
