"""Frozen transfer of development-only policies to independent video collections."""
import numpy as np

from packetization.metrics import bootstrap
from packetization.network import derive_seed, trace
from packetization_studies.audit import require
from packetization_studies.offline import aligned, load_controls
from packetization_studies.offline.prefix_fit import reference, ridge
from packetization_studies.offline.switch import contrasts, design

METHODS = ("D", "C0", "006/prefix", "006/direct",
           "024/nohistory", "024/noJ", "024/joint", "024/G01")
N = 32
R = 5
CHANNELS = ("iid30", "matched2", "matched8", "iid10", "iid20", "EP6")
DATASETS = ("Video-MME", "LongVideoBench", "StreamingBench")


def training(root):
    m, a = load_controls(root, "decision-706")
    n, b = load_controls(root, "decision_rev-708")
    aligned(m, n)
    for name in ("samples", "feature", "events", "clean", "indices"):
        require(np.array_equal(a[name], b[name]), name)
    y = np.concatenate([v["passed"][..., v["indices"]].reshape(75, 3, 32, 5)
                        for v in (a, b)], axis=1)
    require(y[:, :3, 0].sum() == 504 and y[:, :3, -1].sum() == 486
            and y[:, 3:, -1].sum() == 460, "development endpoints")
    return a["feature"], y, m


def fit(features, y):
    n = len(features)
    require(features.shape == (n, 15, 4) and y.shape == (n*3, 6, 32, 5), "training axes")
    x, cuts = design(features, np.arange(n))
    weights = np.ones((1, 3*n))
    model = {"cuts": cuts.tolist()}

    def train(key, matrix, labels):
        _, params = ridge(matrix, labels, weights, matrix[:1])
        model[key] = {k: v[0].tolist() for k, v in params.items()}

    d = y[:, :3, 0].mean((1, 2))
    gain = y[:, :, -1].mean((1, 2))-d
    train("start", x[0], np.column_stack((d, gain)))
    for t in range(5):
        m, layer, _, _, direct = contrasts(y, t)
        train(f"now{t}", x[t][:, :4], direct.mean(1, keepdims=True))
        train(f"step{t}", x[t], np.column_stack((m, layer[..., 0], layer[..., 3])))
    return model


def predict(model, features):
    """Only current and past rows are read for each decision."""
    require(features.shape == (15, 4) and np.isfinite(features).all(), "input")
    def score(key, z):
        p = model[key]
        return (z-p["mean"])/p["scale"] @ p["slope"]+p["intercept"]

    out = np.zeros((len(METHODS), 15), dtype=int)
    out[1] = 1
    for i, z in enumerate(features):
        t = i % 5
        if t == 0:
            history = []
            d, gain = score("start", z)
            out[2:4, i:i+5] = np.array([d < reference(.3), gain > 0])[:, None]
        out[4, i] = score(f"now{t}", z)[0] > 1e-12
        m, j, g = np.split(score(f"step{t}", np.r_[z, history]), 3)
        for k, adjust in enumerate((np.zeros_like(m), j, g), 5):
            h = 0
            for bit in out[k, i-t:i-1] if t else ():
                h = 2*h+bit
            sign = 1-2*out[k, i-1] if t else 0
            out[k, i] = m[h]+sign*.5*adjust[h] > 1e-12
        history.extend((z > np.asarray(model["cuts"])).sum(0))
    return out


def burst(base, length, rng):
    # Use a circular sequence to avoid privileging packet zero. Refresh is untouched.
    result = base.copy()
    m = int((~base[:, :10]).sum())
    size = len(base)*10
    if m in (0, size):
        return result
    k = max(1, min(size-m, round(m/length)))

    def parts(total):
        cuts = np.sort(rng.choice(total-1, k-1, replace=False))+1
        return np.diff(np.r_[0, cuts, total])

    sizes = np.column_stack((parts(m), parts(size-m))).ravel()
    keep = np.repeat(np.tile([False, True], k), sizes)
    result[:, :10] = np.roll(keep, rng.integers(size)).reshape(-1, 10)
    return result


def events(sha):
    rows = []
    for r in range(R):
        seed = derive_seed("external-v1", sha, r)
        # Shared uniforms for the three IID rates give nested erasures.
        base = trace("iid30", seed, 15, 11)
        matched = [burst(base, length, np.random.default_rng(derive_seed(seed, length)))
                   for length in (2, 8)]
        rows.append([base, *matched, trace("iid10", seed, 15, 11),
                     trace("iid20", seed, 15, 11), trace("EP6", derive_seed(seed, "EP6"), 15, 11)])
    return np.stack(rows, axis=1)


def stats(clean, errors, structural):
    n = len(clean)
    require(errors.shape == structural.shape == (n, len(METHODS), R, 15)
            and clean.shape == (n, 15) and np.isfinite(clean).all()
            and (clean >= 0).all() and np.isfinite(errors).all() and (errors >= 0).all()
            and np.isfinite(structural).all(), "metric axes")
    passed = errors <= 2*clean[:, None, None]
    counts = passed.sum((2, 3)).T
    result = {}
    for k, key in enumerate(METHODS):
        e = errors[:, k]
        result[key] = dict(count=int(counts[k].sum()), rate=float(passed[:, k].mean()*100),
                           per_source=counts[k].tolist(), mse=float(e.mean()),
                           psnr=float((-10*np.log10(e)).mean()) if e.min() > 0 else None,
                           ssim=float(structural[:, k].mean()))
    comparisons = []
    for a, rivals in [(4, [3]), (4, [2, 3]), (4, [0]), (6, [2])]:
        comparisons.append(bootstrap(counts[[a, *rivals]]*(100/(15*R)),
                                     METHODS[a], [METHODS[j] for j in rivals]))
    return dict(methods=result, contrasts=comparisons, n=n, total=n*R*15)
