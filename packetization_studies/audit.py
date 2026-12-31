"""Reproduce P3 from frozen, public development results without codec access."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from packetization.network import PRIMARY
from packetization.strategies.baselines import NAMES


CORE = "47475e938ac66bb7161b43f8300aa90833cb531d5e22cdf574e5e5f17da07cc1"
IDENTITY = "32a3a77b4b1b8d03dbaf81427d94d77abeed7f536d0aeb9529478fe032bd5826"
DEV = [f"video-{i}.mp4" for i in range(61) if i % 5 < 2]
DIAGNOSTIC = ("iid10", "EP4", "burst2", "burst8")
INIT = ("EP1", "steady_EP1", "EP4", "steady_EP4")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mean_percent(a):
    return float(100 * np.mean(a, dtype=np.float64))


def per_method(a):
    return dict(zip(NAMES, map(mean_percent, a)))


def recompute(flags):
    """The five axes are method, source, channel, repeat and P-frame."""
    require(flags.dtype == np.bool_ and flags.ndim == 5, "bad pass flags")
    m, n, c, reps, frames = flags.shape
    require(n >= 2 and frames % 5 == 0 and min(flags.shape) > 0, "bad panel")
    counts = flags.sum(axis=4)
    cells = counts.sum(axis=3)
    by_ch = cells.sum(axis=1)
    # The fixed order of the public registry breaks ties in the training fold.
    other = by_ch[:, None, :] - cells
    trained = other.argmax(axis=0)
    held = np.take_along_axis(cells, trained[None], axis=0)[0]
    segments = flags.reshape(m, n, c, reps, frames//5, 5).sum(axis=-1)
    return dict(
        channel=mean_percent(by_ch.max(0) / (n * reps * frames)),
        source=mean_percent(cells.sum(axis=2).max(0) / (c * reps * frames)),
        source_channel=mean_percent(cells.max(0) / (reps * frames)),
        trace=mean_percent(counts.max(0) / frames),
        window=mean_percent(segments.max(0) / 5),
        channel_leave_one_source_out=mean_percent(held / (reps * frames)),
    )


@dataclass
class Run:
    info: dict
    flags: np.ndarray
    mse: np.ndarray
    clean: np.ndarray
    events: np.ndarray
    bpp: np.ndarray

    @property
    def design(self):
        return self.info["design"]

    def compare_channels(self, other, channels):
        """Repetitions and clean references are paired for the common prefixes."""
        for key in ("environment_sha", "code_sha", "model_sha", "protocol", "upstream"):
            require(self.info[key] == other.info[key], f"changed {key}")
        count = other.flags.shape[1]
        require(self.info["sources"][:count] == other.info["sources"], "source mismatch")
        same = self.design["model"] == other.design["model"]
        for name in channels:
            i = self.design["channels"].index(name)
            j = other.design["channels"].index(name)
            if self.design["packets"] == other.design["packets"]:
                require(np.array_equal(self.events[:count, i], other.events[:, j]),
                        "different reception traces")
                if same:
                    require(np.array_equal(self.mse[:, :count, i], other.mse[:, :, j],
                                           equal_nan=True), "different repeated outcomes")
            if same:
                require(np.array_equal(self.clean[:count, i], other.clean[:, j]),
                        "different reference")
                require(np.array_equal(self.bpp[:, :count, i], other.bpp[:, :, j]),
                        "different source budget")


def load(folder):
    folder = Path(folder)
    info = json.loads((folder / "results.json").read_text())
    d = info["design"]
    require(d["codec"] == "grace" and d["split"] == "dev" and d["repeats"] == 3,
            "only public GRACE development results")
    require(info["code_sha"] == CORE and info["protocol"] == "v1", "not P3 code")
    require(tuple(info["methods"]) == NAMES, "nonpublic or incomplete comparison")
    channels = tuple(d["channels"])
    if d["run"] == "primary":
        require((d["model"], d["packets"], channels) == ("2048", 10, PRIMARY),
                "wrong primary design")
        sources = DEV
    else:
        require(d["run"] == "diagnostic" and channels in (DIAGNOSTIC, INIT),
                "unexpected diagnostic")
        sources = DEV[:4]
    require([s["sample"] for s in info["sources"]] == sources, "unexpected sources")
    path = folder / "matrix.npz"
    require(digest(path) == info["matrix_sha256"], "matrix digest mismatch")
    with np.load(path, allow_pickle=False) as x:
        require(tuple(x["methods"]) == NAMES and tuple(x["channels"]) == channels
                and list(x["samples"]) == sources, "matrix axes mismatch")
        run = Run(info, x["passed"], x["mse"], x["clean_mse"], x["events"], x["bpp"])
    shape = len(NAMES), len(sources), len(channels), 3, 15
    require(run.flags.shape == run.mse.shape == run.bpp.shape == shape and
            run.clean.shape == run.events.shape == shape[1:] and
            run.flags.size == info["rows"], "matrix shape or denominator mismatch")
    require(np.isfinite(run.clean).all() and np.all(run.clean >= 0) and
            np.isfinite(run.bpp).all() and np.all(run.bpp >= 0), "bad reference or rate")
    require(run.events.dtype.kind == "u" and run.events.max() < 2**(d["packets"]+1),
            "bad packet events")
    require(np.all(np.isnan(run.mse) | (np.isfinite(run.mse) & (run.mse >= 0))),
            "bad distortion")
    require(np.array_equal(run.flags, run.mse <= 2 * run.clean), "incorrect score")
    recomputed = recompute(run.flags)
    for key in ("source", "channel", "source_channel", "trace"):
        require(abs(recomputed[key] - info["oracle"][key]) < 1e-10, "oracle mismatch")
    for k, score in per_method(run.flags).items():
        require(abs(score-info["score"][k]) < 1e-10, "mean score mismatch")
    for k, mat in zip(NAMES, run.mse):
        require(int(np.isnan(mat).sum()) == info["failures"][k], "dropped failures")
    return run

def summarize(run, indexes=None):
    flags = run.flags if indexes is None else run.flags[:, indexes]
    scores = per_method(flags)
    winner = max(scores, key=scores.get)
    base = flags[NAMES.index(winner)]
    def paired(y):
        return [int((y & ~base).sum()), int((~y & base).sum())]
    return dict(sources=flags.shape[1], n=base.size, scores=scores, winner=winner,
                oracle=recompute(flags), all_fail=int((~flags.any(0)).sum()),
                all_pass=int(flags.all(0).sum()),
                paired={k: paired(y) for k, y in zip(NAMES, flags)})


def audit(primary, diagnostics, source_path):
    source_path = Path(source_path)
    require(digest(source_path) == IDENTITY, "unexpected source audit")
    identity = json.loads(source_path.read_text())
    require(not identity["flags"] and identity["pairs"] == 1830, "unresolved sources")
    require(primary.design["run"] == "primary", "missing primary matrix")
    require(all(r.design["run"] == "diagnostic" for r in diagnostics),
            "expected diagnostics")
    by_cell = {(r.design["model"], r.design["packets"], tuple(r.design["channels"])): r
               for r in diagnostics}
    expected = {(m, k, DIAGNOSTIC) for m in ("512", "2048") for k in (4, 10, 20)}
    expected.add(("2048", 10, INIT))
    require(len(diagnostics) == len(expected) and set(by_cell) == expected,
            "missing, duplicate or unexpected diagnostics")
    for k in (4, 10, 20):
        low = by_cell["512", k, DIAGNOSTIC]
        high = by_cell["2048", k, DIAGNOSTIC]
        high.compare_channels(low, DIAGNOSTIC)
        primary.compare_channels(high, ("iid10", "EP4"))
        for r in (low, high):
            by_cell[r.design["model"], 10, DIAGNOSTIC].compare_channels(r, DIAGNOSTIC)
    primary.compare_channels(by_cell["2048", 10, INIT], ("EP1", "EP4"))
    groups = {}
    for dimension in ("spatial", "temporal"):
        partition = identity["development_groups"][dimension]
        require(sorted(partition["low"] + partition["high"]) == sorted(DEV) and
                len(partition["low"]) == len(DEV)//2, "bad development grouping")
        for tier in ("low", "high"):
            ids = partition[tier]
            indexes = [DEV.index(name) for name in ids]
            groups[f"{dimension}_{tier}"] = dict(ids=ids, **summarize(primary, indexes))
    outputs = {}
    for (model, k, channels), r in sorted(by_cell.items()):
        key = "initialization" if channels == INIT else f"{model}-k{k}"
        outputs[key] = dict(matrix_sha256=r.info["matrix_sha256"], **summarize(r))
    return dict(primary=dict(matrix_sha256=primary.info["matrix_sha256"], **summarize(primary)),
                groups=groups, diagnostics=outputs, source_sha256=IDENTITY, code_sha=CORE)
