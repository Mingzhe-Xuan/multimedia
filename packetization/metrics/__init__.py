"""Quality and paired decisions. No codec or CUDA imports for offline auditing."""
from dataclasses import dataclass
import math

import numpy as np


def accepted(clean, damaged):
    if not math.isfinite(clean) or clean < 0:
        raise ValueError("invalid clean reconstruction")
    if damaged is None:
        return False
    if not math.isfinite(damaged) or damaged < 0:
        raise ValueError("invalid damaged MSE")
    return damaged <= 2. * clean


def psnr(mse):
    return None if mse is None or mse == 0 else -10. * math.log10(mse)


def scores(clean, damaged, ssim=None, lpips=None, reason=None):
    if bool(reason) != (damaged is None):
        raise ValueError("record a failure reason iff decoding failed")
    return dict(clean_mse=clean, mse=damaged, passed=accepted(clean, damaged),
                clean_psnr=psnr(clean), psnr=psnr(damaged), ssim=ssim,
                lpips=lpips, failure=reason)


@dataclass(frozen=True)
class Panel:
    """One entry for each (method, sample, channel, repetition, frame)."""
    methods: tuple
    samples: tuple
    channels: tuple
    repeats: int
    frames: int

    def matrix(self, records):
        axes = [self.methods, self.samples, self.channels]
        if any(len(set(x)) != len(x) or not x for x in axes) or min(self.repeats, self.frames) < 1:
            raise ValueError("invalid panel dimensions")
        lookup = [{name: i for i, name in enumerate(axis)} for axis in axes]
        dims = tuple(map(len, axes)) + (self.repeats, self.frames)
        matrix = np.full(dims, -1, dtype=np.int8)
        pairs = {}
        for row in records:
            i, j, k = (d[row[key]] for d, key in zip(lookup, ("strategy", "sample", "channel")))
            r, f = row["repeat"], row["frame"] - 1
            if not 0 <= r < self.repeats or not 0 <= f < self.frames:
                raise ValueError("invalid index")
            key = i, j, k, r, f
            if matrix[key] != -1:
                raise ValueError(f"duplicate record: {key}")
            value = accepted(row["clean_mse"], row["mse"])
            if value != row["passed"] or bool(row["failure"]) != (row["mse"] is None):
                raise ValueError("invalid outcome")
            pair = (row["trace"], row["events"], row["clean_mse"], row["source_sha"])
            if pairs.setdefault(key[1:], pair) != pair:
                raise ValueError("unpaired inputs")
            matrix[key] = value
        if (matrix == -1).any():
            raise ValueError(f"missing records: {(matrix == -1).sum()}")
        return matrix * 100.

    def summary(self, values):
        per_trace = values.mean(-1)
        cell = per_trace.mean(-1)
        per_source = cell.mean(-1)
        per_channel = cell.mean(1)
        avg = per_source.mean(1)
        return dict(
            score=dict(zip(self.methods, avg.tolist())),
            by_source=dict(zip(self.methods, [dict(zip(self.samples, x)) for x in per_source.tolist()])),
            by_channel=dict(zip(self.methods, [dict(zip(self.channels, x)) for x in per_channel.tolist()])),
            winner=self.methods[int(avg.argmax())],
            oracle=dict(source=float(per_source.max(0).mean()),
                        channel=float(per_channel.max(0).mean()),
                        source_channel=float(cell.max(0).mean()),
                        trace=float(per_trace.max(0).mean())),
        )

    def compare(self, values, candidate, baselines, channels=None):
        if not baselines or candidate in baselines or len(set(baselines)) != len(baselines):
            raise ValueError("invalid opponents")
        selected = self.channels if channels is None else tuple(channels)
        if not selected or len(set(selected)) != len(selected):
            raise ValueError("invalid scope")
        indices = [self.channels.index(c) for c in selected]
        points = values[:, :, indices, :, :].mean((2, 3, 4))
        methods = [self.methods.index(x) for x in (candidate, *baselines)]
        return bootstrap(points[methods], candidate, baselines)


def bootstrap(points, candidate, baselines):
    """Resample paired videos. Repeat the opponent maximization in every draw."""
    points = np.asarray(points, dtype=np.float64)
    if (points.ndim != 2 or not points.shape[1] or points.shape[0] != 1 + len(baselines)
            or not len(baselines) or not np.isfinite(points).all()):
        raise ValueError("invalid video panel")
    n = points.shape[1]
    draws = np.random.default_rng(314159).integers(n, size=(10000, n))
    means = points.mean(axis=1)
    best = int(np.argmax(means[1:]))
    replicates = points[:, draws].mean(axis=2)
    lo, hi = np.percentile(replicates[0] - replicates[1:].max(axis=0), [2.5, 97.5])
    delta = means[0] - means[best+1]
    return dict(candidate=candidate, score=float(means[0]), strongest=baselines[best],
                baseline_score=float(means[best+1]), delta_pp=float(delta),
                ci95_pp=[float(lo), float(hi)], n=n,
                clears_numerical_gate=bool(delta >= 5. - 1e-12 and lo > 0))
