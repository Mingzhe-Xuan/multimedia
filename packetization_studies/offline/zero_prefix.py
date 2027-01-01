"""031 A0: first opportunities to change a decoded history by replacing D."""
import numpy as np

from packetization_studies.audit import require
from packetization_studies.leaderboard.policies import decisions
from .switch import inputs, PATHS

LOW = [0, 1, 5, 10, 30, 35, 36, 45, 46, 50, 51, 60]
D_COUNT = [8, 10, 6, 14, 15, 9, 11, 13, 13, 13, 15, 6]
GATES = [[3, 15, 1], [28, 4, 4], [7, 31, 1], [1, 0, 0], [0, 0, 0], [31, 16, 0],
         [12, 0, 3], [1, 0, 1], [2, 1, 0], [0, 2, 8], [0, 0, 0], [7, 21, 7]]
KEY = "024/nohistory·C0"


def low_ids(tree):
    ids = np.sort(np.argsort(tree["profiles"][:, 1], kind="stable")[:12])
    require(tree["samples"][ids].tolist() == [f"video-{k}.mp4" for k in LOW], "wrong subgroup")
    return ids


def potential(paths, events, y):
    n = len(paths)
    require(paths.shape == (n, 3) and (paths >= 0).all() and (paths < 32).all() and
            events.shape == (n, 3, 15, 11) and y.shape == (n, 3, 15), "wrong event axes")
    mask = PATHS[paths] == 0
    packets = events[..., :10].sum(-1).reshape(n, 3, 3, 5)
    eligible = mask[:, None] & (packets > 0) & (packets < 10)
    affected = np.maximum.accumulate(eligible, axis=-1)
    dates = np.where(eligible.any(-1), eligible.argmax(-1)+1, 6)
    missed = affected & ~y.reshape(n, 3, 3, 5)
    return dict(tau=dates.tolist(), use_d=mask.sum((1, 2)).tolist(),
                score=y.sum((1, 2)).tolist(), affected=affected.sum((1, 2, 3)).tolist(),
                recoverable=missed.sum((1, 2, 3)).tolist(), upper=int(y.sum()+missed.sum()))


def run(root):
    clean, arms, trees = inputs(root)
    report = decisions(root/"reports", trees, clean, arms, {}, job_root=root/"jobs")
    ids = low_ids(trees[0])
    paths = np.array(report["choices"]["nohistory"])[ids]
    y = {k: v[ids] <= 2*clean[ids] for k, v in arms.items()}
    total = {k: int(v.sum()) for k, v in y.items()}
    record = potential(paths, trees[0]["events"][ids], y[KEY])
    require(len(total) == 161 and total[KEY] == 390 and paths.tolist() == GATES
            and record["use_d"] == D_COUNT, "different registered paths")
    best = max(total, key=total.get)
    return dict(decision=record["upper"] >= total[best]+27, best=best, minimum=total[best]+27,
                totals=total, **record, paths=GATES, samples=trees[0]["samples"][ids].tolist())
