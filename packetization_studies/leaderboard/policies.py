"""Read and verify 024 cross-fitted policies before materializing their received paths."""
import numpy as np

from .data import check, read, pick

RULES = ("joint", "direct", "noJ", "reverse", "G00", "G10", "G01",
         "shrink", "instant", "nohistory", "backward")
OPEN = dict(all32=np.arange(32), endpoints=np.array([0, 31]), onechange=2**np.arange(6)-1)


def replay(saved):
    n = len(saved["open_scores"])
    loc = np.zeros((n, len(RULES), 3), int)
    for t in range(5):
        scores = saved[f"scores{t}"]
        check(scores.shape == (n, len(RULES), 3, 2**t) and np.isfinite(scores).all(), "024 steps")
        loc = 2*loc+(np.take_along_axis(scores, loc[..., None], -1)[..., 0] > 1e-12)
    result = dict(zip(RULES, loc.swapaxes(0, 1)))
    for k, ids in OPEN.items():
        pred = saved["open_scores"][..., ids]
        check(pred.shape == (n, 3, len(ids)) and np.isfinite(pred).all(), "024 open")
        result[k] = ids[(pred >= pred.max(-1, keepdims=True)-1e-12).argmax(-1)]
    return result


def check_inputs(x, saved):
    f = x["feature"]
    check(f.shape == (25, 15, 4) and np.array_equal(f, saved["held_input"]), "024 holdout features")
    for i in range(25):
        tr = np.delete(np.arange(25), i)
        cuts = np.sort(f[tr].reshape(360, 4), axis=0)[44::45][:7]
        check(np.array_equal(saved["train"][i], tr) and np.array_equal(saved["cuts"][i], cuts),
              "024 train/test split")
        raw = f[i].reshape(3, 5, 4)
        levels = (raw[:, :, None, :] > cuts).sum(2)
        for t in range(5):
            z = np.column_stack((raw[:, t], levels[:, :t].reshape(3, -1)))
            check(np.array_equal(saved[f"input{t}"][i], z), "024 causal input")
            label = f"history{t}_"
            z4 = (z[:, :4]-saved[label+"mean"][i])/saved[label+"scale"][i]
            pred = z4 @ saved[label+"slope"][i]+saved[label+"intercept"][i]
            check(np.allclose(saved[f"scores{t}"][i, RULES.index("nohistory")], pred,
                              atol=1e-12, rtol=0), "024 current-only scores")


def decisions(root, trees, clean, arms, ssim, *, job_root=None):
    base = job_root or root
    report = read(base, "offline-switch-712.json")
    saved = read(base, "offline-switch-712.npz")
    check(report["sha256"] == "667ddd6b23e00e61889ea89c8ce1daab0221c58ca2cc4c9e93b6d634bc9d1474"
          and report["samples"] == trees[0]["samples"].tolist() and len(trees) == 2,
          "024 cross-fit provenance")
    check_inputs(trees[0], saved)
    for k, paths in replay(saved).items():
        check(np.array_equal(paths, saved["path_"+k]) and np.array_equal(paths, report["choices"][k]),
              "024 inconsistent actions")
        for side, x in enumerate(trees):
            tag = f"024/{k}·C{side}"
            arms[tag] = pick(x["mse"], paths)
            ssim[tag] = pick(x["ssim"], paths)
    counts = {k: int((a <= 2*clean).sum()) for k, a in arms.items()}
    check(all(counts.get(k) == n for k, n in report["totals"].items()), "024 opponent totals")
    return report
