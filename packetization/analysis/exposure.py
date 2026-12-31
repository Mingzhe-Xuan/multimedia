"""Trace-specific constraints from the fixed receiver and five-frame resets."""
import numpy as np


def exposures(events, packets, video):
    if not 1 <= packets <= 63:
        raise ValueError("unsupported event width")
    observations = np.asarray(events)
    if observations.dtype.kind not in "ui" or np.any(observations < 0):
        raise ValueError("invalid reception bits")
    masks = observations.astype(np.uint64)
    data = masks >> 1 if video else masks
    full = (1 << packets) - 1
    if np.any(data > full):
        raise ValueError("reception outside packet width")
    partial = (data != 0) & (data != full)
    prior = np.zeros_like(partial)
    if video:
        for f in range(1, partial.shape[-1]):
            if f % 5:
                prior[..., f] = partial[..., f-1] | prior[..., f-1]
    return partial, prior


def diagnose(panel, arrays, design):
    """Report necessary conditions for changing a decoded frame, never sufficiency."""
    actual = arrays["passed"]
    video = design["codec"] == "grace"
    partial, prior = exposures(arrays["events"], design["packets"], video)
    independent = ~(partial | prior)
    if not np.all(actual[:, independent] == actual[:1, independent]):
        raise ValueError("different pass flags on layout-independent frames")
    if "mse" in arrays:
        losses = arrays["mse"][:, independent]
        if not np.allclose(losses, losses[:1], equal_nan=True, atol=1e-12, rtol=2e-5):
            raise ValueError("different reconstructions without a partial-packet event")
    impossible = independent & ~actual[0]
    def details(take):
        count = int(take.sum())
        if not count:
            return dict(count=0)
        values = actual[:, take].mean(1)*100.
        return dict(count=count, score=dict(zip(panel.methods, values.tolist())))
    groups = {
        "independent": independent, "first_partial": partial & ~prior,
        "history_only": ~partial & prior, "partial_with_history": partial & prior,
    }
    by_window = {}
    if video:
        offsets = np.arange(panel.frames) % 5
        for pos in range(5):
            by_window[str(pos+1)] = details(np.broadcast_to(offsets == pos, partial.shape))
    by_channel = {}
    for j, label in enumerate(panel.channels):
        best = float(actual[:, :, j].mean(axis=(1, 2, 3)).max()*100.)
        bound = float(100. * (1. - impossible[:, j].mean()))
        by_channel[label] = dict(max_possible=bound, best_observed=best,
                                 max_gain_pp=max(0., bound-best))
    return dict(total=partial.size, independent_failures=int(impossible.sum()),
                max_possible=float((1.-impossible.mean())*100),
                best_observed=float(actual.mean(axis=(1, 2, 3, 4)).max()*100),
                by_channel=by_channel, by_window=by_window,
                groups={name: details(group) for name, group in groups.items()})
