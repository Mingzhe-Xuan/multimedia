"""Expected finite-horizon event probabilities and empirical burst summaries."""
import numpy as np

from . import CONTROLS, EP, rates, trace


def marginals(channel, frames, events):
    if min(frames, events) <= 0:
        raise ValueError("invalid stream geometry")
    if channel in CONTROLS:
        return (~trace(channel, 0, frames, events)).astype(float)
    if channel not in EP:
        return np.full((frames, events), rates(channel)[0])
    transition = EP[channel].transition()
    prior = np.full(3, 1 / 3)
    loss = np.empty(frames * events)
    for i in range(loss.size):
        prior = prior @ transition
        loss[i] = prior[1]
    return loss.reshape(frames, events)


def describe(channel, groups, codec):
    # A single image tracer runs across repetitions. A video tracer restarts
    # for the next independent trial, but never at a five-frame boundary.
    streams = [[~s for _, s in group] for group in groups]
    if codec == "grace":
        sequences = [s for group in streams for s in group]
    else:
        sequences = [np.concatenate(group, axis=0) for group in streams]
    expected = marginals(channel, *sequences[0].shape)
    actual = np.stack(sequences)
    bursts = []
    for sequence in sequences:
        changes = np.diff(np.concatenate(([0], sequence.ravel().astype(int), [0])))
        bursts.extend((np.flatnonzero(changes == -1) - np.flatnonzero(changes == 1)).tolist())
    return dict(steady_loss=None if channel in CONTROLS else rates(channel)[0],
                expected_loss=float(expected.mean()), observed_loss=float(actual.mean()),
                expected_per_position=expected.mean(axis=0).tolist(),
                observed_per_position=actual.mean(axis=(0, 1)).tolist(),
                expected_initial_event=float(expected[0, 0]),
                observed_initial_event=float(actual[:, 0, 0].mean()),
                bursts=len(bursts), mean_run=float(np.mean(bursts)) if bursts else None,
                maximum_run=max(bursts, default=0), events=actual.size)


if __name__ == "__main__":
    print("channel equilibrium first 10-events 30-events 165-events first-position refresh")
    for name in EP:
        video = marginals(name, 15, 11)
        estimates = [rates(name)[0], video[0, 0], video.ravel()[:10].mean(),
                     video.ravel()[:30].mean(), video.mean(), video[:, 0].mean(), video[:, -1].mean()]
        print(name, *(f"{100*x:.4f}" for x in estimates))
