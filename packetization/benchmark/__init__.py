"""Logical packet evaluation. One encode per sample, identical events per strategy."""
import torch

from packetization.metrics import scores
from packetization.metrics.quality import mse, verify_pixels
from .plan import episodes, layouts, mask_id


def window_start(index):
    """Zero-based position in the array of P frames, excluding the I frame."""
    return index % 5 == 0


def evaluate_sample(design, strategies, codec, metric, path, source_sha, audit=None):
    frames = codec.encode(path)
    video = design.codec == "grace"
    if len(frames) != (15 if video else 1):
        raise ValueError("wrong frame count")
    if audit is not None:
        audit["codec"] = codec.audit()
    frozen = episodes(design, source_sha)
    clean = [mse(f.original, f.clean).item() for f in frames]
    clean_scores = [metric.measure(f, f.clean, err) for f, err in zip(frames, clean)]
    if any(x["failure"] for x in clean_scores):
        raise ValueError("nonfinite clean control")
    for strategy in strategies:
        fixed = None
        for channel, trials in frozen.items():
            if fixed is None:
                current = layouts(design, strategy, codec, frames, source_sha, channel)
                # Public fixed rules do not use channel or header history.
                if strategy.impl is None:
                    fixed = current
            else:
                current = fixed
            cache = {}
            for rep, (trace_sha, stream) in enumerate(trials):
                intact = True
                failed = False
                reference = None
                for i, (frame, layout, events) in enumerate(zip(frames, current, stream)):
                    if window_start(i):
                        reference = codec.initial if i == 0 else frames[i-1].clean
                        intact = True
                        failed = False
                    bits = "".join("1" if x else "0" for x in events)
                    present = events[:design.packets]
                    patch = bool(events[-1]) if video else False
                    intact = intact and bool(events.all())
                    # A full prefix has exactly the clean reference at every step.
                    if failed:
                        outcome = scores(clean[i], None, reason="reference_unavailable")
                    elif intact and design.run != "smoke":
                        reference = frame.clean
                        outcome = clean_scores[i]
                    elif not video and bits in cache:
                        outcome = cache[bits]
                    else:
                        mask = layout.expand(present)
                        reconstructed = codec.decode(frame, mask, patch, reference)
                        if reconstructed is None:
                            outcome = scores(clean[i], None, reason="decoder_no_output")
                        else:
                            outcome = metric.measure(frame, reconstructed, clean[i])
                            if intact and not torch.allclose(reconstructed, frame.clean, rtol=0, atol=1e-5):
                                raise RuntimeError("clean packet round trip changed reconstruction")
                            if audit is not None and not outcome["failure"]:
                                key = "intact" if intact else "loss"
                                if key not in audit:
                                    audit[key] = verify_pixels(frame.original, reconstructed, outcome)
                            reference = reconstructed
                        failed = bool(outcome["failure"])
                        if not video:
                            cache[bits] = outcome
                    yield dict(sample=path.name, source_sha=source_sha, strategy=strategy.name,
                               frame=i+1, repeat=rep, channel=channel, trace=trace_sha, events=bits,
                               geometry=frame.geometry,
                               mask=mask_id(layout.layout_sha, bits), **layout.report(design.packets),
                               **outcome)
