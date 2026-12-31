"""Generate traces independently of strategy calls and keep the future private."""
from dataclasses import dataclass
import hashlib
import math
import time

import numpy as np
import torch

from packetization.configs import VERSION
from packetization.network import STEADY, derive_seed, trace, trace_id
from packetization.strategies import HEADER_BYTES, Spec


def traces(d, source_sha, channel):
    frames, events = (15, d.packets+1) if d.codec == "grace" else (1, d.packets)
    base = (VERSION, "erasures", d.split, source_sha, STEADY.get(channel, channel), d.packets)
    if d.codec == "resicomp":
        stream = trace(channel, derive_seed(*base), d.repeats, events)
        return [stream[i:i+1] for i in range(d.repeats)]
    return [trace(channel, derive_seed(*base, i), frames, events) for i in range(d.repeats)]


def episodes(d, source_sha):
    return {name: [(trace_id(stream), stream) for stream in traces(d, source_sha, name)]
            for name in d.channels}


def mask_id(layout_sha, bits):
    return hashlib.sha256((layout_sha + "/" + bits).encode("ascii")).hexdigest()


def public_seed(packets, frame):
    # Public randomness cannot depend on a hash of frames that have not yet arrived.
    return derive_seed(VERSION, "layout", packets, frame)


@dataclass
class Layout:
    ids: torch.Tensor
    layout_sha: str
    header: bytes
    seed: int
    selection_ms: float
    receive_ms: float
    bpp: float

    def expand(self, bits):
        # Every received payload contains this selector. Absent headers convey no data.
        if not bits.any():
            return torch.zeros_like(self.ids, dtype=torch.bool)
        return torch.tensor(bits, device=self.ids.device, dtype=torch.bool)[self.ids]

    def report(self, packets):
        return dict(layout=self.layout_sha, header=self.header.hex(), public_seed=self.seed,
                    selector_bytes=packets * len(self.header),
                    reserved_bytes=packets * HEADER_BYTES, selection_ms=self.selection_ms,
                    receive_ms=self.receive_ms, bpp=self.bpp, units=self.ids.numel())


def plan(strategy, codec, frame, spec, history, rate_seed):
    start = time.perf_counter_ns()
    assignment, header = strategy.packetize(spec, frame.planes, history)
    selected = time.perf_counter_ns()
    # Build the receiver's table from public state and header before any masks
    # are applied. It can be reused whenever any one copy of that header arrives.
    received = np.ones(spec.packets, dtype=bool)
    restored, full = strategy.restore_layout(spec, header, received)
    decoded = time.perf_counter_ns()
    if not np.array_equal(assignment, restored) or not full.all():
        raise ValueError("layout is not independently recoverable")
    identity = hashlib.sha256(restored.astype("<i4", copy=False).tobytes()).hexdigest()
    ids = torch.tensor(restored, device=frame.original.device, dtype=torch.int32)
    bpp = codec.bpp(frame, ids, spec.packets, rate_seed)
    if not math.isfinite(bpp) or bpp < 0:
        raise ValueError("invalid source rate")
    return Layout(ids, identity, header, spec.seed, (selected-start)*1e-6,
                  (decoded-selected)*1e-6, bpp)


def layouts(d, strategy, codec, frames, source_sha, channel):
    history = ()
    result = []
    for idx, frame in enumerate(frames, 1):
        seed = public_seed(d.packets, idx)
        spec = Spec(frame.geometry, d.packets, seed, idx, channel)
        current = plan(strategy, codec, frame, spec, history,
                       derive_seed(VERSION, "entropy", source_sha, idx))
        result.append(current)
        history += (current.header,)
    return result
