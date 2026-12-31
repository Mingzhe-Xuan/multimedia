"""Sender choice and independently reconstructible packet assignments."""
from dataclasses import dataclass
from functools import cached_property
from importlib import import_module
import math
import re

import numpy as np

from . import baselines

HEADER_BYTES = 16


@dataclass(frozen=True)
class Spec:
    """Public constants. Each plane is (units per site, height, width) in CHW order."""
    planes: tuple[tuple[int, int, int], ...]
    packets: int
    seed: int
    frame: int
    channel: str

    def __post_init__(self):
        if not self.planes or any(len(p) != 3 or min(p) < 1 for p in self.planes):
            raise ValueError("invalid plane geometry")
        if not 1 <= self.packets <= self.units:
            raise ValueError("invalid packet count")

    @cached_property
    def units(self):
        return sum(map(math.prod, self.planes))

    @property
    def sizes(self):
        return np.diff(np.arange(self.packets + 1, dtype=np.int64) * self.units // self.packets)


def validate(spec, assignment):
    """Each unit maps to exactly one packet with a prescribed integer capacity."""
    ids = np.asarray(assignment)
    if ids.shape != (spec.units,) or ids.dtype.kind not in 'iu':
        raise ValueError("one integer packet ID per unit required")
    if ids.min() < 0 or ids.max() >= spec.packets:
        raise ValueError("packet out of range")
    ids = np.array(ids, dtype=np.int32, copy=True)
    if not np.array_equal(np.bincount(ids, minlength=spec.packets), spec.sizes):
        raise ValueError("packet capacity mismatch")
    ids.setflags(write=False)
    return ids


class Strategy:
    def __init__(self, name):
        self.name = name
        if name in baselines.NAMES:
            self.impl = None
        elif re.fullmatch(r"idea_[0-9]{3,}", name):
            self.impl = import_module(f"packetization.strategies.{name}")
        else:
            raise ValueError(f"invalid strategy: {name}")

    def layout(self, spec, header):
        if self.impl is None:
            return baselines.layout(self.name, spec)
        return self.impl.layout(spec, header)

    def packetize(self, spec, planes, history=()):
        if self.impl is None:
            header = b""
        else:
            # Sender receives private copies; its writes must not change decoded values.
            header = self.impl.select(spec, tuple(p.copy() for p in planes), history)
        if type(header) is not bytes or len(header) > HEADER_BYTES:
            raise ValueError("invalid side information")
        assignment = validate(spec, self.layout(spec, header))
        return assignment, header

    def restore_layout(self, spec, header, received):
        received = np.asarray(received)
        if received.shape != (spec.packets,) or received.dtype != np.bool_:
            raise ValueError("invalid receiver mask")
        if not received.any() or header is None:
            return None, np.zeros(spec.units, dtype=bool)
        restored = validate(spec, self.layout(spec, header))
        return restored, received[restored]


def receive(strategy, spec, packetization, received):
    """Every data packet carries the same selector. No payload carries a free map."""
    ids, header = packetization
    restored, present = strategy.restore_layout(spec, header if received.any() else None, received)
    if restored is not None and not np.array_equal(ids, restored):
        raise ValueError("sender and receiver disagree")
    return present
