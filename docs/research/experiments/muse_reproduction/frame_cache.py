from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import BinaryIO


@dataclass(frozen=True)
class DiskFrame:
    offset: int
    size: int


@dataclass(frozen=True)
class CachedFrame:
    scene: int
    pixels: bytes | DiskFrame
    tokens: bytes = b""

    @property
    def resident_bytes(self):
        pixel_bytes = self.pixels.size if isinstance(self.pixels, DiskFrame) else len(self.pixels)
        return pixel_bytes + len(self.tokens)


class DeviceFrameCache:
    """Store sampled frames and their representative's original token bytes."""

    def __init__(self, capacity_bytes=None, *, backing_file: BinaryIO | None = None):
        if capacity_bytes is not None and capacity_bytes < 0:
            raise ValueError("Capacity must be nonnegative or None")
        if capacity_bytes is not None and backing_file is not None:
            raise ValueError("An append-only backing file requires an ample cache")
        self.capacity_bytes = capacity_bytes
        self._backing_file = backing_file
        self.resident_bytes = 0
        self.peak_bytes = 0
        self.evicted_frames = 0
        self._frames = OrderedDict()
        self._representatives = {}
        self._previous_tick = -1

    def _insert(self, tick, frame):
        current = self._frames.get(tick)
        old_size = current.resident_bytes if current is not None else 0
        size = frame.resident_bytes
        if self.capacity_bytes is not None and size > self.capacity_bytes:
            return False
        while self.capacity_bytes is not None and self.resident_bytes + size - old_size > self.capacity_bytes:
            oldest, evicted = self._frames.popitem(last=False)
            self.resident_bytes -= evicted.resident_bytes
            self.evicted_frames += 1
            if evicted.tokens:
                self._representatives.pop(evicted.scene)
            if oldest == tick:
                # A completed encoding cannot reinsert an evicted representative.
                return False
        self._frames[tick] = frame
        self.resident_bytes += size - old_size
        self.peak_bytes = max(self.peak_bytes, self.resident_bytes)
        if frame.tokens:
            self._representatives[frame.scene] = tick
        return True

    def capture(self, tick, scene, pixels):
        if tick <= self._previous_tick or not isinstance(pixels, bytes) or not pixels:
            raise ValueError("Frames must arrive in capture order with an exact byte payload")
        self._previous_tick = tick
        if self._backing_file is not None:
            offset = self._backing_file.seek(0, 2)
            if self._backing_file.write(pixels) != len(pixels):
                raise OSError("Incomplete raw frame write")
            pixels = DiskFrame(offset, len(pixels))
        return self._insert(tick, CachedFrame(scene, pixels))

    def attach_visual_tokens(self, representative_tick, payload):
        if not isinstance(payload, bytes) or not payload:
            raise ValueError("Original token payload must be nonempty bytes")
        frame = self._frames.get(representative_tick)
        if frame is None:
            return False
        previous = self._representatives.get(frame.scene, representative_tick)
        if previous != representative_tick:
            raise ValueError("Each scene has one representative")
        return self._insert(representative_tick, replace(frame, tokens=payload))

    def raw_frame(self, capture_tick, query_tick):
        """Check availability again at dispatch, after any selection-time lookup."""
        frame = self._frames.get(capture_tick)
        if frame is None or capture_tick > query_tick:
            return None
        if isinstance(frame.pixels, DiskFrame):
            self._backing_file.seek(frame.pixels.offset)
            payload = self._backing_file.read(frame.pixels.size)
            if len(payload) != frame.pixels.size:
                raise OSError("Incomplete raw frame read")
            return payload
        return frame.pixels

    def eligible(self, query_tick):
        scenes = {scene: (self._frames[tick].tokens, []) for scene, tick in self._representatives.items()
                  if tick <= query_tick}
        for tick, frame in self._frames.items():
            if tick > query_tick:
                break
            if frame.scene in scenes:
                scenes[frame.scene][1].append(tick)
        return {scene: (tokens, tuple(ticks)) for scene, (tokens, ticks) in scenes.items() if ticks}
