from ..frame_cache import DeviceFrameCache


class BoundedCache(DeviceFrameCache):
    def snapshot(self, query_tick):
        ticks = [tick for tick in self._frames if tick <= query_tick]
        return {
            'resident_bytes': self.resident_bytes, 'peak_bytes': self.peak_bytes,
            'capacity_bytes': self.capacity_bytes, 'evicted_frames': self.evicted_frames,
            'raw_frames': len(ticks), 'oldest_tick': min(ticks) if ticks else None,
            'newest_tick': max(ticks) if ticks else None,
            'eligible_scenes': len(self.eligible(query_tick)),
            'resident_ticks': ticks,
            'original_token_bytes': sum(frame.resident_bytes - len(frame.pixels)
                                        for frame in self._frames.values()),
        }

    def resident_ticks(self, query_tick):
        return tuple(tick for tick in self._frames if tick <= query_tick)


class PairedCache:
    """Ample is an isolated diagnostic store; FIFO retrieval uses bounded alone."""

    def __init__(self, backing, capacities):
        self.ample = DeviceFrameCache(backing_file=backing)
        self.bounded = {capacity: BoundedCache(capacity) for capacity in capacities}

    def capture(self, *args):
        result = self.ample.capture(*args)
        for cache in self.bounded.values():
            cache.capture(*args)
        return result

    def attach_visual_tokens(self, *args):
        result = self.ample.attach_visual_tokens(*args)
        for cache in self.bounded.values():
            cache.attach_visual_tokens(*args)
        return result

