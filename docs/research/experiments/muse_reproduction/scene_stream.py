from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np


SAMPLING_FPS = 8


@dataclass(frozen=True)
class FrameSample:
    tick: int
    rgb: np.ndarray


@dataclass(frozen=True)
class Scene:
    index: int
    start_tick: int
    end_tick: int
    representative: FrameSample


def sample_video(path: Path, fps=SAMPLING_FPS):
    """Sample at regular ticks using the most recent decoded video frame."""
    import av

    if fps <= 0:
        raise ValueError("Sampling rate must be positive")
    with av.open(str(path)) as source:
        if not source.streams.video:
            raise ValueError(f"Video stream absent in {path}")
        stream = source.streams.video[0]
        tick = 0
        previous_time = origin = previous_frame = None
        frame_interval = 1 / (stream.average_rate or Fraction(fps))
        for frame in source.decode(stream):
            if frame.pts is None or frame.time_base is None:
                time = previous_time + frame_interval if previous_time is not None else Fraction(0)
            else:
                absolute_time = frame.pts * frame.time_base
                if origin is None:
                    origin = absolute_time - (previous_time + frame_interval
                                              if previous_time is not None else 0)
                time = absolute_time - origin
            if previous_time is not None:
                if time < previous_time:
                    raise ValueError(f"Nonmonotonic video timestamps in {path}")
                if Fraction(tick, fps) < time:
                    rgb = previous_frame.to_ndarray(format='rgb24')
                    while Fraction(tick, fps) < time:
                        yield FrameSample(tick, rgb)
                        tick += 1
            previous_time = time
            previous_frame = frame
        if previous_time is None:
            raise ValueError(f"No video frames decoded from {path}")
        frame_duration = getattr(previous_frame, 'duration', 0)
        duration = (frame_duration * previous_frame.time_base
                    if frame_duration and previous_frame.time_base else frame_interval)
        rgb = previous_frame.to_ndarray(format='rgb24')
        while Fraction(tick, fps) < previous_time + duration:
            yield FrameSample(tick, rgb)
            tick += 1


def luminance_histogram(rgb):
    sampled = rgb[::4, ::4].astype(np.uint16)
    grey = (77 * sampled[:, :, 0] + 150 * sampled[:, :, 1] + 29 * sampled[:, :, 2]) >> 8
    histogram = np.bincount(grey.ravel(), minlength=256).astype(np.float64)
    histogram /= histogram.sum()
    return histogram - histogram.mean()


class OnlineScenes:
    """Finalize scenes from the running grayscale histogram and pixel centroid."""

    def __init__(self, *, min_ticks=16, max_ticks=80, threshold=0.2):
        if not 0 < min_ticks <= max_ticks or not -1 <= threshold <= 1:
            raise ValueError("Invalid scene length or histogram threshold")
        self.min_ticks = min_ticks
        self.max_ticks = max_ticks
        self.threshold = threshold
        self.index = 0
        self._frames = []
        self._histogram = None
        self._last_tick = -1

    def push(self, sample):
        if sample.tick <= self._last_tick:
            raise ValueError("Scene input must be chronological")
        self._last_tick = sample.tick
        histogram = luminance_histogram(sample.rgb)
        count = len(self._frames)
        closed = None
        if count:
            scale = np.linalg.norm(self._histogram) * np.linalg.norm(histogram)
            similarity = (self._histogram @ histogram) / scale if scale else 1.0
            if (sample.rgb.shape != self._frames[0].rgb.shape or count >= self.max_ticks
                    or (count >= self.min_ticks and similarity < self.threshold)):
                closed = self.finish()
        if self._histogram is None:
            self._histogram = histogram
        else:
            self._histogram += histogram
        self._frames.append(sample)
        return closed

    def finish(self):
        if not self._frames:
            return None
        center = np.zeros_like(self._frames[0].rgb, dtype=np.float32)
        for frame in self._frames:
            center += frame.rgb
        center /= len(self._frames)

        def distance(frame):
            difference = frame.rgb - center
            return np.vdot(difference, difference)

        scene = Scene(self.index, self._frames[0].tick, self._frames[-1].tick,
                      min(self._frames, key=distance))
        self.index += 1
        self._frames.clear()
        self._histogram = None
        return scene
