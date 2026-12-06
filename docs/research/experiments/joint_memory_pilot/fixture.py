from dataclasses import dataclass
import io
import random

from PIL import Image, ImageDraw, ImageStat

from .replay import Candidate, Reading


WIDTH, HEIGHT = 128, 84
STATIONS = 4
PERIOD = 24
LARGE = {
    "idle": (52, 52, 52),
    "open": (210, 156, 29),
    "check": (31, 157, 195),
}
SMALL = {
    "none": (112, 112, 112),
    "start": (42, 57, 232),
    "ready": (37, 222, 51),
    "fault": (233, 39, 38),
}


@dataclass(frozen=True)
class Scene:
    target: int
    outcome: str
    first_check: int
    decoys: tuple[int, ...]


def build_scenes(seed, cycles, distractors):
    rng = random.Random(seed)
    scenes = []
    for _ in range(cycles):
        target = rng.randrange(STATIONS)
        choices = [station for station in range(STATIONS) if station != target]
        scenes.append(Scene(target, rng.choice(("ready", "fault")), rng.choice((7, 8, 9)),
                            tuple(rng.sample(choices, distractors))))
    return scenes


def panel_state(scene, station, offset):
    if station == scene.target:
        if offset in (1, 2):
            return "open", "start", 70
        if offset in (scene.first_check, scene.first_check + 1):
            return "check", scene.outcome, 43
    if station in scene.decoys:
        if offset in (3, 4):
            return "open", "none", 177
        if 7 <= offset <= 12 and (offset + station) % 3 != 2:
            return "check", "none", 195
    return "idle", "none", 22


def render(scene, offset):
    frame = Image.new("RGB", (WIDTH * STATIONS, HEIGHT))
    drawing = ImageDraw.Draw(frame)
    for station in range(STATIONS):
        cue, glyph, brightness = panel_state(scene, station, offset)
        left = station * WIDTH
        drawing.rectangle((left, 0, left + WIDTH - 1, HEIGHT - 1), (38, 42, 47))
        drawing.rectangle((left + 1, 8, left + 24, 30), LARGE[cue])
        drawing.rectangle((left + 30, 5, left + WIDTH - 6, 62), (brightness,) * 3)
        for x in range(left + 32, left + WIDTH - 7, 7):
            stripe = min(250, brightness + (offset % 3) * 10)
            drawing.line((x, 5, x, 62), (stripe, stripe, stripe))
        drawing.rectangle((left + 109, 70, left + 115, 76), SMALL[glyph])
    return frame


def nearest(color, palette):
    return min(palette, key=lambda key: sum((a - b) ** 2 for a, b in zip(color, palette[key])))


def color_mean(image, box):
    return ImageStat.Stat(image.crop(box)).mean


def to_jpeg(image):
    out = io.BytesIO()
    image.save(out, format="JPEG", quality=83)
    return out.getvalue()


class Edge:
    def __init__(self):
        self.episodes = [0] * STATIONS
        self.last_cues = ["idle"] * STATIONS

    def __call__(self, frame, tick):
        candidates = []
        for station in range(STATIONS):
            left = station * WIDTH
            panel = frame.crop((left, 0, left + WIDTH, HEIGHT))
            # Coarse state and motion strength are visible at low resolution.
            small = panel.resize((16, 10), resample=Image.Resampling.BOX)
            cue = nearest(color_mean(small, (1, 1, 3, 3)), LARGE)
            if cue == "open" and self.last_cues[station] != "open":
                self.episodes[station] += 1
            changed = cue != self.last_cues[station]
            self.last_cues[station] = cue
            if cue != "idle":
                priority = color_mean(small, (4, 2, 14, 7))[0] / 255
                candidates.append(Candidate(
                    tick, str(station), self.episodes[station], cue, cue,
                    priority, changed, to_jpeg(panel),
                ))
        return candidates


def interpret(candidate):
    with Image.open(io.BytesIO(candidate.jpeg)) as image:
        glyph = nearest(color_mean(image, (110, 71, 115, 76)), SMALL)
    if glyph == "none":
        return Reading()
    if glyph == "start":
        return Reading(fact=glyph, needs="check")
    return Reading(fact=glyph, resolves="check")


def sequence(seed, cycles=5, distractors=3):
    scenes = build_scenes(seed, cycles, distractors)
    edge = Edge()
    samples = []
    episode_numbers = [0] * STATIONS
    truth = []
    for cycle, scene in enumerate(scenes):
        for station in (scene.target, *scene.decoys):
            episode_numbers[station] += 1
        truth.append((str(scene.target), episode_numbers[scene.target], scene.outcome))
        for offset in range(PERIOD):
            samples.append(edge(render(scene, offset), cycle * PERIOD + offset))
    return samples, truth
