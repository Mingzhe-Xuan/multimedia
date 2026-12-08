from dataclasses import asdict, dataclass
import json
import re
from struct import Struct
from time import perf_counter
import zlib

import numpy as np

from .benchmarks import parse_choice
from .query_retrieval import retrieve_frames
from .query_selection import QUERY_FRAME_BUDGET, candidate_scenes, first_token_entropy
from .scene_stream import OnlineScenes, SAMPLING_FPS


FRAME_HEADER = Struct('<II')
CUE_PROMPT_VERSION = 2
ANSWER_ONLY_CUE = re.compile(
    r'^(?:(?:the\s+)?(?:correct\s+)?(?:answer|option|choice)\s*(?:is\s*|:\s*)?)?'
    r'[\[(]?[a-z][\])]?(?:(?:\s*[,/;|]\s*|\s+)[\[(]?[a-z][\])]?)*[.!]?$', re.I)


@dataclass(frozen=True)
class SystemSettings:
    min_scene_ticks: int = 16
    max_scene_ticks: int = 80
    scene_threshold: float = 0.2
    top_k: int = 5
    copies_per_scene: int = 4
    uplink_mbps: float = 8.0
    downlink_mbps: float = 8.0
    cue_count: int = 4
    seed: int = 0


@dataclass
class SceneMemory:
    id: int
    tick: int
    visual: object
    feature: np.ndarray
    encoded_at: float
    arrived_at: float
    upload_bytes: int


def _pack_rgb(rgb):
    return FRAME_HEADER.pack(*rgb.shape[:2]) + rgb.tobytes()


def _unpack_rgb(frame):
    height, width = FRAME_HEADER.unpack_from(frame)
    return np.frombuffer(frame, dtype=np.uint8, offset=FRAME_HEADER.size).reshape(height, width, 3)


def parse_cues(output, fallback, limit):
    match = re.search(r'\[[\s\S]*\]', output)
    if match:
        try:
            cues = json.loads(match[0])
        except json.JSONDecodeError:
            cues = []
    else:
        cues = []
    phrases = []
    for cue in cues:
        if isinstance(cue, str):
            phrase = re.sub(r'^\s*(?:[-*]|\d+[.)])\s*', '', cue).strip().strip('"')
            if phrase and not ANSWER_ONLY_CUE.fullmatch(phrase) and phrase not in phrases:
                phrases.append(phrase)
    return phrases[:limit] or ([fallback] if fallback is not None else [])


class Muse:
    """Causal device capture, cloud-memory synchronization, and query retrieval."""

    def __init__(self, model, cache, settings, router=None):
        self.model = model
        self.cache = cache
        self.settings = settings
        self.router = router
        self.scenes = OnlineScenes(min_ticks=settings.min_scene_ticks,
                                   max_ticks=settings.max_scene_ticks, threshold=settings.scene_threshold)
        self.memory = []
        self.last_tick = -1
        self.uplink_byte_rate = settings.uplink_mbps * 1e6 / 8
        self.downlink_byte_rate = settings.downlink_mbps * 1e6 / 8
        if self.uplink_byte_rate <= 0 or self.downlink_byte_rate <= 0:
            raise ValueError('Link rates must be positive')
        self.encoding_ready = self.uplink_ready = 0.0

    def _synchronize(self, scene, time):
        started = perf_counter()
        tokens = self.model.encode(scene.representative.rgb)
        uploaded = self.model.compress(tokens)
        self.cache.attach_visual_tokens(scene.representative.tick, self.model.token_payload(tokens))
        compressed = self.model.token_payload(uploaded)
        feature = self.model.pool_payload(compressed)
        self.encoding_ready = max(time, self.encoding_ready) + perf_counter() - started
        self.uplink_ready = max(self.encoding_ready, self.uplink_ready) + len(compressed) / self.uplink_byte_rate
        self.memory.append(SceneMemory(scene.index, scene.representative.tick, uploaded, feature,
                                       self.encoding_ready, self.uplink_ready, len(compressed)))

    def ingest(self, frame):
        scene = self.scenes.push(frame)
        self.last_tick = frame.tick
        self.cache.capture(frame.tick, self.scenes.index, _pack_rgb(frame.rgb))
        if scene is not None:
            self._synchronize(scene, frame.tick / SAMPLING_FPS)

    def finish(self):
        scene = self.scenes.finish()
        if scene is not None:
            self._synchronize(scene, (self.last_tick + 1) / SAMPLING_FPS)

    def answer(self, question, *, force_retrieval=False):
        time = self.uplink_ready if question.query_seconds is None else question.query_seconds
        tick = self.last_tick if question.query_seconds is None else int(time * SAMPLING_FPS)
        received = [scene for scene in self.memory if scene.arrived_at <= time]
        memory_tokens = [scene.visual for scene in received]
        started = perf_counter()
        initial = self.model.generate(question.prompt, memory_tokens, max_new_tokens=8)
        entropy = first_token_entropy(initial.first_logits)
        routed = force_retrieval or (self.router is not None and self.router.needs_evidence(entropy))
        base = parse_choice(initial.text, len(question.options))
        detail = {
            'cue_prompt_version': CUE_PROMPT_VERSION,
            'initial_text': initial.text,
            'initial_choice': base,
            'entropy': entropy,
            'retrieved': routed,
            'memory_scenes': len(received),
            'base_sync_bytes': sum(scene.upload_bytes for scene in received),
            'settings': asdict(self.settings),
        }
        if not routed:
            return {**detail, 'prediction': base, 'answer_text': initial.text,
                    'query_wall_seconds': perf_counter() - started,
                    'query_latency_seconds': perf_counter() - started}

        query_vector = self.model.embed(question.text)
        cue_started = perf_counter()
        # Keep evidence generation separate from the choice decoder's answer-format instruction.
        cue_prompt = (
            'Question and answer choices:\n' + question.question_with_options + '\n\n'
            'The visual memory is a compressed overview of the video. Your task is to request the '
            'visual evidence needed to resolve this question. Identify specific objects, actions, '
            'attributes, on-screen text, or relations that are missing or unclear in the memory. '
            f'Return a JSON array of up to {self.settings.cue_count} visually searchable phrases, '
            'each at most eight words. Each phrase must describe visual evidence. '
            'Do not select an answer option. Return only the JSON array.'
        )
        cue_output = self.model.generate(cue_prompt, memory_tokens, max_new_tokens=96)
        generated_cues = parse_cues(cue_output.text, None, self.settings.cue_count)
        cue_fallback = not generated_cues
        cues = generated_cues or [question.text]
        cue_vectors = [self.model.embed(cue) for cue in cues]
        scene_vectors = {scene.id: scene.feature for scene in received}
        candidates = candidate_scenes(scene_vectors, cue_vectors, self.settings.top_k)
        cue_seconds = perf_counter() - cue_started
        cue_bytes = sum(vector.nbytes for vector in cue_vectors) + 4 * len(candidates)
        question_bytes = len(question.text.encode('utf-8'))
        cue_at = cue_seconds + cue_bytes / self.downlink_byte_rate
        queued_uplink = max(0.0, self.uplink_ready - time)
        ready_scenes = {scene.id for scene in self.memory if scene.encoded_at <= time}
        uploads = []
        retrieval = retrieve_frames(
            self.cache, tick, query_vector, scene_vectors, lambda: cue_vectors,
            lambda tick, payload: uploads.append((tick, payload)), self.model.pool_payload,
            warmup_slots=QUERY_FRAME_BUDGET, top_k=self.settings.top_k,
            copies_per_scene=self.settings.copies_per_scene,
            seed=self.settings.seed ^ zlib.crc32(question.id.encode('utf-8')),
            warmup_payload_budget=max(0, cue_at - queued_uplink) * self.uplink_byte_rate,
            ready_scenes=ready_scenes,
        )
        warmup = set(retrieval.warmup_ticks)
        warmup_seconds = sum(len(payload) for tick, payload in uploads if tick in warmup) / self.uplink_byte_rate
        extra_seconds = retrieval.uploaded_payload_bytes / self.uplink_byte_rate - warmup_seconds
        delivered = [(scene.tick, scene.visual) for scene in received]
        delivered.extend((tick, self.model.encode(_unpack_rgb(payload))) for tick, payload in uploads)
        delivered.sort(key=lambda record: record[0])
        final = (self.model.generate(question.prompt, [tokens for _, tokens in delivered], max_new_tokens=8)
                 if uploads else initial)
        wall = perf_counter() - started
        latency = (wall - cue_seconds + question_bytes / self.downlink_byte_rate
                   + max(cue_at, queued_uplink + warmup_seconds if uploads else 0.0) + extra_seconds)
        return {**detail, 'prediction': parse_choice(final.text, len(question.options)),
                'answer_text': final.text, 'cues': cues,
                'cue_output_text': cue_output.text, 'cue_fallback': cue_fallback,
                'candidate_scenes': sorted(retrieval.candidate_scenes),
                'unavailable_scenes': sorted(retrieval.unavailable_scenes),
                'warmup_ticks': list(retrieval.warmup_ticks), 'cue_ticks': list(retrieval.cue_ticks),
                'query_upload_bytes': retrieval.uploaded_payload_bytes,
                'query_downlink_bytes': question_bytes + cue_bytes,
                'query_wall_seconds': wall, 'query_latency_seconds': latency}
