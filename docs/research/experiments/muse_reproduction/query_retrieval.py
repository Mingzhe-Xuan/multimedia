from dataclasses import dataclass
from random import Random

from .query_selection import (
    QUERY_FRAME_BUDGET,
    candidate_scenes,
    cue_frames,
    warmup_frames,
)


@dataclass(frozen=True)
class RetrievalTrace:
    warmup_ticks: tuple[int, ...]
    candidate_scenes: frozenset[int]
    unavailable_scenes: frozenset[int]
    cue_ticks: tuple[int, ...]
    uploaded_payload_bytes: int


def retrieve_frames(
    cache, query_tick, query_embedding, cloud_scene_embeddings, receive_cues, upload,
    mean_pool, *, warmup_slots, top_k, copies_per_scene, seed=0,
    warmup_payload_budget=None, ready_scenes=None,
):
    """Run once after a positive route, with the device holding the only frame store.

    The caller supplies the number of upload slots before cues arrive. receive_cues
    obtains the cloud-generated cues and may advance the streaming device cache.
    upload is called only with a live pre-query frame. It consumes the payload
    synchronously, while the returned trace contains no visual data.
    """
    if not 0 <= warmup_slots <= QUERY_FRAME_BUDGET or top_k < 1 or copies_per_scene < 1:
        raise ValueError("Invalid warm-up slots, scene count or DPP expansion")
    random = Random(seed)
    warmup, cue_ticks, warmup_embeddings = [], [], {}
    uploaded_payload_bytes = 0
    if warmup_slots:
        before_cues = {scene: (mean_pool(tokens), ticks)
                       for scene, (tokens, ticks) in cache.eligible(query_tick).items()
                       if ready_scenes is None or scene in ready_scenes}
        for scene, tick in warmup_frames(before_cues, query_embedding, warmup_slots, random):
            if warmup_payload_budget is not None and uploaded_payload_bytes >= warmup_payload_budget:
                break
            pixels = cache.raw_frame(tick, query_tick)
            if pixels is not None:
                upload(tick, pixels)
                uploaded_payload_bytes += len(pixels)
                warmup.append((scene, tick))
                warmup_embeddings[scene] = before_cues[scene][0]

    candidates, unavailable = set(), set()
    if len(warmup) < QUERY_FRAME_BUDGET:
        cues = receive_cues()
        candidates = candidate_scenes(cloud_scene_embeddings, cues, top_k)
        available = {scene: (mean_pool(tokens), ticks)
                     for scene, (tokens, ticks) in cache.eligible(query_tick).items()
                     if (scene in candidates or scene in warmup_embeddings)
                     and (ready_scenes is None or scene in ready_scenes)}
        unavailable = candidates - available.keys()
        # Already uploaded frames can still seed the kernel after they expire.
        for scene, embedding in warmup_embeddings.items():
            available.setdefault(scene, (embedding, ()))
        selected = cue_frames(available, cues, candidates, warmup,
                              QUERY_FRAME_BUDGET, copies_per_scene, random)
        for _, tick in selected[len(warmup):]:
            pixels = cache.raw_frame(tick, query_tick)
            if pixels is not None:
                upload(tick, pixels)
                uploaded_payload_bytes += len(pixels)
                cue_ticks.append(tick)

    return RetrievalTrace(tuple(tick for _, tick in warmup), frozenset(candidates),
                          frozenset(unavailable), tuple(cue_ticks), uploaded_payload_bytes)
