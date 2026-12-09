from random import Random
import zlib

from ..query_retrieval import retrieve_frames
from ..query_selection import QUERY_FRAME_BUDGET


CASES = ('fifo', 'trace_drop', 'rescue', 'resident_fill')


def replay(cache, muse, question, reference, query_vector, cue_vectors, warmup_bytes):
    uploads = []
    trace = retrieve_frames(
        cache, muse.last_tick, query_vector,
        {scene.id: scene.feature for scene in muse.memory}, lambda: cue_vectors,
        lambda tick, payload: uploads.append((tick, payload)), muse.model.pool_payload,
        warmup_slots=QUERY_FRAME_BUDGET, top_k=muse.settings.top_k,
        copies_per_scene=muse.settings.copies_per_scene,
        seed=muse.settings.seed ^ zlib.crc32(question.id.encode('utf-8')),
        warmup_payload_budget=warmup_bytes,
        ready_scenes={scene.id for scene in muse.memory},
    )
    return trace, uploads


def plan_cases(reference_ticks, natural_ticks, resident_ticks, *, seed):
    reference = tuple(reference_ticks)
    natural = tuple(natural_ticks)
    resident = set(resident_ticks)
    if (len(reference) > QUERY_FRAME_BUDGET or len(natural) > QUERY_FRAME_BUDGET
            or len(set(reference)) != len(reference) or len(set(natural)) != len(natural)
            or not set(natural) <= resident):
        raise ValueError('Invalid reference or natural FIFO selection')
    expired = [tick for tick in reference if tick not in resident]
    rescue = list(dict.fromkeys([*expired, *natural]))[:QUERY_FRAME_BUDGET]
    spare = sorted(resident - set(natural))
    fill = list(natural) + Random(seed).sample(spare, min(len(spare), len(rescue) - len(natural)))
    return {
        'fifo': natural,
        'trace_drop': tuple(tick for tick in reference if tick in resident),
        'rescue': tuple(rescue),
        'resident_fill': tuple(fill),
    }, tuple(expired)


def canonical_context(ticks):
    if len(ticks) != len(set(ticks)) or len(ticks) > QUERY_FRAME_BUDGET:
        raise ValueError('Evidence must be unique and fit the shared frame budget')
    return tuple(sorted(ticks))
