import math
from random import Random
import unittest

import numpy as np

from .frame_cache import DeviceFrameCache
from .query_retrieval import retrieve_frames
from .query_selection import EntropyRouter, cue_frames, first_token_entropy


def pool_fixture(tokens):
    return np.frombuffer(tokens, dtype=np.uint8).astype(float)


class DeviceFrameCacheTests(unittest.TestCase):
    def test_raw_and_token_payloads_share_one_limit(self):
        cache = DeviceFrameCache(10)
        cache.capture(0, 0, b'aaaa')
        self.assertTrue(cache.attach_visual_tokens(0, b't0'))
        cache.capture(1, 0, b'bbbb')
        self.assertEqual(cache.resident_bytes, 10)
        cache.capture(2, 1, b'cccc')
        self.assertEqual(cache.resident_bytes, 8)
        self.assertEqual(cache.peak_bytes, 10)
        self.assertIsNone(cache.raw_frame(0, 2))
        self.assertEqual(cache.raw_frame(1, 2), b'bbbb')
        self.assertFalse(cache.attach_visual_tokens(0, b't0'))
        self.assertEqual(cache.eligible(2), {})

    def test_encoding_growth_can_expire_its_own_representative(self):
        cache = DeviceFrameCache(8)
        cache.capture(0, 0, b'aaaa')
        cache.capture(1, 1, b'bbbb')
        self.assertFalse(cache.attach_visual_tokens(0, b'tttt'))
        self.assertEqual(cache.resident_bytes, 4)
        self.assertEqual(cache.evicted_frames, 1)
        self.assertIsNone(cache.raw_frame(0, 1))

    def test_future_capture_is_never_exposed(self):
        cache = DeviceFrameCache()
        for tick in range(3):
            cache.capture(tick, tick, b'frame')
            cache.attach_visual_tokens(tick, b'tokens')
        self.assertEqual(set(cache.eligible(1)), {0, 1})
        self.assertIsNone(cache.raw_frame(2, 1))


class QuerySelectionTests(unittest.TestCase):
    def test_entropy_and_answer_change_router(self):
        self.assertAlmostEqual(first_token_entropy([0, 0, -np.inf]), math.log(2))
        self.assertEqual(first_token_entropy([5000, -5000]), 0)
        router = EntropyRouter([.09, .1, .11, .38, .4, .42, .67, .69, .71],
                               [False, False, False, False, False, False, True, True, True])
        self.assertFalse(router.needs_evidence(.1))
        self.assertTrue(router.needs_evidence(.69))

    def test_dpp_continuation_matches_direct_determinants(self):
        features = np.asarray([[1, 0], [3 / 5, 4 / 5], [4 / 5, -3 / 5]])
        available = {i: (feature, (i,)) for i, feature in enumerate(features)}
        cue = [1, 0]
        quality = features @ cue
        kernel = (features @ features.T) * np.outer(quality, quality)
        expected = max((1, 2), key=lambda i: np.linalg.det(kernel[np.ix_([0, i], [0, i])]))
        self.assertEqual(cue_frames(available, [cue], {1, 2}, [(0, 0)], 2, 1, Random(0)),
                         [(0, 0), (expected, expected)])

    def test_dpp_can_select_multiple_distinct_frames_from_one_scene(self):
        selected = cue_frames({0: ([1, 0], (0, 1, 2))}, [[1, 0]], {0}, [(0, 1)],
                              16, 4, Random(0))
        self.assertEqual(selected[0], (0, 1))
        self.assertEqual(len(selected), 3)
        self.assertEqual(set(selected), {(0, 0), (0, 1), (0, 2)})


class QueryRetrievalTests(unittest.TestCase):
    def test_same_cloud_request_under_three_capacities(self):
        def replay(capacity):
            cache = DeviceFrameCache(capacity)
            cloud = {0: [1, 0], 1: [0, 1], 2: [1, 0]}
            for tick, vector in cloud.items():
                cache.capture(tick, tick, b'frame')
                cache.attach_visual_tokens(tick, bytes(vector))
            uploads = []
            trace = retrieve_frames(cache, 1, [0, 1], {0: cloud[0], 1: cloud[1]},
                                    lambda: [[1, 0]], lambda tick, _: uploads.append(tick),
                                    pool_fixture, warmup_slots=1, top_k=1, copies_per_scene=1)
            return trace, uploads

        ample, ample_uploads = replay(None)
        self.assertEqual(replay(21), (ample, ample_uploads))
        bounded, bounded_uploads = replay(14)
        self.assertEqual(ample.candidate_scenes, bounded.candidate_scenes)
        self.assertEqual(ample_uploads, [1, 0])
        self.assertEqual(bounded_uploads, [1])
        self.assertEqual(bounded.unavailable_scenes, {0})
        self.assertEqual(bounded.uploaded_payload_bytes, 5)

    def test_dispatch_checks_eviction_during_cue_generation(self):
        cache = DeviceFrameCache(14)
        cache.capture(0, 0, b'frame')
        cache.attach_visual_tokens(0, b'\x01\x00')
        cache.capture(1, 1, b'frame')
        cache.attach_visual_tokens(1, b'\x00\x01')
        uploads = []

        def receive_cues():
            cache.capture(2, 2, b'frame')
            cache.attach_visual_tokens(2, b'\x01\x00')
            return [[1, 0]]

        trace = retrieve_frames(cache, 1, [1, 0], {0: [1, 0], 1: [0, 1]}, receive_cues,
                                lambda tick, _: uploads.append(tick), pool_fixture,
                                warmup_slots=1, top_k=1, copies_per_scene=2)
        self.assertEqual(uploads, [0])
        self.assertEqual(trace.warmup_ticks, (0,))
        self.assertEqual(trace.cue_ticks, ())
        self.assertEqual(trace.unavailable_scenes, {0})

    def test_warmup_and_dpp_share_the_frame_budget(self):
        cache = DeviceFrameCache()
        cloud = {}
        for tick in range(20):
            vector = np.eye(20, dtype=np.uint8)[tick]
            cache.capture(tick, tick, b'frame')
            cache.attach_visual_tokens(tick, vector.tobytes())
            cloud[tick] = vector
        uploads = []
        trace = retrieve_frames(cache, 19, cloud[0], cloud, lambda: [np.ones(20)],
                                lambda tick, _: uploads.append(tick), pool_fixture,
                                warmup_slots=1, top_k=20, copies_per_scene=1)
        self.assertEqual(len(uploads), 16)
        self.assertEqual(len(set(uploads)), 16)
        self.assertEqual(len(trace.warmup_ticks), 1)
        self.assertEqual(len(trace.cue_ticks), 15)
        self.assertEqual(trace.uploaded_payload_bytes, 80)


if __name__ == '__main__':
    unittest.main()
