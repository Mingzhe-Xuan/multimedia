from pathlib import Path
from tempfile import TemporaryFile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from ..benchmarks import Question
from ..frame_cache import DeviceFrameCache
from ..scene_stream import FrameSample
from ..system import Muse, SystemSettings
from ..test_pipeline import FakeBackbone
from .cache import BoundedCache, PairedCache
from .intervention import plan_cases, canonical_context, replay
from .report import paired
from .run import evaluate_video


class GateTests(unittest.TestCase):
    def test_fifo_counts_tokens_and_distinguishes_index_loss(self):
        cache = BoundedCache(50)
        cache.capture(0, 0, b'x' * 10)
        cache.attach_visual_tokens(0, b't' * 8)
        cache.capture(1, 0, b'x' * 10)
        cache.capture(2, 1, b'x' * 10)
        cache.attach_visual_tokens(2, b't' * 8)
        cache.capture(3, 1, b'x' * 10)
        self.assertIsNone(cache.raw_frame(0, 3))
        self.assertIsNotNone(cache.raw_frame(1, 3))
        self.assertNotIn(0, cache.eligible(3))
        self.assertFalse(cache.attach_visual_tokens(0, b't' * 8))
        snapshot = cache.snapshot(3)
        self.assertEqual(snapshot['resident_bytes'], 38)
        self.assertEqual(snapshot['original_token_bytes'], 8)
        self.assertLessEqual(snapshot['peak_bytes'], 50)

    def test_paired_oracle_does_not_make_fifo_history_available(self):
        with TemporaryFile() as backing:
            cache = PairedCache(backing, [12])
            cache.capture(0, 0, b'a' * 10)
            cache.capture(1, 1, b'b' * 10)
            self.assertEqual(cache.ample.raw_frame(0, 1), b'a' * 10)
            self.assertIsNone(cache.bounded[12].raw_frame(0, 1))

    def test_rescue_and_fill_share_budget_and_do_not_use_answers(self):
        plans, expired = plan_cases(range(16), range(20, 36), range(20, 50), seed=0)
        self.assertEqual(expired, tuple(range(16)))
        self.assertEqual(set(plans['rescue']), set(range(16)))
        self.assertEqual(len(plans['resident_fill']), 16)
        self.assertTrue(set(plans['resident_fill']) <= set(range(20, 50)))
        self.assertEqual(plans['trace_drop'], ())
        with self.assertRaises(ValueError):
            plan_cases([0], [0], [1], seed=0)
        with self.assertRaises(ValueError):
            canonical_context([1, 1])

    def test_restore_only_expired_reference_and_keep_surviving_natural(self):
        plans, expired = plan_cases([0, 2], [3], [2, 3, 4], seed=0)
        self.assertEqual(expired, (0,))
        self.assertEqual(plans['rescue'], (0, 3))
        self.assertEqual(plans['trace_drop'], (2,))
        self.assertEqual(len(plans['resident_fill']), len(plans['rescue']))

    def test_warmup_byte_cutoff_preserves_original_rng_draws(self):
        cache = DeviceFrameCache()
        model = FakeBackbone()
        for scene in range(6):
            for offset in range(5):
                cache.capture(scene * 5 + offset, scene, b'x' * 10)
            cache.attach_visual_tokens(scene * 5, model.encode(np.zeros((1, 1, 3))).values.tobytes())
        settings = SystemSettings()
        muse = SimpleNamespace(last_tick=29, model=model, settings=settings,
                               memory=[SimpleNamespace(id=i, feature=np.array([1., 0.])) for i in range(6)])
        question = SimpleNamespace(id='rng')
        first, _ = replay(cache, muse, question, {}, np.array([1., 0.]), [np.array([1., 0.])], 1)
        same, _ = replay(cache, muse, question, {}, np.array([1., 0.]), [np.array([1., 0.])], 10)
        self.assertEqual(first, same)
        self.assertEqual(len(first.warmup_ticks), 1)

    def test_end_to_end_deletion_changes_reader_and_restore_is_positive_control(self):
        frames = [FrameSample(i, np.full((8, 8, 3), 16 if i < 24 else 224, np.uint8)) for i in range(48)]
        question = Question('q', Path('video'), None, 'short', 'test', 'Which board?', ('White', 'Dark'), 'B')
        model = FakeBackbone()
        with TemporaryFile() as store:
            original = Muse(model, DeviceFrameCache(backing_file=store), SystemSettings())
            for frame in frames:
                original.ingest(frame)
            original.finish()
            reference = original.answer(question, force_retrieval=True)
        self.assertTrue(reference['prediction'] == 'B')
        with patch('docs.research.experiments.muse_reproduction.capacity_gate.run.sample_video',
                   side_effect=lambda _: (frame for frame in frames)):
            row, = evaluate_video(FakeBackbone(), Path('video'), [question], {'q': reference}, [1, 2**20], None)
        group = row['capacities']['1']
        self.assertTrue(row['reference']['correct'])
        self.assertFalse(group['conditions']['fifo']['correct'])
        self.assertFalse(group['conditions']['trace_drop']['correct'])
        self.assertTrue(group['conditions']['rescue']['correct'])
        self.assertEqual(group['cache']['resident_bytes'], 0)
        self.assertTrue(group['rescue_equals_reference'])
        self.assertFalse(group['matched_fill'])
        for condition in row['capacities'][str(2**20)]['conditions'].values():
            self.assertEqual(condition, row['reference'])

    def test_paired_statistics_include_harms_and_cluster_by_video(self):
        rows = [{'video': 'a', 'left': True, 'right': False},
                {'video': 'b', 'left': False, 'right': True},
                {'video': 'b', 'left': False, 'right': True}]
        result = paired(rows, lambda r: r['left'], lambda r: r['right'])
        self.assertAlmostEqual(result['delta_pp'], 100 / 3)
        self.assertEqual(result['wrong_to_correct'], 2)
        self.assertEqual(result['correct_to_wrong'], 1)


if __name__ == '__main__':
    unittest.main()
