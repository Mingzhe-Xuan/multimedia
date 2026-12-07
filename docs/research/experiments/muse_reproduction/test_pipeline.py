from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from types import SimpleNamespace
import unittest

import av
import numpy as np

from .aggregate import aggregate
from .benchmarks import Question, load_questions, parse_choice
from .frame_cache import DeviceFrameCache
from .run import run_video, summarize, write_json
from .scene_stream import FrameSample, OnlineScenes, sample_video
from .system import Muse, SystemSettings


def make_video(path):
    with av.open(str(path), 'w') as container:
        stream = container.add_stream('mpeg4', rate=4)
        stream.width = stream.height = 16
        stream.pix_fmt = 'yuv420p'
        for level in [16] * 12 + [224] * 12:
            frame = av.VideoFrame.from_ndarray(np.full((16, 16, 3), level, dtype=np.uint8), format='rgb24')
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


@dataclass(frozen=True)
class FakeTokens:
    values: np.ndarray


class FakeBackbone:
    def __init__(self):
        self.generation_contexts = []

    def encode(self, rgb):
        return FakeTokens(np.array([1., 0.] if rgb.mean() < 100 else [0., 1.]))

    def compress(self, tokens):
        return tokens

    def token_payload(self, tokens):
        return tokens.values.tobytes()

    def pool_payload(self, payload):
        return np.frombuffer(payload, dtype=np.float64)

    def embed(self, _):
        return np.array([1., 0.])

    def generate(self, text, images, *, max_new_tokens):
        if 'Return a JSON array' in text:
            self.generation_contexts.append(('cue', len(images)))
            return SimpleNamespace(text='["dark board"]', first_logits=np.array([0., 1.]))
        self.generation_contexts.append(('answer', len(images)))
        return SimpleNamespace(text='B' if len(images) > 3 else 'A', first_logits=np.array([0., 1.]))


class PipelineTests(unittest.TestCase):
    def test_centroid_and_online_transition(self):
        segmenter = OnlineScenes(min_ticks=3, max_ticks=6)
        for tick, brightness in enumerate((0, 10, 30)):
            self.assertIsNone(segmenter.push(FrameSample(tick, np.full((8, 8, 3), brightness, np.uint8))))
        closed = segmenter.push(FrameSample(3, np.full((8, 8, 3), 255, np.uint8)))
        self.assertEqual((closed.start_tick, closed.end_tick, closed.representative.tick), (0, 2, 1))
        self.assertEqual(segmenter.finish().start_tick, 3)
        self.assertIsNone(segmenter.finish())

    def test_disk_spool_and_online_query_then_offline_query(self):
        with TemporaryDirectory() as directory, TemporaryFile() as backing:
            video = Path(directory) / 'clip.mp4'
            make_video(video)
            frames = list(sample_video(video))
            self.assertEqual([frame.tick for frame in frames], list(range(48)))
            self.assertLess(frames[23].rgb.mean(), 100)
            self.assertGreater(frames[24].rgb.mean(), 100)
            qa = ('Which board appears?', ('White', 'Dark'), 'B')
            questions = [Question('early', video, .25, 'test', 'test', *qa),
                         Question('after', video, None, 'test', 'test', *qa)]
            model = FakeBackbone()
            system = Muse(model, DeviceFrameCache(backing_file=backing), SystemSettings(max_scene_ticks=24))
            early, after = run_video(system, video, questions, calibrating=True)
            self.assertEqual(early['memory_scenes'], 0)
            self.assertEqual(early['query_upload_bytes'], 0)
            self.assertEqual(after['memory_scenes'], 2)
            self.assertEqual(after['prediction'], 'B')
            self.assertGreater(after['query_upload_bytes'], 0)
            self.assertGreaterEqual(after['query_latency_seconds'], after['query_wall_seconds'])
            self.assertEqual(summarize([early, after])['overall']['questions'], 2)
            self.assertEqual(model.generation_contexts[0:3], [('answer', 0), ('cue', 0), ('answer', 2)])

    def test_three_public_annotation_shapes(self):
        video = './videos/clip.mp4'
        questions = {
            'streamingbench': [{'video_path': video, 'questions': [
                {'time_stamp': '00:01:03.5', 'question': 'Q?', 'options': ['A. One', 'B. Two'],
                 'answer': 'A', 'task_type': 'Counting'}]}],
            'video-mme': [{'videoID': 'clip', 'question_id': '007-1', 'duration': 'short',
                          'question': 'Q?', 'options': ['A. One', 'B. Two'], 'answer': 'A', 'task_type': 'Count'}],
            'longvideobench': [{'id': '007', 'video_path': 'clip.mp4', 'candidates': ['One', 'Two'],
                               'question': 'Q?', 'correct_choice': 0, 'question_category': 'Count'}],
        }
        with TemporaryDirectory() as directory:
            base = Path(directory)
            annotation = base / 'annotations.json'
            for benchmark, contents in questions.items():
                annotation.write_text(json.dumps(contents), encoding='utf-8')
                question, = load_questions(benchmark, annotation, base)
                self.assertEqual(question.video, base / 'clip.mp4')
                self.assertEqual(question.answer, 'A')
                self.assertEqual(question.query_seconds, 63.5 if benchmark == 'streamingbench' else None)
                self.assertIn('\nA. One\nB. Two\n', question.prompt)
        self.assertEqual(parse_choice('The correct answer is B.', 2), 'B')
        self.assertIsNone(parse_choice('C.', 2))

    def test_primary_aggregation_requires_every_shard_and_question(self):
        with TemporaryDirectory() as directory:
            result = Path(directory)
            for index in range(2):
                shard = result / f'shard-{index}'
                shard.mkdir()
                write_json(shard / 'manifest.json', {
                    'mode': 'eval', 'model': 'qwen2-vl', 'model_weights': 'model',
                    'benchmark': 'streamingbench', 'split': None, 'annotations_sha256': 'test',
                    'model_max_pixels': 4096, 'shard_count': 2, 'shard': index,
                    'video_limit': None, 'question_ids': [str(index)],
                })
            row = {'question_id': '0', 'split': 'real-time', 'task': 'Count', 'correct': True,
                   'prediction': 'A', 'query_latency_seconds': 1, 'query_wall_seconds': .5}
            write_json(result / 'shard-0' / 'video-00001.json', [row])
            with self.assertRaisesRegex(ValueError, '1 evaluation questions missing'):
                aggregate([result])
            write_json(result / 'shard-1' / 'video-00001.json',
                       [{**row, 'question_id': '1', 'correct': False, 'query_latency_seconds': 3}])
            overall = aggregate([result])['results']['overall']
            self.assertEqual(overall['questions'], 2)
            self.assertEqual(overall['accuracy_percent'], 50)
            self.assertEqual(overall['latency_seconds'], 2)


if __name__ == '__main__':
    unittest.main()
