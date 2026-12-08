from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import av
import numpy as np

from .aggregate import aggregate
from .benchmarks import Question, load_questions, parse_choice
from .frame_cache import DeviceFrameCache
from .run import _router, read_json, run_video, summarize, write_json
from .scene_stream import FrameSample, OnlineScenes, sample_video
from .system import Muse, SystemSettings, parse_cues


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


class PromptSensitiveBackbone(FakeBackbone):
    def __init__(self, *, answer_only=False):
        super().__init__()
        self.cue_prompts = []
        self.answer_only = answer_only

    def generate(self, text, images, *, max_new_tokens):
        if max_new_tokens == 96:
            self.cue_prompts.append(text)
            self.generation_contexts.append(('cue', len(images)))
            conflict = 'Answer with the single letter of the correct option.' in text
            output = 'D' if self.answer_only or conflict else '["dark board"]'
            return SimpleNamespace(text=output, first_logits=np.array([0., 1.]))
        return super().generate(text, images, max_new_tokens=max_new_tokens)


class PipelineTests(unittest.TestCase):
    def test_evidence_prompt_does_not_ask_for_an_answer_letter(self):
        with TemporaryDirectory() as directory, TemporaryFile() as backing:
            video = Path(directory) / 'clip.mp4'
            make_video(video)
            question = Question('cue', video, None, 'test', 'test', 'Which board appears?',
                                ('White', 'Dark'), 'B')
            model = PromptSensitiveBackbone()
            system = Muse(model, DeviceFrameCache(backing_file=backing), SystemSettings(max_scene_ticks=24))
            row, = run_video(system, video, [question], calibrating=True)
            self.assertEqual(row['cues'], ['dark board'])
            self.assertNotIn('Answer with the single letter', model.cue_prompts[0])
            self.assertIn(question.text, model.cue_prompts[0])
            self.assertIn('B. Dark', model.cue_prompts[0])
            self.assertEqual(row['cue_output_text'], '["dark board"]')
            self.assertFalse(row['cue_fallback'])
            self.assertEqual(row['cue_prompt_version'], 2)

    def test_answer_labels_are_not_visual_evidence_cues(self):
        for output in ('D', '["D"]', '["b", "c", "d"]', '["Answer: B"]', '["b/c/d"]'):
            with self.subTest(output=output):
                self.assertEqual(parse_cues(output, 'Which board appears?', 4), ['Which board appears?'])
        self.assertEqual(parse_cues('["letter A on the sign", "dark board", "D"]', 'fallback', 4),
                         ['letter A on the sign', 'dark board'])

    def test_invalid_cue_records_explicit_query_fallback(self):
        with TemporaryDirectory() as directory, TemporaryFile() as backing:
            video = Path(directory) / 'clip.mp4'
            make_video(video)
            question = Question('cue', video, None, 'test', 'test', 'Which board appears?',
                                ('White', 'Dark'), 'B')
            system = Muse(PromptSensitiveBackbone(answer_only=True), DeviceFrameCache(backing_file=backing),
                          SystemSettings(max_scene_ticks=24))
            row, = run_video(system, video, [question], calibrating=True)
            self.assertEqual(row['cues'], [question.text])
            self.assertEqual(row['cue_output_text'], 'D')
            self.assertTrue(row['cue_fallback'])

    def test_videollama3_sampled_frames_use_the_video_patch_budget(self):
        import torch
        from .backbones import Backbone

        image_processor = Mock(patch_size=14, min_tokens=16, max_tokens=16384)
        image_processor.return_value = SimpleNamespace(
            pixel_values=torch.zeros(1, 3),
            grid_sizes=torch.tensor([[1, 32, 32]]),
            merge_sizes=torch.tensor([2]),
        )
        tokenizer = Mock()
        tokenizer.return_value = SimpleNamespace(input_ids=torch.zeros((1, 32768), dtype=torch.long))
        processor = SimpleNamespace(
            image_processor=image_processor, image_merge_size=1, video_merge_size=2, tokenizer=tokenizer)
        llama = Mock()
        llama.to.return_value = llama
        llama.eval.return_value = llama
        llama.config.max_position_embeddings = 32768
        llama.get_input_embeddings.return_value.weight = torch.zeros(1, 8)
        llama.encode_images.return_value = torch.ones(256, 8)
        with (
            patch('transformers.AutoProcessor.from_pretrained', return_value=processor),
            patch('transformers.AutoModelForCausalLM.from_pretrained', return_value=llama),
        ):
            backbone = Backbone('videollama3', Path('unused'), 'cpu')
            self.assertEqual(image_processor.max_tokens, 256)
            frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            tokens = backbone.encode(frame)
            image_processor.assert_called_once_with(images=[frame], merge_size=2, return_tensors='pt')
            self.assertEqual(tokens.grid_thw, (1, 16, 16))
            self.assertEqual(backbone.compress(tokens).values.shape, (9, 8))
            with self.assertRaisesRegex(ValueError, 'checkpoint context'):
                backbone.generate('Question', [tokens], max_new_tokens=1)
            with self.assertRaisesRegex(ValueError, 'minimum VideoLLaMA3 video patch grid'):
                Backbone('videollama3', Path('unused'), 'cpu', max_pixels=3136)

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
                self.assertEqual(question.question_with_options, 'Q?\nA. One\nB. Two')
                self.assertEqual(question.prompt, 'Q?\nA. One\nB. Two\n'
                                 'Answer with the single letter of the correct option.')
        self.assertEqual(parse_choice('The correct answer is B.', 2), 'B')
        self.assertIsNone(parse_choice('C.', 2))

    def test_primary_aggregation_requires_every_shard_and_question(self):
        with TemporaryDirectory() as directory:
            result = Path(directory)
            annotation = result / 'annotations.json'
            write_json(annotation, [{'video_path': 'clip.mp4', 'questions': [
                {'question_id': str(index), 'time_stamp': index, 'question': 'Q?',
                 'options': ['One', 'Two'], 'answer': 'A', 'task_type': 'Count'} for index in range(2)
            ]}])
            for index in range(2):
                shard = result / f'shard-{index}'
                shard.mkdir()
                write_json(shard / 'manifest.json', {
                    'mode': 'eval', 'model': 'qwen2-vl', 'model_weights': 'model', 'cue_prompt_version': 2,
                    'benchmark': 'streamingbench', 'split': None, 'annotations': str(annotation),
                    'annotations_sha256': sha256(annotation.read_bytes()).hexdigest(),
                    'model_max_pixels': 4096, 'shard_count': 2, 'shard': index,
                    'video_limit': None, 'question_ids': [str(index)],
                    'video_dir': str(result), 'device': 'cpu', 'calibration_paths': ['short'],
                    'settings': {'seed': 0, 'cue_limit': 4},
                })
            row = {'question_id': '0', 'split': 'real-time', 'task': 'Count', 'correct': True, 'cue_prompt_version': 2,
                   'prediction': 'A', 'expected': 'A', 'query_latency_seconds': 1, 'query_wall_seconds': .5}
            write_json(result / 'shard-0' / 'video-00001.json', [row])
            with self.assertRaisesRegex(ValueError, '1 eval questions missing'):
                aggregate([result])
            write_json(result / 'shard-1' / 'video-00001.json',
                       [{**row, 'question_id': '1', 'prediction': 'B', 'correct': False, 'query_latency_seconds': 3}])
            overall = aggregate([result])['results']['overall']
            self.assertEqual(overall['questions'], 2)
            self.assertEqual(overall['accuracy_percent'], 50)
            self.assertEqual(overall['latency_seconds'], 2)

            first_manifest_path = result / 'shard-0' / 'manifest.json'
            first_manifest = read_json(first_manifest_path)
            write_json(first_manifest_path, {**first_manifest, 'cue_prompt_version': 1})
            with self.assertRaisesRegex(ValueError, 'cue prompt protocol'):
                aggregate([result])
            write_json(first_manifest_path, first_manifest)
            first_records_path = result / 'shard-0' / 'video-00001.json'
            write_json(first_records_path, [{**row, 'cue_prompt_version': 1}])
            with self.assertRaisesRegex(ValueError, 'cue prompt protocol'):
                aggregate([result])
            write_json(first_records_path, [row])

            second = result / 'second-repetition'
            second_manifests = {}
            for source in sorted(result.glob('shard-*')):
                shard = second / source.name
                shard.mkdir(parents=True)
                manifest = read_json(source / 'manifest.json')
                manifest['settings']['seed'] = 1
                path = shard / 'manifest.json'
                second_manifests[path] = manifest
                write_json(path, manifest)
                write_json(shard / 'video-00001.json', read_json(source / 'video-00001.json'))
            self.assertEqual(aggregate([result, second])['repetitions'], 2)
            for changes in ({'calibration_paths': ['different']}, {'settings': {'seed': 1, 'cue_limit': 2}}):
                with self.subTest(changes=changes):
                    for path, manifest in second_manifests.items():
                        write_json(path, {**manifest, **changes})
                    with self.assertRaisesRegex(ValueError, 'different evaluation inputs'):
                        aggregate([result, second])
            local_annotation = annotation.rename(result / 'local-copy.json')
            self.assertEqual(aggregate([result], annotation=local_annotation)['results']['overall'], overall)
            write_json(local_annotation, [])
            with self.assertRaisesRegex(ValueError, 'Annotation checksum changed'):
                aggregate([result], annotation=local_annotation)

    def test_calibration_requires_complete_split_and_uses_its_own_seed(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            annotation = root / 'annotations.json'
            write_json(annotation, [
                {'videoID': f'clip{index}', 'question_id': str(index), 'duration': duration,
                 'question': 'Q?', 'options': ['One', 'Two'], 'answer': 'A', 'task_type': 'Count'}
                for index, duration in enumerate(('short', 'short', 'medium'))
            ])
            weights = root / 'weights'
            shards = [root / 'shard-0', root / 'shard-1']
            manifest = {'mode': 'calibrate', 'benchmark': 'video-mme', 'split': 'short', 'cue_prompt_version': 2,
                        'model': 'qwen2-vl', 'model_weights': str(weights.resolve()), 'model_max_pixels': 4096,
                        'annotations': str(annotation), 'annotations_sha256': sha256(annotation.read_bytes()).hexdigest(),
                        'video_dir': str(root), 'video_limit': None, 'shard_count': 2, 'settings': {'seed': 13}}
            for index, shard in enumerate(shards):
                shard.mkdir()
                write_json(shard / 'manifest.json', {**manifest, 'shard': index, 'question_ids': [str(index)]})
                initial = 'A' if index == 0 else 'B'
                write_json(shard / 'video-00001.json', [{'question_id': str(index), 'entropy': index * .5, 'cue_prompt_version': 2,
                           'initial_choice': initial, 'prediction': 'A', 'expected': 'A', 'correct': True,
                           'split': 'short', 'task': 'Count'}])

            args = SimpleNamespace(mode='eval', model='qwen2-vl', weights=weights, max_pixels=4096,
                                   benchmark='streamingbench', calibration=shards[::-1], seed=1)
            with patch(f'{__package__}.run.EntropyRouter') as router:
                _router(args)
                router.assert_called_once_with([0., .5], [False, True], seed=13)
                router.reset_mock()
                args.seed = 2
                _router(args)
                router.assert_called_once_with([0., .5], [False, True], seed=13)

            args.calibration = shards[:1]
            manifest_path = shards[0] / 'manifest.json'
            write_json(manifest_path, {**manifest, 'shard': 0, 'shard_count': 1,
                                      'question_ids': ['0'], 'video_limit': 1})
            with self.assertRaisesRegex(ValueError, 'unrestricted calibrate output'):
                _router(args)
            write_json(manifest_path, {**manifest, 'shard': 0, 'shard_count': 1, 'question_ids': ['0']})
            with self.assertRaisesRegex(ValueError, 'does not cover the complete annotation split'):
                _router(args)


if __name__ == '__main__':
    unittest.main()
