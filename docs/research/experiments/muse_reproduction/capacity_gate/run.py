import argparse
from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryFile
import zlib

from ..benchmarks import load_questions, parse_choice
from ..run import load_completed_run, read_json, write_json
from ..scene_stream import sample_video, SAMPLING_FPS
from ..system import Muse, SystemSettings, _unpack_rgb, CUE_PROMPT_VERSION
from .cache import PairedCache
from .intervention import replay, plan_cases, canonical_context


PROTOCOL = 1


def evaluate_video(model, video, questions, references, capacities, scratch):
    with TemporaryFile(dir=scratch) as backing:
        cache = PairedCache(backing, capacities)
        muse = Muse(model, cache, SystemSettings(seed=0))
        stream = sample_video(video)
        try:
            for frame in stream:
                muse.ingest(frame)
        finally:
            stream.close()
        muse.finish()
        encoded = {}

        def describe(ticks, allowed):
            ticks = canonical_context(ticks)
            payloads = []
            for tick in ticks:
                if tick > muse.last_tick:
                    raise ValueError('Future evidence')
                payload = allowed.raw_frame(tick, muse.last_tick)
                if payload is None:
                    raise ValueError('Attempted unavailable evidence access')
                payloads.append(payload)
                if tick not in encoded:
                    encoded[tick] = model.encode(_unpack_rgb(payload))
            return ticks, sum(map(len, payloads)), sum(len(encoded[tick].values) for tick in ticks)

        rows = []
        for question in questions:
            reference = references[question.id]
            if (reference['memory_scenes'] != len(muse.memory)
                    or reference['base_sync_bytes'] != sum(scene.upload_bytes for scene in muse.memory)
                    or reference['settings'] != asdict(muse.settings)):
                raise ValueError('Background cloud memory differs from the frozen reference')
            ticks = tuple(reference.get('warmup_ticks', ()) + reference.get('cue_ticks', ()))
            outputs = {}

            def decode(selected, allowed):
                context, payload_bytes, tokens = describe(selected, allowed)
                if context not in outputs:
                    if context:
                        delivered = [(scene.tick, scene.visual) for scene in muse.memory]
                        delivered.extend((tick, encoded[tick]) for tick in context)
                        delivered.sort(key=lambda record: record[0])
                        text = model.generate(question.prompt, [value for _, value in delivered], max_new_tokens=8).text
                    else:
                        text = reference['initial_text']
                    outputs[context] = (parse_choice(text, len(question.options)), text)
                prediction, text = outputs[context]
                return {'ticks': list(context), 'frame_bytes': payload_bytes, 'visual_tokens': tokens,
                        'prediction': prediction, 'answer_text': text, 'correct': prediction == question.answer}

            if reference['retrieved']:
                query = model.embed(question.text)
                cues = [model.embed(text) for text in reference['cues']]
                warmup_bytes = sum(len(cache.ample.raw_frame(tick, muse.last_tick))
                                   for tick in reference['warmup_ticks'])
                trace, _ = replay(cache.ample, muse, question, reference, query, cues, warmup_bytes)
                if (list(trace.warmup_ticks) != reference['warmup_ticks']
                        or list(trace.cue_ticks) != reference['cue_ticks']
                        or sorted(trace.candidate_scenes) != reference['candidate_scenes']):
                    raise ValueError('Ample retrieval replay differs from the frozen reference')
            else:
                warmup_bytes = 0
            ample = decode(ticks, cache.ample)
            if ample['prediction'] != reference['prediction']:
                raise ValueError(f"Reference reader mismatch for {question.id}: {ample['prediction']} vs {reference['prediction']}")
            row = {'question_id': question.id, 'video': video.name, 'expected': question.answer,
                   'task': question.task, 'retrieved': reference['retrieved'], 'last_tick': muse.last_tick,
                   'memory_scenes': len(muse.memory), 'base_sync_bytes': reference['base_sync_bytes'],
                   'ample_device_bytes': cache.ample.resident_bytes, 'warmup_budget_bytes': warmup_bytes,
                   'reference': ample, 'capacities': {}}
            for capacity, bounded in cache.bounded.items():
                if reference['retrieved']:
                    trace, uploads = replay(bounded, muse, question, reference, query, cues, warmup_bytes)
                    natural = tuple(tick for tick, _ in uploads)
                    unavailable = sorted(trace.unavailable_scenes)
                else:
                    natural, unavailable = (), []
                plans, expired = plan_cases(ticks, natural, bounded.resident_ticks(muse.last_tick),
                                            seed=zlib.crc32(question.id.encode('utf-8')) ^ capacity)
                conditions = {name: decode(selected, cache.ample if name == 'rescue' else bounded)
                              for name, selected in plans.items()}
                present = set(bounded.resident_ticks(muse.last_tick))
                if not set(conditions['rescue']['ticks']) - present <= set(expired):
                    raise ValueError('Rescue introduced non-reference expired frames')
                row['capacities'][str(capacity)] = {
                    'cache': bounded.snapshot(muse.last_tick), 'expired_reference_ticks': list(expired),
                    'natural_selection_order': list(natural),
                    'unavailable_candidate_scenes': unavailable, 'conditions': conditions,
                    'rescue_equals_reference': conditions['rescue']['ticks'] == ample['ticks'],
                    'matched_fill': all(conditions['resident_fill'][key] == conditions['rescue'][key]
                                        for key in ('frame_bytes', 'visual_tokens'))
                                    and len(conditions['resident_fill']['ticks']) == len(conditions['rescue']['ticks']),
                }
            rows.append(row)
        return rows


def main():
    parser = argparse.ArgumentParser(description='Frozen-cloud paired finite-cache gate, Video-MME Short.')
    for name in ('annotations', 'videos', 'weights', 'reference', 'output', 'scratch'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--model', choices=('qwen2-vl', 'videollama3'), default='qwen2-vl')
    parser.add_argument('--capacities-mib', nargs='+', type=int, default=[128, 512])
    parser.add_argument('--phase', choices=('preflight', 'full'), required=True)
    parser.add_argument('--shards', type=int, default=4)
    parser.add_argument('--shard-index', type=int, required=True)
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.shards or min(args.capacities_mib) <= 0:
        parser.error('Invalid capacities or shard')
    reference_paths = [args.reference / f'shard-{index}' for index in range(4)]
    reference_manifest, references = load_completed_run(reference_paths, mode='eval', annotation=args.annotations)
    if (reference_manifest['model'] != args.model or reference_manifest['split'] != 'short'
            or reference_manifest['settings'] != asdict(SystemSettings(seed=0))
            or reference_manifest['model_weights'] != str(args.weights.resolve())
            or reference_manifest['model_max_pixels'] != 200704 or len(references) != 900):
        raise ValueError('Expected the complete frozen single-seed formal Short reference')
    grouped = defaultdict(list)
    for question in load_questions('video-mme', args.annotations, args.videos):
        if question.split == 'short':
            grouped[question.video].append(question)
    videos = sorted(grouped)
    if args.phase == 'preflight':
        videos = sorted(sorted(videos, key=lambda p: sha256(p.name.encode()).hexdigest())[:12])
    all_ids = [question.id for video in videos for question in grouped[video]]
    selected = videos[args.shard_index::args.shards]
    manifest = {'protocol': PROTOCOL, 'cue_prompt_version': CUE_PROMPT_VERSION, 'phase': args.phase,
                'model': args.model, 'capacities_bytes': [value * 1024**2 for value in args.capacities_mib],
                'revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                'annotations_sha256': sha256(args.annotations.read_bytes()).hexdigest(),
                'reference_root': str(args.reference), 'reference_manifest_sha256': {
                    str(p): sha256((p / 'manifest.json').read_bytes()).hexdigest() for p in reference_paths},
                'reference_records_sha256': {str(p.relative_to(args.reference)): sha256(p.read_bytes()).hexdigest()
                                             for p in sorted(args.reference.glob('shard-*/video-*.json'))},
                'question_ids': all_ids, 'shard_question_ids': [q.id for v in selected for q in grouped[v]],
                'shard_count': args.shards, 'shard': args.shard_index,
                'selection': 'first-12-sha256-video-names' if args.phase == 'preflight' else 'all-short'}
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / 'manifest.json'
    if path.exists() and read_json(path) != manifest:
        raise ValueError('Resume configuration or reference hashes changed')
    write_json(path, manifest)
    from ..backbones import Backbone
    model = None
    for index, video in enumerate(selected):
        output = args.output / f'video-{index:05}.json'
        if output.exists():
            if {row['question_id'] for row in read_json(output)} != {q.id for q in grouped[video]}:
                raise ValueError('Wrong resumed question IDs')
            continue
        if model is None:
            model = Backbone(args.model, args.weights, 'cuda', max_pixels=200704)
        rows = evaluate_video(model, video, grouped[video], references, manifest['capacities_bytes'], args.scratch)
        write_json(output, rows)
        print('CAPACITY_GATE_VIDEO', index + 1, len(selected), video.name, flush=True)
    write_json(args.output / 'complete.json', {'videos': len(selected), 'questions': len(manifest['shard_question_ids'])})


if __name__ == '__main__':
    main()
