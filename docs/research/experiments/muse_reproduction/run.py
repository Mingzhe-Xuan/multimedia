import argparse
from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import mean
from tempfile import TemporaryFile

from .benchmarks import BENCHMARKS, load_questions
from .frame_cache import DeviceFrameCache
from .query_selection import EntropyRouter
from .scene_stream import SAMPLING_FPS, sample_video
from .system import Muse, SystemSettings


def run_video(muse, video, questions, *, calibrating):
    stream = iter(sample_video(video))
    answers = []
    try:
        frame = next(stream)
        for question in sorted(questions, key=lambda q: float('inf') if q.query_seconds is None else q.query_seconds):
            end = float('inf') if question.query_seconds is None else question.query_seconds * SAMPLING_FPS
            while frame is not None and frame.tick <= end:
                muse.ingest(frame)
                frame = next(stream, None)
            if frame is None:
                muse.finish()
            detail = muse.answer(question, force_retrieval=calibrating)
            answers.append({**detail, 'question_id': question.id, 'video': str(question.video),
                            'timestamp_seconds': question.query_seconds, 'split': question.split,
                            'task': question.task, 'expected': question.answer,
                            'correct': detail['prediction'] == question.answer})
        return answers
    finally:
        stream.close()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.part')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups['overall'].append(row)
        groups[f"split/{row['split']}"].append(row)
        groups[f"task/{row['task']}"].append(row)
    return {
        category: {'questions': len(items), 'accuracy_percent': 100 * mean(row['correct'] for row in items),
                   'invalid_answers': sum(row['prediction'] is None for row in items),
                   'latency_seconds': mean(row['query_latency_seconds'] for row in items),
                   'query_wall_seconds': mean(row['query_wall_seconds'] for row in items),
                   'query_upload_bytes': mean(row.get('query_upload_bytes', 0) for row in items)}
        for category, items in groups.items()
    }


def _router(args):
    if args.mode == 'calibrate':
        return None
    if not args.calibration:
        raise ValueError('Evaluation requires the calibration outputs for this model')
    dataset, split = (('longvideobench', 'validation') if args.benchmark == 'video-mme'
                      else ('video-mme', 'short'))
    rows = {}
    for directory in args.calibration:
        manifest = read_json(directory / 'manifest.json')
        if (manifest['mode'] != 'calibrate' or manifest['model'] != args.model
                or manifest['model_weights'] != str(args.weights.resolve())
                or manifest['benchmark'] != dataset):
            raise ValueError(f'Unexpected calibration protocol in {directory}')
        ids = set(manifest['question_ids'])
        for record_path in sorted(directory.glob('video-*.json')):
            for row in read_json(record_path):
                id = row['question_id']
                if row['split'] != split or id in rows or id not in ids:
                    raise ValueError(f'Wrong or duplicate calibration record {id} in {directory}')
                rows[id] = row
                ids.remove(id)
        if ids:
            raise ValueError(f'Calibration has {len(ids)} unwritten questions in {directory}')
    return EntropyRouter([row['entropy'] for row in rows.values()],
                         [row['initial_choice'] != row['prediction'] for row in rows.values()], seed=args.seed)


def main():
    parser = argparse.ArgumentParser(description='Run Muse calibration or primary benchmark evaluation.')
    parser.add_argument('--benchmark', choices=BENCHMARKS, required=True)
    parser.add_argument('--annotations', type=Path, required=True)
    parser.add_argument('--videos', type=Path, required=True)
    parser.add_argument('--model', choices=('qwen2-vl', 'videollama3'), required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--mode', choices=('calibrate', 'eval'), required=True)
    parser.add_argument('--calibration', nargs='+', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--scratch', type=Path)
    parser.add_argument('--split')
    parser.add_argument('--limit-videos', type=int)
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--max-pixels', type=int, default=448 * 448)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.shards or (args.limit_videos is not None and args.limit_videos < 1):
        parser.error('Invalid shard or video limit')

    grouped = defaultdict(list)
    for question in load_questions(args.benchmark, args.annotations, args.videos):
        if args.split is None or question.split == args.split:
            grouped[question.video].append(question)
    videos = sorted(grouped)[:args.limit_videos][args.shard_index::args.shards]
    if not videos:
        raise ValueError('No videos in the selected split and shard')
    missing = [video for video in videos if not video.is_file()]
    if missing:
        raise FileNotFoundError(f'{len(missing)}/{len(videos)} video files missing. First missing: {missing[0]}')
    settings = SystemSettings(seed=args.seed)
    manifest = {'benchmark': args.benchmark, 'mode': args.mode, 'split': args.split,
                'annotations': str(args.annotations.resolve()),
                'annotations_sha256': sha256(args.annotations.read_bytes()).hexdigest(),
                'video_dir': str(args.videos.resolve()), 'model': args.model,
                'model_weights': str(args.weights.resolve()), 'device': args.device,
                'video_limit': args.limit_videos, 'model_max_pixels': args.max_pixels,
                'calibration_paths': [str(path.resolve()) for path in args.calibration or ()],
                'settings': asdict(settings), 'shard_count': args.shards, 'shard': args.shard_index,
                'question_ids': [question.id for video in videos for question in grouped[video]]}
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_file = args.output / 'manifest.json'
    if manifest_file.exists():
        if read_json(manifest_file) != manifest:
            raise ValueError('Existing output directory belongs to a different run')
    else:
        write_json(manifest_file, manifest)

    from .backbones import Backbone
    router = _router(args)
    model = None
    rows = []
    for index, video in enumerate(videos, 1):
        path = args.output / f'video-{index:05}.json'
        questions = grouped[video]
        if path.exists():
            records = read_json(path)
            if {record['question_id'] for record in records} != {question.id for question in questions}:
                raise ValueError(f'Resumed output has the wrong question IDs in {path}')
        else:
            if model is None:
                model = Backbone(args.model, args.weights, args.device, max_pixels=args.max_pixels)
            with TemporaryFile(dir=args.scratch) as store:
                muse = Muse(model, DeviceFrameCache(backing_file=store), settings, router)
                records = run_video(muse, video, questions, calibrating=args.mode == 'calibrate')
            write_json(path, records)
            print(f'[{index}/{len(videos)}] {video.name}: {len(records)} completed', flush=True)
        rows.extend(records)
    if len(rows) != len(manifest['question_ids']):
        raise ValueError('Completed question count disagrees with the run manifest')
    write_json(args.output / 'summary.json', summarize(rows))
    print(json.dumps(summarize(rows)['overall'], ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
