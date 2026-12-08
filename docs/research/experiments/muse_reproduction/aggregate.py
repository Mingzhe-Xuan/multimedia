import argparse
import json
from pathlib import Path
from statistics import mean

from .run import load_completed_run, summarize, write_json


def load_repetition(directory, *, annotation=None):
    shards = [directory] if (directory / 'manifest.json').exists() else sorted(directory.glob('shard-*'))
    return load_completed_run(shards, mode='eval', annotation=annotation)


def aggregate(repetitions, *, annotation=None):
    summaries, protocol = [], None
    for repetition in repetitions:
        manifest, rows = load_repetition(repetition, annotation=annotation)
        identity = {key: manifest[key] for key in ('benchmark', 'model', 'split', 'cue_prompt_version', 'annotations_sha256',
                                                   'model_weights', 'model_max_pixels', 'video_dir', 'device',
                                                   'calibration_paths')}
        identity['settings'] = {key: value for key, value in manifest['settings'].items() if key != 'seed'}
        if protocol is not None and identity != protocol:
            raise ValueError(f'Repetition has different evaluation inputs: {repetition}')
        protocol = identity
        summaries.append(summarize(rows.values()))
    metrics = {'accuracy_percent', 'latency_seconds', 'query_wall_seconds', 'invalid_answers', 'query_upload_bytes'}
    return {'protocol': protocol, 'repetitions': len(repetitions),
            'results': {name: {'questions': result['questions'],
                              **{key: mean(summary[name][key] for summary in summaries) for key in sorted(metrics)}}
                        for name, result in summaries[0].items()}}


def main():
    parser = argparse.ArgumentParser(description='Aggregate complete Muse evaluation repetitions.')
    parser.add_argument('repetitions', nargs='+', type=Path)
    parser.add_argument('--annotations', type=Path, help='Local copy of the original evaluation annotations.')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    results = aggregate(args.repetitions, annotation=args.annotations)
    if args.output:
        write_json(args.output, results)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
