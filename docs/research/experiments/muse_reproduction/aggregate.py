import argparse
import json
from pathlib import Path
from statistics import mean

from .run import read_json, summarize, write_json


def load_repetition(directory):
    shards = [directory] if (directory / 'manifest.json').exists() else sorted(directory.glob('shard-*'))
    rows = {}
    shard_ids = set()
    reference = None
    for shard in shards:
        manifest = read_json(shard / 'manifest.json')
        if manifest['mode'] != 'eval' or manifest['video_limit'] is not None:
            raise ValueError(f'Expected an unrestricted evaluation in {shard}')
        index = manifest.pop('shard')
        question_ids = manifest.pop('question_ids')
        if index in shard_ids or (reference is not None and manifest != reference):
            raise ValueError(f'Unexpected shard configuration in {shard}')
        reference = manifest
        shard_ids.add(index)
        todo = set(question_ids)
        for path in sorted(shard.glob('video-*.json')):
            for row in read_json(path):
                id = row['question_id']
                if id in rows or id not in todo:
                    raise ValueError(f'Unexpected or duplicate question {id} in {path}')
                rows[id] = row
                todo.remove(id)
        if todo:
            raise ValueError(f'{len(todo)} evaluation questions missing in {shard}')
    if reference is None or shard_ids != set(range(reference['shard_count'])):
        raise ValueError(f'Evaluation shards are missing in {directory}')
    return reference, rows


def aggregate(repetitions):
    counts, summaries, protocol = [], [], None
    for repetition in repetitions:
        manifest, rows = load_repetition(repetition)
        identity = {key: manifest[key] for key in ('benchmark', 'model', 'split', 'annotations_sha256',
                                                   'model_weights', 'model_max_pixels')}
        if protocol is not None and (identity != protocol or rows.keys() != counts[-1]):
            raise ValueError(f'Repetition has different evaluation inputs: {repetition}')
        protocol = identity
        counts.append(rows.keys())
        summaries.append(summarize(rows.values()))
    metrics = {'accuracy_percent', 'latency_seconds', 'query_wall_seconds', 'invalid_answers', 'query_upload_bytes'}
    return {'protocol': protocol, 'repetitions': len(repetitions),
            'results': {name: {'questions': result['questions'],
                              **{key: mean(summary[name][key] for summary in summaries) for key in sorted(metrics)}}
                        for name, result in summaries[0].items()}}


def main():
    parser = argparse.ArgumentParser(description='Aggregate complete Muse evaluation repetitions.')
    parser.add_argument('repetitions', nargs='+', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    results = aggregate(args.repetitions)
    if args.output:
        write_json(args.output, results)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
