import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path, PurePosixPath
from random import Random
import zlib

from ..benchmarks import load_questions
from ..run import read_json, write_json, load_completed_run
from .intervention import CASES, plan_cases, canonical_context


def paired(rows, left, right):
    by_video = defaultdict(list)
    for row in rows:
        by_video[row['video']].append(int(right(row)) - int(left(row)))
    values = [(sum(items), len(items)) for items in by_video.values()]
    random = Random(0)
    bootstrap = []
    for _ in range(1000):
        sample = random.choices(values, k=len(values))
        bootstrap.append(100 * sum(value for value, _ in sample) / sum(count for _, count in sample))
    bootstrap.sort()
    return {'delta_pp': 100 * sum(value for value, _ in values) / len(rows),
            'video_bootstrap_95ci_pp': [bootstrap[24], bootstrap[974]],
            'wrong_to_correct': sum(not left(row) and right(row) for row in rows),
            'correct_to_wrong': sum(left(row) and not right(row) for row in rows)}


def audit(root, annotation, reference_dir=None):
    rows, reference = {}, None
    for index in range(4):
        shard = root / f'shard-{index}'
        manifest = read_json(shard / 'manifest.json')
        completion = read_json(shard / 'complete.json')
        if manifest['shard'] != index or manifest['protocol'] != 1 or manifest['shard_count'] != 4:
            raise ValueError('Wrong gate protocol or shard')
        common = {key: value for key, value in manifest.items() if key not in ('shard', 'shard_question_ids')}
        if reference is not None and common != reference:
            raise ValueError('Mixed gate configurations')
        reference = common
        shard_rows = [row for file in sorted(shard.glob('video-*.json')) for row in read_json(file)]
        if (len(shard_rows) != completion['questions']
                or {row['question_id'] for row in shard_rows} != set(manifest['shard_question_ids'])):
            raise ValueError('Incomplete gate shard')
        for row in shard_rows:
            if row['question_id'] in rows:
                raise ValueError('Duplicate gate question')
            rows[row['question_id']] = row
    if sha256(annotation.read_bytes()).hexdigest() != reference['annotations_sha256']:
        raise ValueError('Original annotation checksum differs')
    questions = [q for q in load_questions('video-mme', annotation, Path('.')) if q.split == 'short']
    if reference['phase'] == 'preflight':
        names = sorted({q.video.name for q in questions}, key=lambda p: sha256(p.encode()).hexdigest())[:12]
        questions = [q for q in questions if q.video.name in names]
    expected = {q.id: q for q in questions}
    if rows.keys() != expected.keys() or set(reference['question_ids']) != expected.keys():
        raise ValueError('Gate does not cover the predefined original questions')
    original = reference_dir or Path(reference['reference_root'])
    _, saved = load_completed_run([original / f'shard-{i}' for i in range(4)], mode='eval', annotation=annotation)
    for remote, digest in reference['reference_manifest_sha256'].items():
        if sha256((original / PurePosixPath(remote).name / 'manifest.json').read_bytes()).hexdigest() != digest:
            raise ValueError('Frozen reference manifests changed')
    for relative, digest in reference['reference_records_sha256'].items():
        if sha256((original / relative).read_bytes()).hexdigest() != digest:
            raise ValueError('Frozen reference records changed')
    for row in rows.values():
        q, source = expected[row['question_id']], saved[row['question_id']]
        ref = row['reference']
        if (row['expected'] != q.answer or ref['prediction'] != source['prediction']
                or ref['correct'] != (ref['prediction'] == q.answer) or row['video'] != q.video.name
                or row['retrieved'] != source['retrieved']):
            raise ValueError('Reference prediction or answer metadata changed')
        source_ticks = sorted(source.get('warmup_ticks', []) + source.get('cue_ticks', []))
        if ref['ticks'] != source_ticks:
            raise ValueError('Reference evidence changed')
        if row['memory_scenes'] != source['memory_scenes'] or row['base_sync_bytes'] != source['base_sync_bytes']:
            raise ValueError('Compressed background memory changed')
        if set(row['capacities']) != set(map(str, reference['capacities_bytes'])):
            raise ValueError('Wrong capacity groups')
        for capacity, group in row['capacities'].items():
            cache = group['cache']
            if not 0 <= cache['resident_bytes'] <= cache['peak_bytes'] <= int(capacity):
                raise ValueError('Device byte limit violated')
            resident = set(cache['resident_ticks'])
            if len(resident) != cache['raw_frames'] or any(tick < 0 or tick > row['last_tick'] for tick in resident):
                raise ValueError('Wrong resident frame snapshot')
            conditions = group['conditions']
            if set(conditions) != set(CASES):
                raise ValueError('Missing gate condition')
            plans, expired = plan_cases(source.get('warmup_ticks', []) + source.get('cue_ticks', []),
                                        group['natural_selection_order'], resident,
                                        seed=zlib.crc32(q.id.encode('utf-8')) ^ int(capacity))
            if set(expired) != set(group['expired_reference_ticks']):
                raise ValueError('Wrong expired evidence list')
            for name, condition in conditions.items():
                ticks = condition['ticks']
                if (ticks != list(canonical_context(plans[name])) or any(tick > row['last_tick'] for tick in ticks)
                        or condition['correct'] != (condition['prediction'] == q.answer)):
                    raise ValueError('Invalid condition evidence or scoring')
                if name != 'rescue' and not set(ticks) <= resident:
                    raise ValueError('Bounded condition accessed expired raw evidence')
            matched = all(conditions['resident_fill'][key] == conditions['rescue'][key]
                          for key in ('frame_bytes', 'visual_tokens')) and (
                              len(conditions['resident_fill']['ticks']) == len(conditions['rescue']['ticks']))
            if group['matched_fill'] != matched:
                raise ValueError('Wrong matched-input control flag')
            if group['rescue_equals_reference'] != (conditions['rescue']['ticks'] == ref['ticks']):
                raise ValueError('Wrong positive-control flag')
    ordered = [rows[key] for key in sorted(rows)]
    output = {'protocol': 1, 'revision': reference['revision'], 'phase': reference['phase'],
              'model': reference['model'], 'questions': len(ordered), 'videos': len({r['video'] for r in ordered}),
              'reference_correct': sum(r['reference']['correct'] for r in ordered), 'capacities': {}}
    ref_correct = lambda row: row['reference']['correct']
    for capacity in reference['capacities_bytes']:
        key = str(capacity)
        get = lambda name: lambda row: row['capacities'][key]['conditions'][name]['correct']
        matched = [row for row in ordered if row['capacities'][key]['matched_fill']]
        output['capacities'][key] = {
            'correct': {name: sum(get(name)(row) for row in ordered) for name in CASES},
            'invalid_answers': {name: sum(r['capacities'][key]['conditions'][name]['prediction'] is None
                                          for r in ordered) for name in CASES},
            'fifo_vs_reference': paired(ordered, ref_correct, get('fifo')),
            'trace_drop_vs_reference': paired(ordered, ref_correct, get('trace_drop')),
            'rescue_vs_fifo': paired(ordered, get('fifo'), get('rescue')),
            'matched_rescue_vs_fill': paired(matched, get('resident_fill'), get('rescue')) if matched else None,
            'matched_questions': len(matched),
            'questions_with_expired_reference': sum(bool(r['capacities'][key]['expired_reference_ticks']) for r in ordered),
            'rescue_context_equals_reference': sum(r['capacities'][key]['rescue_equals_reference'] for r in ordered),
            'mean_resident_seconds': sum(r['capacities'][key]['cache']['raw_frames'] / 8 for r in ordered) / len(ordered),
            'peak_device_bytes': max(r['capacities'][key]['cache']['peak_bytes'] for r in ordered),
        }
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--annotations', type=Path, required=True)
    parser.add_argument('--reference-dir', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.root, args.annotations, args.reference_dir)
    write_json(args.output, result)
    print('CAPACITY_GATE_AUDIT_PASSED', result['phase'], result['videos'], result['questions'], flush=True)


if __name__ == '__main__':
    main()
