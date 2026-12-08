from dataclasses import dataclass
import json
from math import isfinite
from pathlib import Path, PurePosixPath
import re
from string import ascii_uppercase


BENCHMARKS = ('streamingbench', 'video-mme', 'longvideobench')
LETTER_START = re.compile(r'^\s*\(?([A-Z])(?:[.)、:\s]|$)')
ANSWER_PREFIX = re.compile(r'^\s*(?:the\s+(?:correct\s+)?answer\s+is\s*[: ]?|answer\s*:\s*)', re.I)


@dataclass(frozen=True)
class Question:
    id: str
    video: Path
    query_seconds: float | None
    split: str
    task: str
    text: str
    options: tuple[str, ...]
    answer: str

    @property
    def question_with_options(self):
        options = []
        for letter, option in zip(ascii_uppercase, self.options):
            prefix = LETTER_START.match(option)
            options.append(option if prefix and prefix[1] == letter else f'{letter}. {option}')
        return '\n'.join([self.text, *options])

    @property
    def prompt(self):
        return self.question_with_options + '\nAnswer with the single letter of the correct option.'


def parse_choice(output, count):
    match = LETTER_START.match(ANSWER_PREFIX.sub('', output.strip()))
    return match[1] if match and match[1] in ascii_uppercase[:count] else None


def _timestamp(value):
    if isinstance(value, (float, int)):
        return float(value)
    fields = [float(part) for part in value.split(':')]
    if len(fields) > 3 or any(not 0 <= field < 60 for field in fields[1:]):
        raise ValueError(f'Invalid timestamp {value!r}')
    return sum(part * 60 ** exponent for exponent, part in enumerate(reversed(fields)))


def _relative_video(value):
    location = PurePosixPath(value)
    if location.is_absolute() or not location.name or '..' in location.parts:
        raise ValueError(f'Invalid video path {value!r}')
    return location


def _read_rows(annotation):
    if annotation.suffix == '.parquet':
        import pyarrow.parquet as parquet
        return parquet.read_table(annotation).to_pylist()
    return json.loads(annotation.read_text(encoding='utf-8-sig'))


def _streamingbench(rows, videos):
    for index, item in enumerate(rows):
        path = _relative_video(item['video_path'])
        for number, question in enumerate(item['questions']):
            stamp = question['time_stamp']
            if path.name == 'sample_132_real.mp4' and stamp == '00:12450':
                # Both public manifests have the typo within the 12:00–13:00 clip.
                stamp = '00:12:45'
            yield Question(str(question.get('question_id', f'{index}:{number}')), videos / path.name,
                           _timestamp(stamp), 'real-time', question['task_type'],
                           question['question'], tuple(question['options']), question['answer'])


def _video_mme(rows, videos):
    for item in rows:
        video_id = _relative_video(item['videoID']).name
        yield Question(str(item['question_id']), videos / f'{video_id}.mp4', None,
                       item['duration'], item['task_type'], item['question'],
                       tuple(item['options']), item['answer'])


def _long_video_bench(rows, videos):
    for index, item in enumerate(rows):
        options = tuple(item['candidates'])
        choice = item['correct_choice']
        if not isinstance(choice, int) or not 0 <= choice < len(options):
            raise ValueError(f'Invalid LongVideoBench correct_choice at row {index}')
        yield Question(str(item.get('id', index)), videos / _relative_video(item['video_path']), None,
                       'validation', item['question_category'], item['question'], options,
                       ascii_uppercase[choice])


def load_questions(benchmark, annotation, videos):
    readers = dict(zip(BENCHMARKS, (_streamingbench, _video_mme, _long_video_bench), strict=True))
    questions = list(readers[benchmark](_read_rows(annotation), videos))
    if not questions:
        raise ValueError(f'No questions in {annotation}')
    ids = set()
    for question in questions:
        if (question.id in ids or not 2 <= len(question.options) <= len(ascii_uppercase)
                or question.answer not in tuple(ascii_uppercase[:len(question.options)])
                or (question.query_seconds is not None
                    and (not isfinite(question.query_seconds) or question.query_seconds < 0))):
            raise ValueError(f'Invalid or duplicate question {question.id} in {annotation}')
        ids.add(question.id)
    return questions
