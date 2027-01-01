"""Freeze twelve additional short-answer prompts before evaluating k46-tie."""

from pathlib import Path
import argparse

from p6_quality import write_tasks
from p6_tasks import _filler, _token_count


def cases():
    # The printed answers are independently keyed, including the distractors
    # and the change of day on the clock questions.
    for i, (room, start, delay, result) in enumerate([
            ('Juniper', 9, 27, '00:36'),
            ('Wren', 1426, 31, '00:17'),
            ('Aster', 675, 46, '12:01'),
            ('Mica', 1182, 53, '20:35')]):
        # Minutes since midnight, converted here only to render the input.
        stamp = f'{start // 60:02}:{start % 60:02}'
        evidence = (f'The {room} run was originally due at {stamp}.',
                    f'The signed order delays {room} by {delay} minutes.',
                    f'A draft delay of {delay + 6} minutes for {room} was rejected.')
        yield i, 'clock', evidence, (
            f'At what time is {room} now due? Apply only the signed order. '
            'Use a 24-hour clock. Return only HH:MM.'), 'literal', result

    for i, (exhibit, code, crates, expected) in enumerate([
            ('Orchid', 'JK', (28, 14, 43), [43, 28]),
            ('Lagoon', 'UD', (72, 83, 29), [29, 72]),
            ('Iron', 'PK', (61, 35, 22), [22, 61]),
            ('Copper', 'QV', (13, 91, 37), [37, 13])]):
        a, b, c = crates
        evidence = (f'Exhibit {exhibit} travels under booking {code}-F.',
                    f'Booking {code}-F lists crates {a}, {b}, {c} in loading order.',
                    f'Booking {code}-P instead lists crates {b}, {c}, {a}.')
        yield i, 'crates', evidence, (
            f'For {exhibit}, give the last crate number and then the first in loading order. '
            'Return only two integers separated by a comma.'), 'list', expected

    for i, (line, old, new, fare, expected) in enumerate([
            ('Saffron', 'W4', 'T3', 11, {'bay': 'T3', 'fare': 11}),
            ('Ruby', 'H7', 'M4', 23, {'bay': 'M4', 'fare': 23}),
            ('Onyx', 'L2', 'B6', 37, {'bay': 'B6', 'fare': 37}),
            ('Jade', 'A1', 'P5', 19, {'bay': 'P5', 'fare': 19})]):
        evidence = (f'The {line} coach departs from bay {old}. The fare is {fare} credits.',
                    f'An approved bulletin changes only the {line} departure bay to {new}.',
                    f'A request for a new {line} fare of {fare + 3} credits is pending.')
        yield i, 'coach', evidence, (
            f'Give the approved bay and fare for {line}. Ignore pending requests. '
            'Return only a JSON object with keys "bay" (string) and "fare" (integer).'), 'json', expected


def tasks(tokenizer):
    for i, family, facts, question, kind, expected in cases():
        label = f'tie_{family}_{i + 1}'
        chunks = ['Follow the current dispatch records. Archived journal notes are unrelated.']
        number = 0

        def pad(target):
            nonlocal number
            while _token_count(tokenizer, '\n'.join(chunks)) < target:
                chunks.append(_filler(label, number, 'en'))
                number += 1

        pad((90, 320, 600, 830)[i])
        chunks.extend(facts)
        pad((1720, 1910, 2240, 2580)[i])
        chunks.append(question)
        yield dict(id=label, family=family, language='en', prompt='\n'.join(chunks),
                   evidence=list(facts), expected=expected, kind=kind, max_new=48)


if __name__ == '__main__':
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('tokenizer', type=Path)
    args = parser.parse_args()
    codec = Tokenizer.from_file(str(args.tokenizer))
    data = list(tasks(codec))
    if len({x['id'] for x in data}) != 12:
        raise ValueError('expected twelve distinct holdout tasks')
    write_tasks(args.directory, codec, args.tokenizer, data)
