"""Freeze linked facts on separate 64-token cold pages for joint KV selection."""

import argparse
from pathlib import Path

from p6_quality import write_tasks
from p6_tasks import _filler, _token_count


def cases():
    for room, start, lead, other, expected in (
            ('Elm', '19:05', 45, '19:10', '18:20'),
            ('Cedar', '00:12', 35, '00:17', '23:37')):
        yield 'setup', (
            f'The approved start for the {room} session is {start}.',
            f'Setup in {room} starts exactly {lead} minutes before the approved start.',
            f'The proposed change of the {room} start to {other} was rejected.',
        ), f'When does setup in {room} begin? Use a 24-hour clock. Return only HH:MM.', 'literal', expected

    for route, lot, codes, decoy, expected in (
            ('Tern', 'YK', '31, 83, 47', 'KY', [47, 31]),
            ('Swift', 'PG', '54, 62, 29', 'GP', [29, 54])):
        yield 'manifest', (
            f'The active manifest for the {route} route is lot {lot}.',
            f'The labels for lot {lot} in pickup order are {codes}.',
            f'The labels for lot {decoy} in pickup order are 78, 41, 36.',
        ), (f'For {route}, return the last label followed by the first in pickup order. '
            'Return only two comma-separated integers.'), 'list', expected

    for hall, team, code, other in (
            ('Coral', 'Maple', 'RW-52', 'Hazel'),
            ('Reed', 'Hazel', 'FT-84', 'Maple')):
        yield 'permit', (
            f'Only team {team} may unlock the {hall} hall.',
            f'The access card for team {team} carries permit {code}.',
            f'The access card for team {other} carries permit RC-49.',
        ), f'Which permit unlocks the {hall} hall? Return only the permit code.', 'literal', code

    for port, old, new, fee, expected in (
            ('Lime', 'A8', 'B3', 0, {'dock': 'B3', 'rate': 0}),
            ('Dune', 'S4', 'M9', 21, {'dock': 'M9', 'rate': 21})):
        yield 'dispatch', (
            f'The {port} shuttle uses dock {old}. Its rate is {fee} credits.',
            f'A signed order for {port} changes only the shuttle departure to dock {new}.',
            f'A draft rate of 17 credits for {port} has not been approved.',
        ), (f'Give the current approved dock and rate for {port}. '
            'Return only a JSON object with keys "dock" (string) and "rate" (integer).'), 'json', expected


def tasks(tokenizer):
    for index, (family, facts, question, kind, expected) in enumerate(cases()):
        label = f'joint_{family}_{index % 2 + 1}'
        lines = ['Use the active records below. Ignore unrelated archived journal entries.']
        # Distribute facts across cold pages. Alternate the distance to the question.
        for target, line in zip((110, 540, 938, 2250 + 810 * (index % 2)), (*facts, question)):
            while _token_count(tokenizer, '\n'.join(lines)) < target:
                lines.append(_filler(label, len(lines), 'en'))
            lines.append(line)
        yield dict(id=label, family=family, language='en', prompt='\n'.join(lines),
                   evidence=list(facts), expected=expected, kind=kind, max_new=48)


if __name__ == '__main__':
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('tokenizer', type=Path)
    args = parser.parse_args()
    codec = Tokenizer.from_file(str(args.tokenizer))
    write_tasks(args.directory, codec, args.tokenizer, list(tasks(codec)))
