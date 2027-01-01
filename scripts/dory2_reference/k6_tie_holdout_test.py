"""Recover the new answer keys directly from each record set."""

from datetime import datetime, timedelta
import json
import re
import unittest

from k6_tie_holdout import cases
from p6_quality import answer


class TieHoldoutTest(unittest.TestCase):
    def test_derive_answers(self):
        seen = set()
        for index, family, facts, question, kind, expected in cases():
            self.assertNotIn((family, index), seen)
            seen.add((family, index))
            if family == 'clock':
                stamp = re.search(r'\d\d:\d\d', facts[0])[0]
                start = datetime.strptime(stamp, '%H:%M')
                delay = int(re.search(r'by (\d+) minutes', facts[1])[1])
                result = (start + timedelta(minutes=delay)).strftime('%H:%M')
            elif family == 'crates':
                code = re.search(r'booking (\w+-F)', facts[0])[1]
                self.assertIn(code, facts[1])
                self.assertNotIn(code, facts[2])
                numbers = re.findall(r'\d+', facts[1])
                result = f'{numbers[-1]}, {numbers[0]}'
            else:
                self.assertEqual(family, 'coach')
                bay = re.search(r'bay to (\w+)', facts[1])[1]
                fare = int(re.search(r'fare is (\d+)', facts[0])[1])
                result = json.dumps(dict(fare=fare, bay=bay))
            self.assertTrue(answer(kind, expected, result), question)
            self.assertFalse(answer(kind, expected, ''), question)
        self.assertEqual(seen, {(f, i) for f in ('clock', 'crates', 'coach') for i in range(4)})


if __name__ == '__main__':
    unittest.main()
