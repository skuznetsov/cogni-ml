"""Check the new task keys and page placement independently of the writer."""

import os
import re
import unittest

from k6_joint_holdout import cases, tasks
from p6_quality import chat


class JointHoldoutTest(unittest.TestCase):
    def test_answers_from_records(self):
        rows = list(cases())
        self.assertEqual(len(rows), 8)
        for family, records, _, kind, expected in rows:
            with self.subTest(family=family, records=records):
                if family == 'setup':
                    time = re.search(r'(\d\d):(\d\d)', records[0])
                    minutes = int(time[1]) * 60 + int(time[2])
                    lead = int(re.search(r'(\d+) minutes', records[1])[1])
                    h, m = divmod((minutes - lead) % 1440, 60)
                    self.assertEqual((kind, expected), ('literal', f'{h:02}:{m:02}'))
                elif family == 'manifest':
                    batch = re.search(r'lot (\w+)', records[0])[1]
                    self.assertIn('lot ' + batch, records[1])
                    self.assertNotIn('lot ' + batch, records[2])
                    codes = [int(x) for x in re.findall(r'\b\d+\b', records[1])]
                    self.assertEqual((kind, expected), ('list', [codes[-1], codes[0]]))
                elif family == 'permit':
                    group = re.search(r'team (\w+)', records[0])[1]
                    self.assertIn('team ' + group, records[1])
                    self.assertNotIn('team ' + group, records[2])
                    self.assertEqual((kind, expected), ('literal', records[1].split()[-1].rstrip('.')))
                else:
                    self.assertEqual(family, 'dispatch')
                    dock = re.search(r'dock (\w+)', records[1])[1]
                    rate = int(re.search(r'(\d+) credits', records[0])[1])
                    self.assertEqual((kind, expected), ('json', {'dock': dock, 'rate': rate}))

    @unittest.skipUnless(os.environ.get('DORY2_TOKENIZER'), 'requires the Dory2 tokenizer')
    def test_evidence_is_on_disjoint_cold_pages(self):
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(os.environ['DORY2_TOKENIZER'])
        data = list(tasks(tokenizer))
        self.assertEqual(len({t['id'] for t in data}), 8)
        for task in data:
            text = chat(task['prompt'])
            encoded = tokenizer.encode(text, add_special_tokens=False)
            used = set()
            for fact in task['evidence']:
                self.assertEqual(text.count(fact), 1)
                start = text.index(fact)
                tokens = [i for i, (left, right) in enumerate(encoded.offsets)
                          if left < start + len(fact) and right > start]
                self.assertLess(max(tokens), len(encoded.ids) - 1024)
                pages = {i // 64 for i in tokens}
                self.assertTrue(used.isdisjoint(pages))
                used.update(pages)


if __name__ == '__main__':
    unittest.main()
