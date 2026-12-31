import tempfile
import unittest
from pathlib import Path

from p6_quality import (ARMS, answer, classify, collect, decode, dump, index_rows,
                        manifest, prompt_hash, review_id, score)


class QualityTest(unittest.TestCase):
    def test_exact_answer_rules(self):
        self.assertTrue(answer('integer', 10, '  +010\n'))
        self.assertFalse(answer('integer', 10, '10 or 12'))
        self.assertFalse(answer('integer', 10, '10.0'))
        self.assertFalse(answer('literal', 'AB', 'Ab'))
        self.assertTrue(answer('list', [3, 2], ' 3, 2'))
        self.assertFalse(answer('list', [3, 2], '2,3'))
        self.assertFalse(answer('list', [3, 2], '3, 2,'))
        self.assertTrue(answer('json', {'a': 1, 'b': [2]}, '{"b": [2], "a": 1}'))
        self.assertFalse(answer('json', {'a': 1}, '{"a":true}'))
        self.assertFalse(answer('json', {'a': 1}, '{"a":0,"a":1}'))
        self.assertFalse(answer('json', {'a': 1}, '{"a":1} trailing'))

    def test_pair_direction(self):
        self.assertEqual(classify(False, True), 'fixed')
        self.assertEqual(classify(True, False), 'introduced')
        self.assertEqual(classify(True, True), 'both_correct')
        self.assertEqual(classify(False, False), 'both_wrong')
        self.assertNotEqual(review_id('a', 'x'), review_id('b', 'x'))

    def test_stale_incomplete_or_duplicate_run(self):
        sample = dict(id='sample', ids=[1001] * 1025, max_new=3, eos=True, holdout=1)
        row = dict(sample, ids=[1002, 11], arm='p6', cold_rows=1, packed_cold_bytes=14976,
                   prompt_sha256=prompt_hash(sample['ids']), prompt_tokens=1025)
        self.assertEqual(index_rows([sample], [row], 'p6')['sample'], row)
        for change in [dict(prompt_sha256='x'), dict(prompt_tokens=3), dict(id='q'),
                       dict(arm='fp16'), dict(ids=[11, 2]), dict(ids=[1002]),
                       dict(ids=[]), dict(ids=[-1, 11]), dict(cold_rows=0),
                       dict(packed_cold_bytes=1), dict(eos=False), dict(holdout=0)]:
            with self.assertRaises(ValueError):
                index_rows([sample], [dict(row, **change)], 'p6')
        for wrong in ([], [row, row]):
            with self.assertRaises(ValueError):
                index_rows([sample], wrong, 'p6')

    def test_terminal_stop_only(self):
        class Tokens:
            def decode(self, ids, skip_special_tokens):
                self.last = ids
                return str(ids)
        self.assertEqual(decode(Tokens(), dict(ids=[7, 2], eos=True)), '[7]')
        self.assertEqual(decode(Tokens(), dict(ids=[7, 2], eos=False)), '[7, 2]')

    def test_blinded_candidates_share_one_grade_and_reject_changed_data(self):
        import json

        class Tokens:
            def decode(self, ids, skip_special_tokens):
                return str(ids[0])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / 'tokenizer.json'
            model.write_text('fixture')
            sample = dict(id='en_ferry_ramp_summary', ids=[1001] * 1025, max_new=3, eos=True, holdout=1)
            task = dict(id=sample['id'], family='rewrite', language='en', prompt='test',
                        kind='rubric', expected='1042')
            (root / 'inputs.jsonl').write_text(json.dumps(sample))
            (root / 'keys.jsonl').write_text(json.dumps(task))
            dump(root / 'manifest.json', manifest(root, model))
            for arm in ARMS:
                cold = int(arm == 'p6')
                row = dict(sample, ids=[1041 if arm == 'fp16' else 1042, 11],
                           arm=arm, cold_rows=cold, packed_cold_bytes=cold * 14976,
                           prompt_sha256=prompt_hash(sample['ids']), prompt_tokens=1025)
                (root / f'{arm}.jsonl').write_text(json.dumps(row))
            results, review = collect(root, Tokens(), model)
            self.assertEqual(len(review[0]['candidates']), 2)
            self.assertFalse(any(arm in json.dumps(review) for arm in ARMS))
            self.assertEqual(len(review[0]['fields']), 4)
            grades = {c['key']: dict(correct=c['text'] == '1042',
                                     fields=[True, c['text'] == '1042', True, True],
                                     reason='checked')
                      for c in review[0]['candidates']}
            for bad in ([True], [1] * 4, 'true'):
                with self.assertRaises(ValueError):
                    score(results, review, {k: dict(v, fields=bad) for k, v in grades.items()})
            for invalid in ({}, dict(grades, extra=False), dict.fromkeys(grades, 1)):
                with self.assertRaises(ValueError):
                    score(results, review, invalid)
            totals = score(results, review, grades)
            self.assertEqual(totals['all']['p6_vs']['fp16']['fixed'], 1)
            self.assertEqual(totals['prose']['p6_vs']['bf16']['both_correct'], 1)
            self.assertEqual(totals['all']['fp16_vs_bf16']['introduced'], 1)
            self.assertEqual(totals['prose_fields']['n'], 4)
            self.assertEqual(totals['prose_fields']['p6_vs']['fp16']['fixed'], 1)
            self.assertEqual(totals['prose_fields']['p6_vs']['fp16']['both_correct'], 3)
            model.write_text('changed')
            with self.assertRaises(ValueError):
                collect(root, Tokens(), model)
