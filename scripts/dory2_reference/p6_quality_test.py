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

    def test_native_cold_payload_includes_padding_and_slot_widths(self):
        sample = dict(id='sample', ids=[1001] * 1089, max_new=3, eos=True, holdout=1)
        row = dict(sample, ids=[42, 11], prompt_tokens=1089, cold_rows=65,
                   prompt_sha256=prompt_hash(sample['ids']))
        k6 = dict(row, arm='k6', packed_cold_bytes=2 * 9 * 8 * 13824)
        p8 = dict(row, arm='p8-tail', compact_slots=7, packed_cold_bytes=65 * (7 * 2304 + 2 * 2560))
        for run in (k6, p8):
            arm = run['arm']
            self.assertEqual(index_rows([sample], [run], arm)['sample'], run)
            for change in (dict(packed_cold_bytes=65 * 9 * 1728), dict(cold_rows=64)):
                with self.assertRaises(ValueError):
                    index_rows([sample], [dict(run, **change)], arm)
        no_decode = dict(sample, holdout=0, max_new=1)
        with self.assertRaises(ValueError):
            index_rows([no_decode], [dict(k6, holdout=0, max_new=1, ids=[11])], 'k6')
        for count in (8, -1, 10, True, None):
            with self.assertRaises(ValueError):
                index_rows([sample], [dict(p8, compact_slots=count)], 'p8-tail')

    def test_sink_is_excluded_and_tail_counts_match_payload(self):
        sample = dict(id='sample', ids=[1001] * 1026, max_new=3, eos=True, holdout=1)
        for arm, sink in [('tail', 0), ('sink', 1)]:
            heads = (2 - sink) * 9 * 16
            row = dict(sample, arm=arm, ids=[42, 11], prompt_tokens=1026,
                       prompt_sha256=prompt_hash(sample['ids']), cold_rows=2 - sink,
                       sink_rows=sink, tail_exceptions=5, packed_cold_bytes=heads * 106 + 15)
            self.assertEqual(index_rows([sample], [row], arm)['sample'], row)
            for change in [dict(sink_rows=1 - sink), dict(cold_rows=0),
                           dict(tail_exceptions=True), dict(tail_exceptions=4),
                           dict(tail_exceptions=-1, packed_cold_bytes=heads * 106 - 3),
                           dict(tail_exceptions=heads * 129, packed_cold_bytes=heads * (106 + 387)),
                           dict(packed_cold_bytes=heads * 104 + 15)]:
                with self.assertRaises(ValueError):
                    index_rows([sample], [dict(row, **change)], arm)

    def test_five_way_pairs_and_fact_grades(self):
        from p6_quality import TAIL_ARMS
        fields = [True] * 4
        outputs = {arm: dict(key=str(i % 2), text=str(i % 2), stopped=True)
                   for i, arm in enumerate(TAIL_ARMS)}
        review = [dict(fields=fields, candidates=[dict(key='0'), dict(key='1')])]
        grades = {str(i): dict(correct=bool(i), fields=[bool(i)] + fields[1:], reason='checked')
                  for i in (0, 1)}
        row = dict(kind='rubric', language='en', outputs=outputs)
        totals = score([row], review, grades, TAIL_ARMS)
        self.assertEqual(totals['all']['tail_vs']['p6']['fixed'], 1)
        self.assertEqual(totals['all']['sink_vs']['tail']['introduced'], 1)
        self.assertEqual(totals['all']['sink_vs']['fp16']['introduced'], 1)
        self.assertEqual(totals['all']['sink_vs']['bf16']['both_wrong'], 1)
        self.assertEqual(totals['all']['tail_text_changes']['fp16'], 0)
        self.assertEqual(totals['prose_fields']['sink_vs']['tail']['both_correct'], 3)
        self.assertEqual(totals['prose_fields']['sink_vs']['tail']['introduced'], 1)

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
