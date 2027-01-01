import unittest

from k6_split_transfer import summarize


def record(case, early, joint, split, late):
    def step(i):
        return {arm: [errors[i]] + [0] * 8 for arm, errors in (
            ('k46-out', late), ('k46-early', early), ('k46-early-joint', joint),
            ('k46-split', split), ('all-16', [0] * len(late)))}
    return dict(id=case, prompt_sha256='hash-' + case,
                held_out=[step(i) for i in range(len(late))])


class SplitTransferTest(unittest.TestCase):
    def test_gate_and_seed_displacement_have_opposite_signs(self):
        rows = [record('a', [5], [4], [3], [2]),
                record('b', [3], [2], [3], [2])]
        result = summarize(rows)
        self.assertEqual(result['decisions'], 2)
        self.assertEqual(result['sse']['k46-split'], 6)
        pairs = result['comparisons']
        self.assertEqual(pairs['split_vs_early']['delta_percent'], -25)
        self.assertEqual(pairs['split_vs_late']['delta_percent'], 50)
        self.assertEqual(pairs['split_vs_early_joint']['better'], 1)
        self.assertEqual(pairs['split_vs_early_joint']['worse'], 1)
        self.assertEqual(pairs['split_vs_early_joint']['leave_one_out_percent'], [-25, 50])

    def test_short_prefix_and_zero_error(self):
        row = record('a', [0] * 9, [0] * 9, [0] * 8 + [99], [0] * 9)
        result = summarize([row], limit=8)
        self.assertEqual(result['decisions'], 8)
        self.assertEqual(result['sse']['k46-split'], 0)
        self.assertIsNone(result['comparisons']['split_vs_early']['delta_percent'])
        self.assertIsNone(result['comparisons']['split_vs_late']['leave_one_out_percent'])

    def test_deduplicate_by_both_id_and_tokens(self):
        row = record('a', [1], [2], [3], [4])
        for change in ({'id': 'b'}, {'prompt_sha256': 'different'}):
            with self.assertRaises(ValueError):
                summarize([row, dict(row, **change)])

    def test_reject_empty_and_nonzero_control(self):
        with self.assertRaises(ValueError):
            summarize([])
        row = record('a', [1], [2], [3], [4])
        row['held_out'][0]['all-16'][0] = 1
        with self.assertRaises(ValueError):
            summarize([row])

    def test_same_histories_on_both_sides_of_eight_decisions(self):
        from k6_split_transfer import report

        equal = [1] * 10
        short = record('short', [1], [1], [1000], [1])
        long = record('long', equal, equal, [2] * 8 + [0, 0], equal)
        result = report([long, short])
        self.assertEqual(result['full']['decisions'], 11)
        self.assertEqual(result['first_eight']['decisions'], 9)
        start, rest = result['paired_first_eight'], result['paired_after_eight']
        for part, decisions, delta in ((start, 8, 100), (rest, 2, -100)):
            self.assertEqual(part['prompts'], 1)
            self.assertEqual(part['decisions'], decisions)
            self.assertEqual(part['comparisons']['split_vs_late']['delta_percent'], delta)
        self.assertNotIn('paired_after_eight', report([short]))
        self.assertEqual(set(report([short], first_eight=True)), {'first_eight'})
