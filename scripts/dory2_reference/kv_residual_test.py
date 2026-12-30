"""CPU checks for the cross-loop Dory2 attention experiment."""

import itertools
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from kv_residual import attention, choose, fit, head_sse, matched, report, size_per_vector


class ResidualTests(unittest.TestCase):
    def test_causal_gqa(self):
        rng = np.random.default_rng(118)
        kv = rng.normal(size=(29, 2, 8, 128)).astype(np.float16)
        kv[-1, 1, :, 0] = 3000
        q = rng.normal(size=(3, 24, 128)).astype(np.float32)
        got = attention(q, kv)
        for t, h in itertools.product(range(3), range(24)):
            src = kv[:27 + t, :, h // 3, :].astype(np.float64)
            logits = src[:, 0] @ q[t, h] / np.sqrt(128)
            weights = np.exp(logits - logits.max())
            np.testing.assert_allclose(got[t, h], weights @ src[:, 1] / weights.sum(), atol=1e-12)
        with self.assertRaises(ValueError):
            attention(q, kv[:1])
        kv[0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            attention(q, kv)

    def test_error_is_additive_by_kv_head(self):
        a = np.zeros((4, 24, 128))
        b = a.copy()
        b[3, 5, 0] = 9
        b[0, 6, 5] = 3
        self.assertEqual(head_sse(a, b), [0, 81, 9, 0, 0, 0, 0, 0])

    def test_exact_discrete_budget(self):
        arms = {'p8': (10, [2, 2, 2]), 'p2': (4, [7, 5, 4]),
                'p4': (7, [2, 5, 6]), 'fp16': (15, [0, 0, 0])}
        for budget in (0, 1, 5, 6, 9, 17):
            choices = itertools.product(arms, repeat=3)
            costs = [(sum(arms[m][0] for m in combo), sum(arms[m][1][i] for i, m in enumerate(combo)))
                     for combo in choices]
            expected = min(row for row in costs if row[1] <= budget)
            cost, error, modes = choose(arms, budget)
            self.assertEqual((cost, error), expected)
            self.assertEqual(len(modes), 3)
        with self.assertRaises(ValueError):
            choose({'p2': (4, [9])}, 1)

    def test_held_out_uses_frozen_map(self):
        fit = {'p8': (100, [1., 1.]), 'p2': (30, [.5, 50.]), 'fp16': (160, [0., 0.])}
        held = {'p8': (110, [1., 1.]), 'p2': (30, [5., .1]), 'fp16': (160, [0., 0.])}
        modes = choose(fit, sum(fit['p8'][1]))[2]
        self.assertEqual(tuple(modes), ('p2', 'p8'))
        self.assertEqual(matched(held, modes), (140, 6., False))
        self.assertEqual(matched(held, ('p8', 'p8')), (220, 2., True))

    def test_native_size_and_exception_layout(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'payload'
            for mode, width in [('p8', 144), ('p8', 160), ('p2x0', 40), ('p3x4', 68), ('p4x32', 168)]:
                path.write_bytes(bytes(width * 16 * 2))
                self.assertEqual(size_per_vector(mode, path, 2), width)
                with path.open('ab') as f:
                    f.write(b'!')
                with self.assertRaises(ValueError):
                    size_per_vector(mode, path, 2)

    def test_map_cost_fallback_and_disjoint_prompts(self):
        def fixture(ids, targets):
            slots = {}
            for slot in range(2, 8):
                p8 = 144 if slot <= 4 else 160
                arms = {'p8': (p8, [1.] * 8), 'fp16': (256, [0.] * 8)}
                if slot in targets:
                    arms['p2x0'] = (40, [.5] + [100.] * 7)
                slots[str(slot)] = dict(energy=1., arms=arms)
            return dict(fixture='f' + ids, ids=ids, cold=3072, steps=16, targets=targets, slots=slots)

        for targets in [(2, 3, 4), (5, 6, 7)]:
            a, b = fixture('a', targets), fixture('b', targets)
            policy = fit([a])
            other = fixture('c', tuple(i for i in range(2, 8) if i not in targets))
            with self.assertRaises(ValueError):
                fit([a, other])
            with self.assertRaises(ValueError):
                report(other, policy)
            with self.assertRaises(ValueError):
                fit([a, dict(a, fixture='alias')])
            self.assertFalse(report(dict(a, fixture='alias'), policy)['held_out'])
            out = report(b, policy)
            self.assertTrue(out['held_out'])
            expected = (144 + 160) * 3 * 16 * 3072
            self.assertEqual(out['results']['p8']['cold_bytes'], expected)
            self.assertEqual(out['results']['p8']['total_bytes'], expected + 6 * 4096 * 1024)
            self.assertTrue(out['results']['frozen']['within_budget'])
            saved = 3 * ((a['slots'][str(targets[0])]['arms']['p8'][0] - 40) * 2 * 3072 - 8)
            self.assertEqual(out['results']['frozen']['cold_bytes'], expected - saved)
            b['slots'][str(targets[0])]['arms']['p2x0'][1][0] = 2.
            self.assertFalse(report(b, policy)['results']['frozen']['within_budget'])

    def test_exact_equality_and_uniform_tie(self):
        # Sequential binary64 accumulation can exceed a correctly rounded sum.
        errors = [.1] * 3 + [.3] * 5
        self.assertEqual(choose({'p8': (144, errors)}, math.fsum(errors))[0], 8 * 144)
        arms = {'p8': (144, [1., 1.]), 'small': (32, [.1, 9.]), 'large': (256, [0., 0.])}
        # The uniform path avoids a selector at the same payload size.
        arms['small'][1][0] = 1.5
        self.assertEqual(choose(arms, 2.)[2], ('p8', 'p8'))


if __name__ == '__main__':
    unittest.main()
