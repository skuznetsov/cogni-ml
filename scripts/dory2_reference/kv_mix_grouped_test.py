import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import kv_mix_codec as codec
from kv_mix import (BITS, CAP, COLD, FULL, HOT, PAGE, SLOTS, budget, choose,
                    digest, layout_bytes, score)
from kv_mix_grouped import (allocate_visits, group_order, permute, permute_fits,
                            pooled_bytes, validate_order)
from kv_residual import attention


class GroupedMixTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(132)
        self.order = group_order(self.rng.choice(BITS, size=(8, 64, 2)))

    def test_permutation_preserves_post_rope_attention_and_ablation_pairs(self):
        x = self.rng.normal(size=(72, 2, 8, 128)).astype('<f2')
        q = self.rng.normal(size=(6, 24, 128)).astype('<f4')
        y = permute(x, self.order)
        np.testing.assert_array_equal(y[0], x[0])
        np.testing.assert_array_equal(y[64:], x[64:])
        for h in range(8):
            np.testing.assert_array_equal(y[:64, :, h], x[self.order[h], :, h])
        np.testing.assert_allclose(attention(q, x), attention(q, y), rtol=1e-11, atol=1e-13)
        y[:64, 1] = x[:64, 1]
        self.assertGreater(np.linalg.norm(attention(q, x)-attention(q, y)), 1.)

    def test_lexicographic_pairs_are_stable_and_invalid_orders_fail(self):
        pairs = self.rng.choice(BITS, size=(8, 64, 2))
        order = group_order(pairs)
        for h in range(8):
            self.assertEqual(list(order[h]), [0]+sorted(range(1, 64), key=lambda i: tuple(pairs[h, i])))
        for i, j in ((0, 1), (2, 3)):
            bad = order.copy()
            if i:
                bad[0, i] = bad[0, j]
            else:
                bad[0, [i, j]] = bad[0, [j, i]]
            with self.assertRaises(ValueError):
                validate_order(bad, 64)
        with self.assertRaises(ValueError):
            validate_order(order[:, :-1], 64)
        with self.assertRaises(ValueError):
            group_order(pairs + 1)

    def test_reordered_codes_match_fresh_quantization_and_decoded_selection(self):
        x = self.rng.normal(size=(64, 2, 8, 128)).astype('<f2')
        fits = codec.fit(x)
        grouped = permute(x, self.order)
        plan = self.rng.choice(BITS, size=(8, 2, 2)).astype('u1')
        blob = codec.encode(grouped, permute_fits(fits, self.order), plan)
        self.assertEqual(blob, codec.encode(grouped, codec.fit(grouped), plan))
        decoded = [permute(codec.reconstruct(x, fits[b], b), self.order) for b in BITS]
        np.testing.assert_array_equal(codec.decode(blob, 64), choose(decoded, plan))

    def test_per_visit_cap_cannot_be_spent_on_a_different_visit(self):
        costs = np.array([[[5., 2., 0.]], [[1., 0.5, 0.]]])
        np.testing.assert_array_equal(allocate_visits(costs, 1, pooled=False), [[6], [6]])
        np.testing.assert_array_equal(allocate_visits(costs, 1, pooled=True), [[8], [4]])

    def test_scoring_rejects_stale_projection_and_budget_transfers_before_reading_queries(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            lut = codec.LUT.astype('<f4').tobytes()
            (folder/'mix.lut').write_bytes(lut)
            units = [budget(COLD)] * len(SLOTS)
            units[0] -= 1
            units[1] += 1
            slots = {i: dict(records=dict(mix=dict(units=u), grouped=dict(units=budget(COLD))))
                     for i, u in enumerate(units)}
            meta = dict(format='mixed-32-v1', lut=digest(lut), pooled_units=sum(units), slots=slots)
            for planner, drift, error in [('grouped', 1, 'Stale pooled budget'),
                                          ('grouped-local', 0, 'Over-budget visit'),
                                          ('joint', 0, 'Over-budget refinement')]:
                meta.update(planner=planner, projected_bytes=pooled_bytes(units)+drift)
                (folder/'fit.json').write_text(json.dumps(meta))
                with self.assertRaisesRegex(ValueError, error):
                    score(None, folder)

    def test_pooled_budget_includes_independently_rounded_buffers(self):
        units = [0, 280, 499, 627, 474, 543, 435, 391, 432]
        self.assertEqual(sum(units), len(SLOTS)*budget(COLD))
        expected = PAGE + sum(HOT*4096 + ((layout_bytes(FULL, u*85)+PAGE-1)//PAGE)*PAGE
                              for u in units)
        self.assertEqual(pooled_bytes(units), expected)
        self.assertLessEqual(expected, CAP)
        for bad in (units[:-1], [budget(COLD)+1]*9, [-1]+units[1:],
                    [3073]+[0]*8, [1.5]*9, [True]*9):
            with self.assertRaises(ValueError):
                pooled_bytes(bad)


if __name__ == '__main__':
    unittest.main()
