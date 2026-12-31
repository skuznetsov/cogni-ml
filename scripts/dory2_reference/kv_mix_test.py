import itertools
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from kv_mix import (BITS, CAP, FULL, PREFIX, allocate, block_costs, budget, choose,
                    digest, layout_bytes, prefix, projected_bytes)
from kv_residual import attention


class MixedBudgetTest(unittest.TestCase):
    def test_prefix_binds_calibration_and_excludes_future_rows(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            name = 'slot2.cal.q'
            queries = np.zeros((4, 24, 128), dtype='<f4')
            blob = queries.tobytes()
            (path/name).write_bytes(blob)
            meta = dict(calibration_steps=4, calibration_start=PREFIX-4,
                        calibration_dtype='float32', calibration_query_shape=[4, 24, 128],
                        artifacts_sha256={name: digest(blob)})
            rows = np.zeros((PREFIX+16, 2, 8, 128), dtype='<f2')
            src = SimpleNamespace(meta=meta, path=path, read=lambda slot: rows)
            kv, q, stamp = prefix(src, 2, 2)
            self.assertEqual((len(kv), len(q)), (PREFIX, 2))
            rows[PREFIX:] = 1
            self.assertEqual(prefix(src, 2, 2)[2], stamp)
            rows[PREFIX-1] = 1
            self.assertNotEqual(prefix(src, 2, 2)[2], stamp)
            rows[PREFIX-1] = 0
            queries[-1, 0, 1] = 1
            (path/name).write_bytes(queries.tobytes())
            with self.assertRaisesRegex(ValueError, 'Checksum'):
                prefix(src, 2, 2)
            meta['artifacts_sha256'][name] = digest(queries.tobytes())
            self.assertNotEqual(prefix(src, 2, 2)[2], stamp)
            meta['calibration_start'] += 1
            with self.assertRaisesRegex(ValueError, 'span'):
                prefix(src, 2, 2)

    def test_ceiling_includes_directory_header_lut_and_hot_rows(self):
        self.assertEqual(budget(3072), 409)
        self.assertEqual(budget(FULL), 34830)
        self.assertEqual(projected_bytes(), 3221192704)
        self.assertLessEqual(projected_bytes(), CAP)
        self.assertGreater(projected_bytes(budget(FULL)+1), CAP)
        self.assertEqual(layout_bytes(32, 0), 4096 + 16*(4 + 32*76))
        for rows in (0, 1, 3073, FULL + 32):
            with self.assertRaises(ValueError):
                budget(rows)

    def test_exact_choice_including_nonconvex_and_unused_budget(self):
        rng = np.random.default_rng(131)
        for n in (1, 4, 6, 6, 6, 6):
            costs = rng.integers(1, 50, size=(n, 3)).astype(float)
            for units in range(2*n+1):
                plan = allocate(costs, units)
                used = (plan.astype(int)-4)//2
                self.assertLessEqual(used.sum(), units)
                expected = min(sum(costs[i, k] for i, k in enumerate(arm))
                               for arm in itertools.product(range(3), repeat=n) if sum(arm) <= units)
                self.assertEqual(costs[np.arange(n), used].sum(), expected)
        np.testing.assert_array_equal(allocate(np.array([[10., 20., 0.], [4., 2., 0.]]), 2), [8, 4])
        np.testing.assert_array_equal(allocate(np.ones((3, 3)), 4), [4, 4, 4])
        for bad in (np.nan, np.inf, -1.):
            with self.assertRaises(ValueError):
                allocate(np.array([[0., bad, 0.]]), 1)

    def test_isolated_change_matches_full_causal_attention(self):
        rng = np.random.default_rng(41)
        kv = rng.normal(size=(70, 2, 8, 128)).astype('<f2')
        q = rng.normal(size=(4, 24, 128)).astype('<f4')
        decoded = [kv[:64].copy() for _ in BITS]
        for a in decoded:
            a += rng.normal(0, .13, size=a.shape).astype('<f2')
        costs = block_costs(q, kv, decoded)
        ref = attention(q, kv)
        for h, b, side, idx in [(0, 1, 0, 2), (7, 0, 1, 1), (4, 0, 0, 0)]:
            x = kv.copy()
            loc = (slice(b*32, (b+1)*32), side, h)
            x[loc] = decoded[idx][loc]
            expected = ((attention(q, x)-ref)**2).sum()
            self.assertAlmostEqual(costs[h, b, side, idx], expected, places=11)
        row_cost = block_costs(q, kv, decoded, block=1)
        for h, row, side, idx in [(4, 12, 1, 0), (6, 63, 0, 2)]:
            x = kv.copy()
            x[row, side, h] = decoded[idx][row, side, h]
            expected = ((attention(q, x)-ref)**2).sum()
            self.assertAlmostEqual(row_cost[h, row, side, idx], expected, places=11)
        plan = np.full((8, 2, 2), 4, dtype=np.uint8)
        plan[0, 1, 0], plan[7, 0, 1] = 8, 6
        x = choose(decoded, plan)
        np.testing.assert_array_equal(x[32:, 0, 0], decoded[2][32:, 0, 0])
        np.testing.assert_array_equal(x[:32, 1, 7], decoded[1][:32, 1, 7])
        with self.assertRaises(ValueError):
            block_costs(q, kv[:66], decoded)


if __name__ == '__main__':
    unittest.main()
