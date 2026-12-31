"""CPU tests for exact joint mixed-KV prefix refinement."""

from __future__ import annotations

import unittest

import numpy as np

from kv_mix import allocate, block_costs
from kv_mix_joint import _JointModel, refine
from kv_residual import attention


def _fixture(cold: int = 32, steps: int = 2, seed: int = 811) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, ...]]:
    rng = np.random.default_rng(seed)
    kv = rng.normal(0.0, 0.55, (cold + steps + 3, 2, 8, 128)).astype(np.float16)
    q = rng.normal(0.0, 0.18, (steps, 24, 128)).astype(np.float32)
    base = kv[:cold].copy()
    p4 = (base.astype(np.float32) + rng.normal(0.0, 0.11, base.shape)).astype(np.float16)
    p6 = (base.astype(np.float32) + rng.normal(0.0, 0.045, base.shape)).astype(np.float16)
    p8 = base.copy()
    for candidate in (p4, p6):
        candidate[0] = base[0]
    return q, kv, (p4, p6, p8)


def _materialize(kv: np.ndarray, decoded: tuple[np.ndarray, ...], plan: np.ndarray) -> np.ndarray:
    out = kv.copy()
    for head in range(8):
        for block in range(plan.shape[1]):
            rows = slice(block * 32, (block + 1) * 32)
            for side in range(2):
                level = (int(plan[head, block, side]) - 4) // 2
                out[rows, side, head] = decoded[level][rows, side, head]
    return out


def _sse(q: np.ndarray, kv: np.ndarray, decoded: tuple[np.ndarray, ...], plan: np.ndarray) -> float:
    reference = attention(q, kv)
    candidate = attention(q, _materialize(kv, decoded, plan))
    return float(np.sum((candidate - reference) ** 2))


class KVMixJointTests(unittest.TestCase):
    def test_joint_objective_matches_brute_force_for_paired_key_value_choices(self):
        q, kv, decoded = _fixture(cold=32, steps=2)
        model = _JointModel(q, kv, decoded)
        plans = []
        for key_bits in (4, 6, 8):
            for value_bits in (4, 6, 8):
                plan = np.full((8, 1, 2), 4, dtype=np.uint8)
                plan[0, 0, 0] = key_bits
                plan[0, 0, 1] = value_bits
                plans.append(plan)

        brute = []
        for plan in plans:
            expected = _sse(q, kv, decoded, plan)
            measured = model.score(plan)
            self.assertAlmostEqual(measured, expected, delta=max(1e-12, expected * 2e-12))
            brute.append(expected)
        self.assertEqual(len(brute), 9)
        self.assertTrue(np.isfinite(brute).all())

    def test_refine_is_deterministic_monotone_and_within_cap(self):
        q, kv, decoded = _fixture(cold=64, steps=2, seed=911)
        units = 4
        initial = allocate(block_costs(q, kv, decoded), units)
        before = initial.copy()
        baseline_sse = _sse(q, kv, decoded, initial)

        result = refine(q, kv, decoded, initial, units, rounds=2)
        repeated = refine(q, kv, decoded, initial, units, rounds=2)

        np.testing.assert_array_equal(initial, before)
        np.testing.assert_array_equal(result, repeated)
        self.assertEqual(result.dtype, np.uint8)
        self.assertEqual(result.shape, (8, 2, 2))
        self.assertTrue(np.isin(result, (4, 6, 8)).all())
        self.assertLessEqual(int(((result.astype(np.int16) - 4) // 2).sum()), units)
        self.assertLessEqual(_sse(q, kv, decoded, result), baseline_sse + 1e-11)

    def test_cross_head_swap_can_trade_a_locally_useful_upgrade(self):
        rng = np.random.default_rng(1221)
        cold, steps = 32, 1
        kv = rng.normal(0.0, 0.5, (cold + 2, 2, 8, 128)).astype(np.float16)
        q = rng.normal(0.0, 0.2, (steps, 24, 128)).astype(np.float32)
        p4, p6, p8 = (kv[:cold].copy() for _ in range(3))
        original = kv[:cold].astype(np.float32)
        p4[:, 0, 0] = (original[:, 0, 0] + rng.normal(0.0, 0.08, (cold, 128))).astype(np.float16)
        p6[:, 0, 0] = (original[:, 0, 0] + rng.normal(0.0, 0.055, (cold, 128))).astype(np.float16)
        p4[:, 0, 1] = (original[:, 0, 1] + rng.normal(0.0, 0.8, (cold, 128))).astype(np.float16)
        p6[:, 0, 1] = (original[:, 0, 1] + rng.normal(0.0, 0.025, (cold, 128))).astype(np.float16)
        p4[0] = kv[0]
        p6[0] = kv[0]
        decoded = (p4, p6, p8)
        plan = np.full((8, 1, 2), 4, dtype=np.uint8)
        plan[0, 0, 0] = 6
        before = _sse(q, kv, decoded, plan)

        result = refine(q, kv, decoded, plan, 1, rounds=1)

        self.assertEqual(int(result[0, 0, 0]), 4)
        self.assertEqual(int(result[1, 0, 0]), 6)
        self.assertLess(_sse(q, kv, decoded, result), before)
        self.assertEqual(int(((result.astype(np.int16) - 4) // 2).sum()), 1)

    def test_zero_unit_p4_visit_returns_unchanged_copy(self):
        q, kv, decoded = _fixture(cold=32, steps=2, seed=991)
        plan = np.full((8, 1, 2), 4, dtype=np.uint8)
        result = refine(q, kv, decoded, plan, 0)
        np.testing.assert_array_equal(result, plan)
        self.assertIsNot(result, plan)

    def test_rejects_plan_over_cap(self):
        q, kv, decoded = _fixture(cold=32, steps=2, seed=1001)
        plan = np.full((8, 1, 2), 4, dtype=np.uint8)
        plan[0, 0, 0] = 6
        with self.assertRaises(ValueError):
            refine(q, kv, decoded, plan, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
