"""CPU falsifiers for exact GDP V block selection and Q4_K row splicing."""
from __future__ import annotations

from itertools import product
import unittest

import numpy as np

import gdp_block_solver as solver


def direct_score(records, chosen):
    """Recompute the objective from retained fixture arrays, not normal equations."""
    per_record = []
    for base, deltas, target in records:
        error = base.astype(np.float64) - target.astype(np.float64)
        for group, alternative in enumerate(chosen):
            if alternative:
                error += deltas[group, alternative - 1].astype(np.float64)
        target64 = target.astype(np.float64)
        per_record.append(float(np.sum(error * error, dtype=np.float64)
                                 / np.sum(target64 * target64, dtype=np.float64)))
    return float(np.mean(per_record))


class GDPBlockSolverTests(unittest.TestCase):
    def test_block_search_matches_brute_force_and_direct_scores(self):
        rng = np.random.default_rng(2901)
        records = []
        objective = solver.BlockObjective(alternatives=2)
        for rows in (2, 1):
            target = rng.normal(size=(rows, solver.WIDTH)).astype(np.float32)
            base = (target + np.float32(0.12) * rng.normal(
                size=(rows, solver.WIDTH)).astype(np.float32)).astype(np.float32)
            deltas = (np.float32(0.08) * rng.normal(
                size=(solver.GROUPS, 1, rows, solver.WIDTH)).astype(np.float32)).astype(np.float32)
            records.append((base, deltas, target))
            objective.add(base, deltas, target)

        candidates = [(direct_score(records, list(choice)), list(choice))
                      for choice in product(range(2), repeat=solver.GROUPS)]
        expected_score, expected_choice = min(candidates, key=lambda item: (item[0], item[1]))
        chosen, score = objective.solve()
        self.assertEqual(chosen, expected_choice)
        self.assertAlmostEqual(score, expected_score, delta=1e-12)
        self.assertAlmostEqual(objective.score(chosen), direct_score(records, chosen), delta=1e-12)

    def test_coupled_groups_defeat_independent_choices_and_penalty_is_explicit(self):
        target = np.zeros((1, solver.WIDTH), dtype=np.float32)
        target[0, 0] = 1.0
        base = np.zeros_like(target)
        deltas = np.zeros((solver.GROUPS, 1, 1, solver.WIDTH), dtype=np.float32)
        deltas[0, 0, 0, 0] = np.float32(0.8)
        deltas[1, 0, 0, 0] = np.float32(0.8)
        objective = solver.BlockObjective(2).add(base, deltas, target)

        group_zero_alone = [1, 0, 0, 0, 0, 0, 0, 0]
        group_one_alone = [0, 1, 0, 0, 0, 0, 0, 0]
        both = [1, 1, 0, 0, 0, 0, 0, 0]
        self.assertAlmostEqual(objective.score(group_zero_alone), 0.04, delta=1e-7)
        self.assertAlmostEqual(objective.score(group_one_alone), 0.04, delta=1e-7)
        self.assertAlmostEqual(objective.score(both), 0.36, delta=1e-7)

        chosen, score = objective.solve()
        self.assertEqual(chosen, group_one_alone)  # first lexicographic global minimizer
        self.assertAlmostEqual(score, 0.04, delta=1e-7)
        penalized, penalized_score = objective.solve(penalty=1.0)
        self.assertEqual(penalized, [0] * solver.GROUPS)
        self.assertAlmostEqual(penalized_score, 1.0, delta=1e-7)
        self.assertAlmostEqual(objective.score(penalized), 1.0, delta=1e-7)

    def test_each_prompt_visit_has_equal_normalized_weight(self):
        first_target = np.zeros((1, solver.WIDTH), dtype=np.float32)
        first_target[0, 0] = 1.0
        first_base = np.zeros_like(first_target)
        second_target = np.zeros_like(first_target)
        second_target[0, 0] = 100.0
        second_base = second_target.copy()
        zero_deltas = np.zeros((solver.GROUPS, 1, 1, solver.WIDTH), dtype=np.float32)

        objective = solver.BlockObjective(2)
        objective.add(first_base, zero_deltas, first_target)  # logical visit 0
        objective.add(second_base, zero_deltas, second_target)  # logical visit 1
        self.assertAlmostEqual(objective.score([0] * solver.GROUPS), 0.5, delta=1e-12)

        objective.add(first_base, zero_deltas, first_target)  # another prompt/visit record
        self.assertAlmostEqual(objective.score([0] * solver.GROUPS), 2.0 / 3.0, delta=1e-12)

    def test_p5_search_is_exhaustive_and_ties_choose_base(self):
        target = np.ones((1, solver.WIDTH), dtype=np.float32)
        base = target.copy()
        deltas = np.zeros((solver.GROUPS, 4, 1, solver.WIDTH), dtype=np.float32)
        objective = solver.BlockObjective(5).add(base, deltas, target)
        chosen, score = objective.solve()
        self.assertEqual(chosen, [0] * solver.GROUPS)
        self.assertEqual(score, 0.0)

        # The only zero-error assignment is the final lexicographic P**8
        # candidate. This makes an incomplete search return a worse score.
        target = np.zeros((1, solver.WIDTH), dtype=np.float32)
        target[0, 0] = 1.0
        base = np.zeros_like(target)
        base[0, 0] = 9.0
        deltas = np.zeros((solver.GROUPS, 4, 1, solver.WIDTH), dtype=np.float32)
        deltas[:, 3, 0, 0] = -1.0
        objective = solver.BlockObjective(5).add(base, deltas, target)
        chosen, score = objective.solve()
        self.assertEqual(chosen, [4] * solver.GROUPS)
        self.assertEqual(score, 0.0)

    def test_bad_shapes_choices_and_nonfinite_inputs_are_rejected(self):
        for alternatives in (True, 1, 6, 2.0):
            with self.assertRaises(ValueError):
                solver.BlockObjective(alternatives)

        objective = solver.BlockObjective(3)
        target = np.ones((1, solver.WIDTH), dtype=np.float32)
        base = target.copy()
        deltas = np.zeros((solver.GROUPS, 2, 1, solver.WIDTH), dtype=np.float32)
        with self.assertRaises(ValueError):
            objective.add(base[:, :-1], deltas, target)
        with self.assertRaises(ValueError):
            objective.add(base, deltas[:, :1], target)
        with self.assertRaises(ValueError):
            objective.add(base, deltas, np.zeros_like(target))

        for bad_base, bad_deltas, bad_target in (
                (np.full_like(base, np.nan), deltas, target),
                (base, np.full_like(deltas, np.inf), target),
                (base, deltas, np.full_like(target, np.nan))):
            with self.assertRaises(ValueError):
                objective.add(bad_base, bad_deltas, bad_target)
        with self.assertRaises(ValueError):
            objective.score([0] * solver.GROUPS)

        objective.add(base, deltas, target)
        for invalid in ([0] * 7, [0] * 7 + [3], [0] * 7 + [True]):
            with self.assertRaises(ValueError):
                objective.score(invalid)
        for penalty in (-1.0, np.inf, np.nan, True):
            with self.assertRaises(ValueError):
                objective.solve(penalty=penalty)

    def test_q4k_splice_copies_complete_rows_for_all_three_steps(self):
        base = bytes([7]) * solver.Q4K_MATRIX_BYTES
        alternative_markers = [31, 47, 63, 79]
        alternatives = [bytes([marker]) * solver.Q4K_MATRIX_BYTES
                        for marker in alternative_markers]
        chosen = [0, 1, 2, 3, 4, 0, 4, 2]
        spliced = solver.splice_q4k_rows(base, alternatives, chosen)
        self.assertEqual(len(spliced), solver.Q4K_MATRIX_BYTES)

        rows = np.frombuffer(spliced, dtype=np.uint8).reshape(
            solver.TOTAL_ROWS, solver.Q4K_ROW_BYTES)
        expected = np.full(solver.TOTAL_ROWS, 7, dtype=np.uint8)
        for step in range(solver.STEPS):
            for group, alternative in enumerate(chosen):
                first = step * solver.ROWS_PER_STEP + group * solver.GROUP_ROWS
                last = first + solver.GROUP_ROWS
                if alternative:
                    expected[first:last] = alternative_markers[alternative - 1]
        self.assertTrue(np.array_equal(rows, np.broadcast_to(
            expected[:, None], (solver.TOTAL_ROWS, solver.Q4K_ROW_BYTES))))

        with self.assertRaises(ValueError):
            solver.splice_q4k_rows(base[:-1], alternatives, chosen)
        with self.assertRaises(ValueError):
            solver.splice_q4k_rows(base, alternatives[:-1], chosen)
        with self.assertRaises(ValueError):
            solver.splice_q4k_rows(base, alternatives, [0] * 7)


if __name__ == "__main__":
    unittest.main()
