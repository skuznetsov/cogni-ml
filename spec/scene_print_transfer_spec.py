"""Control for train/test leakage, fixed-set matching and reduced attention taps."""

from copy import deepcopy
import unittest

import numpy as np

from scene_print_occluded import SEEDS, sites
from scene_print_occluded_score import gram, patches, pooled, readout, records
from scene_print_transfer import edge_pool, rows_for
from scene_print_transfer_score import (
    comparisons,
    frozen_scores,
    infer_slots,
    match_slots,
    oracle_pair,
    paired_scores,
    same_active_sets,
)
from scene_print_trio import LAYOUTS, routes


def design():
    old = dict(cases={}, groups={})
    for layout, desc in LAYOUTS.items():
        for j, t in enumerate(routes(desc)):
            key = layout + str(j)
            g = "blind-" + layout + str(-1 in t)
            old["cases"][key] = dict(
                layout=layout,
                group=g,
                truth=list(t),
                tops=[[x, desc["y"]] for x in desc["top"]],
                skirts=[[x, desc["bottom"]] for x in desc["hem"]],
            )
            old["groups"].setdefault(g, []).append(key)
    return old


class TransferSpec(unittest.TestCase):
    def test_reduced_taps_reproduce_full_extraction(self):
        old = design()
        for key, case in old["cases"].items():
            rows = sites(old, key)
            narrow = rows_for(case)
            t = np.random.default_rng(17).normal(size=(13, len(rows), 64)).astype("f")
            np.testing.assert_array_equal(
                edge_pool(t[:, np.searchsorted(rows, narrow)], narrow, case),
                pooled(t, rows, patches(case))[1::4, 1],
            )
            self.assertEqual(len(narrow), 24)

    def test_novel_truth_and_other_novel_features_are_irrelevant(self):
        old = design()
        info = dict(
            cases={
                "curve_" + k: dict(c, family="curve", origin=k)
                for k, c in deepcopy(old["cases"]).items()
            }
        )
        rng = np.random.default_rng(8)
        original = rng.normal(size=(3, 2, len(records(old)), 6, 10))
        ref = readout(gram(original), old)
        extra = rng.normal(size=(2, 18, 6, 10))

        def predict(seed):
            sim = gram([np.concatenate([*original, extra], axis=1)])
            return frozen_scores(sim, old, info, seed)

        for i, seed in enumerate(SEEDS):
            before = predict(seed)
            np.testing.assert_allclose([before[k] for k in records(old)], ref[i], atol=1e-10)
            for c in info["cases"].values():
                c["truth"].reverse()
            extra[:, 1:] *= -1
            np.testing.assert_array_equal(before["curve_A0"], predict(seed)["curve_A0"])
        # A novel frame copied from the corresponding held-out scene gets the same result.
        extra[:] = original[0, :, :18]
        result = predict(SEEDS[0])
        for key in old["cases"]:
            np.testing.assert_allclose(result["curve_" + key], result[key], atol=1e-10)

    def test_slot_detector_ignores_held_out_labels_and_other_variants(self):
        cases = {
            "a": dict(layout="A", family="base", truth=[0, -1, 2]),
            "b": dict(layout="B", family="base", truth=[-1, 1, 2]),
            "test": dict(layout="A", family="mixed", truth=[0, 1, -1]),
        }
        energy = {"a": [7, 3, 9], "b": [1, 5, 7], "test": [4, 1, 2]}
        slots, thresholds = infer_slots(cases, energy)
        self.assertEqual(thresholds, {"A": 3.5, "B": 5.5})
        self.assertEqual(slots["test"], [0])
        cases["test"]["truth"] = [1, 2, 0]
        energy["a"] = [100, 100, 100]
        cases["a"]["truth"] = [-1, 2, 0]
        self.assertEqual(infer_slots(cases, energy)[0]["test"], [0])

    def test_slot_constraint_keeps_raw_scores_and_does_not_supply_the_top(self):
        a = np.array([[0.3, 0.2, 100], [0.4, -4, 100], [0.1, 0.5, 100]])
        self.assertEqual(match_slots(a, [0, 1]), [-1, 0, 1])
        self.assertEqual(match_slots(a, [0]), [-1, 0, -1])
        self.assertEqual(match_slots(a, []), [-1, -1, -1])

    def test_assignment_and_count_are_distinct(self):
        self.assertFalse(same_active_sets([-1, 1, 0], [0, 1, -1]))
        self.assertFalse(same_active_sets([2, 1, -1], [0, 1, -1]))
        self.assertTrue(same_active_sets([1, 0, -1], [0, 1, -1]))
        self.assertFalse(oracle_pair(np.zeros((3, 3)), [0, 1, -1]))
        self.assertTrue(oracle_pair(np.eye(3), [0, 1, -1]))
        self.assertFalse(oracle_pair(np.eye(3), [1, 0, -1]))

    def test_count_does_not_reveal_the_loose_top_or_the_empty_slot(self):
        # The two strongest edges select different active sets than the reference.
        truth = [0, 1, -1]
        for extra in ((2, 1), (1, 2)):
            a = np.diag([3.0, 1.0, 0.0])
            self.assertTrue(oracle_pair(a, truth, count_only=True))
            a[extra] = 2
            self.assertTrue(oracle_pair(a, truth))
            self.assertFalse(oracle_pair(a, truth, count_only=True))
        self.assertFalse(oracle_pair(np.zeros((3, 3)), truth, count_only=True))

    def test_additive_bias_rescues_null_without_repairing_any_fixed_pair(self):
        info = design()
        wide = {k: np.ones((3, 3)) for k in info["groups"]}
        raw = dict(wide)
        for key, c in info["cases"].items():
            a = np.full((3, 3), 0.1)
            for i, j in enumerate(c["truth"]):
                if j >= 0:
                    a[i, j] = 2.0
            c.update(origin=key, family="base")
            raw[key] = a
        values = {
            name: dict(zip(info["cases"], v))
            for name, v in zip(("edge", "shift_edge", "additive"), paired_scores(raw, info))
        }
        _, stats = comparisons(info["cases"], values)
        for method, counts in stats["counts"].items():
            self.assertEqual(counts["partial_exact"], 0 if method == "edge" else 12)
            self.assertEqual(counts["oracle_pair"], 12)
            self.assertEqual(counts["partial_false_complete"], 12 if method == "edge" else 0)
        self.assertEqual(stats["paired"]["partial"]["rescued"], 12)
        self.assertEqual(stats["paired"]["partial"]["rescued_with_correct_sets"], 0)


if __name__ == "__main__":
    unittest.main()
