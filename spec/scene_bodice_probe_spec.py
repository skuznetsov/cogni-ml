"""Controls for the local, reference-free readout."""

import copy
import unittest

import numpy as np

from scene_bodice_probe import (
    counts,
    cutoff,
    decision,
    features,
    gap_response,
    patches,
    run_fold,
    training_cases,
)


TOPS = [[96, 160], [256, 160], [416, 160]]


def problem():
    """Generate an easily separable local signal without loading a model."""
    cases, fields = {}, {}
    for cut, bg in [(0, 0), (0, 1), (1, 0), (1, 1), (2, 2)]:
        for i in range(4):
            key = f"{cut}-{bg}-{i}"
            truth = [0, 1, 2]
            z = np.ones((32, 32, 4), dtype=np.float32)
            if i < 3:
                truth[i] = -1
                x = TOPS[i][0] // 16
                z[10:12, x - 2 : x + 2] = -1
            cases[key] = dict(
                cut=cut,
                background=bg,
                pair=key,
                condition="hidden",
                split="test" if cut == 2 else "train",
                truth=truth,
                tops=TOPS,
                upper=key,
                image=key + "f",
            )
            fields[key] = fields[key + "f"] = z.reshape(1024, -1)
    return fields, cases


class BodiceProbeTest(unittest.TestCase):
    def test_locality_and_permutation(self):
        z = np.zeros((1024, 64))
        a = patches(z, TOPS)
        self.assertEqual(a.shape, (3, 24, 64))
        grid = z.reshape(32, 32, -1)
        grid[:8] = 1
        grid[12:] = 2
        np.testing.assert_array_equal(a, patches(z, TOPS))
        np.testing.assert_array_equal(patches(z, TOPS, True), 1)
        grid[11, 16] = 3
        x = features(patches(z, TOPS))
        self.assertFalse(np.array_equal(x[1], x[0]))
        np.testing.assert_array_equal(
            x[[1, 0, 2]], features(patches(z, [TOPS[i] for i in [1, 0, 2]]))
        )
        with self.assertRaises(ValueError):
            patches(z, [[32, 160]] * 3)

    def test_no_test_labels_or_missing_slots_enter_the_solve(self):
        fields, cases = problem()
        for seed in ("clean", "9017"):
            result, threshold = run_fold(fields, cases, seed)
            for i in range(4):
                self.assertEqual(result[f"2-2-{i}"]["upper"]["pred"], i if i < 3 else -1)
            blind = copy.deepcopy(cases)
            for k in result:
                del blind[k]["truth"]
                blind[k]["condition"] = "unknown"
            self.assertEqual(run_fold(fields, blind, seed), (result, threshold))

    def test_full_changes_do_not_affect_upper(self):
        fields, cases = problem()
        before, _ = run_fold(fields, cases, "clean")
        fields["2-2-0f"] = fields["2-2-1"]
        after, _ = run_fold(fields, cases, "clean")
        self.assertEqual(before["2-2-0"]["upper"], after["2-2-0"]["upper"])
        self.assertEqual(after["2-2-0"]["full"]["best"], 1)
        self.assertEqual(after["2-2-0"]["upper"]["best"], 0)

    def test_gap_response_compares_matched_clean_tokens(self):
        fields, cases = problem()
        a = cases["2-2-0"]
        cases = {"2-2-0-hidden": a, "2-2-0-visible": dict(a, condition="visible", upper="2-2-3")}
        response = gap_response(fields, cases)
        self.assertEqual(response["edge"]["loose"]["changed"], 1)
        self.assertEqual(response["edge"]["connected"]["changed"], 0)
        self.assertEqual(response["far"]["loose"]["changed"], 0)
        cases["2-2-0-visible"]["truth"] = [0, -1, 2]
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            gap_response(fields, cases)

    def test_guard_against_split_overlap(self):
        _, cases = problem()
        for key in ("image", "upper", "cut", "background", "pair"):
            bad = copy.deepcopy(cases)
            bad["2-2-0"][key] = bad["0-0-0"][key]
            with self.assertRaisesRegex(ValueError, "overlap"):
                training_cases(bad)

    def test_calibration_and_ambiguous_input(self):
        scores = np.array([[0, 2, 0], [1, 1, 0], [0, 1, 0], [2, 0, 0]])
        t = cutoff(scores, [1, -1, -1, 0])
        self.assertEqual(t, 1.5)
        self.assertEqual(decision(scores[2], t)["pred"], -1)
        self.assertEqual(decision(scores[0], t)["pred"], 1)
        _, cases = problem()
        keys = [k for k, c in cases.items() if c["split"] == "test"]
        same = {k: {"upper": decision(scores[1], t)} for k in keys}
        result = counts(cases, {"clean": same}, keys, ["clean"], "upper")
        self.assertEqual(
            result, dict(partial=3, forced=1, exact=0, missed=3, complete=1, rejected=1)
        )


if __name__ == "__main__":
    unittest.main()
