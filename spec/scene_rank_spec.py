"""Falsifiers for the paired pivot ranking experiment."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scene_rank_inputs import (
    GRAB,
    MOTIONS,
    SUPPORTS,
    TRAVEL,
    render,
    surface,
    transform,
)
from scene_rank_geometry import find_pivot, registration
from scene_rank_score import (
    compare_history,
    check_design,
    check_swap,
    geometric_control,
    local_mask,
    sensitivity,
    summarize,
)


def design():
    return [
        dict(
            id=f"{i}-{s}-{m}",
            pair=i,
            support=s,
            motion=m,
            source=f"{i}-{s}",
            point=[20, 30],
            drag=[16, 0],
        )
        for i in range(16, 24)
        for s in SUPPORTS
        for m in MOTIONS
    ]


class RankSpec(unittest.TestCase):
    def test_common_mask_and_disjoint_error(self):
        for size in (16, 32, 64):
            mask = local_mask(16, size)
            self.assertEqual(mask.shape, (size, size))
            self.assertGreater(mask.sum(), 0)
            self.assertLess(mask.mean(), 0.12)
            for x in SUPPORTS.values():
                ix, iy = (surface(16)[0]([x, 0]) * size / 512).astype(int)
                self.assertTrue(mask[iy, ix])
            left = np.where(mask, 2.0, -3.0)[:, :, None]
            metrics = sensitivity(left, mask)
            self.assertEqual(metrics["inside"], 4)
            self.assertEqual(metrics["outside"], 9)
            self.assertAlmostEqual(metrics["mae"], 3 - mask.mean())
            self.assertAlmostEqual(
                float(np.mean(left**2)),
                metrics["inside"] * mask.mean()
                + metrics["outside"] * (1 - mask.mean()),
            )

    def test_strict_pair_metric(self):
        rows = design()
        for scenario, expected in (
            (lambda s, m: int(m != s), (8, 16, 8, 8)),
            (lambda s, m: int(m != "near"), (0, 8, 0, 0)),
            (lambda s, m: int(m == s), (0, 0, 0, 0)),
            (lambda s, m: 1, (0, 0, 0, 0)),
            (lambda s, m: 0 if m == "bend" else 1 + int(m != s), (8, 0, 0, 8)),
            (
                lambda s, m: 1 + int(s == "near") if m == "far" else int(m != "near"),
                (0, 8, 0, 8),
            ),
        ):
            scores = {r["id"]: scenario(r["support"], r["motion"]) for r in rows}
            a = summarize(rows, scores)
            self.assertEqual(a, summarize(rows[::-1], scores))
            self.assertEqual(
                (a["switch"], a["wins"], a["both"], a["interaction"]), expected
            )

    def test_replication_is_a_separate_rotation_only_comparison(self):
        rows = [
            dict(r, pair=r["pair"] + 24) for r in design() if r["motion"] in SUPPORTS
        ]
        scores = {r["id"]: int(r["motion"] != r["support"]) for r in rows}
        a = summarize(rows, scores, replication=True)
        self.assertEqual((a["switch"], a["rotation_wins"]), (8, 16))
        with self.assertRaises(ValueError):
            summarize(rows, scores)
        with self.assertRaises(ValueError):
            check_design(design(), replication=True)

    def test_future_and_history_must_match_exactly(self):
        rows = [r for r in design() if r["pair"] == 16 and r["motion"] == "bend"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for folder in ("hy", "hy_swapped"):
                (root / folder).mkdir()
                for i, row in enumerate(rows):
                    np.savez(
                        root / folder / (row["id"] + ".npz"),
                        target=np.float32(i),
                        history=np.float32(i if folder == "hy" else 1 - i),
                    )
            check_swap(root, rows)
            np.savez(
                root / "hy_swapped" / (rows[0]["id"] + ".npz"),
                target=np.float32(0.01),
                history=np.float32(1),
            )
            with self.assertRaisesRegex(ValueError, "changed future"):
                check_swap(root, rows)

    def test_history_effect_depends_on_which_future_is_fixed(self):
        rows = design()
        correct = summarize(
            rows, {r["id"]: int(r["motion"] != r["support"]) for r in rows}
        )
        reversed_scores = summarize(
            rows, {r["id"]: int(r["motion"] == r["support"]) for r in rows}
        )
        a = compare_history(correct, reversed_scores)
        self.assertEqual(
            (a["toward_history"], a["both"], a["choice_flips"]), (16, 8, 16)
        )
        self.assertEqual(a["flips_toward_history"], 16)
        self.assertEqual(
            compare_history(reversed_scores, correct)["flips_toward_history"], 0
        )
        self.assertEqual(compare_history(reversed_scores, correct)["toward_history"], 0)
        self.assertEqual(compare_history(correct, correct)["choice_flips"], 0)

    def test_reject_unpaired_and_unmatched(self):
        rows = design()
        check_design(rows)
        for key, value in (
            ("id", rows[1]["id"]),
            ("motion", "far"),
            ("source", "oops"),
            ("point", [1, 2]),
            ("drag", [0, 16]),
        ):
            broken = deepcopy(rows)
            broken[0][key] = value
            with self.assertRaises(ValueError):
                check_design(broken)
        with self.assertRaises(ValueError):
            check_design(rows[:-1])
        scores = {r["id"]: 0 for r in rows}
        scores[rows[0]["id"]] = np.nan
        with self.assertRaises(ValueError):
            summarize(rows, scores)

    def test_matched_gesture_and_pivot(self):
        for scale in (0.88, 1.08):
            for m in MOTIONS:
                grab = np.array([GRAB, 0])
                tangent = (transform(grab, m, 0.0001, scale) - grab) * scale / 0.0001
                np.testing.assert_allclose(tangent, [0, 1], atol=1e-6)
                if m in SUPPORTS:
                    p = np.array([SUPPORTS[m], 0])
                    np.testing.assert_allclose(transform(p, m, TRAVEL, scale), p)
                    radius = np.linalg.norm(p - grab)
                    tip = transform(grab, m, TRAVEL, scale)
                    self.assertAlmostEqual(np.linalg.norm(p - tip), radius)
                    self.assertAlmostEqual(
                        np.arccos((p - tip)[0] / radius) * radius * scale, TRAVEL
                    )

    def test_pin_detection_has_no_paint_key_and_rejects_missing_gap(self):
        with self.assertRaisesRegex(ValueError, "No central gap"):
            find_pivot(np.ones((48, 120), dtype=bool))
        data = surface(27)
        for j, side in enumerate(SUPPORTS):
            original = render(data, "near", 0)[j]
            errors = {}
            for m in MOTIONS:
                last = render(data, m, -12)[j]
                score, p = registration(255 - original, 255 - last, data[-2])
                self.assertLess(np.linalg.norm(p - data[0]([SUPPORTS[side], 0])), 2)
                errors[m] = score
            self.assertTrue(all(errors[side] < errors[m] for m in MOTIONS if m != side))

    def test_static_source_and_stationary_pin(self):
        data = surface(16)
        pin = (225, 218, 180)
        start = [s["image"] for s in data[4]]
        for motion in MOTIONS:
            for original, candidate in zip(start, render(data, motion, 0)):
                np.testing.assert_array_equal(original, candidate)
            for original, candidate in zip(start, render(data, motion, TRAVEL)):
                np.testing.assert_array_equal(
                    np.all(original == pin, axis=-1), np.all(candidate == pin, axis=-1)
                )
        for k, side in enumerate(SUPPORTS):
            errors = {
                m: geometric_control(render(data, m, TRAVEL)[k]) for m in SUPPORTS
            }
            self.assertEqual(min(errors, key=errors.get), side)


if __name__ == "__main__":
    unittest.main()
