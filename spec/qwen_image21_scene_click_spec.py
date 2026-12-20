"""Checks for the palm-conditioned, offline joint field benchmark."""

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
from qwen_image21_scene_click import (
    IDENTITY,
    XY,
    arms_for,
    calibration,
    cases,
    check_native,
    checked_views,
    fixtures,
    observations,
    predict,
    requests,
    summary,
    supervise,
    transformed,
    variants,
)


class ClickSpec(unittest.TestCase):
    def setUp(self):
        self.subjects, self.train, self.test = fixtures()
        self.labels = arms_for(self.subjects, self.train, "train")
        self.held = arms_for(self.subjects, self.test, "test")

    def test_split_wrist_provenance_and_calibration_gap(self):
        def counts(m):
            return Counter(a["reference"] for row in m.values() for a in row)

        self.assertEqual(counts(self.labels), {"none": 2, "registered": 7})
        self.assertEqual(
            counts(self.held), {"none": 11, "estimate": 19, "registered": 17}
        )
        self.assertEqual(sum(len(v) == 2 for v in self.held.values()), 16)
        self.assertEqual(self.held["ninja22_048"][0]["wrist"], [139.25, 107.625])
        anchors, heldout = calibration(self.subjects, self.test)
        self.assertEqual(list(anchors), ["ninja22_018", "ninja22_058"])
        self.assertEqual(len(heldout), 18)
        self.assertEqual(sum(len(self.held[i]) for i in heldout), 26)
        for key in heldout:
            for a in anchors:
                self.assertGreater(abs(int(key[-3:]) - int(a[-3:])), 4)
        self.assertNotIn("estimate", counts(anchors))

    def test_augmentation_is_train_only_and_mirrors_after_transform(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            records = list(variants(self.labels, root))
            self.assertEqual(len({v["id"] for v in records}), 238)
            self.assertEqual({v["source"] for v in records}, set(self.train))
            for v in records[::2]:
                arms = self.labels[v["source"]]
                plain = transformed(arms, v["matrix"], False)
                mirrored = transformed(arms, v["matrix"], True)
                for a, b in zip(
                    plain, transformed(mirrored, IDENTITY, True), strict=True
                ):
                    for k in ("palm", "elbow", "shoulder", "wrist"):
                        if a[k] is not None:
                            np.testing.assert_allclose(a[k], b[k], rtol=0, atol=1e-12)
            records[1]["source"] = self.test[0]
            (root / "aug.json").write_text(json.dumps(records))
            with self.assertRaisesRegex(ValueError, "partition"):
                checked_views(root, root, self.labels)

    def test_nearest_arm_supervision_and_missing_cuff(self):
        a, b = self.labels[self.train[0]]
        self.assertIsNone(a["wrist"])
        target, weight = supervise([a, b])
        for arm in (a, b):
            i = int(np.linalg.norm(XY - arm["palm"], axis=1).argmin())
            np.testing.assert_allclose(
                XY[i] + 48 * target[i, :2], arm["elbow"], atol=1e-5
            )
            self.assertTrue((weight[i, :4] > 0).all())
            self.assertEqual(bool(weight[i, 4:].all()), arm is b)
        self.assertEqual(weight[0].sum(), 0)
        with self.assertRaisesRegex(ValueError, "provisional"):
            supervise(self.held["ninja22_048"])

    def test_offsets_interpolate_and_clamp(self):
        f = np.zeros((256, 6))
        f[:2, 0] = [1, 2]
        f[16:18, 0] = [2, 3]
        pred = predict(f, [[11.5, 11.5], [0, 0], [191, 191]])
        self.assertEqual(pred[0, 0, 0], 107.5)
        self.assertEqual(pred[1, 0, 0], 48)
        self.assertEqual(pred[2, 0, 0], 191)
        for bad in (-1, 192, np.nan):
            with self.assertRaises(ValueError):
                predict(f, [[bad, 1]])

    def test_correct_side_and_correct_distance_are_different(self):
        arms = self.held["ninja22_052"]
        rows = [dict(id="ninja22_052", arms=arms)]

        def result(positions):
            points = [
                [positions[a["index"]], a["shoulder"], a["palm"]]
                for a, _, _ in cases(arms)
            ]
            return summary(
                [r for r in observations(rows, [points]) if r["radius"] == 0]
            )

        swapped = result([arms[1]["elbow"], arms[0]["elbow"]])
        self.assertEqual((swapped["elbow"], swapped["both_selected"]), (0, 0))
        shifted = result([np.add(a["elbow"], [0, 13]) for a in arms])
        self.assertEqual((shifted["both"], shifted["both_selected"]), (0, 1))

    def test_parity_checks_coordinates_decisions_and_request_order(self):
        arm = dict(
            index=0,
            palm=[45, 45],
            elbow=[57, 45],
            shoulder=[81, 45],
            wrist=None,
            reference="none",
        )
        rows = [dict(id="x", arms=[arm])]
        q = requests(rows)
        f = np.zeros((1, 256, 6))

        def log(field):
            return [
                dict(
                    id="x",
                    points=predict(field[0], q[0]["clicks"]).tolist(),
                    field_ms=[0.5] * 30,
                    click_ms=[0.001] * 30,
                )
            ]

        self.assertEqual(check_native(rows, q, f, f, log(f))["clicks"], 17)
        changed = f.copy()
        changed[:, :, 0] = -1e-7
        with self.assertRaisesRegex(ValueError, "decision"):
            check_native(rows, q, f, changed, log(changed))
        with self.assertRaises(AssertionError):
            check_native(rows, q, f, f, log(changed))
        q[0]["clicks"].reverse()
        with self.assertRaisesRegex(ValueError, "order"):
            check_native(rows, q, f, f, log(f))


if __name__ == "__main__":
    unittest.main()
