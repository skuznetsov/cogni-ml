"""Algebra, held-out data and direction checks for the real-photo vector probe."""

import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scene_photo_cases import PAIRS
from scene_photo_probe import evaluate, flow, translate
from scene_pivot_trace import read, save
from scene_vector_field import examples, features, image_descriptors, predict, response, train
from scene_vector_probe import (
    cases,
    diagnostic,
    directional_error,
    follow_through,
    release_sensitivity,
    validate,
)
from scene_vector_sources import MANIFEST


class VectorProbeTest(unittest.TestCase):
    def setUp(self):
        self.data = read(MANIFEST)
        self.rows = {c["id"]: c for c in cases(self.data)}
        self.rng = np.random.default_rng(17)

    def test_inventory_and_isolation(self):
        self.assertEqual(11, len(self.data["frames"]))
        self.assertEqual(8, len(self.rows))
        self.assertEqual(4, len({c["series"] for c in self.rows.values()}))
        self.assertEqual(6, len({c["source"] for c in self.rows.values()}))
        self.assertEqual(
            40, sum(sum(p["role"] == "mobile" for p in c["points"]) for c in self.rows.values())
        )
        for c in self.rows.values():
            self.assertNotEqual(c["source"], c["after"])
            for p in c["points"]:
                self.assertNotEqual(
                    (np.array(c["grip"]) // 16).tolist(), (np.array(p["xy"]) // 16).tolist()
                )
        with tempfile.TemporaryDirectory() as d:
            save(Path(d) / "design.json", dict(images={**dict.fromkeys(PAIRS), "held_out": None}))
            with self.assertRaisesRegex(ValueError, "previous seven"):
                train(Path(d))

    def test_manifests_exclude_target_only_images_and_old_photos(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch(
                "scene_vector_probe.digest", side_effect=lambda path: self.data["frames"][path.stem]
            ),
            patch("scene_vector_probe.cv2.imread", return_value=np.zeros((512, 512, 3), np.uint8)),
        ):
            root = Path(d)
            save(root / "design.json", dict(images={}))
            save(root / "references.json", {})
            self.assertEqual(
                set(validate(root, root, self.data)["images"]),
                {"atlas0", "arm0", "lift0", "skip0", "skip25", "skip60"},
            )
            bad = copy.deepcopy(self.data)
            bad["frames"]["arm1"] = "changed"
            with self.assertRaisesRegex(ValueError, "changed image"):
                validate(root, root, bad)
            save(root / "references.json", {"old": self.data["frames"]["arm0"]})
            with self.assertRaisesRegex(ValueError, "Old"):
                validate(root, root, self.data)

    def test_training_rows_match_prediction_axes(self):
        for image in (None, image_descriptors(self.rng.normal(size=(1024, 64)))):
            w = self.rng.normal(size=(18 if image is None else 36, 2))
            grip = [135, 193]
            fixed = [[100, 215], [326, 457]]
            tracks = {"a": [*grip, 230, 167], "b": [142, 198, 140, 200]}
            x, target, mobile = examples(image, tracks, fixed)
            self.assertEqual(mobile.tolist(), [True, False, False])
            expected = np.array([[-2, 2], [0, 0], [0, 0]])
            field = flow(response(image, grip, w), [95, -26])
            seen = np.array([field[b // 16, a // 16] for a, b in [tracks["b"][:2], *fixed]])
            np.testing.assert_allclose(
                seen - expected, np.einsum("nfc,fc->nc", x, w) - target, atol=1e-10
            )

    def test_exact_click_counter_motion_and_zero_drag(self):
        w = np.zeros((18, 2))
        w[0, 0] = -1
        w[6, 1] = 2
        coeff = response(None, [9, 4], w)
        field = flow(coeff, [10, 0])
        np.testing.assert_array_equal(field[0, 0], [10, 0])
        self.assertLess(field[0, 1, 0], 0)
        self.assertGreater(field[0, 1, 1], 10)
        np.testing.assert_array_equal(flow(coeff, [0, 0]), 0)
        with self.assertRaises(ValueError):
            features(None, [512, 0])
        with self.assertRaises(ValueError):
            response(None, [0, 0], np.zeros((18, 1)))
        with self.assertRaises(ValueError):
            image_descriptors(np.full((1024, 64), np.nan))

    def test_reflection_preserves_field_and_reverses_horizontal_axis(self):
        tokens = self.rng.normal(size=(32, 32, 64))
        w = self.rng.normal(size=(36, 2))

        def forecast(t, x, dx):
            return flow(response(image_descriptors(t.reshape(1024, 64)), [x, 82], w), [dx, -13])

        orig = forecast(tokens, 89, 42)
        mirror = forecast(tokens[:, ::-1], 511 - 89, -42)
        np.testing.assert_allclose(mirror[:, ::-1], orig * [-1, 1], atol=1e-10)

    def test_no_dependency_on_after_landmarks(self):
        weights = {
            k: self.rng.normal(size=(n, 2))
            for k, n in [("qwen", 36), ("ideo", 36), ("geometry", 18)]
        }
        fields = {k: self.rng.normal(size=(1024, n)) for k, n in [("qwen", 64), ("ideo", 128)]}
        trial = self.rows["late"]
        prediction = predict(weights, fields, trial["grip"])
        other = copy.deepcopy(trial)
        other["points"][0]["end"] = [10, 42]
        for name, coeff in predict(weights, fields, other["grip"]).items():
            np.testing.assert_array_equal(prediction[name], coeff)
            if name != "Stationary":
                self.assertEqual(0, evaluate(coeff, other)["grip_error"])
        self.assertNotEqual(
            evaluate(prediction["Distance"], trial)["mobile"],
            evaluate(prediction["Distance"], other)["mobile"],
        )

    def test_signed_release_and_grip_only_control(self):
        arm = self.rows["arm"]
        angle = diagnostic(arm, None)
        self.assertGreater(angle["flexion"], 120)
        pinned = translate(features(None, arm["grip"])[0])
        control = diagnostic(arm, evaluate(pinned, arm))
        self.assertLess(abs(angle["angle_end"] - control["angle_end"]), 5)
        c = self.rows["late"]
        observed = diagnostic(c, None)
        rigid = evaluate(translate(1), c)
        self.assertGreater(observed["offset"][0], 100)
        self.assertLess(diagnostic(c, rigid)["offset"][0], 0)
        self.assertAlmostEqual(directional_error(c, rigid)["projected"], rigid["mobile"])
        self.assertGreater(directional_error(c, rigid)["true_sideways"], 0)
        self.assertEqual(self.rows["flight"]["source"], c["source"])
        d = follow_through(self.data["marks"])
        self.assertTrue(d["same_wrist_cell"])
        self.assertGreater(d["quantized_pair_lower_bound"], 80)
        self.assertLess(d["wrist_travel"], 12)
        self.assertGreater(d["stone_travel"], 160)
        self.assertAlmostEqual(d["extra_history_error"], 37.116646, places=5)

    def test_release_noise_checks_each_landmark_independently(self):
        def forecast(key, grip):
            self.assertEqual(key, "skip25")
            return {"Qwen vector": translate(1), "Ideogram vector": translate(2)}

        stress = release_sensitivity(self.data["marks"], forecast)
        self.assertEqual(9**4, stress["Qwen vector"]["perturbations"])
        self.assertEqual(0, stress["Qwen vector"]["right_side"])
        self.assertEqual(9**4, stress["Ideogram vector"]["right_side"])
