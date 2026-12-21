import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from scene_response_audit import compare, lever_templates, velocity_diagnostic
from scene_response_inputs import injection, requests


class SceneResponseInputsSpec(unittest.TestCase):
    def test_moving_support_reverses_center_with_unmodified_local_pixels(self):
        from scene_response_pivot import prepare, pair
        from qwen4_drag_scenes import _XY

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prepare(root)
            rows = requests(root / "cases.json")
            self.assertEqual(len(rows), 16)
            for i in range(8):
                near, far = rows[2 * i : 2 * i + 2]
                self.assertEqual(near["drag"], far["drag"])
                self.assertEqual(near["point"], far["point"])
                _, point, drag, center = pair(i + 16)
                for sign, row in [(-1, near), (1, far)]:
                    with np.load(root / "labels" / (row["id"] + ".npz")) as label:
                        common = (np.linalg.norm(_XY - center, axis=-1) <= 24) & label[
                            "mobile"
                        ]
                        self.assertTrue(common.any())
                        self.assertTrue(
                            np.all(sign * (label["flow"][common] @ drag) > 0)
                        )
                        click = np.unravel_index(
                            np.argmin(np.linalg.norm(_XY - point, axis=-1)),
                            common.shape,
                        )
                        self.assertGreater(label["flow"][click] @ drag, 0)

    def test_center_response_sign_and_transverse(self):
        from scene_response_pivot import center_score

        y, x = np.indices((64, 64))
        z = np.stack((x, y), -1).astype(float)
        d = np.broadcast_to(np.array([0.0, -1.0]), z.shape)
        for sign in (-1, 1):
            scores = center_score(
                z, sign * d, np.array([256, 256]), np.array([0, 48]), 1
            )
            self.assertAlmostEqual(scores["parallel"], sign)
            self.assertEqual(scores["transverse"], 0)
        with self.assertRaises(ValueError):
            center_score(z, d * 0, np.array([256, 256]), np.array([0, 48]), 1)

    def test_pointer_can_score_perfectly_without_selecting_any_object(self):
        from scene_response_audit import pointer_baseline

        y, x = np.indices((16, 16))
        z = np.stack((x, y), -1).astype(float)
        row = dict(point=[80, 80], drag=[8, 1])
        delta = injection(z, row["point"], row["drag"])
        labels = dict(
            mobile=x > 10,
            anchor=x < 0,
            neighbor=x < 0,
            flow=np.broadcast_to(row["drag"], z.shape),
        )
        self.assertEqual(
            pointer_baseline(z, delta, row, labels)["mobile_signed_agreement"], 1
        )

    def test_offset_rotation_and_velocity_sign(self):
        y, x = np.indices((16, 16))
        z = np.stack((x, y), -1).astype(float) * 32
        m = dict(mobile=np.ones_like(x, bool), anchor=x < 0, remote=x > 0)
        m["flow"] = np.stack((6 - y, x - 4), -1)
        s = lever_templates(z, z + m["flow"], z - m["flow"], m, [16, 16], m)
        self.assertAlmostEqual(s["reference"], 1)
        self.assertLess(s["symmetric_bar"], 0.99)
        self.assertLess(s["translation"], 0.99)
        s = lever_templates(z, z, z, m, [16, 16], m)
        self.assertIsNone(s["reference"])

    def test_velocity_requires_both_ends_and_separate_direction_control(self):
        def item(n, f, o):
            return dict(
                near_parallel=dict(template_cosine=n),
                far=dict(template_cosine=f, transverse_cosine=o),
                velocity_templates=dict(
                    reference=0.2, translation=0.1, symmetric_bar=0.3
                ),
            )

        result = velocity_diagnostic(
            [
                item(-1, -0.3, 0.2),
                item(-1, -0.3, 0.4),
                item(1, -0.3, 0.1),
                item(None, -0.2, 0.1),
            ]
        )
        self.assertEqual(result["far_positive"], 4)
        self.assertEqual(result["both_positive"], 2)
        self.assertEqual(result["both_and_far_dominant"], 1)
        self.assertEqual(result["paired_total"], 3)
        self.assertEqual(result["beats_translation"], 4)
        self.assertEqual(result["beats_symmetric"], 0)

    def test_id_validation_precedes_io(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cases.json"
            for keys in ([], ["outside/name"], ["../escape"], ["repeat", "repeat"]):
                path.write_text(json.dumps([{"id": k} for k in keys]))
                with self.assertRaises(ValueError):
                    requests(path)

    def test_odd_compact_gesture_on_all_grids(self):
        for size in (16, 32, 64):
            with self.subTest(size=size):
                y, x = (np.indices((size, size)) + 0.5) * 512 / size - 0.5
                z = np.stack((x, y, x + y), -1)
                point = [x[4, 5], y[4, 5]]
                delta = injection(z, point, [3, 4])
                self.assertTrue(np.allclose(delta[4, 5], [-7.2, -9.6, -16.8]))
                np.testing.assert_array_equal(delta, -injection(z, point, [-3, -4]))
                np.testing.assert_array_equal(delta, injection(z, point, [30, 40]))
                self.assertFalse(
                    delta[np.hypot(x - point[0], y - point[1]) >= 40].any()
                )

    def test_degenerate_inputs(self):
        z = np.zeros((16, 16, 8))
        for p, v in [([2, 2], [0, 0]), ([-10, 30], [1, 0]), ([2, 2], [1, 0])]:
            with self.assertRaises(ValueError):
                injection(z, p, v)

    def test_matched_ranks_no_out_of_ring_votes(self):
        mobile = np.array([[True, False, False, False, False]])
        m = dict(
            mobile=mobile,
            remote=np.ones_like(mobile),
            anchor=np.zeros_like(mobile),
            expected=mobile.astype(float),
            distance=np.array([[41, 43, 47, 48, 50]]),
            response_norm=np.array([[1.0, 1.0, 2.0, 0.1, 0.1]]),
        )
        out = compare(m, np.array([[5, 5, 90, 8, 8]]), ~mobile)
        self.assertEqual(out["paired"], 1)
        self.assertEqual(out["response"], 0.25)
        self.assertEqual(out["matched_response"], 0.5)
        self.assertIsNone(compare(m, m["distance"], mobile)["response"])
