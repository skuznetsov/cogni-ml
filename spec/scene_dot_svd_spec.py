"""CPU checks for the held-out factorial SVD readout."""

import json
import unittest

import numpy as np

import scene_dot_svd as svd


class SceneDotSvdSpec(unittest.TestCase):
    def setUp(self):
        self.labels = np.asarray(svd.FACTORS)
        self.x = np.broadcast_to(self.labels, (2, 16, 4)).astype(float).copy()

    def test_factorial_and_matched(self):
        model = svd.fit(self.x)
        np.testing.assert_allclose(model["axes"], np.eye(4))
        np.testing.assert_allclose(model["cosine"], np.eye(4))
        self.assertEqual(model["rank"], 4)
        result = svd.evaluate(model, self.x)
        self.assertEqual(result["correct"], [32] * 4)
        self.assertEqual(result["per_layout"], [[16] * 4] * 2)
        self.assertEqual(result["matched"], [16] * 4)
        self.assertEqual(result["pairs"], [16] * 4)
        self.assertEqual(result["matched_order"], [8, 8])
        json.dumps(result, allow_nan=False)

    def test_nuisance_offsets_and_no_test_fit(self):
        train = self.x + np.array([[[10.0, 20.0, 30.0, 40.0]]])
        model = svd.fit(train)
        saved = {k: v.copy() for k, v in model.items() if isinstance(v, np.ndarray)}
        test = train + np.array([[[50.0, -50.0, 50.0, -50.0]]])
        result = svd.evaluate(model, test)
        self.assertEqual(result["correct"], [16] * 4)
        self.assertEqual(result["pairs"], [16] * 4)
        self.assertEqual(result["matched_order"], [8, 8])
        for key, value in saved.items():
            np.testing.assert_array_equal(model[key], value)

    def test_rank_deficiency_and_ties(self):
        x = self.x.copy()
        x[:, :, 3] = x[:, :, 2]
        model = svd.fit(x)
        self.assertEqual(model["rank"], 3)
        self.assertTrue(np.isfinite(model["dual"]).all())
        zero = svd.fit(np.zeros_like(x))
        self.assertEqual(zero["rank"], 0)
        result = svd.evaluate(zero, x)
        self.assertEqual(result["correct"], [0] * 4)
        self.assertEqual(result["pairs"], [0] * 4)
        self.assertEqual(result["matched_order"], [0, 0])
        self.assertIsNone(result["predictions"][0][0][0])

    def test_joint_coordinates_for_oblique_axes(self):
        mixing = np.array(
            [[1.0, 1.0, 0.0, 0.0], [0.0, 2.0, 1.0, 0.0], [0.0, 0.0, 1.0, 1.0], [1.0, 0.0, 0.0, 3.0]]
        )
        x = self.x @ mixing
        # Layout-specific offsets cancel in the balanced contrasts.
        x[0] += np.array([3.0, 2.0, 1.0, 0.0])
        x[1] -= np.array([3.0, 2.0, 1.0, 0.0])
        model = svd.fit(x)
        np.testing.assert_allclose(model["axes"], mixing)
        np.testing.assert_allclose(model["axes"] @ model["dual"], np.eye(4), atol=1e-12)
        result = svd.evaluate(model, self.x @ mixing)
        self.assertEqual(result["correct"], [32] * 4)
        self.assertEqual(result["matched_order"], [8, 8])

    def test_invalid_inputs(self):
        for x in (self.x[0], self.x[:, :15], np.full_like(self.x, np.nan)):
            with self.assertRaises(ValueError):
                svd.fit(x)
        with self.assertRaises(ValueError):
            svd.evaluate(svd.fit(self.x), np.zeros((2, 16, 3)))


if __name__ == "__main__":
    unittest.main()
