"""Adversarial checks for the offline arm graph. No archive or model needed."""

import unittest

import numpy as np

import qwen_image21_scene_connectivity as graph


class ConnectivitySpec(unittest.TestCase):
    def test_feature_cut_cost_and_no_corner_leak(self):
        mask = np.ones((11, 11), bool)
        x = np.zeros((*mask.shape, 4))
        x[:, 5:, 2] = 3
        cut = graph.network(mask, x)
        flat = graph.network(mask, None)
        self.assertGreater(cut[59, 60], flat[59, 60])
        mask[5, 5] = mask[4, 4] = False
        self.assertEqual(graph.network(mask, x)[49, 59], 0)

    def test_no_evidence_no_move(self):
        self.assertIsNone(graph.foreground(np.zeros((96, 96, 8), np.float32)))
        np.testing.assert_array_equal(graph.inverse_map(None, None), graph.GRID)

    def test_reflection_and_grab(self):
        y, x = np.indices((96, 96))
        mask = (
            ((x - 43) ** 2 / 16**2 + (y - 46) ** 2 / 29**2 < 1)
            | ((x > 48) & (x < 86) & (y >= 42) & (y < 54))
            | ((x > 79) & (x < 92) & (y > 44) & (y < 52))
        )
        f = mask[:, :, None] * np.array([0.5, 1, 2, 3])

        def proposal(features, click=None):
            return graph.detect(features, graph.foreground(features), "feature", click)

        right, left = proposal(f), proposal(f[:, ::-1])
        for k in ("palm", "elbow", "shoulder", "body", "target"):
            np.testing.assert_allclose(
                left[k], [191 - right[k][0], right[k][1]], atol=1e-5
            )
        self.assertIsNone(proposal(f, [16, 94]))
        np.testing.assert_allclose(proposal(f, [174, 94])["palm"], [174, 94], atol=1)

    def test_cut_moves_with_internal_seam_on_identical_silhouettes(self):
        y, x = np.indices((32, 64))
        mask = (y >= 11) & (y <= 21)
        path = np.column_stack([np.arange(7, 58), np.full(51, 16)])
        arc = np.arange(len(path), dtype=float)
        for seam in (25, 38):
            features = (x >= seam)[:, :, None].astype(float)
            i = graph.weak_section(graph.network(mask, features), mask.shape, path, arc)
            self.assertLessEqual(abs(path[i, 0] - seam), 1)
        i = graph.weak_section(graph.network(mask, None), mask.shape, path, arc)
        self.assertLessEqual(abs(path[i, 0] - 31), 1)

    def test_bend_and_protected_pins(self):
        rig = graph.pose([160, 100], [130, 100], [100, 100], [80, 110])
        mask = np.zeros((96, 96), bool)
        mask[45:55, 30:87] = True
        mask[62:77, 58:83] = True
        coords = graph.inverse_map(rig, mask)
        np.testing.assert_array_equal(
            coords[124:154, 116:166], graph.GRID[124:154, 116:166]
        )
        self.assertTrue(np.all(np.isfinite(coords)))
        for x, y in [rig["body"], rig["shoulder"]]:
            protected = np.linalg.norm(graph.GRID - [x, y], axis=-1) <= 12
            np.testing.assert_array_equal(coords[protected], graph.GRID[protected])
        u, v = np.rint(rig["target"]).astype(int)
        np.testing.assert_allclose(coords[v, u], rig["palm"], atol=0.8)
        self.assertGreater(np.linalg.norm(np.subtract(rig["palm"], rig["target"])), 8)


if __name__ == "__main__":
    unittest.main()
