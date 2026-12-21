"""Falsifiers for the retrospective pre-attention controls."""

import unittest
from unittest.mock import patch

import numpy as np

import hy_decoy_ablation as probe


class PeripheralControls(unittest.TestCase):
    def test_opposite_panels_cannot_change_the_fold_or_supply_a_pair_threshold(self):
        ids = np.arange(16).reshape(8, 2)
        a = np.tile([2.0, 1.0], 8)
        b = np.tile([1.0, -1.0], 8)
        counts = probe.evaluate([[(a, 1)], [(b, 1)]], ids)
        self.assertEqual(counts["order"], 8)
        self.assertEqual(counts["both"], 4)
        np.testing.assert_array_equal(counts["pairs"], [[2, 1], [1, -1]] * 4)
        with self.assertRaises(ValueError):
            probe.evaluate([[(a, 1)], [(b, 1)]], ids[:-1])

    def test_block_zero_precedes_later_states_and_excludes_center(self):
        def layers(*_args, **_kwargs):
            yield -1, {"z": np.ones((1, 5, 1, 32))}
            for i in [0, 1]:
                x = np.full((1, 5, 2, 3), i)
                x[:, 0] = 99
                yield i, {"q": x, "h": x + 10, "k": x + 20}

        with (
            patch.object(probe, "layers", layers),
            patch.object(probe, "upstream", return_value={}),
        ):
            obs = list(probe.measurements(None, None, [], [], {}))
        for name, offset in [("q", 0), ("h", 10), ("k", 20)]:
            values = [x for k, x in obs if k == name + "0"]
            self.assertEqual(len(values), 1)
            np.testing.assert_array_equal(values[0], np.full((2, 4, 2, 3), offset))
            self.assertEqual(
                [x.mean() for k, x in obs if k == name], [offset, offset + 1]
            )

    def test_spatial_mean_and_axes_of_rgb_control(self):
        im = np.zeros((256, 256, 3), dtype=np.uint8)
        im[32:64, 64:96] = [3, 4, 0]
        w = np.eye(64)[[0, 10, 1, 2, 3]]
        z = np.eye(64, 32)
        with patch.object(probe, "pixels", return_value=im):
            obs = probe.upstream([("k", z, w)], {"k": {"image": "test"}})
        np.testing.assert_allclose(obs["rgb8_raw"][0, 0], [0.6, 0.8, 0])
        np.testing.assert_array_equal(obs["rgb8_raw"][0, 1:], 0)
        np.testing.assert_allclose(obs["rgb8"][0, 1], [-0.6, -0.8, 0])
        np.testing.assert_array_equal(obs["z_raw"][0], z[[10, 1, 2, 3]])
