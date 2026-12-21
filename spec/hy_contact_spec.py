import unittest

import numpy as np
import torch

from hy_contact_probe import cuts, response


class ContactSpec(unittest.TestCase):
    def setUp(self):
        self.z = np.random.default_rng(17).normal(size=(8, 8, 32)).astype("f")
        self.geometry = dict(
            points=[[80, 80], [176, 80]], feet=[[80, 176], [176, 176]], grab=[128, 80]
        )

    def test_locality_and_dose(self):
        views, cells, grab = cuts(self.z, **self.geometry)
        self.assertEqual(cells, [[26, 34], [29, 37]])
        self.assertEqual(grab, 20)
        np.testing.assert_array_equal(views[0], self.z.reshape(64, 32))
        delta = views[1:] - views[0]
        for i, d in enumerate(delta):
            self.assertEqual(np.flatnonzero(np.any(d, axis=-1)).tolist(), cells[i % 2])
        dose = np.stack(
            [np.linalg.norm(d[cells[i % 2]], axis=1) for i, d in enumerate(delta)]
        )
        np.testing.assert_allclose(dose, np.repeat(dose[:1], 4, axis=0), rtol=2e-6)
        np.testing.assert_allclose(
            np.roll(delta[:2], 13, axis=-1), delta[2:], atol=3e-7
        )
        for i in range(2):
            for j in cells[i]:
                target = views[0, [j - 1, j + 1]].mean(0)
                self.assertLess(
                    np.linalg.norm(views[1 + i, j] - target),
                    np.linalg.norm(views[0, j] - target),
                )

    def test_symmetry_and_illegal_cuts(self):
        x, cells, _ = cuts(self.z, **self.geometry)
        y, rev, _ = cuts(
            self.z,
            **{k: (v[::-1] if k != "grab" else v) for k, v in self.geometry.items()},
        )
        np.testing.assert_array_equal(x[[0, 2, 1, 4, 3]], y)
        self.assertEqual(rev, cells[::-1])
        for kw in (
            dict(grab=[80, 112]),
            dict(feet=[[80, 80], [176, 80]]),
            dict(points=[[2, 32], [2, 32]]),
        ):
            with self.assertRaises(ValueError):
                cuts(self.z, **(self.geometry | kw))
        with self.assertRaises(ValueError):
            cuts(np.ones_like(self.z), **self.geometry)

    def test_local_defect_excluded_and_remote_signal_survives(self):
        x = torch.ones(5, 64, 3)
        keep = torch.ones(1, 64, dtype=torch.bool)
        keep[0, [26, 34, 29, 37]] = False
        x[:, 26] = 900
        x[1, 34] = 100
        x[2, 20] = 4
        values = response(x, keep)
        self.assertEqual(tuple(values.shape), (1, 4, 64))
        self.assertEqual(values[0, 0, 20], 0)
        self.assertAlmostEqual(float(values[0, 1, 20]), 3)
        self.assertEqual(values[0, 0, 34], 99)

    def test_sham_ratio_of_means_and_swap(self):
        from hy_contact_score import readout

        field = np.ones((54, 3, 4, 64))
        field[:, :, 0, 20] = 4
        field[:27, :, 2, 20] = 3
        field[:, :, 1, 29] = 1000
        cells = [[26, 34], [29, 37]]
        a, m = readout(field, np.ones(4), cells, 20)
        b, _ = readout(field[:, :, [1, 0, 3, 2]], np.ones(4), cells[::-1], 20)
        self.assertEqual(a["attention"], [2.0, 1.0])
        self.assertEqual(m["ffn"][0][20], 4.0)
        self.assertEqual(b["ffn"], [1.0, 2.0])
        with self.assertRaises(ValueError):
            readout(field, np.ones(4), cells, 34)
        field[:, :, 2, :] = 0
        with self.assertRaises(ValueError):
            readout(field, np.ones(4), cells, 20)

    def test_two_correct_images_required_and_ties_fail(self):
        from hy_contact_score import higher_wins

        rows = [dict(group="g", pair="p", id=str(i), answer=i) for i in (0, 1)]
        s = {
            str(i): dict(
                tie=[1.0, 1.0],
                fixed=[1.0, 0.0],
                perfect=[1.0 - i, float(i)],
                inverse=[i, 1.0 - i],
            )
            for i in (0, 1)
        }
        methods = higher_wins(rows, s)["g"]
        self.assertEqual(
            [methods[k]["both"] for k in ("tie", "fixed", "perfect", "inverse")],
            [0, 0, 1, 0],
        )
        self.assertEqual(methods["tie"]["wins"], 0)
        self.assertEqual(methods["fixed"]["wins"], 1)

    def test_post_attenuation_has_local_sign(self):
        from hy_contact_decode import contrast, strip_change

        frames = np.zeros((3, 256, 256, 3), dtype=np.uint8)
        for j, x in enumerate([80, 176]):
            frames[:, :, x - 4 : x + 5] = 128
            frames[j + 1, :, x - 4 : x + 5] = 48
        args = [np.asarray(self.geometry[k]) for k in ("points", "feet")]
        levels = contrast(frames, *args)
        self.assertTrue(np.all((levels[0] - levels[1:]).diagonal() > 0))
        np.testing.assert_array_equal((levels[0] - levels[1:])[[0, 1], [1, 0]], 0)
        mae = strip_change(frames, *args)
        self.assertTrue(np.all(mae.diagonal() > 0))
        self.assertEqual(mae[0, 1] + mae[1, 0], 0)

    def test_matched_path_drop_is_zero_for_copy(self):
        from hy_contact_score import path_response

        aff = np.tile(np.eye(64), (2, 5, 1, 1))
        views = np.tile(self.z.reshape(1, 64, 32), (5, 1, 1))
        values = path_response(
            aff, views, self.geometry["points"], self.geometry["feet"]
        )
        for key, pair in values.items():
            if "drop" in key:
                self.assertEqual(pair, [0.0, 0.0])
