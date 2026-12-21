import unittest

import numpy as np
import torch

from hy_contact_probe import cuts
from hy_drag_probe import factorial, interaction, remote, verify
from hy_drag_score import readout
from hy_drag_controls import decompose


class DragSpec(unittest.TestCase):
    def setUp(self):
        self.z = np.random.default_rng(12).normal(size=(8, 8, 32)).astype("f")
        self.v, self.c, self.j = cuts(
            self.z, [[80, 80], [176, 80]], [[80, 176], [176, 176]], [128, 80]
        )

    def test_dose_locality_and_common_signed_drag(self):
        a = factorial(self.v, self.c, self.j)
        self.assertEqual(a.shape, (5, 2, 2, 64, 32))
        np.testing.assert_array_equal(
            a[[0, 2, 1, 4, 3]], factorial(self.v, self.c[::-1], self.j)
        )
        m = remote(self.c, self.j)
        self.assertEqual(m.sum(), 59)
        self.assertTrue(np.all(a[:, :, :, m] == self.v[0, m]))
        drag = a[:, :, :, self.j] - self.v[0, self.j]
        np.testing.assert_allclose(np.linalg.norm(drag, axis=-1), 0.75, atol=5e-7)
        np.testing.assert_allclose(drag[:, :, 0], -drag[:, :, 1], atol=3e-7)
        self.assertTrue(np.all(drag == drag[:1]))
        delta = a[1:] - a[0]
        for k, d in enumerate(delta):
            self.assertEqual(
                np.where(np.any(d, axis=(0, 1, 3)))[0].tolist(), self.c[k % 2]
            )
            np.testing.assert_allclose(
                np.linalg.norm(d[:, :, self.c[k % 2]], axis=-1), 3, rtol=1e-6
            )
        np.testing.assert_allclose(delta[2:], np.roll(delta[:2], 13, -1), atol=4e-7)

    def test_cross_takes_only_direction_from_donor(self):
        donor = self.v[0][:, ::-1].copy()
        crossed = factorial(self.v, self.c, self.j, donor)
        expected = factorial(donor[None], self.c, self.j)
        np.testing.assert_allclose(crossed - self.v[0], expected - donor, atol=4e-7)
        with self.assertRaises(ValueError):
            factorial(self.v, self.c, self.j, np.zeros_like(donor))
        with self.assertRaises(ValueError):
            factorial(self.v, self.c, self.c[0][0])

    def test_pin_only_vertical(self):
        v, c, j = cuts(self.z, [[80, 80], [176, 80]], None, [128, 80])
        a = factorial(v, c, j)
        i = c[0][0]
        diff = (v[0, i - 8] + v[0, i + 8]) / 2 - v[0, i]
        np.testing.assert_allclose(
            a[1, 0, 0, i] - v[0, i], 3 * diff / np.linalg.norm(diff), atol=3e-7
        )
        self.assertEqual(remote(c, j).sum(), 61)

    def test_signed_difference_cancels_addition_and_detects_reversal(self):
        x = torch.ones(1, 5, 2, 2, 64, 3)
        x[:, :, :, 1] *= -1
        x[:, 1] += 16
        mask = torch.ones(1, 64, dtype=torch.bool)
        self.assertFalse(interaction(x, mask)[0].any())
        x[:, 1] *= -1
        f, s, p = interaction(x, mask)
        self.assertTrue(
            (f[:, 0] == 2).all() and (s == 1).all() and (p[:, 0] == -2).all()
        )
        self.assertFalse(f[:, 1:].any())
        for obs, swapped in zip((f, s, p), interaction(x[:, :, :, [1, 0]], mask)):
            torch.testing.assert_close(obs, swapped, atol=0, rtol=0)

    def test_scoring_reduces_after_signed_subtraction_and_ignores_injections(self):
        f = np.ones((54, 2, 4, 2, 64))
        f[:, :, 0, 0] = 3
        f[:, :, 0, 1] = 4
        f[:27, :, 2] = 3
        f[..., ~remote(self.c, self.j)] = 1e6
        params = (np.ones((54, 2)), np.zeros((54, 2, 4)), self.c, self.j)
        scores, _, profile = readout(f, *params)
        for i, m in enumerate(("attention", "ffn")):
            np.testing.assert_allclose(
                np.mean(profile[i], axis=1), scores[m + "_raw"] + scores[m + "_sham"]
            )
            np.testing.assert_allclose(scores[m], [np.sqrt(12.5) / 2, 1])
            np.testing.assert_allclose(scores[m + "_x"], [1.5, 1])
            np.testing.assert_allclose(scores[m + "_y"], [2, 1])
        f[:, :, 3] = 0
        with self.assertRaises(ValueError):
            readout(f, *params)

    def test_challenge_excludes_neighbors_but_primary_keeps_them(self):
        f = np.ones((54, 2, 4, 2, 64))
        f[:, :, 0, :, self.j + 1] = 1000
        scores, _, _ = readout(
            f, np.ones((54, 2)), np.zeros((54, 2, 4)), self.c, self.j
        )
        for m in ("attention", "ffn"):
            self.assertGreater(scores[m][0], 100)
            self.assertEqual(scores[m + "_far"], [1, 1])

    def test_projection_energy_and_excluded_peaks(self):
        f = np.ones((2, 2, 4, 2, 64))
        f[..., ~remote(self.c, self.j)] = 1e6
        f[..., self.j + 1] = 2
        p = np.full((2, 2, 4), -0.5)
        result = decompose(f, p, self.c, self.j)
        energy = (58 + 4) / 59
        np.testing.assert_allclose(result[..., 0], np.sqrt(energy))
        np.testing.assert_allclose(result[..., 1], -0.5)
        np.testing.assert_allclose(result[..., 2], 1 - 0.25 / energy)
        self.assertTrue((result[..., 3] == 1).all())
        with self.assertRaises(ValueError):
            decompose(f, 10 * p, self.c, self.j)

    def test_fail_closed_on_null_or_swap_error(self):
        scale = np.ones((5, 2))
        scale[-1] = 0
        f = np.zeros((5, 2, 4, 2, 64))
        p = np.zeros((5, 2, 4))
        verify(f, scale, p, 0)
        for i in (1, 2, 3, 4):
            corrupt = f.copy()
            corrupt[i, 0, 1, 0, 3] = 1
            with self.assertRaises(ValueError):
                verify(corrupt, scale, p, 0)
