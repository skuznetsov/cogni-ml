import unittest

import numpy as np
import torch

from hy_contact_probe import cuts
from hy_drag_probe import factorial
from hy_rotation_probe import ANGLE, GRID, SHIFT, geometry, gram, interventions, verify
from hy_rotation_score import basis, cosine, fields, latent_control, readout
from hy_rotation_translation import residual_match


class RotationSpec(unittest.TestCase):
    def setUp(self):
        self.job = dict(
            points=[[80, 112], [176, 112]],
            grab=[128, 112],
            feet=[[80, 208], [176, 208]],
        )
        self.z = np.random.default_rng(137).normal(size=(8, 8, 32)).astype("f")
        self.base = self.z.reshape(64, 32)
        self.p, self.g, self.j, self.keep = geometry(self.job)
        self.a, _, self.steps = interventions(self.base, self.job)

    def test_local_drag_matches_previous_and_templates_do_not_touch_grab(self):
        v, c, j = cuts(self.z, **self.job)
        previous = factorial(v, c, j)[0].reshape(4, 64, 32)
        np.testing.assert_array_equal(self.a[1:5], previous)
        self.assertFalse(self.keep[j])
        self.assertTrue((self.a[5:, ~self.keep] == self.base[~self.keep]).all())
        changed = (self.a[5:] != self.base).any(-1)
        for i, p in enumerate(self.p):
            # A site at the rotation center really is stationary.
            expected = self.keep & (GRID != p).any(-1)
            self.assertTrue((changed[2 * i : 2 * i + 2] == expected).all())
        self.assertTrue((changed[4:] == self.keep).all())
        swap = dict(self.job, points=self.job["points"][::-1])
        b, m, s = interventions(self.base, swap)
        np.testing.assert_array_equal(
            b, self.a[[0, 1, 2, 3, 4, 7, 8, 5, 6, 9, 10, 11, 12]]
        )
        np.testing.assert_array_equal(m, self.keep)
        np.testing.assert_array_equal(s, self.steps)

    def test_bilinear_rotation_sign_on_coordinate_ramps(self):
        z = np.tile(GRID, (1, 16)).astype("f")
        a, mask, _ = interventions(z, self.job)
        for i in range(2):
            q = GRID[mask] - self.p[i]
            dx, dy = q.T
            observed = (a[5 + 2 * i, mask, :2] - a[6 + 2 * i, mask, :2]) / (
                2 * np.sin(ANGLE)
            )
            np.testing.assert_allclose(observed, np.stack((dy, -dx), -1), atol=1e-5)
            actual = (a[9 + 2 * i, mask, :2] - a[10 + 2 * i, mask, :2]) / (2 * SHIFT)
            np.testing.assert_allclose(
                actual, -np.eye(2)[i] + np.zeros_like(actual), atol=1e-5
            )

    def test_projector_rejects_radial_drag_and_fixes_pivot(self):
        J, _, _ = fields(self.p, self.g, np.ones(2))
        np.testing.assert_array_equal(J[..., 0], 0)
        for i, p in enumerate(self.p):
            self.assertTrue((J[i, (GRID == p).all(1)] == 0).all())
            self.assertAlmostEqual(J[i, :, 1, 1].reshape(8, 8)[3, 3:5].mean(), 1)
            self.assertAlmostEqual(J[i, (GRID == self.p[1 - i]).all(1), 1, 1].item(), 2)
        with self.assertRaises(ValueError):
            geometry(dict(self.job, grab=self.job["points"][0]))

    def test_dot_product_matches_explicit_signed_channels(self):
        x = torch.from_numpy(self.a)
        g = gram(x, check=True)[0].numpy()
        J, _, _ = fields(self.p, self.g, self.steps)
        grad = -np.stack(
            [np.gradient(self.z, axis=i).reshape(64, 32) for i in (1, 0)], 1
        )
        target = np.einsum("qoc,qoi->qic", grad, J[1])
        d = (self.a[[1, 3]] - self.a[[2, 4]]).transpose(1, 0, 2) / 2
        expected = (target * d).sum() / np.linalg.norm(target) / np.linalg.norm(d)
        actual = cosine(g, basis(2), basis(0) @ J[1])
        self.assertAlmostEqual(actual, expected, places=6)
        self.assertAlmostEqual(
            cosine(g, -basis(2), basis(0) @ J[1]), -expected, places=6
        )

    def test_identify_both_driven_pivots_and_ignore_grab_energy(self):
        J, _, r = fields(self.p, self.g, self.steps)
        for side in range(2):
            vectors = np.concatenate(
                [
                    np.broadcast_to(np.eye(2), (64, 2, 2)),
                    J[side].transpose(0, 2, 1),
                    r.transpose(1, 0, 2),
                    np.broadcast_to(np.eye(2), (64, 2, 2)),
                ],
                axis=1,
            )
            vectors[self.j] = 1e5
            g = vectors @ vectors.transpose(0, 2, 1)
            g = np.broadcast_to(g, (54, 2, 64, 8, 8))
            s = readout(g, self.job, self.keep, self.steps)
            for name in ("attention", "ffn", "attention_calibrated", "ffn_calibrated"):
                self.assertEqual(np.argmax(s["scores"][name]), side)
                self.assertAlmostEqual(s["scores"][name][side], 1)
            self.assertEqual(np.argmax(s["positive"]["ffn"], axis=1).tolist(), [0, 1])
            with self.assertRaises(ValueError):
                readout(g, self.job, ~self.keep, self.steps)

    def test_input_only_recovers_imposed_rotation_without_network(self):
        check = latent_control(self.a, self.job, self.keep)
        np.testing.assert_array_equal(np.argmax(check, axis=1), [0, 1])
        self.assertTrue(np.all(np.diag(check) > 0.98))
        reversed_views = self.a.copy()
        reversed_views[5:9] = self.a[[6, 5, 8, 7]]
        np.testing.assert_allclose(
            latent_control(reversed_views, self.job, self.keep), -check
        )

    def test_uniform_nuisance_is_removed_for_each_drag_axis(self):
        rng = np.random.default_rng(73)
        v = rng.normal(size=(64, 8, 11))
        g = v @ v.transpose(0, 2, 1)
        J, _, _ = fields(self.p, self.g, self.steps)
        obs = basis(2)
        for start in (0, 6):
            t = basis(start)
            candidates = t @ J
            expected = residual_match(g, obs, candidates, start)
            perturbed = residual_match(
                g,
                obs + t @ rng.normal(size=(2, 2)),
                candidates + t @ rng.normal(size=(2, 2, 2))[:, None],
                start,
            )
            np.testing.assert_allclose(expected, perturbed, atol=1e-12)
            # Explicit least squares over the concatenated site-channel vectors.
            raw = v.swapaxes(-1, -2)
            shifts = (raw @ t).reshape(-1, 2)

            def orthogonal(coeff):
                x = (raw @ coeff).reshape(-1, 2)
                r = x - shifts @ np.linalg.lstsq(shifts, x, rcond=None)[0]
                return r / np.linalg.norm(r)

            np.testing.assert_allclose(
                expected,
                [(orthogonal(obs) * orthogonal(a)).sum() for a in candidates],
                atol=1e-12,
            )

    def test_controls_fail_on_corrupted_values(self):
        x = np.stack([self.a] * 5)
        x[2, 5:9] = x[2, [7, 8, 5, 6]]
        x[3, 1:5] = x[3, [2, 1, 4, 3]]
        x[4, 1:5] = x[4, 0]
        g = gram(torch.from_numpy(x).reshape(-1, 64, 32)).numpy()
        verify(g, 0)
        for i in range(1, 5):
            b = g.copy()
            b[i, 0, 2, 0] += 1
            with self.assertRaises(ValueError):
                verify(b, 0)
        with self.assertRaises(ValueError):
            verify(g, 1e-4)


if __name__ == "__main__":
    unittest.main()
