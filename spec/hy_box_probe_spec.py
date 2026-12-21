"""Adversarial checks for single-still interventions and conditional scoring."""

import unittest
import numpy as np
import torch

from hy_box_panel import JOINTS, render
from hy_box_probe import MOVES, SHAPE, body, grip, inputs, intervene, outline, schedule
from hy_box_score import (
    translation_component,
    expected,
    measure,
    sites,
    latent_response,
)
from hy_box_track import painted_spans, track


class ProbeSpec(unittest.TestCase):
    def setUp(self):
        self.z = np.random.default_rng(441).standard_normal(SHAPE, dtype=np.float32)

    def test_expected_signatures(self):
        self.assertEqual(
            [[expected(link, x) for x in MOVES] for link in JOINTS],
            [[0, 64, 0, 0], [0, 64, -32, -80], [0, 64, 0, -32]],
        )
        self.assertEqual(expected("chain", -48), 0)
        self.assertEqual(expected("chain", -49), -1)
        with self.assertRaises(ValueError):
            expected("unknown", 0)

    def test_never_write_or_copy_right_plate(self):
        changed = self.z.copy()
        changed[:, 8:] += 100
        for fn in grip, body, outline:
            for dx in MOVES:
                mask, target = fn(self.z, dx)
                m2, y2 = fn(changed, dx)
                np.testing.assert_array_equal(target, y2)
                np.testing.assert_array_equal(mask, m2)
                self.assertFalse(mask[:, 8:].any())
                self.assertFalse(target[:, 8:].any())
                if not dx:
                    np.testing.assert_array_equal(
                        np.where(mask, target, self.z), self.z
                    )
                if fn == grip:
                    self.assertEqual(mask.sum(), 9)
                    self.assertFalse(mask[:7].any())
                if fn != outline:
                    self.assertFalse(mask[:6].any())

    def test_shift_direction_and_subtoken(self):
        _, a = grip(self.z, 64)
        _, b = grip(self.z, -80)
        np.testing.assert_array_equal(a[7:10, 5:8], self.z[7:10, 3:6])
        np.testing.assert_allclose(
            b[7:10, 2], 0.5 * (self.z[7:10, 4] + self.z[7:10, 5])
        )
        _, c = outline(self.z, -32)
        np.testing.assert_array_equal(c[5:11, 2:7], self.z[5:11, 3:8])
        self.assertRaises(ValueError, grip, self.z, 128)

    def test_paired_noise_and_early_noop(self):
        e, m, t = inputs([{"seed": 7}, {"seed": 7}, {"seed": 13}], [self.z] * 3)
        np.testing.assert_array_equal(e[:8], np.repeat(e[:1], 8, axis=0))
        self.assertFalse(np.array_equal(e[0], e[8]))
        e, m, t = map(torch.from_numpy, (e, m, t))
        self.assertTrue(torch.equal(intervene(e, e, m, t, 1), e))
        mixed = intervene(e + 1, e, m, t, 0.35)
        self.assertTrue(torch.equal(mixed[:, :, 8:], (e + 1)[:, :, 8:]))
        torch.testing.assert_close(mixed[m[..., 0]], (0.65 * t + 0.35 * e)[m[..., 0]])
        flow = schedule()
        self.assertEqual((len(flow), flow[0], flow[-1]), (9, 1, 0))
        self.assertAlmostEqual(flow[-2], 5 / 12)
        self.assertTrue(all(u > v for u, v in zip(flow, flow[1:])))

    def test_known_token_motion(self):
        for dx in (-3, -2, -1, 0, 1, 2, 3):
            moved = np.roll(self.z, dx, axis=1)
            for pos in sites(self.z, moved).values():
                self.assertEqual(pos["dx"], dx * 32)
                self.assertGreater(pos["peak"], 0.999)
                self.assertGreater(pos["margin"], 0.25)
        mask, target = grip(self.z, 64)
        copy = np.where(mask, target, self.z)
        self.assertEqual(latent_response(self.z, copy, mask)["b"], 0)
        mask[7, 8] = True
        with self.assertRaises(ValueError):
            latent_response(self.z, copy, mask)

    def test_directional_translation_controls(self):
        for lag in (-1, 2):
            n = self.z
            shifted = np.roll(n, lag, axis=1)
            self.assertAlmostEqual(
                translation_component(n, shifted, lag)["projection"], 1.0
            )
            self.assertEqual(translation_component(n, n, lag)["ratio"], 0.0)
            self.assertAlmostEqual(
                translation_component(n, 2 * n - shifted, lag)["projection"],
                -1.0,
                places=5,
            )
            changed = n.copy()
            changed[:, :8] += 100
            self.assertEqual(translation_component(n, changed, lag)["ratio"], 0.0)
        with self.assertRaises(ValueError):
            translation_component(self.z, self.z, -2)

    def test_camera_copy_and_one_marker_cannot_pass(self):
        ok = {
            "camera": [0, 0, 1],
            "grip": [-32, 0, 1],
            "a": [-32, 0, 1],
            "b1": [-32, 0, 1],
            "b2": [-32, 0, 1],
        }
        self.assertTrue(measure(ok, -32, -32)["passed"])
        for key, value in [
            ("camera", [8, 0, 1]),
            ("camera", [0, 0, -1]),
            ("a", [0, 0, 1]),
            ("grip", [-32, 9, 1]),
            ("b2", [0, 0, 1]),
            ("b1", [-32, 0, -1]),
            ("b2", [np.nan, 0, 1]),
        ]:
            self.assertFalse(measure({**ok, key: value}, -32, -32)["passed"])
        self.assertFalse(measure(ok, -32, 0)["passed"])

    def test_plain_gray_does_not_count_as_a_box(self):
        neutral = np.full((512, 512, 3), 128, np.uint8)
        self.assertEqual(painted_spans(neutral, neutral), {"left": None, "right": None})

    def test_known_rigid_pull_vs_contact_on_real_prints(self):
        for layout in range(4):
            for link in JOINTS:
                ref = render(layout, link)
                for dx in MOVES[1:]:
                    b = int(expected(link, dx))
                    dst = ref.copy()
                    dst[176:336, 96:416] = ref[0:160, 96:416]
                    dst[176:336, 96 + dx : 256 + dx] = ref[176:336, 96:256]
                    dst[176:336, 256 + b : 416 + b] = ref[176:336, 256:416]
                    base = painted_spans(ref, ref)
                    spans = painted_spans(ref, dst)
                    for side, displacement in (("left", dx), ("right", b)):
                        recovered = (sum(spans[side]) - sum(base[side])) / 2
                        self.assertAlmostEqual(recovered, displacement, delta=2)
                    self.assertTrue(
                        measure(track(ref, dst), dx, b)["passed"], (layout, link, dx)
                    )


if __name__ == "__main__":
    unittest.main()
