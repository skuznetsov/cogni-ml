"""Synthetic discrimination checks for RGB bend crease proposals."""

import unittest

import numpy as np

from qwen_image21_scene_bend_folds import fold_candidates, sleeve_detail


class FoldCandidatesSpec(unittest.TestCase):
    def setUp(self):
        self.y, self.x = np.indices((192, 192))
        self.base = np.full((192, 192, 3), 140, dtype=np.float32)
        self.valid = np.zeros((192, 192), bool)
        self.valid[35:150, 40:150] = True

    def crease(self, x=90):
        line = 38 * np.exp(-(((self.x - x) / 1.1) ** 2))
        line *= (self.y >= 65) & (self.y <= 120)
        return self.base - line[..., None]

    def test_new_coherent_crease(self):
        result = fold_candidates(self.base, self.crease(), self.valid)
        self.assertGreater(result["count"], 20)
        self.assertEqual(result["pixels"], int(self.valid.sum()))
        self.assertAlmostEqual(result["candidates"][0]["x"], 90, delta=1)

    def test_faint_sleeve(self):
        contrast = (self.base - self.crease()) * 0.20
        dark = self.base * 0.15
        self.assertEqual(fold_candidates(dark, dark - contrast, self.valid)["count"], 0)
        self.assertGreater(
            fold_candidates(dark, dark - contrast, self.valid, faint=True)["count"], 0
        )
        self.assertEqual(
            fold_candidates(dark - contrast, dark - contrast, self.valid, faint=True)[
                "count"
            ],
            0,
        )

    def test_detail_requires_motion_and_texture(self):
        a = self.crease()
        self.assertIsNone(sleeve_detail(a, a, self.valid, self.valid & False))
        self.assertIsNone(sleeve_detail(self.base, a, self.valid, self.valid))
        self.assertAlmostEqual(sleeve_detail(a, a + 5, self.valid, self.valid), 1)
        self.assertEqual(sleeve_detail(a, self.base, self.valid, self.valid), 0)
        self.assertLess(sleeve_detail(a, self.crease(115), self.valid, self.valid), 0.1)

    def test_nulls(self):
        texture = (
            self.base + (4 * np.sin(self.x / 4) + 3 * np.cos(self.y / 6))[..., None]
        )
        for control, bent in (
            (texture, texture.copy()),
            (texture, texture + 20),
            (self.crease(), self.crease(x=91)),
            (self.base, self.base - 25),
        ):
            with self.subTest():
                self.assertEqual(fold_candidates(control, bent, self.valid)["count"], 0)

    def test_isolated_noise_and_outside_mask(self):
        noisy = self.base.copy()
        noisy[90, 90] = 0
        self.assertEqual(fold_candidates(self.base, noisy, self.valid)["count"], 0)
        self.assertEqual(
            fold_candidates(self.base, self.crease(), ~self.valid)["count"], 0
        )

    def test_invalid_and_empty(self):
        self.assertEqual(
            fold_candidates(self.base, self.base, self.valid & False)["count"], 0
        )
        with self.assertRaises(ValueError):
            fold_candidates(self.base, self.base[:-1], self.valid)
        bad = self.base.copy()
        bad[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            fold_candidates(self.base, bad, self.valid)


if __name__ == "__main__":
    unittest.main()
