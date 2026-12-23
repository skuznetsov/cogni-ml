"""CPU checks for print scoring and support accounting."""

import unittest

import numpy as np

import scene_print_score as score


class PrintScoreSpec(unittest.TestCase):
    def test_binary_counts_and_empty_masks(self):
        pred = np.array([1, 1, 0, 0], bool)
        target = np.array([1, 0, 1, 1], bool)
        result = score.binary(pred, target)
        self.assertEqual((result["tp"], result["predicted"], result["target"]), (1, 2, 3))
        self.assertAlmostEqual(result["precision"], 0.5)
        self.assertAlmostEqual(result["recall"], 1 / 3)
        self.assertAlmostEqual(result["f1"], 0.4)
        self.assertEqual(score.binary(pred & False, target & False)["f1"], 0)
        with self.assertRaises(ValueError):
            score.binary(pred, target[:2])

    def test_alpha_is_separate_from_rgb_and_source_support(self):
        base = np.zeros((4, 4, 4), np.uint8)
        changed = base.copy()
        dress = np.zeros((4, 4), bool)
        dress[0, 0] = True
        bag = np.zeros_like(dress)
        bag[1, 1] = True
        swatch = np.zeros_like(dress)
        swatch[2, 2] = True
        changed[0, 0, 0] = 1
        changed[1, 1, 2] = 1
        changed[2, 2, 3] = 1
        report = score.changes(changed, base, dress, bag, swatch)
        self.assertEqual(report["rgb"], 2)
        self.assertEqual(report["outside_dress"], 1)
        self.assertEqual(report["bag"], 1)
        self.assertEqual(report["swatch"], 0)
        self.assertEqual(report["rgba_outside_dress"], 2)

    def test_new_area_retention_skirt_and_thresholds(self):
        dress = np.ones((512, 512), bool)
        old = np.zeros_like(dress)
        old[10:15, 10:15] = True
        new = np.zeros_like(dress)
        new[300:305, 10:15] = True
        image = np.zeros((512, 512, 4), np.uint8)
        image[..., 1][old] = 120
        image[..., 1][new] = 130
        stats = score.print_stats(image, dress, old, old | new, new)
        self.assertEqual(stats["115"]["new"]["f1"], 1)
        self.assertEqual(stats["115"]["retention"], 1)
        self.assertEqual(stats["115"]["skirt"]["new"]["f1"], 1)
        self.assertEqual(stats["135"]["white_area"], 0)
        self.assertEqual(stats["95"]["white_area"], 50)


if __name__ == "__main__":
    unittest.main()
