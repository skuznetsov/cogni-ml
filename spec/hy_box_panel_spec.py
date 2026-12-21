import unittest

import numpy as np

from hy_box_panel import chain_path, render


class BoxPanelSpec(unittest.TestCase):
    def test_determinism_and_layout_variation(self):
        images = []
        for layout in range(4):
            image = render(layout, "contact")
            self.assertEqual(image.shape, (512, 512, 3))
            self.assertEqual(image.dtype, np.uint8)
            np.testing.assert_array_equal(image, render(layout, "contact"))
            for previous in images:
                self.assertFalse(np.array_equal(image, previous))
            images.append(image)
        for layout, joint in ((-1, "contact"), (4, "chain"), (0, "unknown")):
            with self.assertRaises(ValueError):
                render(layout, joint)

    def test_joint_changes_are_local_and_distinct(self):
        outside = np.ones((512, 512), dtype=bool)
        outside[90:197, 205:307] = False
        for layout in range(4):
            images = [render(layout, joint) for joint in ("contact", "rigid", "chain")]
            for i in range(3):
                np.testing.assert_array_equal(images[0][outside], images[i][outside])
                for j in range(i):
                    self.assertTrue(np.any(images[i] != images[j]))
            # The plates touch at x=256 without a background gap.
            for x in (255, 256):
                self.assertGreater(images[0][190:330, x].std(), 1)
            # Pins are common at both upper edges.
            for x in (224, 288):
                for image in images[1:]:
                    np.testing.assert_array_equal(
                        image[174:179, x - 2 : x + 3], images[0][174:179, x - 2 : x + 3]
                    )

    def test_chain_centerline(self):
        path = chain_path(4097)
        np.testing.assert_allclose(path[[0, -1]], [[224, 176], [288, 176]], atol=1e-8)
        length = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
        self.assertLess(abs(length - 112), 1)
        self.assertLess(path[:, 1].min(), 150)
        self.assertTrue((path[:, 1] >= 90).all())
        self.assertTrue(((path[:, 0] >= 205) & (path[:, 0] < 307)).all())

    def test_unique_prints_and_textured_surfaces(self):
        for layout in range(4):
            image = render(layout, "contact")
            prints = [
                image[y - 10 : y + 11, x - 10 : x + 11]
                for y in (222, 272)
                for x in (144, 208, 304, 368)
            ]
            for i, patch in enumerate(prints):
                self.assertGreater(patch.std(), 25)
                for other in prints[:i]:
                    self.assertFalse(np.array_equal(patch, other))
            for patch in (
                image[350:400, 100:200],
                image[290:330, 110:130],
                image[290:330, 380:400],
            ):
                self.assertGreater(patch.astype(float).std(axis=(0, 1)).mean(), 3)


if __name__ == "__main__":
    unittest.main()
