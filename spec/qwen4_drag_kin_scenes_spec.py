"""Contract and geometry checks for independent kinematics training scenes."""

import hashlib
import unittest

import numpy as np

from qwen4_drag_kin_scenes import make_training


def patch_index(xy):
    return tuple(np.rint((np.asarray(xy)[::-1] - 7.5) / 16).astype(int))


class KinematicScenesSpec(unittest.TestCase):
    def test_contract_and_sampled_ownership(self):
        for kind in range(4):
            for split in ("train", "val"):
                for index in range(6):
                    with self.subTest(kind=kind, split=split, index=index):
                        scene = make_training(kind, index, split)
                        image, parts = scene["image"], scene["part_ids"]
                        joints, points = scene["joints"], scene["point"]
                        self.assertEqual(image.shape, (512, 512, 3))
                        self.assertEqual(image.dtype, np.uint8)
                        self.assertEqual(parts.shape, (32, 32))
                        self.assertTrue(np.issubdtype(parts.dtype, np.integer))
                        self.assertEqual(joints.shape, (3, 2))
                        self.assertEqual(joints.dtype, np.float32)
                        self.assertEqual(points.shape, (2, 2))
                        self.assertEqual(points.dtype, np.float32)
                        self.assertTrue(np.isfinite(joints).all())
                        self.assertTrue(np.all((joints >= 0) & (joints < 512)))
                        expected = (
                            {0, 1}
                            | ({20} if kind else set())
                            | ({2} if kind == 3 else set())
                        )
                        self.assertEqual(set(np.unique(parts)), expected)
                        self.assertGreaterEqual(
                            np.linalg.norm(points[0] - points[1]), 24
                        )
                        for point in points:
                            row, col = patch_index(point)
                            np.testing.assert_array_equal(
                                point, [col * 16 + 7.5, row * 16 + 7.5]
                            )
                            self.assertEqual(parts[row, col], 2 if kind == 3 else 1)
                        # Interior patch samples must match the flat painted object color.
                        # Background has noise and is intentionally excluded.
                        pixel = np.rint(np.arange(32) * 16 + 7.5).astype(int)
                        samples = image[np.ix_(pixel, pixel)]
                        colors = {}
                        for ident in expected - {0}:
                            unique, counts = np.unique(
                                samples[parts == ident], axis=0, return_counts=True
                            )
                            colors[ident] = unique[counts.argmax()]
                            self.assertGreater(counts.max(), 2)
                            if ident != 20:
                                self.assertEqual(counts.max(), counts.sum())
                        if kind == 3:
                            self.assertFalse(np.array_equal(colors[1], colors[2]))
                        if kind == 0:
                            np.testing.assert_array_equal(joints, np.zeros((3, 2)))
                        elif kind == 1:
                            self.assertEqual(parts[patch_index(joints[0])], 20)
                            np.testing.assert_array_equal(joints[1:], np.zeros((2, 2)))
                        elif kind == 2:
                            a, b, center = joints
                            axis = b - a
                            self.assertLess(
                                abs(np.cross(axis, center - a)) / np.linalg.norm(axis),
                                1e-3,
                            )
                            self.assertTrue(
                                0 < np.dot(center - a, axis) < np.dot(axis, axis)
                            )
                            self.assertEqual(parts[patch_index(center)], 1)
                        else:
                            self.assertTrue(
                                np.all(
                                    np.linalg.norm(np.diff(joints, axis=0), axis=1) > 60
                                )
                            )
                            self.assertEqual(parts[patch_index(joints[0])], 20)

    def test_repeatability_and_split_separation(self):
        hashes = set()
        for kind in range(4):
            for split in ("train", "val"):
                for index in range(5):
                    first = make_training(kind, index, split)
                    second = make_training(kind, index, split)
                    for key in first:
                        np.testing.assert_array_equal(first[key], second[key])
                    digest = hashlib.sha256(first["image"].tobytes()).digest()
                    self.assertNotIn(digest, hashes)
                    hashes.add(digest)

    def test_orientation_and_invalid_inputs(self):
        axes = []
        for index in range(16):
            joints = make_training(2, index, "train")["joints"]
            axis = joints[1] - joints[0]
            axes.append(axis / np.linalg.norm(axis))
        self.assertGreater(np.linalg.eigvalsh(np.cov(np.asarray(axes).T)).min(), 0.15)
        for args in ((4, 0, "train"), (0, -1, "train"), (0, 0, "test")):
            with self.assertRaises(ValueError):
                make_training(*args)


if __name__ == "__main__":
    unittest.main()
