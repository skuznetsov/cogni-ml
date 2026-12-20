"""Independent synthetic checks for affine scene scoring."""

import unittest

import numpy as np

import qwen_image21_scene_affine_score as score


class AffineScoreSpec(unittest.TestCase):
    def test_clockwise_and_pixel_centers(self):
        pose = dict(x=3, y=4, angle=90, scale=0.5)
        x, y = score.to_scene(96.5, 96.5, pose)
        self.assertAlmostEqual(x, 3 * 16 + 96 - 0.25)
        self.assertAlmostEqual(y, 4 * 16 + 96 + 0.25)
        u, v = score.to_local(x, y, pose)
        self.assertAlmostEqual(u, 96.5)
        self.assertAlmostEqual(v, 96.5)

    def test_identity_and_fractional_sampling(self):
        x, y = score.grid(192)
        image = np.stack((x, y, (x + y) / 2), axis=-1)
        pose = dict(x=2, y=3)
        rgb, opacity, _, _ = score.warp_layer(image, np.full((192, 192), 255), pose)
        np.testing.assert_allclose(rgb[48:240, 32:224], image, atol=1e-9)
        self.assertTrue((opacity[48:240, 32:224] == 1).all())
        moved = score.register(rgb, pose)
        np.testing.assert_allclose(moved, image, atol=1e-9)
        value = score.sample(image, np.array([[40.0]]), np.array([[30.5]]))
        self.assertAlmostEqual(value[0, 0, 0], 40.0)

    def test_wrong_angle_and_half_pixel_detected(self):
        x, y = score.grid(192)
        # Asymmetric texture makes a wrong rotation and subpixel shift observable.
        image = np.stack((x, y, (x * 3 + y * 7) % 251), axis=-1)
        alpha = np.full((192, 192), 255, dtype=np.uint8)
        pose = dict(x=9, y=8, angle=15, scale=0.85)
        ref, opacity, _, _ = score.warp_layer(image, alpha, pose)
        region = score.erode(opacity > 0.999, 4)
        for wrong in (dict(pose, angle=-15), dict(pose, x=9 + 0.5 / 16)):
            altered, _, _, _ = score.warp_layer(image, alpha, wrong)
            self.assertGreater(score.mae(ref[region], altered[region]), 0.1)
        self.assertAlmostEqual(score.mae(ref[region], ref[region]), 0, places=4)

    def test_measure_detects_background_change(self):
        x, y = score.grid(192)
        texture = np.stack((x, y, (3 * x + 7 * y) % 256), axis=-1).astype(np.uint8)
        layers = {obj: texture for obj in score.OBJECTS}
        alphas = {
            obj: np.full((192, 192), 255, dtype=np.uint8) for obj in score.OBJECTS
        }
        poses = dict(ninja=dict(x=1, y=1), box=dict(x=18, y=18))
        plate = np.full((512, 512, 3), 80, dtype=np.uint8)
        scene = plate.copy()
        scene[16:208, 16:208] = texture
        scene[288:480, 288:480] = texture
        metrics, registered, control = score.measure(
            scene, plate, layers, alphas, poses
        )
        self.assertEqual(metrics["background"]["mismatched_pixels"], 0)
        self.assertEqual(metrics["ninja"]["interior_rgb_mae"], 0)
        np.testing.assert_array_equal(registered, texture)
        np.testing.assert_array_equal(control, texture)
        scene[0, 0, 0] += 1
        metrics, _, _ = score.measure(scene, plate, layers, alphas, poses)
        self.assertEqual(metrics["background"]["mismatched_pixels"], 1)
        self.assertEqual(metrics["background"]["max_channel_error"], 1)

    def test_invalid_pose_rejected(self):
        for pose in (dict(x=0, y=0, scale=0), dict(x=0, y=0, angle=float("nan"))):
            with self.assertRaises(ValueError):
                score.parameters(pose)


if __name__ == "__main__":
    unittest.main()
