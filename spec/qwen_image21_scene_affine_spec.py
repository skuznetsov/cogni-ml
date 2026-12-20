"""Independent synthetic checks for affine scene scoring."""

import unittest

import numpy as np

import qwen_image21_scene_affine_packet as packet
import qwen_image21_scene_affine_score as score
import qwen_image21_scene_arm_verify as arm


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


class BentPacketSpec(unittest.TestCase):
    @staticmethod
    def rig():
        return dict(
            elbow=dict(x=150, y=100),
            palm=dict(x=180, y=100),
            shoulder=dict(x=115, y=88),
            body=dict(x=95, y=135),
            side=1,
            radius=44,
            limit_y=122,
            root_x=132,
        )

    @staticmethod
    def fixture():
        pose = dict(
            ninja=dict(x=2, y=2, z=2, bend=25),
            box=dict(x=9, y=5, z=1),
            background="plate",
            cover="none",
        )
        names = ("plate", *packet.LAYERS)
        codes = {
            name: np.full((1024 if i == 0 else 144) * 64, i + 1, dtype="<u4")
            for i, name in enumerate(names)
        }
        y, x = np.indices((192, 192))
        masks = {
            "ninja-cutout": ((x > 40) & (y > 40) & (y < 150)).astype(int),
            "box-cutout": np.ones((192, 192)),
            "shutter": np.ones((192, 192)),
        }
        return pose, codes, masks

    @staticmethod
    def encode(pose, codes, masks):
        # Construct a synthetic packet, then mutate individual fields in tests.
        front = 0 if pose["ninja"]["z"] > pose["box"]["z"] else 1
        upper = (
            front if pose["cover"] == "none" else ("ninja", "box").index(pose["cover"])
        )
        top_slot = front if pose["cover"] == "none" else 2
        poses = (pose["ninja"], pose["box"])
        maps = []
        for index, slot in ((upper, top_slot), (1 - upper, 1 - upper)):
            bend = pose["ninja"].get("bend", 0) if slot == 0 else 0
            u, v, alpha = packet._project(
                poses[index], masks[packet.LAYERS[slot]], bend, BentPacketSpec.rig()
            )
            quant = np.floor(alpha + 0.5).astype("<u4")
            words = ((slot + 1) << 30) | (quant << 26)
            words |= np.floor(u.clip(0, 191) * 32 + 0.5).astype("<u4")
            words |= np.floor(v.clip(0, 191) * 32 + 0.5).astype("<u4") << 13
            words[quant == 0] = 0
            if maps:
                words[((maps[0] >> 26) & 15) == 15] = 0
                if top_slot != 0 and packet._encloses(poses[upper], poses[1 - upper]):
                    words[:] = 0
            maps.append(words)
        visible = {
            slot + 1
            for slot in range(3)
            if any(np.any(w >> 30 == slot + 1) for w in maps)
        }
        raw = b"SLM2" + (64).to_bytes(4, "little")
        for i, name in enumerate(("plate", *packet.LAYERS)):
            raw += (
                codes[name].tobytes() if i == 0 or i in visible else bytes(144 * 64 * 4)
            )
        return raw + b"".join(w.astype("<u4").tobytes() for w in reversed(maps))

    def test_pinned_pixel_guard(self):
        fixed = arm.fixed_pixels(arm.cases()["rest"], self.rig())
        rest = np.zeros((512, 512, 4), dtype=np.uint8)
        changed = rest.copy()
        changed[128, 211, 0] = 1  # Palm
        self.assertEqual(arm.compare(changed, rest, fixed), 1)
        for x, y in [(154, 125), (180, 165), (318, 350)]:  # Shoulder, knee, panel
            altered = changed.copy()
            altered[y, x, 3] = 1
            with self.assertRaisesRegex(ValueError, "pinned region"):
                arm.compare(altered, rest, fixed)

    def test_inverse_angle_and_bounds(self):
        u = np.array([179.5, 130.5, 149.5, 194.5])
        v = np.array([99.5, 99.5, 145.5, 99.5])
        a, b, valid = packet._bend_indices(u.copy(), v.copy(), 25, self.rig())
        self.assertAlmostEqual(a[0], 149.5 + 30 * np.cos(np.radians(25)))
        self.assertAlmostEqual(b[0], 99.5 - 30 * np.sin(np.radians(25)))
        np.testing.assert_array_equal(a[1:], u[1:])
        np.testing.assert_array_equal(b[1:], v[1:])
        self.assertTrue(valid.all())

    def test_packet_rejects_straight_tampered_and_wrong_slot(self):
        pose, codes, masks = self.fixture()
        raw = self.encode(pose, codes, masks)
        packet.validate(raw, codes, masks, pose, 64, self.rig())
        straight = dict(pose, ninja=dict(pose["ninja"], bend=0))
        with self.assertRaises(ValueError):
            packet.validate(
                self.encode(straight, codes, masks), codes, masks, pose, 64, self.rig()
            )
        offset = len(raw) - 2 * packet.AREA * 4
        words = np.frombuffer(raw, dtype="<u4", offset=offset).copy()
        index = np.flatnonzero(words)[0]
        for change in (1 << 13, 3 << 30):
            modified = words.copy()
            modified[index] ^= change
            with self.assertRaises(ValueError):
                packet.validate(
                    raw[:offset] + modified.tobytes(),
                    codes,
                    masks,
                    pose,
                    64,
                    self.rig(),
                )

    def test_missing_rig_and_mirrored_inverse(self):
        pose, codes, masks = self.fixture()
        raw = self.encode(pose, codes, masks)
        with self.assertRaisesRegex(ValueError, "requires an arm rig"):
            packet.validate(raw, codes, masks, pose, 64)
        rig = self.rig()
        rig["side"] = -1
        rig["elbow"]["x"] = 42
        rig["root_x"] = 60
        u, v = np.array([11.5]), np.array([99.5])
        a, b, valid = packet._bend_indices(u, v, 25, rig)
        self.assertTrue(valid.all())
        self.assertAlmostEqual(a[0], 41.5 - 30 * np.cos(np.radians(25)))
        self.assertAlmostEqual(b[0], 99.5 - 30 * np.sin(np.radians(25)))

    def test_inverse_source_guard_and_unbent_without_rig(self):
        rig = self.rig()
        # The output lies below the limit but its inverse rotation crosses it.
        x = np.array([174.5])
        y = np.array([116.5])
        _, _, valid = packet._bend_indices(x, y, -55, rig)
        self.assertFalse(valid[0])
        pose, codes, masks = self.fixture()
        straight = dict(pose, ninja=dict(pose["ninja"], bend=0))
        packet.validate(self.encode(straight, codes, masks), codes, masks, straight, 64)

    def test_invalid_rig_rejected(self):
        for change in (
            dict(side=0),
            dict(side=True),
            dict(radius=0),
            dict(limit_y=float("nan")),
            dict(elbow={}),
        ):
            with self.assertRaises(ValueError):
                packet._rig(dict(self.rig(), **change))

    def test_bend_validation_and_shutter(self):
        pose, codes, masks = self.fixture()
        for bend in (True, None, "2", float("nan"), float("inf"), -56, 36):
            bad = dict(pose, ninja=dict(pose["ninja"], bend=bend))
            with self.assertRaises(ValueError):
                packet.validate(
                    self.encode(pose, codes, masks), codes, masks, bad, 64, self.rig()
                )
        bad = dict(pose, box=dict(pose["box"], bend=0))
        with self.assertRaises(ValueError):
            packet.validate(
                self.encode(pose, codes, masks), codes, masks, bad, 64, self.rig()
            )
        covered = dict(pose, cover="ninja")
        raw = self.encode(covered, codes, masks)
        packet.validate(raw, codes, masks, covered, 64, self.rig())
        straight = dict(covered, ninja=dict(covered["ninja"], bend=0))
        self.assertEqual(raw, self.encode(straight, codes, masks))


if __name__ == "__main__":
    unittest.main()
