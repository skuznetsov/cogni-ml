"""CPU checks for clockwise coordinates, support, and field loss."""

import copy
import unittest

import mlx.core as mx
import numpy as np

from qwen_image21_phase_rotation import (
    SIDE,
    coordinates,
    evaluate,
    field_loss,
    known_answer,
    offset,
    rotate_canvas,
    token_support,
    validate,
)


def row():
    return dict(
        key="tr_rotation90",
        split="test",
        shape=0,
        rotation=90,
        dx=11,
        dy=11,
        a=dict(x=58, y=65, z=70),
        b=dict(x=69, y=76, z=70),
    )


class RotationSpec(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        mx.set_default_device(mx.cpu)

    def test_known_answer_requires_every_supported_cell_and_keeps_original_bytes(self):
        src = np.zeros((2, 2, 3), dtype="f")
        src[0, 0, 0] = -0.0
        fitted = src.copy()
        fitted[1, 0, 2] = 1
        b = np.ones_like(src)
        out = known_answer(src, fitted, b, 1)
        self.assertEqual(out[0].tobytes(), src[0].tobytes())
        self.assertEqual(out[1, 0].tobytes(), b[1, 0].tobytes())
        with self.assertRaisesRegex(ValueError, "support"):
            known_answer(src, fitted, b, 2)
        with self.assertRaisesRegex(ValueError, "finite"):
            known_answer(src, fitted, b * np.nan, 1)

    def test_reject_mismatched_metadata(self):
        validate(row())
        for field, value in (
            ("rotation", -90),
            ("rotation", 0),
            ("rotation", 90.0),
            ("dx", 12),
            ("key", "other"),
            ("shape", 1),
        ):
            bad = copy.deepcopy(row())
            bad[field] = value
            with self.assertRaises(ValueError):
                validate(bad)

    def test_reject_clipped_scoring_region_before_inference(self):
        r = row()
        r["b"]["y"] = 32
        r["dy"] = 32 - r["a"]["y"]
        with self.assertRaisesRegex(ValueError, "aperture"):
            validate(r)

    def test_rotation_and_signed_offset(self):
        r = row()
        self.assertEqual(offset(r), (-58, 18))
        src = np.arange(SIDE * SIDE, dtype=np.float32).reshape(1, SIDE, SIDE, 1)
        actual = np.asarray(rotate_canvas(mx.array(src)))
        expected = np.rot90(src, k=-1, axes=(1, 2))
        np.testing.assert_array_equal(actual, expected)
        yy, xx = coordinates(r)
        # Every destination coordinate maps back to its source-local point.
        np.testing.assert_array_equal(
            actual[0, yy - offset(r)[1], xx - offset(r)[0], 0],
            src[
                0,
                r["a"]["y"] + np.mgrid[-25:25, -35:35][0],
                r["a"]["x"] + np.mgrid[-25:25, -35:35][1],
                0,
            ],
        )

    def test_support_includes_both_footprints_and_halo(self):
        src = np.zeros((1, SIDE, SIDE, 3), np.float32)
        src[0, 70, 60] = 1
        mask = token_support(src, row())
        # Source pixel (60,70) moves to (63,78) for the fixture.
        dx, dy = offset(row())
        for x, y in ((60, 70), (SIDE - 1 - 70 + dx, 60 + dy)):
            self.assertTrue(mask[y // 16, x // 16])
            self.assertTrue(
                mask[y // 16 - 1 : y // 16 + 2, x // 16 - 1 : x // 16 + 2].all()
            )
        self.assertFalse(mask[-1, -1])
        with self.assertRaises(ValueError):
            token_support(np.zeros_like(src), row())

    def test_gold_enclosure_is_not_a_true_hole(self):
        r = row()
        yy, xx = coordinates(r)
        y, x = np.mgrid[-25:25, -35:35]
        image = np.empty((SIDE, SIDE, 3), float)
        image[:] = np.array([178, 122, 83]) / 255
        mask = np.zeros_like(image)
        marks = np.zeros_like(image)
        obj = (abs(x) < 30) & (abs(y) < 21)
        hole = (x - 23) ** 2 + (y + 10) ** 2 < 3.1**2
        geom = obj & ~hole
        mask[yy, xx, 2] = geom
        tile = image[yy, xx]
        tile[geom] = np.array([35, 70, 75]) / 255
        ring = ((x - 23) ** 2 + (y + 10) ** 2 < 6**2) & geom
        tile[ring] = np.array([235, 183, 91]) / 255
        for ch, (cx, cy) in enumerate(((-10, -8), (6, -5), (-3, 8))):
            spot = (abs(x - cx) <= 2) & (abs(y - cy) <= 2)
            tile[spot] = np.eye(3)[ch]
            marks[yy[spot], xx[spot], ch] = 1
        stripe = (x >= -21) & (x < -19) & (y >= -13) & (y < 13)
        v = np.cos(np.pi / 2 * (y[stripe] - 0.5))
        tile[stripe] = (np.array([155, 128, 89]) + v[:, None] * [58, 70, -36]) / 255
        image[yy, xx] = tile
        fake = image.copy()
        fake[yy[hole], xx[hole]] = np.array([235, 183, 91]) / 255
        result = evaluate(r, image, image, fake, mask, marks)
        self.assertTrue(result["topology"]["raw"]["150"]["pass_"])
        self.assertFalse(result["topology"]["candidate"]["150"]["pass_"])
        self.assertEqual(result["topology"]["candidate"]["150"]["true_hole_iou"], 0)

    def test_loss_matches_native_rotated_field(self):
        rng = np.random.default_rng(7)
        src = rng.uniform(size=(1, SIDE, SIDE, 3)).astype("f")
        dx, dy = offset(row())
        rotated = np.rot90(src, k=-1, axes=(1, 2))
        target = np.zeros_like(src)
        target[:, max(0, dy) : SIDE - max(0, -dy), max(0, dx) : SIDE - max(0, -dx)] = (
            rotated[:, max(0, -dy) : SIDE - max(0, dy), max(0, -dx) : SIDE - max(0, dx)]
        )
        w = mx.ones((1, SIDE, SIDE, 1))
        loss = field_loss(mx.array(src), mx.array(target), w, row())
        wrong = field_loss(mx.array(src), mx.array(target[:, :, ::-1].copy()), w, row())
        self.assertLess(float(loss), 1e-5)
        self.assertGreater(float(wrong), 0.01)


if __name__ == "__main__":
    unittest.main()
