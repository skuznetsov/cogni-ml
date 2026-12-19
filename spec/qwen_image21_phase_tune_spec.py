"""Check the actual training geometry, signed shifts and detail sensitivity."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import mlx.core as mx
import numpy as np

import qwen_image21_phase_fit as phase
import qwen_image21_phase_tune as tune


class TuneSpec(unittest.TestCase):
    def test_repack_in_world_order_and_gradient(self):
        rng = np.random.default_rng(78)
        affine = np.stack((rng.uniform(-1, 0, 128), rng.uniform(1, 2, 128))).astype("f")
        for stride, shape in [(8, (2, 24, 24, 32)), (16, (2, 12, 12, 64))]:
            data = rng.standard_normal(shape).astype("f")
            mu = rng.random(shape[-1], dtype="f")
            std = mu + 0.5
            for axis in ("x", "y"):
                a = data if axis == "x" else data.swapaxes(1, 2)
                z = a * std + mu
                expected = phase.pack(z, affine) if stride == 8 else z

                def render(x):
                    return tune.world(
                        x, axis, stride, *map(mx.array, (mu, std, affine))
                    )

                np.testing.assert_allclose(
                    np.asarray(render(mx.array(data))), expected, atol=2e-6
                )
                g = mx.grad(lambda v: mx.sum(render(v)))(mx.array(data))
                self.assertGreater(float(mx.min(g)), 0.0)

    def test_schedule(self):
        rows = [
            dict(identity=i, x=x, y=0, split="train" if i < 2 else "val")
            for i in range(3)
            for x in (0, 2, 8, 11, 15)
        ]
        for stride in (8, 16):
            pairs = tune.sample(rows, "x", "train", stride, 6, 1061)
            self.assertEqual(len(set(map(tuple, pairs))), 12)
            self.assertEqual(set(np.sign(pairs[:, 2])), {-1, 1})
            self.assertTrue(np.all(pairs[:, 2] % stride != 0))
            for a, b, d in pairs:
                self.assertLess(a, 10)
                self.assertEqual(a // 5, b // 5)
                self.assertEqual(d, rows[b]["x"] - rows[a]["x"])

    def test_preflight_detects_wrong_gradient_even_when_rgb_matches(self):
        z = np.full((8, 8, 3), 0.4, dtype="f")
        label = z + 0.1
        ref = np.full(z.shape, 102, dtype=np.uint8)
        check = tune.preflight(lambda x: x, z, label, ref)
        self.assertAlmostEqual(check["finite_difference_ratio"], 1.0, places=2)
        with self.assertRaisesRegex(ValueError, "Bad decoder gradient"):
            tune.preflight(lambda x: 2 * x - mx.stop_gradient(x), z, label, ref)
        with self.assertRaisesRegex(ValueError, "Native parity"):
            tune.preflight(lambda x: x, z, label, ref + 10)

    def test_rejects_split_leakage_before_reading_weights(self):
        rows = [dict(identity=1, key=s, split=s) for s in ("train", "val")]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "calibration.json").write_text(json.dumps(rows))
            with self.assertRaisesRegex(ValueError, "disjoint"):
                tune.fit(root, root / "parent", root / "out", "qwen", None, None)
            self.assertFalse((root / "out").exists())

    def test_loss_sees_phase_and_background(self):
        y = np.full((1, 32, 32, 3), 0.5, dtype="f")
        y[:, 8:24, 9:22] = 0.1
        y[:, 8:24:2, 10:12] = 0.9
        wrong = y.copy()
        wrong[:, 8:24, 10:12] = wrong[:, 8:24, 10:12][:, ::-1].copy()
        bg = y.copy()
        bg[:, :4] += 0.1

        def loss(x):
            return tune.render_loss(x, mx.array(y))

        self.assertAlmostEqual(float(loss(mx.array(y))), 0.0, places=6)
        for bad in (wrong, bg):
            value, g = mx.value_and_grad(loss)(mx.array(bad))
            self.assertGreater(float(value), 0.0)
            self.assertLess(float(loss(mx.array(bad) - g)), float(value))


if __name__ == "__main__":
    unittest.main()
