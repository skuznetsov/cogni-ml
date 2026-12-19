"""Numerical checks for offline source estimation. No model assets needed."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from qwen_image21_train_light_analyzer import descriptor, features, fit, manifest, predict, targets
from qwen_image21_evaluate_light_analyzer import colors, errors, score


def row(key="a0", ident="a", split="test", **kwargs):
    rec = dict(key=key, id=ident, kind="portrait", split=split, variant="base",
               az=45, el=0, rgb=[2, 1, 0.5], ev=0, diameter=6)
    return {**rec, **kwargs}


class SourceTest(unittest.TestCase):
    def test_angles_exposure_and_channel_order(self):
        y = targets([row()])
        ref = targets([row(az=-45, ev=-1.5, rgb=[4, 2, 1], diameter=40)])
        err = errors(y, ref)
        self.assertAlmostEqual(err["direction_deg"], 90)
        self.assertLess(err["color_deg"], 2e-6)
        self.assertAlmostEqual(err["intensity_ev"], 1.5)
        self.assertAlmostEqual(err["diameter_deg"], 34)
        np.testing.assert_allclose(colors(y), [[12 / 7, 6 / 7, 3 / 7]])
        self.assertGreater(errors(y, targets([row(rgb=[0.5, 1, 2])]))["color_deg"], 40)
        self.assertAlmostEqual(errors(y, targets([row(el=90)]))["direction_deg"], 90)

    def test_block_order_matches_native_fixture(self):
        j, i, k = np.indices((32, 32, 64))
        v = descriptor(j * 2 + i + k * 100)
        np.testing.assert_allclose(v[[0, 1, 256, 32 * 64, 34 * 64, 35 * 64]],
                                   [10.5, 110.5, 26.5, 46.5, 1, 2])

    def test_split_and_matching_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.json"
            for other in (row("a1", split="train"), row("a1", split="valid"),
                          row("a1", pair="a0", diameter=40, az=4),
                          row("a1", split="stress", pair="a0", diameter=20),
                          row("../a"), row()):
                path.write_text(json.dumps([row(), other]))
                with self.assertRaises(ValueError):
                    manifest(path)
            path.write_text(json.dumps([row(), row("a1", diameter=40, pair="a0")]))
            self.assertEqual(len(manifest(path)), 2)

    def test_duplicated_latent_across_different_subjects(self):
        with tempfile.TemporaryDirectory() as tmp:
            for key in ("x", "y"):
                (Path(tmp) / (key + ".f32")).write_bytes(bytes(4096 * 64))
            seen = {}
            features([row("x", "a", "train")], Path(tmp), "qwen", seen)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                features([row("y", "b")], Path(tmp), "qwen", seen)

    def test_size_order_is_independent_of_manifest_order_and_stress(self):
        rows = [row(), row("a1", pair="a0", diameter=40), row("a2", diameter=40),
                row("a3", diameter=6, pair="a2"), row("a4", split="stress", pair="a0", variant="tint")]
        pred = targets(rows)
        pred[4, 4] = 1
        pred[3, 5] = np.log2(42)
        report = score(rows, {"spatial": pred})["portrait"]
        self.assertEqual(report["spatial"]["n"], 4)
        self.assertEqual(report["size_pairs"]["ordered"], 1)
        self.assertAlmostEqual(report["size_pairs"]["mean_gap_deg"], 16)
        self.assertAlmostEqual(report["tint"]["drift"]["intensity_ev"], 1)

    def test_learn_and_fold_on_known_linear_data(self):
        rng = np.random.default_rng(184)
        x = rng.normal(size=(80, 16))
        y = x @ rng.normal(size=(16, 6))
        weights, _, _ = fit(x[:50], y[:50], x[50:60], y[50:60])
        mae = np.abs(predict(weights, x[60:]) - y[60:]).mean()
        self.assertLess(mae, 0.1)
        self.assertEqual(weights[2].shape, (16, 64))
        with self.assertRaises(ValueError):
            fit(x[:50], np.ones((50, 6)), x[50:], y[50:])


if __name__ == "__main__":
    unittest.main()
