"""Focused tests for the offline vision probe."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import qwen4_vision_scene_probe as probe


class VisionProbeTests(unittest.TestCase):
    def test_native_patch_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            native = np.zeros((8, 8, 2, 2, probe.WIDTH), dtype="<f4")
            for y in range(8):
                for x in range(8):
                    for dy in range(2):
                        for dx in range(2):
                            native[y, x, dy, dx, 0] = (2 * y + dy) * 16 + 2 * x + dx
                            native[y, x, dy, dx, 1] = 1
            native.tofile(root / "frame.layer0.f32")
            actual = probe.load_tap(root, "frame", 0)
            self.assertEqual(actual.shape, (256, probe.WIDTH))
            expected = np.zeros((256, probe.WIDTH), dtype="f4")
            expected[:, 0] = np.arange(256)
            expected[:, 1] = 1
            np.testing.assert_allclose(actual, probe.unit(expected - expected.mean(0)))
            native[0, 0, 0, 0, 0] = np.nan
            native.tofile(root / "frame.layer0.f32")
            with self.assertRaises(ValueError):
                probe.load_tap(root, "frame", 0)

    def test_held_out_features_do_not_fit_model(self):
        subjects, train, test = probe.fixtures()
        rng = np.random.default_rng(42)
        features = {
            i: rng.normal(size=(256, 32)).astype("f4") for i in train + test[:1]
        }
        model, z, _, _ = probe.fit_probe(features, subjects, train)
        features[test[0]] *= 1000
        changed, zz, _, _ = probe.fit_probe(features, subjects, train)
        for a, b in zip(model, changed, strict=True):
            np.testing.assert_allclose(a, b)
        for i in train:
            np.testing.assert_allclose(z[i], zz[i])

    def test_rejects_invalid_block_subsets_before_loading_images(self):
        for blocks in ([], [2, 2], [-1], [27]):
            with (
                self.subTest(blocks=blocks),
                self.assertRaisesRegex(ValueError, "blocks"),
            ):
                probe.run(None, None, None, blocks=blocks)

    def test_full_run_with_synthetic_features(self):
        subjects, train, test = probe.fixtures()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            requests = root / "requests"
            requests.mkdir()
            names = train + test
            primary = [{"id": i, "noise_number": n} for n, i in enumerate(names)]
            control = [dict(r, id="donor_" + r["id"]) for r in primary]
            for key, data in (("primary", primary), ("control", control)):
                (requests / (key + ".json")).write_text(json.dumps(data))

            manifest = root / "images.json"
            manifest.write_text(
                json.dumps([{"id": i, "pose": i + ".png"} for i in names])
            )

            def synthetic(_root, name, block):
                seed = sum(ord(c) for c in name) * 100 + block
                return np.random.default_rng(seed).normal(size=(256, 32)).astype("f4")

            with (
                patch.object(probe, "BLOCKS", (0, 1)),
                patch.object(probe, "load_tap", synthetic),
            ):
                probe.run(root, requests, root / "out", manifest)
                probe.run(root, requests, root / "subset", manifest, blocks=[1, 0])
            selected = json.loads((root / "subset/readout.json").read_text())
            self.assertEqual(
                selected, json.loads((root / "out/readout.json").read_text())
            )
            for block in [1, 0]:
                saved = json.loads((root / f"subset/readout-{block}.json").read_text())
                self.assertEqual(saved["block"], block)
                if block == selected["block"]:
                    self.assertEqual(saved, selected)
            self.assertFalse((root / "out/readout-0.json").exists())
            palms = json.loads((root / "out/palms.json").read_text())
            self.assertEqual([p["id"] for p in palms], test)
            self.assertEqual(sum(len(p["palms"]) for p in palms), 47)
            self.assertTrue(all(set(p) == {"id", "pose", "palms"} for p in palms))
            result = json.loads((root / "out/results.json").read_text())
            self.assertEqual(result["n_test"], 47)
            self.assertEqual(result["geometry"]["paired_n"], 32)
            self.assertEqual(len(result["layers"]["0"]["arms"]), 47)
            self.assertIn(result["selected_block"], (0, 1))
            self.assertIn("paired_geometry", result)
            self.assertIn("paired_donor", result["layers"]["0"])
            readout = json.loads((root / "out/readout.json").read_text())
            self.assertEqual(readout["block"], result["selected_block"])
            self.assertEqual(np.shape(readout["mean"]), (30,))
            self.assertEqual(np.shape(readout["weights"]), (30, 2))
            gallery = json.loads((root / "out/examples.json").read_text())
            self.assertEqual(gallery["preferred"], f"Block {result['selected_block']}")
            self.assertEqual(len(gallery["frames"]), 2)
            for frame in gallery["frames"]:
                self.assertEqual(len(frame["arms"]), 2)
                self.assertEqual(
                    set(frame["arms"][0]["methods"]),
                    {"Block 0", "Block 1", "Paired 0", "Paired 1"},
                )


if __name__ == "__main__":
    unittest.main()
