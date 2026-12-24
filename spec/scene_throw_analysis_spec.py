import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from scene_throw_analysis import PHASES, analyze, describe, open_array, write_patch


class SceneThrowAnalysisSpec(unittest.TestCase):
    def test_streamed_metrics_match_direct_calculation(self):
        x = np.random.default_rng(91).normal(size=(6, 7, 11)).astype("f4")
        got = describe(list(x), chunk_tokens=2)
        flat = x.astype("f8").reshape(6, -1)
        centered = flat - flat.mean(0)
        unit = centered / np.linalg.norm(centered, axis=1, keepdims=True)
        distance = np.sqrt(((flat[:, None] - flat[None, :]) ** 2).mean(-1))
        np.testing.assert_allclose(got["phase_cosine"], unit @ unit.T, atol=1e-14)
        np.testing.assert_allclose(got["phase_distance"], distance, atol=3e-8)
        residual = x.astype("f8") - x.mean(axis=1, keepdims=True, dtype="f8")
        expected = np.sqrt(((residual[:, None] - residual[None, :]) ** 2).mean((2, 3)))
        np.testing.assert_allclose(got["residual_distance"], expected, atol=3e-8)
        np.testing.assert_allclose(
            np.square(got["broadcast_distance"]) + np.square(got["residual_distance"]),
            distance**2,
            atol=1e-12,
        )
        np.testing.assert_allclose(got["adjacent_rms"], np.diag(distance, 1))
        np.testing.assert_allclose(got["held_distance"], distance[0])
        self.assertAlmostEqual(got["rms_contrast"], np.sqrt((centered**2).mean()))
        self.assertAlmostEqual(
            got["normalized_response"],
            np.linalg.norm(flat[3] - flat[0])
            / (np.linalg.norm(flat[0]) + np.linalg.norm(flat[3]) + 1e-12),
        )
        diff = np.diff(flat, axis=0)
        diff /= np.linalg.norm(diff, axis=1, keepdims=True)
        np.testing.assert_allclose(got["transition_cosine"], diff @ diff.T, atol=1e-14)

    def test_pure_prompt_broadcast_has_no_spatial_response(self):
        x = np.random.default_rng(38).normal(size=(17, 11))
        got = describe([x + i for i in range(6)], chunk_tokens=4)
        np.testing.assert_allclose(got["residual_distance"], 0)
        np.testing.assert_allclose(got["broadcast_distance"], got["phase_distance"])

    def test_identical_and_nonfinite_are_handled(self):
        x = np.ones((3, 4), dtype="f4")
        got = describe([x] * 6, chunk_tokens=1)
        self.assertEqual(got["rms_contrast"], 0)
        self.assertEqual(got["normalized_response"], 0)
        self.assertIsNone(got["phase_cosine"][0][0])
        self.assertIsNone(got["transition_cosine"][0][0])
        bad = x.copy()
        bad[0, 0] = np.inf
        with self.assertRaises(ValueError):
            describe([x, x, bad, x, x, x])
        with self.assertRaises(ValueError):
            describe([x] * 5)

    def test_patch_matches_dose_after_float32_rounding(self):
        rng = np.random.default_rng(2)
        held = rng.normal(size=(19, 31)).astype("f4")
        apex = (held + rng.normal(size=held.shape)).astype("f4")
        apex[0] = held[0]
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            stats = write_patch(directory, "attn", held, apex, seed=123, chunk_tokens=4)

            def read(name):
                return np.fromfile(directory / f"attn-{name}.f32", dtype="<f4").reshape(
                    held.shape
                )

            np.testing.assert_array_equal(read("self"), held)
            np.testing.assert_array_equal(read("apex"), apex)
            random = read("random")
            self.assertFalse(np.array_equal(random, apex))
            np.testing.assert_array_equal(random[0], held[0])
            requested = np.linalg.norm(apex.astype("f8") - held, axis=1)
            actual = np.linalg.norm(random.astype("f8") - held, axis=1)
            np.testing.assert_allclose(actual, requested, rtol=1e-6, atol=1e-12)
            self.assertEqual(stats["nonzero_rows"], 18)
            self.assertLess(stats["row_relative_error_max"], 1e-6)
            write_patch(directory, "attn", held, apex, seed=123, chunk_tokens=4)
            np.testing.assert_array_equal(read("random"), random)

    def test_full_analysis_selects_branches_independently(self):
        layout = (3, 4, 5, 2)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            trace = root / "trace"
            trace.mkdir()
            for i, phase in enumerate(PHASES):
                x = np.ones((3, 2, 4, 5), dtype="<f4")
                scale = (0, 0.2, 0.5, 1, 0.6, 0.1)[i]
                x[2, 0] += 4 * scale
                x[1, 1] += 2 * scale
                x.tofile(trace / f"{phase}.trace")
                np.full((4, 2), i, dtype="<f4").tofile(trace / f"{phase}.clean")
            profile = analyze(root, "qwen", layout=layout, chunk_tokens=2)
            self.assertEqual(
                json.loads((root / "sites.json").read_text()), {"attn": 2, "ffn": 1}
            )
            self.assertEqual(profile["branches"]["attn"]["ranking"], [2, 0, 1])
            self.assertEqual(profile["branches"]["ffn"]["ranking"], [1, 0, 2])
            self.assertEqual(
                profile["clean_latent"]["held_distance"], [0, 1, 2, 3, 4, 5]
            )
            self.assertEqual(json.loads((root / "profile.json").read_text()), profile)
            self.assertEqual(len(list((root / "patch").glob("*.f32"))), 6)

    def test_wrong_file_size_and_bad_values_fail_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bad"
            path.write_bytes(b"123")
            with self.assertRaises(ValueError):
                open_array(path, (1, 1))
            bad = np.zeros((2, 3), dtype="f4")
            bad[0, 0] = np.nan
            with self.assertRaises(ValueError):
                write_patch(Path(temp), "ffn", bad, bad)
            self.assertFalse(list(Path(temp).glob("*.tmp")))


if __name__ == "__main__":
    unittest.main()
