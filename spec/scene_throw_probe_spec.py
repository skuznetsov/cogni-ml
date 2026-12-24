import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import scene_throw_probe as probe


class FixedFrameProbe(unittest.TestCase):
    def test_noisy_input_is_seeded_and_checked(self):
        z = np.zeros((1024, 64), "f4")
        x = probe.sample_image(z, 0.35)
        self.assertEqual(x.tobytes(), probe.sample_image(z, 0.35).tobytes())
        self.assertEqual(x.dtype, np.float32)
        for sigma in (0, 1, float("nan")):
            with self.assertRaises(ValueError):
                probe.sample_image(z, sigma)

    def test_rejects_modified_conditioning_and_trace(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            held = folder / "held"
            held.mkdir()
            prompt = probe.prompts()["held"]
            (held / "prepared.txt").write_text(prompt)
            payload = held / "qwen_image21_conditioning.bin"
            payload.write_bytes(b"abc")
            (held / "qwen_image21_conditioning.json").write_text(
                json.dumps(
                    {
                        "prompt": prompt,
                        "payload_sha256": probe.sha(payload),
                    }
                )
            )
            self.assertEqual(
                probe.condition(folder, "held", "qwen"), probe.sha(payload)
            )
            payload.write_bytes(b"abd")
            with self.assertRaisesRegex(ValueError, "Conditioning mismatch"):
                probe.condition(folder, "held", "qwen")
            trace = folder / "trace"
            trace.mkdir()
            for phase in probe.PHASES:
                (trace / (phase + ".json")).write_text(
                    json.dumps(
                        {"trace": probe.sha(payload), "clean": probe.sha(payload)}
                    )
                )
                for ext in (".clean", ".trace"):
                    (trace / (phase + ext)).write_bytes(payload.read_bytes())
            probe.check_donors(folder)
            (trace / "impact.trace").write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "Changed donor"):
                probe.check_donors(folder)

    def test_same_source_and_all_tokens(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp).resolve()
            (d / "trace").mkdir()
            (d / "shared.sample").write_bytes(b"same")

            def runner(cmd, check):
                self.assertTrue(check)
                jobs = json.loads(cmd[2].read_text())
                self.assertNotIn("rows", jobs[0])
                self.assertEqual(jobs[1]["rows"], list(range(1024)))
                self.assertEqual(jobs[1]["sigma"], jobs[0]["sigma"])
                for job in jobs:
                    self.assertEqual(Path(job["input"]).resolve(), d / "shared.sample")
                    Path(job["output"]).write_bytes(bytes(1024 * 64 * 4))

            with patch.object(probe.subprocess, "run", side_effect=runner):
                probe.native(
                    d,
                    "qwen",
                    "held",
                    "held",
                    {"base": {}, "tap": {"trace": str(d / "d"), "branches_only": True}},
                    0.35,
                )
            self.assertTrue((d / "trace/tap.clean").is_file())

    def test_stream_control_matches_every_row_including_zero(self):
        rng = np.random.default_rng(20)
        src = rng.standard_normal((277, 36), dtype=np.float32)
        target = src + rng.normal(size=src.shape).astype("f4")
        target[0] = src[0]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "control"
            err = probe.random_stream(src, target, path)
            out = np.fromfile(path, "<f4").reshape(src.shape)
            self.assertLess(err, 1e-6)
            self.assertFalse(np.array_equal(out, target))
            np.testing.assert_allclose(
                np.linalg.norm(out - src, axis=1),
                np.linalg.norm(target - src, axis=1),
                rtol=2e-6,
            )
            np.testing.assert_array_equal(out[0], src[0])

    def test_order_is_undirected_and_ties_are_counted(self):
        d = np.abs(np.subtract.outer(np.arange(6), np.arange(6)))
        self.assertEqual(probe.path_rank(d)["at_most"], 2)
        self.assertEqual(probe.path_rank(d * 0)["at_most"], 720)
        self.assertGreater(
            probe.path_rank(d[[0, 2, 1, 3, 4, 5]][:, [0, 2, 1, 3, 4, 5]])["at_most"], 2
        )

    def test_projection_is_not_identity(self):
        result = probe.relative_metrics(
            np.array([2.0, 1.0]), np.zeros(2), np.array([2.0, 0.0])
        )
        self.assertEqual(result["projection"], 1)
        self.assertFalse(result["identical"])
        self.assertGreater(result["relative_error"], 0)
        with self.assertRaises(ValueError):
            probe.relative_metrics(np.ones(2), np.zeros(2), np.zeros(2))

    def test_peak_is_measured_afterwards_without_coordinates(self):
        x = np.zeros((1024, 2), "f4")
        y = x.copy()
        y[891] = [3, 4]
        r = probe.response_map(x, y)
        self.assertEqual((r["peak"], r["token"], r["level"][891]), (5, 891, 255))
        self.assertIsNone(probe.response_map(x, x)["token"])
        with self.assertRaises(ValueError):
            probe.response_map(x[:40], y[:40])


if __name__ == "__main__":
    unittest.main()
