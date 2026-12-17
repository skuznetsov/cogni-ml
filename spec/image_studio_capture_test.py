"""Offline checks for the Studio acquisition plan and artifact validation."""
import importlib.util
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest
import zlib

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("studio_capture", ROOT / "benchmarks/image_studio/capture.py")
capture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(capture)


def chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def png():
    header = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(b"\0\x10\x20\x30")) + chunk(b"IEND", b""))


class CaptureTests(unittest.TestCase):
    def test_instrumentation_preserves_arguments_and_worker_stdout(self):
        with tempfile.TemporaryDirectory(prefix="studio capture ") as temp:
            root = Path(temp)
            for name in capture.BINARIES:
                path = root / name
                path.write_text('#!/bin/sh\necho "$2"\necho trace >&2\n')
                path.chmod(0o700)
            bindir = capture.instrument(root, root)
            env = {"COGNI_STUDIO_BENCH_EVIDENCE": str(root)}
            result = subprocess.run([bindir / capture.GENERATOR, "--worker", "two words"],
                                    capture_output=True, env=env, check=True)
            self.assertEqual(result.stdout, b"two words\n")
            self.assertEqual((root/"qwen-worker-metal.log").read_text(), "trace\n")

    def test_plan_is_balanced_and_warmup_is_disjoint(self):
        cases = capture.read(capture.HERE / "cases.json")["cases"]
        self.assertEqual([c["id"] for c in cases], ["type", "layout", "materials", "scene"])
        for model, order in (("qwen-image21", "ABBA"), ("ideogram46", "BAAB")):
            blocks = [block for block in capture.BLOCKS if block[1] == model]
            self.assertEqual("".join(block[2] for block in blocks), order)
            for _, _, _, indices in blocks:
                warm = 3 if indices == (0, 1) else 0
                self.assertNotIn(warm, indices)
            for arm in "AB":
                self.assertEqual(sorted(i for _, _, a, ids in blocks if a == arm for i in ids), list(range(4)))

    def test_flags_are_explicit_and_isolated(self):
        paths = {key: "/models/" + key for key in capture.MODELS}
        for model in ("qwen-image21", "ideogram46"):
            env_a, flags_a = capture.environment(Path("/out"), Path("/bin"), model, "A", paths)
            env_b, flags_b = capture.environment(Path("/out"), Path("/bin"), model, "B", paths)
            key = ("QWEN_IMAGE21_ATTENTION_DIRECT" if model == "qwen-image21"
                   else "IDEOGRAM46_ATTENTION_LONG_DIRECT")
            self.assertEqual((flags_a[key], flags_b[key]), ("0", "1"))
            self.assertEqual({k for k in flags_a if flags_a[k] != flags_b[k]}, {key})
            self.assertTrue(all(env_a[k] == v for k, v in flags_a.items()))
            self.assertTrue(all(env_b[k] == v for k, v in flags_b.items()))
            self.assertEqual({k: flags_a[k] for k in capture.MODELS}, paths)
        baseline = capture.read(capture.HERE / "baseline-env.json")
        self.assertFalse(set(capture.MODELS) & baseline.keys())
        self.assertFalse(any(v.startswith("/") for v in baseline.values()))

    def test_png_checks_crc_and_truncation(self):
        data = png()
        self.assertEqual(capture.png_size(data), (1, 1))
        for bad in (data[:-1], data + b"x", data[:30] + bytes([data[30] ^ 1]) + data[31:]):
            with self.assertRaises(RuntimeError):
                capture.png_size(bad)


if __name__ == "__main__":
    unittest.main()
