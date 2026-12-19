"""Check three-arm benchmark scheduling and evidence without model execution."""

import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import qwen_image21_phase_multi_bench as bench


class Worker:
    def __init__(self):
        self.stdin = io.BytesIO()
        self.stdout = io.BytesIO(b"READY\n")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def wait(self):
        return 0


class MultiBenchSpec(unittest.TestCase):
    def run_bench(self, root, unstable=False, mismatched=False):
        rows = [dict(key=f"p{i}", dx=3, dy=0) for i in range(4)]
        (root / "rows.json").write_text(json.dumps(rows))
        zdir = root / "z" / "qwen"
        zdir.mkdir(parents=True)
        for row in rows:
            np.zeros((12, 12, 64), "f").tofile(zdir / (row["key"] + "_a.f32"))
        calls = []
        prepared = []
        renders = []
        counts = {}

        def fake_move(state, dx, dy, parent, net, stats):
            calls.append(net)
            counts[net] = counts.get(net, 0) + 1
            value = counts[net] if unstable else 1
            return state.copy(), state + np.float32(value)

        def fake_prepare(src, decode):
            prepared.append(src)
            return src

        def fake_render(worker, name, z):
            renders.append(name)
            if name != "warmup":
                (root / "png" / "qwen" / (name + ".png")).write_bytes(b"png")
            return 1.0

        for arm in ("multi", "regional"):
            folder = root / arm / "qwen"
            folder.mkdir(parents=True)
            meta = dict(
                method=arm,
                initial=arm if mismatched else "shared",
                seed=1,
                epochs=4,
                before={},
                sha256=arm,
            )
            (folder / "fit.json").write_text(json.dumps(meta))
        with (
            patch.object(
                bench,
                "load_multi",
                side_effect=lambda parent, path, codec: (path.name, None),
            ),
            patch.object(bench, "load_predictor", return_value=None),
            patch.object(bench, "load_student", return_value=("student", None)),
            patch.object(bench, "decoder_for", return_value=None),
            patch.object(bench, "prepare", side_effect=fake_prepare),
            patch.object(bench, "move", side_effect=fake_move),
            patch.object(bench, "render", side_effect=fake_render),
            patch.object(bench.subprocess, "Popen", return_value=Worker()),
        ):
            report = bench.bench(
                root,
                root,
                root / "student",
                root / "multi",
                root / "regional",
                "qwen",
                root,
                root,
                2,
            )
        return report, calls, prepared, renders

    def test_unmatched_checkpoints_are_rejected(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            self.assertRaisesRegex(ValueError, "matched"),
        ):
            self.run_bench(Path(tmp), mismatched=True)

    def test_interleaved_delivery_and_cached_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report, calls, prepared, renders = self.run_bench(root)
            self.assertEqual(len(prepared), 1)
            self.assertEqual(len(report["prepare_ms"]), 1)
            self.assertEqual(len(report["delivered"]), 12)
            self.assertEqual(len(report["synchronized"]), 24)
            self.assertEqual(
                calls[12:24], [m for i in range(4) for m in bench.order(i)]
            )
            self.assertEqual(len(renders), 24)
            self.assertEqual(len(list((root / "out" / "qwen").glob("*.f32"))), 16)
            self.assertEqual(len(list((root / "png" / "qwen").glob("*.png"))), 12)
            self.assertEqual(
                {x["method"] for x in report["synchronized"]}, set(bench.METHODS)
            )

    def test_rejects_nonrepeatable_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "Nonrepeatable"):
                self.run_bench(Path(tmp), unstable=True)


if __name__ == "__main__":
    unittest.main()
