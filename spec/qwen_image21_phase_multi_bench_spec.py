"""Check three-arm benchmark scheduling and evidence without model execution."""

import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import qwen_image21_phase_multi_bench as bench
import qwen_image21_phase_detail_bench as detail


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


class DetailBenchSpec(unittest.TestCase):
    def fixtures(self, root, codec):
        methods = detail.methods_for(codec)
        paths = {m: root / m for m in methods}
        for i, method in enumerate(methods):
            folder = paths[method] / codec
            folder.mkdir(parents=True)
            info = dict(method=method, codec=codec, sha256=str(i + 1) * 64)
            if i:
                before = dict(
                    object=1,
                    contour=2,
                    background=3,
                    global_=4,
                    amplitude=1,
                    phase=1,
                    latent=5,
                )
                before["global"] = before.pop("global_")
                if method == "guided":
                    before["latent"] = 6
                info.update(
                    initial="1" * 64,
                    seed=719,
                    epochs=4,
                    before=before,
                    teacher_sha256=("b" if method == "guided" else "a") * 64,
                )
            (folder / "fit.json").write_text(json.dumps(info))
        return paths

    def test_metadata_rejects_unmatched_and_duplicate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = self.fixtures(root, "qwen")
            self.assertEqual(len(detail.metadata_for(paths, "qwen")), 4)
            path = paths["spectral"] / "qwen" / "fit.json"
            original = json.loads(path.read_text())
            for key, value in (
                ("initial", "0" * 64),
                ("seed", 1),
                ("epochs", 3),
                ("sha256", "2" * 64),
                ("teacher_sha256", "c" * 64),
                ("before", dict(original["before"], object=9)),
                ("method", "continued"),
                ("codec", "ideogram"),
            ):
                with self.subTest(key=key):
                    path.write_text(json.dumps(dict(original, **{key: value})))
                    with self.assertRaises(ValueError):
                        detail.metadata_for(paths, "qwen")
            path.write_text(json.dumps(original))
            guided = paths["guided"] / "qwen" / "fit.json"
            info = json.loads(guided.read_text())
            info["teacher_sha256"] = "a" * 64
            guided.write_text(json.dumps(info))
            with self.assertRaises(ValueError):
                detail.metadata_for(paths, "qwen")

    def test_codec_schedules_and_delivery(self):
        for codec, channels in (("qwen", 64), ("ideogram", 128)):
            with self.subTest(codec=codec), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                self.fixtures(root, codec)
                methods = detail.methods_for(codec)
                n = len(methods)
                for i in range(n):
                    self.assertEqual(
                        [bench.rotate(methods, i, r)[0] for r in range(n)],
                        list(methods[i:] + methods[:i]),
                    )
                (root / "rows.json").write_text(
                    json.dumps([dict(key=f"p{i}", dx=3, dy=0) for i in range(n)])
                )
                zdir = root / "z" / codec
                zdir.mkdir(parents=True)
                for i in range(n):
                    np.zeros((12, 12, channels), "f").tofile(zdir / f"p{i}_a.f32")
                calls = []

                def fake_move(state, dx, dy, parent, net, stats):
                    calls.append(net)
                    return state.copy(), state + np.float32(1)

                with (
                    patch.object(detail, "load_predictor", return_value=None),
                    patch.object(
                        detail, "load_multi", side_effect=lambda p, d, c: (d.name, None)
                    ),
                    patch.object(bench, "decoder_for", return_value=None),
                    patch.object(bench, "prepare", side_effect=lambda src, dec: src),
                    patch.object(bench, "move", side_effect=fake_move),
                    patch.object(bench, "render", return_value=1.0),
                    patch.object(bench.subprocess, "Popen", return_value=Worker()),
                ):
                    report = detail.bench(
                        root, root, root / "regional", root, codec, root, root, 2
                    )
                self.assertEqual(len(report["delivered"]), n * n)
                self.assertEqual(len(report["synchronized"]), 2 * n * n)
                self.assertEqual(
                    calls[4 * n : 4 * n + n * n],
                    [m for i in range(n) for m in bench.rotate(methods, i)],
                )
                self.assertEqual(set(report["checkpoints"]), set(methods))


if __name__ == "__main__":
    unittest.main()
