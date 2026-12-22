"""CPU-only tests for marked decoder admission and publication."""

import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hy_box_marked_decode as marked


class MarkedDecodeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.z = np.zeros(marked.decoder.SHAPE, dtype=np.float32)
        self.refs = {}
        for name in ("red", "blue"):
            folder = self.root / name
            folder.mkdir()
            Image.new("RGB", (8, 8), name).save(folder / "cube.png")
            z = self.z + (name == "blue")
            np.save(folder / "reference.npy", z)
            source = dict(
                image_sha256=marked.decoder.sha256(folder / "cube.png"),
                reference_sha256=marked.raw_hash(z),
            )
            self.write(folder / "reference.json", source)
            self.refs[name] = marked.read_reference(folder)
        self.folders = []
        self.cases = []
        for op, ref in (("donor", "red"), ("recipient", "blue"), ("projected", "blue")):
            folder = self.root / "seed9017" / op
            folder.mkdir(parents=True)
            case = dict(
                seed=9017,
                op=op,
                reference=ref,
                source=self.refs[ref][0]["reference_sha256"],
                history=marked.raw_hash(self.refs[ref][1]),
                noise="a" * 64,
                sha256=marked.raw_hash(self.z),
            )
            np.save(folder / "sample.npy", self.z)
            self.write(folder / "case.json", case)
            self.folders.append(folder)
            self.cases.append(case)

    @staticmethod
    def write(path, data):
        path.write_text(json.dumps(data))

    def test_reference_and_pairs(self):
        jobs = [marked.read_case(f, self.refs) for f in self.folders]
        marked.check_pairs(jobs)
        for key in ("noise", "history"):
            changed = dict(jobs[-1][0], **{key: "b" * 64})
            with self.assertRaises(ValueError):
                marked.check_pairs([*jobs[:-1], (changed, *jobs[-1][1:])])

    def test_reject_case_mismatch(self):
        folder = self.folders[0]
        for key, value in (
            ("seed", True),
            ("seed", 2),
            ("op", "../donor"),
            ("reference", "green"),
            ("source", "wrong"),
            ("history", "wrong"),
            ("noise", "wrong"),
            ("sha256", "0" * 64),
        ):
            with self.subTest(key=key, value=value):
                self.write(folder / "case.json", dict(self.cases[0], **{key: value}))
                with self.assertRaises(ValueError):
                    marked.read_case(folder, self.refs)
        self.write(folder / "case.json", self.cases[0])
        np.save(folder / "sample.npy", self.z.astype(np.float16))
        with self.assertRaises(ValueError):
            marked.read_case(folder, self.refs)

    def test_reject_changed_reference(self):
        folder = self.root / "red"
        np.save(folder / "reference.npy", self.z + 1)
        with self.assertRaises(ValueError):
            marked.read_reference(folder)
        np.save(folder / "reference.npy", self.z)
        Image.new("RGB", (8, 8), "green").save(folder / "cube.png")
        with self.assertRaises(ValueError):
            marked.read_reference(folder)

    def test_publish_never_replaces_existing_directory(self):
        stage = self.root / "stage"
        target = self.root / "target"
        stage.mkdir()
        target.mkdir()
        with self.assertRaises(FileExistsError):
            marked.publish(stage, target)
        self.assertTrue(stage.is_dir())
        target.rmdir()
        marked.publish(stage, target)
        self.assertTrue(target.is_dir())

    def test_failed_decode_leaves_no_output(self):
        folder = self.folders[0]
        job = marked.read_case(folder, self.refs)
        with patch.object(
            marked.subprocess, "run", side_effect=RuntimeError("failure")
        ):
            with self.assertRaises(RuntimeError):
                marked.decode_case(folder, job, {}, Path("fake"))
        self.assertEqual(
            sorted(p.name for p in folder.iterdir()), ["case.json", "sample.npy"]
        )
        (folder / "decoded").mkdir()
        with self.assertRaises(FileExistsError):
            marked.decode_case(folder, job, {}, Path("fake"))

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg required")
    def test_publish_decoded_rgb_and_preview(self):
        folder = self.folders[1]
        job = marked.read_case(folder, self.refs)
        frames = np.broadcast_to(
            np.array([0.0, 0.5, 1.0], np.float32), (120, 288, 512, 3)
        )

        def native(command, check):
            self.assertTrue(check)
            Path(command[command.index("--output") + 1]).write_bytes(b"fake display")

        with (
            patch.object(marked.subprocess, "run", side_effect=native),
            patch.object(marked.decoder, "display", return_value=frames),
        ):
            marked.decode_case(folder, job, {}, Path("fake"))
        target = folder / "decoded"
        rgb = np.load(target / "rgb.npy", mmap_mode="r")
        self.assertEqual(rgb.shape, (120, 288, 512, 3))
        self.assertEqual(rgb.dtype, np.uint8)
        np.testing.assert_array_equal(rgb[0, 0, 0], [0, 128, 255])
        receipt = json.loads((target / "hashes.json").read_text())
        self.assertEqual(receipt["case"], job[0])
        self.assertEqual(receipt["hashes"]["rgb_raw"], marked.raw_hash(rgb))
        for key, file in (("rgb_npy", "rgb.npy"), ("preview", "preview.mp4")):
            self.assertEqual(
                receipt["hashes"][key], marked.decoder.sha256(target / file)
            )


if __name__ == "__main__":
    unittest.main()
