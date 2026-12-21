"""CPU-only admission checks for motion-transfer decoding."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hy_box_motion_decode as motion


class MotionDecodeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.root = root / "baseline"
        self.case_dir = root / "case"
        self.arm_dir = self.root / "seed42" / "left"
        self.arm_dir.mkdir(parents=True)
        self.case_dir.mkdir()
        z = np.zeros(motion.decoder.SHAPE, np.float32)
        self.source = {"reference_sha256": "reference"}
        self.run = dict(
            seed=42,
            source="reference",
            noise="noise",
            history="history",
            full_segment_attention=True,
            arms={"left": dict(noise="noise", sha256=motion.raw_hash(z))},
        )
        self.case = dict(
            seed=42,
            arm="left",
            expected_direction="right",
            source="reference",
            noise="noise",
            history="history",
            sha256=motion.raw_hash(z),
        )
        np.save(self.root / "seed42" / "left.npy", z)
        np.save(self.case_dir / "sample.npy", z)
        self.write(self.root / "seed42" / "run.json", self.run)
        self.write(
            self.arm_dir / "motion.json", {"hashes": dict(cos="c", sin="s", noise="n")}
        )
        self.write(self.case_dir / "case.json", self.case)

    @staticmethod
    def write(path, value):
        path.write_text(json.dumps(value))

    def test_valid_case(self):
        case, sample, shared = motion.load_case(self.root, self.case_dir, self.source)
        self.assertEqual(case["expected_direction"], "right")
        self.assertEqual(motion.raw_hash(sample), case["sha256"])
        self.assertEqual(shared, dict(cos="c", sin="s", noise="n"))

    def test_reject_changed_inputs_and_sample(self):
        for field in ("source", "noise", "history", "sha256"):
            with self.subTest(field=field):
                self.write(
                    self.case_dir / "case.json", dict(self.case, **{field: "wrong"})
                )
                with self.assertRaises(ValueError):
                    motion.load_case(self.root, self.case_dir, self.source)

    def test_reject_changed_baseline_arm(self):
        np.save(
            self.root / "seed42" / "left.npy", np.ones(motion.decoder.SHAPE, np.float32)
        )
        with self.assertRaises(ValueError):
            motion.load_case(self.root, self.case_dir, self.source)

    def test_reject_invalid_contract(self):
        for field, value in (
            ("seed", True),
            ("arm", "../right"),
            ("expected_direction", "up"),
        ):
            with self.subTest(field=field):
                self.write(
                    self.case_dir / "case.json", dict(self.case, **{field: value})
                )
                with self.assertRaises(ValueError):
                    motion.load_case(self.root, self.case_dir, self.source)

    def test_reject_incomplete_run(self):
        self.write(
            self.root / "seed42" / "run.json",
            dict(self.run, full_segment_attention=False),
        )
        with self.assertRaises(ValueError):
            motion.load_case(self.root, self.case_dir, self.source)


if __name__ == "__main__":
    unittest.main()
