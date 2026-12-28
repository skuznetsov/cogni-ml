import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

import gdp_v_pack as v


class GDPVPackTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.matrices = [{"layer": 2, "visits": [2, 9], "q6": "e" * 64},
                         {"layer": 5, "visits": [5], "q6": "f" * 64}]
        self.data = {"model_sha256": "a" * 64, "rows": 1, "width": 3072,
                     "version": 1, "dtype": "float32", "endianness": "little",
                     "order": "row-major", "prompts": []}
        for j, key in enumerate(["a.ids", "b.ids"]):
            prompt = {"input": key, "ids": [10, j], "visits": []}
            self.data["prompts"].append(prompt)
            for logical, physical in [(2, 2), (5, 5), (9, 2)]:
                x = np.full((1, 3072), 10 * j + logical, dtype="<f4").tobytes()
                path = self.root / f"{key}.blk{physical}.visit{logical}.f32"
                path.write_bytes(x)
                prompt["visits"].append({"file": path.name, "physical": physical,
                                         "logical": logical,
                                         "sha256": hashlib.sha256(x).hexdigest()})

    def validate(self):
        return v.inputs(self.data, "a" * 64, self.matrices, ["a.ids"], ["b.ids"])

    def test_equal_weight_across_visits_and_no_test_rows(self):
        records = self.validate()
        batches = v.batches(self.root, records, self.matrices[0], 1)
        self.assertEqual(list(batches), [("a.ids", 2), ("a.ids", 9),
                                         ("b.ids", 2), ("b.ids", 9)])
        np.testing.assert_array_equal(v.training(batches, ["a.ids"])[:, 0], [2, 9])
        with self.assertRaises(ValueError):
            v.inputs(self.data, "a" * 64, self.matrices, ["a.ids"], ["a.ids"])
        self.data["prompts"][1]["ids"] = [10, 0]
        with self.assertRaises(ValueError):
            self.validate()

    def test_duplicate_missing_and_swapped_visits_rejected(self):
        prompt = self.data["prompts"][1]
        original = prompt["visits"]
        for bad in [original[:-1], original + [original[0]], original[::-1]]:
            prompt["visits"] = bad
            with self.assertRaises(ValueError):
                self.validate()

    def test_capture_integrity_and_nonfinite(self):
        records = self.validate()
        item = self.data["prompts"][0]["visits"][0]
        path = self.root / item["file"]
        for raw in [b"s", bytes(12288), np.full(3072, np.inf, dtype="<f4").tobytes()]:
            path.write_bytes(raw)
            if len(raw) != 12288 or raw != bytes(12288):
                item["sha256"] = hashlib.sha256(raw).hexdigest()
            with self.assertRaises(ValueError):
                v.batches(self.root, records, self.matrices[0], 1)

    def test_overlay_is_ordered_by_logical_visit(self):
        manifest = v.overlay(self.matrices, {2: "7" * 64, 5: "8" * 64})
        self.assertEqual(manifest["visits"], [[2, 2], [5, 5], [2, 9]])
        self.assertEqual(manifest["tensors"][0]["visit_count"], 2)
        self.assertEqual(manifest["tensors"][1]["source"]["sha256"], "f" * 64)
        with self.assertRaises(ValueError):
            v.overlay(self.matrices, {2: "e" * 64})

    def test_fixed_headers(self):
        q = bytes(288)
        alternate = bytearray(q)
        alternate[143] = 1
        v.check_headers(q, alternate)
        alternate[151] ^= 1
        with self.assertRaises(ValueError):
            v.check_headers(q, alternate)


if __name__ == "__main__":
    unittest.main()
