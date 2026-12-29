"""CPU checks for Dory2 output-head row selection."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import head_sensitivity as hs


class BoundScoreTests(unittest.TestCase):
    def test_matches_direct_q6_bound_and_handles_small_deltas(self):
        q6 = np.array([-2.0, -1.0, 0.0, 1.0], dtype=np.float64)
        q4 = np.array([-1.5, -1.1, 0.0, 1.25], dtype=np.float64)
        p6, _ = hs._softmax(q6)
        d = q4 - q6
        expected = -p6 * (np.expm1(d) - d)
        np.testing.assert_allclose(hs._bound_score(q6, q4), expected, rtol=2e-14, atol=1e-16)

        tiny = np.array([0.0, 1e-12, -1e-12, 1e-7], dtype=np.float64)
        actual = hs._bound_score(np.zeros(4), tiny)
        self.assertTrue(np.isfinite(actual).all())
        self.assertTrue((actual <= 0).all())
        self.assertLess(float(actual[1]), 0.0)
        self.assertLess(float(actual[2]), 0.0)

    def test_overflow_fails_closed(self):
        q6 = np.array([-1e38, 0.0], dtype=np.float64)
        q4 = np.array([1e38, 0.0], dtype=np.float64)
        with self.assertRaises(ValueError):
            hs._bound_score(q6, q4)


class OrderTests(unittest.TestCase):
    def test_swaps_keep_budget_and_use_strict_pairwise_improvement(self):
        scores = np.zeros(hs._VOCAB_SIZE, dtype=np.float64)
        scores[:4] = [-1.0, -2.0, -3.0, -4.0]
        scores[4:7] = [-5.0, -2.5, -1.9]
        q6, q4, evicted, admitted = hs._order(scores, prefix=4, max_swaps=2)
        self.assertEqual(len(q6), 4)
        self.assertEqual(len(q4), hs._VOCAB_SIZE - 4)
        np.testing.assert_array_equal(evicted, [0, 1])
        np.testing.assert_array_equal(admitted, [4, 5])
        np.testing.assert_array_equal(q6, [2, 3, 4, 5])
        self.assertFalse(np.intersect1d(q6, q4).size)
        np.testing.assert_array_equal(np.sort(np.concatenate((q6, q4))),
                                      np.arange(hs._VOCAB_SIZE, dtype=np.uint32))

    def test_equal_bound_rows_do_not_swap(self):
        scores = np.zeros(hs._VOCAB_SIZE, dtype=np.float64)
        q6, q4, evicted, admitted = hs._order(scores, prefix=4, max_swaps=2048)
        np.testing.assert_array_equal(q6, np.arange(4, dtype=np.uint32))
        np.testing.assert_array_equal(q4, np.arange(4, hs._VOCAB_SIZE, dtype=np.uint32))
        self.assertEqual(len(evicted), 0)
        self.assertEqual(len(admitted), 0)

    def test_one_swap_stops_when_next_pair_is_not_strictly_better(self):
        scores = np.zeros(hs._VOCAB_SIZE, dtype=np.float64)
        scores[:4] = [-1.0, -2.0, -3.0, -4.0]
        scores[4:6] = [-3.0, -1.5]
        q6, _, evicted, admitted = hs._order(scores, prefix=4, max_swaps=4)
        self.assertEqual(len(q6), 4)
        np.testing.assert_array_equal(evicted, [0])
        np.testing.assert_array_equal(admitted, [4])

    def test_prefix_must_match_loader_range_and_granularity(self):
        scores = np.zeros(hs._VOCAB_SIZE, dtype=np.float64)
        for prefix in (0, 3, hs._VOCAB_SIZE):
            with self.subTest(prefix=prefix), self.assertRaises(ValueError):
                hs._order(scores, prefix=prefix, max_swaps=0)


class RecordAndArtifactTests(unittest.TestCase):
    @staticmethod
    def _record(logits, greedy_id=0):
        return np.asarray([greedy_id], dtype="<i4").tobytes() + np.asarray(logits, dtype="<f4").tobytes()

    def test_greedy_validation_accepts_ties_and_rejects_wrong_id(self):
        tied = np.zeros(4, dtype="<f4")
        self.assertEqual(hs._checked_logits(self._record(tied, 3), Path("tied"), vocab_size=4).size, 4)
        with self.assertRaises(ValueError):
            hs._checked_logits(self._record(np.array([0, 1, 0, 0], dtype="<f4"), 0),
                               Path("bad-id"), vocab_size=4)
        with self.assertRaises(ValueError):
            hs._checked_logits(self._record(np.array([0, np.nan, 0, 0], dtype="<f4")),
                               Path("non-finite"), vocab_size=4)
        with self.assertRaises(ValueError):
            hs._checked_logits(b"short", Path("truncated"), vocab_size=4)

    def test_calibration_file_record_count_bounds_and_triplet_shapes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            directory = root / "rows"
            directory.mkdir()
            header = hashlib.sha256(b"prompt").hexdigest().encode() + b"\n"
            path = directory / "prompt.ids.bfrows"
            path.write_bytes(header)
            with self.assertRaisesRegex(ValueError, "between 1 and 64"):
                hs._list_rows(directory, vocab_size=4)
            path.write_bytes(header + bytes(65 * (4 + 4 * 4)))
            with self.assertRaisesRegex(ValueError, "between 1 and 64"):
                hs._list_rows(directory, vocab_size=4)

            dirs = {name: root / name for name in ("teacher", "q6", "q4")}
            for name, item in dirs.items():
                item.mkdir()
                item_header = (hashlib.sha256(name.encode()).hexdigest().encode() + b"\n")
                (item / "prompt.ids.bfrows").write_bytes(
                    item_header + self._record(np.zeros(4, dtype="<f4")))
            with self.assertRaisesRegex(ValueError, "headers differ"):
                hs._calibration_triplets(dirs["teacher"], dirs["q6"], dirs["q4"], [], vocab_size=4)

    def test_cli_generation_binds_input_selection_and_file_provenance(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dirs = {name: root / name for name in ("teacher", "q6", "q4", "heldout")}
            for directory in dirs.values():
                directory.mkdir()
            header = hashlib.sha256(b"calibration prompt ids").hexdigest().encode() + b"\n"
            heldout_header = hashlib.sha256(b"heldout prompt ids").hexdigest().encode() + b"\n"
            teacher = np.zeros(hs._VOCAB_SIZE, dtype="<f4")
            q6 = np.zeros_like(teacher)
            q4 = np.zeros_like(teacher)
            q6[1] = 1.0
            q4[2] = 1.0
            name = "prompt.ids.bfrows"
            for kind, logits in (("teacher", teacher), ("q6", q6), ("q4", q4)):
                (dirs[kind] / name).write_bytes(header + self._record(logits, int(np.argmax(logits))))
            (dirs["heldout"] / name).write_bytes(
                heldout_header + self._record(teacher, int(np.argmax(teacher))))

            q4_head = root / "output.q4k"
            base_gguf = root / "base.gguf"
            selection = root / "selection.json"
            q4_head.write_bytes(b"q4 head bytes")
            base_gguf.write_bytes(b"base gguf bytes")
            selection_bytes = b'{"schema":"model-selection"}\n'
            selection.write_bytes(selection_bytes)
            output_dir = root / "output"
            calibration = hs.generate(
                teacher_dir=dirs["teacher"], q6_dir=dirs["q6"], q4_dir=dirs["q4"],
                heldout_dirs=[dirs["heldout"]], output_dir=output_dir,
                selection_path=selection, q4_head=q4_head, base_gguf=base_gguf,
                prefix=4, max_swaps=2,
            )

            self.assertEqual(selection.read_bytes(), selection_bytes)
            self.assertTrue((output_dir / "calibration.json").is_file())
            order_bytes = (output_dir / "order.u32").read_bytes()
            self.assertEqual(len(order_bytes), hs._VOCAB_SIZE * 4)
            order = np.frombuffer(order_bytes, dtype="<u4")
            np.testing.assert_array_equal(np.sort(order), np.arange(hs._VOCAB_SIZE, dtype=np.uint32))
            order_doc = json.loads((output_dir / "order.json").read_text())
            self.assertEqual(set(order_doc), {
                "schema", "version", "prefix", "sha256", "q4_sha256", "base_sha256",
                "selection_sha256",
            })
            self.assertEqual(order_doc["schema"], "dory2-head-order")
            self.assertEqual(order_doc["prefix"], 4)
            self.assertEqual(order_doc["sha256"], hashlib.sha256(order_bytes).hexdigest())
            self.assertEqual(order_doc["selection_sha256"], hashlib.sha256(selection_bytes).hexdigest())
            self.assertEqual(order_doc["q4_sha256"], hashlib.sha256(q4_head.read_bytes()).hexdigest())
            self.assertEqual(order_doc["base_sha256"], hashlib.sha256(base_gguf.read_bytes()).hexdigest())
            calibration_doc = json.loads((output_dir / "calibration.json").read_text())
            self.assertEqual(calibration_doc["selection_input"]["sha256"], order_doc["selection_sha256"])
            self.assertEqual(calibration_doc["calibration_files"][0]["teacher_sha256"],
                             hashlib.sha256((dirs["teacher"] / name).read_bytes()).hexdigest())
            self.assertEqual(calibration_doc["swaps_applied"], len(calibration_doc["swaps"]))
            self.assertEqual(calibration["calibration_record_count"], 1)
            with self.assertRaisesRegex(ValueError, "already exists"):
                hs.generate(
                    teacher_dir=dirs["teacher"], q6_dir=dirs["q6"], q4_dir=dirs["q4"],
                    heldout_dirs=[dirs["heldout"]], output_dir=output_dir,
                    selection_path=selection, q4_head=q4_head, base_gguf=base_gguf,
                    prefix=4, max_swaps=2,
                )

    def test_heldout_header_overlap_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dirs = {name: root / name for name in ("teacher", "q6", "q4", "heldout")}
            for directory in dirs.values():
                directory.mkdir()
            header = hashlib.sha256(b"same prompt ids").hexdigest().encode() + b"\n"
            record = self._record(np.zeros(hs._VOCAB_SIZE, dtype="<f4"))
            for kind in ("teacher", "q6", "q4", "heldout"):
                (dirs[kind] / "same.ids.bfrows").write_bytes(header + record)
            with self.assertRaisesRegex(ValueError, "overlaps calibration"):
                hs._calibration_triplets(
                    dirs["teacher"], dirs["q6"], dirs["q4"], [dirs["heldout"]],
                    vocab_size=hs._VOCAB_SIZE)


if __name__ == "__main__":
    unittest.main()
