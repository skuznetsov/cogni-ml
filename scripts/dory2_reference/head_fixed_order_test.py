import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import head_fixed_order as fixed


class FixedOrderTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.dest = self.root / "control"
        self.selection = self.root / "selection.json"
        rows = patch.object(fixed, "ROWS", 8)
        rows.start()
        self.addCleanup(rows.stop)
        self.selection.write_text(json.dumps({"layout": {"base": "b" * 64, "model": "a" * 64}}))
        self.order = dict(schema="dory2-head-order", version=1, prefix=4,
                          selection_sha256=fixed._sha256_file(self.selection),
                          base_sha256="b" * 64, q4_sha256="d" * 64)
        self.write_ids([0, 2, 4, 6, 1, 3, 5, 7])
        self.payload = self.root / "output.q4k"
        self.payload.write_bytes(bytes(fixed.ROW_BYTES * 8))
        digest = fixed._sha256_file(self.payload)
        self.manifest = dict(schema="dory2-output-head-q4k", version=1,
                             source_gguf={"sha256": "a" * 64}, native_q6_gguf={"sha256": "b" * 64},
                             tensor=dict(name="output.weight", type="Q4_K", shape=[8, 3072],
                                         row_bytes=1728, bytes=1728 * 8, sha256=digest))
        (self.root / "output.json").write_text(json.dumps(self.manifest))

    def write_ids(self, ids):
        raw = np.array(ids, dtype="<u4").tobytes()
        (self.root / "order.u32").write_bytes(raw)
        self.order["sha256"] = hashlib.sha256(raw).hexdigest()
        (self.root / "order.json").write_text(json.dumps(self.order))

    def bind(self):
        return fixed.bind(self.root, self.root, self.selection, self.dest)

    def test_only_payload_digest_changes(self):
        result = self.bind()
        self.assertEqual(result, dict(self.order, q4_sha256=self.manifest["tensor"]["sha256"]))
        self.assertEqual((self.dest / "order.u32").read_bytes(), (self.root / "order.u32").read_bytes())
        self.assertEqual(json.loads((self.dest / "order.json").read_bytes()), result)
        self.assertFalse((self.dest / "calibration.json").exists())
        with self.assertRaises(FileExistsError):
            self.bind()

    def test_rejects_invalid_permutations_even_with_updated_hash(self):
        for ids in ([0, 2, 4, 6, 1, 3, 5, 6], [0, 2, 4, 6, 1, 3, 5, 8],
                    [2, 0, 4, 6, 1, 3, 5, 7], [0, 2, 4, 6, 1, 5, 3, 7]):
            self.write_ids(ids)
            with self.assertRaisesRegex(ValueError, "permutation"):
                self.bind()
        self.assertFalse(self.dest.exists())

    def test_rejects_changed_body_or_payload(self):
        self.payload.write_bytes(b"!" * self.payload.stat().st_size)
        with self.assertRaisesRegex(ValueError, "replacement"):
            self.bind()
        self.selection.write_text(self.selection.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "body"):
            self.bind()
        self.assertFalse(self.dest.exists())


if __name__ == "__main__":
    unittest.main()
