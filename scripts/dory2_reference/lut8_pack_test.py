import hashlib
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import lut8_pack as pack


class PackTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.layout = {"model": "00"*32, "visits": [[17, 17], [17, 41]]}
        self.splits = {}
        for i, name in enumerate(("train", "select", "audit")):
            self.splits[name] = [self.capture(name, list(range(i*10, i*10+6)))]

    def capture(self, name, ids, **updates):
        path = self.root / name
        header = dict(self.layout, ids=ids, rows=3, version=1)
        header.update(updates)
        path.write_bytes(json.dumps(header).encode() + b"\n" + bytes(3*2*3072*4))
        return path

    def test_disjoint_inputs_and_exact_layout(self):
        loaded = pack.load_splits(self.layout, self.splits)
        self.assertEqual(loaded["train"]["train"].shape, (3, 2, 3072))
        for ids, changes in [([1, 2, 3, 55], {}), ([0, 1, 2, 3], {}),
                             ([25, 26, 27], {"model": "11"*32}),
                             ([25, 26, 27], {"visits": [[17, 41], [17, 17]]})]:
            with self.subTest(ids=ids, updates=changes), self.assertRaises(ValueError):
                self.splits["audit"] = [self.capture("audit", ids, **changes)]
                pack.load_splits(self.layout, self.splits)
        with self.assertRaises(EOFError):
            pack.read_matrix(io.BytesIO(bytes(11)), (1, 3))

    def test_only_train_enters_fitter_and_both_visits_must_pass(self):
        splits = {}
        for index, name in enumerate(("train", "select", "audit")):
            x = np.zeros((3, 2, 32), dtype="f4")
            x[:, 0] = 10*index + 1
            x[:, 1] = 10*index + 2
            splits[name] = {name: x}
        with patch.object(pack, "fit", return_value=(b"packed", {})) as fit, \
                patch.object(pack, "score_cases") as score:
            scores = {(name, visit): {"base_relative_l2": .1, "lut_relative_l2": .08}
                      for name in ("select", "audit") for visit in (17, 41)}
            score.return_value = scores

            def run():
                record, _ = pack.optimize(17, self.layout["visits"], splits, [None]*4, None)
                return record["format"]

            self.assertEqual(run(), "lut8")
            train = fit.call_args.args[3]
            self.assertEqual(train.shape, (2, 3, 32))
            np.testing.assert_array_equal(train[:, 0, 0], [1, 2])
            self.assertEqual(score.call_args.args[0]["audit", 41][0, 0], 22)
            scores["audit", 41]["lut_relative_l2"] = .101
            self.assertEqual(run(), "q4_k")
            del scores["audit", 41]
            self.assertEqual(run(), "q4_k")

    def test_no_publication_on_rejection_or_bad_size(self):
        out = self.root / "weights.lut8"
        pack.publish(self.root, self.layout["model"], {})
        self.assertFalse(out.exists())
        with self.assertRaises(ValueError):
            pack.publish(self.root, self.layout["model"], {17: b"bad"})
        self.assertFalse(out.exists())

    def test_bundle_binds_layer_and_base_and_never_overwrites(self):
        base = hashlib.sha256(b"example").digest()
        data = bytes(20_055_040)
        pack.publish(self.root, base.hex(), {17: data})
        path = self.root / "weights.lut8"
        key = struct.pack("<I", 17)
        header = b"DORYLUT1" + base + struct.pack("<I", 1) + key
        with path.open("rb") as f:
            self.assertEqual(f.read(len(header)), header)
            self.assertEqual(f.read(32), hashlib.sha256(base + key + data).digest())
            self.assertEqual(f.read(), data)
        with self.assertRaises(FileExistsError):
            pack.publish(self.root, base.hex(), {6: data})
        with path.open("rb") as f:
            self.assertEqual(f.read(len(header)), header)


if __name__ == "__main__":
    unittest.main()
