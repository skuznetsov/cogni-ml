"""Selection and wire checks for the mixed FFN down diagnostic."""
import unittest

import numpy as np

from lut8_q56_trial import choose, restore_columns, envelope


class TrialTest(unittest.TestCase):
    def setUp(self):
        self.keys = {"select": [("S", 24), ("S", 48)], "audit": [("A", 24), ("A", 48)]}
        self.cases = {k: dict(q6=.1, q5=.16, mix4=.099, mix12=.098, mix24=.108, mix36=.12)
                      for group in self.keys.values() for k in group}

    def test_choose_most_compressed_safe_setting_across_both_visits(self):
        self.assertEqual(choose(self.cases, self.keys), 12)
        self.cases["A", 48]["mix12"] = .10001
        self.assertEqual(choose(self.cases, self.keys), 4)
        self.cases["S", 24]["mix4"] = np.nan
        self.assertEqual(choose(self.cases, self.keys), 0)

    def test_no_admission_on_missing_extra_or_tied_controls(self):
        self.cases["test", 24] = dict(self.cases["A", 24])
        self.assertEqual(choose(self.cases, self.keys), 0)
        del self.cases["test", 24]
        for row in self.cases.values():
            row["mix4"] = row["mix12"] = row["q6"]
        self.assertEqual(choose(self.cases, self.keys), 0)
        del self.cases["A", 48]
        self.assertEqual(choose(self.cases, self.keys), 0)

    def test_column_permutation_and_shape(self):
        x = np.arange(2*8*256, dtype="f4").reshape(2, -1)
        ids = np.array([[1, 2, 4, 6, 0, 3, 5, 7], [0, 3, 4, 7, 1, 2, 5, 6]], dtype="u1")
        out = restore_columns(x[:, :1024], x[:, 1024:], ids)
        for row, order in enumerate(ids):
            for i, col in enumerate(order.tolist()):
                np.testing.assert_array_equal(out[row, 256*col:256*(col+1)], x[row, 256*i:256*(i+1)])
        for invalid in (8, 1):
            bad = ids.copy()
            bad[0, 1] = invalid
            with self.assertRaises(ValueError):
                restore_columns(x[:, :1024], x[:, 1024:], bad)
        with self.assertRaises(ValueError):
            restore_columns(x[:, :-1], x[:, 1024:], ids)

    def test_envelope_binds_every_header_field(self):
        import hashlib
        import struct
        data = b"candidate"
        raw = envelope("a1"*32, 24, 12, data)
        self.assertEqual(raw[:8], b"DORYQ561")
        key = bytes.fromhex("a1"*32) + struct.pack("<II", 24, 12)
        self.assertEqual(raw[8:48], key)
        self.assertEqual(raw[48:80], hashlib.sha256(key+data).digest())
        self.assertEqual(raw[80:], data)
        for n in (-4, 3, 52):
            with self.assertRaises(ValueError):
                envelope("a1"*32, 24, n, data)
