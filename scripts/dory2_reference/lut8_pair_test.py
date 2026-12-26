"""Guards for paired native down edits and two-pass bundle selection."""
import hashlib
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from lut8_pack import optimize, publish
from lut8_pair import down_layout, encode_delta, select_pair
from lut8_select import score_cases
from lut8_select_test import fixture


class PairTest(unittest.TestCase):
    def test_separate_deployed_down_and_unchanged_control(self):
        packed, up = fixture()
        native = np.ones((1, 8), dtype='f4')
        x = {("p", 17): np.ones((1, 32), dtype='f4')}
        kw = dict(up_bf=up, down_bf=native, up_q4=up, down_q4=native*2, up_lut=packed)
        a = score_cases(x, **kw)["p", 17]
        b = score_cases(x, **kw, down_lut=native)["p", 17]
        self.assertEqual(a["base_relative_l2"], b["base_relative_l2"])
        self.assertAlmostEqual(a["lut_relative_l2"], 1.)
        self.assertEqual(b["lut_relative_l2"], 0.)
        with self.assertRaises(ValueError):
            score_cases(x, **kw, down_lut=native[:, :7])

    def test_never_hide_a_second_visit_regression(self):
        keys = {"select": [("a", 17), ("a", 41)], "audit": [("b", 17), ("b", 41)]}
        def cases(loss):
            return {k: dict(base_relative_l2=.2, lut_relative_l2=loss) for v in keys.values() for k in v}
        seed, joint = cases(.15), cases(.1)
        self.assertEqual(select_pair(seed, joint, keys), "joint")
        joint["b", 41]["lut_relative_l2"] = .16
        self.assertEqual(select_pair(seed, joint, keys), "up")
        seed["a", 41]["lut_relative_l2"] = .25
        self.assertEqual(select_pair(seed, joint, keys), "joint")
        joint["a", 41]["lut_relative_l2"] = .21
        self.assertEqual(select_pair(seed, joint, keys), "native")
        del joint["a", 41]
        self.assertEqual(select_pair(seed, joint, keys), "native")

    def test_patch_wire_format_guards_scales_and_combines_up_and_down(self):
        for stride, kind, valid, invalid in [(144, "Q4_K", 16, 15), (210, "Q6_K", 191, 192)]:
            old = bytes(stride * 2)
            new = bytearray(old)
            new[valid] = 42
            new[valid + stride] = 7
            edits = encode_delta(old, new, kind)
            self.assertEqual(edits, struct.pack("<IBIB", valid, 42, valid + stride, 7))
            new[invalid] = 1
            with self.assertRaises(ValueError):
                encode_delta(old, new, kind)
            with self.assertRaises(ValueError):
                encode_delta(old, old[:-1], kind)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            up = bytes(20_055_040)
            base = bytes(32)
            publish(dest, base.hex(), {6: (up, 210, edits)}, paired=True)
            data = (dest / "weights.lut8").read_bytes()
            header = struct.pack("<III", 6, 210, 2)
            self.assertEqual(data[:56], b"DORYLUT2"+base+struct.pack("<I", 1)+header)
            self.assertEqual(data[56:88], hashlib.sha256(base+header+up+edits).digest())
            self.assertEqual(data[88:], up+edits)

    def test_descriptors_must_cover_exact_nonoverlapping_matrices(self):
        size = 3072*48*210
        first = dict(physical=3, kind="Q6_K", offset=0, bytes=size)
        second = dict(first, physical=6, offset=size)
        layout = dict(visits=[[3, 3], [6, 6], [6, 41]], down=[first, second])
        self.assertEqual(down_layout(layout, 2*size), {3: first, 6: second})
        for rows in ([first], [first, first], [second, first],
                     [first, dict(second, offset=size-1)], [first, dict(second, offset=size+1)],
                     [first, dict(second, kind="Q4_K")], [first, dict(second, kind="BF16")]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                down_layout(dict(layout, down=rows), 2*size)

    def test_pool_to_joint_selection_on_both_visits(self):
        from lut8_fit import pack, unpack
        from lut8_down import decode
        # Only channel zero is active. Both visits need one native Q6_K step.
        table = np.tile(np.array([[1., 0.]], dtype="f4"), (256, 1))
        codes = np.zeros(256*64, dtype="u1")
        codes[0] = 1
        data = pack(table, np.zeros(len(codes)//32, dtype="u1"), codes)
        up = unpack(data, (256, 64))
        block = bytearray(210)
        block[128:192] = bytes([0xaa])*64
        block[192:208] = bytes([1])*16
        struct.pack_into("<e", block, 208, .001)
        raw = bytes(block)*4
        native = decode(raw, "Q6_K", (4, 256))
        bf = native.copy()
        bf[:, 0] += .00065
        splits = {k: {k: np.full((3, 2, 64), n, dtype="f4")}
                  for n, k in enumerate(("train", "select", "audit"), 1)}
        with patch("lut8_pack.fit", return_value=(data, {})):
            result, (_, stride, edits) = optimize(17, [[17, 17], [17, 41]], splits,
                                                 (up, up, bf, native), None, (raw, "Q6_K"), pool=True)
            self.assertEqual(result["choice"], "joint")
            self.assertEqual((stride, len(edits)), (210, 4*5))
            self.assertEqual(result["joint"]["fit"]["pool"]["edited_codes"], 4)
            self.assertTrue(all(len(result[k]["scores"]) == 2 for k in ("select", "audit")))
            with self.assertRaisesRegex(ValueError, "disagree"):
                optimize(17, [[17, 17], [17, 41]], splits, (up, up, bf, native+1), None,
                         (raw, "Q6_K"), pool=True)
