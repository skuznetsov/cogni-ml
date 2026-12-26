"""Tests for the offline LUT8 FFN scorer and its selection gate."""
import struct
import unittest

import numpy as np

from lut8_select import decode_lut8, gate_scores, score_cases


def fixture():
    # Build the wire representation independently, one group at a time.
    table = [(0.25 + i / 64, (i % 7) / 8) for i in range(256)]
    table_bytes = b"".join(struct.pack("<ee", d, m) for d, m in table)
    sel = [7, 2, 13, 4, 0, 8, 3, 15]
    codes = [[(g * 5 + k * 3) % 16 for k in range(32)] for g in range(8)]
    packed = table_bytes + bytes(sel)
    for g in range(0, 8, 2):
        packed += bytes(codes[g][k] | (codes[g + 1][k] << 4) for k in range(32))
    expected = []
    for g in range(8):
        d, m = struct.unpack_from("<ee", table_bytes, 4 * sel[g])
        expected.append([d * q - m for q in codes[g]])
    return packed, np.asarray(expected, dtype=np.float32)


class DecoderTest(unittest.TestCase):
    def test_independent_groups_and_odd_row_slices(self):
        packed, expected = fixture()
        np.testing.assert_array_equal(decode_lut8(packed, (8, 32)), expected)
        np.testing.assert_array_equal(decode_lut8(packed, (8, 32), 1, 5), expected[1:5])
        np.testing.assert_array_equal(decode_lut8(packed, (4, 64), 1, 3), expected.reshape(4, 64)[1:3])
        small = packed[:1024] + packed[1024:1026] + packed[1032:1064]
        np.testing.assert_array_equal(decode_lut8(small, (2, 32)), expected[:2])

    def test_reject_bad_length_shape_table_and_slice(self):
        packed, _ = fixture()
        for args in [(packed[:-1], (8, 32)), (packed + b"!", (8, 32)),
                     (packed, (8, 31)), (packed, (1, 32)),
                     (packed, (8, 32), -1, 2), (packed, (8, 32), 2, 9)]:
            with self.subTest(args=args[1:]), self.assertRaises(ValueError):
                decode_lut8(*args)
        damaged = bytearray(packed)
        damaged[:2] = struct.pack("<e", float("nan"))
        with self.assertRaises(ValueError):
            decode_lut8(damaged, (8, 32))


class ScoreTest(unittest.TestCase):
    def test_matches_direct_full_ffn_for_every_case(self):
        packed, lut = fixture()
        rng = np.random.default_rng(7)
        up_bf = rng.normal(size=(8, 32)).astype("f4")
        up_q = (up_bf * 0.8).astype("f4")
        down_bf = rng.normal(size=(5, 8)).astype("f4")
        down_q = (down_bf * 0.9).astype("f4")
        cases = {("a", 17): rng.normal(size=(2, 32)),
                 ("a", 41): rng.normal(size=(3, 32))}
        result = score_cases(cases, up_bf=up_bf, down_bf=down_bf,
                             up_q4=up_q, down_q4=down_q, up_lut=packed, row_batch=3)
        for case, x in cases.items():
            def ffn(up, down):
                return np.maximum(x @ up.astype("f8").T, 0) ** 2 @ down.astype("f8").T
            ref = ffn(up_bf, down_bf)
            base = ffn(up_q, down_q)
            candidate = ffn(lut, down_q)
            for name, y in [("base_relative_l2", base), ("lut_relative_l2", candidate)]:
                self.assertAlmostEqual(result[case][name],
                                       np.linalg.norm(y - ref) / np.linalg.norm(ref), places=12)

    def test_packed_and_decoded_candidates_are_exclusive_and_equivalent(self):
        packed, up = fixture()
        down = np.ones((2, 8), dtype="f4")
        inputs = {("one", 3): np.ones((1, 32), dtype="f4")}
        weights = dict(up_bf=up, up_q4=up*.8, down_bf=down, down_q4=down*.9)
        self.assertEqual(score_cases(inputs, **weights, up_lut=packed),
                         score_cases(inputs, **weights, up_decoded=up))
        for invalid in ({}, dict(up_lut=packed, up_decoded=up),
                        dict(up_decoded=up[:2]), dict(up_decoded=np.full_like(up, np.inf))):
            with self.assertRaises(ValueError):
                score_cases(inputs, **weights, **invalid)

    def test_invalid_values_and_zero_reference_rejected(self):
        packed, _ = fixture()
        args = dict(up_bf=np.zeros((8, 32)), down_bf=np.zeros((5, 8)),
                    up_q4=np.zeros((8, 32)), down_q4=np.zeros((5, 8)), up_lut=packed)
        with self.assertRaises(ValueError):
            score_cases({("a", 17): np.ones((1, 32))}, **args)
        args["up_bf"][0, 0] = float("nan")
        with self.assertRaises(ValueError):
            score_cases({("a", 17): np.ones((1, 32))}, **args)


class GateTest(unittest.TestCase):
    def test_requires_complete_finite_per_visit_dominance_and_strict_win(self):
        cases = [("p", 17), ("p", 41), ("q", 17), ("q", 41)]
        good = {c: {"base_relative_l2": 0.2, "lut_relative_l2": 0.2} for c in cases}
        self.assertFalse(gate_scores(good, cases)["accepted"])
        good[cases[0]]["lut_relative_l2"] = 0.1
        self.assertTrue(gate_scores(good, cases)["accepted"])
        for value in (0.3, float("nan"), float("inf"), -0.1):
            bad = {c: dict(v) for c, v in good.items()}
            bad[cases[2]]["lut_relative_l2"] = value
            self.assertFalse(gate_scores(bad, cases)["accepted"])
        self.assertFalse(gate_scores({c: good[c] for c in cases[:-1]}, cases)["accepted"])
        self.assertFalse(gate_scores(good, cases[:-1])["accepted"])
        self.assertFalse(gate_scores(good, cases + [cases[0]])["accepted"])
        self.assertFalse(gate_scores({}, [])["accepted"])

    def test_single_visit_layout_is_allowed(self):
        cases = [("p", 3), ("q", 3)]
        scores = {c: {"base_relative_l2": 1., "lut_relative_l2": .5} for c in cases}
        self.assertTrue(gate_scores(scores, cases)["accepted"])


if __name__ == "__main__":
    unittest.main()
