"""CPU checks for joint LUT8/native-down refinement."""
import struct
import unittest
from unittest.mock import patch

import numpy as np

import lut8_fit as lut
import lut8_joint as joint


class ToyCodec:
    """A fixed-grid stand-in for the native GGUF projection."""
    @staticmethod
    def project(raw, kind, target):
        return np.rint(target / .025).astype("<i2").tobytes()

    @staticmethod
    def decode(raw, kind, shape):
        return np.frombuffer(raw, dtype="<i2").astype("f4").reshape(shape) * .025


def loss(up, down, x, packed, down_decoded):
    uq = lut.unpack(packed, up.shape)
    scores = []
    for visit in x:
        target = np.maximum(visit @ up.T, 0)**2 @ down.T
        output = np.maximum(visit @ uq.T, 0)**2 @ down_decoded.T
        scores.append(np.sum((output-target)**2, dtype="f8") / np.sum(target**2, dtype="f8"))
    return np.array(scores)


class JointTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(542)
        table = np.tile(np.array([[.045, .30]], dtype="f4"), (256, 1))
        table[:, 0] *= np.linspace(.9, 1.1, 256, dtype="f4")
        idx = rng.integers(0, 256, 64*64//32, dtype="u1")
        codes = rng.integers(0, 16, 64*64, dtype="u1")
        self.packed = lut.pack(table, idx, codes)
        self.up = lut.unpack(self.packed, (64, 64)) + rng.normal(0, .008, (64, 64)).astype("f4")
        self.down = rng.normal(0, .13, (32, 64)).astype("f4")
        self.raw = ToyCodec.project(b"", "Q4_K", self.down)
        self.native = ToyCodec.decode(self.raw, "Q4_K", self.down.shape)
        self.x = rng.normal(0, 1, (2, 9, 64)).astype("f4")

    @patch.object(joint, "_codec", return_value=ToyCodec)
    def test_joint_step_improves_full_output_on_both_visits(self, _):
        uq, dq, evidence = joint.refine(self.up, self.down, self.native, self.x,
                                        self.packed, self.raw, "Q4_K")
        before = loss(self.up, self.down, self.x, self.packed, self.native)
        after = loss(self.up, self.down, self.x, uq, ToyCodec.decode(dq, "Q4_K", self.down.shape))
        self.assertTrue(np.all(after <= before))
        self.assertTrue(np.any(after < before))
        self.assertNotEqual(dq, self.raw)
        self.assertNotEqual(uq, self.packed)
        self.assertTrue(evidence["improved"])
        np.testing.assert_allclose(evidence["final_relative_l2_by_visit"], np.sqrt(after), rtol=2e-5)
        np.testing.assert_allclose(evidence["initial_relative_l2_by_visit"], np.sqrt(before), rtol=2e-5)

    @patch.object(joint, "_codec", return_value=ToyCodec)
    def test_one_visit_and_invalid_shapes(self, _):
        uq, dq, ev = joint.refine(self.up, self.down, self.native, self.x[:1],
                                  self.packed, self.raw, "Q6_K")
        self.assertEqual(len(ev["final_relative_l2_by_visit"]), 1)
        self.assertLessEqual(ev["final_relative_l2_by_visit"][0], ev["initial_relative_l2_by_visit"][0])
        with self.assertRaises(ValueError):
            joint.refine(self.up, self.down, self.native, self.x[..., :32], self.packed, self.raw, "Q4_K")
        with self.assertRaises(ValueError):
            joint.refine(self.up, self.down, self.native, self.x, self.packed, self.raw, "other")

    def test_table_direction_descends_full_output_loss(self):
        table, idx, codes = joint._read_up(self.packed, self.up.shape)
        pre = joint._pre_lut(self.x, table, idx, codes)
        target = np.maximum(joint._pre_dense(self.x, self.up), 0)**2 @ self.down.T
        den = np.sum(target.astype("f8")**2, axis=(1, 2))
        losses, residual = joint._evaluate(pre, self.native, target, den)
        direction = joint._table_direction(self.x, self.up, self.native, pre, residual,
                                           den, table, idx, codes)
        # The regularizer is tiny here, and a small unrounded step should
        # descend the complete output objective.
        trial_pre = joint._pre_lut(self.x, table + .001*direction, idx, codes)
        trial, _ = joint._evaluate(trial_pre, self.native, target, den)
        self.assertLess(float(trial.mean()), float(losses.mean()))

    @patch.object(joint, "_codec", return_value=ToyCodec)
    @patch.object(joint, "_table_direction", return_value=np.zeros((256, 2), dtype="f4"))
    @patch.object(joint, "_down_direction", return_value=(None, None))
    @patch.object(joint, "_down_target")
    @patch.object(joint, "_evaluate")
    def test_mean_gain_cannot_hide_a_worse_visit(self, evaluate, down_target, *_):
        residual = np.zeros((2, 9, 32), dtype="f4")
        evaluate.side_effect = [(np.array([1., 1.]), residual)] + [
            (np.array([.1, 1.1]), residual)
        ] * 4
        down_target.return_value = self.native + .025
        uq, dq, ev = joint.refine(self.up, self.down, self.native, self.x,
                                  self.packed, self.raw, "Q4_K")
        self.assertEqual((uq, dq), (self.packed, self.raw))
        self.assertFalse(ev["improved"])

    def test_real_native_codecs_refine_a_recoverable_channel(self):
        import lut8_down as codec
        rng = np.random.default_rng(19)
        table = np.tile(np.array([[1., 0.]], dtype="f4"), (256, 1))
        idx = np.zeros(256*64//32, dtype="u1")
        codes = np.zeros(256*64, dtype="u1")
        codes[0] = 1
        packed = lut.pack(table, idx, codes)
        up = lut.unpack(packed, (256, 64))
        x = rng.normal(size=(2, 10, 64)).astype("f4")
        for kind in ("Q4_K", "Q6_K"):
            if kind == "Q4_K":
                block = bytearray(144)
                struct.pack_into("<ee", block, 0, .001, 0)
                block[4:8] = bytes([1])*4
            else:
                block = bytearray(210)
                block[128:192] = bytes([0xaa])*64
                block[192:208] = bytes([1])*16
                struct.pack_into("<e", block, 208, .001)
            raw = bytes(block)*4
            native = codec.decode(raw, kind, (4, 256))
            down = native.copy()
            down[:, 0] += float(np.float16(.001))
            uq, dq, ev = joint.refine(up, down, native, x, packed, raw, kind)
            self.assertTrue(ev["improved"], kind)
            self.assertNotEqual(dq, raw)
            actual = loss(up, down, x, uq, codec.decode(dq, kind, down.shape))
            self.assertTrue(np.all(actual <= loss(up, down, x, packed, native)))
            np.testing.assert_allclose(ev["final_relative_l2_by_visit"], np.sqrt(actual), atol=1e-7)

    @patch.object(joint, "_codec")
    def test_rejects_bad_projection(self, codec):
        class BadCodec(ToyCodec):
            @staticmethod
            def project(raw, kind, target):
                return np.full(target.shape, 30000, dtype="<i2").tobytes()
        codec.return_value = BadCodec
        uq, dq, ev = joint.refine(self.up, self.down, self.native, self.x,
                                  self.packed, self.raw, "Q4_K")
        self.assertEqual(dq, self.raw)
        self.assertEqual(uq, self.packed)
        self.assertFalse(ev["improved"])


if __name__ == "__main__":
    unittest.main()
