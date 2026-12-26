"""CPU tests for shared correction directions folded into native GGUF codes."""
import struct
import unittest

import numpy as np

import lut8_down
import lut8_pool


def fixture(kind, blocks=64):
    if kind == "Q4_K":
        b = bytearray(144)
        struct.pack_into("<ee", b, 0, 1., 0.)
        b[4:8] = bytes([1])*4
        b[12:16] = bytes([1])*4
        b[16:] = bytes([0x88])*128
    else:
        b = bytearray(210)
        b[128:192] = bytes([0xaa])*64
        b[192:208] = bytes([1])*16
        struct.pack_into("<e", b, 208, 1.)
    return bytes(b)*blocks


class PoolTests(unittest.TestCase):
    def test_repeated_patterns_use_pool_and_keep_native_headers(self):
        for kind in ("Q4_K", "Q6_K"):
            raw = fixture(kind)
            shape = (2, 8192)
            native = lut8_down.decode(raw, kind, shape)
            pattern = np.array([1, -1, 1, 0, -1, 1, 0, -1,
                                1, 1, 0, -1, 1, 0, -1, 1], dtype="f4")
            target = native + np.tile(pattern, native.size//16).reshape(shape)*.9
            energy = np.linspace(.5, 2., shape[1], dtype="f4")
            updated, evidence = lut8_pool.propose(raw, kind, native, target, target, energy)
            again, ev2 = lut8_pool.propose(raw, kind, native, target, target, energy)
            self.assertEqual((updated, evidence), (again, ev2))
            self.assertGreater(evidence["dictionary_groups"], 0)
            self.assertLess(evidence["weighted_target_sse_after"], evidence["weighted_target_sse_before"])
            size = {"Q4_K": 144, "Q6_K": 210}[kind]
            for i in range(0, len(raw), size):
                if kind == "Q4_K":
                    self.assertEqual(raw[i:i+16], updated[i:i+16])
                else:
                    self.assertEqual(raw[i+192:i+210], updated[i+192:i+210])
            decoded = lut8_down.decode(updated, kind, shape)
            self.assertLess(np.sum(energy*(decoded-target)**2), np.sum(energy*(native-target)**2))

    def test_zero_energy_and_identity_never_edit(self):
        for kind in ("Q4_K", "Q6_K"):
            raw = fixture(kind, 2)
            native = lut8_down.decode(raw, kind, (1, 512))
            energy = np.ones(512, dtype="f4")
            self.assertEqual(lut8_pool.propose(raw, kind, native, native, native, energy)[0], raw)
            self.assertEqual(lut8_pool.propose(raw, kind, native, native+2, native+2, energy*0)[0], raw)

    def test_zero_energy_channels_are_never_changed(self):
        for kind in ("Q4_K", "Q6_K"):
            raw = fixture(kind, 2)
            native = lut8_down.decode(raw, kind, (1, 512))
            energy = np.zeros(512, dtype="f4")
            energy[::16] = 1
            target = native + 1
            updated, _ = lut8_pool.propose(raw, kind, native, target, target, energy)
            decoded = lut8_down.decode(updated, kind, native.shape)
            np.testing.assert_array_equal(decoded[:, energy == 0], native[:, energy == 0])
            np.testing.assert_array_equal(decoded[:, energy > 0], target[:, energy > 0])

    def test_invalid_and_stale_inputs_are_rejected(self):
        raw = fixture("Q4_K", 1)
        native = lut8_down.decode(raw, "Q4_K", (1, 256))
        e = np.ones(256, dtype="f4")
        for n, b, t, w in [(native+1, native, native, e),
                            (native, native*np.nan, native, e),
                            (native, native, native*np.nan, e),
                            (native, native, native, -e),
                            (native, native, native, e[:-1])]:
            with self.assertRaises(ValueError):
                lut8_pool.propose(raw, "Q4_K", n, b, t, w)
        bad = bytearray(raw)
        struct.pack_into("<e", bad, 0, float("nan"))
        with self.assertRaises(ValueError):
            lut8_pool.propose(bytes(bad), "Q4_K", native, native, native, e)


if __name__ == "__main__":
    unittest.main()
