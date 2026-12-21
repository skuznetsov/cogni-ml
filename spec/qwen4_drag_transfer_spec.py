"""CPU checks for counterfactual packet-region transfer fixtures."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from qwen4_drag_transfer import PLATE_AREA, TILE_AREA, transfer_cases, visible_areas


def packet(version, maps):
    header = version + (64).to_bytes(4, "little")
    return header + bytes((1024 + 3 * 144) * 64 * 4) + maps.astype("<u4").tobytes()


class TransferSpec(unittest.TestCase):
    def test_slm1_visible_area(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "view.slm"
            maps = np.zeros((512, 512), dtype=np.uint32)
            maps[:16, :16] = PLATE_AREA
            maps[:8, 16:32] = PLATE_AREA + TILE_AREA
            path.write_bytes(packet(b"SLM1", maps))
            area = visible_areas(path)
            self.assertEqual(area[0, 0, 0], 1)
            self.assertEqual(area[1, 0, 1], 0.5)
            self.assertEqual(area.sum(), 1.5)

    def test_slm2_composites_front_over_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "view.slm"
            maps = np.zeros((2, 512, 512), dtype=np.uint32)
            maps[0, :16, :16] = (1 << 30) | (15 << 26)
            maps[1, :16, :16] = (2 << 30) | (5 << 26)
            path.write_bytes(packet(b"SLM2", maps))
            area = visible_areas(path)
            self.assertAlmostEqual(area[0, 0, 0], 2 / 3)
            self.assertAlmostEqual(area[1, 0, 0], 1 / 3)

    def test_rejects_bad_packet_and_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "bad.slm"
            path.write_bytes(b"SLM2" + (64).to_bytes(4, "little"))
            with self.assertRaises(ValueError):
                visible_areas(path)
            (root / "stress.json").write_text(json.dumps([{"id": "../escape"}]))
            with self.assertRaises(ValueError):
                list(transfer_cases(root))
            with self.assertRaises(ValueError):
                list(transfer_cases(root, gestures=0))


if __name__ == "__main__":
    unittest.main()
