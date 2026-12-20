"""Protect source state and reject non-translations before inference."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from qwen_image21_phase_replay import Source, adam_control, chained, poses


class ReplaySpec(unittest.TestCase):
    def test_chained_is_separate_and_signed(self):
        state = Source(np.zeros((1, 1, 1)), np.array([12]), np.array([25]))
        calls = []

        def shift(s, dx, dy):
            calls.append((int(s.x[0]), int(s.y[0]), dx, dy))
            return s.z + 1

        out = chained(state, 0, -3, shift)
        np.testing.assert_array_equal(state.z, 0)
        np.testing.assert_array_equal(out, 3)
        self.assertEqual(calls, [(25, 12, 0, -1), (25, 11, 0, -1), (25, 10, 0, -1)])
        with self.assertRaises(ValueError):
            chained(state, 2, 1, shift)

    def test_adam_rejects_leaked_or_degenerate_start(self):
        src = np.zeros((12, 12, 64), "f")
        state = Source(src, np.array([64]), np.array([70]))
        with self.assertRaisesRegex(ValueError, "Unmasked"):
            adam_control(state, src + 1, None, -7, -11)
        for dx, dy in ((0, 0), (191, 0), (1, -191)):
            with self.assertRaisesRegex(ValueError, "overlap"):
                adam_control(state, src, None, dx, dy)

    def test_only_test_translations_without_destinations(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            row = dict(key="a", split="test", dx=1, dy=3)

            def write(rows):
                (root / "rows.json").write_text(json.dumps(rows))

            write([row, dict(row, key="b", split="val")])
            self.assertEqual(poses(root), [("a", 1, 3)])
            for keys in (["a", "a"], ["b"], ["unknown"]):
                with self.assertRaises(ValueError):
                    poses(root, keys)
            for rows in (
                [row, row],
                [dict(row, rotation=90)],
                [dict(row, dx=True)],
                [dict(row, key="../s")],
            ):
                write(rows)
                with self.assertRaises(ValueError):
                    poses(root)
