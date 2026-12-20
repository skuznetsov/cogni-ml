"""CPU checks for source-only pose teacher geometry and optimization."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from qwen_image21_phase_refine import aligned
from qwen_image21_phase_rotation import rotate_canvas
from qwen_image21_pose_teacher import alignment, minimize, schedule, solve, window


def row(i=0, j=0):
    return dict(
        key=f"p{i:03}_d{j}",
        source=f"p{i:03}",
        identity=i,
        split="train" if i < 64 else "val",
        rotation=90 if j % 2 else 0,
        a=dict(x=80, y=90, z=70),
        b=dict(x=87, y=84, z=70),
        dx=7,
        dy=-6,
    )


class TeacherSpec(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        mx.set_default_device(mx.cpu)

    def test_balanced_train_slice(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rows = [row(i, j) for i in range(72) for j in range(4)]
            (root / "rows.json").write_text(json.dumps(rows[::-1]))
            keys = [r["key"] for r in schedule(root, 64)]
            self.assertEqual(keys, [f"p{i:03}_d{i % 4}" for i in range(64)])
            self.assertEqual(schedule(root, 2, 62)[0]["key"], "p062_d2")
            for count, offset in [(0, 0), (2, 63), (1, -1)]:
                with self.assertRaises(ValueError):
                    schedule(root, count, offset)
            rows[0]["split"] = "test"
            (root / "rows.json").write_text(json.dumps(rows))
            with self.assertRaises(ValueError):
                schedule(root, 1)

    def test_pivot_rotation_and_common_domain(self):
        for j in (0, 1):
            r = row(j=j)
            src = np.zeros((1, 192, 192, 1), dtype="f")
            # Pixel centers relative to the pivot transform with the -1 offset.
            x, y = r["a"]["x"] + 3, r["a"]["y"] - 5
            src[0, y, x, 0] = 1
            ref = rotate_canvas(src) if j else src
            dx, dy = alignment(r)
            dst = np.zeros_like(src)
            xx, yy = (191 - y + dx, x + dy) if j else (x + dx, y + dy)
            dst[0, yy, xx, 0] = 1
            a, b = aligned(ref, dst, dx, dy)
            np.testing.assert_array_equal(a, b)
            self.assertEqual(a.sum(), 1)

    def test_budget_and_inactive_bits(self):
        start = np.zeros((12, 12, 64), dtype="f")
        start[0, 0, 0] = -0.0
        active = window(row())
        self.assertEqual(active.sum(), 64)
        for budget in (1, 2, 5):
            result, log = minimize(
                lambda z: mx.sum((z - 0.2) ** 2), start, active, budget
            )
            self.assertLessEqual(log["calls"], budget)
            self.assertLessEqual(log["final_loss"], log["initial_loss"])
            self.assertEqual(result[~active].tobytes(), start[~active].tobytes())
        with self.assertRaises(ValueError):
            minimize(lambda z: mx.sum(z), start, active, 0)

    def test_source_only_solve(self):
        src = np.zeros((12, 12, 64), dtype="f")

        def decode(z):
            return mx.repeat(mx.repeat(z[..., :3], 16, axis=1), 16, axis=2)

        with patch("qwen_image21_pose_teacher.predict", return_value=src.copy()):
            result, info = solve(decode, src, row(), None, None, 1)
        self.assertEqual(info["calls"], 1)
        self.assertEqual(result.tobytes(), src.tobytes())


if __name__ == "__main__":
    unittest.main()
