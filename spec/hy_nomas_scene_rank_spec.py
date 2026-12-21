"""CPU checks for the frozen scene scorer's input and causal attention contract."""

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location(
    "scene_rank", SCRIPTS / "hy_nomas_scene_rank.py"
)
rank = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rank)


class SceneRankTests(unittest.TestCase):
    def test_swap_changes_only_the_history(self):
        rows = [dict(pair=16, motion="bend", support=side) for side in ("near", "far")]
        pairs = np.array([[[1], [2]], [[3], [4]]], dtype=np.float32)
        changed = rank.swap_history(rows, pairs)
        np.testing.assert_array_equal(changed, [[[3], [2]], [[1], [4]]])
        np.testing.assert_array_equal(rank.swap_history(rows, changed), pairs)
        with self.assertRaisesRegex(ValueError, "Unchanged"):
            rank.swap_history(rows, [pairs[0], pairs[0]])

    def test_noise_is_fixed_float32(self):
        a, b = rank.noise(), rank.noise()
        self.assertEqual(a.shape, (16, 16, 32))
        self.assertEqual(a.dtype, np.float32)
        np.testing.assert_array_equal(a, b)

    def test_manifest_and_frame_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = []
            for i in range(5):
                path = root / f"{i}.png"
                Image.new("RGB", (512, 512), (i * 50,) * 3).save(path)
                paths.append(str(path))
            row = {"id": "test_1", "source": paths[0], "frames": paths[1:]}
            (root / "cases.json").write_text(json.dumps([row]))
            self.assertEqual(rank.read_cases(root), [row])
            frames = rank.frame_tensor(row)
            self.assertEqual(tuple(frames.shape), (1, 3, 8, 512, 512))
            torch.testing.assert_close(
                frames[0, 0, :, 0, 0],
                torch.tensor([0, 0, 0, 0, 50, 100, 150, 200]) / 127.5 - 1,
            )
            (root / "cases.json").write_text(json.dumps([row, row]))
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                rank.read_cases(root)
            row["id"] = "../escape"
            (root / "cases.json").write_text(json.dumps([row]))
            with self.assertRaisesRegex(ValueError, "Unsafe"):
                rank.read_cases(root)

    def test_segment_attention_matches_dense_causal_reference(self):
        torch.manual_seed(8)

        # Each segment contains image tokens followed by its own text token.
        def streams():
            return tuple(torch.randn(2, 4, 2, 8) for _ in range(3)), tuple(
                torch.randn(2, 1, 2, 8) for _ in range(3)
            )

        hi, ht = streams()
        fi, ft = streams()
        adapter = rank.SegmentAttention()
        hist = adapter((hi[0], ht[0]), (hi[1], ht[1]), (hi[2], ht[2]))
        adapter.read_history = True
        future = adapter((fi[0], ft[0]), (fi[1], ft[1]), (fi[2], ft[2]))
        q, k, v = [
            torch.cat((hi[i], ht[i], fi[i], ft[i]), dim=1).transpose(1, 2)
            for i in range(3)
        ]
        mask = torch.ones(10, 10, dtype=torch.bool)
        mask[:5, 5:] = False
        expected = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=mask
        )
        expected = expected.transpose(1, 2).contiguous().flatten(2)
        torch.testing.assert_close(torch.cat((hist, future), dim=1), expected)

    def test_future_requires_history(self):
        adapter = rank.SegmentAttention()
        adapter.read_history = True
        x = torch.zeros(1, 1, 1, 8)
        with self.assertRaisesRegex(RuntimeError, "History"):
            adapter((x, x), (x, x), (x, x))

    def test_history_is_encoded_without_future_pixels(self):
        calls = []

        def encoder(frames):
            calls.append(frames.shape[2])
            # Deliberately mix all input frames to expose history leakage.
            return frames.mean().expand(1, 32, frames.shape[2] // 4, 16, 16)

        frames = torch.zeros(1, 3, 8, 2, 2)
        frames[:, :, 4:] = 1
        cache = {}
        with patch.object(rank, "frame_tensor", return_value=frames):
            pair = rank.encode_pair(encoder, {"source": "source"}, "cpu", cache)
            again = rank.encode_pair(encoder, {"source": "source"}, "cpu", cache)
        self.assertEqual(calls, [4, 8, 8])
        self.assertTrue(np.all(pair[0] == 0))
        self.assertTrue(np.all(pair[1] == 0.5))
        np.testing.assert_array_equal(pair, again)


if __name__ == "__main__":
    unittest.main()
