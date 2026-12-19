"""Falsifiers for scene splitting, light transport and held-out isolation."""
import sys
import unittest
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from qwen_image21_cast_model import CastNet, panels, transport, objective, hold_receiver, roster


class CastSpec(unittest.TestCase):
    def test_attention_moves_with_light_and_local_control_does_not(self):
        for dx in (-80, 80):
            offset = np.array([[dx, 16]], np.float32)
            row = 6 * 12 + (9 if dx > 0 else 2)
            prior = transport(offset, True)[0, :, row].mean(0)
            self.assertEqual(np.argmax(prior), row - dx // 16 - 12)
            self.assertEqual(np.argmax(transport(offset, False)[0, :, row].mean(0)), row)

    def test_remote_tokens_and_batch_isolation(self):
        mx.random.seed(1)
        z = np.zeros((2, 12, 12, 4), np.float32)
        z[1, 5, 2] = 4
        offset = np.array([[96, 0]] * 2, np.float32)
        model = CastNet(4)
        for remote in (False, True):
            def apply(x):
                return np.asarray(model(mx.array(x), mx.array(offset), mx.array(transport(offset, remote))))
            result = apply(z)
            self.assertEqual(np.any(result[0, 5, 8] != result[1, 5, 8]), remote)
            z2 = z.copy()
            z2[1] *= -2
            np.testing.assert_array_equal(result[0], apply(z2)[0])

    def test_fixed_receiver_on_both_sides(self):
        test = [dict(offset=[dx, 0]) for dx in (80, 80, -90, -90)]
        clean = np.broadcast_to(np.arange(4)[:, None, None, None], (4, 12, 12, 2))
        held = hold_receiver(test, clean)
        np.testing.assert_array_equal(held[::2], clean[::2])
        for idx, limit in ((1, 5), (3, -5)):
            np.testing.assert_array_equal(held[idx, :, :limit], idx if idx == 1 else idx - 1)
            np.testing.assert_array_equal(held[idx, :, limit:], idx - 1 if idx == 1 else idx)

    def test_schedule_and_pair_rejection(self):
        rows = [dict(key='k'+p, pos=p, split='train', pair='k', offset=[80, 1]) for p in 'ab']
        self.assertEqual(panels(rows[::-1], 'train'), rows)
        for wrong in (dict(pos='a'), dict(split='val'), dict(offset=[80, 0]), dict(key='ka')):
            with self.assertRaises(ValueError):
                panels([rows[0], dict(rows[1], **wrong)], 'train')

    def test_training_roster_binds_split_and_lighting(self):
        a = dict(key='ka', pos='a', split='train', pair='k', offset=[80, 1])
        for change in (dict(split='val'), dict(offset=[82, 1]), dict(pair='other')):
            self.assertNotEqual(roster([a]), roster([dict(a, **change)]))
        self.assertEqual(roster([a]), roster([dict(a, radius=13)]))

    def test_move_penalty_distinguishes_stale_and_correct(self):
        correct = mx.array([1., -1.]).reshape(2, 1, 1, 1)
        self.assertEqual(objective(correct, correct).item(), 0)
        self.assertGreater(objective(-correct, correct).item(), objective(mx.zeros_like(correct), correct).item())


if __name__ == "__main__":
    unittest.main()
