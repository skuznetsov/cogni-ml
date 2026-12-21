"""CPU checks for the paired latent intervention."""

import importlib.util
from pathlib import Path
import unittest

import numpy as np
import torch

SPEC = importlib.util.spec_from_file_location(
    "hy_nomas_scene_response",
    Path(__file__).resolve().parents[1] / "scripts/hy_nomas_scene_response.py",
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class SceneResponseTests(unittest.TestCase):
    def test_temporal_pair_changes_only_first_slot(self):
        source = np.ones((2, 3, 4), dtype=np.float32)
        following = source * 2
        delta = source * 0.3
        noise = torch.zeros((2, 2, 3, 4))
        pair = MODULE.make_pair(source, delta, noise, 0.35, following)
        self.assertEqual(tuple(pair.shape), (2, 2, 2, 3, 4))
        torch.testing.assert_close(pair[0, 1], pair[1, 1])
        torch.testing.assert_close(
            (pair[0, 0] - pair[1, 0]) / 2, torch.from_numpy(delta * 0.65)
        )

    def test_single_slot_pair(self):
        source = np.ones((2, 3, 4), dtype=np.float32)
        pair = MODULE.make_pair(
            source, source, torch.zeros_like(torch.from_numpy(source)), 0.5
        )
        torch.testing.assert_close(pair[0], torch.from_numpy(source))
        torch.testing.assert_close(pair[1], torch.zeros_like(pair[1]))


if __name__ == "__main__":
    unittest.main()
