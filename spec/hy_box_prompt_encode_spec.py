"""CPU checks for compact HyNomas prompt export helpers."""

import importlib.util
from pathlib import Path
import unittest

import numpy as np

spec = importlib.util.spec_from_file_location(
    "hy_box_prompt_encode",
    Path(__file__).resolve().parents[1] / "scripts/hy_box_prompt_encode.py",
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class PromptExportSpec(unittest.TestCase):
    def test_keys_and_text(self):
        self.assertEqual(
            module.validate_prompts({"left": "A boat."}), {"left": "A boat."}
        )
        for value in (
            {},
            {"../left": "x"},
            {"Left": "x"},
            {"left": " "},
            {"left": "a" + chr(0)},
            {"left": 3},
        ):
            with self.assertRaises(ValueError):
                module.validate_prompts(value)

    def test_crop_preserves_attended_suffix(self):
        hidden = np.arange(18).reshape(1, 6, 3)
        result = module.compact_crop(hidden, 2, [1, 1, 1, 1, 0, 0])
        np.testing.assert_array_equal(result, hidden[:, 2:4, :])

    def test_invalid_mask_rejected(self):
        hidden = np.zeros((1, 5, 3))
        for mask in ([1, 1, 0, 1, 0], [1, 1, 2, 0, 0], [1, 1, 0], [1, 1, 0, 0, 0]):
            with self.assertRaises(ValueError):
                module.compact_crop(hidden, 2, mask)


if __name__ == "__main__":
    unittest.main()
