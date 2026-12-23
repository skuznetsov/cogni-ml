"""CPU-only checks for caption recheck warnings and input boundaries."""

import unittest

from PIL import Image

from scene_region_recheck import background_like, matched_views, set_prompt, warnings


class RecheckSpec(unittest.TestCase):
    def test_warnings_preserve_raw_and_detect_loops(self):
        raw = "A blue area addCriterion A blue area addCriterion"
        self.assertIn("repeated phrase", warnings(raw))
        self.assertIn("generation artifact", warnings(raw))
        self.assertEqual(warnings("A blue area."), [])
        self.assertIn("empty", warnings("  "))

    def test_background_requires_full_bounds_and_area(self):
        record = {"bbox": [0, 0, 100, 100], "area_pixels": 6000}
        self.assertTrue(background_like(record, (100, 100)))
        self.assertFalse(background_like({**record, "area_pixels": 5999}, (100, 100)))
        self.assertFalse(background_like({**record, "bbox": [1, 0, 100, 100]}, (100, 100)))

    def test_mask_registration_and_exterior(self):
        scene = Image.new("RGB", (4, 3), (210, 205, 200))
        scene.putpixel((1, 1), (10, 30, 60))
        mask = Image.new("L", scene.size, 0)
        mask.putpixel((1, 1), 255)
        crop = scene.crop((1, 1, 2, 2))
        views = matched_views(scene, mask, crop, (1, 1))
        self.assertEqual(views["flat"].tobytes(), scene.tobytes())
        self.assertEqual(views["surround"].getpixel((1, 1)), (210, 205, 200))
        self.assertEqual(views["padded"].getpixel((0, 0)), (127, 127, 127))
        with self.assertRaises(ValueError):
            matched_views(scene, mask, crop, (0, 0))

    def test_chat_template_requires_one_image(self):
        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                return "<|image_pad|>" if messages[0]["content"][1]["text"] else ""

        class Processor:
            tokenizer = Tokenizer()

        processor = Processor()
        set_prompt(processor, "Describe briefly.")
        self.assertEqual(processor.template, "<|image_pad|>")
        with self.assertRaises(ValueError):
            set_prompt(processor, "")


if __name__ == "__main__":
    unittest.main()
