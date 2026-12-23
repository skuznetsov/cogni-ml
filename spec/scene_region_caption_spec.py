"""CPU-only checks for the blind region caption input boundary."""

import importlib.util
from pathlib import Path
import tempfile
import unittest

from PIL import Image, PngImagePlugin

MODULE = Path(__file__).resolve().parents[1] / "scripts" / "scene_region_caption.py"
SPEC = importlib.util.spec_from_file_location("scene_region_caption", MODULE)
caption = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(caption)


class RegionCaptionInputSpec(unittest.TestCase):
    def test_png_names_and_metadata_do_not_survive(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = Image.new("RGBA", (80, 80), (20, 50, 90, 128))
            for name in ("answer-a.png", "answer-b.png"):
                metadata = PngImagePlugin.PngInfo()
                metadata.add_text("description", name)
                image.save(root / name, pnginfo=metadata)
            a, b = (caption.load_image(root / name) for name in ("answer-a.png", "answer-b.png"))
            self.assertEqual(a.mode, "RGB")
            self.assertEqual(a.tobytes(), b.tobytes())
            self.assertFalse(a.info)
            self.assertFalse(b.info)

    def test_rejects_non_png(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "wrong.png"
            Image.new("RGB", (8, 8)).save(path, format="JPEG")
            with self.assertRaises(ValueError):
                caption.load_image(path)


if __name__ == "__main__":
    unittest.main()
