"""Independent raster checks for the detached-stand negative control."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from qwen4_drag_mechanisms import mechanism_surface
from scene_pivot_decoy import decoy_pair
from scene_response_pivot import pair


class DecoySpec(unittest.TestCase):
    def test_geometry_and_local_invariants(self):
        y, x = np.indices((512, 512))
        for index in range(16, 24):
            with self.subTest(index=index):
                originals, point, _, center = pair(index)
                base = originals[1]["image"]
                _, world, scale, _, color, _ = mechanism_surface("seesaw", index)
                support = np.maximum(65, color * 0.58).astype(np.uint8)
                pin = (225, 218, 180)
                # Segment the original bar and fixed stand by their paint.
                foreground = (
                    np.all(base == color, axis=-1)
                    | np.all(base == support, axis=-1)
                    | np.all(base == pin, axis=-1)
                )
                distance = cv2.distanceTransform(
                    (~foreground).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
                )
                protected = (np.hypot(x - point[0], y - point[1]) <= 40) | (
                    np.hypot(x - center[0], y - center[1]) <= 24
                )
                views = decoy_pair(index)
                replay = decoy_pair(index)
                self.assertEqual(len(views), 2)
                for side, (image, repeated) in enumerate(zip(views, replay)):
                    self.assertEqual(image.shape, (512, 512, 3))
                    self.assertEqual(image.dtype, np.uint8)
                    np.testing.assert_array_equal(image, repeated)
                    for original in originals:
                        np.testing.assert_array_equal(
                            image[protected], original["image"][protected]
                        )
                    changed = np.any(image != base, axis=-1)
                    self.assertGreater(changed.sum(), 500)
                    self.assertFalse(np.any(changed & foreground))
                    # The added stand must be separated from the entire fixed assembly.
                    self.assertGreater(distance[changed].min(), 25 * scale)
                    components, _ = cv2.connectedComponents(
                        (foreground | changed).astype(np.uint8), connectivity=8
                    )
                    self.assertEqual(components - 1, 2)
                    new_pin = changed & np.all(image == pin, axis=-1)
                    py, px = np.nonzero(new_pin)
                    self.assertGreater(len(px), 30)
                    observed = np.array([px.mean(), py.mean()])
                    expected = world([-64 if side == 0 else 64, 80])
                    self.assertLess(np.linalg.norm(observed - expected), 1.5)
                    self.assertFalse(changed[[0, -1]].any())
                    self.assertFalse(changed[:, [0, -1]].any())
                self.assertFalse(np.array_equal(views[0], views[1]))

    def test_cli_rasters_match_api(self):
        script = Path(__file__).resolve().parents[1] / "scripts/scene_pivot_decoy.py"
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([sys.executable, str(script), tmp], check=True)
            paths = sorted(Path(tmp).glob("*.png"))
            self.assertEqual(len(paths), 16)
            for index in range(16, 24):
                for side, image in zip(("near", "far"), decoy_pair(index)):
                    path = Path(tmp) / f"pivot-{index:03d}-{side}.png"
                    np.testing.assert_array_equal(cv2.imread(str(path))[:, :, ::-1], image)

    def test_index_bounds(self):
        for index in (15, 24):
            with self.assertRaises(ValueError):
                decoy_pair(index)


if __name__ == "__main__":
    unittest.main()
