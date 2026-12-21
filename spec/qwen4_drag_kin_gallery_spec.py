"""CPU-only tests for the recorded kinematic comparison gallery."""

import importlib.util
import json
import struct
import tempfile
import unittest
import zlib
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "kin_gallery",
    Path(__file__).resolve().parents[1] / "scripts/qwen4_drag_kin_gallery.py",
)
gallery = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gallery)


def png(alpha=False):
    def chunk(kind, data):
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", zlib.crc32(kind + data))
        )

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(
            b"IHDR", struct.pack(">IIBBBBB", 512, 512, 8, 6 if alpha else 2, 0, 0, 0)
        )
        + chunk(
            b"IDAT", zlib.compress((b"\0" + bytes(512 * (4 if alpha else 3))) * 512)
        )
        + chunk(b"IEND", b"")
    )


def example(path):
    def grid(value):
        return [[value for _ in range(32)] for _ in range(32)]

    return dict(
        id="</script><script>alert(1)</script>",
        category="transfer_ninja",
        description="Source & proxy",
        image=str(path),
        point=[20, 20],
        drag=[4, 0],
        flow=grid([4, 0]),
        baseline=grid([1, 0]),
        predicted=grid([3, 0]),
        object_mask=grid(0),
        anchor_mask=grid(0),
        kind=1,
        predicted_kind=2,
        probs=[0.1, 0.2, 0.6, 0.1],
        joints=[[10, 10], [20, 20], [15, 15]],
        predicted_joints=[[10, 10], [20, 20], [15, 15]],
    )


class GalleryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "source.png"
        self.path.write_bytes(png())
        self.e = example(self.path)

    def test_metrics_exclude_anchors_and_background(self):
        self.e["object_mask"][0][0] = 1
        self.e["object_mask"][0][1] = 1
        self.e["anchor_mask"][0][1] = 1
        result = gallery.prepare(self.e)["metrics"]
        self.assertEqual(result["baseline"]["epe"], 3)
        self.assertEqual(result["predicted"]["epe"], 1)
        self.assertEqual(result["predicted"]["background"], 3)
        self.assertEqual(result["predicted"]["mobile_cells"], 1)
        self.assertEqual(result["predicted"]["background_cells"], 1022)

    def test_safe_embedded_json_and_transfer_label(self):
        page = gallery.render({"examples": [self.e]})
        payload = page.split("const cases=", 1)[1].split(";\n", 1)[0]
        self.assertNotIn("</script>", payload)
        self.assertEqual(json.loads(payload)[0]["id"], self.e["id"])
        self.assertIn("No physical movement was observed", page)

    def test_rgba_studio_frame(self):
        self.path.write_bytes(png(alpha=True))
        self.assertTrue(gallery.prepare(self.e)["image"].startswith("data:image/png"))

    def test_control_computes_its_own_motion(self):
        keys = ("predicted_kind", "probs", "predicted_joints")
        comparison = {key: self.e[key] for key in keys}
        comparison["predicted"] = self.e["flow"]
        self.e["object_mask"][1][1] = 1
        item = gallery.prepare({**self.e, "control": comparison})
        self.assertEqual(item["control"]["metrics"]["predicted"]["epe"], 0)
        self.assertEqual(item["metrics"]["predicted"]["epe"], 1)

    def test_invalid_inputs_rejected(self):
        for key, value in (
            ("kind", 4),
            ("probs", [0, 0, 0, 0]),
            ("point", [float("nan"), 0]),
            ("flow", []),
            ("category", "unknown"),
            ("joints", [[1, 2]]),
        ):
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    gallery.prepare({**self.e, key: value})
        with self.assertRaises(ValueError):
            gallery.render({"examples": [self.e, self.e]})
        self.path.write_bytes(b"invalid")
        with self.assertRaises(ValueError):
            gallery.prepare(self.e)


if __name__ == "__main__":
    unittest.main()
