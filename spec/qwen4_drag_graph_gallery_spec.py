"""CPU-only tests for the offline graph inspector."""

import importlib.util
import json
import struct
import tempfile
import unittest
import zlib
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "gallery",
    Path(__file__).resolve().parents[1] / "scripts/qwen4_drag_graph_gallery.py",
)
gallery = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gallery)


def png():
    def chunk(kind, data):
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", zlib.crc32(kind + data))
        )

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 512, 512, 8, 0, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress((b"\0" + bytes(512)) * 512))
        + chunk(b"IEND", b"")
    )


def example(path):
    def grid(v):
        return [[v for _ in range(32)] for _ in range(32)]

    return dict(
        id="</script><script>alert(1)</script>",
        category="transfer",
        image=str(path),
        point=[20, 20],
        drag=[4, 0],
        flow=grid([4, 0]),
        baseline=grid([1, 0]),
        predicted=grid([2, 0]),
        object_mask=grid(0),
        anchor_mask=grid(0),
        edge_prob=[grid(0.8), grid(0.2)],
        edge_label=[grid(1), grid(0)],
    )


class GalleryTest(unittest.TestCase):
    def test_metrics_and_safe_embedding(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.png"
            path.write_bytes(png())
            e = example(path)
            e["object_mask"][0][0] = 1
            e["object_mask"][0][1] = 1
            e["anchor_mask"][0][1] = 1
            e["edge_label"][0][0][0] = -1
            item = gallery.prepare(e)
            self.assertEqual(item["metrics"]["baseline"]["mobile"], 3)
            self.assertEqual(item["metrics"]["graph"]["mobile"], 2)
            self.assertEqual(item["metrics"]["graph"]["background"], 2)
            self.assertEqual(item["metrics"]["graph"]["background_cells"], 1022)
            self.assertEqual(item["metrics"]["edges"]["count"], 1983)
            self.assertEqual(item["metrics"]["edges"]["accuracy"], 1)
            e["variants"] = {
                "other": dict(
                    baseline=e["predicted"],
                    predicted=e["baseline"],
                    edge_prob=e["edge_prob"],
                )
            }
            alternate = gallery.prepare(e)["variants"]["other"]
            self.assertEqual(alternate["metrics"]["graph"]["mobile"], 3)
            self.assertNotIn("image", alternate)
            page = gallery.render([e])
            self.assertNotIn(e["id"], page)
            raw = page.split("const cases=", 1)[1].split(";\n", 1)[0]
            self.assertEqual(json.loads(raw)[0]["id"], e["id"])

    def test_invalid_probability_and_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.png"
            path.write_bytes(png())
            e = example(path)
            e["edge_prob"][0][0][0] = 1.1
            with self.assertRaises(ValueError):
                gallery.prepare(e)
            e["edge_prob"] = []
            with self.assertRaises(ValueError):
                gallery.prepare(e)


if __name__ == "__main__":
    unittest.main()
