#!/usr/bin/env python3
"""Render a self-contained, offline HyNomas still-contact gallery."""

import base64
import json
import math
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

METRICS = ("attention", "ffn")


def finite(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Non-finite gallery value")
    return value


def pair_points(value):
    if len(value) != 2 or any(len(p) != 2 for p in value):
        raise ValueError("Expected two points")
    return [[finite(v) for v in p] for p in value]


def prepare(root):
    rows = json.loads((root / "gallery.json").read_text())["cases"]
    transfer = root / "transfer" / "gallery.json"
    if transfer.is_file():
        rows += json.loads(transfer.read_text())["cases"]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate gallery case")
    cases = []
    for c in rows:
        cells = [[int(i) for i in cut] for cut in c["cells"]]
        if len(cells) != 2 or any(i < 0 or i >= 64 for cut in cells for i in cut):
            raise ValueError("Invalid edited cells")
        grab = [finite(v) for v in c["grab"]]
        if len(grab) != 2:
            raise ValueError("Invalid grab")
        maps, scores = {}, {}
        for metric in METRICS:
            rows = c["maps"][metric]
            if len(rows) != 2 or any(len(row) != 64 for row in rows):
                raise ValueError("Expected two 8 by 8 maps")
            maps[metric] = [[finite(v) for v in row] for row in rows]
        for key, values in c["scores"].items():
            if len(values) == 2:
                scores[str(key)] = [finite(v) for v in values]
        image = Path(c["image"]).read_bytes()
        if not image.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("Gallery images must be PNG")
        decoded = []
        path = root / "decode" / (c["id"] + ".npy")
        if path.is_file():
            images = np.load(path)
            if images.shape != (3, 256, 256, 3) or images.dtype != np.uint8:
                raise ValueError("Unexpected decoder preview")
            for frame in images:
                buf = BytesIO()
                Image.fromarray(frame).save(buf, format="PNG")
                decoded.append(
                    "data:image/png;base64,"
                    + base64.b64encode(buf.getvalue()).decode("ascii")
                )
        cases.append(
            {
                "decoded": decoded,
                "id": str(c["id"]),
                "group": str(c["group"]),
                "pair": str(c["pair"]) if c["pair"] is not None else "",
                "answer": c["answer"],
                "image": "data:image/png;base64,"
                + base64.b64encode(image).decode("ascii"),
                "points": pair_points(c["points"]),
                "grab": grab,
                "cells": cells,
                "maps": maps,
                "scores": scores,
            }
        )
    return cases


PAGE = Path(__file__).with_suffix(".html")


def main():
    if len(sys.argv) != 2:
        raise SystemExit("Usage: hy_contact_gallery.py ROOT")
    root = Path(sys.argv[1])
    data = json.dumps(prepare(root), ensure_ascii=True, allow_nan=False)
    # Prevent JSON strings from terminating the script element.
    data = data.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    (root / "gallery.html").write_text(
        PAGE.read_text().replace("__DATA__", data), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
