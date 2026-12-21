#!/usr/bin/env python3
"""Render an offline HyNomas paired drag report from gallery JSON."""

import base64
import json
import math
import sys
from pathlib import Path

METRICS = ("attention", "ffn")
SCORES = (*METRICS, "attention_raw", "ffn_raw", "attention_sham", "ffn_sham")


def numbers(values, length):
    if len(values) != length:
        raise ValueError(f"Expected {length} values")
    result = [float(v) for v in values]
    if not all(math.isfinite(v) for v in result):
        raise ValueError("Non-finite gallery value")
    return result


def prepare(root):
    rows = json.loads((root / "gallery.json").read_text())["cases"]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate gallery case")
    cross_path = root / "cross" / "verdicts.json"
    cross = json.loads(cross_path.read_text()) if cross_path.is_file() else {}
    if cross_path.is_file() and cross.keys() != {
        c["id"] for c in rows if c["group"] in ("paint", "plain")
    }:
        raise ValueError("Missing or unrelated directional controls")
    cases = []
    for c in rows:
        cells = c["cells"]
        if len(cells) != 2 or any(
            type(i) is not int or not 0 <= i < 64 for cut in cells for i in cut
        ):
            raise ValueError("Invalid edited cells")
        if len(c["points"]) != 2:
            raise ValueError("Expected two points")
        maps = {}
        for metric in METRICS:
            if len(c["maps"][metric]) != 2:
                raise ValueError("Expected two maps")
            maps[metric] = [numbers(row, 64) for row in c["maps"][metric]]
        profile = {}
        for name, lines in zip(METRICS, c["profile"], strict=True):
            if len(lines) != 4:
                raise ValueError("Expected two contact and two sham traces")
            profile[name] = [numbers(line, 54) for line in lines]
            for line, expected in zip(
                profile[name],
                c["scores"][name + "_raw"] + c["scores"][name + "_sham"],
                strict=True,
            ):
                if not math.isclose(math.fsum(line) / 54, expected, rel_tol=1e-10):
                    raise ValueError("Profile and reported mean disagree")
        image = Path(c["image"]).read_bytes()
        if not image.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("Gallery images must be PNG")
        answer = c["answer"]
        if answer not in (0, 1):
            raise ValueError("Expected answer 0 or 1")
        cases.append(
            dict(
                id=str(c["id"]),
                group=str(c["group"]),
                pair=str(c["pair"]) if c["pair"] is not None else "",
                answer=answer,
                image="data:image/png;base64,"
                + base64.b64encode(image).decode("ascii"),
                points=[numbers(p, 2) for p in c["points"]],
                grab=numbers(c["grab"], 2),
                cells=cells,
                crossed={m: numbers(cross[c["id"]][m], 2) for m in METRICS}
                if c["id"] in cross
                else None,
                maps=maps,
                profile=profile,
                scores={k: numbers(c["scores"][k], 2) for k in SCORES},
            )
        )
    return cases


def main():
    if len(sys.argv) != 2:
        raise SystemExit("Usage: hy_drag_gallery.py ROOT")
    root = Path(sys.argv[1])
    data = json.dumps(prepare(root), ensure_ascii=True, allow_nan=False)
    data = data.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    page = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    (root / "gallery.html").write_text(page.replace("__DATA__", data), encoding="utf-8")


if __name__ == "__main__":
    main()
