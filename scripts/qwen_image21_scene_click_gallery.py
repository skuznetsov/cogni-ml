"""Build the offline Scene Lab click prototype report."""

import argparse
import json
import math
from pathlib import Path


def report(root):
    data = json.loads((root / "click.json").read_text(encoding="utf-8"))
    rows = data["rows"]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Expected nonempty rows with unique IDs")
    for row in rows:
        original = row["id"].removesuffix("_flip")
        if (
            not original
            or Path(original).name != original
            or not (root / "frames" / (original + ".png")).is_file()
        ):
            raise ValueError(f"Missing or invalid frame: {original}")
        if ("before" in row) != ("before" in rows[0]):
            raise ValueError("Inconsistent calibration comparison")
        for name in ("field", "before") if "before" in row else ("field",):
            field = row[name]
            if len(field) != 256 or any(
                len(v) != 6
                or not all(isinstance(n, (int, float)) and math.isfinite(n) for n in v)
                for v in field
            ):
                raise ValueError(f"Invalid {name}: {row['id']}")
        if len(row["free"]) != 4 or any(len(p) != 2 for p in row["free"]):
            raise ValueError(f"Invalid free prediction: {row['id']}")
    raw = json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    output = root / "click-gallery.html"
    output.write_text(template.replace("__DATA__", raw), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report(parser.parse_args().root)
