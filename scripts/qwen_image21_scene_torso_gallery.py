"""Build the offline Scene Lab torso trace comparison."""

import argparse
import json
import math
from pathlib import Path


def report(root):
    data = json.loads((root / "torso.json").read_text(encoding="utf-8"))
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

        def vector(value, size):
            return (
                isinstance(value, list)
                and len(value) == size
                and all(isinstance(n, (int, float)) and math.isfinite(n) for n in value)
            )

        if not all(vector(row.get(k), 2) for k in ("body", "anchor")):
            raise ValueError(f"Invalid torso points: {row['id']}")
        if len(row.get("shoulders", [])) != 2 or not all(
            vector(v, 2) for v in row["shoulders"]
        ):
            raise ValueError(f"Invalid predicted shoulders: {row['id']}")
        if not isinstance(row.get("bend"), (int, float)) or not math.isfinite(
            row["bend"]
        ):
            raise ValueError(f"Invalid bend: {row['id']}")
        if len(row["field"]) != 256 or not all(vector(v, 6) for v in row["field"]):
            raise ValueError(f"Invalid click field: {row['id']}")
        for arm in row["arms"]:
            if not all(vector(arm.get(k), 2) for k in ("palm", "elbow", "shoulder")):
                raise ValueError(f"Invalid arm: {row['id']}")
            if arm.get("reference") != "none" and not vector(arm.get("wrist"), 2):
                raise ValueError(f"Invalid wrist: {row['id']}")
    raw = json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    output = root / "torso-gallery.html"
    output.write_text(template.replace("__DATA__", raw), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report(parser.parse_args().root)
