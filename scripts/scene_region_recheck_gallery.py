"""Build an offline caption audit. Keep rejected text available for inspection."""

import argparse
import hashlib
import html
import json
from pathlib import Path

from scene_region_recheck import background_like, requested


def escape(value):
    return html.escape(str(value), quote=True)


def read_clicks(out):
    path = out / "clicks/clicks.json"
    if not path.exists():
        return ""
    data = json.loads(path.read_text())
    groups = {}
    for row in data["results"]:
        if "image" in row:
            name = row["image"]
            if (
                Path(name).name != name
                or hashlib.sha256((path.parent / name).read_bytes()).hexdigest() != row["sha256"]
            ):
                raise ValueError("Stale replay image")
        groups.setdefault(row.get("sha256"), []).append(row)
    rows = []
    for values in groups.values():
        first = values[0]
        ids = ", ".join(escape(r["id"]) for r in values)
        if first["warnings"]:
            answer = "Abstain · " + escape(", ".join(first["warnings"]))
        else:
            answer = f'<a href="clicks/{escape(first["image"])}">{escape(first["raw"])}</a>'
        if "detail" in first:
            detail = "Abstain" if first["detail_warnings"] else escape(first["detail"])
            answer += f" &nbsp;→&nbsp; {detail}"
        rows.append(f"<p><b>{ids}</b> · {answer}</p>")
    return (
        "<article><h2>Replay on the original grid selections</h2>"
        "<p>Mean exterior color. Short question → explicit request for the pattern color. Identical images share one call per question. "
        '<a href="clicks/clicks.json">View click coordinates and raw text</a></p>'
        + "".join(rows)
        + "</article>"
    )


def build(source, out):
    data = json.loads((out / "results.json").read_text())
    audit = json.loads((out / "input-audit.json").read_text())
    counts = {r["image"]: r["visual_tokens"] for r in audit["images"]}
    expected = {
        (p, image)
        for p in ("original", "fragment", "short")
        for image in counts
        if requested(p, Path(image).stem.split("-", 1)[1])
    }
    found = [(r["prompt"], r["image"]) for r in data["results"]]
    if set(found) != expected or len(found) != len(expected):
        raise ValueError("Incomplete or duplicate caption matrix")
    stats = json.loads((source / "regions/stats.json").read_text())
    records = {r["id"]: r for r in stats["regions"]}
    groups = {}
    for row in data["results"]:
        image = row["image"]
        if (
            Path(image).name != image
            or hashlib.sha256((out / image).read_bytes()).hexdigest() != row["sha256"]
        ):
            raise ValueError("Stale caption image")
        groups.setdefault(row["case"], {}).setdefault(row["variant"], []).append(row)
    cards, evidence = [], []
    labels = {
        "isolated": "Masked crop",
        "enlarged": "2× masked crop",
        "padded": "Gray margin",
        "flat": "Mean exterior color",
        "context": "Actual surroundings",
        "surround": "Object removed",
    }
    for case, views in sorted(groups.items()):
        source_id = views["isolated"][0]["source_id"]
        record = records.get(source_id.removeprefix("region-"))
        background = bool(record and background_like(record, stats["source_size"]))
        note = ""
        if background:
            note = "Large mask touching all four edges. Its hole can look like an object."
        elif record:
            x, y, right, bottom = record["bbox"]
            w, h = stats["source_size"]
            if x == 0 or y == 0 or right == w or bottom == h:
                note = "The selection touches the frame. Only a fragment may be visible."
        figures = []
        for variant, title in labels.items():
            if variant not in views:
                continue
            values = views[variant]
            image = values[0]["image"]
            descriptions = []
            for row in sorted(
                values, key=lambda r: ("fragment", "short", "original").index(r["prompt"])
            ):
                flags = list(row["warnings"])
                if background:
                    flags.append("background-like mask")
                if variant == "surround":
                    flags.append("mask contents removed")
                status = "Abstain" if flags else "Unverified"
                raw = f'<blockquote>{escape(row["raw"])}</blockquote>'
                if flags:
                    raw = f"<details><summary>View raw caption</summary>{raw}</details>"
                descriptions.append(
                    f'<div class="answer"><b>{escape(row["prompt"])}</b>'
                    f'<p>{escape(status)} {escape(", ".join(flags))}</p>{raw}</div>'
                )
                evidence.append(
                    {
                        **row,
                        "tokens": counts[image],
                        "review_flags": flags,
                        "interpretation": status,
                    }
                )
            figures.append(
                f'<section><img src="{escape(image)}" alt="{escape(title)}">'
                f'<h3>{escape(title)}</h3><p>{counts[image]} visual tokens</p>{"".join(descriptions)}</section>'
            )
        if "padded" in views:
            if (
                len(
                    {
                        counts[views[k][0]["image"]]
                        for k in ("padded", "flat", "context", "surround")
                    }
                )
                != 1
            ):
                raise ValueError("Context controls differ in token count")
        cards.append(
            f"<article><h2>Case {case + 1} · {escape(source_id)}</h2><p>{note}</p>"
            f'<div class="grid">{"".join(figures)}</div></article>'
        )
    replay = read_clicks(out)
    page = (
        """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Region caption recheck</title><style>
body{font:15px/1.5 system-ui,sans-serif;color:#20303e;background:#f2f5f7;margin:0}
main{max-width:1220px;margin:auto;padding:18px}article{background:white;border:1px solid #cfd9e1;border-radius:12px;padding:15px;margin:18px 0}
h1,h2,h3,p{margin:0 0 8px}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}
@media(max-width:740px){.grid{grid-template-columns:1fr}}
section{min-width:0;border:1px solid #dce4eb;border-radius:8px;padding:12px}
img{width:100%;height:190px;object-fit:contain;background:#e3e8ed}
blockquote{white-space:pre-wrap;overflow-wrap:anywhere;margin:6px 0 12px;border-left:3px solid #48718e;padding:8px;background:#f3f6f8;max-height:220px;overflow:auto}
.answer p{font-size:12px;color:#725300}a,summary{color:#175b86}summary{cursor:pointer}.answer{margin-top:14px}</style>
<main><h1>What did the click select?</h1>
<p>Local Qwen2.5-VL-7B received anonymous pixels and a generic question. Compare the gray margin, mean exterior color and actual surroundings at equal token count. The final control removes the selected pixels while retaining the silhouette. A nearby object may dominate an unmasked crop.</p>
<p>Warnings are heuristic. Open a flagged answer to see the exact output. The full-frame background mask is unreliable even when the caption is fluent.</p>
<p><a href="results.json">Raw results</a> · <a href="evidence.json">Review evidence</a> · <a href="input-audit.json">Input audit</a></p>"""
        + replay
        + "".join(cards)
        + "</main></html>"
    )
    (out / "evidence.json").write_text(
        json.dumps(
            {"schema": "scene_region_recheck_review.v1", "results": evidence},
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    )
    (out / "index.html").write_text(page)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.source, args.out)
