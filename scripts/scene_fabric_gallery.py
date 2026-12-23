"""Present calibrated directions, decoded controls and interventions side by side."""

import argparse
import html
from pathlib import Path
from scene_fabric_probe import FACTORS, read

RUNS = (
    ("qwen", "Qwen Image 2.1", "Frozen head"),
    ("noninitial/qwen", "Qwen Image 2.1", "Exploratory · skip block 0"),
    ("ideo", "Ideogram 4.6 Dev", "Frozen head"),
    ("stability/ideo", "Ideogram 4.6 Dev", "Cross-layout consistency"),
)


def feature_rows(folder):
    selection = read(folder / "selection.json")["sites"]
    effects = read(folder / "effects.json")
    decoded = read(folder / "decoded.json")
    lines = []
    for attr in FACTORS:
        site = selection[attr]
        s = effects[attr]["summary"]
        label = (("red", "blue") if attr == "color" else ("dots", "stripes"))[int(s["photo"] > 0)]
        label = f'{label} ({s["photo"]:+.3f})'
        branch = {"attn": "Attention", "ffn": "FFN"}[site["branch"]]
        lines.append(
            f"""<tr><th>{attr.title()}</th><td>{branch} {int(site["layer"])}</td>
            <td>{int(s["correct"])}/4</td><td>{label}</td>
            <td>{s["mean_target"]:+.3%}</td><td>{s["mean_shuffle"]:+.3%}</td>
            <td>{s["mean_abs_cross"]:.3%}</td><td>{int(s["above_shuffle"])}/4</td>
            <td>{decoded[attr]["swap"]["target"]:+.3%}</td></tr>"""
        )
    return "".join(lines)


def build(root):
    def images(directory, names):
        cards = []
        for stem, caption in names:
            path = f"{directory}/{stem}.png"
            if not (root / path).is_file():
                raise FileNotFoundError(path)
            cards.append(
                f'<figure><a href="{path}"><img src="{path}" alt="{html.escape(caption)}"></a>'
                f"<figcaption>{html.escape(caption)}</figcaption></figure>"
            )
        return '<div class="strip">' + "".join(cards) + "</div>"

    layouts = images(
        "stimuli",
        [
            ("photo", "Generated source"),
            ("l2-c0-p0", "Red · dots"),
            ("l2-c0-p1", "Red · stripes"),
            ("l2-c1-p0", "Blue · dots"),
            ("l2-c1-p1", "Blue · stripes"),
        ],
    )
    blocks = []
    for directory, name, criterion in RUNS:
        folder = root / directory
        if directory == "stability/ideo" and not (folder / "effects.json").exists():
            if (folder / "selection.json").exists():

                def indices(f):
                    return [s["index"] for s in read(f / "selection.json")["sites"].values()]

                if indices(folder) != indices(root / "ideo"):
                    raise ValueError("Missing distinct stability run")
            continue
        links = []
        for item, title in [
            ("selection.json", "Site selection"),
            ("geometry.json", "Readouts"),
            ("directions.npz", "Calibrated axes"),
            ("effects.json", "All swaps"),
            ("decoded.json", "RGB checks"),
            ("patch/checks.json", "Patch audit"),
        ]:
            if not (folder / item).is_file():
                raise FileNotFoundError(folder / item)
            links.append(f'<a href="{directory}/{item}">{title}</a>')
        base = directory + "/decoded"
        swaps = images(
            base,
            [
                ("l2-c0-p0", "Baseline"),
                ("color-swap-l2-c0-p0", "Color swap"),
                ("color-shuffled-l2-c0-p0", "Color shuffle"),
                ("print-swap-l2-c0-p0", "Print swap"),
                ("print-shuffled-l2-c0-p0", "Print shuffle"),
            ],
        )
        original = images(
            base,
            [
                ("photo", "Baseline"),
                ("color-mean-photo", "Add color axis"),
                ("color-random-photo", "Color shuffle"),
                ("print-mean-photo", "Add print axis"),
                ("print-random-photo", "Print shuffle"),
            ],
        )
        blocks.append(
            f"""<section><small>{criterion}</small><h2>{name}</h2>
        <div class="table"><table><thead><tr><th>Factor</th><th>Site</th><th>Test</th><th>Source readout</th>
        <th>Latent shift</th><th>Shuffle</th><th>|Other|</th><th>Wins</th><th>RGB¹</th></tr></thead>
        <tbody>{feature_rows(folder)}</tbody></table></div>
        <h3>Held-out red dots · matched donor</h3>{swaps}
        <h3>Generated dress · mean direction added to 48 cells</h3>{original}
        <nav>{"".join(links)}</nav></section>"""
        )
    result = root / "features.html"
    result.write_text(
        HEADER + layouts + GUIDE + "".join(blocks) + "</main></body></html>", encoding="utf-8"
    )
    return result


HEADER = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Fabric signals</title>
<style>
*{box-sizing:border-box}body{font:15px/1.5 system-ui;color:#222d3b;background:#f2f5f7;margin:0}
main{max-width:1200px;margin:auto;padding:28px}h1,h2,h3,figure{margin:0}h1{font-size:36px;letter-spacing:-.04em}
h2{font-size:24px;margin:0 0 14px}h3{font-size:15px;margin:20px 0 8px}
p{max-width:95ch}small{letter-spacing:.1em;font-weight:650;text-transform:uppercase;color:#24597d}
a{color:#155b83}nav{display:flex;gap:12px;flex-wrap:wrap;font-size:13px;margin-top:14px}
section{background:white;border:1px solid #dce2e8;border-radius:15px;margin:22px 0;padding:20px}
.strip{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:9px}
img{display:block;width:100%;aspect-ratio:1;border-radius:6px}figcaption{color:#465869;font-size:13px;margin-top:4px}
.table{overflow:auto}table{width:100%;border-collapse:collapse;text-align:left;font-size:14px;white-space:nowrap;font-variant-numeric:tabular-nums}
th,td{padding:8px;border-bottom:1px solid #dce2e8}thead{background:#eef4f8}
@media(max-width:760px){main{padding:13px}section{padding:12px}.strip{grid-template-columns:repeat(2,minmax(0,1fr))}.strip figure:first-child{grid-column:1/-1}}
</style></head><body><main><small>Scene Lab · 512 × 512 · single forward pass</small>
<h1>Color and print inside two denoisers</h1>
<p><a href="clicks.html">Inspect the 11 clicks and blind captions</a> · Open any image at full size.</p>"""

GUIDE = """<p>Two layouts calibrate the directions. Four variants of a third layout test them on the same silhouette.
The generated source is a separate transfer check. Readout centers are −0.5 for red or dots and +0.5 for blue or stripes.
Values near zero are ambiguous. Layers start at zero.</p>
<p>Latent shift measures the mean signed fraction of the donor difference along the target axis in 48 cells.
Shuffle permutes channels at matched strength. |Other| measures leakage into the other axis. Wins count swaps
that beat the shuffle. ¹RGB uses only the red-dot recipient and decoded donor images.
These are projections, not percentages of fabric changed. The lower row uses a pooled vector without the donor's spatial layout.</p>"""

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(build(parser.parse_args().root))
