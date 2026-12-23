#!/usr/bin/env python3
"""Compare two frozen scene-pivot score directories without model execution."""

import argparse
import csv
import html
import json
import math
from pathlib import Path
from statistics import mean

from scene_pivot_equal import SITES

MODELS = ("qwen", "ideo")
ARMS = ("real", "decoy")
BRANCHES = ("attn", "ffn")
VIEWS = ("near", "far")


def load_scores(root):
    result = {}
    for model in MODELS:
        folder = root / model
        profiles = json.loads((folder / "profiles.json").read_text())
        swaps = json.loads((folder / "swaps.json").read_text())
        sites = profiles["sites"]
        if sites != swaps["sites"] or sites != SITES[model]:
            raise ValueError(f"{model}: unexpected profile or swap sites")
        rows = {}
        for arm in ARMS:
            cases = profiles["arms"][arm]
            pairs = [case["pair"] for case in cases]
            if pairs != list(range(16, 24)):
                raise ValueError(
                    f"{model}/{arm}: expected pairs 016 through 023 in order"
                )
            for branch in BRANCHES:
                slot = 1 + 2 * sites[branch] + int(branch == "ffn")
                record = swaps["arms"][arm][branch]
                if len(record["gaps"]) != 8 or len(record["trajectories"]) != 8:
                    raise ValueError(f"{model}/{arm}/{branch}: mismatched pair count")
                for j, case in enumerate(cases):
                    for side, view in enumerate(VIEWS):
                        values = (
                            case["views"][side]["gaps"][slot],
                            record["trajectories"][j][side][slot],
                            case["final"][side],
                            record["gaps"][j][side],
                        )
                        if not all(math.isfinite(v) for v in values):
                            raise ValueError(
                                f"{model}/{arm}/{branch}/{case['pair']}: nonfinite score"
                            )
                        rows[arm, branch, case["pair"], view] = values
        result[model] = sites, rows
    return result


def sign_change(before, after):
    return before * after < 0


def make_rows(old, new):
    rows = []
    for model in MODELS:
        old_sites, old_rows = old[model]
        new_sites, new_rows = new[model]
        if old_sites != new_sites or old_rows.keys() != new_rows.keys():
            raise ValueError(f"{model}: sites or pair identities differ")
        for arm in ARMS:
            for branch in BRANCHES:
                keys = sorted(k for k in old_rows if k[:2] == (arm, branch))
                for key in keys:
                    a, b = old_rows[key], new_rows[key]
                    _, _, pair, view = key
                    rows.append(
                        dict(
                            model=model,
                            arm=arm,
                            branch=branch,
                            layer=old_sites[branch],
                            pair=pair,
                            view=view,
                            old_immediate_before=a[0],
                            old_immediate_after=a[1],
                            old_immediate_shift=a[1] - a[0],
                            new_immediate_before=b[0],
                            new_immediate_after=b[1],
                            new_immediate_shift=b[1] - b[0],
                            old_final_before=a[2],
                            old_final_after=a[3],
                            old_final_shift=a[3] - a[2],
                            new_final_before=b[2],
                            new_final_after=b[3],
                            new_final_shift=b[3] - b[2],
                            old_final_flip=int(sign_change(a[2], a[3])),
                            new_final_flip=int(sign_change(b[2], b[3])),
                            final_after_changed_sign=int(sign_change(a[3], b[3])),
                        )
                    )
    return rows


def directional(row, version, stage):
    # Orient near downward and far upward so positive means the expected shift.
    return row[f"{version}_{stage}_shift"] * (-1 if row["view"] == "near" else 1)


def fmt(value):
    return f"{value:+.4f}"


def table(headers, rows):
    head = "".join(f"<th>{html.escape(str(v))}</th>" for v in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in row) + "</tr>"
        for row in rows
    )
    return f"<div class='scroll'><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def paired_plot(rows):
    """Display both transfer directions separately on one common, symmetric scale."""
    groups = [
        sorted(
            (
                r
                for r in rows
                if (r["model"], r["branch"], r["arm"]) == ("qwen", "attn", arm)
            ),
            key=lambda r: (r["pair"], VIEWS.index(r["view"])),
        )
        for arm in ARMS
    ]
    bound = max(
        abs(directional(r, v, "immediate"))
        for g in groups
        for r in g
        for v in ("old", "new")
    )
    limit = max(1, math.ceil(bound * 20)) / 20
    chart = [
        '<svg viewBox="0 0 870 459" role="img" aria-label="Immediate signed shifts for attached and detached stands">'
    ]
    for group, center, title in zip(
        groups, (273, 664), ("Attached pivot", "Detached stand")
    ):
        count = sum(directional(r, "new", "immediate") > 0 for r in group)
        chart.append(
            f'<text x="{center}" y="22" font-weight="700">{title} · {count}/16 positive</text>'
        )
        for k in (-1, 0, 1):
            x = center + 174 * k
            color = "#71929b" if not k else "#e5ebee"
            chart.append(
                f'<path d="M{x},47 V443" stroke="{color}"/><text x="{x}" y="42">{limit * k:.2f}</text>'
            )
        for j, r in enumerate(group):
            y = 63 + 24 * j + (8 if j >= 8 else 0)
            if center == 273:
                chart.append(
                    f'<text x="43" y="{y + 4}">{r["pair"]:03} {r["view"]}</text>'
                )
            old, new = [directional(r, v, "immediate") for v in ("old", "new")]
            a, b = (center + 174 * value / limit for value in (old, new))
            chart.append(
                f"<g><title>Pair {r['pair']} · {r['view']} · {fmt(old)} → {fmt(new)}</title>"
                f'<path d="M{a}, {y} H{b}" stroke="#879aaa" stroke-width="2"/>'
                f'<circle cx="{a}" cy="{y}" r="5" stroke="#6e8295" stroke-width="2" fill="white"/>'
                f'<circle cx="{b}" cy="{y}" r="3.5" fill="#00786d"/></g>'
            )
    chart.append(
        '<path d="M8,247 H860" stroke="#aec2cb" stroke-dasharray="4 4"/></svg>'
    )
    return '<div class="scroll">' + "".join(chart) + "</div>"


def matched_summary(rows):
    qwen = [r for r in rows if r["model"] == "qwen" and r["branch"] == "attn"]
    active = [r for r in qwen if r["arm"] == "real"]

    def difference(pair):
        return (
            sum(
                directional(r, "new", "immediate") * (1 if r["arm"] == "real" else -1)
                for r in qwen
                if r["pair"] == pair
            )
            / 2
        )

    wins = sum(difference(i) > 0 for i in range(16, 24))
    flips = sum(
        sign_change(r["new_immediate_before"], r["new_immediate_after"]) for r in active
    )
    final = sum(r["new_final_flip"] for r in active)
    held = sum(directional(r, "new", "final") > 0 for r in active if r["pair"] >= 20)
    return (
        f"The attached pivot produces a larger mean signed shift than its detached control "
        f"in <b>{wins}/8 pairs</b> after matching the center. "
        f"On attached levers, <b>{flips}/16</b> scores cross zero immediately and "
        f"<b>{final}/16</b> at the output. Of the eight transfers on the four held-out pairs, "
        f"<b>{held}/8</b> shift in the expected direction at the output."
    )


def render(rows):
    summary = []
    for model in MODELS:
        for branch in BRANCHES:
            for arm in ARMS:
                group = [
                    r
                    for r in rows
                    if (r["model"], r["branch"], r["arm"]) == (model, branch, arm)
                ]

                def metric(version):
                    immediate = mean(
                        directional(r, version, "immediate") for r in group
                    )
                    final = mean(directional(r, version, "final") for r in group)
                    correct = sum(
                        directional(r, version, "immediate") > 0 for r in group
                    )
                    flips = sum(r[f"{version}_final_flip"] for r in group)
                    aligned = sum(directional(r, version, "final") > 0 for r in group)
                    return (
                        f"{fmt(immediate)} ({correct}/16)",
                        f"{fmt(final)} ({aligned}/16)",
                        flips,
                    )

                a, b = metric("old"), metric("new")
                summary.append(
                    (
                        model,
                        f"{branch} {group[0]['layer']}",
                        arm,
                        a[0],
                        b[0],
                        a[1],
                        b[1],
                        a[2],
                        b[2],
                    )
                )
    detail = []
    for r in rows:
        if (r["model"], r["branch"], r["arm"]) != ("qwen", "attn", "real"):
            continue
        detail.append(
            (
                r["pair"],
                r["view"],
                fmt(r["old_immediate_shift"]),
                fmt(r["new_immediate_shift"]),
                fmt(r["old_final_shift"]),
                fmt(r["new_final_shift"]),
                f"{r['old_final_flip']} / {r['new_final_flip']}",
                r["final_after_changed_sign"],
            )
        )
    layer = next(
        r["layer"] for r in rows if r["model"] == "qwen" and r["branch"] == "attn"
    )
    return (
        """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Scene lever comparison</title>
<style>
body{font:15px/1.5 system-ui,sans-serif;color:#18242e;background:#f6f8fa;margin:0}
main{max-width:1100px;margin:auto;padding:24px}h1,h2{line-height:1.2}h2{margin-top:30px}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;background:white;font-variant-numeric:tabular-nums}
th,td{padding:7px 9px;border-bottom:1px solid #d8e0e6;text-align:right;white-space:nowrap}
th{background:#e4edf3}td:first-child,th:first-child{text-align:left}
svg{display:block;width:100%;min-width:720px;background:white;text-anchor:middle;font-size:13px;fill:#24384a}
p{max-width:90ch}.note{background:#e4edf3;padding:12px 16px;border-radius:8px}
</style><main><h1>Scene lever comparison</h1>
<p>Qwen Image 2.1 and Ideogram 4.6 Dev · 512 × 512 · seed 31415 · one evaluation at σ = 0.35.
For each scene we replaced the complete center tokens with the same average of all four resting views.
The two grip signs share these tokens. Every input byte outside the center is unchanged.</p>
<p class="note">The score is a contrast between near and far rotation templates. A positive
directional shift means the near view moved toward the far template or the far view
moved toward the near template. This measures a change in the latent score. The lever has not been animated.
In the decoy scenes, the real pivot stays fixed. A shift that follows the detached stand is a possible false positive.</p>
<h2>Qwen attention 21 · immediate effect</h2>
<p>Open circles show the original center. Green dots show the shared center. Values to the right of zero follow the change in stand position. The four pairs below the dashed line were held out of layer selection.</p>
"""
        + paired_plot(rows)
        + f'<p class="note">{matched_summary(rows)}</p>'
        + """
<h2>All sites</h2>
<p>Mean signed shifts with the count above zero in parentheses. The two directions per pair are related.
Layers are numbered from zero and were selected on the original pairs 016–019 only.
Final flips count strict sign reversals from each experiment's unpatched final score.</p>
"""
        + table(
            (
                "Model",
                "Site",
                "Arm",
                "Original immediate",
                "Equalized immediate",
                "Original final",
                "Equalized final",
                "Original flips",
                "Equalized flips",
            ),
            summary,
        )
        + f"""
<h2>Qwen attention {layer} · real arm</h2>
<p>Per-view raw shifts for all eight pairs. Raw shifts should be negative for a near recipient and positive for a far recipient. Final flips show original / equalized intervention flips.
The last column marks a sign difference between the two patched final scores.</p>
"""
        + table(
            (
                "Pair",
                "View",
                "Original immediate",
                "Equalized immediate",
                "Original final",
                "Equalized final",
                "Final flips",
                "Across runs",
            ),
            detail,
        )
        + """
<p>All models, arms, sites and views are available in <a href="comparison.csv">comparison.csv</a>.
Zero scores do not count as sign changes.</p></main></html>"""
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    args = parser.parse_args()
    rows = make_rows(load_scores(args.old), load_scores(args.new))
    for model in MODELS:
        checks = json.loads((args.new / model / "centers.json").read_text())
        if (
            checks["samples"] != 64
            or not checks["restored"]
            or not checks["replay"]
            or [c["pair"] for c in checks["pairs"] if c.get("projected_sha256")]
            != list(range(16, 24))
            or checks["sites"]
            != {r["branch"]: r["layer"] for r in rows if r["model"] == model}
        ):
            raise ValueError("Missing equalized input controls")
    control = json.loads((args.new / "restore/verified.json").read_text())
    if (
        control["layer"],
        control["original"],
        control["patched"],
        control["metrics"]["correct_shift"],
    ) != (21, 32, 32, 16):
        raise ValueError("Missing original Qwen attention 21 control")
    report = render(rows)
    with (args.new / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.new / "comparison.html").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
