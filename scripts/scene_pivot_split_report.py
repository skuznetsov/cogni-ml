#!/usr/bin/env python3
"""Compare the frozen center-matched baseline with support and context splits."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

from scene_pivot_comparison import (
    ARMS,
    BRANCHES,
    MODELS,
    VIEWS,
    fmt,
    load_scores,
    sign_change,
    table,
)

CONDITIONS = ("baseline", "support", "context")
STAGES = ("immediate", "final")


def make_rows(conditions):
    """Keep each transfer direction as a separate row across all conditions."""
    rows = []
    for model in MODELS:
        sites, baseline = conditions["baseline"][model]
        for condition in CONDITIONS[1:]:
            other_sites, other = conditions[condition][model]
            if other_sites != sites or other.keys() != baseline.keys():
                raise ValueError(f"{model}/{condition}: mismatched sites or views")
        for arm in ARMS:
            for branch in BRANCHES:
                for pair in range(16, 24):
                    for view in VIEWS:
                        key = arm, branch, pair, view
                        row = dict(
                            model=model,
                            arm=arm,
                            branch=branch,
                            layer=sites[branch],
                            pair=pair,
                            view=view,
                            split="held" if pair >= 20 else "selection",
                        )
                        for condition in CONDITIONS:
                            values = conditions[condition][model][1][key]
                            for stage, (before, after) in zip(
                                STAGES, (values[:2], values[2:])
                            ):
                                prefix = f"{condition}_{stage}"
                                shift = after - before
                                row[f"{prefix}_before"] = before
                                row[f"{prefix}_after"] = after
                                row[f"{prefix}_shift"] = shift
                                row[f"{prefix}_aligned"] = shift * (
                                    -1 if view == "near" else 1
                                )
                                row[f"{prefix}_flip"] = int(sign_change(before, after))
                        for stage in STAGES:
                            for a, b in (
                                ("baseline", "support"),
                                ("baseline", "context"),
                                ("support", "context"),
                            ):
                                row[f"{stage}_{a}_{b}_after_sign_diff"] = int(
                                    sign_change(
                                        row[f"{a}_{stage}_after"],
                                        row[f"{b}_{stage}_after"],
                                    )
                                )
                        rows.append(row)
    return rows


def attach_control(rows, root):
    """Only the attached Qwen A21 arm has an unsplit run at the common dose."""
    control = json.loads((root / "dose/scores.json").read_text())
    norms = {}
    for k in MODELS:
        targets = json.loads((root / (k + "-targets.json")).read_text())["targets"]
        for condition in ("support", "context"):
            saved = json.loads(
                (root / condition / k / "patch/verified.json").read_text()
            )
            if targets != saved["targets"]:
                raise ValueError("Mismatched split doses")
        norms[k] = targets
    if control["targets"] != norms["qwen"]["attn"]:
        raise ValueError("Mismatched control dose")
    for row in rows:
        i, side = row["pair"], VIEWS.index(row["view"])
        row["target_l2"] = norms[row["model"]][row["branch"]][str(i)]
        for stage, key in zip(STAGES, ("post", "final_gaps")):
            field = f"unsplit_matched_{stage}"
            row[field + "_after"] = row[field + "_aligned"] = None
            if (row["model"], row["arm"], row["branch"]) == ("qwen", "real", "attn"):
                if (
                    abs(row["baseline_immediate_before"] - control["pre"][i - 16][side])
                    > 1e-10
                ):
                    raise ValueError("Unmatched original score")
                value = control[key][i - 16][side]
                if not math.isfinite(value):
                    raise ValueError("Invalid dose control")
                row[field + "_after"] = value
                row[field + "_aligned"] = (value - row[f"baseline_{stage}_before"]) * (
                    -1 if side == 0 else 1
                )


def lead_plot(rows):
    """Show only equal-dose conditions on a shared scale for both arms."""
    groups = [
        [
            r
            for r in rows
            if (r["model"], r["branch"], r["arm"]) == ("qwen", "attn", arm)
        ]
        for arm in ARMS
    ]
    series = ("unsplit_matched", "support", "context")
    bound = max(
        abs(r[f"{condition}_immediate_aligned"])
        for group in groups
        for r in group
        for condition in series
        if r.get(f"{condition}_immediate_aligned") is not None
    )
    limit = max(1, math.ceil(bound * 100)) / 100
    colors = {"unsplit_matched": "#65788c", "support": "#00786d", "context": "#b45b18"}
    svg = [
        '<svg viewBox="0 0 1000 475" role="img" '
        'aria-label="Qwen attention 21 immediate aligned shifts for both arms">'
    ]
    for group, center, title in zip(
        groups, (354, 804), ("Attached pivot", "Detached stand")
    ):
        svg.append(f'<text x="{center}" y="23" font-weight="700">{title}</text>')
        for tick in (-1, 0, 1):
            x = center + 177 * tick
            color = "#66818e" if tick == 0 else "#dce5e9"
            svg.append(
                f'<path d="M{x},49 V453" stroke="{color}"/>'
                f'<text x="{x}" y="42">{limit * tick:+.2f}</text>'
            )
        for j, r in enumerate(group):
            y = 66 + 24 * j + (10 if j >= 8 else 0)
            if center == 354:
                svg.append(
                    f'<text x="67" y="{y + 4}">{r["pair"]:03} {r["view"]}</text>'
                )
            visible = [c for c in series if r.get(f"{c}_immediate_aligned") is not None]
            values = [r[f"{c}_immediate_aligned"] for c in visible]
            xs = [center + 177 * v / limit for v in values]
            svg.append(f'<path d="M{min(xs)},{y} H{max(xs)}" stroke="#9eabb3"/>')
            for offset, (c, x, value) in enumerate(zip(visible, xs, values)):
                cy = y + 5 * (offset - (len(visible) - 1) / 2)
                svg.append(
                    f"<g><title>{r['pair']:03} {r['view']} {c} {fmt(value)}</title>"
                    f'<circle cx="{x}" cy="{cy}" r="3.6" fill="{colors[c]}"/></g>'
                )
    svg.append('<path d="M8,253 H992" stroke="#8da4af" stroke-dasharray="4 4"/></svg>')
    legend = " · ".join(
        f'<span style="color:{colors[c]}">● {label}</span>'
        for c, label in zip(
            series,
            (
                "Unsplit at matched strength (attached only)",
                "Support only",
                "Context only",
            ),
        )
    )
    return f'<p>{legend}</p><div class="scroll">{"".join(svg)}</div>'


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
                for condition in CONDITIONS:
                    metrics = []
                    for stage in STAGES:
                        prefix = f"{condition}_{stage}"
                        values = [r[f"{prefix}_aligned"] for r in group]
                        metrics.extend(
                            (
                                f"{fmt(mean(values))} ({sum(v > 0 for v in values)}/16)",
                                sum(r[f"{prefix}_flip"] for r in group),
                            )
                        )
                    summary.append(
                        (
                            model,
                            f"{branch} {group[0]['layer']}",
                            arm,
                            condition,
                            *metrics,
                        )
                    )
    held = []
    for arm in ARMS:
        group = [
            r
            for r in rows
            if (r["model"], r["branch"], r["arm"], r["split"])
            == ("qwen", "attn", arm, "held")
        ]
        for condition in CONDITIONS:
            held.append(
                (
                    arm,
                    condition,
                    sum(r[f"{condition}_immediate_aligned"] > 0 for r in group),
                    sum(r[f"{condition}_final_aligned"] > 0 for r in group),
                    sum(r[f"{condition}_immediate_flip"] for r in group),
                    sum(r[f"{condition}_final_flip"] for r in group),
                )
            )
    control = [
        r for r in rows if r.get("unsplit_matched_immediate_aligned") is not None
    ]
    dose = ""
    if control:
        details = []
        for key, label in (
            ("baseline", "Unsplit · original strength"),
            ("unsplit_matched", "Unsplit · matched strength"),
            ("support", "Support only · matched strength"),
            ("context", "Context only · matched strength"),
        ):
            measures = []
            for stage in STAGES:
                values = [r[f"{key}_{stage}_aligned"] for r in control]
                measures.extend((f"{sum(x > 0 for x in values)}/16", fmt(mean(values))))
            details.append((label, *measures))
        dose = "<h2>Attached pivot · strength control</h2>" + table(
            (
                "Condition",
                "Immediate aligned",
                "Mean shift",
                "Final aligned",
                "Mean shift",
            ),
            details,
        )
    return (
        """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Scene lever spatial split</title>
<style>
body{font:15px/1.5 system-ui,sans-serif;color:#18242e;background:#f6f8fa;margin:0}
main{max-width:1100px;margin:auto;padding:24px}h1,h2{line-height:1.2}h2{margin-top:30px}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;background:white;font-variant-numeric:tabular-nums}
th,td{padding:7px 9px;border-bottom:1px solid #d8e0e6;text-align:right;white-space:nowrap}
th{background:#e4edf3}td:first-child,th:first-child{text-align:left}
svg{display:block;width:100%;min-width:800px;background:white;text-anchor:middle;font-size:13px;fill:#24384a}
p{max-width:90ch}.note{background:#e4edf3;padding:12px 16px;border-radius:8px}
</style><main><h1>Scene lever spatial split</h1>
<p>Qwen Image 2.1 and Ideogram 4.6 Dev · pairs 016–023 · seed 31415 · σ = 0.35.
Each pair supplies two dependent transfer directions.</p>
<p class="note">The v59 baseline matches the center and uses the original swap size.
Support and context match the center and retain complementary spatial input differences.
Their branch edits use the common minimum L2 size across conditions per pair and site
within each model. Baseline comparisons also reflect the change in edit size.</p>
<h2>Qwen attention 21 · immediate shifts</h2>
<p>Positive values follow the moving stand. The near direction is sign reversed
so both directions share the same axis. In the detached arm this follows the decoy.
Pairs below the dashed line, 020–023, were held out of selection and have been evaluated previously.</p>
"""
        + lead_plot(rows)
        + dose
        + """
<h2>Held pairs · Qwen attention 21</h2>
<p>Counts out of eight directions per arm. A flip is a strict crossing of zero
from the unpatched score to the patched score.</p>
"""
        + table(
            (
                "Arm",
                "Condition",
                "Immediate aligned",
                "Final aligned",
                "Immediate flips",
                "Final flips",
            ),
            held,
        )
        + """
<h2>All frozen sites</h2>
<p>Shifts are means of direction-aligned scores, with counts above zero in parentheses.
Each count is out of 16. Final scores come from the native output. A zero score
does not count as a flip. Layer indices are zero-based.</p>
"""
        + table(
            (
                "Model",
                "Site",
                "Arm",
                "Condition",
                "Immediate shift",
                "Immediate flips",
                "Final shift",
                "Final flips",
            ),
            summary,
        )
        + """
<p>Per-direction scores, shifts, flips and cross-condition patched-score sign differences
are in <a href="comparison.csv">comparison.csv</a>. These latent scores do not measure rendered motion.</p>
</main></html>"""
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="v59 matched-center directory")
    parser.add_argument(
        "new", type=Path, help="v60 directory containing support and context"
    )
    args = parser.parse_args()
    conditions = {
        "baseline": load_scores(args.baseline),
        **{c: load_scores(args.new / c) for c in CONDITIONS[1:]},
    }
    rows = make_rows(conditions)
    attach_control(rows, args.new)
    report = render(rows)
    with (args.new / "comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.new / "comparison.html").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
