"""Compare matched HyNomas B-core residual directions without fitting.

Input: drive/step-{1,2}.npz and calibrate/step-{1,2}.npz, each
states[layer, phase, layout*3+link, command, row, col, channel].
Layers 22..31, phases pre-attn/post-attn/post-ffn, links contact/rigid/chain,
commands 0/+64/-32/-80. The saved 4x2 cells are B core rows 6:10,
columns 10:12. Every vector concatenates those cells and channels in order.

Vectors are command minus matched neutral. FFN update is the difference of
post-FFN and post-attention residual deltas. Calibration uses the same layout,
link, layer, phase and command, with B moved directly. Projection is the
signed length along the unit calibration vector; cosine is undefined for
near-zero vectors. Contrasts subtract matched contact vectors before comparison.
Counts describe matched observations, not independent statistical replicates.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

LINKS = ("contact", "rigid", "chain")
COMMANDS = (0, 64, -32, -80)
PHASES = ("pre_attn", "post_attn", "post_ffn", "ffn_update", "attn_update")
SHAPE = (10, 3, 12, 4, 4, 2, 2048)
EPS = 1e-8


def norm(v):
    return float(np.linalg.norm(v))


def cosine(a, b):
    na, nb = norm(a), norm(b)
    return float(a @ b / (na * nb)) if min(na, nb) > EPS else None


def projection(a, b):
    nb = norm(b)
    return float(a @ b / nb) if nb > EPS else None


def advantage(v, right, left):
    """Signed preference for the left calibration, not a physical angle."""
    a, b = cosine(v, left), cosine(v, right)
    return None if a is None or b is None else a - b


def matched(scores):
    """Average across blocks within a layout. Exclude no missing comparisons."""
    if scores.shape != (4, 10, 3, 3):
        raise ValueError("Expected layout, layer, link and action")
    means = scores.mean(axis=1)
    extra = means[:, 1:, 1:] - means[:, :1, 1:]
    return extra[:, 0, 0], extra[:, 1, 1] - extra[:, 1, 0]


def report_window(cases):
    # Keep NaN for any layout without a complete ten-block comparison.
    for step in (1, 2):
        for phase in PHASES:
            scores = np.full((4, 10, 3, 3), np.nan)
            positive = np.full_like(scores[:, :, :, 0], np.nan)
            for r in cases:
                if r["step"] != step or r["phase"] != phase:
                    continue
                pos = (r["layout"], r["layer"] - 22, LINKS.index(r["link"]))
                scores[(*pos, COMMANDS.index(r["command"]) - 1)] = r["left_advantage"]
                positive[pos] = r["left80_control"]
            valid = positive.mean(axis=1)
            print(
                step,
                phase,
                "B-only -80 prefers left32 to right64",
                int((valid > 0).sum()),
                "of",
                int(np.isfinite(valid).sum()),
                "valid of 12",
            )
            for name, values in zip(
                ("rigid short vs contact", "chain span vs contact"), matched(scores)
            ):
                print(step, phase, name, "by layout", values.round(5))


def load_states(path):
    with np.load(path, allow_pickle=False) as data:
        states = data["states"]
    if states.shape != SHAPE or states.dtype != np.float32:
        raise ValueError(f"Unexpected states shape or dtype: {path}")
    if not np.isfinite(states).all():
        raise ValueError(f"Nonfinite states: {path}")
    return states


def deltas(states, layer, phase, case):
    """Return command vectors in float64, including a zero neutral."""
    if phase in (3, 4):
        end = 2 if phase == 3 else 1
        return deltas(states, layer, end, case) - deltas(states, layer, end - 1, case)
    x = states[layer, phase, case].astype(np.float64).reshape(4, -1)
    return x - x[0]


def analyze(drive, calibration, step):
    cases, pairs, contrasts = [], [], []
    for layer in range(10):
        for phase, phase_name in enumerate(PHASES):
            for layout in range(4):
                base = dict(
                    step=step, layer=layer + 22, phase=phase_name, layout=layout
                )
                ds = [deltas(drive, layer, phase, layout * 3 + k) for k in range(3)]
                cs = [
                    deltas(calibration, layer, phase, layout * 3 + k) for k in range(3)
                ]
                for k, link in enumerate(LINKS):
                    for j in range(1, 4):
                        v = ds[k][j]
                        cases.append(
                            dict(
                                **base,
                                link=link,
                                command=COMMANDS[j],
                                norm=norm(v),
                                left_advantage=advantage(v, cs[k][1], cs[k][2]),
                                left80_control=advantage(cs[k][3], cs[k][1], cs[k][2]),
                                right_left_cosine=cosine(cs[k][1], cs[k][2]),
                                **{
                                    f"cal_norm_{COMMANDS[t]}": norm(cs[k][t])
                                    for t in range(1, 4)
                                },
                                **{
                                    f"cos_cal_{COMMANDS[t]}": cosine(v, cs[k][t])
                                    for t in range(1, 4)
                                },
                                **{
                                    f"proj_cal_{COMMANDS[t]}": projection(v, cs[k][t])
                                    for t in range(1, 4)
                                },
                            )
                        )
                    for a, b in ((1, 2), (1, 3), (2, 3)):
                        pairs.append(
                            dict(
                                **base,
                                kind="commands",
                                link_a=link,
                                link_b=link,
                                command_a=COMMANDS[a],
                                command_b=COMMANDS[b],
                                cosine=cosine(ds[k][a], ds[k][b]),
                            )
                        )
                for a, b in ((0, 1), (0, 2), (1, 2)):
                    for j in range(1, 4):
                        pairs.append(
                            dict(
                                **base,
                                kind="links",
                                link_a=LINKS[a],
                                link_b=LINKS[b],
                                command_a=COMMANDS[j],
                                command_b=COMMANDS[j],
                                cosine=cosine(ds[a][j], ds[b][j]),
                            )
                        )
                rigid_short = ds[1][2] - ds[0][2]
                chain_span = ds[2][3] - ds[2][2]
                contact_span = ds[0][3] - ds[0][2]
                excess = chain_span - contact_span
                for name, v in (
                    ("rigid_minus_contact_short", rigid_short),
                    ("chain_minus_contact_long_short", excess),
                ):
                    contrasts.append(
                        dict(
                            **base,
                            contrast=name,
                            norm=norm(v),
                            cos_left32=cosine(v, cs[0][2]),
                            cos_left80=cosine(v, cs[0][3]),
                            proj_left32=projection(v, cs[0][2]),
                            proj_left80=projection(v, cs[0][3]),
                        )
                    )
    return cases, pairs, contrasts


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def layout_means(rows, metric):
    """Preserve the four matched groups and require the whole layer window."""
    values = np.full((4, 10), np.nan)
    seen = set()
    for row in rows:
        index = (row["layout"], row["layer"] - 22)
        if index in seen or not (0 <= index[0] < 4 and 0 <= index[1] < 10):
            raise ValueError("Unexpected or duplicate layout/layer pair")
        seen.add(index)
        values[index] = row[metric]
    if len(seen) != 40:
        raise ValueError("Incomplete layer window")
    return values.mean(axis=1)


def summarize(rows, group_keys, metrics):
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in group_keys)
        groups.setdefault(key, []).append(row)
    for key, group in groups.items():
        stats = []
        for metric in metrics:
            values = layout_means(group, metric)
            median = f"{np.median(values):.5g}" if np.isfinite(values).all() else "NA"
            stats.append(f"{metric}={median} (n={np.isfinite(values).sum()}/4)")
        print(*key, *stats, sep=" | ")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    results = [[], [], []]
    for step in (1, 2):
        drive = load_states(args.root / "drive" / f"step-{step}.npz")
        calibration = load_states(args.root / "calibrate" / f"step-{step}.npz")
        if not np.array_equal(drive[:, :, :, 0], calibration[:, :, :, 0]):
            raise ValueError(f"Drive and calibration neutrals differ at step {step}")
        for dest, rows in zip(results, analyze(drive, calibration, step)):
            dest.extend(rows)
    for name, rows in zip(("cases", "pairs", "contrasts"), results):
        write_csv(args.root / f"direction-{name}.csv", rows)
    report_window(results[0])
    print("Case medians of four layout means:")
    summarize(
        results[0],
        ("step", "phase", "link", "command"),
        (
            "norm",
            "cos_cal_64",
            "cos_cal_-32",
            "cos_cal_-80",
            "left_advantage",
            "left80_control",
            "right_left_cosine",
        ),
    )
    print("Paired cosine medians of four layout means:")
    summarize(
        results[1],
        ("step", "phase", "kind", "link_a", "link_b", "command_a", "command_b"),
        ("cosine",),
    )
    print("Contact adjusted contrast medians of four layout means:")
    summarize(
        results[2],
        ("step", "phase", "contrast"),
        ("norm", "cos_left32", "cos_left80", "proj_left32", "proj_left80"),
    )


if __name__ == "__main__":
    main()
