"""Audit temporal and layer-wise differences in a paired HyNomas film."""

import argparse
import json
from pathlib import Path

import numpy as np

from hy_box_film import (
    ARMS,
    CUT,
    GRID,
    SHAPE,
    digest,
    interventions,
    read_text,
    schedule,
)


def similarity(x, y):
    a, b = x.astype(np.float64).ravel(), y.astype(np.float64).ravel()
    aa, ab, bb = a @ a, a @ b, b @ b
    if bb <= 0:
        raise ValueError("No reference contrast")
    return dict(
        rms=float(np.sqrt(aa / a.size)),
        cosine=float(ab / np.sqrt(aa * bb)) if aa else None,
        projection=float(ab / bb),
        relative_error=float(np.linalg.norm(a - b) / np.sqrt(bb)),
    )


def temporal_share(x):
    # A changing component also includes flicker, occlusion and camera motion.
    power = np.mean(x.astype(np.float64) ** 2)
    if not power:
        return None
    return float(
        np.mean((x.astype(np.float64) - x.mean(0, dtype=np.float64)) ** 2) / power
    )


def temporal_alignment(clean, final):
    """Compare the prompt contrast in successive latent slots, without static offsets."""
    target = np.diff(final.astype(np.float64), axis=0)
    if not np.any(target):
        return None
    return similarity(np.diff(clean.astype(np.float64), axis=0), target)["cosine"]


def spatial_alignment(hidden_rms, final_rms):
    """Compare spatial energy patterns without rewarding uniform slot-wide changes."""

    def center(x):
        return x - x.mean(axis=(-2, -1), keepdims=True, dtype=np.float64)

    x, y = center(hidden_rms), center(final_rms)
    denom = np.linalg.norm(x) * np.linalg.norm(y)
    return float(np.sum(x * y) / denom) if denom else None


def array(root, name, shape):
    value = np.load(root / (name + ".npy"), allow_pickle=False)
    if (
        value.dtype != np.float32
        or value.shape != shape
        or not np.isfinite(value).all()
    ):
        raise ValueError(f"Bad trace {name}")
    return value


def read_step(root, step, record, keys=ARMS):
    out = []
    for key in keys:
        value = array(root, f"{key}.step{step}", SHAPE)
        if digest(value.tobytes()) != record["steps"][step - 1]["hashes"][key]:
            raise ValueError("Stale Euler sample")
        out.append(value)
    return out


def cut_effects(root, step, record, base, target):
    rows = []
    for cut, arms in sorted(interventions(record.get("sweep", False)).items()):
        for name, donor in arms:
            (value,) = read_step(root, step, record, [name])
            if (
                cut == -1
                and not np.array_equal(value, base)
                or cut == 53
                and step == 1
                and not np.array_equal(value, target)
            ):
                raise ValueError("Invalid endpoint control")
            source, goal = (base, target) if donor else (target, base)
            gap, shift = goal - source, value - source

            def center(v):
                return v - v.mean(0, dtype=np.float64)

            rows.append(
                dict(
                    cut=cut,
                    arm=name,
                    donor=ARMS[donor],
                    full=similarity(shift, gap),
                    dynamic=similarity(center(shift), center(gap))
                    if temporal_share(gap)
                    else None,
                )
            )
    return rows


def analyze(root):
    record = json.loads((root / "film.json").read_text())
    rows, token = read_text(root)
    sigmas = schedule()
    if (
        record["sigmas"] != sigmas.tolist()
        or record["token"] != token
        or record["grid"] != list(GRID)
        or len(record["steps"]) != 4
        or record["length"] != rows.shape[1]
        or record["cut"] != CUT
    ):
        raise ValueError("Unexpected film metadata")
    left, right, hybrid = read_step(root, 4, record)
    final = right - left
    final_rms = np.sqrt(np.mean(final.astype(np.float64) ** 2, axis=-1))
    report = dict(
        seed=record["seed"],
        steps=[],
        final_temporal_share=temporal_share(final),
        splice=similarity(hybrid - left, final),
    )
    previous = np.zeros_like(final)
    for step in range(1, 5):
        base, target, hybrid_step = read_step(root, step, record)
        difference = target - base
        clean = array(root, f"right.clean{step}", SHAPE) - array(
            root, f"left.clean{step}", SHAPE
        )
        lens = array(root, f"head_delta.{step}", (54, 2, *SHAPE))
        maps = array(root, f"image_mse.{step}", (54, 2, 2, *GRID))
        text = array(root, f"text_mse.{step}", (55, rows.shape[1]))
        if (maps < 0).any() or (text < 0).any():
            raise ValueError("Negative MSE")
        true_velocity = lens[-1, -1]
        np.testing.assert_allclose(
            clean, previous - sigmas[step - 1] * true_velocity, rtol=0, atol=2e-6
        )
        image_rms = np.sqrt(maps.mean(axis=(-3, -2, -1), dtype=np.float64))
        layers = []
        for layer in range(54):
            for op, name in enumerate(("attention", "ffn")):
                layers.append(
                    dict(
                        block=layer,
                        stream=name,
                        residual_rms=float(image_rms[layer, op, 0]),
                        update_rms=float(image_rms[layer, op, 1]),
                        spatial_alignment=spatial_alignment(
                            np.sqrt(maps[layer, op, 0]), final_rms
                        ),
                        velocity=similarity(lens[layer, op], true_velocity),
                    )
                )
        report["steps"].append(
            dict(
                step=step,
                latent=similarity(difference, final),
                cuts=cut_effects(root, step, record, base, target),
                splice=similarity(hybrid_step - base, difference),
                clean=similarity(clean, final),
                clean_slot_difference_cosine=temporal_alignment(clean, final),
                temporal_share=temporal_share(difference),
                text_rows_changed=int((text[0] > 0).sum()),
                activated_per_slot=(maps[0, 0, 0] > 0).sum((-2, -1)).tolist(),
                layers=layers,
            )
        )
        previous = difference
    return report


def plot(report, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    for ax, step in zip(axes.flat, report["steps"], strict=True):
        ax.axvspan(21, 30, color="#e5ecf5", lw=0)
        for op, color in (("attention", "#00766a"), ("ffn", "#bf5825")):
            y = [v["velocity"]["cosine"] for v in step["layers"] if v["stream"] == op]
            ax.plot(
                range(54),
                y,
                label=f"velocity after {op.upper() if op == 'ffn' else op}",
                color=color,
                lw=1.7,
            )
        ax.plot(
            range(54),
            [v["spatial_alignment"] for v in step["layers"] if v["stream"] == "ffn"],
            color="#5c56a6",
            lw=1.6,
            ls="--",
            label="spatial pattern after FFN",
        )
        ax.set(
            ylim=(-1.02, 1.05),
            xlim=(0, 53),
            xticks=(0, 10, 22, 31, 40, 53),
            title=f"Euler step {step['step']}",
            xlabel="Block (zero-based)",
            ylabel="Cosine similarity",
        )
        ax.grid(axis="y", alpha=0.3)
    axes[0, 0].legend(frameon=False, loc="lower left", fontsize=9)
    fig.suptitle(
        f"HyNomas   /   right minus left   /   seed {report['seed']}\n"
        "Solid lines compare with this step’s velocity. Dashes compare with the final latent map.",
        fontsize=14,
    )
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_cuts(report, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained", sharey=True)
    for ax, key, title in zip(
        axes, ("full", "dynamic"), ("All latents", "Time mean removed"), strict=True
    ):
        ax.axvspan(21, 30, color="#e5ecf5", lw=0)
        for i, color in ((0, "#00766a"), (3, "#bf5825")):
            data = report["steps"][i]["cuts"]
            points = [r for r in data if r["donor"] == "right" and r[key] is not None]
            ax.plot(
                [r["cut"] for r in points],
                [r[key]["projection"] for r in points],
                "o-",
                label=f"After step {i + 1}",
                color=color,
            )
            rev = next(r for r in data if r["arm"] == "reverse")
            if rev[key] is not None:
                ax.scatter(
                    CUT,
                    rev[key]["projection"],
                    marker="x",
                    s=85,
                    color=color,
                    label="Reverse at 31" if i == 0 else None,
                )
        ax.set(
            xticks=[-1, 11, 21, 31, 41, 50, 53],
            title=title,
            xlabel="Swap after block (−1 = before block 0)",
        )
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Projection onto the donor contrast")
    axes[0].legend(frameon=False)
    fig.suptitle(
        f"HyNomas   /   visual stream swap on step one   /   seed {report['seed']}\n"
        "0 = recipient baseline, 1 = donor projection. These are latent effects.",
        fontsize=13,
    )
    fig.savefig(out, dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory
    report = analyze(root)
    (root / "analysis.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    plot(report, root / "layers.png")
    if len(report["steps"][0]["cuts"]) > 1:
        plot_cuts(report, root / "cuts.png")
    for row in report["steps"]:
        print(row["step"], row["latent"], row["splice"], row["clean"])
