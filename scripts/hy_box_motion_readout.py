"""CPU exploratory reference-template readout of clean latent grids.

This is a similarity probe, not a causal intervention or a decoder. Coordinates
are source-relative pixels on the 512 x 288 image, with one sample per latent.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def window_sum(a, h, w):
    """Spatial sums for arrays shaped (time, height, width, channels)."""
    s = np.pad(
        a.cumsum(axis=1, dtype=np.float64).cumsum(axis=2),
        ((0, 0), (1, 0), (1, 0), (0, 0)),
    )
    return s[:, h:, w:] - s[:, :-h, w:] - s[:, h:, :-w] + s[:, :-h, :-w]


class Template:
    def __init__(self, reference):
        if reference.shape != (30, 9, 16, 32):
            raise ValueError("Expected reference shape (30, 9, 16, 32)")
        t = reference[-5:, 2:7, 6:10].mean(axis=0).astype(np.float64)
        t -= t.mean(axis=(0, 1), keepdims=True)
        self.t = t / max(np.linalg.norm(t), 1e-12)

    def track(self, grid):
        if grid.shape != (30, 9, 16, 32) or not np.isfinite(grid).all():
            raise ValueError("Invalid latent grid")
        a = grid.astype(np.float64)
        views = sliding_window_view(a, (5, 4), axis=(1, 2)).transpose(0, 1, 2, 4, 5, 3)
        dot = np.einsum("tyxijc,ijc->tyx", views, self.t, optimize=False)
        sums = window_sum(a, 5, 4)
        squares = window_sum(a * a, 5, 4).sum(axis=-1)
        energy = np.maximum(squares - (sums * sums).sum(axis=-1) / 20, 0)
        sim = dot / np.maximum(np.sqrt(energy), 1e-12)
        flat = sim.reshape(len(a), -1)
        iy, ix = np.unravel_index(flat.argmax(axis=1), sim.shape[1:])
        # Fit a parabola to adjacent x scores only when the peak is interior.
        frac = np.zeros(len(a))
        interior = (ix > 0) & (ix < sim.shape[2] - 1)
        t = np.flatnonzero(interior)
        left, center, right = (
            sim[t, iy[t], ix[t] - 1],
            sim[t, iy[t], ix[t]],
            sim[t, iy[t], ix[t] + 1],
        )
        denom = left - 2 * center + right
        frac[t] = np.clip(
            np.divide(
                0.5 * (left - right),
                denom,
                out=np.zeros_like(denom),
                where=denom < -1e-12,
            ),
            -0.5,
            0.5,
        )
        return (ix + frac - 6) * 32, (iy - 2) * 32, sim[np.arange(len(a)), iy, ix]


def decoded_x(path):
    rows = json.loads(path.read_text())["frames"]
    if len(rows) != 120:
        raise ValueError("Expected 120 decoded frames")
    bins = []
    for i in range(0, 120, 4):
        xs = [
            r["table_center"][0]
            for r in rows[i : i + 4]
            if r["table_center"] is not None
        ]
        bins.append(float(np.median(xs)) if len(xs) >= 3 else np.nan)
    return np.asarray(bins)


def correlation(a, b):
    if len(a) < 3 or np.std(a) < 1e-9 or np.std(b) < 1e-9:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def features(x, direction):
    """Descriptive path features in pixels and pixels per decoded frame."""
    sign = 1 if direction == "right" else -1
    signed = sign * (x - x[0])
    return dict(
        end_dx_px=float(x[-1] - x[0]),
        mean_speed_px_frame=float(np.mean(np.abs(np.diff(x))) / 4),
        end_speed_px_frame=float(abs(x[-1] - x[-2]) / 4),
        backtrack_px=float(np.max(np.maximum.accumulate(signed) - signed)),
        wrong_way_px=float(max(0, -signed.min())),
    )


def metrics(x, truth, direction):
    """Compare trajectories relative to their first sample. Speed is px/frame."""
    valid = np.isfinite(x) & np.isfinite(truth)
    if not valid[0]:
        raise ValueError("Missing initial decoded position")
    x = x - x[0]
    truth = truth - truth[0]
    adjacent = valid[1:] & valid[:-1]
    v, vt = np.diff(x) / 4, np.diff(truth) / 4
    sign = 1 if direction == "right" else -1
    signed = sign * x[valid]
    return dict(
        samples=int(valid.sum()),
        position_rmse_px=float(np.sqrt(np.mean((x[valid] - truth[valid]) ** 2))),
        position_r=correlation(x[valid], truth[valid]),
        velocity_rmse_px_frame=float(
            np.sqrt(np.mean((v[adjacent] - vt[adjacent]) ** 2))
        )
        if adjacent.any()
        else None,
        velocity_r=correlation(v[adjacent], vt[adjacent]),
        end_dx_px=float(x[-1]) if valid[-1] else None,
        end_speed_px_frame=float(abs(v[-1])) if adjacent[-1] else None,
        backtrack_px=float(np.max(np.maximum.accumulate(signed) - signed)),
        wrong_way_px=float(max(0, -signed.min())),
    )


def inspect(grid, template, truth, direction):
    x, y, score = template.track(grid)
    return dict(
        metrics=metrics(x, truth, direction),
        features=features(x, direction),
        x_px=x.tolist(),
        y_px=y.tolist(),
        similarity=score.tolist(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--baseline",
        type=Path,
        required=True,
        help="motion-first directory with reference.npy and seed*/{arm}.npy and seed*/arm/motion.json",
    )
    p.add_argument(
        "--grids", type=Path, help="optional graph-v44 root with seed*/arm/step*.npz"
    )
    p.add_argument(
        "--output",
        type=Path,
        required=True,
        help="JSONL report, replaced on each invocation",
    )
    p.add_argument(
        "--seed", type=int, action="append", help="restrict seeds; repeatable"
    )
    p.add_argument(
        "--step",
        type=int,
        action="append",
        help="restrict clean-grid steps; repeatable",
    )
    args = p.parse_args()
    template = Template(np.load(args.baseline / "reference.npy"))
    truth = {}
    pairs = {}
    with args.output.open("w") as out:

        def emit(row):
            out.write(json.dumps(row, allow_nan=False) + "\n")
            out.flush()

        for path in sorted(args.baseline.glob("seed*/*/motion.json")):
            seed, arm = path.parent.parent.name, path.parent.name
            if arm not in ("left", "right") or (
                args.seed and int(seed[4:]) not in args.seed
            ):
                continue
            track = decoded_x(path)
            truth[seed, arm] = track
            row = inspect(
                np.load(path.parent.parent / (arm + ".npy")), template, track, arm
            )
            emit(
                dict(
                    kind="final_grid_control",
                    seed=seed,
                    arm=arm,
                    decoded_x_px=[
                        float(v) if np.isfinite(v) else None for v in track - track[0]
                    ],
                    **row,
                )
            )
        if not truth:
            raise ValueError("No baseline tracks found")
        if args.grids:
            for path in sorted(args.grids.glob("seed*/*/step*.npz")):
                seed, arm = path.parent.parent.name, path.parent.name
                step = int(path.stem.removeprefix("step"))
                if (seed, arm) not in truth or (args.step and step not in args.step):
                    continue
                with np.load(path) as f:
                    grids = f["clean"]
                if grids.shape != (54, 2, 30, 9, 16, 32):
                    raise ValueError(f"Unexpected clean shape in {path}: {grids.shape}")
                if step == 8:
                    baseline = np.load(args.baseline / seed / (arm + ".npy"))
                    error = grids[-1, -1].astype(np.float64) - baseline
                    emit(
                        dict(
                            kind="terminal_lens_control",
                            seed=seed,
                            arm=arm,
                            step=step,
                            grid_rmse=float(np.sqrt(np.mean(error**2))),
                            grid_max_abs=float(np.max(np.abs(error))),
                        )
                    )
                for layer in range(54):
                    for phase, name in enumerate(("post_attention", "post_ffn")):
                        row = inspect(
                            grids[layer, phase], template, truth[seed, arm], arm
                        )
                        emit(
                            dict(
                                kind="layer",
                                seed=seed,
                                arm=arm,
                                step=step,
                                layer=layer,
                                phase=name,
                                **row,
                            )
                        )
                        key = (seed, step, layer, name)
                        x = np.asarray(row["x_px"])
                        pairs.setdefault(key, {})[arm] = x - x[0]
        for (seed, step, layer, phase), arms in sorted(pairs.items()):
            if len(arms) != 2:
                continue
            delta = arms["right"] - arms["left"]
            target = truth[seed, "right"] - truth[seed, "left"]
            target = target - target[0]
            emit(
                dict(
                    kind="paired_difference",
                    seed=seed,
                    step=step,
                    layer=layer,
                    phase=phase,
                    right_minus_left_px=delta.tolist(),
                    metrics=metrics(delta, target, "right"),
                )
            )


if __name__ == "__main__":
    main()
