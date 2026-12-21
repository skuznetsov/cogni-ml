"""One-still HyNomas intervention with an isolated rigid plate and its pin."""

import argparse
from pathlib import Path
import numpy as np
import torch

from hy_box_panel import JOINTS, render
from hy_box_probe import MOVES, SEEDS, SHAPE, denoiser, digest, inputs, read_sources
from hy_pivot_encode import static_input
import hy_nomas_scene_response as scene


def sources(previous):
    rows, z = read_sources(previous)
    for i, r in enumerate(rows):
        layout, k = divmod(i, 3)
        if (
            r["image"] != digest(render(layout, JOINTS[k]))
            or r["seed"] != SEEDS[layout]
        ):
            raise ValueError("Unexpected v39 scene order")
    return rows, z


@torch.inference_mode()
def encode(previous, root):
    """Encode single-plate poses in a contact-only scene, once per layout."""
    _, z = sources(previous)
    folder = root / "poses"
    folder.mkdir()
    encoder = scene.load_encoder("mps")
    for layout in range(4):
        for side in ("a", "b"):
            vectors = []
            for dx in MOVES:
                image = render(layout, "contact", actuator=side, dx=dx)
                x = static_input(image).to("mps", dtype=torch.bfloat16)
                latent = encoder(x)
                if tuple(latent.shape) != (1, 32, 1, 16, 16):
                    raise ValueError("Unexpected encoding")
                a = latent[0, :, 0].permute(1, 2, 0).float().cpu().numpy()
                if not np.isfinite(a).all():
                    raise ValueError("Invalid pose")
                if not dx:
                    np.testing.assert_array_equal(a, z[3 * layout])
                vectors.append(a)
                print("encoded", layout, side, dx, digest(a)[:12], flush=True)
            np.save(folder / f"{side}-{layout}.npy", np.stack(vectors))


SIGMAS = (0.35, 0.175, 0.0)


def footprint(side, dx):
    """Token cells touched by the original or moved plate and fastener."""
    if side not in ("a", "b") or dx not in MOVES:
        raise ValueError("Unknown fixture pose")
    x = 96 if side == "a" else 256
    mask = np.zeros((16, 16, 1), bool)
    mask[5:11, (x + min(0, dx)) // 32 : (x + 160 + max(0, dx) + 31) // 32] = True
    return mask


def carry():
    """Release both complete sweeps, the fasteners and the link after step 1."""
    mask = np.zeros((16, 16, 1), bool)
    mask[4:11, :15] = True
    return mask


def initial_states(z, poses, side, *, history_only=False):
    if (
        poses.shape != (4, 4, *SHAPE)
        or poses.dtype != np.float32
        or not np.isfinite(poses).all()
    ):
        raise ValueError("Invalid poses")
    np.testing.assert_array_equal(poses[:, 0], z[::3])
    base = np.repeat(z[::3], 3, axis=0) if history_only else z
    # Condition-specific rules or B targets cannot enter the A branch.
    # Only the contact reference for the same appearance provides its delta.
    mask = np.stack([footprint(side, dx) for dx in MOVES])
    delta = np.where(mask, poses - poses[:, :1], 0)
    result = base[:, None] + np.repeat(delta, 3, axis=0)
    np.testing.assert_array_equal(result[:, 0], base)
    if side == "a":
        np.testing.assert_array_equal(
            result[:, :, :, 10:], np.repeat(base[:, None, :, 10:], 4, axis=1)
        )
    return result


class Window:
    """Keep unsummarized matched samples for ten blocks, on the far side of B."""

    def __init__(self):
        self.samples = []

    def __call__(self, index, before, after_attn, after_ffn):
        if 21 <= index <= 30:
            if len(self.samples) != index - 21:
                raise ValueError("Layer order mismatch")

            def crop(field):
                return field.reshape(12, 4, 16, 16, -1)[:, :, 6:10, 10:12]

            self.samples.append(
                torch.stack([crop(x) for x in (before, after_attn, after_ffn)])
            )

    def finish(self):
        if len(self.samples) != 10:
            raise ValueError("Incomplete layer window")
        states = torch.stack(self.samples).cpu().numpy()
        if not np.isfinite(states).all():
            raise ValueError("Nonfinite B features")
        return states


def branch(predict, folder, target, noise, owners):
    folder.mkdir(parents=True)
    mask = torch.from_numpy(carry().reshape(1, 256, 1)).to(noise.device)
    base = torch.from_numpy(target.reshape(-1, 256, 32)).to(noise.device)
    state = None
    for j, (s, next_s) in enumerate(zip(SIGMAS, SIGMAS[1:]), 1):
        x = (1 - s) * base + s * noise
        if state is not None:
            x = torch.where(mask, state, x)
        observer = Window()
        state = predict(x, owners, s, next_s, observer)
        grid = x.reshape(12, 4, *SHAPE).cpu().numpy()
        result = state.reshape(12, 4, *SHAPE).cpu().numpy()
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite Euler result")
        np.savez(
            folder / f"step-{j}.npz", states=observer.finish(), grid=grid, result=result
        )
        print(folder, j, digest(result), flush=True)
    np.save(folder / "final.npy", result)


def matched_noise(rows, z, *, rotate=False):
    """Cross the original seed assignments without breaking within-group pairing."""
    if rotate:
        rows = rows[3:] + rows[:3]
    return inputs(rows, z)[0].reshape(12, 4, *SHAPE)


def panels(root, z, *, rotate=False):
    output = root / "rotated" if rotate else root
    for history_only in (False, True):
        base = output / "history" if history_only else output
        for side, name in (("a", "drive"), ("b", "calibrate")):
            poses = np.stack(
                [np.load(root / "poses" / f"{side}-{i}.npy") for i in range(4)]
            )
            yield base / name, initial_states(z, poses, side, history_only=history_only)


def pose_scores(terminal, bank, side):
    """Cosines to the four clean poses, including the half-token translation."""
    if (
        side not in ("a", "b")
        or terminal.shape != (12, 4, *SHAPE)
        or bank.shape != (4, 4, *SHAPE)
    ):
        raise ValueError("Unexpected pose bank or terminal shape")
    columns = slice(0, 8) if side == "a" else slice(10, 15)

    def unit(a):
        v = a[:, :, 6:10, columns].astype(float).reshape(12, 4, -1)
        norm = np.linalg.norm(v, axis=-1, keepdims=True)
        if not np.isfinite(norm).all() or (norm == 0).any():
            raise ValueError("Unscorable pose vector")
        return v / norm

    return unit(terminal) @ unit(np.repeat(bank, 3, axis=0)).transpose(0, 2, 1)


def report_poses(folder, terminal, root):
    # The two crops avoid the push overlap. This is a closed-set check of
    # the output against encoder templates, not an independent pose estimate.
    for side in ("a", "b") if folder.name == "drive" else ("b",):
        bank = np.stack([np.load(root / "poses" / f"{side}-{i}.npy") for i in range(4)])
        scores = pose_scores(terminal, bank, side)
        order = np.sort(scores, axis=-1)
        gap = order[:, :, -1] - order[:, :, -2]
        nearest = np.where(gap > 1e-8, np.array(MOVES)[scores.argmax(-1)], np.nan)
        print(
            side,
            "nearest pose counts by command",
            {dx: (nearest == dx).sum(axis=0).tolist() for dx in MOVES},
            "min margin",
            gap.min(axis=0).round(5),
        )


def audit(previous, prior, root, *, rotate=False):
    """Audit the saved controls separately from the MPS model."""
    rows, z = sources(previous)
    eps = inputs(rows, z)[0].reshape(12, 4, *SHAPE)
    output = root / "rotated" if rotate else root
    if rotate:
        eps = np.roll(eps, -3, axis=0)
    else:
        replay = np.load(prior / "release/sweep/step-1.npy")[:, 0]
    for folder, d in panels(root, z, rotate=rotate):
        prev = None
        for j, s in enumerate(SIGMAS[:-1], 1):
            file = f"step-{j}.npz"
            with np.load(folder / file) as data:
                grid, y, h = (data[k] for k in ("grid", "result", "states"))
            for a, shape in (
                (grid, d.shape),
                (y, d.shape),
                (h, (10, 3, 12, 4, 4, 2, 2048)),
            ):
                if (
                    a.shape != shape
                    or a.dtype != np.float32
                    or not np.isfinite(a).all()
                ):
                    raise ValueError(f"Bad capture {folder}/{file}")
            expected = (1 - s) * d + s * eps
            if prev is not None:
                use = carry()[..., 0]
                np.testing.assert_array_equal(grid[:, :, use], prev[:, :, use])
                expected = np.where(carry(), prev, expected)
            elif folder.name == "drive":
                np.testing.assert_array_equal(
                    grid[:, :, :, 10:], np.repeat(grid[:, :1, :, 10:], 4, axis=1)
                )
            np.testing.assert_allclose(grid, expected, atol=1e-6, rtol=1e-6)
            np.testing.assert_array_equal(h[1:, 0], h[:-1, 2])
            if not rotate and folder.parent == output and j == 1:
                np.testing.assert_array_equal(y[:, 0], replay)
            if folder.parent != output:
                if j == 1:
                    np.testing.assert_array_equal(grid, np.repeat(grid[::3], 3, axis=0))
                with np.load(output / folder.name / file) as primary:
                    np.testing.assert_array_equal(primary["result"][::3], y[::3])
                    np.testing.assert_array_equal(
                        primary["states"][:, :, ::3], h[:, :, ::3]
                    )
            if folder.name == "calibrate":
                with np.load(folder.parent / "drive" / file) as drive:
                    np.testing.assert_array_equal(drive["result"][:, 0], y[:, 0])
                    np.testing.assert_array_equal(
                        drive["states"][:, :, :, 0], h[:, :, :, 0]
                    )
            prev = y
        np.testing.assert_array_equal(prev, np.load(folder / "final.npy"))
        report_poses(folder, prev, root)
        print("audited", folder, flush=True)


@torch.inference_mode()
def run(previous, prior, root, *, rotate=False):
    rows, z = sources(previous)
    eps = matched_noise(rows, z, rotate=rotate)
    noise = torch.from_numpy(eps.reshape(-1, 256, 32)).to("mps")
    owners = torch.arange(12, device="mps").repeat_interleave(4)
    with denoiser(z, keep=True) as predict:
        for folder, d in panels(root, z, rotate=rotate):
            branch(predict, folder, d, noise, owners)
    audit(previous, prior, root, rotate=rotate)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("previous", type=Path)
    cli.add_argument("root", type=Path)
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--encode", action="store_true")
    group.add_argument("--run", metavar="V40", type=Path)
    group.add_argument("--audit", metavar="V40", type=Path)
    cli.add_argument(
        "--rotate-noise",
        action="store_true",
        help="Use the next group's seed for every pose and save under rotated/",
    )
    args = cli.parse_args()
    if args.encode and args.rotate_noise:
        cli.error("Noise rotation applies only to --run and --audit")
    if args.encode:
        encode(args.previous, args.root)
    elif args.run:
        run(args.previous, args.run, args.root, rotate=args.rotate_noise)
    else:
        audit(args.previous, args.audit, args.root, rotate=args.rotate_noise)
