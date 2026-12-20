"""Refine a frozen RGB Teacher using transported features and signed fine detail."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

import mlx.core as mx
import numpy as np

from qwen_image21_finetune_yale import decoder_for
from qwen_image21_phase_bench import elapsed, render
from qwen_image21_phase_carry import kernel_for
from qwen_image21_phase_feature_teacher import field_loss, moves, optimize, projection
from qwen_image21_phase_fit import CHANNELS, load_predictor, read_z
from qwen_image21_phase_refine import aligned, contrast, refine, support
from qwen_image21_phase_tune import smooth


def carriers(rgb):
    """Three consecutive four-sample Fourier pairs per axis, no edge padding."""
    if rgb.ndim != 4 or rgb.shape[-1] != 3 or min(rgb.shape[1:3]) < 12:
        raise ValueError("Expected NHWC RGB with room for three periods")
    y = rgb @ mx.array([[0.2126], [0.7152], [0.0722]])

    def along(x):
        d = 0.5 * (x[:, :, :-2] - x[:, :, 2:])
        pair = mx.concatenate([d[:, :, :-1], d[:, :, 1:]], axis=-1)
        return mx.stack([pair[:, :, :-8], pair[:, :, 4:-4], pair[:, :, 8:]], axis=-2)

    return along(y), along(y.transpose(0, 2, 1, 3))


def repeat_weights(rgb):
    """Require phase agreement across all three periods in the decoded source."""
    weights = []
    for q in carriers(rgb):
        a, b, c = [q[..., i, :] for i in range(3)]
        dots = mx.stack(
            [mx.sum(left * right, axis=-1) for left, right in ((a, b), (b, c), (a, c))],
            axis=-1,
        )
        strength = mx.maximum(mx.min(dots, axis=-1) - 0.02**2, 0)
        weights.append(strength**2)
    total = sum(mx.sum(w) for w in weights)
    return tuple(mx.stop_gradient(w / mx.maximum(total, 1e-4)) for w in weights)


def response_loss(diff, weights):
    """A signed complex residual penalizes phase reversals even at equal amplitude."""
    return sum(
        mx.sum(w * mx.mean(mx.square(q), axis=(-1, -2)))
        for w, q in zip(weights, carriers(diff), strict=True)
    )


def validate_seed(source, gated, seed, active):
    if active is None:
        if seed.tobytes() != gated.tobytes():
            raise ValueError("Changed stride bypass")
    elif (
        not active.any()
        or not np.array_equal(active, (source != gated).any(-1))
        or source[~active].tobytes() != seed[~active].tobytes()
    ):
        raise ValueError("RGB seed does not match source support")


def solve(decode, source, seed, ref, field, proj, mask, dx, dy, *, hybrid, lr):
    """Continue both branches from the same seed with a fresh Adam state."""
    weight = 0.1 + mx.minimum(contrast(ref) * 4, 1)
    if hybrid:
        target = aligned(ref, ref, dx, dy)[0]
        repeat = repeat_weights(target)
        plane = (contrast(ref) < 0.04).astype(mx.float32)
        plane = aligned(plane, plane, dx, dy)[0]
        mx.eval(*repeat, plane)

    def loss(z):
        if not hybrid:
            return field_loss(ref, decode(z)[..., :3], weight, dx, dy)
        out, features = decode(z, return_features=True)
        rgb = out[..., :3]
        registration = field_loss(ref, rgb, weight, dx, dy)
        hidden = field_loss(field, features @ proj, weight, dx, dy)
        diff = aligned(ref, rgb, dx, dy)[1] - target
        background = mx.mean(plane * smooth(diff)) / mx.maximum(mx.mean(plane), 1e-6)
        drift = mx.mean(mx.square(z - seed))
        return (
            registration
            + 0.008 * hidden
            + 0.55 * response_loss(diff, repeat)
            + 0.15 * background
            + 0.01 * drift
        )

    return optimize(loss, source, seed, mask, steps=16, lr=lr)


def run(root, cache, codec, weights, exe, lr, parent=None):
    """Run paired continuations or rebuild the first stage for an end-to-end replay."""
    if not np.isfinite(lr) or lr <= 0:
        raise ValueError("Expected a positive restart rate")
    start = time.perf_counter()
    rows = moves(json.loads((root / "rows.json").read_text()))
    if any(abs(r["dx"] or r["dy"]) > 180 for r in rows):
        raise ValueError("All moves must preserve a twelve-sample overlap")
    predict = load_predictor(parent, codec) if parent else None
    decode = decoder_for(codec, weights)
    with np.load(cache / codec / "basis.npz") as params:
        proj = projection(kernel_for(decode, codec), params["basis"], params["std"])
    png, out = root / "png" / codec, root / "out" / codec
    png.mkdir(parents=True, exist_ok=False)
    sources = {}
    cases = []
    for row in rows:
        key = row["key"]
        s = read_z(root / "z" / codec / (key + "_a.f32"), CHANNELS[codec])
        digest = hashlib.sha256(s.tobytes()).hexdigest()
        if digest not in sources:
            t = time.perf_counter()
            x = mx.array(s[None])
            rgb, act = decode(x, return_features=True)
            ref = mx.clip(rgb[..., :3], 0, 1)
            field = act @ proj
            mx.eval(ref, field)
            sources[digest] = x, ref, field, elapsed(t)
        gated, seed = [
            read_z(out / f"{key}_{a}.f32", CHANNELS[codec])
            for a in ("gated", "refined")
        ]
        cases.append((row, s, digest, gated, seed))
    setup = elapsed(start)
    start = time.perf_counter()
    with subprocess.Popen(
        [exe, codec, weights, png], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as worker:
        try:
            if worker.stdout.readline() != b"READY\n":
                raise RuntimeError("Native VAE failed to initialize")
            native_setup = elapsed(start)
            for _ in range(2):
                render(worker, "warmup", cases[0][1])
            (png / "warmup.png").unlink()
            for index, (row, s, digest, gated, seed) in enumerate(cases):
                key, dx, dy = row["key"], row["dx"], row["dy"]
                x, ref, field, prep = sources[digest]
                bypass = (dx or dy) % (16 if codec == "qwen" else 8) == 0
                mask = None if bypass else support(ref, dx, dy)
                active = None if bypass else np.asarray(mask)[0, ..., 0]
                validate_seed(s, gated, seed, active)
                info = dict(
                    key=key,
                    lr=lr,
                    source=digest,
                    bypass=bypass,
                    setup_ms=setup,
                    native_setup_ms=native_setup,
                    prepare_ms=prep,
                    tokens=0 if bypass else int(active.sum()),
                )
                # Alternate the order of the two equal-budget branches.
                branches = (True,) if predict else (index % 2 == 0, index % 2 != 0)
                for hybrid in branches:
                    method = "hybrid48" if hybrid else "rgb48"
                    t = time.perf_counter()
                    z0 = mx.array(seed[None])
                    if predict:
                        pred = mx.array(predict(s, dx, dy)[1][None])
                        if bypass:
                            z0 = initial = pred
                        else:
                            initial, z0, _ = refine(decode, x, pred, dx, dy, 32, 0.12)
                        if (
                            np.asarray(initial).tobytes() != gated.tobytes()
                            or np.asarray(z0).tobytes() != seed.tobytes()
                        ):
                            raise ValueError(
                                "Recomputed first stage differs from archive"
                            )
                        info["rgb32_ms"] = elapsed(t)
                    if bypass:
                        mid = final = z0
                        stats = {}
                    else:
                        _, mid, final, _, stats = solve(
                            decode,
                            x,
                            z0,
                            ref,
                            field,
                            proj,
                            mask,
                            dx,
                            dy,
                            hybrid=hybrid,
                            lr=lr,
                        )
                    result = np.asarray(final[0], dtype="<f4")
                    stats["latent_ms"] = elapsed(t)
                    snapshots = [(method, result)]
                    if hybrid:
                        snapshots.append(("hybrid40", np.asarray(mid[0], dtype="<f4")))
                    for arm, a in snapshots:
                        if (
                            not np.isfinite(a).all()
                            or not np.isfinite(list(stats.values())).all()
                        ):
                            raise ValueError("Nonfinite update")
                        validate_seed(s, gated, a, active)
                        native = render(worker, key + "_" + arm, a)
                        if arm == method:
                            stats.update(native_ms=native, png_ms=elapsed(t))
                        with (out / f"{key}_{arm}.f32").open("xb") as f:
                            f.write(a.tobytes())
                    info[method] = stats
                print(json.dumps(info, allow_nan=False), flush=True)
        finally:
            worker.stdin.close()
        if worker.wait() != 0:
            raise RuntimeError("Native worker failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("codec", choices=CHANNELS)
    p.add_argument("weights", type=Path)
    p.add_argument("exe", type=Path)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument(
        "--replay-from",
        type=Path,
        help="Rebuild RGB32 from this parent, verify its bytes, then run only the hybrid branch",
    )
    args = p.parse_args()
    run(
        args.root,
        args.cache,
        args.codec,
        args.weights,
        args.exe,
        args.lr,
        args.replay_from,
    )
