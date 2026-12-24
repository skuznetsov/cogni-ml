"""Stream six native scene-throw traces and prepare coordinate-free branch patches.

Inputs are raw little-endian float32 arrays. Trace axes are
[layer, branch (attention then FFN), token, channel]. Clean latents have
[token, channel] axes. Scores describe response, not causal influence.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np


PHASES = ("held", "release", "rising", "apex", "falling", "impact")
BRANCHES = ("attn", "ffn")
# layers, tokens, branch channels, clean-latent channels
LAYOUTS = {"qwen": (32, 1024, 4096, 64), "ideo": (34, 1024, 4608, 128)}
SEED = 20261224
EPS = 1e-12


def open_array(path, shape):
    """Reject truncated or extra bytes before interpreting a raw array."""
    size = int(np.prod(shape)) * np.dtype("<f4").itemsize
    if path.stat().st_size != size:
        raise ValueError(f"{path}: expected {size} bytes, got {path.stat().st_size}")
    return np.memmap(path, mode="r", dtype="<f4", shape=shape)


def cosine_matrix(gram):
    """Undefined zero-vector cosines are represented by JSON null."""
    lengths = np.sqrt(np.maximum(np.diag(gram), 0))
    result = []
    for i in range(len(lengths)):
        row = []
        for j in range(len(lengths)):
            denom = lengths[i] * lengths[j]
            row.append(float(np.clip(gram[i, j] / denom, -1, 1)) if denom else None)
        result.append(row)
    return result


def describe(arrays, chunk_tokens=64):
    """Describe six [token, channel] arrays with bounded working memory."""
    if len(arrays) != len(PHASES) or chunk_tokens < 1:
        raise ValueError("Expected six arrays and a positive chunk size")
    shape = arrays[0].shape
    if len(shape) != 2 or min(shape) < 1 or any(a.shape != shape for a in arrays):
        raise ValueError("Expected equally shaped nonempty token/channel arrays")
    gram = np.zeros((6, 6), dtype=np.float64)
    spatial_sum = np.zeros((6, shape[1]), dtype=np.float64)
    magnitudes = np.zeros(6, dtype=np.float64)
    held_sq = np.zeros(6, dtype=np.float64)
    adjacent_sq = np.zeros(5, dtype=np.float64)
    for start in range(0, shape[0], chunk_tokens):
        end = min(start + chunk_tokens, shape[0])
        x = np.stack([a[start:end] for a in arrays]).astype(np.float64)
        if not np.isfinite(x).all():
            raise ValueError("Trace or clean latent contains a non-finite value")
        x = x.reshape(6, -1)
        magnitudes += np.einsum("ij,ij->i", x, x)
        # Direct subtraction preserves small differences on a large common signal.
        for i in range(1, 6):
            d = x[i] - x[0]
            held_sq[i] += d @ d
            d = x[i] - x[i - 1]
            adjacent_sq[i - 1] += d @ d
        x -= x.mean(axis=0)
        gram += x @ x.T
        spatial_sum += x.reshape(6, -1, shape[1]).sum(axis=1)
    n = int(np.prod(shape))
    diag = np.maximum(np.diag(gram), 0)

    def distances(g):
        a = np.diag(g)
        sq = a[:, None] + a[None, :] - 2 * g
        # Remove roundoff when all token responses are spatially identical.
        sq[sq < 1e-13 * diag.max()] = 0
        return np.sqrt(np.maximum(sq, 0) / n).tolist()

    # Orthogonal split into a broadcast field and zero-mean spatial residual.
    broadcast = spatial_sum @ spatial_sum.T / shape[0]
    # Consecutive differences are invariant to centering across phases.
    delta = np.diff(np.eye(6), axis=0)
    transition_gram = delta @ gram @ delta.T
    return {
        "rms_contrast": float(np.sqrt(diag.sum() / (6 * n))),
        "phase_cosine": cosine_matrix(gram),
        "phase_distance": distances(gram),
        "broadcast_distance": distances(broadcast),
        "residual_distance": distances(gram - broadcast),
        "adjacent_rms": np.sqrt(adjacent_sq / n).tolist(),
        "transition_cosine": cosine_matrix(transition_gram),
        "held_apex_rms": float(np.sqrt(held_sq[3] / n)),
        "normalized_response": float(
            np.sqrt(held_sq[3])
            / (np.sqrt(magnitudes[0]) + np.sqrt(magnitudes[3]) + EPS)
        ),
        "phase_rms": np.sqrt(magnitudes / n).tolist(),
        "held_distance": np.sqrt(held_sq / n).tolist(),
    }


def write_json(path, value):
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as out:
        json.dump(value, out, allow_nan=False, indent=2)
        out.write("\n")
    os.replace(tmp, path)


def write_patch(directory, branch, held, apex, seed=SEED, chunk_tokens=64):
    """Write exact donors and a signed delta with matched per-token L2 dose."""
    if held.shape != apex.shape or len(held.shape) != 2 or chunk_tokens < 1:
        raise ValueError("Invalid patch shape or chunk size")
    directory.mkdir(parents=True, exist_ok=True)
    names = ("self", "apex", "random")
    temps = [directory / f"{branch}-{name}.f32.tmp" for name in names]
    finals = [directory / f"{branch}-{name}.f32" for name in names]
    rng = np.random.default_rng(seed)
    errors = []
    target_sq = actual_sq = zero_error = 0.0
    nonzero = 0
    try:
        with (
            temps[0].open("wb") as h,
            temps[1].open("wb") as a,
            temps[2].open("wb") as r,
        ):
            for start in range(0, held.shape[0], chunk_tokens):
                stop = min(start + chunk_tokens, held.shape[0])
                src = np.asarray(held[start:stop], dtype="<f4")
                dst = np.asarray(apex[start:stop], dtype="<f4")
                if not np.isfinite(src).all() or not np.isfinite(dst).all():
                    raise ValueError("Non-finite patch donor")
                delta = dst.astype(np.float64) - src
                signs = rng.integers(0, 2, size=delta.shape, dtype=np.int8) * 2 - 1
                control = (src + delta * signs).astype("<f4")
                if not np.isfinite(control).all():
                    raise ValueError("Non-finite signed control")
                requested = np.sqrt(np.einsum("ij,ij->i", delta, delta))
                actual_delta = control.astype(np.float64) - src
                actual = np.sqrt(np.einsum("ij,ij->i", actual_delta, actual_delta))
                valid = requested > 0
                errors.extend(
                    (
                        np.abs(actual[valid] - requested[valid]) / requested[valid]
                    ).tolist()
                )
                nonzero += int(valid.sum())
                if (~valid).any():
                    zero_error = max(zero_error, float(actual[~valid].max()))
                target_sq += float(requested @ requested)
                actual_sq += float(actual @ actual)
                src.tofile(h)
                dst.tofile(a)
                control.tofile(r)
        for tmp, final in zip(temps, finals):
            os.replace(tmp, final)
    finally:
        for tmp in temps:
            tmp.unlink(missing_ok=True)
    return {
        "seed": seed,
        "method": "independent signed donor delta per token and channel",
        "nonzero_rows": nonzero,
        "row_relative_error_mean": float(np.mean(errors)) if errors else 0.0,
        "row_relative_error_p95": float(np.percentile(errors, 95)) if errors else 0.0,
        "row_relative_error_max": max(errors, default=0.0),
        "global_relative_error": float(
            abs(np.sqrt(actual_sq) - np.sqrt(target_sq)) / np.sqrt(target_sq)
        )
        if target_sq
        else 0.0,
        "zero_row_error_max": zero_error,
    }


def analyze(model_dir, model, *, layout=None, chunk_tokens=64):
    """Analyze complete traces and emit the selected whole-site patch files."""
    root = Path(model_dir)
    if model not in LAYOUTS:
        raise ValueError(f"Unknown model {model}")
    layers, tokens, dim, clean_dim = layout or LAYOUTS[model]
    traces = [
        open_array(root / "trace" / f"{p}.trace", (layers, 2, tokens, dim))
        for p in PHASES
    ]
    clean = [
        open_array(root / "trace" / f"{p}.clean", (tokens, clean_dim)) for p in PHASES
    ]
    result = {
        "model": model,
        "phases": list(PHASES),
        "layers": layers,
        "tokens": tokens,
        "dim": dim,
        "clean_dim": clean_dim,
        "score_definition": "L2(apex-held)/(L2(held)+L2(apex)+1e-12)",
        "claim_boundary": "Response magnitude is descriptive and does not establish causal influence.",
        "branches": {},
    }
    for b, branch in enumerate(BRANCHES):
        sites = []
        for layer in range(layers):
            metrics = describe([trace[layer, b] for trace in traces], chunk_tokens)
            sites.append({"layer": layer, **metrics})
        ranking = sorted(
            range(layers), key=lambda i: (-sites[i]["normalized_response"], i)
        )
        result["branches"][branch] = {
            "sites": sites,
            "ranking": ranking,
            "selected_layer": ranking[0],
        }
    result["clean_latent"] = describe(clean, chunk_tokens)
    selected = {b: result["branches"][b]["selected_layer"] for b in BRANCHES}
    result["patch_controls"] = {}
    for b, branch in enumerate(BRANCHES):
        layer = selected[branch]
        result["patch_controls"][branch] = write_patch(
            root / "patch",
            branch,
            traces[0][layer, b],
            traces[3][layer, b],
            seed=SEED + b,
            chunk_tokens=chunk_tokens,
        )
    write_json(root / "sites.json", selected)
    write_json(root / "profile.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("model", choices=LAYOUTS)
    args = parser.parse_args()
    result = analyze(args.model_dir, args.model)
    print(json.dumps({b: result["branches"][b]["selected_layer"] for b in BRANCHES}))


if __name__ == "__main__":
    main()
