"""Post-hoc only. Compare frozen predictions to known destination latents."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from qwen_image21_finetune_yale import decoder_for
from qwen_image21_phase_carry import kernel_for
from qwen_image21_phase_feature_teacher import field_loss, projection
from qwen_image21_phase_fit import CHANNELS, read_z
from qwen_image21_phase_refine import contrast, support
from qwen_image21_phase_student_audit import SWEEP_KEYS, unique_records


def known_inside(src, target, mask):
    """Construct a feasibility witness. This requires the held-out destination."""
    if src.shape != target.shape or mask.shape != src.shape[:2] or mask.dtype != bool:
        raise ValueError("Incompatible destination or support")
    return np.where(mask[..., None], target, src)


def measure(decode, proj, source_field, weight, z, target, mask, dx, dy):
    _, act = decode(mx.array(z[None]), return_features=True)
    field = act @ proj

    def error(channels):
        return float(
            field_loss(
                source_field[..., channels], field[..., channels], weight, dx, dy
            )
        )

    total = error(slice(None))
    visible = error(slice(27))
    rest = error(slice(27, None))
    if not np.isclose(total, (visible * 27 + rest * 5) / 32, rtol=2e-5):
        raise ValueError("Inconsistent feature loss decomposition")
    rms = float(np.sqrt(np.mean((z[mask].astype("d") - target[mask]) ** 2)))
    return dict(loss=total, visible=visible, rest=rest, latent_rmse=rms)


def probe(root, reference, log, cache, codec, weights, dest):
    """Read the scored dataset and paired source/target archive in separate roots."""
    logs = unique_records(json.loads(line) for line in log.read_text().splitlines())
    rows = unique_records(json.loads((root / "rows.json").read_text()))
    if rows.keys() != logs.keys() or not SWEEP_KEYS <= rows.keys():
        raise ValueError("Incomplete frozen sweep")
    dest.mkdir(parents=True, exist_ok=False)
    decode = decoder_for(codec, weights)
    with np.load(cache / codec / "basis.npz") as p:
        proj = projection(kernel_for(decode, codec), p["basis"], p["std"])
    results = {}
    for key in sorted(SWEEP_KEYS):
        row = rows[key]
        dx, dy = row["dx"], row["dy"]
        if logs[key]["bypass"]:
            continue
        src = read_z(root / "z" / codec / f"{key}_a.f32", CHANNELS[codec])
        pair = reference / "z" / codec
        if src.tobytes() != (pair / f"{key}_a.f32").read_bytes():
            raise ValueError("Source does not match the reference pair")
        target = read_z(pair / f"{key}_b.f32", CHANNELS[codec])
        rgb, act = decode(mx.array(src[None]), return_features=True)
        ref = mx.clip(rgb[..., :3], 0, 1)
        field = act @ proj
        weight = 0.1 + mx.minimum(contrast(ref) * 4, 1)
        mask = np.asarray(support(ref, dx, dy))[0, ..., 0]
        zs = {
            arm: read_z(root / "out" / codec / f"{key}_{arm}.f32", CHANNELS[codec])
            for arm in ("gated", "ch32", "refined", "feature8", "feature32")
        }
        if (
            not np.array_equal((zs["gated"] != src).any(-1), mask)
            or mask.sum() != logs[key]["tokens"]
        ):
            raise ValueError("Support changed")
        zs["known"] = known_inside(src, target, mask)
        zs["known"].tofile(dest / f"{key}_known.f32")
        zs["b"] = target
        target.tofile(dest / f"{key}_b.f32")
        results[key] = {
            arm: measure(decode, proj, field, weight, z, target, mask, dx, dy)
            for arm, z in zs.items()
        }
        for arm, label in (
            ("gated", "before"),
            ("feature8", "after8"),
            ("feature32", "after"),
        ):
            if not np.isclose(results[key][arm]["loss"], logs[key][label], rtol=2e-5):
                raise ValueError(f"Objective replay failed for {key} {arm}")
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "reference", "log", "cache"):
        p.add_argument(name, type=Path)
    p.add_argument("codec", choices=CHANNELS)
    p.add_argument("weights", type=Path)
    p.add_argument("dest", type=Path)
    print(json.dumps(probe(**vars(p.parse_args())), allow_nan=False))
