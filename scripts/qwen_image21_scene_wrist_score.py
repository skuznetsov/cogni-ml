"""Score saved wrist-clamp runs without invoking a model."""

import argparse
from collections import Counter
from itertools import product
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


GALLERY = Path(__file__).with_name("qwen_image21_scene_wrist_gallery.html")


def read_image(root, name, modes):
    if not isinstance(name, str) or not name:
        raise ValueError("Expected a relative image path")
    path = (root / name).resolve()
    if Path(name).is_absolute() or not path.is_relative_to(root.resolve()):
        raise ValueError(f"Image path outside output directory: {name}")
    try:
        with Image.open(path) as image:
            if (
                image.format != "PNG"
                or image.size != (256, 256)
                or image.mode not in modes
            ):
                raise ValueError(f"Expected 256px PNG in {modes}: {name}")
            return np.array(image)
    except OSError as exc:
        raise ValueError(f"Cannot read image: {name}") from exc


def regions(mask):
    """Inner support excludes a 3px square boundary band."""
    binary = Image.fromarray(mask.astype("uint8") * 255)
    inner = np.array(binary.filter(ImageFilter.MinFilter(7))) > 0
    return inner, mask & ~inner


def high_pass(rgb):
    """Four-neighbor discrete Laplacian, with replicated image boundaries."""
    p = np.pad(rgb.astype(np.float32), ((1, 1), (1, 1), (0, 0)), mode="edge")
    return 4 * p[1:-1, 1:-1] - p[:-2, 1:-1] - p[2:, 1:-1] - p[1:-1, :-2] - p[1:-1, 2:]


def mean_in(values, region):
    return float(values[region].mean()) if region.any() else None


def score_row(root, row):
    if not isinstance(row, dict):
        raise ValueError("Run must be an object")
    for key in (
        "angle",
        "steps",
        "sigma",
        "mode",
        "source",
        "roundtrip",
        "raw",
        "final",
        "mask",
        "denoise_ms",
        "decode_ms",
        "active_tokens",
    ):
        if key not in row:
            raise ValueError(f"Missing field: {key}")
    if row["mode"] not in ("clamp", "free", "crop"):
        raise ValueError("Mode must be clamp, free or crop")
    for key in ("angle", "sigma", "denoise_ms", "decode_ms"):
        value = row[key]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(f"Invalid number: {key}")
    if row["sigma"] < 0 or row["denoise_ms"] < 0 or row["decode_ms"] < 0:
        raise ValueError("Negative sigma or timing")
    for key in ("steps", "active_tokens"):
        if type(row[key]) is not int or row[key] < (1 if key == "steps" else 0):
            raise ValueError(f"Invalid integer: {key}")
    if "evaluated_tokens" in row and (
        type(row["evaluated_tokens"]) is not int or row["evaluated_tokens"] < 0
    ):
        raise ValueError("Invalid integer: evaluated_tokens")
    source = read_image(root, row["source"], ("RGBA",))
    final = read_image(root, row["final"], ("RGBA",))
    raw = read_image(root, row["raw"], ("RGB", "RGBA"))[..., :3]
    reference = read_image(root, row["roundtrip"], ("RGB", "RGBA"))[..., :3]
    mask = read_image(root, row["mask"], ("L",)) > 0
    if not mask.any() or mask.all():
        raise ValueError("Mask must contain both support and zero pixels")
    inner, edge = regions(mask)
    error = np.abs(raw.astype(np.float32) - reference).mean(axis=2)
    changed = np.any(final != source, axis=2)
    raw_hp, ref_hp = high_pass(raw), high_pass(reference)
    hp_change = np.abs(raw_hp - ref_hp).mean(axis=2)
    raw_energy = np.abs(raw_hp).mean(axis=2)
    ref_energy = np.abs(ref_hp).mean(axis=2)
    metrics = dict(
        inside_mae=mean_in(error, mask),
        outside_mae=mean_in(error, ~mask),
        changed_outside=int((changed & ~mask).sum()),
        inside_pixels=int(mask.sum()),
        outside_pixels=int((~mask).sum()),
    )
    for name, region in (("inner", inner), ("edge", edge)):
        metrics[f"{name}_pixels"] = int(region.sum())
        metrics[f"{name}_highpass_change"] = mean_in(hp_change, region)
        metrics[f"{name}_raw_highpass"] = mean_in(raw_energy, region)
        metrics[f"{name}_roundtrip_highpass"] = mean_in(ref_energy, region)
    return {**row, **metrics}


def evaluate(root):
    root = Path(root).resolve()
    rows = []
    for number, line in enumerate((root / "runs.jsonl").read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(score_row(root, json.loads(line)))
        except (ValueError, TypeError) as exc:
            raise ValueError(f"runs.jsonl line {number}: {exc}") from exc
    if not rows:
        raise ValueError("No runs in runs.jsonl")
    return {"rows": rows}


def check_latent(z, ref, mask):
    if z[~mask].tobytes() != ref[~mask].tobytes():
        raise ValueError("Latents changed outside support")


def check_matrix(rows):
    keys = [(r["angle"], r["sigma"], r["mode"], r["steps"]) for r in rows]
    wanted = set(
        product((45, 90, 120), (0.25, 0.55), ("free", "clamp", "crop"), range(1, 5))
    )
    if len(keys) != len(wanted) or set(keys) != wanted:
        raise ValueError("Expected 72 unique wrist runs")


def validate(root, report):
    """Audit saved model outputs, separately from the visual assessment."""
    from qwen_image21_scene_wrist_student import latent, latent_mask, local_path

    check_matrix(report["rows"])
    rows = {(r["angle"], r["sigma"], r["mode"], r["steps"]): r for r in report["rows"]}
    students = json.loads((root / "student" / "score.json").read_text())["rows"]
    expected = set(product((45, 90, 120), (0.25, 0.55)))
    if (
        len(students) != 6
        or {(int(s["angle"]), s["sigma"]) for s in students} != expected
    ):
        raise ValueError("Expected six student predictions")
    report["students"] = students
    probes = [
        json.loads(line)
        for line in (root / "probe" / "runs.jsonl").read_text().splitlines()
    ]
    samples = Counter((p["side"], p["cleared"], p["sigma"], p["steps"]) for p in probes)
    wanted = Counter({(side, False, 0.55, 1): 3 for side in (6, 8, 16)})
    wanted.update(
        (side, blank, 1.0, steps)
        for side in (6, 8, 16)
        for blank in (True, False)
        if not (side == 6 and blank)
        for steps in (1, 4)
    )
    if samples != wanted or len({p["name"] for p in probes}) != len(probes):
        raise ValueError("Unexpected stress probe matrix")
    report["probes"] = probes
    for angle in (45, 90, 120):
        folder = root / str(angle)
        ref = latent(folder / "reference.f32")
        active = latent_mask(folder / "mask.png")
        src = read_image(root, f"{angle}/source.png", ("RGBA",))
        original = read_image(root, f"{angle}/roundtrip.png", ("RGBA",))[
            ..., :3
        ].astype(np.float32)
        mask = read_image(root, f"{angle}/mask.png", ("L",)) > 0

        def audit_extra(row, base):
            check_latent(latent(local_path(root, base + ".f32")), ref, active)
            row.update(raw=base + "-raw.png", final=base + ".png")
            final = read_image(root, row["final"], ("RGBA",))
            if not np.array_equal(src[~mask], final[~mask]):
                raise ValueError(f"Composite leak: {base}")
            raw = read_image(root, row["raw"], ("RGBA",))[..., :3].astype(np.float32)
            row["inside_mae"] = mean_in(abs(raw - original), mask)
            row["outside_mae"] = mean_in(abs(raw - original), ~mask)
            return raw

        for sigma in (0.25, 0.55):
            teacher = rows[angle, sigma, "clamp", 4]
            target = read_image(root, teacher["raw"], ("RGBA",))[..., :3].astype(
                np.float32
            )
            s = next(
                s for s in students if int(s["angle"]) == angle and s["sigma"] == sigma
            )
            raw = audit_extra(s, f"student/{angle}/s{round(sigma * 100)}")
            s["teacher_mae"] = mean_in(abs(raw - target), mask)
            s["zero_mae"] = mean_in(abs(original - target), mask)
            for mode, steps in product(("free", "clamp", "crop"), range(1, 5)):
                row = rows[angle, sigma, mode, steps]
                count = 64 if mode == "crop" else 256
                base = f"{angle}/s{round(sigma * 100)}-{mode}-{steps}"
                paths = dict(
                    source=f"{angle}/source.png",
                    roundtrip=f"{angle}/roundtrip.png",
                    mask=f"{angle}/mask.png",
                    latent=base + ".f32",
                    raw=base + "-raw.png",
                    final=base + ".png",
                )
                if (
                    any(row[k] != v for k, v in paths.items())
                    or row["changed_outside"]
                    or row["active_tokens"] != int(active.sum())
                    or row["evaluated_tokens"] != count
                    or row["cache_builds"]
                    or row["cache_hits"] != steps
                    or row["transformer_rows"] != [count] * steps
                ):
                    raise ValueError(
                        f"Invalid geometry, cache route or composite: {base}"
                    )
                z = latent(local_path(root, row["latent"]))
                if mode != "free":
                    check_latent(z, ref, active)
                    if (
                        sigma == 0.25
                        and steps == 1
                        and z.tobytes()
                        != latent(folder / f"build-{mode}.f32").tobytes()
                    ):
                        raise ValueError(f"Cache replay mismatch: {base}")
                if mode == "clamp" and steps == 1:
                    free = latent(
                        local_path(root, rows[angle, sigma, "free", 1]["latent"])
                    )
                    if z[active].tobytes() != free[active].tobytes():
                        raise ValueError(f"First-step mismatch: {base}")
                raw = read_image(root, row["raw"], ("RGBA",))[..., :3]
                row["teacher_mae"] = mean_in(abs(raw - target), mask)
        if angle == 90:
            for p in probes:
                if (
                    p["cache_builds"]
                    or p["cache_hits"] != p["steps"]
                    or p["transformer_rows"] != [p["side"] ** 2] * p["steps"]
                ):
                    raise ValueError(f"Invalid stress probe route: {p['name']}")
                audit_extra(p, "probe/" + p["name"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--complete",
        action="store_true",
        help="Verify the complete native, student and stress matrices",
    )
    args = parser.parse_args()
    report = evaluate(args.out)
    if args.complete:
        validate(args.out.resolve(), report)
    encoded = json.dumps(report, indent=2, allow_nan=False)
    template = GALLERY.read_text()
    marker = "/*REPORT*/null"
    if template.count(marker) != 1:
        raise ValueError("Expected one report placeholder in gallery")
    # Keep arbitrary run metadata from closing the script element.
    embedded = (
        encoded.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    )
    (args.out / "score.json").write_text(encoded + "\n")
    (args.out / "comparison.html").write_text(template.replace(marker, embedded))


if __name__ == "__main__":
    main()
