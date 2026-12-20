"""Compare the same source-registered sleeve motion at three frozen VAE depths."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from qwen_image21_scene_connectivity import foreground


ANGLES = (0, 45, 90, 120)
SIDES = (12, 24, 48, 192)
STAGES = ("latent", "mid", "final")
MODELS = ("qwen", "ideogram")
GRID = np.indices((192, 192), dtype=float)[::-1].transpose(1, 2, 0)
# Both codecs tracked the same arm here in the earlier 24-degree feature-cut
# probe. Freeze this development set before examining the larger rotations.
ARMS = {
    **{f"ninja21_{i:03}": 1 for i in (12, 16, 20, 44, 46, 48, 50)},
    **{f"ninja22_{i:03}": 0 for i in (18, 20, 32, 82, 84, 86)},
    **{f"ninja22_{i:03}": 1 for i in (50, 52, 54, 56, 58, 60)},
    "ninja22_072": 0,  # ambiguous near the edge, separate stress case
}


def rotate(v, angle):
    c, s = np.cos(angle), np.sin(angle)
    x, y = v[..., 0], v[..., 1]
    return np.stack((c * x - s * y, s * x + c * y), axis=-1)


def radians(rig, degrees):
    return -np.sign(rig["palm"][0] - rig["elbow"][0]) * np.deg2rad(degrees)


def rigs():
    labels = json.loads(
        (
            Path(__file__).resolve().parents[1]
            / "spec/fixtures/qwen_image21_scene_arms.json"
        ).read_text()
    )
    result = {}
    for key, index in ARMS.items():
        label = labels[key]
        r = dict(label["arms"][index], body=label["body"])
        e = np.asarray(r["elbow"])
        r["targets"] = {
            str(d): (e + rotate(r["palm"] - e, radians(r, d))).tolist() for d in ANGLES
        }
        result[key] = r
    return result


def norm(x):
    return np.linalg.norm(x, axis=-1)


def ramp(t):
    x = np.clip(t, 0, 1)
    return x * x * (3 - 2 * x)


def silhouette(cache, key):
    # Keep geometry identical across all six renders. This is a shared
    # support estimate from the previous probe, never an RGB composite.
    masks = []
    for m, width in (("qwen", 144), ("ideogram", 128)):
        data = np.fromfile(cache / "features" / m / (key + ".f32"), "<f4").reshape(
            96, 2, 96, 2, width
        )
        mask = foreground(data.mean(axis=(1, 3)))
        if mask is None:
            raise ValueError(f"missing support on {m}/{key}")
        masks.append(mask)
    return np.logical_or(*masks).repeat(2, axis=0).repeat(2, axis=1)


def support(rig, mask):
    v = np.subtract(rig["palm"], rig["elbow"])
    delta = GRID - rig["elbow"]
    along = delta @ (v / norm(v))
    dist = norm(delta - np.clip(along, 0, norm(v) + 11)[..., None] * (v / norm(v)))
    arm = (along >= -5) & (dist < 19) & ndi.binary_dilation(mask, iterations=2)
    arm |= norm(GRID - rig["palm"]) <= 6
    # Vacated samples borrow a nearby background vector. Do not interpolate
    # an angle through a partial turn at the fingertips (it leaves ghosts).
    donor = ndi.distance_transform_edt(
        ndi.binary_dilation(mask | arm, iterations=2),
        return_distances=False,
        return_indices=True,
    )[::-1].transpose(1, 2, 0)
    return arm, donor


def lookup(image, xy):
    x, y = np.rint(xy).clip(0, 191).astype(int).transpose(2, 0, 1)
    return image[y, x]


def inverse(rig, degrees, grid, region=None):
    if not degrees:
        return grid.copy()
    e = np.asarray(rig["elbow"])
    delta = grid - e
    v = np.asarray(rig["palm"]) - e
    angle = radians(rig, degrees)
    # Smooth transition at the hinge, rigid rotation towards the hand.
    axes = np.stack((v, rotate(v, angle))) / norm(v)
    reach = np.maximum(delta @ axes[0], delta @ axes[1])
    weight = ramp((reach + 6) / 15)
    for name, radius in (("shoulder", 9), ("body", 14)):
        weight *= ramp((norm(grid - rig[name]) - radius) / 6)
    moved = e + rotate(delta, -angle * weight)
    if region is not None:
        arm, donor = region
        dest = lookup(arm, moved) & ((moved >= 0) & (moved <= 191)).all(axis=-1)
        old = lookup(arm, grid)
        moved = np.where(dest[..., None], moved, lookup(donor, grid))
        weight *= old | dest
    return np.where((weight > 0)[..., None], moved, grid)


def mapping(rig, degrees, side, region=None):
    stride = 192 / side
    centers = (np.indices((side, side))[::-1].transpose(1, 2, 0) + 0.5) * stride - 0.5
    src = inverse(rig, degrees, centers, region)
    return ((src + 0.5) / stride - 0.5).clip(0, side - 1).astype("<f4")


def sample(values, coords):
    u, v = coords[..., 0], coords[..., 1]
    x, y = u.astype(int), v.astype(int)
    dx, dy = (u - x)[..., None], (v - y)[..., None]
    a, b = np.minimum(x + 1, 191), np.minimum(y + 1, 191)
    return (1 - dy) * ((1 - dx) * values[y, x] + dx * values[y, a]) + dy * (
        (1 - dx) * values[b, x] + dx * values[b, a]
    )


def prepare(root, cache):
    registered = rigs()
    for side in SIDES:
        (root / "maps" / str(side)).mkdir(parents=True, exist_ok=False)
    (root / "masks").mkdir()
    for key, rig in registered.items():
        mask = silhouette(cache, key)
        np.packbits(mask).tofile(root / "masks" / (key + ".bits"))
        region = support(rig, mask)
        for side in SIDES:
            for d in ANGLES:
                field = mapping(rig, d, side, region)
                if side == 192 and (key, d) != ("ninja22_072", 120):
                    target = rig["targets"][str(d)]
                    error = norm(sample(field, np.array(target)) - rig["palm"])
                    if error > 0.25:
                        raise ValueError(f"missed palm {key} {d}: {error}")
                field.tofile(root / "maps" / str(side) / f"{key}-{d}.f32")
    (root / "rigs.json").write_text(json.dumps(registered, indent=2) + "\n")
    (root / "ids.txt").write_text("".join(k + "\n" for k in registered))


def read_image(path):
    from PIL import Image

    with Image.open(path) as image:
        if image.size != (192, 192) or image.mode not in ("RGB", "RGBA"):
            raise ValueError(f"unexpected render format: {path}")
        a = np.array(image.convert("RGBA"))
    return a


def anchor_stats(rest, bent, rig):
    delta = np.abs(rest.astype(int) - bent)
    changed = np.any(delta != 0, axis=-1)
    result = {}
    for key, radius in (("shoulder", 7), ("body", 12)):
        disk = norm(GRID - rig[key]) <= radius
        result[key] = int(changed[disk].sum())
        result[key + "_mae"] = float(delta[disk].mean())
        result[key + "_max"] = int(delta[disk].max())
    return result


def check_fields(root, key, rig, cache):
    mask = silhouette(cache, key)
    stored = (root / "masks" / f"{key}.bits").read_bytes()
    if np.packbits(mask).tobytes() != stored:
        raise ValueError(f"support mismatch for {key}")
    region = support(rig, mask)
    fields = {}
    for d in ANGLES:
        for side in SIDES:
            field = mapping(rig, d, side, region)
            if (
                field.tobytes()
                != (root / "maps" / str(side) / f"{key}-{d}.f32").read_bytes()
            ):
                raise ValueError(f"changed map {key} {d} {side}")
            if side == 192:
                fields[d] = field
    return mask, fields


def evaluate(root, key, model, rig, rest, mask, d, field):
    from qwen_image21_scene_connectivity_verify import motion
    from qwen_image21_scene_bend_folds import fold_candidates, sleeve_detail

    from PIL import Image

    directory = root / model
    control = np.rint(sample(rest[..., :3], field)).astype(np.uint8)
    # Diagnostic only. Never used in the render, registration or tracker.
    (directory / "control").mkdir(exist_ok=True)
    Image.fromarray(control).save(directory / "control" / f"{key}-{d}.png")
    sleeve = (norm(GRID - rig["elbow"]) <= 17) & (
        sample(mask[..., None], field)[..., 0] > 0.98
    )
    x, y = rig["elbow"]
    left, top = max(0, x - 24), max(0, y - 24)
    box = np.s_[top : y + 25, left : x + 25]
    valid = sleeve[box]
    moved = norm(field[box] - GRID[box]) >= 2
    eligible = int(ndi.binary_erosion(valid, iterations=5).sum())
    halo = ndi.binary_dilation(
        np.any(field != GRID, axis=-1), structure=np.ones((3, 3))
    )
    control_crop = control[box]
    # Measure how many frames have any line at the chosen contrast in the
    # transported control. A negative test on smooth black cloth is weak.
    baseline = fold_candidates(np.zeros_like(control_crop), control_crop, valid)
    faint_baseline = fold_candidates(
        np.zeros_like(control_crop), control_crop, valid, faint=True
    )
    result = {}
    for stage in STAGES:
        path = directory / stage / f"{key}-{d}.png"
        bent = read_image(path)
        if (
            d == 0
            and path.read_bytes() != (directory / "direct" / f"{key}.png").read_bytes()
        ):
            raise ValueError(f"nonidentity decode: {path}")
        outside = int(np.any(bent != rest, axis=-1)[~halo].sum())
        if stage == "final" and outside:
            raise ValueError(f"nonlocal final projection: {path}")
        tracker = motion(rest, bent, dict(rig, angle=radians(rig, d)))
        fold = fold_candidates(control_crop, bent[box][..., :3], valid)
        soft = fold_candidates(control_crop, bent[box][..., :3], valid, faint=True)
        for c in fold["candidates"] + soft["candidates"]:
            c["x"] += left
            c["y"] += top
        mae = (
            float(np.abs(control[sleeve].astype(int) - bent[sleeve][:, :3]).mean())
            if sleeve.any()
            else None
        )
        result[stage] = dict(
            **anchor_stats(rest, bent, rig),
            tracked=tracker["ok"],
            tracker=tracker,
            mae=mae,
            detail=sleeve_detail(control_crop, bent[box], valid, moved),
            alpha_min=int(bent[..., 3].min()),
            outside=outside,
            interior=eligible,
            fold=fold,
            soft=soft,
            soft_control=faint_baseline["count"],
            control_lines=baseline["count"],
        )
    return result


def summarize(records):
    def fixed(r):
        return not (r["shoulder"] or r["body"])

    def median(k):
        values = [r[k] for r in records if r[k] is not None]
        return float(np.median(values)) if values else None

    return dict(
        n=len(records),
        tracked=sum(r["tracked"] for r in records),
        shoulder_exact=sum(not r["shoulder"] for r in records),
        body_exact=sum(not r["body"] for r in records),
        fixed=sum(map(fixed, records)),
        joint=sum(fixed(r) and r["tracked"] for r in records),
        median_shoulder_mae=median("shoulder_mae"),
        median_body_mae=median("body_mae"),
        worst_pin_delta=max(max(r["shoulder_max"], r["body_max"]) for r in records),
        median_outside=median("outside"),
        median_elbow_mae=median("mae"),
        textured=sum(r["detail"] is not None for r in records),
        median_detail=median("detail"),
        tested=sum(r["interior"] >= 8 for r in records),
        median_interior=median("interior"),
        control_with_lines=sum(r["control_lines"] > 0 for r in records),
        soft_control=sum(r["soft_control"] > 0 for r in records),
        soft_proposed=sum(bool(r["soft"]["count"]) for r in records),
        soft_tracked=sum(bool(r["soft"]["count"]) and r["tracked"] for r in records),
        proposed=sum(bool(r["fold"]["count"]) for r in records),
        proposed_and_tracked=sum(
            bool(r["fold"]["count"]) and r["tracked"] for r in records
        ),
    )


def score(root, cache):
    registered = rigs()
    if (
        registered != json.loads((root / "rigs.json").read_text())
        or list(registered) != (root / "ids.txt").read_text().splitlines()
    ):
        raise ValueError("pose list mismatch")
    results = {}
    for key, rig in registered.items():
        mask, fields = check_fields(root, key, rig, cache)
        results[key] = {}
        for model in MODELS:
            rest = read_image(root / model / "direct" / f"{key}.png")
            if not np.array_equal(
                rest, read_image(cache / "control" / model / f"{key}.png")
            ):
                raise ValueError(f"direct decode mismatch {key} {model}")
            results[key][model] = {
                str(d): evaluate(root, key, model, rig, rest, mask, d, fields[d])
                for d in ANGLES
            }
    scores = {}
    for group, keys in [
        ("primary", [k for k in registered if k != "ninja22_072"]),
        ("stress", ["ninja22_072"]),
    ]:
        scores[group] = {}
        for m in MODELS:
            scores[group][m] = {}
            for stage in STAGES:
                scores[group][m][stage] = {
                    str(angle): summarize(
                        [
                            results[k][m][str(d)][stage]
                            for k in keys
                            for d in ANGLES[1:]
                            if angle in (d, "all")
                        ]
                    )
                    for angle in (*ANGLES[1:], "all")
                }
                print(group, m, stage, scores[group][m][stage]["all"])
    report = dict(ids=list(registered), rigs=registered, results=results)
    for filename, data in [("assessment", report), ("score", scores)]:
        (root / (filename + ".json")).write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n"
        )
    template = (
        Path(__file__)
        .with_name("qwen_image21_scene_bend_depth_gallery.html")
        .read_text()
    )
    payload = json.dumps(report, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    (root / "comparison.html").write_text(template.replace("/*REPORT*/null", payload))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "score"])
    parser.add_argument("root", type=Path)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.root, args.cache)
    else:
        score(args.root, args.cache)


if __name__ == "__main__":
    main()
