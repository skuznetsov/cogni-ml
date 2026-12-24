"""Procedural bodice ownership scenes with paired seam visibility controls."""

import argparse
import hashlib
from io import BytesIO
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image

from scene_pivot_trace import save


CUTS = {
    "halter": ([96, 256, 416], [112, 256, 400], "train"),
    "puff": ([112, 256, 400], [80, 240, 416], "train"),
    "wrap": ([96, 240, 400], [112, 272, 416], "test"),
    "boat": ([112, 272, 416], [96, 240, 400], "test"),
}
BACKGROUNDS = {"train": ("wood", "knit"), "test": ("brick", "tile")}
SEEDS = {"wood": 71, "knit": 113, "brick": 197, "tile": 239}
PANEL = (192, 320)


def assignments(seed):
    """One randomized bijection for each missing top/slot pair and three controls."""
    rng = np.random.default_rng(seed)
    result = []
    for missing_top, missing_slot in product(range(3), repeat=2):
        remaining = [i for i in range(3) if i != missing_slot]
        rng.shuffle(remaining)
        truth = [-1] * 3
        for top, slot in zip((i for i in range(3) if i != missing_top), remaining):
            truth[top] = slot
        result.append(truth)
    order = rng.permutation(3).tolist()
    for shift in range(3):
        result.append(order[shift:] + order[:shift])
    rng.shuffle(result)
    return result


def texture(name):
    """Generate a fixed background, independent of garment ownership."""
    y, x = np.indices((512, 512), dtype=np.float32)
    noise = np.random.default_rng(SEEDS[name]).normal(0, 2.2, x.shape)
    if name == "wood":
        grain = np.sin(y * 0.46 + 2.4 * np.sin(x / 37) + np.sin(x / 12))
        grain += 0.55 * np.sin(y * 1.7 + 4 * np.sin(x / 89))
        seams = np.minimum(y % 76, 76 - y % 76) < 2
        value = 10 * grain + noise - 24 * seams
        base = [158, 113, 77]
        tint = [1.0, 0.8, 0.55]
    elif name == "knit":
        row = np.floor(y / 9)
        xx = (x + (row % 2) * 5) % 10 - 5
        yy = y % 9
        loops = np.cos((np.abs(xx) - 3 + yy * 0.37) * 2.2)
        value = 12 * loops + 4 * np.cos(y * 1.4) + noise
        base = [122, 143, 139]
        tint = [0.9, 1, 1]
    elif name == "brick":
        row = np.floor(y / 38)
        xx = (x + (row % 2) * 43) % 86
        yy = y % 38
        mortar = (xx < 3) | (yy < 3)
        block = np.sin(np.floor((x + (row % 2) * 43) / 86) * 9 + row * 7)
        value = 7 * block + 4 * np.sin(x / 3 + y / 2) + noise + 26 * mortar
        base = [146, 91, 73]
        tint = [1, 1, 0.95]
    elif name == "tile":
        xx, yy = (x % 48) - 24, (y % 48) - 24
        radius = np.sqrt(xx * xx + yy * yy)
        angle = np.arctan2(yy, xx)
        ornament = np.cos(6 * angle) * np.cos(radius * 0.34)
        grout = (np.abs(xx) > 22) | (np.abs(yy) > 22)
        value = 15 * ornament + noise - 22 * grout
        base = [112, 133, 153]
        tint = [1, 0.9, 0.7]
    else:
        raise ValueError(name)
    return np.clip(np.array(base) + value[..., None] * tint, 0, 255).astype(np.uint8)


def cloth(local_x, y, edge, width):
    """Red printed cotton with staggered dots, folds, and narrow edge piping."""
    fold = 12 * np.cos(local_x * 0.30 + 1.4 * np.sin(y / 30))
    fold += 7 * np.cos(local_x * 0.12 - y / 24)
    shade = fold - 18 * np.minimum(np.abs(local_x) / np.maximum(width, 1), 1) ** 2
    row = np.floor(y / 11)
    dx = (local_x + (row % 2) * 6 + 6) % 12 - 6
    dy = y % 11 - 5.5
    dots = np.clip(2.25 - np.sqrt(dx * dx + dy * dy), 0, 1)[..., None]
    color = np.array([172, 32, 47]) + shade[..., None] * [1, 0.58, 0.65]
    color = color * (1 - dots) + np.array([249, 205, 168]) * dots
    piping = (edge < 1.8)[..., None]
    return np.clip(np.where(piping, [112, 22, 35], color), 0, 255).astype(np.uint8)


def upper_shape(cut, local_x, y):
    """Return the silhouette and its edge distance for each cut."""
    ax = np.abs(local_x)
    # The fitted waist sits below the panel edge.
    tailoring = {
        "halter": [27, 24, 21, 21],
        "puff": [35, 32, 30, 27],
        "wrap": [30, 26, 23, 22],
        "boat": [36, 34, 32, 29],
    }
    width = np.interp(
        y,
        [0, 35, 65, 100, 128, 145, 160, 205],
        [30, 30, 35, 34, *tailoring[cut]],
    )
    body = (y >= 38) & (ax <= width)
    if cut == "halter":
        neck = (y < 65) & (ax < np.maximum(0, 17 - (y - 38) * 0.55))
        straps = (y >= 15) & (y < 54) & (np.abs(ax - (13 + (y - 15) * 0.35)) < 5)
        body = (body & ~neck) | straps
    elif cut == "puff":
        neck = (y < 61) & (ax < 16 * np.sqrt(np.clip((61 - y) / 23, 0, 1)))
        sleeves = ((ax - 40) / 16) ** 2 + ((y - 57) / 22) ** 2 <= 1
        body = (body & ~neck) | sleeves
    elif cut == "wrap":
        neck = (y < 76) & (ax < np.maximum(0, (76 - y) * 0.55))
        sleeves = ((ax - 37) / 13) ** 2 + ((y - 58) / 18) ** 2 <= 1
        body = (body & ~neck) | sleeves
        body &= ~((y < 100) & (np.abs(local_x - (y - 79) * 0.62) < 1.2) & (y > 76))
    elif cut == "boat":
        neck = (y < 49) & (ax < 25) & (y < 49 - 5 * (ax / 25) ** 2)
        sleeves = ((ax - 38) / 17) ** 2 + ((y - 50) / 14) ** 2 <= 1
        body = (body & ~neck) | sleeves
    else:
        raise ValueError(cut)
    edge = np.maximum(0, width - ax)
    return body, edge, width


def render(cut, background, truth, condition, drift=0, *, route_dx=None, quintic=False):
    """Render only the observed scene. No clear or background-reference image is saved."""
    tops, skirts, _ = CUTS[cut]
    out = background.copy()
    y, x = np.indices((192, 512), dtype=np.float32)
    onset = 192 if condition == "late" else 160
    t = np.clip((y - onset) / (320 - onset), 0, 1)
    ease = t * t * (3 - 2 * t)
    for i, origin in enumerate(tops):
        slot = truth[i]
        end = skirts[slot] if slot >= 0 else origin
        dx = end - origin if route_dx is None else route_dx[i]
        center = origin + dx * ease
        shift = drift[i] if isinstance(drift, tuple) else drift
        if shift:
            # A bend at the lip can be shared or local. It can relax
            # behind the panel without changing any of the lower endpoints.
            u = np.clip((y - 160) / 31, 0, 1)
            curve = u**3 * (10 + u * (6 * u - 15)) if quintic else u * u * (3 - 2 * u)
            center += shift * curve
        local = x - center
        body, edge, width = upper_shape(cut, local, y)
        if slot < 0 and condition == "visible":
            body &= y < {"halter": 172, "puff": 180, "wrap": 175, "boat": 178}[cut] + (i % 2) * 2
        elif condition not in ("hidden", "visible", "late"):
            raise ValueError(condition)
        color = cloth(local, y, edge, width)
        out[:192][body] = color[body]

    # The opaque panel covers every route. Its pixels carry no assignment information.
    py, px = np.indices((128, 512), dtype=np.float32)
    weave = 3 * np.sin(px * 1.4) + 2 * np.cos(py * 1.6)
    panel = np.array([54, 69, 83]) + weave[..., None]
    panel[:3] += 26
    panel[-3:] -= 14
    out[192:320] = np.clip(panel, 0, 255).astype(np.uint8)

    y, x = np.indices((192, 512), dtype=np.float32)
    y += 320
    for slot in sorted(set(truth) - {-1}):
        local = x - skirts[slot]
        width = 24 + (y - 320) * 0.245 + 2 * np.sin((y - 320) / 25)
        hem = 495 - 3 * np.cos(local / 13)
        body = (np.abs(local) <= width) & (y <= hem)
        color = cloth(local, y, width - np.abs(local), width)
        out[320:][body] = color[body]
    return out


def upper_crop(rgb):
    """Reflect the observed upper scene and panel, excluding the skirts."""
    return np.concatenate((rgb[:256], rgb[:256][::-1]), axis=0)


def fixtures(root: Path, *, late=False, sway=False):
    """Write paired observations and upper-only views, deduplicated by content."""
    if late and sway:
        raise ValueError("Separate the late and sway controls")
    (root / "frames").mkdir(parents=True)
    info = dict(images={}, cases={})
    pixels_to_id = {}

    def store(rgb):
        pixel_hash = hashlib.sha256(rgb.tobytes()).hexdigest()
        if pixel_hash in pixels_to_id:
            return pixels_to_id[pixel_hash]
        data = BytesIO()
        Image.fromarray(rgb).save(data, format="PNG", compress_level=1)
        blob = data.getvalue()
        image_hash = hashlib.sha256(blob).hexdigest()
        key = "img-" + image_hash
        (root / "frames" / (key + ".png")).write_bytes(blob)
        info["images"][key] = image_hash
        pixels_to_id[pixel_hash] = key
        return key

    for cut_index, (cut, (tops, skirts, split)) in enumerate(CUTS.items()):
        if (late or sway) and split != "test":
            continue
        for background in BACKGROUNDS[split]:
            bg = texture(background)
            seed = 1009 + cut_index * 101 + SEEDS[background]
            for index, truth in enumerate(assignments(seed)):
                pair = f"{cut}-{background}-{index:02d}"
                conditions = ("hidden", "visible")
                if late or sway:
                    conditions = ("late",) if late else ("sway",)
                for condition in conditions:
                    drift = 0
                    if sway:
                        drift = 8 if (cut == "wrap") == (background == "tile") else -8
                    rgb = render(cut, bg, truth, "hidden" if sway else condition, drift)
                    image = store(rgb) if not sway else None
                    upper = store(upper_crop(rgb))
                    key = f"{pair}-{condition}"
                    info["cases"][key] = dict(
                        frame=f"frames/{image or upper}.png",
                        image=image,
                        upper=upper,
                        cut=cut,
                        background=background,
                        split=split,
                        condition=condition,
                        truth=truth,
                        tops=[[x, 160] for x in tops],
                        skirts=[[x, 368] for x in skirts],
                        pair=pair,
                    )
    save(root / "design.json", info)
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--late", action="store_true", help="render the late-bend test control")
    parser.add_argument("--sway", action="store_true", help="upper-only common bend control")
    args = parser.parse_args()
    fixtures(args.root, late=args.late, sway=args.sway)
