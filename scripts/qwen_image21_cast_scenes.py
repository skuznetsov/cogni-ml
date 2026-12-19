"""Render paired, controlled orthographic scenes for cast-shadow experiments.

Coordinates are image pixels, with z pointing toward the camera. The offset
is the displacement of a ray at the receiver plane from the sphere center.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

SIZE = 192
DEPTH = 65.0
PALETTE = np.array([[0.86, 0.30, 0.16], [0.12, 0.57, 0.72],
                    [0.73, 0.32, 0.65], [0.25, 0.68, 0.42],
                    [0.92, 0.62, 0.16], [0.38, 0.36, 0.78]])


def unit(v):
    return np.asarray(v, dtype=float) / np.linalg.norm(v)


def rounded_box(x, y, left, top, right, bottom, corner):
    qx = np.abs(x - (left + right) / 2) - (right - left) / 2 + corner
    qy = np.abs(y - (top + bottom) / 2) - (bottom - top) / 2 + corner
    return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - corner


def render(scene, center):
    rng = np.random.default_rng(scene["texture_seed"])
    y, x = np.mgrid[0:SIZE, 0:SIZE].astype(float)
    x += 0.5
    y += 0.5
    mirror = scene["mirror"]
    dx, dy = scene["offset"]  # canonical positive horizontal displacement
    light = unit([-dx, -dy, DEPTH])
    # A restrained, directional wood grain on the table.
    angle = scene["grain_angle"]
    u = x * np.cos(angle) + y * np.sin(angle)
    v = -x * np.sin(angle) + y * np.cos(angle)
    grain = (np.sin(v * 0.49 + 1.8 * np.sin(u * 0.039)) * 0.021
             + np.sin(v * 1.73 + 1.1 * np.sin(u * 0.07)) * 0.009
             + rng.normal(0, 0.006, x.shape))
    table = np.asarray(scene["table"])[None, None, :] * (0.93 + 0.10 * x[..., None] / SIZE)
    table = np.clip(table + grain[..., None], 0, 1)
    left, top, right, bottom = scene["box"]
    corner = scene["corner"]
    sdf = rounded_box(x, y, left, top, right, bottom, corner)
    # Contact and cast shading of the stationary slab.
    height = scene["height"]
    shifted = rounded_box(x - dx * height / DEPTH, y - dy * height / DEPTH,
                          left, top, right, bottom, corner)
    shade = np.maximum(0.27 * np.exp(-np.maximum(shifted, 0) / 2.7),
                       0.25 * np.exp(-np.maximum(sdf, 0) / 1.8))
    base = table * (1 - shade[..., None])
    bevel = scene["bevel"]
    inside = sdf <= 0
    face = sdf <= -bevel
    # Directional bevel normals from the rounded rectangle distance field.
    gx = (rounded_box(x + 0.1, y, left, top, right, bottom, corner) -
          rounded_box(x - 0.1, y, left, top, right, bottom, corner)) / 0.2
    gy = (rounded_box(x, y + 0.1, left, top, right, bottom, corner) -
          rounded_box(x, y - 0.1, left, top, right, bottom, corner)) / 0.2
    edge_light = np.clip(0.57 + 0.33 * (gx * light[0] + gy * light[1]) + 0.17 * light[2], 0.28, 1.1)
    material = np.asarray(scene["tile"])
    fleck = rng.normal(0, 0.008, x.shape) + 0.012 * np.sin(x * 0.16 + np.sin(y * 0.12))
    top_rgb = np.clip(material[None, None, :] + fleck[..., None], 0, 1)
    slab = top_rgb * edge_light[..., None]
    base = np.where(inside[..., None], slab, base)
    base = np.where(face[..., None], top_rgb, base)
    clean = base.copy()
    cx, cy = center
    radius = scene["radius"]
    sx = (x - cx) / radius
    sy = (y - cy) / radius
    rr = sx * sx + sy * sy
    nz = np.sqrt(np.maximum(0, 1 - rr))
    diffuse = np.maximum(0, sx * light[0] + sy * light[1] + nz * light[2])
    halfway = unit(light + np.array([0., 0., 1.]))
    spec = np.maximum(0, sx * halfway[0] + sy * halfway[1] + nz * halfway[2]) ** 38
    rim = (1 - nz) ** 3
    sphere = np.asarray(scene["sphere"])[None, None, :] * (0.30 + 0.72 * diffuse[..., None])
    sphere += 0.72 * spec[..., None] + 0.10 * rim[..., None]
    # One-pixel analytic edge coverage.
    coverage = np.clip((1 - np.sqrt(rr)) * radius + 0.5, 0, 1)
    clean = clean * (1 - coverage[..., None]) + np.clip(sphere, 0, 1) * coverage[..., None]
    # Sample a disk of light directions. Intersect each receiver-to-light ray
    # with the sphere. The source-plane displacement determines penumbra.
    opacity = np.zeros_like(x)
    for k in range(49):
        theta = k * 2.399963229728653
        rad = 5.5 * np.sqrt((k + 0.5) / 49)
        ox, oy = dx + rad * np.cos(theta), dy + rad * np.sin(theta)
        direction = unit([-ox, -oy, DEPTH])
        # Ray origin at the top plane, sphere center at z=DEPTH.
        vx, vy, vz = cx - x, cy - y, DEPTH
        t = vx * direction[0] + vy * direction[1] + vz * direction[2]
        dist2 = vx * vx + vy * vy + vz * vz - t * t
        opacity += ((t > 0) & (dist2 < radius * radius)) / 49
    opacity *= face
    # Shadow attenuates direct light while retaining ambient illumination.
    lit = clean * (1 - 0.66 * opacity[..., None])
    if mirror:
        clean, lit, face, opacity = (a[:, ::-1].copy() for a in (clean, lit, face, opacity))
    def rgb(a):
        return Image.fromarray(np.uint8(np.clip(a * 255 + 0.5, 0, 255)), "RGB")
    return rgb(clean), rgb(lit), Image.fromarray(np.uint8(face) * 255, "L"), Image.fromarray(np.uint8(opacity * 255 + 0.5), "L")


def make_scene(rng):
    mirror = bool(rng.integers(2))
    dx = float(rng.uniform(75, 100))
    dy = float(rng.uniform(-25, 25))
    radius = float(rng.uniform(14, 21))
    # Separate the two footprints vertically. The bevel may clip a penumbra.
    cx = float(rng.uniform(34, 49))
    lo = max(32., 12 + radius + 3 - dy)
    hi = min(160., 180 - radius - 3 - dy)
    gap = min(76., (hi - lo) * 0.68)
    first = float(rng.uniform(lo, hi - gap))
    ys = [first, first + gap]
    if rng.integers(2):
        ys.reverse()
    xs = [cx, cx + float(rng.uniform(-2, 2))]
    # Keep the projected center at least one sphere radius from the nominal edge.
    xs = [min(176 - radius - dx, max(82 + radius - dx, q)) for q in xs]
    tile = np.array([0.63, 0.72, 0.69]) * rng.uniform(0.85, 1.12, 3)
    scene = dict(mirror=mirror, offset=[dx, dy], radius=radius,
                 box=[float(rng.uniform(79, 83)), float(rng.uniform(8, 11)),
                      float(rng.uniform(181, 185)), float(rng.uniform(181, 185))],
                 corner=float(rng.uniform(5, 9)), bevel=float(rng.uniform(2, 3.5)),
                 height=float(rng.uniform(7, 11)), tile=np.clip(tile, 0, 1).tolist(),
                 table=(np.array([0.55, 0.38, 0.25]) * rng.uniform(0.84, 1.13, 3)).tolist(),
                 sphere=np.clip(PALETTE[int(rng.integers(len(PALETTE)))] * rng.uniform(0.9, 1.1), 0, 1).tolist(),
                 grain_angle=float(rng.uniform(-0.4, 0.4)), texture_seed=int(rng.integers(2**32)))
    return scene, list(zip(xs, ys))


def generate(root, counts=(96, 12, 20), seed=210121):
    root = Path(root)
    (root / "frames").mkdir(parents=True, exist_ok=True)
    (root / "masks").mkdir(parents=True, exist_ok=True)
    rows = []
    for split, stream, count in zip(("train", "val", "test"), np.random.SeedSequence(seed).spawn(3), counts):
        rng = np.random.default_rng(stream)
        for i in range(count):
            pair = f"{split[0]}{i:03d}" if split != "test" else f"e{i:03d}"
            scene, centers = make_scene(rng)
            for pos, center in zip("ab", centers):
                key = pair + pos
                clean, lit, receiver, shadow = render(scene, center)
                for folder, suffix, image in (("frames", "clean", clean), ("frames", "lit", lit),
                                               ("masks", "receiver", receiver), ("masks", "shadow", shadow)):
                    image.save(root / folder / f"{key}_{suffix}.png")
                dx, dy = scene["offset"]
                if scene["mirror"]:
                    dx = -dx
                rows.append(dict(key=key, pair=pair, pos=pos, split=split,
                                 offset=[dx, dy], center=[SIZE - center[0] if scene["mirror"] else center[0], center[1]],
                                 radius=scene["radius"]))
            # Publish complete pairs only in the manifest.
            temp = root / "rows.json.tmp"
            temp.write_text(json.dumps(rows, indent=2) + "\n")
            temp.replace(root / "rows.json")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    generate(args.root)
