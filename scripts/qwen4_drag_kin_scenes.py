"""Independent procedural training scenes for planar kinematics."""

import cv2
import numpy as np


def make_training(kind, index, split):
    """Render an RGB scene and sample its ownership at vision patch centers."""
    if kind not in range(4) or index < 0 or split not in ("train", "val"):
        raise ValueError("invalid kind, index or split")
    rng = np.random.default_rng(
        np.random.SeedSequence([620419, int(split == "val"), kind, index])
    )
    yy, xx = np.mgrid[:512, :512]
    bg = rng.uniform(24, 155, 3)
    gradient = rng.uniform(-24, 24) * (xx - 256) / 256
    noise = rng.normal(0, rng.uniform(1, 4), (512, 512))
    image = np.clip(bg + (gradient + noise)[..., None], 0, 255).astype(np.uint8)
    owner = np.zeros((512, 512), np.int32)
    theta = rng.uniform(-np.pi, np.pi)
    c, s = np.cos(theta), np.sin(theta)
    rotation = np.array([[c, s], [-s, c]])
    origin = np.array([256.0, 256.0]) + rng.uniform(-35, 35, 2)

    def world(p):
        return np.asarray(p, dtype=float) @ rotation + origin

    def polygon(points):
        mask = np.zeros((512, 512), np.uint8)
        cv2.fillPoly(mask, [np.rint(world(points)).astype(np.int32)], 1)
        return mask

    def disk(p, radius):
        mask = np.zeros((512, 512), np.uint8)
        cv2.circle(mask, tuple(np.rint(world(p)).astype(int)), int(radius), 1, -1)
        return mask

    def paint(mask, ident, color):
        selected = mask != 0
        owner[selected] = ident
        image[selected] = np.clip(color, 0, 255).astype(np.uint8)

    def color():
        # Require contrast against the background in at least one channel.
        for _ in range(30):
            value = rng.uniform(15, 245, 3)
            if np.linalg.norm(value - bg) > 90:
                return value
        return 255 - bg

    moving, fixed = color(), color()
    # Background marks remain outside the kinematic ownership map.
    for _ in range(rng.integers(2, 6)):
        x, y = rng.integers(12, 500, 2)
        cv2.line(
            image,
            (int(x), int(y)),
            (int(x + rng.integers(-18, 19)), int(y + rng.integers(-18, 19))),
            tuple(map(int, np.clip(bg + rng.uniform(-18, 18), 0, 255))),
            3,
        )
    joints = np.zeros((3, 2), np.float32)
    if kind == 0:
        # Irregular lobed tile, with an independently varied outline.
        angles = np.linspace(0, 2 * np.pi, 12, endpoint=False)
        radii = rng.uniform(0.74, 1.12, 12)
        outline = (
            np.column_stack((np.cos(angles) * 105, np.sin(angles) * 82))
            * radii[:, None]
        )
        paint(polygon(outline), 1, moving)
        if index % 3 != 0:
            # A visible opening and a second exposed background region.
            hole = disk(
                [rng.uniform(-18, 18), rng.uniform(-12, 12)], rng.uniform(14, 23)
            )
            selected = hole != 0
            owner[selected] = 0
            image[selected] = np.clip(
                bg + (gradient + noise)[selected, None], 0, 255
            ).astype(np.uint8)
        desired = world([[-45, 0], [45, 0]])
    elif kind == 1:
        pivot = np.array([rng.uniform(-40, 40), 0.0])
        length = rng.uniform(110, 155)
        width = rng.uniform(19, 31)
        paint(
            polygon(
                [
                    [-length, -width],
                    [length - 20, -width * 0.7],
                    [length, width * 0.4],
                    [length - 22, width],
                    [-length, width * 0.65],
                ]
            ),
            1,
            moving,
        )
        paint(polygon(pivot + [[-32, 33], [34, 33], [9, -18], [-9, -18]]), 20, fixed)
        paint(disk(pivot, 13), 20, fixed * 0.72)
        joints[0] = world(pivot)
        desired = world([[-length * 0.72, 0], [length * 0.72, 0]])
    elif kind == 2:
        extent = rng.uniform(125, 155)
        pos = rng.uniform(-extent * 0.43, extent * 0.43)
        paint(
            polygon([[-extent, -8], [extent, -8], [extent, 8], [-extent, 8]]), 20, fixed
        )
        for end in (-extent, extent):
            paint(
                polygon([[end - 7, -27], [end + 7, -27], [end + 7, 27], [end - 7, 27]]),
                20,
                fixed,
            )
        paint(
            polygon(
                [
                    [pos - 31, -34],
                    [pos + 26, -34],
                    [pos + 38, -15],
                    [pos + 38, 25],
                    [pos - 30, 34],
                    [pos - 38, 12],
                ]
            ),
            1,
            moving,
        )
        joints[:] = world([[-extent + 40, 0], [extent - 40, 0], [pos, 0]])
        desired = world([[pos, -20], [pos, 20]])
    else:
        root = np.array([-100.0, rng.uniform(-22, 22)])
        elbow = root + np.array(
            [rng.uniform(65, 100), rng.uniform(35, 80) * rng.choice([-1, 1])]
        )
        tip = elbow + np.array([rng.uniform(70, 100), rng.uniform(-45, 45)])

        def link(a, b, width, ident, shade):
            delta = b - a
            normal = np.array([-delta[1], delta[0]]) / np.linalg.norm(delta) * width
            paint(
                polygon([a - normal, b - normal * 0.75, b + normal * 0.75, a + normal]),
                ident,
                shade,
            )
            paint(disk(b, width * 0.8), ident, shade)

        link(root, elbow, 18, 1, moving)
        link(elbow, tip, 17, 2, np.minimum(255, moving * 0.8 + 35))
        paint(disk(root, 22), 20, fixed)
        joints[:] = world([root, elbow, tip])
        desired = world([elbow * 0.65 + tip * 0.35, tip])
    grid = np.arange(32) * 16 + 7.5
    pixel = np.rint(grid).astype(int)
    parts = owner[np.ix_(pixel, pixel)]
    gx, gy = np.meshgrid(grid, grid)
    xy = np.stack([gx, gy], axis=-1)
    candidates = np.argwhere(parts == (2 if kind == 3 else 1))
    coords = xy[candidates[:, 0], candidates[:, 1]]
    points = []
    for target in desired:
        distances = np.linalg.norm(coords - target, axis=1)
        if points:
            distances = np.where(
                np.linalg.norm(coords - points[0], axis=1) >= 24, distances, np.inf
            )
        if not len(distances) or not np.isfinite(distances.min()):
            raise RuntimeError("scene lacks two mobile patches")
        points.append(coords[np.argmin(distances)])
    return dict(
        image=image, part_ids=parts, joints=joints, point=np.asarray(points, np.float32)
    )


def crowded(kind, index, split):
    """Clutter, texture and variable handles. No v27 images or sprite assets."""
    rng = np.random.default_rng([98314, int(split == "val"), kind, index])
    scene = make_training(kind, index + 10000, split)
    image = scene["image"]
    parts = scene["part_ids"]
    grid = np.arange(32) * 16 + 8

    def colors():
        return tuple(map(int, rng.integers(10, 246, 3)))

    def texture(side):
        coarse = rng.uniform(-1, 1, (side, side, 3)).astype(np.float32)
        return cv2.resize(coarse, (512, 512), interpolation=cv2.INTER_CUBIC)

    def shape(center, radius, style):
        mask = np.zeros((512, 512), np.uint8)
        angle = rng.uniform(0, 180)
        if style == 0:
            poly = cv2.boxPoints(
                (tuple(map(float, center)), tuple(map(float, radius * 2)), angle)
            )
            cv2.fillConvexPoly(mask, np.rint(poly).astype(np.int32), 1)
        elif style == 1:
            cv2.ellipse(mask, tuple(center), tuple(radius), angle, 0, 360, 1, -1)
        else:
            t = np.arange(16) * np.pi / 8
            outline = center + np.stack(
                (np.cos(t), np.sin(t)), 1
            ) * radius * rng.uniform(0.42, 1.1, (16, 1))
            cv2.fillPoly(mask, [np.rint(outline).astype(np.int32)], 1)
        return mask

    if kind == 0:
        image[:] = colors()
        # Both tiles can be selected in principle. The click identifies the
        # foreground tile and the other visible tile must remain still.
        centers = np.array([[135, 265], [377, 247]]) + rng.integers(-35, 36, (2, 2))
        if index % 2:
            centers = centers[:, ::-1]
        if rng.random() < 0.5:
            centers = centers[::-1]
        for center in centers:
            radius = rng.integers(53, 105, 2)
            target = shape(center, radius, int(rng.integers(3)))
            rgba = np.full_like(image, colors())
            for _ in range(16):
                p = tuple(center + rng.integers(-55, 56, 2))
                if rng.random() < 0.5:
                    cv2.circle(rgba, p, int(rng.integers(4, 38)), colors(), -1)
                else:
                    cv2.line(
                        rgba,
                        p,
                        tuple(center + rng.integers(-86, 87, 2)),
                        colors(),
                        int(rng.integers(2, 11)),
                    )
            image[target > 0] = rgba[target > 0]
        parts[:] = target[np.ix_(grid, grid)]
        xy = np.argwhere(parts == 1)[:, ::-1] * 16 + 7.5
        a = xy[rng.integers(len(xy))]
        b = xy[np.linalg.norm(xy - a, axis=1).argmax()]
        scene["point"][:] = [a, b]
    else:
        # Stationary clutter stays clear of the mechanism including its pins.
        for _ in range(4):
            center = rng.integers(5, 508, 2)
            if np.linalg.norm(center - 256) > 242:
                mask = shape(center, rng.integers(15, 43, 2), int(rng.integers(3)))
                mask[96:416, 96:416] = 0
                mask[:] = mask & (
                    cv2.resize(
                        (parts == 0).astype(np.uint8),
                        (512, 512),
                        interpolation=cv2.INTER_NEAREST,
                    )
                )
                image[mask > 0] = colors()
        if kind == 3:
            for p in scene["joints"]:
                cv2.circle(
                    image,
                    tuple(np.rint(p).astype(int)),
                    int(rng.integers(4, 12)),
                    colors(),
                    -1,
                )
            tip = scene["joints"][2]
            xy = np.argwhere(parts == 2)[:, ::-1] * 16 + 7.5
            scene["point"][0] = xy[np.linalg.norm(xy - tip, axis=1).argmin()]
    noisy = image + texture(5) * rng.uniform(5, 45) + texture(37) * rng.uniform(4, 32)
    scene["image"] = np.clip(noisy, 0, 255).astype(np.uint8)
    return scene
