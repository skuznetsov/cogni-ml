"""Procedural source-only 2D drag scenes. Flow is sampled at source patch centers."""

import cv2
import numpy as np

CATEGORIES = ("rigid", "hinge", "chain", "cloth")
_GRID = np.arange(32, dtype=np.float32) * 16 + 7.5
_X, _Y = np.meshgrid(_GRID, _GRID)
_XY = np.stack((_X, _Y), axis=-1)
# Distinct silhouettes and connectivity for held-out evaluation.
_FAMILIES = {
    "rigid": (("hex", "capsule", "cross"), ("notched", "arrow", "fork")),
    "hinge": (("bar", "sector", "paddle"), ("elbow", "fan", "fork")),
    "chain": (("straight", "arc", "zig"), ("loop", "wave", "hook")),
    "cloth": (("rectangle", "trapezoid", "diamond"), ("banner", "pentagon", "scallop")),
}


def _rotate(v, angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.asarray(v) @ np.array([[c, s], [-s, c]])


def _poly(mask, vertices, value=1):
    cv2.fillPoly(mask, [np.rint(vertices).astype(np.int32)], value)


def _disk(mask, center, radius, value=1):
    cv2.circle(mask, tuple(np.rint(center).astype(int)), int(radius), value, -1)


def _shape(name):
    shapes = {
        "hex": [(-105, 0), (-60, -68), (60, -68), (105, 0), (60, 68), (-60, 68)],
        "capsule": [
            (-105, -30),
            (-75, -55),
            (75, -55),
            (105, -30),
            (105, 30),
            (75, 55),
            (-75, 55),
            (-105, 30),
        ],
        "cross": [
            (-35, -95),
            (35, -95),
            (35, -35),
            (95, -35),
            (95, 35),
            (35, 35),
            (35, 95),
            (-35, 95),
            (-35, 35),
            (-95, 35),
            (-95, -35),
            (-35, -35),
        ],
        "notched": [
            (-105, -80),
            (105, -80),
            (105, 80),
            (10, 80),
            (10, 30),
            (-40, 30),
            (-40, 80),
            (-105, 80),
        ],
        "arrow": [
            (-110, -40),
            (5, -40),
            (5, -90),
            (110, 0),
            (5, 90),
            (5, 40),
            (-110, 40),
        ],
        "fork": [
            (-100, -85),
            (100, -85),
            (100, -35),
            (-10, -35),
            (-10, 35),
            (100, 35),
            (100, 85),
            (-100, 85),
        ],
    }
    return np.array(shapes[name], dtype=float)


def _fabrik(joints, target):
    lengths = np.linalg.norm(np.diff(joints, axis=0), axis=1)
    q = joints.copy()
    root = q[0].copy()
    if np.linalg.norm(target - root) >= lengths.sum():
        direction = target - root
        direction /= max(np.linalg.norm(direction), 1e-9)
        return root + np.r_[0, np.cumsum(lengths)][:, None] * direction
    for _ in range(16):
        q[-1] = target
        for i in range(len(q) - 2, -1, -1):
            d = q[i] - q[i + 1]
            q[i] = q[i + 1] + d * lengths[i] / max(np.linalg.norm(d), 1e-9)
        q[0] = root
        for i in range(1, len(q)):
            d = q[i] - q[i - 1]
            q[i] = q[i - 1] + d * lengths[i - 1] / max(np.linalg.norm(d), 1e-9)
    return q


def make_scene(category: str, split: str, index: int, gestures: int = 4) -> dict:
    if category not in CATEGORIES or split not in ("train", "val", "test"):
        raise ValueError("invalid category or split")
    if index < 0 or gestures < 1:
        raise ValueError("index must be nonnegative and gestures positive")
    seed = np.random.SeedSequence(
        [
            40271,
            CATEGORIES.index(category),
            ("train", "val", "test").index(split),
            index,
        ]
    )
    rng = np.random.default_rng(seed)
    families = _FAMILIES[category][int(split == "test")]
    template = families[index % len(families)].strip()
    angle = rng.uniform(-np.pi, np.pi)
    center = np.array([256, 256]) + rng.uniform(-65, 65, 2)
    scale = rng.uniform(0.87, 1.12)

    def world(p):
        return center + _rotate(np.asarray(p) * scale, angle)

    bg = rng.integers(32, 82, 3)
    image = np.empty((512, 512, 3), np.uint8)
    image[:] = bg
    # Subtle background variation and unrelated stationary objects.
    noise = rng.normal(0, 2, (512, 512, 1))
    image[:] = np.clip(image.astype(float) + noise, 0, 255).astype(np.uint8)
    for pos in ((55, 55), (455, 455)):
        m = np.zeros((512, 512), np.uint8)
        x, y = np.array(pos) + rng.integers(-12, 13, 2)
        _poly(
            m, [(x - 26, y - 16), (x + 17, y - 24), (x + 29, y + 13), (x - 15, y + 22)]
        )
        image[m > 0] = np.clip(bg + rng.integers(18, 42), 0, 255)
    color = rng.integers(110, 231, 3)
    support_color = np.maximum(65, color * 0.58).astype(np.uint8)
    owner = np.zeros((512, 512), np.uint8)

    def paint(mask, ident, shade):
        image[mask > 0] = shade
        owner[mask > 0] = ident

    def blank():
        return np.zeros((512, 512), np.uint8)

    def polygon(local, ident, shade):
        m = blank()
        _poly(m, world(local))
        paint(m, ident, shade)

    def circle(local, radius, ident, shade):
        m = blank()
        _disk(m, world(local), radius * scale)
        paint(m, ident, shade)

    anchor_ids = []
    if category == "rigid":
        polygon(_shape(template), 1, color)
        mobile_ids = [1]
    elif category == "hinge":
        pivot = np.array([-72.0, 0.0])
        if template == "bar":
            arm = [(-72, -26), (100, -26), (100, 26), (-72, 26)]
        elif template == "sector":
            arm = [(-72, -18), (35, -65), (100, -42), (100, 42), (35, 65), (-72, 18)]
        elif template == "paddle":
            arm = [
                (-72, -20),
                (25, -20),
                (25, -55),
                (105, -55),
                (105, 55),
                (25, 55),
                (25, 20),
                (-72, 20),
            ]
        elif template == "elbow":
            arm = [(-72, -22), (15, -22), (15, -80), (65, -80), (65, 22), (-72, 22)]
        elif template == "fan":
            arm = [(-72, 0), (65, -85), (110, -30), (110, 30), (65, 85)]
        else:
            arm = [
                (-72, -18),
                (20, -18),
                (85, -70),
                (108, -38),
                (65, 0),
                (108, 38),
                (85, 70),
                (20, 18),
                (-72, 18),
            ]
        polygon(arm, 1, color)
        polygon([(-115, -52), (-43, -52), (-43, 52), (-115, 52)], 2, support_color)
        circle(pivot, 19, 2, (225, 218, 180))
        anchor_ids = [2]
        mobile_ids = [1]
    elif category == "chain":
        paths = {
            "straight": [(-125, 0), (-65, 0), (-5, 0), (55, 0), (115, 0)],
            "arc": [(-125, 35), (-82, -10), (-30, -40), (30, -48), (88, -30)],
            "zig": [(-125, 25), (-75, -15), (-20, 20), (35, -15), (95, 10)],
            "loop": [
                (-105, 45),
                (-120, -15),
                (-75, -60),
                (-12, -65),
                (35, -25),
                (20, 35),
            ],
            "wave": [(-130, 5), (-80, -40), (-25, -35), (25, 20), (75, 30), (120, -15)],
            "hook": [(-125, -35), (-65, -35), (-5, -35), (45, -5), (45, 55), (-10, 70)],
        }
        joints = world(np.array(paths[template], dtype=float))
        for k in range(len(joints) - 1):
            m = blank()
            cv2.line(
                m,
                tuple(np.rint(joints[k]).astype(int)),
                tuple(np.rint(joints[k + 1]).astype(int)),
                1,
                15,
                cv2.LINE_8,
            )
            paint(m, k + 1, color if k % 2 == 0 else np.minimum(255, color + 20))
        for k, p in enumerate(joints):
            m = blank()
            _disk(m, p, 19)
            paint(m, min(k + 1, len(joints) - 1), color)
            inner = blank()
            _disk(inner, p, 7)
            image[inner > 0] = support_color
        m = blank()
        _disk(m, joints[0], 22)
        paint(m, 20, support_color)
        anchor_ids = [20]
        mobile_ids = list(range(1, len(joints)))
    else:
        outlines = {
            "rectangle": [(-100, -85), (100, -85), (100, 85), (-100, 85)],
            "trapezoid": [(-75, -90), (75, -90), (110, 90), (-110, 90)],
            "diamond": [(0, -110), (105, 0), (0, 110), (-105, 0)],
            "banner": [(-105, -90), (105, -90), (105, 90), (0, 55), (-105, 90)],
            "pentagon": [(-105, -65), (0, -105), (105, -65), (85, 90), (-85, 90)],
            "scallop": [
                (-105, -85),
                (105, -85),
                (105, 70),
                (70, 95),
                (35, 70),
                (0, 95),
                (-35, 70),
                (-70, 95),
                (-105, 70),
            ],
        }
        outline = np.array(outlines[template], dtype=float)
        polygon(outline, 1, color)
        # Visible weave lines clipped to the sheet.
        weave = blank()
        for x in range(-110, 111, 18):
            a, b = world([[x, -115], [x, 115]])
            cv2.line(
                weave,
                tuple(np.rint(a).astype(int)),
                tuple(np.rint(b).astype(int)),
                1,
                1,
            )
        image[(weave > 0) & (owner == 1)] = np.maximum(0, color - 22)
        pins = world(outline[:2])
        for p in pins:
            m = blank()
            _disk(m, p, 19)
            paint(m, 2, support_color)
            m = blank()
            _disk(m, p, 8)
            image[m > 0] = (225, 218, 180)
        anchor_ids = [2]
        mobile_ids = [1]

    # Match labels exactly to the raster sampled at nearest pixel to patch center.
    sample = owner[np.rint(_Y).astype(int), np.rint(_X).astype(int)]
    object_mask = sample != 0
    anchor_mask = np.isin(sample, anchor_ids)
    mobile = np.isin(sample, mobile_ids)
    candidates = np.argwhere(mobile)
    if category == "chain":
        desired = joints[-1]
    elif category == "hinge":
        desired = world([65, 0]) if template != "elbow" else world([40, -55])
    elif category == "cloth":
        desired = world([0, 35])
    else:
        desired = center
    if not len(candidates):
        raise RuntimeError("scene has no mobile patch")
    dist = np.linalg.norm(_XY[candidates[:, 0], candidates[:, 1]] - desired, axis=1)
    ij = candidates[np.argmin(dist)]
    first_click = _XY[tuple(ij)].copy()
    second_click = first_click
    if category != "chain":
        locations = _XY[candidates[:, 0], candidates[:, 1]]
        eligible = np.linalg.norm(locations - first_click, axis=1) >= 55
        if category == "hinge":
            eligible &= np.linalg.norm(locations - world(pivot), axis=1) >= 85
        elif category == "cloth":
            eligible &= (
                np.min(
                    np.linalg.norm(locations[:, None, :] - pins[None, :, :], axis=-1),
                    axis=1,
                )
                >= 55
            )
        choices = np.flatnonzero(eligible)
        if len(choices):
            second_click = locations[rng.choice(choices)].copy()
    points, drags, flows = [], [], []
    for g in range(gestures):
        # Paired gestures share a click and differ in direction.
        click = first_click if (g // 2) % 2 == 0 else second_click
        if g % 2 == 0:
            direction = rng.uniform(0, 2 * np.pi)
        else:
            direction += rng.uniform(1.7, 3.8)
        drag = rng.uniform(40, 80) * np.array([np.cos(direction), np.sin(direction)])
        flow = np.zeros((32, 32, 2), dtype=np.float32)
        if category == "rigid":
            flow[mobile] = drag
        elif category == "hinge":
            p = world(pivot)
            v, target = click - p, click + drag - p
            theta = np.arctan2(v[0] * target[1] - v[1] * target[0], np.dot(v, target))
            flow[mobile] = _rotate(_XY[mobile] - p, theta) + p - _XY[mobile]
        elif category == "chain":
            # Endpoint target is offset by the requested drag. Unreachable targets
            # saturate at total link length. Each raster link maps rigidly.
            q = _fabrik(joints, joints[-1] + drag)
            for k in range(len(joints) - 1):
                sel = sample == k + 1
                old = joints[k + 1] - joints[k]
                new = q[k + 1] - q[k]
                theta = np.arctan2(new[1], new[0]) - np.arctan2(old[1], old[0])
                flow[sel] = _rotate(_XY[sel] - joints[k], theta) + q[k] - _XY[sel]
        else:
            # Smooth radial displacement, attenuated to zero at fixed pins.
            d = np.linalg.norm(_XY - click, axis=-1)
            weight = np.exp(-0.5 * (d / (85 * scale)) ** 2)
            for pin in pins:
                dp = np.linalg.norm(_XY - pin, axis=-1)
                weight *= 1 - np.exp(-0.5 * (dp / (32 * scale)) ** 2)
            dc = np.linalg.norm(click - pins, axis=-1)
            norm = np.prod(1 - np.exp(-0.5 * (dc / (32 * scale)) ** 2))
            flow[mobile] = drag * (weight[mobile] / max(norm, 1e-6))[:, None]
        points.append(click)
        drags.append(drag)
        flows.append(flow)
    return {
        "image": image,
        "point": np.asarray(points, np.float32),
        "drag": np.asarray(drags, np.float32),
        "flow": np.asarray(flows, np.float32),
        "object_mask": object_mask,
        "anchor_mask": anchor_mask,
        "part_ids": sample,
        "template": template,
    }
