"""Held-out procedural mechanisms for source-only drag evaluation."""

import cv2
import numpy as np

from qwen4_drag_scenes import _XY, _X, _Y, _rotate, _poly, _disk

MECHANISMS = ("seesaw", "slider", "two_link_arm")


def _solve_two_link(joints, target):
    """Planar two-link IK, choosing the elbow nearest its initial position."""
    root, elbow, tip = np.asarray(joints, dtype=float)
    a, b = np.linalg.norm(elbow - root), np.linalg.norm(tip - elbow)
    delta = np.asarray(target, dtype=float) - root
    distance = np.linalg.norm(delta)
    direction = (
        delta / distance
        if distance > 1e-9
        else (tip - root) / max(np.linalg.norm(tip - root), 1e-9)
    )
    if np.linalg.norm(direction) < 1e-9:
        direction = np.array([1.0, 0.0])
    reach = np.clip(distance, max(abs(a - b), 1e-8), a + b)
    along = (a * a - b * b + reach * reach) / (2 * reach)
    height = np.sqrt(max(0.0, a * a - along * along))
    normal = np.array([-direction[1], direction[0]])
    base = root + along * direction
    choices = (base + height * normal, base - height * normal)
    new_elbow = min(choices, key=lambda p: np.linalg.norm(p - elbow))
    return np.array([root, new_elbow, root + reach * direction])


def mechanism_surface(category, index):
    """Share the exact seeded background, camera transform and paint with motion trials."""
    rng = np.random.default_rng(
        np.random.SeedSequence([91831, MECHANISMS.index(category), index])
    )
    angle = rng.uniform(-np.pi, np.pi)
    center = np.array([256.0, 256.0]) + rng.uniform(-55, 55, 2)
    scale = rng.uniform(0.88, 1.08)

    def world(p):
        return center + _rotate(np.asarray(p, dtype=float) * scale, angle)

    bg = rng.integers(32, 82, 3)
    noise = rng.normal(0, 2, (512, 512, 1))
    image = np.clip(bg + noise, 0, 255).astype(np.uint8)
    for pos in ((55, 55), (455, 455)):
        m = np.zeros((512, 512), np.uint8)
        x, y = np.array(pos) + rng.integers(-12, 13, 2)
        _poly(
            m, [(x - 26, y - 16), (x + 17, y - 24), (x + 29, y + 13), (x - 15, y + 22)]
        )
        image[m > 0] = np.clip(bg + rng.integers(18, 42), 0, 255)
    color = rng.integers(110, 231, 3)
    return rng, world, scale, image, color, angle


def make_mechanism(category, index, *, pivot_x=None):
    """Return a deterministic four-gesture held-out scene and raster part IDs."""
    if category not in MECHANISMS or index < 0:
        raise ValueError("invalid mechanism or index")
    if pivot_x is not None and (category != "seesaw" or not -70 <= pivot_x <= 70):
        raise ValueError("Pivot overrides require a seesaw and an interior location")
    rng, world, scale, image, color, angle = mechanism_surface(category, index)
    support = np.maximum(65, color * 0.58).astype(np.uint8)
    owner = np.zeros((512, 512), np.int32)

    def blank():
        return np.zeros((512, 512), np.uint8)

    def paint(m, ident, shade):
        image[m > 0] = shade
        owner[m > 0] = ident

    def polygon(p, ident, shade):
        m = blank()
        _poly(m, world(p))
        paint(m, ident, shade)

    def disk(p, radius, ident, shade):
        m = blank()
        _disk(m, world(p), radius * scale)
        paint(m, ident, shade)

    def line(a, b, width, ident, shade):
        m = blank()
        cv2.line(
            m,
            tuple(np.rint(world(a)).astype(int)),
            tuple(np.rint(world(b)).astype(int)),
            1,
            round(width * scale),
        )
        paint(m, ident, shade)

    def pin(p, radius, ident):
        disk(p, radius, ident, support)
        m = blank()
        _disk(m, world(p), 7 * scale)
        image[m > 0] = (225, 218, 180)

    if category == "seesaw":
        pivot = np.array([rng.uniform(-25, 25), 0.0])
        if pivot_x is not None:
            pivot[0] = pivot_x
        polygon([(-145, -19), (145, -19), (145, 19), (-145, 19)], 1, color)
        disk([-125, 0], 27, 1, color)
        disk([125, 0], 27, 1, color)
        polygon(pivot + np.array([[-27, 30], [27, 30], [0, -12]]), 20, support)
        pin(pivot, 17, 20)
        mobile_ids, anchor_ids = [1], [20]
        desired = [world([-125, 0]), world([125, 0])]
    elif category == "slider":
        # Fixed rail and end stops remain visible beyond the carriage.
        polygon([(-155, -11), (155, -11), (155, 11), (-155, 11)], 20, support)
        for x in (-150, 150):
            polygon([(x - 9, -29), (x + 9, -29), (x + 9, 29), (x - 9, 29)], 20, support)
        pos = rng.uniform(-36, 36)
        polygon(
            [(pos - 39, -34), (pos + 39, -34), (pos + 39, 34), (pos - 39, 34)], 1, color
        )
        mobile_ids, anchor_ids = [1], [20]
        desired = [world([pos, -15]), world([pos, 15])]
    else:
        # Two links with visible root, elbow and endpoint pins.
        bend = rng.choice([-1, 1])
        joints_local = np.array(
            [[-105.0, 25.0], [-12.0, -35.0 * bend], [88.0, 18.0 * bend]]
        )
        joints = world(joints_local)
        line(joints_local[0], joints_local[1], 28, 1, color)
        disk(joints_local[1], 17, 1, color)
        line(joints_local[1], joints_local[2], 25, 2, np.minimum(255, color + 20))
        disk(joints_local[2], 21, 2, np.minimum(255, color + 20))
        m = blank()
        _disk(m, joints[1], 7 * scale)
        image[m > 0] = (225, 218, 180)
        pin(joints_local[0], 23, 20)
        mobile_ids, anchor_ids = [1, 2], [20]
        desired = [world(joints_local[2]), world(joints_local[2])]

    sample = owner[np.rint(_Y).astype(int), np.rint(_X).astype(int)]
    mobile = np.isin(sample, mobile_ids)
    candidates = np.argwhere(sample == (2 if category == "two_link_arm" else 1))
    clicks = []
    for d in desired:
        coords = _XY[candidates[:, 0], candidates[:, 1]]
        dist = np.linalg.norm(coords - d, axis=1)
        if clicks:
            separation = np.linalg.norm(coords - clicks[0], axis=1)
            # For the endpoint, select another patch on the distal link.
            dist = np.where(
                separation >= (24 if category == "two_link_arm" else 25), dist, np.inf
            )
        clicks.append(coords[np.argmin(dist)].copy())

    points, drags, flows = [], [], []
    for g in range(4):
        click = clicks[g // 2]
        if g % 2 == 0:
            direction = rng.uniform(0, 2 * np.pi)
        else:
            direction += rng.uniform(1.7, 3.8)
        drag = rng.uniform(40, 80) * np.array([np.cos(direction), np.sin(direction)])
        flow = np.zeros((32, 32, 2), np.float32)
        if category == "seesaw":
            p = world(pivot)
            v, target = click - p, click + drag - p
            theta = np.arctan2(v[0] * target[1] - v[1] * target[0], np.dot(v, target))
            flow[mobile] = _rotate(_XY[mobile] - p, theta) + p - _XY[mobile]
        elif category == "slider":
            axis = _rotate(np.array([1.0, 0.0]), angle)
            shift = np.clip(
                np.dot(drag, axis), (-111 - pos) * scale, (111 - pos) * scale
            )
            flow[mobile] = shift * axis
        else:
            moved = _solve_two_link(joints, joints[2] + drag)
            for k in range(2):
                sel = sample == k + 1
                old, new = joints[k + 1] - joints[k], moved[k + 1] - moved[k]
                theta = np.arctan2(new[1], new[0]) - np.arctan2(old[1], old[0])
                flow[sel] = _rotate(_XY[sel] - joints[k], theta) + moved[k] - _XY[sel]
        points.append(click)
        drags.append(drag)
        flows.append(flow)
    # Exposed only for post-inference scoring and the solver oracle.
    geometry = np.zeros((3, 2), dtype=np.float64)
    if category == "seesaw":
        geometry[0] = world(pivot)
    elif category == "slider":
        geometry[:] = world([[-111, 0], [111, 0], [pos, 0]])
    else:
        geometry[:] = joints
    return dict(
        joints=geometry,
        image=image,
        point=np.asarray(points, np.float32),
        drag=np.asarray(drags, np.float32),
        flow=np.asarray(flows, np.float32),
        object_mask=sample != 0,
        anchor_mask=np.isin(sample, anchor_ids),
        template=category,
        part_ids=sample,
    )
