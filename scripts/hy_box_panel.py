"""Procedural overhead stills of two touching plates and their upper joint."""

import math

import cv2
import numpy as np

JOINTS = ("contact", "rigid", "chain")
PINS = ((224, 176), (288, 176))
CHAIN_LENGTH = 112.0


def chain_path(samples=129):
    """Circular centerline with a 64 px chord and 112 px arc length."""
    lo, hi = 0.001, math.pi - 0.001
    for _ in range(60):
        t = (lo + hi) / 2
        if t / math.sin(t) < CHAIN_LENGTH / 64:
            lo = t
        else:
            hi = t
    t = (lo + hi) / 2
    radius = 32 / math.sin(t)
    a = np.linspace(-t, t, samples)
    return np.column_stack(
        (256 + radius * np.sin(a), 176 + radius * math.cos(t) - radius * np.cos(a))
    )


def _grain(rng, h, w):
    noise = rng.normal(0, 5, (h, w)).astype(np.float32)
    for scale, strength in ((4, 7), (13, 8), (40, 8)):
        coarse = rng.normal(
            0, strength, (max(2, h // scale), max(2, w // scale))
        ).astype(np.float32)
        noise += cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC)
    return noise


def _surface(rng, h, w, color, lighting):
    yy, xx = np.mgrid[:h, :w]
    shade = _grain(rng, h, w) + lighting * (xx / w - yy / h)
    return np.clip(np.asarray(color)[None, None, :] + shade[..., None], 0, 255).astype(
        np.uint8
    )


def _marker(image, cx, cy, seed):
    # A fixed random print gives each site a distinct local image descriptor.
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, (7, 7), dtype=np.uint8)
    patch = cv2.resize(bits, (21, 21), interpolation=cv2.INTER_NEAREST)
    region = image[cy - 11 : cy + 12, cx - 11 : cx + 12]
    region[:] = (35, 41, 44)
    region[1:-1, 1:-1] = np.where(patch[..., None] != 0, (218, 220, 203), (64, 74, 72))


def _pin(image, x, y):
    cv2.circle(image, (x, y), 8, (32, 38, 41), -1, cv2.LINE_AA)
    cv2.circle(image, (x, y), 6, (170, 180, 181), -1, cv2.LINE_AA)
    cv2.circle(image, (x, y), 3, (63, 72, 76), -1, cv2.LINE_AA)
    cv2.line(image, (x - 2, y + 1), (x + 2, y - 1), (205, 210, 208), 1, cv2.LINE_AA)


def render(layout: int, joint: str, *, actuator=None, dx=0) -> np.ndarray:
    """An optional isolated plate pose supplies a driver, never a link solution."""
    if actuator is not None:
        if actuator not in ("a", "b") or joint != "contact" or not -96 <= dx <= 96:
            raise ValueError("Only an in-frame isolated plate may be driven")
    elif dx:
        raise ValueError("No actuator")
    if layout not in range(4) or joint not in JOINTS:
        raise ValueError("Expected layout 0..3 and contact, rigid or chain")
    rng = np.random.default_rng(4919 + layout * 7919)
    bg, a, b, light = (
        ((91, 99, 98), (147, 101, 68), (77, 119, 132), 16),
        ((104, 91, 78), (75, 126, 100), (139, 89, 103), -22),
        ((75, 87, 100), (136, 111, 65), (87, 104, 151), 26),
        ((107, 104, 89), (119, 81, 133), (67, 129, 124), -17),
    )[layout]
    image = _surface(rng, 512, 512, bg, light)
    if actuator:
        table = image.copy()
    for x, color in ((96, a), (256, b)):
        plate = _surface(rng, 160, 160, color, light * 1.4)
        # Fine random scratches are clipped to each plate.
        for _ in range(44):
            px, py = rng.integers(2, 158, 2)
            step_x, step_y = rng.integers(-9, 10, 2)
            cv2.line(
                plate,
                (int(px), int(py)),
                (int(np.clip(px + step_x, 1, 158)), int(np.clip(py + step_y, 1, 158))),
                tuple(
                    int(v)
                    for v in np.clip(np.array(color) + rng.integers(-24, 25), 0, 255)
                ),
                1,
                cv2.LINE_AA,
            )
        plate[[0, -1], :] = np.clip(np.array(color) - 37, 0, 255)
        plate[:, [0, -1]] = np.clip(np.array(color) - 37, 0, 255)
        image[176:336, x : x + 160] = plate
    for i, x in enumerate((144, 208, 304, 368)):
        _marker(image, x, 272, 173 + layout * 53 + i * 991)
        _marker(image, x, 222, 329 + layout * 71 + i * 557)
    if actuator:
        # Reuse exactly the original random plate textures. A foreground
        # plate can hide the other pin; the other plate never translates.
        active = int(actuator == "b")
        for k in (1 - active, active):
            shift = dx if k == active else 0
            x = (96, 256)[k]
            table[176:336, x + shift : x + shift + 160] = image[176:336, x : x + 160]
            pin, y = PINS[k]
            if k == active or pin != PINS[active][0] + dx:
                _pin(table, pin + shift, y)
        return table
    if joint == "rigid":
        cv2.line(image, PINS[0], PINS[1], (34, 40, 43), 12, cv2.LINE_AA)
        cv2.line(image, PINS[0], PINS[1], (151, 163, 166), 8, cv2.LINE_AA)
        cv2.line(image, (224, 173), (288, 173), (209, 216, 215), 2, cv2.LINE_AA)
    elif joint == "chain":
        path = chain_path()
        # Alternating oblong rings follow the arc tangent.
        for idx in range(1, 10):
            k = round(idx * (len(path) - 1) / 10)
            x, y = path[k]
            dx, dy = path[k + 1] - path[k - 1]
            angle = math.degrees(math.atan2(dy, dx))
            center = (round(x), round(y))
            axes = (8, 4 if idx % 2 else 3)
            cv2.ellipse(
                image, center, axes, angle, 0, 360, (32, 39, 42), 4, cv2.LINE_AA
            )
            cv2.ellipse(
                image, center, axes, angle, 0, 360, (174, 183, 182), 2, cv2.LINE_AA
            )
    for x, y in PINS:
        _pin(image, x, y)
    return image
