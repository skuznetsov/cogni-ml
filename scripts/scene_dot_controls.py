"""Analytical dress stimuli for a crossed fabric and dot experiment."""

import numpy as np
from PIL import Image, ImageDraw


def _outline(start, segments):
    """Rasterize a closed outline made of cubic Bezier segments."""
    points = [start]
    p = np.asarray(start, dtype=float)
    t = np.linspace(0, 1, 65)[1:, None]
    for a, b, end in segments:
        a, b, end = map(lambda v: np.asarray(v, dtype=float), (a, b, end))
        curve = (1 - t) ** 3 * p + 3 * (1 - t) ** 2 * t * a + 3 * (1 - t) * t**2 * b + t**3 * end
        points.extend(map(tuple, curve))
        p = end
    image = Image.new("1", (512, 512))
    ImageDraw.Draw(image).polygon(points, fill=1)
    return np.asarray(image, dtype=bool).copy()


def silhouette(original_mask, layout):
    """Layouts 0 and 1 share the source outline. Layouts 2 and 3 are new dresses."""
    original_mask = np.asarray(original_mask)
    if original_mask.shape != (512, 512) or original_mask.dtype != np.bool_:
        raise ValueError("original_mask must be a 512x512 boolean array")
    if layout in (0, 1):
        return original_mask.copy()
    if layout == 2:
        # Sleeveless A-line, narrow shoulders and a broad hem.
        return _outline(
            (213, 47),
            [
                ((230, 58), (279, 58), (296, 47)),
                ((299, 78), (306, 100), (320, 124)),
                ((313, 151), (299, 177), (302, 203)),
                ((317, 262), (357, 370), (407, 461)),
                ((352, 475), (159, 475), (101, 461)),
                ((143, 365), (187, 261), (207, 203)),
                ((211, 171), (199, 146), (191, 124)),
                ((203, 100), (210, 73), (213, 47)),
            ],
        )
    if layout == 3:
        # Long sleeves, fitted waist, narrow skirt with a flared lower hem.
        return _outline(
            (218, 43),
            [
                ((234, 61), (273, 61), (290, 43)),
                ((309, 53), (339, 60), (355, 83)),
                ((374, 111), (389, 166), (408, 228)),
                ((394, 235), (382, 239), (369, 240)),
                ((352, 204), (335, 164), (321, 137)),
                ((316, 175), (303, 203), (302, 222)),
                ((318, 272), (318, 330), (310, 370)),
                ((319, 406), (346, 445), (363, 469)),
                ((307, 483), (207, 483), (151, 469)),
                ((171, 440), (196, 403), (202, 369)),
                ((194, 327), (194, 270), (210, 222)),
                ((209, 202), (195, 173), (191, 137)),
                ((176, 164), (161, 204), (143, 240)),
                ((130, 239), (117, 235), (104, 228)),
                ((123, 166), (138, 111), (157, 83)),
                ((173, 60), (202, 53), (218, 43)),
            ],
        )
    raise ValueError("layout must be 0, 1, 2, or 3")


def render(mask, layout, fabric, ink, radius, density):
    """Render RGB and the printed-pixel mask. Factors use binary indices."""
    mask = np.asarray(mask)
    if mask.shape != (512, 512) or mask.dtype != np.bool_ or not mask.any():
        raise ValueError("mask must be a nonempty 512x512 boolean array")
    if layout not in range(4) or any(v not in (0, 1) for v in (fabric, ink, radius, density)):
        raise ValueError("invalid layout or factor")
    y, x = np.indices(mask.shape, dtype=float)
    phase = (0.17, 0.63, 0.39, 0.86)[layout]
    # Shared deformation and lighting are held fixed across all factors.
    period = (32.0, 32.0 / np.sqrt(2))[density]
    u = (x + 3.2 * np.sin(y / 37 + phase) + 2.1 * np.sin(x / 53)) / period + phase
    v = (y + 2.8 * np.sin(x / 45 - phase)) / period + phase * 0.7
    row = np.floor(v + 0.5)
    dx = (u + 0.5 * (row % 2) + 0.5) % 1 - 0.5
    dy = (v + 0.5) % 1 - 0.5
    # Rank distance to centers within each shade bin to make coverage exact.
    distance = np.hypot(dx, dy)
    light = (
        0.48 * np.cos(x / 24 + 0.8 * np.sin(y / 62) + phase * 5)
        + 0.25 * np.cos(x / 11 - y / 78)
        + 0.19 * np.cos(y / 88 + x / 110)
    )
    shade = np.rint(np.clip((light + 1.05) / 2.1, 0, 1) * 31).astype(np.uint8)
    fraction = ((0.08, 0.16), (0.16, 0.32))[radius][density]
    # Match the RGB histogram separately in the selected image tokens and
    # their complement. This also fixes the whole-silhouette histogram.
    from scene_fabric_probe import choose_rows

    tokens = np.zeros(1024, dtype=bool)
    tokens[choose_rows(mask)] = True
    selected = np.repeat(np.repeat(tokens.reshape(32, 32), 16, axis=0), 16, axis=1)
    dots = np.zeros(mask.shape, dtype=bool)
    for region in (mask & selected, mask & ~selected):
        for level in range(32):
            indices = np.flatnonzero(region & (shade == level))
            count = round(len(indices) * fraction)
            order = np.argsort(distance.ravel()[indices], kind="stable")
            dots.ravel()[indices[order[:count]]] = True

    levels = np.arange(32, dtype=float)[:, None]
    base = np.rint(np.array([125, 28, 36]) + levels * np.array([3.0, 1.1, 1.2]))
    if fabric:
        base = base[:, ::-1]
    pigment = np.array([178, 178, 178]) if ink == 0 else np.array([190, 153, 34])
    pigment = np.rint(pigment + levels * (2.2 if ink == 0 else np.array([1.8, 2.2, 1.1])))
    bg = np.rint(205 + 6 * np.cos(x / 130 + phase * 3) + 4 * np.sin(y / 100 + phase)).astype(
        np.uint8
    )
    rgb = np.repeat(bg[:, :, None], 3, axis=2)
    rgb[mask] = base[shade[mask]].astype(np.uint8)
    rgb[dots] = pigment[shade[dots]].astype(np.uint8)
    return rgb, dots
