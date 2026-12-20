"""Validate SLM2 bytes against independently sampled layer silhouettes and poses."""

import math

import numpy as np

SIDE = 512
TILE = 192
AREA = SIDE * SIDE
LAYERS = ("ninja-cutout", "box-cutout", "shutter")
EPS = 1e-8


def _pose(p):
    x, y = float(p["x"]), float(p["y"])
    angle, scale = float(p.get("angle", 0)), float(p.get("scale", 1))
    if not all(map(math.isfinite, (x, y, angle, scale))):
        raise ValueError("Nonfinite pose")
    if not (
        0 <= x <= 20 and 0 <= y <= 20 and -180 <= angle <= 180 and 0.5 <= scale <= 1.5
    ):
        raise ValueError("Pose out of range")
    if p["z"] not in (1, 2):
        raise ValueError("Invalid depth")
    return x, y, angle, scale


def _encloses(front, back):
    # Independently transform all four rear corners into the foreground.
    def rotation(angle):
        theta = math.radians(angle)
        c, s = math.cos(theta), math.sin(theta)
        return np.array([[c, -s], [s, c]])

    x, y, a, s = _pose(back)
    corners = np.array([[-96, -96], [96, -96], [96, 96], [-96, 96]])
    world = corners @ rotation(a).T * s + np.array([x, y]) * 16
    x, y, a, s = _pose(front)
    local = (world - np.array([x, y]) * 16) @ rotation(a)
    return (np.abs(local) <= 96 * s + 1e-9).all()


def _bend(p):
    value = p.get("bend", 0)
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise ValueError("Invalid bend")
    if not math.isfinite(value) or not -55 <= value <= 35:
        raise ValueError("Bend out of range")
    return value


def _rig(rig):
    """Check the geometry received from the scene asset metadata."""
    if not isinstance(rig, dict) or rig.get("side") not in (-1, 1):
        raise ValueError("Invalid arm rig")
    try:
        values = [rig[k] for k in ("radius", "limit_y", "root_x")]
        for key in ("elbow", "palm", "shoulder", "body"):
            values.extend(rig[key][axis] for axis in ("x", "y"))
        if not all(
            isinstance(v, (int, float))
            and not isinstance(v, bool)
            and math.isfinite(v)
            and 0 <= v <= TILE
            for v in values
        ):
            raise ValueError("Invalid arm rig coordinates")
        if rig["radius"] <= 0 or isinstance(rig["side"], bool):
            raise ValueError("Invalid arm rig bounds")
    except (KeyError, TypeError) as exc:
        raise ValueError("Invalid arm rig") from exc
    return rig


def _bend_indices(u, v, bend, rig):
    """Inverse angular map in local pixel-boundary coordinates."""
    rig = _rig(rig)
    ex, ey = rig["elbow"]["x"], rig["elbow"]["y"]
    side, root, limit = rig["side"], rig["root_x"], rig["limit_y"]
    x, y = u + 0.5, v + 0.5
    dx, dy = side * (x - ex), y - ey
    radius = np.hypot(dx, dy)
    theta = np.degrees(np.arctan2(dy, dx))
    active = (
        (u > -1)
        & (u < TILE)
        & (v > -1)
        & (v < TILE)
        & (side * (x - root) >= 0)
        & (y < limit)
        & (radius <= rig["radius"])
        & (np.abs(theta) <= 115)
    )
    source_theta = np.interp(
        theta[active], [-115, -32 + bend, 32 + bend, 115], [-115, -32, 32, 115]
    )
    sx = ex + side * radius[active] * np.cos(np.radians(source_theta))
    sy = ey + radius[active] * np.sin(np.radians(source_theta))
    u[active], v[active] = sx - 0.5, sy - 0.5
    valid = np.ones(u.shape, dtype=bool)
    valid[active] = (side * (sx - root) >= 0) & (sy < limit)
    return u, v, valid


def _project(p, mask, bend=0, rig=None):
    """Return continuous source pixel indices and coverage in scene coordinates."""
    x, y, angle, scale = _pose(p)
    theta = math.radians(angle)
    c, s = math.cos(theta), math.sin(theta)
    if angle % 90 == 0:
        c, s = round(c), round(s)
    row, col = np.indices((SIDE, SIDE), dtype=np.float64)
    delta = np.stack((col + 0.5 - (16 * x + 96), row + 0.5 - (16 * y + 96)))
    inv = np.array([[c, s], [-s, c]]) @ delta.reshape(2, -1) / scale
    u, v = (inv + 95.5).reshape(2, SIDE, SIDE)
    bend_valid = True
    if bend:
        u, v, bend_valid = _bend_indices(u, v, bend, rig)
    i, j = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
    du, dv = u - i, v - j
    mask = np.asarray(mask).reshape(TILE, TILE) != 0
    coverage = np.zeros_like(u)
    for di, wi in ((0, 1 - du), (1, du)):
        for dj, wj in ((0, 1 - dv), (1, dv)):
            ii, jj = i + di, j + dj
            valid = (ii >= 0) & (ii < TILE) & (jj >= 0) & (jj < TILE)
            coverage += (
                wi * wj * valid * mask[jj.clip(0, TILE - 1), ii.clip(0, TILE - 1)]
            )
    return u, v, coverage * 15 * bend_valid


def _check_map(words, slot, projection, eligible):
    """Validate addresses and alpha, allowing only numerical ties at rounding boundaries."""
    u, v, alpha = projection
    slots = words >> 30
    present = words != 0
    if np.any(present & ((slots != slot + 1) | ~eligible)):
        raise ValueError("Unexpected layer in affine map")
    quant = (words >> 26) & 15
    # The legal interval includes both values only at a floating-point half tie.
    if np.any(eligible & (alpha > 0.5 + EPS) & ~present):
        raise ValueError("Missing affine coverage")
    if np.any(
        present & ((quant == 0) | (np.abs(quant.astype(float) - alpha) > 0.5 + EPS))
    ):
        raise ValueError("Incorrect affine coverage")
    for coord, encoded in ((u, words & 8191), (v, (words >> 13) & 8191)):
        target = coord.clip(0, TILE - 1) * 32
        if np.any(
            present
            & ((encoded > 6112) | (np.abs(encoded.astype(float) - target) > 0.5 + EPS))
        ):
            raise ValueError("Incorrect affine source address")


def validate(raw, codes, masks, pose, channels, rig=None):
    """Check complete packet, returning visible pixel counts per layer."""
    if channels not in (64, 128):
        raise ValueError("Invalid channel count")
    size = 8 + (1024 + 3 * 144) * channels * 4 + 2 * AREA * 4
    if len(raw) != size or raw[:4] != b"SLM2":
        raise ValueError("Invalid SLM2 header or size")
    if int.from_bytes(raw[4:8], "little") != channels:
        raise ValueError("Invalid SLM2 channel header")
    start = 8
    for i, name in enumerate((pose["background"], *LAYERS)):
        n = (1024 if i == 0 else 144) * channels * 4
        # Compare bit patterns, including NaNs, without float conversion.
        actual = raw[start : start + n]
        expected = np.asarray(codes[name], dtype="<u4").tobytes()
        if len(expected) != n:
            raise ValueError(f"Invalid reference code: {name}")
        if i == 0:
            if actual != expected:
                raise ValueError("Incorrect plate code")
        start += n

    maps = np.frombuffer(raw, dtype="<u4", offset=start).reshape(2, SIDE, SIDE)
    front = 0 if pose["ninja"]["z"] > pose["box"]["z"] else 1
    cover = pose["cover"]
    if cover not in ("none", "ninja", "box"):
        raise ValueError("Invalid cover")
    upper = front if cover == "none" else ("ninja", "box").index(cover)
    top_slot = front if cover == "none" else 2
    below = 1 - upper
    poses = (pose["ninja"], pose["box"])
    for p in poses:
        _pose(p)
    bend = _bend(poses[0])
    if bend and rig is None:
        raise ValueError("Nonzero bend requires an arm rig")
    if "bend" in poses[1]:
        raise ValueError("Bend is only supported for ninja")
    top = _project(
        poses[upper], masks[LAYERS[top_slot]], bend if top_slot == 0 else 0, rig
    )
    _check_map(maps[1], top_slot, top, np.ones((SIDE, SIDE), dtype=bool))
    # Use the validated actual top alpha for suppression, including half ties.
    eligible = ((maps[1] >> 26) & 15) != 15
    if top_slot != 0 and _encloses(poses[upper], poses[below]):
        eligible[:] = False
    lower = _project(poses[below], masks[LAYERS[below]], bend if below == 0 else 0, rig)
    _check_map(maps[0], below, lower, eligible)
    counts = {
        name: int(np.count_nonzero((maps >> 30) == slot + 1))
        for slot, name in enumerate(LAYERS)
    }
    for name, count in counts.items():
        slot = LAYERS.index(name) + 1
        offset = 8 + (1024 + (slot - 1) * 144) * channels * 4
        size = 144 * channels * 4
        actual = raw[offset : offset + size]
        expected = (
            np.asarray(codes[name], dtype="<u4").tobytes() if count else bytes(size)
        )
        if actual != expected:
            raise ValueError(
                f"Incorrect {'visible' if count else 'hidden'} code: {name}"
            )
    return counts
