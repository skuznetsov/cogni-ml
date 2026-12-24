"""Layered screen-space motion on a cached 32 x 32 photo response field."""

from dataclasses import dataclass
from enum import IntEnum

import numpy as np
from scipy.ndimage import map_coordinates

from ideogram46_scene_response import unpack
from scene_gesture_motion import ContactField, launch, trace


class Slot(IntEnum):
    PIN = 0
    CARRIER = 1
    LOAD = 2


def points(xy):
    p = np.asarray(xy, dtype=float)
    if p.shape[-1:] != (2,) or not ((0 <= p) & (p < 512)).all():
        raise ValueError("Expected source coordinates on a 512 px square")
    return p


@dataclass(frozen=True)
class Layers:
    """Independent responses. Slot identity stays attached to the source surface."""

    carrier: ContactField
    grip: np.ndarray
    affinity: np.ndarray
    axis: np.ndarray

    def __post_init__(self):
        if (
            self.carrier.matrix.shape != (32, 32, 2, 2)
            or not np.isfinite(self.carrier.matrix).all()
            or points(self.grip).shape != (2,)
            or self.affinity.shape != (32, 32)
            or not ((self.affinity >= 0) & (self.affinity <= 1)).all()
            or np.shape(self.axis) != (2,)
            or not np.isfinite(self.axis).all()
        ):
            raise ValueError("Invalid source field")

    def vectors(self, samples, time, event=None):
        """[y, x, slot, xy]. A held load follows the pointer one to one.

        The carrier always follows the current drag. Only the load can coast.
        Map its launch velocity through each token's frozen response, retaining
        the exact held position at release. No post-release fitting.
        """
        s = trace(samples)
        if not np.array_equal(s[0, 1:], self.grip):
            raise ValueError("Grip differs from the field origin")
        if not np.isfinite(time) or time < 0:
            raise ValueError("Invalid playback time")
        live = s[s[:, 0] <= time]
        drag = live[-1, 1:] - live[0, 1:]
        out = np.zeros((32, 32, len(Slot), 2))
        out[:, :, Slot.CARRIER] = self.carrier.motion(drag)
        out[:, :, Slot.LOAD] = drag
        if event is not None:
            if not np.isfinite(event) or event < 0:
                raise ValueError("Invalid release time")
            if time >= event:
                prefix = live[live[:, 0] <= event]
                if prefix[-1, 0] != event:
                    raise ValueError("Release must have its own pointer sample")
                v, _ = launch(prefix, acceleration=False)
                out[:, :, Slot.LOAD] = (
                    prefix[-1, 1:]
                    - prefix[0, 1:]
                    + (time - event) * self.carrier.motion(v)
                )
        return out

    def route(self, xy):
        """Source-only hypothesis. Interpolation adds no observed subpixel detail."""
        p = points(xy)
        offset = p - self.grip
        radius = np.linalg.norm(offset, axis=-1)
        strength = map_coordinates(
            self.affinity,
            (p.reshape(-1, 2).T[::-1] - 8) / 16,
            order=1,
            mode="nearest",
        ).reshape(radius.shape)
        nearby = (radius <= 64) & (strength >= np.exp(-0.5))
        outer = (offset @ self.axis < 0) | (np.linalg.norm(self.axis) < 1e-6)
        return np.where(
            radius < 8,
            Slot.CARRIER,
            np.where(nearby, np.where(outer, Slot.LOAD, Slot.CARRIER), Slot.PIN),
        )


def select(vectors, xy, slots):
    """Gather separately even when two anchors project to exactly the same pixel."""
    p = points(xy)
    k = np.asarray(slots)
    if (
        vectors.shape != (32, 32, len(Slot), 2)
        or p.shape[:-1] != k.shape
        or k.dtype.kind not in "iu"
        or not ((0 <= k) & (k < len(Slot))).all()
    ):
        raise ValueError("Invalid motion slot selection")
    cells = (p // 16).astype(int)
    return vectors[cells[..., 1], cells[..., 0], k]


def stroke(xy, handles, radius=8):
    """An optional two-click selection across an occluder, with the rest pinned.

    This selects a band of projected anchors, not a segmentation or depth estimate.
    An explicit slot ID is still required for coincident projections.
    """
    h = points(handles)
    if h.shape != (2, 2) or not np.isfinite(radius) or radius <= 0:
        raise ValueError("Expected two handles and a positive selection radius")
    axis = h[1] - h[0]
    if not np.any(axis):
        raise ValueError("Distinct handles required")
    delta = points(xy) - h[0]
    t = np.clip((delta @ axis) / (axis @ axis), 0, 1)
    d = np.linalg.norm(delta - t[..., None] * axis, axis=-1)
    return np.where(d <= radius, Slot.LOAD, Slot.PIN)


def appearance(z, xy, *, pool=False):
    """Sample native latent sites. The Qwen grid stays at 16 px, Ideogram at 8."""
    z = np.asarray(z, float)
    if z.shape == (1024, 128):
        grid = unpack(z)
        if pool:
            grid = grid.reshape(32, 2, 32, 2, 32).mean((1, 3))
    elif z.shape == (1024, 64) and not pool:
        grid = z.reshape(32, 32, 64)
    else:
        raise ValueError("Unexpected photo field packing")
    if not np.isfinite(z).all():
        raise ValueError("Non-finite source appearance")
    grid = grid - grid.mean((0, 1))
    f = np.clip(points(xy) * len(grid) / 512 - 0.5, 0, len(grid) - 1)
    lo = f.astype(int)
    hi = np.minimum(lo + 1, len(grid) - 1)
    w = f - lo

    def row(y):
        return (
            grid[y, lo[..., 0]] * (1 - w[..., 0:1]) + grid[y, hi[..., 0]] * w[..., 0:1]
        )

    v = row(lo[..., 1]) * (1 - w[..., 1:]) + row(hi[..., 1]) * w[..., 1:]
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)


@dataclass(frozen=True)
class OccludedPair:
    """Two clicks on one load, explicitly separated by an occluding surface.

    Track their midpoint *behind* the visible layer. A visible sample at that
    same coordinate competes against the midpoint appearance, never the ID of
    the hidden anchor. Limit local comparisons to half the click spacing.
    """

    handles: np.ndarray
    tokens: np.ndarray | None
    pool: bool = False

    def __post_init__(self):
        h = points(self.handles)
        if h.shape != (2, 2) or np.array_equal(h[0], h[1]):
            raise ValueError("Two distinct source points required")

    @property
    def center(self):
        return np.mean(self.handles, axis=0)

    def visible(self, xy):
        p = points(xy)
        h = np.asarray(self.handles, float)
        support = stroke(p, h, np.linalg.norm(h[1] - h[0]) / 2) == Slot.LOAD
        anchors = np.vstack([h, self.center])
        if self.tokens is None:
            scores = -np.linalg.norm(p[..., None, :] - anchors, axis=-1)
        else:
            scores = (
                appearance(self.tokens, p, pool=self.pool)
                @ appearance(self.tokens, anchors, pool=self.pool).T
            )
        return np.where(
            support & (scores[..., :2].max(-1) > scores[..., 2]), Slot.LOAD, Slot.PIN
        )

    def move(self, vectors, xy):
        """Return absolute hidden anchor and visible positions separately."""
        return (
            self.center + select(vectors, self.center, Slot.LOAD),
            points(xy) + select(vectors, xy, self.visible(xy)),
        )
