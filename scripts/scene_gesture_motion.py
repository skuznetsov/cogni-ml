"""A causal, screen-space contact layer for the frozen photo response fields."""

from dataclasses import dataclass

import numpy as np


def trace(samples):
    """Seconds and 512-grid wrist positions, without object coordinates."""
    s = np.asarray(samples, dtype=float)
    if (
        s.ndim != 2
        or s.shape[1] != 3
        or not len(s)
        or not np.isfinite(s).all()
        or s[0, 0] != 0
        or np.any(np.diff(s[:, 0]) <= 0)
    ):
        raise ValueError("Need increasing finite [seconds, x, y] from time zero")
    return s


def launch(samples, *, acceleration=True, smooth=False):
    """Estimate velocity at the last received event, never from a later sample."""
    s = trace(samples)
    if len(s) < 2:
        return np.zeros(2), np.zeros(2)
    if len(s) == 2:
        return (s[-1, 1:] - s[0, 1:]) / s[-1, 0], np.zeros(2)
    t = s[-1, 0]
    h = min(0.1, t / 2)
    a, b, c = np.stack(
        [np.interp([t - 2 * h, t - h, t], s[:, 0], x) for x in s[:, 1:].T], axis=1
    )
    v = (c - b) / h
    accel = (c - 2 * b + a) / h**2
    if smooth:
        if acceleration:
            raise ValueError("Choose one velocity estimator")
        # Least-squares slope at five evenly spaced times in the same window.
        # Cancel stale momentum following a stationary final interval.
        grid = np.linspace(t - 2 * h, t, 5)
        picks = np.stack([np.interp(grid, s[:, 0], x) for x in s[:, 1:].T], axis=1)
        u = grid - (t - h)
        return (u @ (picks - picks[-1]) / (u @ u) if np.any(v) else np.zeros(2)), accel
    # Correct the midpoint velocity of the last interval. Limit noise at stops.
    correction = 0.5 * h * accel
    cap = 0.5 * np.linalg.norm(v)
    if np.linalg.norm(correction) > cap:
        correction *= cap / np.linalg.norm(correction)
    return (v + correction if acceleration else v), accel


@dataclass(frozen=True)
class ContactField:
    matrix: np.ndarray
    free: np.ndarray

    def motion(self, drag):
        return self.matrix @ np.asarray(drag, dtype=float)


def contact(coeff, affinity, grip, radius=4.0):
    """Local coupling, same for all scenes. Affinity is the existing VAE graph."""
    z = np.asarray(coeff, dtype=float)
    r = np.asarray(affinity, dtype=float)
    g = np.asarray(grip, dtype=float)
    if (
        z.shape != (5, 2, 32, 32)
        or not np.isfinite(z).all()
        or np.any(z[2:])
        or r.shape != (32, 32)
        or not ((0 <= r) & (r <= 1)).all()
        or g.shape != (2,)
        or not ((0 <= g) & (g < 512)).all()
        or not np.isfinite(radius)
        or radius <= 0
    ):
        raise ValueError("Invalid linear field, affinity, grip or radius")
    x, y = (g // 16).astype(int)
    iy, ix = np.indices(r.shape)
    distance = np.hypot(ix - x, iy - y)
    local = np.exp(-0.5 * (distance / 4) ** 2)
    # Nearby, connected patches follow the pointer more rigidly. Attenuate
    # the old vector head further away. The release test is deliberately
    # local and can falsely detach body parts, which the report audits.
    alpha = (local * r)[..., None, None]
    old = z[:2].transpose(2, 3, 1, 0)
    matrix = alpha * np.eye(2) + (1 - alpha) * local[..., None, None] * old
    matrix[y, x] = np.eye(2)
    free = (
        (distance > 0) & (distance <= radius) & (r >= np.exp(-0.5 * (radius / 4) ** 2))
    )
    return ContactField(matrix, free)


@dataclass(frozen=True)
class Flight:
    """Immutable release snapshot. No subsequent hand data enters the free path."""

    time: float
    origin: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray

    def at(self, time):
        if not np.isfinite(time) or time < self.time:
            raise ValueError("Time before release or non-finite")
        return self.origin + self.velocity * (time - self.time)


def release(field, samples, *, acceleration=True, smooth=False):
    s = trace(samples)
    v, a = launch(s, acceleration=acceleration, smooth=smooth)
    return Flight(
        float(s[-1, 0]), field.motion(s[-1, 1:] - s[0, 1:]), field.motion(v), a
    )


def replay(field, samples, time, event=None, *, acceleration=True, smooth=False):
    """Held tokens track the most recent wrist. A detached token coasts independently."""
    s = trace(samples)
    if not np.isfinite(time) or time < 0:
        raise ValueError("Invalid evaluation time")
    prefix = s[s[:, 0] <= time]
    held = field.motion(prefix[-1, 1:] - prefix[0, 1:])
    if event is None:
        return held
    if not np.isfinite(event) or event < 0:
        raise ValueError("Invalid release time")
    if time < event:
        return held
    snapshot = prefix[prefix[:, 0] <= event]
    if snapshot[-1, 0] != event:
        raise ValueError("Release needs its own sampled pointer position")
    flight = release(field, snapshot, acceleration=acceleration, smooth=smooth)
    return np.where(field.free[..., None], flight.at(time), held)


def split_contact(field, affinity, grip):
    """Test the outer side of a grip as a possible payload, with no part labels.

    Estimate the direction of the carrier from the surrounding latent graph.
    Subtract radial falloff to avoid treating a clipped image edge as evidence.
    Keep the unsplit proposal when the image supplies no direction.
    """
    x, y = np.asarray(grip, int) // 16
    iy, ix = np.indices(field.free.shape)
    delta = np.stack([ix - x, iy - y], axis=-1)
    r = np.linalg.norm(delta, axis=-1)
    outside = (r > 4) & (r <= 8)
    excess = np.asarray(affinity) - np.exp(-0.5 * (r / 4) ** 2)
    moment = (delta[outside] * excess[outside, None]).sum(axis=0)
    length = np.linalg.norm(moment)
    if length < 1e-6:
        return field, np.zeros(2)
    axis = moment / length
    return ContactField(field.matrix, field.free & (delta @ axis < 0)), axis


def arc_probe(field, samples):
    """Endpoint diagnostic for curved drags. No elbow label or bone length."""
    path = trace(samples)[:, 1:]
    if len(path) < 6:
        return field, None
    origin = path.mean(axis=0)
    q = path - origin
    c, _, rank, sv = np.linalg.lstsq(2 * q, (q * q).sum(1), rcond=None)
    if rank < 2 or sv[1] < 0.1 * sv[0]:
        return field, None
    center = origin + c
    radii = np.linalg.norm(path - center, axis=1)
    if radii[0] < 16 or radii.std() > 0.1 * radii.mean():
        return field, None
    # Lever speed decreases toward the fitted pivot. Never amplify outside it.
    yy, xx = np.indices(field.free.shape)
    gap = np.hypot(xx * 16 + 8 - center[0], yy * 16 + 8 - center[1])
    strength = np.minimum(gap / radii[0], 1)
    x, y = (path[0] // 16).astype(int)
    strength[y, x] = 1
    return ContactField(field.matrix * strength[..., None, None], field.free), dict(
        center=center.tolist(), radius=float(radii.mean()), spread=float(radii.std())
    )
