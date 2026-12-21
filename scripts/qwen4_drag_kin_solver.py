"""Planar source-aligned kinematic motion for typed drag predictions."""

import numpy as np

_GRID = np.arange(32, dtype=np.float64) * 16 + 7.5
_X, _Y = np.meshgrid(_GRID, _GRID)
_XY = np.stack((_X, _Y), axis=-1)
_EPS = 1e-9


def _array(value, shape, name):
    value = np.asarray(value, dtype=np.float64)
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f"{name} must have shape {shape} and finite values")
    return value


def _rotate(v, angle):
    c, s = np.cos(angle), np.sin(angle)
    return v @ np.array([[c, s], [-s, c]])


def _link_motion(origin, destination, old, new):
    angle = np.arctan2(new[1], new[0]) - np.arctan2(old[1], old[0])
    return _rotate(_XY - origin, angle) + (destination - origin) - (_XY - origin)


def _arm_joints(joints, target):
    root, elbow, tip = joints
    a, b = np.linalg.norm(elbow - root), np.linalg.norm(tip - elbow)
    if min(a, b) <= _EPS:
        return None
    delta = target - root
    distance = np.linalg.norm(delta)
    if distance > _EPS:
        direction = delta / distance
    else:
        initial = tip - root
        length = np.linalg.norm(initial)
        direction = initial / length if length > _EPS else np.array([1.0, 0.0])
    reach = np.clip(distance, max(abs(a - b), 1e-8), a + b)
    along = (a * a - b * b + reach * reach) / (2 * reach)
    height = np.sqrt(max(0.0, a * a - along * along))
    normal = np.array([-direction[1], direction[0]])
    base = root + along * direction
    plus, minus = base + height * normal, base - height * normal
    moved_elbow = (
        plus if np.linalg.norm(plus - elbow) <= np.linalg.norm(minus - elbow) else minus
    )
    return np.array([root, moved_elbow, root + reach * direction])


def solve(kind, joints, weights, point, drag):
    """Return float32 motion at source patch centers, in source pixels.

    Kinds are free (0), hinge (1), rail (2), and two-link arm (3).
    Rail joints hold the two center limits and current center. Soft weights
    assign mass to mobile links; remaining mass stays stationary.
    """
    if (
        not isinstance(kind, (int, np.integer))
        or isinstance(kind, (bool, np.bool_))
        or kind not in range(4)
    ):
        raise ValueError("kind must be an integer from 0 to 3")
    joints = _array(joints, (3, 2), "joints")
    weights = _array(weights, (2, 32, 32), "weights")
    point = _array(point, (2,), "point")
    drag = _array(drag, (2,), "drag")
    if np.any(weights < 0) or np.any(weights.sum(axis=0) > 1 + 1e-6):
        raise ValueError("weights must be nonnegative mobile masses with sum <= 1")
    zero = np.zeros((32, 32, 2), dtype=np.float32)
    if not np.any(drag):
        return zero
    mobile = weights.sum(axis=0)[..., None]
    if kind == 0:
        flow = mobile * drag
    elif kind == 1:
        pivot = joints[0]
        before, after = point - pivot, point + drag - pivot
        if min(np.linalg.norm(before), np.linalg.norm(after)) <= _EPS:
            return zero
        angle = np.arctan2(before[0] * after[1] - before[1] * after[0], before @ after)
        flow = mobile * (_rotate(_XY - pivot, angle) - (_XY - pivot))
    elif kind == 2:
        start, end, center = joints
        axis = end - start
        length = np.linalg.norm(axis)
        if length <= _EPS:
            return zero
        axis = axis / length
        position = np.clip((center - start) @ axis, 0, length)
        shift = np.clip(position + drag @ axis, 0, length) - position
        flow = mobile * shift * axis
    else:
        moved = _arm_joints(joints, joints[2] + drag)
        if moved is None:
            return zero
        flow = np.zeros((32, 32, 2), dtype=np.float64)
        for k in range(2):
            old, new = joints[k + 1] - joints[k], moved[k + 1] - moved[k]
            if np.linalg.norm(new) <= _EPS:
                return zero
            flow += weights[k, ..., None] * _link_motion(joints[k], moved[k], old, new)
    if not np.isfinite(flow).all() or np.max(np.abs(flow)) > np.finfo(np.float32).max:
        return zero
    return flow.astype(np.float32)
