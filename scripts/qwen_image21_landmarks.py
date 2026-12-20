"""Offline sparse reconstruction and interpolation from two annotated phone clips.

No RGB, VAE code, or target frame descriptor is consumed by blind prediction.
Coordinates are local to each object. Camera axes point right, down and away.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

NAMES = {
    "ninja": ("helmet", "hilt", "sheath", "right", "left"),
    "box": ("tl", "tr", "bl", "br", "rtl", "rtr", "rbl", "rbr"),
}
# Explicit windows. Do not select test views from residuals or fitted poses.
TEST = {
    "ninja": {
        21: {
            "steady": [8, 20, 36, 44, 47, 60, 78],
            "turn": [50, 51, 53, 64],
            "blocked": [70, 71, 72, 73, 74],
        },
        22: {
            "steady": [20, 49, 58, 68, 72, 84],
            "turn": [51, 63, 64, 65, 70, 75, 76, 77, 79, 80],
            "blocked": [30, 34, 38, 92],
        },
    },
    "box": {
        21: {
            "supplement": [47, 49],
            "steady": [43, 46, 66, 79],
            "blocked": [52, 56, 60, 62, 70, 72],
        },
        22: {"steady": [21, 27, 29, 36, 38, 94], "turn": [34, 97, 98]},
    },
}
CENTER = np.array([360.0, 640.0])


def load(obj):
    rows = {}
    for suffix in ["ninja21", "ninja22"] if obj == "ninja" else ["box"]:
        data = json.loads(
            Path(__file__)
            .with_name(f"qwen_image21_landmarks_{suffix}.json")
            .read_text()
        )
        for row in data:
            key = row["clip"], row["i"]
            if (
                key in rows
                or key[0] not in (21, 22)
                or set(row["points"]) != set(NAMES[obj])
            ):
                raise ValueError(f"Bad key or point set {key}")
            for p in row["points"].values():
                if p is None or p == "?":
                    continue
                if (
                    not isinstance(p, list)
                    or len(p) != 2
                    or not np.all((np.array(p) >= 0) & (np.array(p) < 2 * CENTER))
                ):
                    raise ValueError(f"Bad image coordinate {key}: {p}")
            rows[key] = row
    return rows


def split(obj, rows):
    test = {
        (c, i)
        for c, groups in TEST[obj].items()
        for ids in groups.values()
        for i in ids
    }
    if not test.issubset(rows):
        raise ValueError(f"Missing holdouts {test - rows.keys()}")
    return {k: r for k, r in rows.items() if k not in test}, {
        k: r for k, r in rows.items() if k in test
    }


def coords(obj, row):
    return np.array(
        [
            v if isinstance(v, list) else [np.nan] * 2
            for v in (row["points"][n] for n in NAMES[obj])
        ],
        float,
    )


def cuboid(hd):
    return (
        np.array([[x, y, z] for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)], float)
        * np.r_[1.0, hd]
        / 2
    )


def matrix(pose):
    return Rotation.from_euler(
        "yxz", np.asarray(pose)[..., :3] * [-1.0, 1.0, 1.0], degrees=True
    ).as_matrix()


def angles(mat):
    return Rotation.from_matrix(mat).as_euler("yxz", degrees=True) * [-1, 1, 1]


def translation(pose, f):
    p = np.asarray(pose)
    return (
        np.concatenate(
            (p[..., 3:5] - CENTER, np.full_like(p[..., 5:6], float(f), dtype=float)),
            axis=-1,
        )
        / p[..., 5:6]
    )


def project(xyz, pose, f):
    q = xyz @ matrix(pose).swapaxes(-1, -2) + translation(pose, f)[..., None, :]
    return CENTER + f * q[..., :2] / np.maximum(q[..., 2:], 0.01)


def interpolate(a, b, w):
    rot = Slerp([0, 1], Rotation.from_matrix(matrix(np.stack([a, b]))))(w)
    return np.r_[angles(rot.as_matrix()), (1 - w) * a[3:] + w * b[3:]]


def visibility(obj, xyz, pose, f):
    """Camera rays to sparse points. Other moving objects are unknown."""
    cam = -matrix(pose).T @ translation(pose, f)
    uv = project(xyz, pose, f)
    inside = np.all((uv >= 0) & (uv < 2 * CENTER), axis=1)
    inside &= (xyz @ matrix(pose)[2] + translation(pose, f)[2]) > 0
    if obj == "box":
        # A corner belongs to one of the camera-facing half spaces.
        visible = np.any((cam - xyz) * xyz > 1e-8, axis=1)
        # Open flap extends above the front panel and can mask a far rim.
        half = -xyz[0]
        ray = xyz - cam
        t = (-half[2] - cam[2]) / np.where(abs(ray[:, 2]) > 1e-8, ray[:, 2], 1e-8)
        hit = cam + t[:, None] * ray
        flap = (
            (t > 0)
            & (t < 0.99999)
            & (abs(hit[:, 0]) < 0.5)
            & (hit[:, 1] < -half[1])
            & (hit[:, 1] > -half[1] - 0.8)
        )
        return inside & visible & ~flap
    # A helmet and a torso approximate the silhouette, in helmet diameters.
    for center, radii in [
        ([0, 0, 0], [0.47, 0.53, 0.47]),
        ([0, 1.15, 0.42], [0.73, 1.10, 0.58]),
    ]:
        q = (cam - np.array(center)) / radii
        v = (xyz - cam) / radii
        t = np.clip(-(v @ q) / np.sum(v * v, axis=1), 0, 1)
        blocked = (np.linalg.norm(q + t[:, None] * v, axis=1) < 1) & (t < 0.9999)
        blocked[0] = False
        inside &= ~blocked
    return inside


def box_initial(xyz, xy, f):
    use = np.isfinite(xy[:, 0])
    cam = np.array([[f, 0, 360], [0, f, 640], [0, 0, 1.0]], float)
    options = []
    for flag in (cv2.SOLVEPNP_SQPNP, cv2.SOLVEPNP_EPNP):
        ok, rv, tv = cv2.solvePnP(xyz[use], xy[use], cam, None, flags=flag)
        if not ok:
            continue
        R = cv2.Rodrigues(rv)[0]
        t = tv.ravel()
        if np.min(xyz @ R[2] + t[2]) < 0.1:
            continue
        pose = np.r_[angles(R), CENTER + f * t[:2] / t[2], f / t[2]]
        err = np.linalg.norm(project(xyz, pose, f)[use] - xy[use], axis=1)
        wrong = np.sum(~np.any((-R.T @ t - xyz[use]) * xyz[use] > 0, axis=1))
        options.append((np.mean(err) + 20 * wrong, pose))
    if not options:
        raise ValueError("Cannot initialize a front-of-camera pose")
    return min(options, key=lambda p: p[0])[1]


def fit(obj, train, f):
    """Robust bundle adjustment. A shared template and independent 6-DoF poses."""
    ninja = obj == "ninja"
    # The figure starts with all landmarks coincident at the helmet.
    start = np.zeros(3 * (len(NAMES[obj]) - 1)) if ninja else np.array([1.7, 0.85])
    size = start.size

    def shape(s):
        return np.vstack((np.zeros(3), s.reshape(-1, 3))) if ninja else cuboid(s)

    keys = []
    observed = []
    initial = []
    for k, r in train.items():
        xy = coords(obj, r)
        if np.isfinite(xy[:, 0]).sum() < (3 if ninja else 4):
            continue
        if ninja:
            if not np.isfinite(xy[0, 0]):
                continue
            p = np.r_[r["yaw"], 20.0, 0.0, xy[0], r["scale"]]
        else:
            p = box_initial(shape(start), xy, f)
        initial.append(p)
        keys.append(k)
        observed.append(xy)
    prior = np.array(initial)
    target = np.array(observed)
    valid = np.isfinite(target)

    def residual(s, poses):
        delta = project(shape(s), poses, f) - target
        errors = np.where(valid, delta, 0).reshape(len(keys), -1)
        if ninja:
            # Soft angular and diameter observations, never provided for queries.
            guide = 10 * (poses - prior)[:, [0, 1, 2, 5]] / np.array([16, 12, 8, 14])
            errors = np.column_stack((errors, guide))
        return errors

    def unpack(x):
        return x[:size], x[size:].reshape(-1, 6)

    def jac(x):
        # Blocks for disjoint views can be differentiated in parallel.
        s, p = unpack(x)
        r = residual(s, p)
        j = np.zeros((r.size, len(x)))
        eps = 1e-5
        for i, d in enumerate(np.eye(size) * eps):
            j[:, i] = ((residual(s + d, p) - r) / eps).ravel()
        ids = np.repeat(np.arange(len(p)) * 6 + size, r.shape[1])
        for i, d in enumerate(np.eye(6) * eps):
            j[np.arange(r.size), ids + i] = ((residual(s, p + d) - r) / eps).ravel()
        return j

    lo = np.r_[
        np.full(size, -6.0) if ninja else [0.4, 0.2],
        np.tile([-400, -80, -360, -720, -1280, 12], len(keys)),
    ]
    hi = np.r_[
        np.full(size, 6.0) if ninja else [4.0, 3.0],
        np.tile([400, 80, 360, 1440, 2560, 620], len(keys)),
    ]
    result = least_squares(
        lambda x: residual(*unpack(x)).ravel(),
        np.r_[start, prior.ravel()],
        jac=jac,
        bounds=(lo, hi),
        x_scale="jac",
        loss="soft_l1",
        f_scale=7,
        max_nfev=150,
    )
    s, poses = unpack(result.x)
    xyz = shape(s)
    if (
        not result.success
        or np.min(
            (xyz @ matrix(poses).swapaxes(-1, -2) + translation(poses, f)[:, None, :])[
                ..., 2
            ]
        )
        <= 0
    ):
        raise RuntimeError(f"Invalid {obj} fit: {result.message}")
    err = np.linalg.norm(project(xyz, poses, f) - target, axis=2)
    return {
        "xyz": xyz,
        "poses": dict(zip(keys, poses)),
        "median_px": float(np.nanmedian(err)),
        "p90_px": float(np.nanpercentile(err, 90)),
        "n_points": int(valid[..., 0].sum()),
        "iterations": result.nfev,
    }


def blind(obj, model, train, queries, f):
    result = {}
    xyz = model["xyz"]
    for c, i in queries:
        keys = sorted(j for k, j in model["poses"] if k == c)
        a = max(j for j in keys if j < i)
        b = min(j for j in keys if j > i)
        p = interpolate(model["poses"][c, a], model["poses"][c, b], (i - a) / (b - a))
        combined = []
        # Give the 2D baseline all annotations, even views too sparse to fit.
        for n in NAMES[obj]:
            values = {
                j: r["points"][n]
                for (k, j), r in train.items()
                if k == c and isinstance(r["points"][n], list)
            }
            before = max((j for j in values if j < i), default=None)
            after = min((j for j in values if j > i), default=None)
            if before is not None and after is not None:
                t = (i - before) / (after - before)
                combined.append(
                    (
                        (1 - t) * np.array(values[before]) + t * np.array(values[after])
                    ).tolist()
                )
            else:
                combined.append(values.get(before if before is not None else after))
        near = min((j for k, j in train if k == c), key=lambda j: (abs(j - i), j))
        result[c, i] = {
            "bracket": [a, b],
            "pose": p.tolist(),
            "uv": project(xyz, p, f).tolist(),
            "visible": visibility(obj, xyz, p, f).tolist(),
            "linear": combined,
            "near": [isinstance(train[c, near]["points"][n], list) for n in NAMES[obj]],
        }
    return result


def contains(obj, xyz, pose, f, uv):
    """Foreground proxy, given the depth order. No image or target masks."""
    uv = np.asarray(uv)
    if obj == "box":
        top = xyz[:2] - [0, 0.8, 0]
        hull = cv2.convexHull(
            project(np.vstack([xyz, top]), pose, f).astype(np.float32)
        )
        return np.array([cv2.pointPolygonTest(hull, tuple(p), False) >= 0 for p in uv])
    # Capsules on a projected skeleton. Lengths are in helmet diameters.
    pieces = [
        (xyz[0], xyz[0], 0.54),
        ([0, 0.70, 0.35], [0, 1.9, 0.46], 0.72),
        (xyz[1], xyz[2], 0.095),
    ]
    for side, palm in zip((-1, 1), xyz[3:]):
        pieces.extend(
            [
                ([0.62 * side, 0.8, 0.38], palm, 0.25),
                ([0.40 * side, 1.9, 0.46], [0.98 * side, 2.85, 0.18], 0.41),
            ]
        )
    mask = np.zeros(len(uv), bool)
    for a, b, radius in pieces:
        x, y = project(np.array([a, b]), pose, f)
        d = y - x
        t = np.clip(((uv - x) @ d) / max(d @ d, 1e-9), 0, 1)
        mask |= np.linalg.norm(uv - x - t[:, None] * d, axis=1) <= radius * pose[5]
    return mask


def layer_context(obj, other_train, queries, f):
    """Separate, post-hoc depth-order ablation. Exclude every queried time."""
    other = "box" if obj == "ninja" else "ninja"
    # Fixed order supplied per recording, never inferred from the held frame.
    clip = 22 if obj == "ninja" else 21
    model = fit(other, {k: r for k, r in other_train.items() if k not in queries}, f)
    keys = sorted(j for k, j in model["poses"] if k == clip)
    out = {}
    for c, i in queries:
        if c != clip:
            continue
        a = max((j for j in keys if j < i), default=None)
        b = min((j for j in keys if j > i), default=None)
        if a is None or b is None or b - a > 16:
            continue
        p = interpolate(model["poses"][c, a], model["poses"][c, b], (i - a) / (b - a))
        out[c, i] = (other, model["xyz"], p, [a, b])
    return out


def conditional(xyz, pred, pts, j, f):
    """Separate experiment. Supply other points in the view, never point j."""
    known = np.isfinite(pts[:, 0])
    known[j] = False
    if known.sum() < 3:
        return None
    p0 = np.array(pred["pose"])

    def residual(p):
        r = project(xyz[known], p, f) - pts[known]
        return np.r_[r.ravel(), 8 * (p - p0) / [45, 25, 30, 150, 150, 50]]

    ans = least_squares(
        residual,
        p0,
        bounds=(
            np.r_[p0[:3] - [120, 50, 100], -720, -1280, 12],
            np.r_[p0[:3] + [120, 50, 100], 1440, 2560, 620],
        ),
        x_scale="jac",
        max_nfev=80,
    )
    if not ans.success:
        raise RuntimeError(ans.message)
    return project(xyz[j : j + 1], ans.x, f)[0]


def similarity(prior, pts, j):
    """Track an unobserved anchor by a similarity fitted to the remaining points."""
    a = np.array([v if v is not None else [np.nan] * 2 for v in prior], float)
    known = np.isfinite(pts[:, 0]) & np.isfinite(a[:, 0])
    known[j] = False
    if not np.isfinite(a[j]).all() or known.sum() < 3:
        return None
    # Complex multiplication represents uniform scale and 2D rotation.
    z = a[:, 0] + 1j * a[:, 1]
    design = np.column_stack((z, np.ones(len(z))))
    uv = pts[known, 0] + 1j * pts[known, 1]
    out = design[j] @ np.linalg.lstsq(design[known], uv, rcond=None)[0]
    return np.array([out.real, out.imag])


def parallelogram(pts, j):
    """Affine carton baseline. Complete a face using only its other corners."""
    candidates = []
    for a, b in ((1, 2), (1, 4), (2, 4)):
        rest = pts[[j ^ a, j ^ b, j ^ a ^ b]]
        if np.isfinite(rest).all():
            candidates.append(rest[0] + rest[1] - rest[2])
    if candidates:
        return np.mean(candidates, axis=0)
    return None


def stats(values):
    if not values:
        return {"n": 0}
    a = np.asarray(values)
    return {
        "n": len(a),
        "median_px": float(np.median(a)),
        "p90_px": float(np.percentile(a, 90)),
        "mean_px": float(np.mean(a)),
        "within_15": float(np.mean(a <= 15)),
    }


def confusion(y, hat):
    y, hat = np.asarray(y, bool), np.asarray(hat, bool)
    tp, tn, fp, fn = [int(q.sum()) for q in (y & hat, ~y & ~hat, ~y & hat, y & ~hat)]
    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "n": len(y),
        "accuracy": float(np.mean(y == hat)) if len(y) else None,
        "hidden_recall": tn / (tn + fp) if tn + fp else None,
        "visible_recall": tp / (tp + fn) if tp + fn else None,
    }


def aggregate(rows):
    known = [r for r in rows if r["truth"] != "?"]
    out = {}
    for k in ("visible", "near", "layered"):
        out[k] = confusion(
            [r["truth"] is not None for r in known], [r[k] for r in known]
        )
    for k in ("uv", "linear", "conditional", "similarity", "parallelogram"):
        out[k] = stats([r["errors"][k] for r in known if k in r["errors"]])
    for first, second in (
        ("uv", "linear"),
        ("conditional", "similarity"),
        ("conditional", "parallelogram"),
    ):
        pairs = [
            r["errors"] for r in known if first in r["errors"] and second in r["errors"]
        ]
        out[f"{first}_vs_{second}"] = {
            first: stats([r[first] for r in pairs]),
            second: stats([r[second] for r in pairs]),
            "wins": sum(r[first] < r[second] for r in pairs),
        }
    return out


def observed_sources(obj, model, train, pose, f):
    """Retrieve two actual observations per anchor by object-local viewing ray."""

    def rays(p):
        cams = -(matrix(p).swapaxes(-1, -2) @ translation(p, f)[..., None])[..., 0]
        directions = cams[..., None, :] - model["xyz"]
        return directions / np.linalg.norm(directions, axis=-1, keepdims=True)

    keys = list(model["poses"])
    dots = (rays(np.stack(list(model["poses"].values()))) * rays(pose)).sum(-1)
    diffs = np.degrees(np.arccos(np.clip(dots, -1, 1)))
    out = {}
    for j, n in enumerate(NAMES[obj]):
        sources = []
        for idx in np.argsort(diffs[:, j], kind="stable"):
            k = keys[idx]
            xy = train[k]["points"][n]
            if isinstance(xy, list):
                sources.append(
                    {
                        "clip": k[0],
                        "i": k[1],
                        "xy": xy,
                        "angle_deg": float(diffs[idx, j]),
                    }
                )
                if len(sources) == 2:
                    break
        out[n] = sources
    return out


def evaluate(obj, model, train, target, f, with_anchors=True, context=None):
    predicted = blind(obj, model, train, tuple(target), f)
    frames = []
    for (c, i), pred in predicted.items():
        group = next(kind for kind, ids in TEST[obj][c].items() if i in ids)
        sources = observed_sources(obj, model, train, pred["pose"], f)
        ref = target[c, i]
        pts = coords(obj, ref)
        frame = {
            "clip": c,
            "i": i,
            "group": group,
            "pose": pred["pose"],
            "bracket": pred["bracket"],
            "points": {},
        }
        layered = np.array(pred["visible"])
        if context and (c, i) in context:
            other, xyz, p, bracket = context[c, i]
            frame["foreground"] = {
                "object": other,
                "bracket": bracket,
                "pose": p.tolist(),
            }
            layered &= ~contains(other, xyz, p, f, pred["uv"])
        for j, n in enumerate(NAMES[obj]):
            row = {
                "sources": sources[n],
                "layered": bool(layered[j]),
                "truth": ref["points"][n],
                **{k: pred[k][j] for k in ("visible", "near", "uv", "linear")},
                "errors": {},
            }
            if np.isfinite(pts[j]).all():
                if with_anchors:
                    ans = conditional(model["xyz"], pred, pts, j, f)
                    alt = similarity(pred["linear"], pts, j)
                    if ans is not None:
                        row["conditional"] = ans.tolist()
                    if alt is not None:
                        row["similarity"] = alt.tolist()
                    if obj == "box":
                        simple = parallelogram(pts, j)
                        if simple is not None:
                            row["parallelogram"] = simple.tolist()
                for key in (
                    "uv",
                    "linear",
                    "conditional",
                    "similarity",
                    "parallelogram",
                ):
                    if row.get(key) is not None:
                        row["errors"][key] = float(np.linalg.norm(pts[j] - row[key]))
            frame["points"][n] = row
        frames.append(frame)
    by = {}
    for kind in ["all", "steady", "turn", "blocked", "supplement", 21, 22]:
        rs = [
            row
            for fr in frames
            if kind in ("all", fr["group"], fr["clip"])
            for row in fr["points"].values()
        ]
        if rs:
            by[str(kind)] = aggregate(rs)
    by["primary"] = aggregate(
        [
            r
            for fr in frames
            if fr["group"] != "supplement"
            for r in fr["points"].values()
        ]
    )
    for n in NAMES[obj]:
        by[n] = aggregate([fr["points"][n] for fr in frames])
    return frames, by


def unusual_views(obj, train, target, frames, f):
    """Post-hoc stress tests, separate from the fixed primary split."""
    if obj == "ninja":
        # Yaws are read only AFTER projecting, to group existing errors.
        angles_train = np.array([r["yaw"] for r in train.values()])
        gap = {}
        for key, r in target.items():
            distance = float(np.min(abs((r["yaw"] - angles_train + 180) % 360 - 180)))
            if distance >= 15:
                gap[key] = distance
        cases = [fr for fr in frames if (fr["clip"], fr["i"]) in gap]
        return {
            "minimum_yaw_gap": 15,
            "samples": [[c, i, d] for (c, i), d in gap.items()],
            "metrics": aggregate([r for fr in cases for r in fr["points"].values()]),
        }
    # Remove the whole sideways segment from shape and pose estimation.
    # The long gap also removes useful timing information about the turn.
    reduced = {k: r for k, r in train.items() if not (k[0] == 22 and 34 <= k[1] <= 40)}
    queries = {k: r for k, r in target.items() if k[0] == 22 and 34 <= k[1] <= 40}
    fit_reduced = fit(obj, reduced, f)
    cases, by = evaluate(obj, fit_reduced, reduced, queries, f)
    return {
        "removed": [list(k) for k in train if k not in reduced],
        "frames": cases,
        "xyz": fit_reduced["xyz"].tolist(),
        "metrics": by["all"],
    }


def run(obj, f, sensitivity=True):
    train, target = split(obj, load(obj))
    model = fit(obj, train, f)
    other = "box" if obj == "ninja" else "ninja"
    context = layer_context(obj, split(other, load(other))[0], tuple(target), f)
    frames, metrics = evaluate(obj, model, train, target, f, context=context)
    shapes = {}
    if sensitivity:
        for label, sub, focal in [
            ("low_f", train, 0.8 * f),
            ("high_f", train, 1.25 * f),
            *[
                (f"clip_{c}", {k: v for k, v in train.items() if k[0] == c}, f)
                for c in (21, 22)
            ],
        ]:
            alt = fit(obj, sub, focal)
            q = {
                "xyz": alt["xyz"].tolist(),
                "f": focal,
                "train_median_px": alt["median_px"],
            }
            if sub is train:
                q["blind"] = evaluate(obj, alt, train, target, focal, False)[1]["all"][
                    "uv"
                ]
            shapes[label] = q
    return {
        "names": list(NAMES[obj]),
        "xyz": model["xyz"].tolist(),
        "unit": "approximate helmet diameter" if obj == "ninja" else "carton width",
        "train": {
            k: model[k] for k in ("median_px", "p90_px", "n_points", "iterations")
        },
        "fit_poses": [
            {"clip": c, "i": i, "pose": p.tolist()}
            for (c, i), p in model["poses"].items()
        ],
        "skipped_train": [list(k) for k in train if k not in model["poses"]],
        "frames": frames,
        "metrics": metrics,
        "sensitivity": shapes,
        "unusual_views": unusual_views(obj, train, target, frames, f),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--focal", type=float, default=1000)
    args = parser.parse_args()
    if not np.isfinite(args.focal) or args.focal <= 0:
        parser.error("Focal length must be positive")
    data = {
        "center": CENTER.tolist(),
        "focal": args.focal,
        "objects": {obj: run(obj, args.focal) for obj in NAMES},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    for obj, r in data["objects"].items():
        print(obj, len(r["fit_poses"]), "fit,", len(r["frames"]), "hidden")
        for k in ("all", "turn", "steady", "blocked"):
            group = r["metrics"][k]
            print(
                k,
                [
                    (m, group[m]["n"], round(group[m].get("median_px", 0), 2))
                    for m in ("uv", "linear", "conditional", "similarity")
                ],
                group["visible"],
            )


if __name__ == "__main__":
    main()
