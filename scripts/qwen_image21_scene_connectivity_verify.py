"""Score source-only arm predictions and independently inspect native feature renders."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

MODELS = ("qwen", "ideogram")
MODES = ("feature", "flat", "shuffled", "feature-cut", "flat-cut", "shuffled-cut")
POINTS = ("palm", "elbow", "shoulder")
LIMITS = np.array([14, 20, 22])
Y, X = np.indices((192, 192), dtype=np.float32)


def point(value):
    p = np.asarray(value, dtype=float)
    if p.shape != (2,) or not np.isfinite(p).all() or (p < 0).any() or (p > 191).any():
        raise ValueError("Invalid point")
    return p


def classify(rig, label):
    """Return the closest coherent arm match, including ambiguous arms."""
    arms = label["arms"]
    if rig is None:
        return dict(match=False, clear=False, reason="abstain")
    if not arms:
        return dict(match=False, clear=False, reason="no labelled arm")
    p = np.stack([point(rig[k]) for k in POINTS])
    candidates = []
    for index, arm in enumerate(arms):
        errors = np.linalg.norm(p - np.stack([point(arm[k]) for k in POINTS]), axis=1)
        candidates.append(
            (bool((errors <= LIMITS).all()), bool(arm["clear"]), errors, index)
        )
    matched = [c for c in candidates if c[0]]
    best = min(
        matched or candidates, key=lambda c: (not c[1], float((c[2] / LIMITS).max()))
    )
    return dict(
        match=best[0],
        clear=best[0] and best[1],
        errors_px=best[2].tolist(),
        arm_index=best[3],
        reason="match" if best[0] else "landmark mismatch",
    )


def read_image(path):
    with Image.open(path) as image:
        if image.size != (192, 192) or image.mode not in ("RGB", "RGBA"):
            raise ValueError("Invalid native image")
        return np.array(image)


def disk(p, radius):
    x, y = point(p)
    return (X - x) ** 2 + (Y - y) ** 2 <= radius**2


def motion(rest, bent, rig, source_palm=None):
    """Track source palm gradient magnitude at the declared rotation and at rest."""
    palm, elbow = (
        point(rig["palm"] if source_palm is None else source_palm),
        point(rig["elbow"]),
    )
    angle = float(rig["angle"])
    if not np.isfinite(angle):
        raise ValueError("Invalid angle")
    c, s = np.cos(angle), np.sin(angle)
    rot = np.array([[c, -s], [s, c]])
    predicted = elbow + rot @ (palm - elbow)
    displacement = float(np.linalg.norm(predicted - palm))
    if displacement < 3:
        return dict(ok=False, reason="small displacement", displacement_px=displacement)

    def gradient(image):
        gray = cv2.cvtColor(image[:, :, :3], cv2.COLOR_RGB2GRAY).astype(np.float32)
        dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        return cv2.magnitude(dx, dy)

    a, b = gradient(rest), gradient(bent)
    dy, dx = np.mgrid[-5:6, -5:6].astype(np.float32)
    offsets = np.stack([dx, dy], axis=0).reshape(2, -1)

    def sample(image, xy):
        if (xy < 1).any() or (xy > 190).any():
            return None
        return cv2.remap(
            image,
            xy[0].reshape(11, 11).astype(np.float32),
            xy[1].reshape(11, 11).astype(np.float32),
            cv2.INTER_LINEAR,
        ).ravel()

    src = sample(a, palm[:, None] + offsets)
    expected = sample(b, predicted[:, None] + rot @ offsets)
    stationary = sample(b, palm[:, None] + offsets)
    if any(v is None for v in (src, expected, stationary)):
        return dict(ok=False, reason="patch outside image")

    def correlation(u, v):
        u, v = u - u.mean(), v - v.mean()
        if u.std() < 2 or v.std() < 2:
            return None
        return float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)))

    moved, still = correlation(src, expected), correlation(src, stationary)
    ok = (
        moved is not None
        and still is not None
        and moved >= 0.55
        and moved - still >= 0.12
    )
    return dict(
        ok=bool(ok),
        reason="tracked" if ok else "ambiguous or stationary",
        moved_corr=moved,
        stationary_corr=still,
        displacement_px=displacement,
    )


def inspect_native(root, model, key, rig, label):
    rest = read_image(root / model / f"{key}-rest.png")
    bent = read_image(root / model / f"{key}-bent.png")
    if rest.shape != bent.shape:
        raise ValueError("Image shape mismatch")
    changed = np.any(rest != bent, axis=2)
    coords = np.fromfile(root / "maps" / model / f"{key}.f32", dtype="<f4")
    coords = coords.reshape(192, 192, 2)
    if not np.isfinite(coords).all() or coords.min() < 0 or coords.max() > 191:
        raise ValueError("Invalid map")
    support = (np.abs(coords - np.stack([X, Y], axis=2)).max(axis=2) != 0).astype(
        np.uint8
    )
    if rig is None:
        ok = not bool(changed.any() or support.any())
        return dict(ok=ok, reason="abstention identity" if ok else "abstention changed")
    halo = cv2.dilate(support, np.ones((3, 3), np.uint8)).astype(bool)
    pins = disk(rig["body"], 12) | disk(rig["shoulder"], 7)
    body_known = label.get("body") is not None
    if body_known:
        pins |= disk(label["body"], 12)
    for arm in label["arms"]:
        pins |= disk(arm["shoulder"], 7)
    pinned_changes = int((changed & pins).sum())
    exterior_changes = int((changed & ~halo).sum())
    tracking = motion(rest, bent, rig)
    match = classify(rig, label)
    annotated = (
        motion(rest, bent, rig, label["arms"][match["arm_index"]]["palm"])
        if match["match"]
        else dict(ok=False, reason="no matching annotation")
    )
    angle = float(rig["angle"])
    c, s = np.cos(angle), np.sin(angle)
    elbow = point(rig["elbow"])
    predicted_target = elbow + np.array([[c, -s], [s, c]]) @ (
        point(rig["palm"]) - elbow
    )
    target_error = float(np.linalg.norm(point(rig["target"]) - predicted_target))
    target_ok = target_error <= 1.5
    ok = (
        body_known
        and target_ok
        and pinned_changes == 0
        and exterior_changes == 0
        and tracking["ok"]
        and annotated["ok"]
    )
    reason = annotated["reason"]
    if pinned_changes:
        reason = "pin changed"
    elif exterior_changes:
        reason = "exterior changed"
    elif not body_known:
        reason = "unknown body"
    elif not target_ok:
        reason = "target mismatch"
    elif not tracking["ok"]:
        reason = tracking["reason"]
    return dict(
        ok=bool(ok),
        reason=reason,
        pinned_changes=pinned_changes,
        exterior_changes=exterior_changes,
        changed_pixels=int(changed.sum()),
        motion=tracking,
        annotated_motion=annotated,
        body_known=body_known,
        target_error_px=target_error,
    )


def load_labels():
    labels = json.loads(
        (
            Path(__file__).resolve().parents[1]
            / "spec/fixtures/qwen_image21_scene_arms.json"
        ).read_text()
    )
    return labels


def first_clear(labels):
    # Probe one deterministic grab per eligible view with 5px pointer error.
    # Keep this evaluation-derived input out of the automatic experiment.
    clicks = {}
    for key, label in labels.items():
        arm = next((a for a in label["arms"] if a["clear"]), None)
        if arm:
            clicks[key] = (point(arm["palm"]) + [4, -3]).clip(0, 191).tolist()
    return clicks


def paired_elbows(predictions, labels, model, clicked):
    """Select pairs by endpoints only, before looking at either elbow or render."""
    pairs = {}
    for key, label in labels.items():
        entry = predictions[key][model]
        base, cut = entry["feature"], entry["feature-cut"]
        if not base or not cut or any(base[p] != cut[p] for p in ("palm", "shoulder")):
            continue
        arms = [a for a in label["arms"] if a["clear"]]
        if not arms:
            continue

        def distance(arm, name):
            return np.linalg.norm(point(base[name]) - point(arm[name]))

        arm = arms[0] if clicked else min(arms, key=lambda a: distance(a, "palm"))
        if distance(arm, "palm") > LIMITS[0] or distance(arm, "shoulder") > LIMITS[2]:
            continue
        pairs[key] = [
            float(np.linalg.norm(point(r["elbow"]) - point(arm["elbow"])))
            for r in (base, cut)
        ]
    if not pairs:
        return dict(count=0)
    errors = np.array(list(pairs.values()))
    delta = errors[:, 1] - errors[:, 0]
    return dict(
        count=len(pairs),
        fixed_median_px=float(np.median(errors[:, 0])),
        cut_median_px=float(np.median(errors[:, 1])),
        cut_better=int((delta < 0).sum()),
        cut_worse=int((delta > 0).sum()),
        ties=int((delta == 0).sum()),
        fixed_and_cut_px=pairs,
    )


def evaluate(root, clicked=False):
    labels = load_labels()
    if clicked:
        clicks = first_clear(labels)
        if clicks != json.loads((root / "pointers.json").read_text()):
            raise ValueError("unexpected simulated grab coordinates")
        labels = {k: labels[k] for k in clicks}
    predictions = json.loads((root / "predictions.json").read_text())
    if labels.keys() != predictions.keys():
        raise ValueError("Prediction and label IDs differ")
    assessment = {}
    stats = {
        model: {
            mode: dict(
                clear_frames=0,
                ambiguous_frames=0,
                no_arm_frames=0,
                predicted=0,
                abstentions=0,
                clear_matches=0,
                ambiguous_matches=0,
                native_ok=0,
                successes=0,
                first_clear_successes=0,
                identical_abstentions=0,
                pin_drift=0,
                exterior_changes=0,
                by_frame={
                    c: dict(predicted=0, abstentions=0, matches=0)
                    for c in ("clear", "ambiguous", "no_arm")
                },
            )
            for mode in MODES
        }
        for model in MODELS
    }
    for key, label in labels.items():
        category = (
            "clear"
            if any(a["clear"] for a in label["arms"])
            else "ambiguous"
            if label["arms"]
            else "no_arm"
        )
        preferred = next((i for i, a in enumerate(label["arms"]) if a["clear"]), None)
        assessment[key] = {}
        for model in MODELS:
            result = {}
            for mode in MODES:
                rig = predictions[key][model][mode]
                match = classify(rig, label)
                st = stats[model][mode]
                st[category + "_frames"] += 1
                st["abstentions" if rig is None else "predicted"] += 1
                bucket = st["by_frame"][category]
                bucket["abstentions" if rig is None else "predicted"] += 1
                bucket["matches"] += int(
                    match["clear"] if category == "clear" else match["match"]
                )
                if match["clear"]:
                    st["clear_matches"] += 1
                elif match["match"]:
                    st["ambiguous_matches"] += 1
                folder = root if mode == "feature" else root / mode
                native = inspect_native(folder, model, key, rig, label)
                reference = read_image(root / "control" / model / f"{key}.png")
                rest = read_image(folder / model / f"{key}-rest.png")
                if rest.shape[-1] == 3:
                    rest = np.concatenate(
                        [rest, np.full((*rest.shape[:2], 1), 255, np.uint8)], axis=2
                    )
                if not np.array_equal(reference, rest):
                    raise ValueError(
                        f"direct decoder replay differs on {key} {model} {mode}"
                    )
                ok = bool(match["clear"] and native["ok"])
                requested_arm = ok and match["arm_index"] == preferred
                st["first_clear_successes"] += int(requested_arm)
                if clicked:
                    ok = requested_arm
                st["successes"] += int(ok)
                if rig is None:
                    st["identical_abstentions"] += int(native["ok"])
                else:
                    st["native_ok"] += int(native["ok"])
                    st["pin_drift"] += int(native["pinned_changes"] > 0)
                    st["exterior_changes"] += native["exterior_changes"]
                result[mode] = dict(match, native=native, ok=ok)

            assessment[key][model] = result
    for model in MODELS:
        stats[model]["feature-cut"]["paired_elbows"] = paired_elbows(
            predictions, labels, model, clicked
        )
    return assessment, stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--emit-pointers", action="store_true")
    parser.add_argument("--clicked", action="store_true")
    args = parser.parse_args()
    if args.emit_pointers:
        (args.root / "pointers.json").write_text(
            json.dumps(first_clear(load_labels()), indent=2)
        )
        raise SystemExit
    assessment, stats = evaluate(args.root, args.clicked)
    for name, value in (("assessment.json", assessment), ("score.json", stats)):
        (args.root / name).write_text(
            json.dumps(value, indent=2, allow_nan=False) + "\n"
        )
