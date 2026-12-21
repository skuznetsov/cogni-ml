"""Matched support fixtures and a one-way boundary between queries and labels."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from hy_pivot_photo import ANGLES, mounted_cases, photo_cases
from hy_pivot_real import real_cases


def bars(*, replication=False):
    """The visible cue moves between posts. Pin appearance and click do not."""
    for i in range(16 if replication else 20):
        rng = np.random.default_rng((183421 if replication else 91375) + i)
        group = "bar" if i < 16 else "hidden"
        variant = "near" if i < 8 else "remote" if i < 16 else "hidden"
        pair = f"{variant}-{i % 8:02d}" + ("-new" if replication else "")
        cx, cy = rng.integers([117, 88], [139, 112])
        arm = int(rng.integers(48, 61))
        turn = float(rng.uniform(-15, 15))
        camera = cv2.getRotationMatrix2D((float(cx), float(cy)), turn, 1)

        def world(x, y):
            return np.rint(camera @ [x, y, 1]).astype(int).tolist()

        points = [world(cx + side * arm, cy) for side in (-1, 1)]
        feet = [world(cx + side * arm, cy + 102) for side in (-1, 1)]
        grab = world(cx, cy)
        bg = rng.integers(16, 61, 3)
        paint = rng.integers(112, 235, 3).tolist()
        metal = rng.integers(86, 160, 3).tolist()
        base = np.clip(bg + rng.normal(0, 2, (256, 256, 1)), 0, 255).astype(np.uint8)
        sign = 1 if i % 2 else -1
        for answer in [0, 1]:
            frames = []
            for angle in ANGLES:
                im = base.copy()
                cv2.line(im, *feet, metal, 10, cv2.LINE_AA)
                rot = cv2.getRotationMatrix2D(tuple(points[answer]), sign * angle, 1)
                ends = [
                    tuple(np.rint(rot @ [*world(cx + s * 86, cy), 1]).astype(int))
                    for s in (-1, 1)
                ]
                cv2.line(im, *ends, paint, 26, cv2.LINE_AA)
                for end in ends:
                    cv2.circle(im, end, 16, paint, -1, cv2.LINE_AA)
                for j, (pin, foot) in enumerate(zip(points, feet)):
                    if j == answer or group == "hidden":
                        cv2.line(im, pin, foot, metal, 10, cv2.LINE_AA)
                    else:
                        r = 0.32 if variant == "near" else 0.73

                        def at(t):
                            return (
                                np.rint(np.array(pin) * (1 - t) + np.array(foot) * t)
                                .astype(int)
                                .tolist()
                            )

                        cv2.line(im, pin, at(r - 0.17), metal, 10, cv2.LINE_AA)
                        cv2.line(im, at(r + 0.17), foot, metal, 10, cv2.LINE_AA)
                    cv2.circle(im, pin, 10, (23, 29, 34), -1, cv2.LINE_AA)
                    cv2.circle(im, pin, 6, (225, 218, 180), -1, cv2.LINE_AA)
                frames.append(im)
            yield dict(
                id=f"{pair}-{answer}",
                group=group,
                pair=pair,
                points=points,
                grab=grab,
                answer=answer,
                frames=np.stack(frames),
                feet=feet,
                caption="Matched still, hidden attachment"
                if group == "hidden"
                else f"Break in the decorative bracket, {variant} from the pin",
            )


def path_gap(image, points, feet):
    """Privileged color continuity check along known fixture centerlines."""
    scores = []
    for p, f in zip(points, feet):
        xy = np.rint(np.linspace(p, f, 101)[11:95]).astype(int)
        colors = image[xy[:, 1], xy[:, 0]].astype(float)
        scores.append(
            float(np.mean(np.linalg.norm(colors - image[f[1], f[0]], axis=-1) > 20))
        )
    return scores


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def query(first, grab, frames):
    """Only bytes of the first frame and the click can affect this key."""
    ok, png = cv2.imencode(".png", first[:, :, ::-1])
    if not ok or first.shape != (256, 256, 3) or first.dtype != np.uint8:
        raise ValueError("Expected 256x256 RGB frame")
    data = png.tobytes()
    key = digest(data)
    path = frames / (key + ".png")
    if not path.exists():
        path.write_bytes(data)
    if digest(path.read_bytes()) != key:
        raise ValueError("Mismatched frame")
    return dict(image=str(path), grab=grab)


def collect(lab, cache=None):
    yield from bars()
    yield from mounted_cases(lab)
    yield from photo_cases(lab, markers=False)
    if cache:
        shots = json.loads((cache / "shots.json").read_text())
        real = [
            dict(row, frames=np.load(cache / (row["id"] + ".npy"))) for row in shots
        ]
    else:
        real = real_cases(lab)
    for shot in real:
        yield dict(shot, grab=np.mean(shot["points"], axis=0).tolist())


def save(rows, root):
    folder = root.resolve() / "frames"
    folder.mkdir(parents=True, exist_ok=False)
    cases = []
    queries = {}
    for row in rows:
        grab = row["grab"]
        paths = [query(im, grab, folder)["image"] for im in row["frames"]]
        if len(paths) != 8:
            raise ValueError("Need eight observation frames")
        request = dict(image=paths[0], grab=grab)
        key = digest(json.dumps(request, sort_keys=True).encode())[:16]
        if queries.setdefault(key, request) != request:
            raise ValueError("Request collision")
        cases.append(dict(row, frames=paths, key=key))
    for name, value in (("cases", cases), ("queries", dict(sorted(queries.items())))):
        (root / (name + ".json")).write_text(
            json.dumps(value, indent=2, allow_nan=False) + "\n"
        )
    print(len(cases), "labeled cases;", len(queries), "unique first-frame requests")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("lab", type=Path)
    p.add_argument("root", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--cache", type=Path)
    mode.add_argument(
        "--replication", action="store_true", help="Fresh near/remote pairs only"
    )
    args = p.parse_args()
    save(
        bars(replication=True) if args.replication else collect(args.lab, args.cache),
        args.root,
    )
