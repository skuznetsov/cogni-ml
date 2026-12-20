"""Exercise the registered ninja arm in native Studio and check saved SLM frames."""

import argparse
import json
from pathlib import Path
from statistics import median
from urllib.parse import urlparse
from urllib.request import urlopen

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates, maximum_filter

from qwen_image21_scene_affine_packet import _rig, validate
from qwen_image21_scene_affine_verify import capture
from qwen_image21_scene_cutout_verify import (
    check,
    expected,
    load_bank,
    request,
    check_png,
)

MODELS = {"qwen": 64, "ideogram": 128}
BENDS = {
    "up15": -15,
    "up30": -30,
    "up45": -45,
    "up55": -55,
    "down12": 12,
    "down25": 25,
    "down35": 35,
}


def bent(base, degrees):
    return dict(base, ninja=dict(base["ninja"], bend=degrees))


def cases():
    rest = dict(
        ninja=dict(x=2, y=2, z=1),
        box=dict(x=18, y=18, z=2),
        background="slate",
        cover="none",
    )
    tilted = dict(
        rest,
        ninja=dict(x=3.5, y=5.75, angle=-17, scale=1.23, z=2),
        box=dict(x=20, y=19, z=1),
        background="sand",
    )
    partial = dict(rest, box=dict(x=12.25, y=6, z=2))
    behind = dict(tilted, box=dict(tilted["ninja"], z=2, angle=73))
    covered = dict(tilted, cover="ninja")
    return {
        "rest": rest,
        **{key: bent(rest, angle) for key, angle in BENDS.items()},
        "return": rest,
        "tilted": tilted,
        "tilted_up": bent(tilted, -37.5),
        "tilted_down": bent(tilted, 28),
        "partial": partial,
        "partial_up": bent(partial, -55),
        "hidden": bent(behind, -55),
        "hidden_down": bent(behind, 35),
        "shutter": bent(covered, -55),
        "shutter_down": bent(covered, 35),
        "reveal": bent(tilted, -37.5),
        "restore": bent(rest, 0),
    }


def collect(root, url):
    timings = {}
    for model in MODELS:
        endpoint = f"{url}/api/scene-lab/memory/{model}/"
        with urlopen(endpoint + "background.png", timeout=180) as response:
            response.read()
            check(response.headers.get("X-Scene-Arm") == "1", "Missing arm metadata")
            rig = _rig(json.loads(response.headers["X-Scene-Arm-Rig"]))
        dest = root / "arm" / model
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "rig.json").write_text(json.dumps(rig, indent=2) + "\n")
        rows = {
            k: capture(endpoint, v, root / "arm" / model / k)
            for k, v in cases().items()
        }
        timings[model] = rows
        print(
            model,
            "first",
            rows["rest"]["ms"],
            "warm median",
            median(rows[k]["ms"] for k in BENDS),
            flush=True,
        )
    (root / "arm-timings.json").write_text(json.dumps(timings, indent=2) + "\n")


def sweep(root, url):
    # One request warms the selected codec. Keep per-angle outputs outside the repo.
    result = {}
    rest = cases()["rest"]
    for model in MODELS:
        endpoint = f"{url}/api/scene-lab/memory/{model}/"
        dest = root / "sweep" / model
        dest.mkdir(parents=True, exist_ok=True)
        warm, _ = request(endpoint, "cutout-decode", rest)
        check(warm == (root / "arm" / model / "rest.png").read_bytes(), "Warm-up drift")
        times = result[model] = {}
        for angle in range(-55, 36):
            png, ms = request(endpoint, "cutout-decode", bent(rest, angle))
            check_png(png, 512)
            (dest / f"{angle}.png").write_bytes(png)
            times[angle] = ms
        print(model, "sweep median", median(times.values()), flush=True)
    (root / "sweep-timings.json").write_text(json.dumps(result, indent=2) + "\n")


def rgba(path):
    with Image.open(path) as im:
        check(im.size == (512, 512), f"Wrong frame dimensions in {path.name}")
        return np.array(im.convert("RGBA"))


def local_coordinates(pose):
    """Map scene pixel centers into the unposed ninja tile."""
    p = pose["ninja"]
    y, x = np.indices((512, 512)) + 0.5
    dx = (x - p["x"] * 16 - 96) / p.get("scale", 1)
    dy = (y - p["y"] * 16 - 96) / p.get("scale", 1)
    a = np.radians(p.get("angle", 0))
    return 96 + dx * np.cos(a) + dy * np.sin(a), 96 - dx * np.sin(a) + dy * np.cos(a)


def fixed_pixels(pose, rig):
    """Bound the movable area and independently pin known parts of this asset."""
    _rig(rig)
    u, v = local_coordinates(pose)
    ex, ey = rig["elbow"]["x"], rig["elbow"]["y"]
    movable = (
        (u >= -0.5)
        & (u <= 192.5)
        & (v >= -0.5)
        & (v <= 192.5)
        & (rig["side"] * (u - rig["root_x"]) >= 0)
        & (v < rig["limit_y"])
        & (np.hypot(u - ex, v - ey) <= rig["radius"])
    )
    fixed = ~maximum_filter(movable, size=3)
    # Fixed shoulder and torso landmarks in the original ninja image.
    # These rectangles are independent of the predicted rig.
    pins = ((u >= 103) & (u < 119) & (v >= 79) & (v < 96)) | (
        (u >= 75) & (u < 115) & (v >= 120) & (v < 155)
    )
    if pose["ninja"].get("angle", 0) == 0 and pose["ninja"].get("scale", 1) == 1:
        # Independent full-height guard on the original 192 px observation.
        # Include the knee and everything on the torso side of the sleeve.
        pins |= (u < 131) | (v >= 126)
    return fixed | pins


def compare(current, baseline, fixed):
    changed = (current != baseline).any(axis=2)
    check(not (changed & fixed).any(), "A pinned region changed")
    return int(changed.sum())


def verify(root, model, channels):
    src = root / "arm" / model
    rig = _rig(json.loads((src / "rig.json").read_text()))
    codes, masks, _ = load_bank(root, model, channels)
    results = {}
    for key, pose in cases().items():
        raw = (src / f"{key}.slm").read_bytes()
        if key in ("rest", "return", "restore"):
            ref, counts = expected(codes, masks, pose, channels)
            check(raw == ref, "Grid scene drift")
            support = (
                np.frombuffer(raw, dtype="<u4")[-(512**2) :].reshape(512, 512) >= 512**2
            )
        else:
            counts = validate(raw, codes, masks, pose, channels, rig)
            support = np.any(
                np.frombuffer(raw, dtype="<u4")[-2 * 512**2 :].reshape(2, 512, 512)
                != 0,
                axis=0,
            )
        if key.startswith(("hidden", "shutter")):
            check(counts["ninja-cutout"] == 0, "Rear code leaked")
        current = rgba(src / f"{key}.png")
        plate = rgba(root / "layers" / model / (pose["background"] + ".png"))
        exterior = ~maximum_filter(support, size=3)
        check(
            np.array_equal(current[exterior], plate[exterior]), f"Plate drift at {key}"
        )
        entry = results[key] = dict(visible=counts, exterior=int(exterior.sum()))
        baseline = (
            "rest"
            if key in BENDS
            else {
                "tilted_up": "tilted",
                "tilted_down": "tilted",
                "partial_up": "partial",
            }.get(key)
        )
        if baseline:
            changed = compare(
                current, rgba(src / f"{baseline}.png"), fixed_pixels(pose, rig)
            )
            check(changed > 0, f"No motion at {key}")
            entry["changed_pixels"] = changed
    for a, b in (
        ("rest", "return"),
        ("rest", "restore"),
        ("hidden", "hidden_down"),
        ("shutter", "shutter_down"),
        ("tilted_up", "reveal"),
    ):
        for ext in ("slm", "png"):
            check(
                (src / f"{a}.{ext}").read_bytes() == (src / f"{b}.{ext}").read_bytes(),
                f"{a} vs {b} mismatch in {ext}",
            )
    return results


def track(root, model):
    """Find the distal silhouette directly in the PNG, without the renderer maps."""
    src = root / "arm" / model
    rest = rgba(src / "rest.png")
    plate = rgba(root / "layers" / model / "slate.png")
    rig = _rig(json.loads((src / "rig.json").read_text()))
    fixed = fixed_pixels(cases()["rest"], rig)
    y, x = np.indices((512, 512)) + 0.5
    # Rest pose is translated by 32 pixels in both axes.
    ex = 32 + rig["elbow"]["x"]
    ey = 32 + rig["elbow"]["y"]
    side = rig["side"]
    dx, dy = side * (x - ex), y - ey
    radius = np.hypot(dx, dy)
    # Keep the registered hand measurement from the manual-control study.
    # Sampling into the tapered sleeve confounds hand motion with deformation.
    region = (dx >= -4) & (dy < 22) & (radius >= 24) & (radius <= 44)
    limit = plate[region, :3].sum(axis=1) * 0.65

    def hand(frame):
        foreground = frame[region, :3].sum(axis=1) < limit
        check(foreground.sum() > 100, "Missing distal silhouette")
        center = np.array(
            [dx[region][foreground].mean(), dy[region][foreground].mean()]
        )
        return center, foreground

    rx, ry = dx[region], dy[region]
    start, silhouette = hand(rest)
    reference = np.zeros(region.shape, dtype=float)
    reference[region] = silhouette
    scores = {}
    for deg in range(-55, 36):
        path = root / "sweep" / model / f"{deg}.png"
        current = rgba(path)
        changed = compare(current, rest, fixed)
        check(
            bool(changed) == bool(deg), f"Unexpected stationary frame or drift at {deg}"
        )
        center, visible = hand(current)
        a = np.radians(deg)
        # A centroid alone could miss a lost fingertip. Compare to the rigidly
        # rotated rest silhouette, without consulting the feature coordinates.
        sx = ex + side * (rx * np.cos(a) + ry * np.sin(a)) - 0.5
        sy = ey + ry * np.cos(a) - rx * np.sin(a) - 0.5
        projected = map_coordinates(reference, [sy, sx], order=1) >= 0.5
        iou = (visible & projected).sum() / (visible | projected).sum()
        target = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ start
        error = float(np.linalg.norm(center - target))
        check(error < 1, f"Distal centroid missed its arc by {error:.2f} px at {deg}")
        scores[deg] = dict(
            centroid_error_px=error,
            silhouette_iou=float(iou),
            silhouette_area=int(visible.sum()),
            displacement_px=float(np.linalg.norm(center - start)),
            changed_pixels=changed,
        )
    for key, angle in dict(rest=0, **BENDS).items():
        check(
            (src / f"{key}.png").read_bytes()
            == (root / "sweep" / model / f"{angle}.png").read_bytes(),
            f"Revisit drift at {angle}",
        )
    return scores


def report(root, with_sweep):
    saved = {}
    for model, channels in MODELS.items():
        rig = _rig(json.loads((root / "arm" / model / "rig.json").read_text()))
        entry = saved[model] = {"rig": rig, "frames": verify(root, model, channels)}
        if with_sweep:
            scores = entry["angles"] = track(root, model)
            print(
                model,
                "peak centroid error",
                max(a["centroid_error_px"] for a in scores.values()),
                "median silhouette IoU",
                median(a["silhouette_iou"] for a in scores.values()),
            )
    (root / "arm-score.json").write_text(json.dumps(saved, indent=2) + "\n")

    if with_sweep:
        template = (
            Path(__file__).with_name("qwen_image21_scene_arm_gallery.html").read_text()
        )
        rigs = json.dumps({k: row["rig"] for k, row in saved.items()}, allow_nan=False)
        (root / "comparison.html").write_text(
            template.replace("/*RIGS*/null", rigs.replace("<", r"\u003c"))
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:18980")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument(
        "--sweep", action="store_true", help="Decode and save every integer arm angle"
    )
    args = parser.parse_args()
    if urlparse(args.url).hostname not in ("127.0.0.1", "localhost"):
        parser.error("Use local Studio")
    if not args.verify_only:
        collect(args.root, args.url.rstrip("/"))
    if args.sweep and not args.verify_only:
        sweep(args.root, args.url.rstrip("/"))
    report(args.root, args.sweep)
