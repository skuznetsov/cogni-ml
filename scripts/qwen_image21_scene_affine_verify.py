"""Exercise live native transforms and compare exports with independent maps."""

import argparse
import json
from pathlib import Path
from statistics import median
from urllib.parse import urlparse

import numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter

from qwen_image21_scene_cutout_verify import (
    STATES,
    OVERLAPS,
    check,
    check_png,
    digest,
    expected,
    load_bank,
    request,
)


def scene(dx=0, dy=0, angle=0, scale=1, inset=2):
    def place(x, z):
        return dict(x=x + dx / 16, y=x + dy / 16, z=z, angle=angle, scale=scale)

    return dict(
        ninja=place(inset, 1),
        box=place(20 - inset, 2),
        background="slate",
        cover="none",
    )


POSES = {
    "identity": scene(),
    "quarter": scene(0.25),
    "half": scene(0.5),
    "pixel": scene(1),
    "diagonal": scene(5.25, -3.5),
    "rotate15": scene(angle=15),
    "rotate45": scene(angle=45, inset=2.625),
    "rotate90": scene(angle=90),
    "shrink": scene(scale=0.75),
    "grow": scene(scale=1.25),
    "combined": scene(0.25, -0.5, 21, 0.93),
    "reverse": scene(-1.5, 2.25, -32, 0.89),
    # Additional poses separate from the initial interpolation comparison.
    "counterclockwise": scene(angle=-90),
    "zoom_turn": scene(0.75, 0.5, 30, 1.07, 3.125),
    "independent": dict(
        ninja=dict(x=2.25, y=3, z=2, angle=120, scale=0.8),
        box=dict(x=17.5, y=17.25, z=1, angle=-67, scale=0.92),
        background="slate",
        cover="none",
    ),
}


def guards():
    base = POSES["combined"]
    overlap = dict(base, box=dict(base["ninja"], z=2))
    partial = dict(
        base,
        box=dict(x=6, y=3, z=1, angle=-36, scale=0.83),
        ninja=dict(base["ninja"], z=2),
        background="sand",
    )
    return {
        "hide_ninja": dict(base, cover="ninja"),
        "hide_box": dict(base, cover="box"),
        "coincident": overlap,
        "quarter_cover": dict(overlap, ninja=dict(overlap["ninja"], angle=111)),
        "nested_cover": dict(
            overlap, ninja=dict(overlap["ninja"], angle=-5, scale=0.6)
        ),
        "tie": dict(overlap, box=dict(overlap["box"], z=1)),
        "partial": partial,
        "clipped": dict(scene(angle=45, scale=1.5, inset=0), background="sand"),
        "reveal": base,
        "restore": POSES["identity"],
    }


def capture(endpoint, pose, dest):
    raw, export_ms = request(endpoint, "cutout-latent", pose)
    png, ms = request(endpoint, "cutout-decode", pose)
    check_png(png, 512)
    dest.parent.mkdir(exist_ok=True, parents=True)
    dest.with_suffix(".slm").write_bytes(raw)
    dest.with_suffix(".png").write_bytes(png)
    return dict(ms=ms, export_ms=export_ms, slm=digest(raw), png=digest(png))


def run(root, url, previous):
    results = {}
    (root / "poses.json").write_text(json.dumps(POSES, indent=2) + "\n")
    for model in ("qwen", "ideogram"):
        endpoint = f"{url}/api/scene-lab/memory/{model}/"
        rows = results[model] = {}
        for folder, poses in (("affine", POSES), ("guards", guards())):
            for label, pose in poses.items():
                rows[label] = capture(endpoint, pose, root / folder / model / label)
        for a, b in (
            ("coincident", "tie"),
            ("coincident", "quarter_cover"),
            ("coincident", "nested_cover"),
            ("combined", "reveal"),
            ("identity", "restore"),
        ):
            for kind in ("slm", "png"):
                check(rows[a][kind] == rows[b][kind], f"{model} {a} vs {b} {kind}")
        if previous:
            comparisons = 0
            for bg in ("slate", "sand"):
                for key, (objects, cover) in {**STATES, **OVERLAPS}.items():
                    pose = dict(objects, background=bg, cover=cover)
                    for action, ext in (("latent", "slm"), ("decode", "png")):
                        raw, _ = request(endpoint, f"cutout-{action}", pose)
                        ref = previous / "proof" / model / bg / f"{key}.{ext}"
                        check(raw == ref.read_bytes(), f"Legacy drift: {ref}")
                        comparisons += 1
            rows["legacy_files_matched"] = comparisons
        rows["warm_affine_median_ms"] = median(
            rows[k]["ms"] for k in POSES if k != "identity"
        )
        print(model, rows["warm_affine_median_ms"], flush=True)
    (root / "timings.json").write_text(json.dumps(results, indent=2) + "\n")


def verify(root):
    from qwen_image21_scene_affine_packet import validate

    counts = {}
    for model, channels in (("qwen", 64), ("ideogram", 128)):
        codes, masks, _ = load_bank(root, model, channels)
        counts[model] = {}
        for folder, poses in (("affine", POSES), ("guards", guards())):
            for label, pose in poses.items():
                raw = (root / folder / model / f"{label}.slm").read_bytes()
                if label in ("identity", "restore"):
                    grid = {
                        k: dict(v, x=int(v["x"]), y=int(v["y"]))
                        if isinstance(v, dict)
                        else v
                        for k, v in pose.items()
                    }
                    ref, visible = expected(codes, masks, grid, channels)
                    check(ref == raw, f"Unexpected SLM1 output: {model} {label}")
                else:
                    visible = validate(raw, codes, masks, pose, channels)
                # Every nonzero coverage entry and source coordinate has
                # already passed the independent map check above. Only one
                # 3x3 projection follows inter-layer feature assembly.
                if raw[:4] == b"SLM2":
                    words = np.frombuffer(raw, dtype="<u4")[-2 * 512**2 :].reshape(
                        2, 512, 512
                    )
                    support = np.any(words != 0, axis=0)
                else:
                    words = np.frombuffer(raw, dtype="<u4")[-(512**2) :].reshape(
                        512, 512
                    )
                    support = words >= 512**2
                exterior = ~maximum_filter(support, size=3)
                with Image.open(root / folder / model / f"{label}.png") as image:
                    actual = np.asarray(image.convert("RGBA"))
                with Image.open(
                    root / "layers" / model / (pose["background"] + ".png")
                ) as image:
                    plate = np.asarray(image.convert("RGBA"))
                check(
                    exterior.any()
                    and np.array_equal(actual[exterior], plate[exterior]),
                    f"Unexpected background change: {model} {label}",
                )
                counts[model][label] = dict(
                    visible=visible, exterior_rgba_equal=int(exterior.sum())
                )
    (root / "verified-maps.json").write_text(json.dumps(counts, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:18979")
    parser.add_argument(
        "--previous", type=Path, help="Prior SLM1 proof directory parent"
    )
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if urlparse(args.url).hostname not in ("127.0.0.1", "localhost"):
        parser.error("Use a local Studio")
    if not args.verify_only:
        run(args.root, args.url.rstrip("/"), args.previous)
    verify(args.root)
