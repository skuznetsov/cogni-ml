"""Reproduce blinded detail restoration from the sparse tabletop experiment."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import cv2
import numpy as np

# Clip, sample, center in 720 x 1280 review coordinates, side in native pixels.
# Each target uses the two measured training sources for the indicated anchor.
CASES = {
    "sword": [(22, 64, 224, 385, 640), (21, 4, 476, 306, 544), (21, 0, 382, 95, 544)],
    "palm": [(22, 64, 521, 613, 544), (21, 4, 643, 485, 512), (21, 0, 559, 275, 512)],
    "text": [(22, 27, 216, 764, 700), (22, 26, 196, 758, 700), (22, 28, 206, 767, 700)],
}
REGIONS = {
    "sword": [(132, 68), (272, 68), (272, 285), (132, 285)],
    "palm": [(240, 177), (448, 177), (448, 365), (240, 365)],
    "text": [(96, 197), (414, 150), (421, 249), (108, 303)],
}
DETAILS = {
    "sword": "the missing upper part of the small dark ninja figurine's sword handle, including the end of the grip",
    "palm": "the missing part of the small dark ninja figurine's outstretched palm and fingers",
    "text": "the missing printed label on the carton, including all lettering, numbers, punctuation, rules and spacing",
}


def validate_sources(case):
    if len(case) != 3 or len({tuple(x[:2]) for x in case}) != 3:
        raise ValueError("Each target needs two distinct non-target observations")


def instruction(name, engine):
    a, b, c = [f"<image{i}>" if engine == "qwen" else f"image {i}" for i in (1, 2, 3)]
    return (
        f"Repair {a}. Reconstruct {DETAILS[name]} in the damaged region. "
        f"Copy the exact visible details of the same object in {b} and {c}. "
        f"Match the perspective, position, lighting and background of {a}. "
        "Continue the existing edges naturally, remove the gray patch and keep the rest unchanged."
    )


def region(name):
    return cv2.fillConvexPoly(
        np.zeros((512, 512), np.uint8), np.array(REGIONS[name], np.int32), 1
    ).astype(bool)


def erase(im, m):
    out = im.copy()
    out[m] = 128
    return out


def read(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Missing image {path}")
    return img


def write(path, im):
    if path.exists():
        raise FileExistsError(path)
    if not cv2.imwrite(str(path), im):
        raise OSError(path)


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def crop(source, key):
    c, i, x, y, side = key
    src = source / str(c) / f"{i:03d}.png"
    im = read(src)
    if im.shape != (3840, 2160, 3):
        raise ValueError(f"Expected original upright frame {src}")
    u = min(max(0, 3 * x - side // 2), 2160 - side)
    v = min(max(0, 3 * y - side // 2), 3840 - side)
    return cv2.resize(
        im[v : v + side, u : u + side], (512, 512), interpolation=cv2.INTER_AREA
    ), digest(src)


def prepare(root, source, landmarks):
    objects = json.loads(landmarks.read_text())["objects"]
    for name, case in CASES.items():
        validate_sources(case)
        obj, n = {
            "sword": ("ninja", "hilt"),
            "palm": ("ninja", "right"),
            "text": ("box", "tl"),
        }[name]
        q = objects[obj]
        target = next(r for r in q["frames"] if (r["clip"], r["i"]) == case[0][:2])
        expected = [(r["clip"], r["i"]) for r in target["points"][n]["sources"]]
        if expected != [k[:2] for k in case[1:]]:
            raise ValueError("Unexpected landmark references")
        folder = root / name
        folder.mkdir(parents=True, exist_ok=False)
        hashes = []
        for label, key in zip(("original", "ref1", "ref2"), case):
            im, h = crop(source, key)
            hashes.append(h)
            write(folder / (label + ".png"), im)
            if label == "original":
                m = region(name)
                write(folder / "mask.png", m.astype(np.uint8) * 255)
                write(folder / "masked.png", erase(im, m))
        if len(set(hashes)) != 3:
            raise ValueError("Repeated source content")
        (folder / "source.json").write_text(
            json.dumps(
                {
                    "crops": case,
                    "source_sha256": hashes,
                    "polygon": REGIONS[name],
                    "area": int(m.sum()),
                    "anchor": n,
                },
                indent=2,
            )
            + "\n"
        )


# Measured on the damaged target and the two reference images. For the
# figurine these are the visible shaft and cuff, never the missing endpoints.
# The carton has four outer print-frame junctions on the visible plane.
ANCHORS = {
    "sword": [
        [(196, 411), (206, 287)],
        [(177, 385), (202, 284)],
        [(200, 411), (225, 305)],
    ],
    "palm": [
        [(232, 228), (225, 338)],
        [(273, 248), (269, 337)],
        [(314, 244), (312, 357)],
    ],
    "text": [
        [(86, 198), (425, 145), (445, 445), (129, 507)],
        [(89, 194), (429, 141), (451, 443), (134, 503)],
        [(88, 183), (428, 131), (450, 430), (133, 493)],
    ],
}

# Restrict agreement on the sword to the grip. Both donors have a dark
# backdrop that would otherwise be mistaken for a well-supported surface.
GRIPS = [
    [(156, 385), (225, 131), (260, 143), (198, 390)],
    [(178, 411), (240, 146), (279, 157), (221, 416)],
]


def transform(points, target):
    src, dst = np.float32(points), np.float32(target)
    if len(src) == 4:
        return cv2.getPerspectiveTransform(src, dst)
    dx, dy = src[1] - src[0]
    u, v = dst[1] - dst[0]
    a, b = (
        (u * dx + v * dy) / (dx * dx + dy * dy),
        (v * dx - u * dy) / (dx * dx + dy * dy),
    )
    h = np.array([[a, -b, 0], [b, a, 0], [0, 0, 1]], np.float64)
    h[:2, 2] = dst[0] - h[:2, :2] @ src[0]
    return h


def register(name, masked, m, refs):
    if not np.array_equal(m, region(name)) or not (masked[m] == 128).all():
        raise ValueError("All hidden pixels must be erased before registration")
    if len(refs) != 2 or any(ref.shape != masked.shape for ref in refs):
        raise ValueError("Expected two equal-size references")
    target, *donors = ANCHORS[name]
    warps = []
    support = m.copy()
    for i, (im, points) in enumerate(zip(refs, donors)):
        h = transform(points, target)
        valid = cv2.warpPerspective(np.ones(m.shape, np.float32), h, (512, 512))
        support &= valid > 0.999
        if i == 0 and not (valid[m] > 0.999).all():
            raise ValueError("The primary reference does not span the test region")
        warped = cv2.warpPerspective(im, h, (512, 512))
        warps.append(warped)
        if name == "sword":
            grip = cv2.fillConvexPoly(
                np.zeros(m.shape, np.uint8), np.int32(GRIPS[i]), 1
            )
            support &= (
                cv2.warpPerspective(grip, h, (512, 512), flags=cv2.INTER_NEAREST) > 0
            )
        if name != "text":
            support &= cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY) < 115
    # Transfer uses the first donor. The second independently gates which
    # portions to lock in the hybrid, without looking at the held-out crop.
    direct = masked.copy()
    direct[m] = warps[0][m]
    difference = cv2.absdiff(*warps).mean(axis=2).astype(np.float32)
    support &= cv2.blur(difference, (5, 5)) <= 18
    trusted = cv2.erode(support.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return direct, trusted


def transfer(root, name):
    folder = root / name
    inputs = ["masked", "mask", "ref1", "ref2"]
    masked, mask, *refs = [read(folder / (k + ".png")) for k in inputs]
    m = mask[:, :, 0] == 255
    direct, trusted = register(name, masked, m, refs)
    missing = m & ~trusted
    if not (missing.any() and trusted.any()):
        raise ValueError(f"{name}: degenerate hybrid test")
    write(folder / "transfer.png", direct)
    write(folder / "partial.png", erase(direct, missing))
    write(folder / "missing.png", missing.astype(np.uint8) * 255)
    record = {
        "inputs": {k: digest(folder / (k + ".png")) for k in inputs},
        "trusted": int(trusted.sum()),
        "missing": int(missing.sum()),
    }
    (folder / "transfer.json").write_text(json.dumps(record, indent=2) + "\n")
    print(name, record["trusted"], record["missing"])


def native(root, work, name, engine, hybrid):
    folder = root / name
    method = ("hybrid_" if hybrid else "") + engine
    base = folder / ("partial.png" if hybrid else "masked.png")
    mask = folder / ("missing.png" if hybrid else "mask.png")
    dest = folder / (method + ".png")
    if dest.exists():
        raise FileExistsError(dest)
    prefix, vars_ = {
        "qwen": ("qwen_image21", ["QWEN_IMAGE21_MODEL_DIR", "QWEN_IMAGE21_GGUF"]),
        "ideogram": (
            "ideogram46",
            ["IDEOGRAM46_BF16_MODEL_DIR", "IDEOGRAM46_PACKED_MODEL_DIR"],
        ),
    }[engine]
    paths = [Path(os.environ[var]) for var in vars_]
    job = work / (name + "-" + method)
    work.mkdir(parents=True, exist_ok=True)
    if job.exists():
        raise FileExistsError(job)
    script = Path(__file__).resolve().with_name(prefix + "_generate_native.sh")
    prompt = instruction(name, engine)
    refs = [folder / "ref1.png", folder / "ref2.png"]
    inputs = {p.name: digest(p) for p in [base, mask, *refs]}
    cmd = [
        "/bin/bash",
        script,
        "--edit",
        "--mask",
        mask,
        "--edit-reference-image",
        refs[0],
        "--edit-reference-image",
        refs[1],
        "--context-window",
        "0,0,512,512",
        *paths,
        base,
        job,
        "1729",
        prompt,
        "12",
    ]
    print(f"Starting {job.name}", flush=True)
    start = time.monotonic()
    with open(job.with_suffix(".log"), "xb") as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)
    secs = time.monotonic() - start
    result = job / "image.png"
    shutil.copyfile(result, dest)
    record = {
        "method": method,
        "steps": 12,
        "seed": 1729,
        "prompt": prompt,
        "wall_s": secs,
        "inputs": inputs,
        "output_sha256": digest(dest),
    }
    (folder / (method + ".json")).write_text(json.dumps(record, indent=2) + "\n")
    print(f"Finished {job.name} {secs:.2f} s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    sub = parser.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--source", type=Path, required=True)
    prep.add_argument("--landmarks", type=Path, required=True)
    sub.add_parser("transfer")
    run = sub.add_parser("render")
    run.add_argument("--work", type=Path, required=True)
    run.add_argument("--cases", nargs="+", choices=list(CASES), default=list(CASES))
    run.add_argument(
        "--engines",
        nargs="+",
        choices=["qwen", "ideogram"],
        default=["qwen", "ideogram"],
    )
    run.add_argument("--hybrid", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.root, args.source, args.landmarks)
    elif args.action == "transfer":
        for name in CASES:
            transfer(args.root, name)
    else:
        for name in args.cases:
            for engine in args.engines:
                native(args.root, args.work, name, engine, args.hybrid)


if __name__ == "__main__":
    main()
