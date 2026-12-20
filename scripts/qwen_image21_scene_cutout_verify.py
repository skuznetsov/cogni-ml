"""Verify Studio cutout ownership and latent slots against independent NumPy references."""

import argparse
import hashlib
import io
import json
import struct
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image

from qwen_image21_scene_memory_verify import MOVED, START, check

STATES = {
    "start": (START, "none"),
    "moved": (MOVED, "none"),
    "hide_ninja": (MOVED, "ninja"),
    "return_ninja": (MOVED, "none"),
    "hide_box": (MOVED, "box"),
    "return_box": (MOVED, "none"),
    "extra": ({"ninja": dict(x=14, y=17, z=2), "box": dict(x=1, y=2, z=1)}, "none"),
}
OVERLAPS = {
    "partial_overlap": (
        {"ninja": dict(x=5, y=5, z=2), "box": dict(x=10, y=9, z=1)},
        "none",
    ),
    "box_in_front": (
        {"ninja": dict(x=5, y=5, z=1), "box": dict(x=5, y=5, z=2)},
        "none",
    ),
    "box_wins_tie": (
        {"ninja": dict(x=5, y=5, z=1), "box": dict(x=5, y=5, z=1)},
        "none",
    ),
}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def request(endpoint, action, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = Request(
        endpoint + action, data=data, headers={"Content-Type": "application/json"}
    )
    with urlopen(req, timeout=180) as response:
        raw = response.read()
        check(
            len(raw) == int(response.headers["Content-Length"]) and bool(raw),
            f"Truncated {action}",
        )
        ms = response.headers.get("X-Scene-Ms")
        if body is not None:
            check(ms is not None, f"Missing timing: {action}")
        return raw, float(ms) if ms is not None else None


def check_png(raw, size):
    with Image.open(io.BytesIO(raw)) as image:
        check(
            image.format == "PNG" and image.size == (size, size),
            "Unexpected PNG format or dimensions",
        )
        image.load()


def load_bank(root, model, channels):
    folder = root / "bank" / model
    names = ("ninja-cutout", "box-cutout", "shutter", "slate", "sand")
    codes, masks, files = {}, {}, {}
    for name in names:
        raw = (folder / f"{name}.f32").read_bytes()
        n = 12 if name in names[:3] else 32
        check(len(raw) == n * n * channels * 4, f"Invalid code size: {name}")
        codes[name] = np.frombuffer(raw, dtype="<u4").reshape(n, n, channels)
        png = (folder / f"{name}.png").read_bytes()
        check_png(png, 192 if n == 12 else 512)
        if n == 12:
            with Image.open(io.BytesIO(png)) as image:
                check(image.mode == "RGBA", f"Expected RGBA: {name}")
                alpha = np.asarray(image)[..., 3]
                check(np.isin(alpha, (0, 255)).all(), f"Nonbinary alpha: {name}")
                if name != "ninja-cutout":
                    check((alpha == 255).all(), f"Expected opaque {name}")
                masks[name] = alpha == 255
        files[name] = {"f32": raw, "png": png}
    return codes, masks, files


def expected(codes, masks, pose, channels):
    # Compute ownership in pixel space, independently of server token assembly.
    background = pose["background"]
    cover = pose["cover"]
    yy, xx = np.indices((512, 512))
    index = (yy * 512 + xx).astype("<u4")
    priority = np.full((512, 512), -100, dtype=np.int32)
    owners = np.full((512, 512), -1, dtype=np.int8)
    objects = (("ninja", "ninja-cutout", 0), ("box", "box-cutout", 1))
    for obj, name, slot in objects:
        p = pose[obj]
        x, y = p["x"] * 16, p["y"] * 16
        check(0 <= x <= 320 and 0 <= y <= 320, "Object outside scene")
        local_y, local_x = yy - y, xx - x
        inside = (local_x >= 0) & (local_x < 192) & (local_y >= 0) & (local_y < 192)
        inside &= masks[name][local_y.clip(0, 191), local_x.clip(0, 191)]
        rank = p["z"] * 2 + slot
        win = inside & (rank > priority)
        priority[win] = rank
        owners[win] = slot
        index[win] = 262144 + slot * 36864 + local_y[win] * 192 + local_x[win]
    if cover != "none":
        p = pose[cover]
        x, y = p["x"] * 16, p["y"] * 16
        local_y, local_x = yy - y, xx - x
        win = (local_x >= 0) & (local_x < 192) & (local_y >= 0) & (local_y < 192)
        owners[win] = 2
        index[win] = 262144 + 2 * 36864 + local_y[win] * 192 + local_x[win]
    slots = [codes[background]]
    counts = {}
    for slot, name in enumerate(("ninja-cutout", "box-cutout", "shutter")):
        counts[name] = int((owners == slot).sum())
        slots.append(
            codes[name] if counts[name] else np.zeros((12, 12, channels), dtype="<u4")
        )
    raw = b"SLM1" + struct.pack("<I", channels)
    raw += b"".join(a.tobytes() for a in slots) + index.tobytes()
    return raw, counts


def isolated_features(root, model, bg):
    """Independent per-layer native PNGs from the one-shot import codec."""
    refs = []
    for name in (bg, "ninja-cutout", "box-cutout", "shutter"):
        with Image.open(root / "layers" / model / f"{name}.png") as image:
            size = 512 if name == bg else 192
            check(image.size == (size, size), f"Bad reference shape: {name}")
            refs.append(np.asarray(image.convert("RGB")).reshape(-1, 3))
    return np.concatenate(refs)


def check_interiors(packet, png, refs, label):
    # The final 3x3 convolution can mix layers exactly where ownership
    # changes in a 3x3 neighborhood. Bound that effect on actual native RGB.
    index = np.frombuffer(packet, dtype="<u4")[-512 * 512 :].reshape(512, 512)
    owner = ((index.astype(np.int32) - 512 * 512) // (192 * 192) + 1).clip(0, 3)
    padded = np.pad(owner, 1, mode="edge")
    interior = np.ones_like(owner, dtype=bool)
    for y in range(3):
        for x in range(3):
            interior &= padded[y : y + 512, x : x + 512] == owner
    with Image.open(io.BytesIO(png)) as image:
        error = np.abs(np.asarray(image.convert("RGB"), dtype=np.int16) - refs[index])
    mismatch = error.max(axis=-1) > 0
    check(
        not (mismatch & interior).any(),
        f"Unexpected change outside layer seam: {label}",
    )
    check((interior & (owner == 0)).any() and (~interior).any(), "Empty plate or seam")
    return {
        "exact_interior_pixels": {
            name: int((interior & (owner == slot)).sum())
            for slot, name in enumerate(("plate", "ninja", "box", "shutter"))
        },
        "seam_pixels": int((~interior).sum()),
        "seam_rgb_mae": float(error[~interior].mean()),
        "seam_max_channel_error": int(error[~interior].max()),
    }


def verify(root, base, model, channels):
    codes, masks, files = load_bank(root, model, channels)
    endpoint = f"{base}/api/scene-lab/memory/{model}/"
    for name, formats in files.items():
        for ext, raw in formats.items():
            actual, _ = request(endpoint, f"{name}.{ext}")
            check(actual == raw, f"Bank mismatch: {model}/{name}.{ext}")
    result = {}
    for bg in ("slate", "sand"):
        dst = root / "proof" / model / bg
        dst.mkdir(parents=True, exist_ok=True)
        states = result[bg] = {}
        refs = isolated_features(root, model, bg)
        for label, (objects, cover) in {**STATES, **OVERLAPS}.items():
            pose = {**objects, "background": bg, "cover": cover}
            target, counts = expected(codes, masks, pose, channels)
            raw, ms = request(endpoint, "cutout-latent", pose)
            check(raw == target, f"Ownership or code mismatch: {model}/{bg}/{label}")
            record = states[label] = {
                "pose": pose,
                "visible_pixels": counts,
                "latent": {"ms": ms, "sha256": digest(raw)},
            }
            if cover != "none":
                check(
                    counts[cover + "-cutout"] == 0 and counts["shutter"] == 36864,
                    "Incomplete shutter",
                )
            png, ms = request(endpoint, "cutout-decode", pose)
            check_png(png, 512)
            record["native_rgb"] = check_interiors(
                target, png, refs, f"{model}/{bg}/{label}"
            )
            if label == "box_wins_tie":
                check(
                    counts["ninja-cutout"] == 0
                    and png == (dst / "box_in_front.png").read_bytes(),
                    "Tied depth changed a fully covered ninja",
                )
            record["decode"] = {"ms": ms, "sha256": digest(png)}
            if label.startswith("return_"):
                for ext, data in (("slm", raw), ("png", png)):
                    check(
                        data == (dst / f"moved.{ext}").read_bytes(),
                        f"Reveal mismatch: {label}.{ext}",
                    )
            if label.startswith("hide_"):
                for ext, data in (("slm", raw), ("png", png)):
                    check(
                        data != (dst / f"moved.{ext}").read_bytes(),
                        f"Unchanged cover: {label}.{ext}",
                    )
            if label == "moved":
                for ext, data in (("slm", raw), ("png", png)):
                    check(
                        data != (dst / f"start.{ext}").read_bytes(),
                        f"Unchanged move: {label}.{ext}",
                    )
            (dst / f"{label}.slm").write_bytes(raw)
            (dst / f"{label}.png").write_bytes(png)
        pose = {**MOVED, "background": bg, "cover": "none"}
        png, ms = request(endpoint, "plate-decode", pose)
        check_png(png, 512)
        (dst / "legacy.png").write_bytes(png)
        states["legacy"] = {"pose": pose, "decode": {"ms": ms, "sha256": digest(png)}}
        print(model, bg, "verified", flush=True)
    return {
        "bank_sha256": {
            name: {ext: digest(raw) for ext, raw in formats.items()}
            for name, formats in files.items()
        },
        "backgrounds": result,
    }


def verify_plate_switch(root, base):
    """Change the plate under a closed shutter, then compare to direct placement."""
    result = {}
    for model in ("qwen", "ideogram"):
        endpoint = f"{base}/api/scene-lab/memory/{model}/"
        for obj in ("ninja", "box"):
            checks = result[f"{model}_{obj}"] = []
            hidden, revealed = f"hide_{obj}", f"return_{obj}"
            for bg, label in (
                ("slate", "moved"),
                ("slate", hidden),
                ("sand", hidden),
                ("sand", revealed),
                ("sand", hidden),
                ("slate", hidden),
                ("slate", revealed),
            ):
                objects, cover = STATES[label]
                pose = {**objects, "background": bg, "cover": cover}
                for action, ext in (("cutout-latent", "slm"), ("cutout-decode", "png")):
                    raw, ms = request(endpoint, action, pose)
                    reference = root / "proof" / model / bg / f"{label}.{ext}"
                    check(
                        raw == reference.read_bytes(),
                        f"Plate switch changed {reference}",
                    )
                    checks.append(
                        dict(stage=label, bg=bg, format=ext, ms=ms, sha256=digest(raw))
                    )
    (root / "switch-while-covered.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("url")
    args = parser.parse_args()
    url = urlparse(args.url)
    if url.scheme != "http" or url.hostname not in ("127.0.0.1", "localhost"):
        parser.error("Use the local Studio URL")
    report = {
        model: verify(args.root, args.url.rstrip("/"), model, channels)
        for model, channels in (("qwen", 64), ("ideogram", 128))
    }
    (args.root / "proof" / "verified.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    verify_plate_switch(args.root, args.url.rstrip("/"))


if __name__ == "__main__":
    main()
