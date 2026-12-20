"""Score masked restoration candidates against the original 512-pixel images."""

import argparse
import json
import hashlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter

CASES = ("sword", "palm", "text")
CANDIDATES = (
    "masked",
    "transfer",
    "qwen",
    "ideogram",
    "hybrid_qwen",
    "hybrid_ideogram",
)


def load_image(path, mask=False, *, generated=False):
    with Image.open(path) as image:
        if image.size != (512, 512) or image.format != "PNG":
            raise ValueError(f"{path}: expected a 512x512 PNG")
        if mask:
            if image.mode != "L":
                raise ValueError(f"{path}: expected an 8-bit grayscale mask")
            data = np.array(image)
            if not np.isin(data, (0, 255)).all() or not (
                0 < data.sum() < data.size * 255
            ):
                raise ValueError(
                    f"{path}: expected a nonempty binary mask with an outside"
                )
            return data == 255
        if image.mode not in ("RGB", "RGBA"):
            raise ValueError(f"{path}: expected RGB or RGBA")
        data = np.array(image.convert("RGBA"))
        # The native Qwen decoder can emit alpha 254. Keep it for the RGBA
        # comparison. Original observations and saved inputs must be opaque.
        if not (data[:, :, 3] >= (254 if generated else 255)).all():
            raise ValueError(f"{path}: expected opaque pixels")
        return data


def edge_map(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) / 4
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) / 4
    return np.hypot(dx, dy) >= 40


def edge_f1(original, candidate, mask):
    # Suppress the mask boundary and its tolerance neighborhood.
    interior = cv2.erode(
        mask.astype(np.uint8),
        np.ones((7, 7), np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)
    truth = edge_map(original) & interior
    predicted = edge_map(candidate) & interior
    if not truth.any() or not predicted.any():
        return 0.0
    # A 5x5 square is a two-pixel Chebyshev tolerance in both directions.
    precision = (predicted & maximum_filter(truth, size=5)).sum() / predicted.sum()
    recall = (truth & maximum_filter(predicted, size=5)).sum() / truth.sum()
    return (
        float(2 * precision * recall / (precision + recall))
        if precision + recall
        else 0.0
    )


def channel_ssim(original, candidate, mask):
    # Gaussian local SSIM, averaged over ROI centers separately for each channel.
    x = original.astype(np.float32)
    y = candidate.astype(np.float32)

    def blur(a):
        return cv2.GaussianBlur(a, (11, 11), 1.5)

    mx, my = blur(x), blur(y)
    vx = np.maximum(blur(x * x) - mx * mx, 0)
    vy = np.maximum(blur(y * y) - my * my, 0)
    cov = blur(x * y) - mx * my
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    ssim = (
        (2 * mx * my + c1)
        * (2 * cov + c2)
        / ((mx * mx + my * my + c1) * (vx + vy + c2))
    )
    return [float(v) for v in ssim[mask].mean(axis=0)]


def score(original, candidate, mask):
    delta = np.abs(original.astype(np.int16) - candidate.astype(np.int16))
    outside = delta[~mask]
    return {
        "roi_nonopaque_pixels": int(np.count_nonzero(candidate[mask, 3] != 255)),
        "roi_rgb_mae": float(delta[:, :, :3][mask].mean()),
        "roi_edge_f1": edge_f1(original[:, :, :3], candidate[:, :, :3], mask),
        "roi_channel_ssim": channel_ssim(original[:, :, :3], candidate[:, :, :3], mask),
        "outside_mismatch_pixels": int(np.any(outside != 0, axis=1).sum()),
        "outside_max_delta": int(outside.max()),
    }


def compare_fill(truth, mask, missing, transfer, partial, direct, hybrid):
    locked = mask & ~missing
    if (missing & ~mask).any() or not missing.any() or not locked.any():
        raise ValueError(
            "The generated area must be a nonempty strict subset of the mask"
        )
    expected = transfer.copy()
    expected[missing, :3] = 128
    if not np.array_equal(expected, partial):
        raise ValueError("Invalid partial input")

    def error(image, where):
        return float(
            np.abs(truth[where, :3].astype(np.int16) - image[where, :3]).mean()
        )

    return {
        "locked_pixels": int(locked.sum()),
        "generated_pixels": int(missing.sum()),
        "locked_mismatch_pixels": int(
            np.any(partial[locked] != hybrid[locked], axis=1).sum()
        ),
        "locked_transfer_mae": error(transfer, locked),
        "transfer_fill_mae": error(transfer, missing),
        "direct_fill_mae": error(direct, missing),
        "hybrid_fill_mae": error(hybrid, missing),
    }


def check_native_input(folder, source, mask):
    for key, expected in [("source", source), ("mask", mask)]:
        saved = load_image(folder / f"edit-{key}.png", mask=(key == "mask"))
        if not np.array_equal(saved, expected):
            raise ValueError(f"{folder}: saved conditioning {key} changed")


def check_manifest(folder, key, job):
    record = json.loads((folder / f"{key}.json").read_text())
    hybrid = key.startswith("hybrid_")
    names = ["partial", "missing"] if hybrid else ["masked", "mask"]

    def digest(p):
        with p.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    inputs = {
        n + ".png": digest(folder / (n + ".png")) for n in names + ["ref1", "ref2"]
    }
    if inputs != record["inputs"] or record["method"] != key:
        raise ValueError(f"{job}: inputs changed")
    if (
        digest(folder / f"{key}.png") != record["output_sha256"]
        or digest(job / "image.png") != record["output_sha256"]
    ):
        raise ValueError(f"{job}: output changed")
    if record["steps"] != 12 or record["seed"] != 1729:
        raise ValueError(f"{job}: unexpected sampling parameters")
    check_native_input(
        job / "conditioning",
        load_image(folder / (names[0] + ".png")),
        load_image(folder / (names[1] + ".png"), mask=True),
    )
    return record["prompt"]


def evaluate(
    root,
    direct_work=None,
    hybrid_work=None,
    *,
    names=CASES,
    models=("qwen", "ideogram"),
):
    if (direct_work is None) != (hybrid_work is None):
        raise ValueError("Supply both native work directories to audit renders")
    cases = {}
    fill = {}
    for name in names:
        folder = root / name
        original = load_image(folder / "original.png")
        mask = load_image(folder / "mask.png", mask=True)
        candidates = {
            key: load_image(
                folder / f"{key}.png", generated=key not in ("masked", "transfer")
            )
            for key in CANDIDATES
            if key in ("masked", "transfer") or key.removeprefix("hybrid_") in models
        }
        if np.any(original[~mask] != candidates["masked"][~mask]):
            raise ValueError(f"{name}: masked image differs outside the ROI")
        if not (candidates["masked"][mask, :3] == 128).all():
            raise ValueError(f"{name}: original pixels remain inside the mask")
        missing = load_image(folder / "missing.png", mask=True)
        partial = load_image(folder / "partial.png")
        cases[name] = {
            key: score(original, image, mask) for key, image in candidates.items()
        }
        fill[name] = {}
        for model in models:
            hybrid = "hybrid_" + model
            fill[name][model] = compare_fill(
                original,
                mask,
                missing,
                candidates["transfer"],
                partial,
                candidates[model],
                candidates[hybrid],
            )
            if direct_work is not None:
                a = check_manifest(folder, model, direct_work / f"{name}-{model}")
                b = check_manifest(folder, hybrid, hybrid_work / f"{name}-{hybrid}")
                if a != b:
                    raise ValueError(f"{name}: unmatched prompts for {model}")
    return {
        "cases": cases,
        "fill": fill,
        "audited_native_inputs": direct_work is not None,
    }


def ocr_crops(root, folder):
    # Rectify the three withheld lines only, with the same mapping for every
    # method. Neither the surrounding copy nor a dictionary enters recognition.
    from qwen_image21_restoration import REGIONS

    folder.mkdir(parents=True, exist_ok=False)
    t = cv2.getPerspectiveTransform(
        np.float32(REGIONS["text"]),
        np.float32([(0, 0), (959, 0), (959, 311), (0, 311)]),
    )
    m = load_image(root / "text" / "mask.png", mask=True)
    for key in ("original", *CANDIDATES, "partial"):
        rgb = load_image(
            root / "text" / (key + ".png"), generated=key in CANDIDATES[2:]
        )[:, :, :3].copy()
        rgb[~m] = 128
        crop = cv2.warpPerspective(rgb, t, (960, 312), flags=cv2.INTER_CUBIC)
        Image.fromarray(crop).save(folder / (key + ".png"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--direct-work", type=Path)
    parser.add_argument("--hybrid-work", type=Path)
    parser.add_argument("--ocr-crops", type=Path)
    args = parser.parse_args()
    result = evaluate(args.root, args.direct_work, args.hybrid_work)
    if args.ocr_crops:
        ocr_crops(args.root, args.ocr_crops)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
