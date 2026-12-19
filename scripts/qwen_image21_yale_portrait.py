"""Fixed, exploratory diagnostics for one portrait. No physical lighting target."""
import argparse
import json

import numpy as np
from PIL import Image

# Coordinates are half-open, in the stored 512 x 512 image. Left and right
# refer to image coordinates. Iris masks avoid the sclera and eyelid.
EYES = {
    "image_left": {"center": (218, 216), "core": (214, 215, 217, 218)},
    "image_right": {"center": (291, 216), "core": (286, 214, 289, 217)},
}


def read_image(path):
    with Image.open(path) as image:
        if image.format != "PNG" or image.size != (512, 512):
            raise ValueError(f"Expected a 512x512 PNG: {path}")
        rgba = np.asarray(image.convert("RGBA"))
    return rgba


def log_luminance(rgba):
    v = rgba[..., :3].astype(np.float64) / 255
    rgb = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
    return np.log2(np.maximum(1 / 4096, rgb @ [0.2126, 0.7152, 0.0722]))


def nose_score(lum):
    def mean(x0, x1):
        return float(lum[238:255, x0:x1].mean())

    nl, nr, cl, cr = (mean(a, b) for a, b in
                       [(240, 248), (264, 272), (216, 230), (282, 296)])
    return {"nose_left": nl, "nose_right": nr, "cheek_left": cl,
            "cheek_right": cr, "raw_left_minus_right": nl - nr,
            "cheek_left_minus_right": cl - cr,
            "residual": (nl - nr) - (24 / 66) * (cl - cr)}


def wall_score(lum):
    """Test the visible wall on either side of this particular head.

    Contrast the near band with the edge and subtract the same contrast
    above the head. Positive values mean extra darkness near the subject.
    Curved lighting gradients and changes in the wall itself can confound it.
    """
    def contrast(field, dx, dy):
        def band(y0, y1):
            y = slice(y0 + dy, y1 + dy)
            outer = field[y, 486 + dx:502 + dx].mean()
            near = field[y, 432 + dx:468 + dx].mean()
            return outer - near
        return float(band(160, 280) - band(20, 52))

    result = {}
    for side, field in (("image_left", lum[:, ::-1]), ("image_right", lum)):
        values = [contrast(field, dx, dy) for dx in (-4, 0, 4) for dy in (-4, 0, 4)]
        result[side] = dict(darkening_stops=contrast(field, 0, 0),
                            shift_range=[min(values), max(values)])
    return result


def eye_score(rgba, lum, definition):
    cx, cy = definition["center"]
    x0, y0, x1, y1 = definition["core"]
    yy, xx = np.mgrid[cy-5:cy+6, cx-5:cx+6]
    iris = (xx-cx)**2 + (yy-cy)**2 <= 5**2
    # Include the entire highlight at the outer edge of the iris.
    iris |= (xx >= x0) & (xx < x1) & (yy >= y0) & (yy < y1)
    # Exclude the core and a one-pixel buffer from the surround.
    surround = iris & ~((xx >= x0-1) & (xx < x1+1) &
                         (yy >= y0-1) & (yy < y1+1))
    local = lum[cy-5:cy+6, cx-5:cx+6]
    core = lum[y0:y1, x0:x1]
    rgb = rgba[y0:y1, x0:x1, :3]
    surround_log = float(np.median(local[surround]))
    # Find the brightest 2x2 patch wholly inside the iris. Its center is
    # reported in image coordinates. Row-major order breaks exact ties.
    candidates = []
    for y in range(10):
        for x in range(10):
            if iris[y:y+2, x:x+2].all():
                candidates.append((float(local[y:y+2, x:x+2].mean()),
                                   cx-5+x+0.5, cy-5+y+0.5))
    peak = max(candidates, key=lambda item: item[0])
    return {"core_log": float(core.mean()), "surround_log": surround_log,
            "contrast_stops": float(core.mean() - surround_log),
            "core_mean_srgb": float(rgb.mean()),
            "core_any_254_count": int(np.any(rgb >= 254, axis=-1).sum()),
            "core_all_250_count": int(np.all(rgb >= 250, axis=-1).sum()),
            "peak_xy": [peak[1], peak[2]], "peak_log": peak[0]}


def compare_eye(eye, base):
    distance = float(np.linalg.norm(np.array(eye["peak_xy"]) - base["peak_xy"]))
    delta = eye["core_log"] - base["core_log"]
    # Exploratory thresholds for this portrait only. A weak base cannot
    # establish preservation. Absolute brightness prevents uniform darkening
    # from passing on contrast alone. Fixed-core contrast prevents relocation.
    checks = {
        "base_has_contrast": base["contrast_stops"] >= 0.35,
        "contrast_retained": eye["contrast_stops"] >= max(0.35, 0.65 * base["contrast_stops"]),
        "core_brightness_retained": delta >= -0.75,
        "peak_location_stable": distance <= 2.5,
        "clipping_not_increased": (eye["core_any_254_count"] <= base["core_any_254_count"] + 1
                                   and eye["core_all_250_count"] <= base["core_all_250_count"] + 1),
    }
    return {"core_delta_stops": delta, "peak_shift_pixels": distance,
            "checks": checks, "passes": all(checks.values())}


def score_frames(frames):
    result = {}
    for name, rgba in frames.items():
        lum = log_luminance(rgba)
        result[name] = {"nose": nose_score(lum), "wall": wall_score(lum),
                        "eyes": {side: eye_score(rgba, lum, definition)
                                 for side, definition in EYES.items()},
                        "nonopaque_pixels": int((rgba[..., 3] != 255).sum())}
    for frame in result.values():
        for side, eye in frame["eyes"].items():
            eye["vs_base"] = compare_eye(eye, result["base"]["eyes"][side])
        frame["nose_residual_change"] = frame["nose"]["residual"] - result["base"]["nose"]["residual"]
    return {"scope": "Single portrait, exploratory fixed ROIs; RGB as stored, alpha ignored.",
            "frames": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "reverse", "neutral", "opposite"):
        parser.add_argument(name)
    args = parser.parse_args()
    try:
        frames = {name: read_image(getattr(args, name))
                  for name in ("base", "reverse", "neutral", "opposite")}
        print(json.dumps(score_frames(frames), indent=2, allow_nan=False))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
