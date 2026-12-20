"""Source-only latent optimization for the clockwise rotation control.

Inference reads only rows.json and the source latent. Score runs separately
after native decoding. The optimizer returns unmodified decoder latents.
"""

import argparse
import hashlib
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from qwen_image21_phase_feature_teacher import field_loss as translation_field_loss
from qwen_image21_phase_fit import CHANNELS, read_z
from qwen_image21_phase_lbfgs import minimize

SIDE = 192
KEY = "tr_rotation90"


def validate(row):
    """Accept only the separately generated clockwise control."""
    if (
        row.get("key") != KEY
        or type(row.get("rotation")) is not int
        or row["rotation"] != 90
    ):
        raise ValueError("Expected the 90 degree clockwise rotation control")
    for name in ("a", "b"):
        p = row.get(name, {})
        if any(type(p.get(k)) is not int for k in ("x", "y", "z")):
            raise ValueError("Invalid pose")
        if not (32 <= p["x"] <= 160 and 32 <= p["y"] <= 160 and p["z"] == 70):
            raise ValueError("Pose outside the supported aperture")
    a, b = row["a"], row["b"]
    if any(type(row.get(k)) is not int for k in ("dx", "dy")) or (
        row["dx"],
        row["dy"],
    ) != (b["x"] - a["x"], b["y"] - a["y"]):
        raise ValueError("Displacement does not match poses")
    if row.get("shape") != 0 or row.get("split") != "test":
        raise ValueError("Unexpected rotation fixture")
    coordinates(row)
    return row


def load_row(root):
    rows = json.loads((root / "rows.json").read_text())
    if len(rows) != 1:
        raise ValueError("Expected one rotation control")
    return validate(rows[0])


def offset(row):
    a, b = row["a"], row["b"]
    # Clockwise rotation around the image boundary maps (x,y) to (192-y,x).
    return b["x"] - (SIDE - a["y"]), b["y"] - a["x"]


def rotate_canvas(image):
    """Rotate NHWC exactly clockwise, with no interpolation."""
    return image.transpose(0, 2, 1, 3)[:, :, ::-1, :]


def field_loss(source, rendered, weight, row):
    """Only the loss sees the rotated source field. Decoder pixels stay native."""
    dx, dy = offset(row)
    return translation_field_loss(
        rotate_canvas(source), rendered, rotate_canvas(weight), dx, dy
    )


def token_support(rgb, row):
    """Source contrast and its exact transformed footprint, plus one token."""
    rgb = np.asarray(rgb)
    if rgb.shape != (1, SIDE, SIDE, 3) or not np.isfinite(rgb).all():
        raise ValueError("Expected finite single RGB source")
    background = rgb[:, :8].mean(axis=(1, 2), keepdims=True)
    _, y, x = np.nonzero(np.max(np.abs(rgb - background), axis=-1) > 0.10)
    if not len(x):
        raise ValueError("No source object")
    dx, dy = offset(row)
    xx, yy = SIDE - 1 - y + dx, x + dy
    cells = np.zeros((12, 12), bool)
    for u, v in ((x, y), (xx, yy)):
        inside = (u >= 0) & (v >= 0) & (u < SIDE) & (v < SIDE)
        cells[v[inside] // 16, u[inside] // 16] = True
    return np.lib.stride_tricks.sliding_window_view(np.pad(cells, 1), (3, 3)).any(
        (-2, -1)
    )


def solve(decode, src, row):
    validate(row)
    source = mx.stop_gradient(mx.clip(decode(mx.array(src[None]))[..., :3], 0, 1))
    mask = token_support(np.asarray(source), row)
    background = mx.mean(source[:, :8], axis=(1, 2), keepdims=True)
    weight = 0.1 + mx.minimum(
        mx.max(mx.abs(source - background), axis=-1, keepdims=True) * 4, 1
    )
    mx.eval(source, weight)

    def objective(z):
        image = decode(z[None])[..., :3]
        return field_loss(source, image, weight, row), mx.zeros((3,))

    result, info = minimize(objective, src, mask, 32, 1.0)
    if result[~mask].tobytes() != src[~mask].tobytes():
        raise ValueError("Inactive tokens changed")
    info.update(feasible=None, violations=None)
    return result, dict(**info, tokens=int(mask.sum()))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def infer(root, dest, codec, weights):
    from qwen_image21_finetune_yale import decoder_for

    row = load_row(root)
    src_path = root / "z" / codec / (KEY + "_a.f32")
    src = read_z(src_path, CHANNELS[codec])
    decode = decoder_for(codec, weights)
    result, info = solve(decode, src, row)
    dest.mkdir(parents=True, exist_ok=False)
    out = dest / (KEY + "_rotation.f32")
    result.astype("<f4", copy=False).tofile(out)
    (dest / "run.json").write_text(
        json.dumps(
            dict(
                codec=codec,
                row=row,
                source_sha256=sha(src_path),
                latent_sha256=sha(out),
                calls_limit=32,
                **info,
            ),
            indent=2,
        )
        + "\n"
    )


def known_answer(src, fitted, destination, count):
    """Diagnostic only. Test attainability inside the exact changed cells."""
    if (
        src.shape != fitted.shape
        or src.shape != destination.shape
        or not all(np.isfinite(z).all() for z in (src, fitted, destination))
    ):
        raise ValueError("Expected matching finite latents")
    active = (src != fitted).any(-1)
    if not active.any() or int(active.sum()) != count:
        raise ValueError("Fitted changes do not cover the recorded support")
    return np.where(active[..., None], destination, src)


def witness(root, prediction, target, dest):
    """Use withheld B only after verifying a frozen rotation prediction."""
    info = json.loads((prediction / "run.json").read_text())
    codec = info["codec"]
    a = root / "z" / codec / (KEY + "_a.f32")
    z = prediction / (KEY + "_rotation.f32")
    if (
        load_row(root) != info["row"]
        or sha(a) != info["source_sha256"]
        or sha(z) != info["latent_sha256"]
    ):
        raise ValueError("Rotation prediction or source changed")
    inputs = [read_z(path, CHANNELS[codec]) for path in (a, z, target)]
    out = known_answer(*inputs, info["tokens"])
    dest.mkdir(parents=True, exist_ok=False)
    out.astype("<f4", copy=False).tofile(dest / (KEY + "_witness.f32"))


def coordinates(row):
    """Destination pixel indices in source-local object coordinates."""
    b = row["b"]
    y, x = np.mgrid[-25:25, -35:35]
    xx, yy = b["x"] - y - 1, b["y"] + x
    if (xx < 0).any() or (yy < 0).any() or (xx >= SIDE).any() or (yy >= SIDE).any():
        raise ValueError("Rotated aperture outside image")
    return yy, xx


def read_rgb(path):
    from PIL import Image

    with Image.open(path) as image:
        arr = np.asarray(image.convert("RGB"), dtype=float) / 255
    if arr.shape != (SIDE, SIDE, 3):
        raise ValueError("Expected 192px RGB")
    return arr


def evaluate(row, raw, decoded, candidate, mask, marks):
    """Report only rotated object, mark and engraving apertures."""
    from qwen_image21_phase_detail_audit import CARRIER, LUMA
    from qwen_image21_phase_score import color_components
    from qwen_image21_marked_score import centroid

    validate(row)
    yy, xx = coordinates(row)
    raw, decoded, candidate, mask, marks = [
        v[yy, xx] for v in (raw, decoded, candidate, mask, marks)
    ]
    obj = mask[..., 2] > 0.95
    mark = marks.max(axis=-1) > 0.5
    # Local crop origin (-35,-25); stripe is x in [-21,-19), y in [-13,13).
    strip = np.s_[12:38, 14:16]
    if not obj[strip].all() or not obj.any() or not mark.any():
        raise ValueError("Invalid object or engraving aperture")

    def carrier(image):
        c, s = CARRIER @ (image[strip].mean(axis=1) @ LUMA)
        return complex(c, -s)

    def mae(a, b, region):
        return float(np.abs(a - b)[region].mean())

    def compare(reference):
        ref = carrier(reference)
        if abs(ref) < 1e-8:
            raise ValueError("Reference engraving carrier absent")
        q = carrier(candidate)
        per_mark = []
        for ch in range(3):
            truth = marks[..., ch] > 0.5
            components = color_components(candidate, ch)
            centers = [centroid(c) for c in components]
            target = centroid(truth)
            error = min(
                (float(np.linalg.norm(c - target)) for c in centers), default=None
            )
            per_mark.append(dict(error_px=error, detected_count=len(centers)))
        return dict(
            object_mae=mae(candidate, reference, obj),
            marks_mae=mae(candidate, reference, mark),
            stripe_mae=float(np.abs(candidate[strip] - reference[strip]).mean()),
            stripe_complex_error=float(abs(q - ref) / abs(ref)),
            stripe_amplitude_ratio=float(abs(q) / abs(ref)),
            stripe_phase_rad=float(np.angle(q * ref.conjugate()))
            if abs(q) > 1e-8
            else None,
            mark_positions=per_mark,
        )

    # The opening is measured in the unrotated object frame. A gold ring can
    # enclose a non-background patch, so topology and true-hole IoU are separate.
    from scipy import ndimage

    geom = mask[..., 2] > 0.5
    hole = ndimage.binary_fill_holes(geom) & ~geom
    aperture = np.s_[7:24, 50:67]  # center (23,-10), 17 x 17
    truth = hole[aperture]
    if not truth.any():
        raise ValueError("Expected enclosed geometric hole")
    bg = np.array([178, 122, 83]) / 255

    def opening(image, threshold):
        tile = image[aperture]
        gold = (tile[..., 1] * 255 > threshold) & (tile[..., 0] * 255 > 190)
        labels, _ = ndimage.label(~gold)
        label = labels[8, 8]
        component = labels == label if label else np.zeros_like(gold)
        border = bool(
            component[0].any()
            or component[-1].any()
            or component[:, 0].any()
            or component[:, -1].any()
        )
        distance = float(np.max(np.abs(tile[8, 8] - bg)) * 255)
        area = int(component.sum())
        passed = bool(label and not border and 3 <= area <= 60 and distance <= 30)
        measured = component if passed else np.zeros_like(component)
        union = (measured | truth).sum()
        return dict(
            pass_=passed,
            enclosed=bool(label and not border),
            area=area,
            true_area=int(truth.sum()),
            center_bg_linf=distance,
            true_hole_iou=float((measured & truth).sum() / union),
        )

    topology = {
        name: {str(t): opening(image, t) for t in (140, 150, 160, 170)}
        for name, image in (
            ("raw", raw),
            ("decoded", decoded),
            ("candidate", candidate),
        )
    }
    return dict(vs_raw=compare(raw), vs_decoded=compare(decoded), topology=topology)


def score(root, oracle, decoded, candidate):
    row = load_row(root)
    raw = read_rgb(oracle / "oracle" / (KEY + "_b.png"))
    source = read_rgb(root / "frames" / (KEY + "_a.png"))
    # Verify the raw oracle belongs to this input before comparing native decodes.
    dx, dy = offset(row)
    rotated = np.rot90(source, k=-1, axes=(0, 1))
    dst_y = slice(max(0, dy), SIDE - max(0, -dy))
    dst_x = slice(max(0, dx), SIDE - max(0, -dx))
    src_y = slice(max(0, -dy), SIDE - max(0, dy))
    src_x = slice(max(0, -dx), SIDE - max(0, dx))
    if not np.array_equal(raw[dst_y, dst_x], rotated[src_y, src_x]):
        raise ValueError("Raw oracle does not match the source rotation")
    mask = read_rgb(oracle / "masks" / (KEY + "_b.png"))
    marks = read_rgb(oracle / "masks" / (KEY + "_marks.png"))
    return evaluate(row, raw, read_rgb(decoded), read_rgb(candidate), mask, marks)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    i = sub.add_parser("infer")
    i.add_argument("root", type=Path)
    i.add_argument("dest", type=Path)
    i.add_argument("codec", choices=CHANNELS)
    i.add_argument("weights", type=Path)
    s = sub.add_parser("score")
    for name in ("root", "oracle", "decoded", "candidate"):
        s.add_argument(name, type=Path)
    w = sub.add_parser(
        "witness", help="Post-hoc control using withheld destination tokens"
    )
    for name in ("root", "prediction", "target", "dest"):
        w.add_argument(name, type=Path)
    args = p.parse_args()
    if args.command == "infer":
        infer(args.root, args.dest, args.codec, args.weights)
    elif args.command == "witness":
        witness(args.root, args.prediction, args.target, args.dest)
    else:
        print(
            json.dumps(
                score(args.root, args.oracle, args.decoded, args.candidate), indent=2
            )
        )
