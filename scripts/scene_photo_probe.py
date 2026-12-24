"""Source-only drag transfer on real photos. Readouts never receive the after frame."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from qwen4_drag_field import MotionField
from qwen4_drag_train import load_tap, relative, unit_tokens
from scene_bodice_probe import load_fields
from scene_dot_probe import encode
from scene_photo_cases import PAIRS, case_rows, credits, fetch, prepare
from scene_pivot_trace import digest, read, save

DETAILS = {
    "Vision drag": "Frozen Qwen 4 Vision block 5 and a small motion network trained on procedural scenes. Its training drags were 40–80 px. Longer gestures extrapolate.",
    "Vision pinned": "Keep the learned field and spread only the error at the grip with the image-blind distance rule. This guarantees that the clicked token obeys the mouse.",
    "Vision linear": "Same network, keeping only its first-order response. This removes quadratic growth for large drags.",
    "Qwen VAE": "Drag spreads through neighboring Qwen Image 2.1 latent tokens. This readout can translate regions but cannot infer a rotation or release.",
    "Ideogram VAE": "Identical propagation rule on Ideogram 4.6 Dev tokens. Shorter paths through similar tokens carry more of the drag.",
    "Vision graph": "Identical propagation on Qwen 4 Vision block 5 tokens.",
    "Distance": "Image-blind control. The motion fades with distance from the clicked token, with a 64 px Gaussian scale.",
    "Grid distance": "Same eight-neighbor graph as the image-based rules, with uniform cost per unit of length. No pixels or learned features.",
    "Stationary": "Zero flow. This control ignores the requested drag, including at the grip.",
    "Translate all": "One rigid translation of the entire frame. Every background anchor moves too.",
}


def vision(root, model):
    """Keep the source and tap hashes together and reject missing or reordered jobs."""
    jobs = read(root / "images.json")
    with (root / "vision.jsonl").open("w") as f:
        subprocess.run(
            [
                root / "vision",
                model,
                root / "images.json",
                root / "taps",
                "--stop-at",
                "5",
            ],
            stdout=f,
            check=True,
        )
    log = [json.loads(s) for s in (root / "vision.jsonl").read_text().splitlines()][1:]
    if [x["id"] for x in jobs] != [x["id"] for x in log] or any(x["grid"] != [32, 32] for x in log):
        raise ValueError("Vision grid or output order mismatch")
    save(
        root / "taps.json",
        {
            job["id"]: [
                digest(Path(job["pose"])),
                digest(root / "taps" / (job["id"] + ".layer5.f32")),
            ]
            for job in jobs
        },
    )


def load_sources(root, expected_keys=PAIRS):
    info = read(root / "design.json")
    if set(info["images"]) != set(expected_keys):
        raise ValueError("Wrong set of source photos")
    fields = {k: load_fields(root, k, info) for k in ("qwen", "ideo")}
    stamps = read(root / "taps.json")
    fields["vision"] = {}
    for source, expected in info["images"].items():
        tap = root / "taps" / (source + ".layer5.f32")
        if stamps[source] != [expected, digest(tap)]:
            raise ValueError("Stale vision or source hash")
        fields["vision"][source] = load_tap(tap)
    return {k: {kind: values[k] for kind, values in fields.items()} for k in info["images"]}


def checkpoint(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["representation"] != "relative-28":
        raise ValueError("Incompatible motion head")
    net = MotionField()
    net.load_state_dict(data["state"])
    return net.eval()


def reach(tokens, grip):
    """A token graph with eight neighbors, measured in patch units, no masks."""
    x, y = np.asarray(grip, dtype=int) // 16
    yy, xx = np.indices((32, 32))
    if tokens is None:
        d = np.hypot(yy - y, xx - x)
    else:
        z = unit_tokens(tokens)
        idx = np.arange(1024).reshape(32, 32)
        edges = []
        for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):
            valid = (xx + dx >= 0) & (xx + dx < 32) & (yy + dy < 32)
            a, b = idx[valid], idx[yy[valid] + dy, xx[valid] + dx]
            gap = np.maximum(0, 1 - np.einsum("ij,ij->i", z[a], z[b]))
            edges.append((a, b, gap, np.full(len(a), np.hypot(dx, dy))))
        a, b, gap, length = (np.concatenate(items) for items in zip(*edges))
        cost = length * np.clip(gap / max(float(np.median(gap)), 1e-6), 0.25, 4)
        graph = csr_matrix((cost, (a, b)), shape=(1024, 1024))
        d = dijkstra(graph, directed=False, indices=int(y * 32 + x)).reshape(32, 32)
    return np.exp(-0.5 * (d / 4) ** 2)


def translate(weight):
    coeff = np.zeros((5, 2, 32, 32), np.float32)
    coeff[0, 0] = coeff[1, 1] = weight
    return coeff


@torch.inference_mode()
def predict(net, fields, grip):
    """Predict once at the click. No displacement, scene ID, class or label."""
    if np.shape(grip) != (2,) or not np.all((np.asarray(grip) >= 0) & (np.asarray(grip) < 512)):
        raise ValueError("Invalid grip")
    t = torch.from_numpy(relative(fields["vision"]))[None]
    raw = net(t, torch.tensor([grip], dtype=torch.float32))[0][0].numpy()
    x, y = np.asarray(grip, dtype=int) // 16
    distance = reach(None, grip)
    residual = np.eye(5, 2) - raw[:, :, y, x]
    pinned = raw + residual[:, :, None, None] * distance
    dy, dx = np.abs(np.indices((32, 32)) - np.array([y, x])[:, None, None])
    octile = np.maximum(dx, dy) + (np.sqrt(2) - 1) * np.minimum(dx, dy)
    linear = raw.copy()
    linear[2:] = 0
    return {
        "Vision drag": raw,
        "Vision pinned": pinned,
        "Vision linear": linear,
        "Qwen VAE": translate(reach(fields["qwen"], grip)),
        "Ideogram VAE": translate(reach(fields["ideo"], grip)),
        "Vision graph": translate(reach(fields["vision"], grip)),
        "Distance": translate(distance),
        "Grid distance": translate(np.exp(-0.5 * (octile / 4) ** 2)),
        "Stationary": translate(0),
        "Translate all": translate(1),
    }


def flow(coeff, drag):
    x, y = map(float, drag)
    weights = [x, y, x * x / 64, x * y / 64, y * y / 64]
    result = np.einsum("i,ijhw->hwj", weights, coeff)
    if result.shape != (32, 32, 2) or not np.isfinite(result).all():
        raise ValueError("Invalid flow")
    return result


def evaluate(coeff, case):
    grid = flow(coeff, case["drag"])

    def at(xy):
        x, y = xy
        return grid[y // 16, x // 16]

    errors = {"mobile": [], "fixed": []}
    points = {}
    for p in case["points"]:
        start = np.asarray(p["xy"])
        if np.array_equal(start, case["grip"]):
            raise ValueError("Grip included in evaluation")
        expected = np.asarray(p["end"]) - start
        if p["role"] == "fixed" and np.any(expected):
            raise ValueError("Drift must use a stationary anchor")
        delta = at(start)
        err = float(np.linalg.norm(delta - expected))
        errors[p["role"]].append(err)
        points[p["name"]] = dict(predicted=delta.tolist(), observed=expected.tolist(), error=err)
    if not all(errors.values()):
        raise ValueError("Need both held out tracks and anchors")
    return dict(
        mobile=float(np.mean(errors["mobile"])),
        fixed=float(np.mean(errors["fixed"])),
        grip_error=float(np.linalg.norm(at(case["grip"]) - case["drag"])),
        grip_motion=at(case["grip"]).tolist(),
        points=points,
    )


def prepare_one(root, photo):
    """Fit an arbitrary full photo into the 512 grid without changing aspect."""
    import cv2

    src = cv2.imread(str(photo))
    if src is None:
        raise ValueError("Unreadable photo")
    h, w = src.shape[:2]
    scale = 512 / max(w, h)
    width, height = max(1, round(w * scale)), max(1, round(h * scale))
    left, top = (512 - width) // 2, (512 - height) // 2
    resized = cv2.resize(
        src,
        (width, height),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC,
    )
    padded = cv2.copyMakeBorder(
        resized, top, 512 - height - top, left, 512 - width - left, cv2.BORDER_REPLICATE
    )
    folder = root / "frames"
    folder.mkdir(parents=True)
    p = folder / "photo.png"
    if not cv2.imwrite(str(p), padded):
        raise OSError(p)
    save(
        root / "design.json",
        dict(images={"photo": digest(p)}, size=[w, h], fit=[left, top, width, height]),
    )
    save(root / "images.json", [dict(id="photo", pose=str(p.resolve()))])


def map_gesture(design, gesture):
    x, y, dx, dy = gesture
    w, h = design["size"]
    left, top, width, height = design["fit"]
    if not (0 <= x < w and 0 <= y < h and 0 <= x + dx < w and 0 <= y + dy < h):
        raise ValueError("Grip or destination outside the source photo")

    def xy(u, v):
        return [left + int((u + 0.5) * width / w), top + int((v + 0.5) * height / h)]

    a, b = xy(x, y), xy(x + dx, y + dy)
    return a, [end - start for start, end in zip(a, b)]


def inspect_photo(root, weights, gestures):
    """No reference, labels or semantic inputs. Reuse cached image features."""
    torch.set_num_threads(2)
    features = load_sources(root, {"photo"})["photo"]
    net = checkpoint(weights)
    design = read(root / "design.json")
    rows = []
    for i, gesture in enumerate(gestures):
        point, delta = map_gesture(design, gesture)
        fields = predict(net, features, point)
        methods = {
            name: dict(coeff=np.round(c.astype(float), 6).tolist()) for name, c in fields.items()
        }
        rows.append(
            dict(
                id=f"grip{i}",
                title=f"Grip {i + 1} at ({gesture[0]}, {gesture[1]})",
                source="frames/photo.png",
                after=None,
                grip=point,
                drag=delta,
                points=[],
                methods=methods,
            )
        )
    export(root, rows, [])


def export(root, rows, attributions):
    from scene_photo_gallery import write

    (root / "results.json").write_text(
        json.dumps(
            dict(cases=rows, credits=attributions, descriptions=DETAILS),
            separators=(",", ":"),
            allow_nan=False,
        )
    )
    write(root)


def scalar_bound(case):
    """Oracle only. Closest point on [0, drag] for each observed displacement."""
    u = np.asarray(case["drag"], dtype=float)
    v = np.asarray(
        [np.subtract(p["end"], p["xy"]) for p in case["points"] if p["role"] == "mobile"]
    )
    alpha = (v @ u) / (u @ u) if u @ u else np.zeros(len(v))
    residual = v - np.clip(alpha, 0, 1)[:, None] * u
    return dict(
        mobile=float(np.linalg.norm(residual, axis=1).mean()),
        opposite=int((alpha < 0).sum()),
        beyond=int((alpha > 1).sum()),
        count=len(v),
    )


def run(root, weights):
    torch.set_num_threads(2)
    net = checkpoint(weights)
    sources = load_sources(root)
    # Same point and gesture on an unrelated scene. Never swap to another
    # image from the same sequence, even when it is itself a valid source.

    rows, measured = [], []
    for case in case_rows():
        source = Path(case["source"]).stem
        methods = predict(net, sources[source], case["grip"])
        wrong = [k for k in sources if k.rstrip("0123456789") != source.rstrip("0123456789")]
        unrelated = [predict(net, sources[k], case["grip"]) for k in wrong]
        result, scores = {}, {}
        for tag, c in methods.items():
            # Use exactly the coefficients exported to the offline viewer.
            rounded = np.round(c.astype(float), 6)
            score = evaluate(rounded, case)
            result[tag] = dict(
                coeff=rounded.tolist(),
                **{k: score[k] for k in ("mobile", "fixed", "grip_error")},
            )
            controls = [evaluate(np.round(alt[tag].astype(float), 6), case) for alt in unrelated]
            scores[tag] = dict(
                **score,
                wrong_mobile=float(np.mean([v["mobile"] for v in controls])),
                wrong_fixed=float(np.mean([v["fixed"] for v in controls])),
            )
        rows.append(dict(**case, methods=result))
        measured.append(dict(**case, wrong=wrong, scores=scores, scalar_bound=scalar_bound(case)))
    summary = {}
    for method in DETAILS:
        values = [c["scores"][method] for c in measured]
        summary[method] = {
            k: float(np.mean([v[k] for v in values]))
            for k in ("mobile", "fixed", "grip_error", "wrong_mobile", "wrong_fixed")
        }
    save(
        root / "metrics.json",
        dict(
            aggregation="mean over gestures, not independent trials",
            checkpoint=digest(weights),
            summary=summary,
            cases=measured,
        ),
    )
    # Held-out endpoints only enter the viewer. A photo can also be a
    # separate source in the next trial, in which case load_fields checked it.
    refs = read(root / "references.json")
    if set(refs) != {Path(c["after"]).stem for c in rows} - set(sources):
        raise ValueError("Unexpected reference set")
    for k, h in refs.items():
        if digest(root / "frames" / (k + ".png")) != h:
            raise ValueError("Changed reference photo")
    export(root, rows, credits())
    print(json.dumps(summary, indent=2))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["fetch", "prepare", "encode", "report", "inspect"])
    cli.add_argument("root", type=Path)
    cli.add_argument("--vision-model", type=Path)
    cli.add_argument("--weights", type=Path)
    cli.add_argument("--photo", type=Path, help="Single local image for prepare")
    cli.add_argument(
        "--gesture",
        action="append",
        type=int,
        nargs=4,
        metavar=("X", "Y", "DX", "DY"),
        help="Original photo pixels, repeat for more clicks",
    )
    args = cli.parse_args()
    if args.photo and args.stage != "prepare" or args.gesture and args.stage != "inspect":
        cli.error("--photo belongs to prepare and --gesture belongs to inspect")
    root = args.root.resolve()
    if args.stage == "fetch":
        fetch(root / "sources")
    elif args.stage == "prepare":
        if args.photo:
            prepare_one(root, args.photo)
        else:
            prepare(root, PAIRS)
    elif args.stage == "encode":
        if not args.vision_model:
            cli.error("--vision-model required for encode")
        for kind in ("qwen", "ideo"):
            encode(root, kind)
        vision(root, args.vision_model)
    else:
        if not args.weights:
            cli.error("--weights required for report")
        if args.stage == "inspect":
            if not args.gesture:
                cli.error("--gesture X Y DX DY required for inspect")
            inspect_photo(root, args.weights, args.gesture)
        else:
            run(root, args.weights)


if __name__ == "__main__":
    main()
