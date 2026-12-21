"""Score HyNomas two-box responses only after verifying the proposed intervention."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from hy_box_panel import CHAIN_LENGTH, JOINTS, PINS, render
from hy_box_probe import MOVES, SEEDS, body, digest, inputs, outline, read_sources
from hy_box_track import MIN_NCC, painted_spans, track, track_edges


def expected(link, dx):
    """Smallest horizontal displacement compatible with the visible constraints."""
    slack = CHAIN_LENGTH - (PINS[1][0] - PINS[0][0])
    if link not in JOINTS:
        raise ValueError(link)
    if dx >= 0 or link == "rigid":
        return dx
    return min(0, dx + slack) if link == "chain" else 0


def measure(tracks, dx, goal):
    valid = {
        k: bool(np.isfinite(v).all() and v[2] >= MIN_NCC) for k, v in tracks.items()
    }
    camera = np.asarray(tracks["camera"][:2])
    stable = bool(valid["camera"] and np.linalg.norm(camera) <= 4)
    pts = {k: np.asarray(tracks[k][:2]) - camera for k in ("grip", "a", "b1", "b2")}

    def follows(k, target, tolerance):
        return bool(
            stable
            and valid[k]
            and abs(pts[k][0] - target) <= tolerance
            and abs(pts[k][1]) <= 8
        )

    a = {k: follows(k, dx, max(8, abs(dx) / 4)) for k in ("grip", "a")}
    b = all(follows(k, goal, 8) for k in ("b1", "b2"))
    coherent = bool(
        stable
        and valid["b1"]
        and valid["b2"]
        and np.linalg.norm(pts["b1"] - pts["b2"]) <= 8
    )
    return dict(
        tracks=tracks,
        stable=stable,
        grip=a["grip"],
        witness=a["a"],
        coherent=coherent,
        b_dx=float((pts["b1"][0] + pts["b2"][0]) / 2) if coherent else None,
        passed=bool(all(a.values()) and b and coherent),
    )


def rms(a):
    return float(np.sqrt(np.mean(np.square(a.astype(np.float64)))))


def latent_response(neutral, predicted, mask):
    change = predicted - neutral
    if mask[:, 8:].any():
        raise ValueError("Grip leaked into the right box")
    return dict(
        grip=rms(change[mask[..., 0]]),
        b=rms(change[6:10, 9:12]),
        background=rms(np.concatenate([change[:3], change[13:]])),
    )


def translation_component(neutral, branch, lag):
    """Projection onto a direct B-core copy. Units are template fractions, not pixels."""
    if lag not in (-1, 2):
        raise ValueError("Use one pull token or two push tokens")
    dest = np.s_[6:10, 9 + lag : 12 + lag]
    direction = neutral[6:10, 9:12].astype(float) - neutral[dest]
    delta = branch[dest].astype(float) - neutral[dest]
    denom = np.sum(direction**2)
    if denom <= 1e-12:
        raise ValueError("No distinct B template")
    return dict(
        lag=lag,
        projection=float(np.sum(direction * delta) / denom),
        ratio=float(np.linalg.norm(delta) / np.sqrt(denom)),
    )


def cosine(a, b):
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if not denom:
        raise ValueError("Zero template")
    return float(np.sum(a * b) / denom)


def locate(neutral, candidate, x, top=7, end=10):
    """Match a three-token column over +/-3 horizontal tokens, with no motion prior."""
    col = neutral[top:end, x]
    scores = [cosine(col, candidate[top:end, x + offset]) for offset in range(-3, 4)]
    best = int(np.argmax(scores))
    return dict(
        dx=(best - 3) * 32,
        peak=scores[best],
        margin=scores[best] - sorted(scores)[-2],
        scores=scores,
    )


def sites(neutral, candidate):
    result = {
        k: locate(neutral, candidate, x)
        for k, x in zip(("grip", "a", "b1", "b2"), (4, 6, 9, 11))
    }
    for k, x in (("a_top", 6), ("b_top", 9)):
        result[k] = locate(neutral, candidate, x, 4, 7)
    return result


def predictions(root, rows, z):
    local = inputs(rows, z)
    wide = inputs(rows, z, body)
    rim = inputs(rows, z, outline)
    shape = (len(z), len(MOVES), *z.shape[1:])
    for folder, request in [
        ("sampler", local),
        ("anchored", tuple(np.concatenate((u, v)) for u, v in zip(local, wide))),
        ("outline", rim),
    ]:
        with np.load(root / folder / "inputs.npz") as a:
            for key, arr in zip(
                ("eps", "mask", "target", "z"), (*request, z), strict=True
            ):
                np.testing.assert_array_equal(a[key], arr)
        if folder == "sampler":
            first = np.load(root / folder / "step-1.npy").reshape(shape)
            np.testing.assert_array_equal(
                first, np.repeat(first[:, :1], len(MOVES), axis=1)
            )
            yield "free", np.load(root / folder / "step-8.npy").reshape(shape), local
        elif folder == "outline":
            contour = np.load(root / folder / "step-1.npy").reshape(shape)
            np.testing.assert_array_equal(
                contour[:, 0],
                np.load(root / "anchored" / "step-1.npy")[: len(local[0]) : len(MOVES)],
            )
            yield "outline", contour, rim
        else:
            a, b = np.split(np.load(root / folder / "step-1.npy"), 2)
            np.testing.assert_array_equal(a[::4], b[::4])
            yield "local", a.reshape(shape), local
            yield "wide", b.reshape(shape), wide


def score(root):
    rows, z = read_sources(root)
    results = []
    for mode, terminal, request in predictions(root, rows, z):
        eps, mask, target = request
        if not np.isfinite(terminal).all():
            raise ValueError("Invalid terminal")
        for i, row in enumerate(rows):
            layout = i // len(JOINTS)
            joint = JOINTS[i % len(JOINTS)]
            ref = render(layout, joint)
            if digest(ref) != row["image"] or row["seed"] != SEEDS[layout]:
                raise ValueError("Unexpected still or seed")
            neutral = terminal[i, 0]
            for j, dx in enumerate(MOVES):
                r = i * len(MOVES) + j
                local = mask[r]
                final = terminal[i, j]
                if np.array_equal(final[local[..., 0]], target[r][local[..., 0]]):
                    raise ValueError("Grip overwritten after prediction")
                copy = np.where(local, target[r], z[i])
                np.testing.assert_array_equal(copy[:, 8:], z[i, :, 8:])
                results.append(
                    dict(
                        mode=mode,
                        layout=layout,
                        joint=joint,
                        command=dx,
                        expected_b=expected(joint, dx),
                        source_cosine=cosine(z[i], final),
                        noise_cosine=cosine(eps[r], final),
                        delta=latent_response(neutral, final, local),
                        template=translation_component(
                            neutral, final, 2 if dx > 0 else -1
                        )
                        if dx
                        else None,
                        sites=sites(neutral, final),
                        source_sites=sites(z[i], final),
                        copy_sites=sites(z[i], copy),
                    )
                )
    (root / "latent.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    for mode in ["free", "local", "wide", "outline"]:
        for dx in MOVES:
            matches = [r for r in results if r["mode"] == mode and r["command"] == dx]
            if dx == 0:
                print(
                    mode,
                    "neutral agreement range",
                    *[
                        round(op(r["source_cosine"] for r in matches), 4)
                        for op in (min, max)
                    ],
                )
                continue
            for k in ["sites", "source_sites", "copy_sites"]:
                a_ok = sum(
                    all(abs(r[k][x]["dx"] - dx) <= 16 for x in ["grip", "a"])
                    for r in matches
                )
                b_zero = sum(
                    all(r[k][x]["dx"] == 0 for x in ["b1", "b2"]) for r in matches
                )
                print(mode, dx, k, a_ok, b_zero)
    return results


def audit(root):
    from hy_box_decode import panels

    folder = root / "audit"

    def image(tag):
        with Image.open(folder / f"{tag}.png") as f:
            return np.asarray(f.convert("RGB"))

    results = {}
    for tag, _ in panels(root):
        parts = tag.split("-")
        i, j = map(int, parts[1:]) if len(parts) > 1 else (0, 0)
        dx = MOVES[j]
        goal = expected(JOINTS[i], dx)
        ref = render(0, JOINTS[i])
        pred = image(tag)
        source_tracks = measure(track(ref, pred), dx, goal)
        item = dict(source=source_tracks)
        if len(parts) > 1:
            base = image(f"wide-{i}-0")
            item["relative"] = measure(track(base, pred), dx, goal)
            item["edges"] = track_edges(base, pred)
            item["base_spans"] = painted_spans(base, base)
            item["spans"] = painted_spans(base, pred)
            item["neutral"] = measure(track(ref, base), 0, 0)
            item["passed"] = source_tracks["passed"] and item["neutral"]["passed"]
            print(
                tag,
                "neutral",
                item["neutral"]["passed"],
                "passed",
                item["passed"],
                "relative",
                item["relative"]["passed"],
                "relative dx",
                [
                    round(t[0], 1) if t[2] > 0 else None
                    for t in item["relative"]["tracks"].values()
                ],
            )
        results[tag] = item
    edits = [v["relative"] for k, v in results.items() if k.startswith("outline-")]
    usable = [v["tracks"] for v in edits if v["stable"] and v["coherent"]]
    print("outline paired B tracks", len(usable), "of", len(edits))
    if usable:
        print(
            "max absolute horizontal B marker displacement (px)",
            max(abs(t[k][0] - t["camera"][0]) for t in usable for k in ("b1", "b2")),
        )
    (root / "rgb.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--latent-only", action="store_true")
    args = parser.parse_args()
    score(args.root)
    if not args.latent_only:
        audit(args.root)
