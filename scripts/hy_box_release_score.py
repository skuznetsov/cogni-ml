"""Score the frozen release run against source and matched neutral latents/RGB."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from hy_box_panel import JOINTS, render
from hy_box_probe import MOVES, SEEDS, digest, read_sources
from hy_box_score import expected, measure, rms
from hy_box_track import MIN_NCC, painted_spans, track, track_edges

PEAK = 0.8
MARGIN = 0.05


def cosine(a, b):
    a, b = a.astype(float), b.astype(float)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.sum(a * b) / denom) if denom else 0.0


def sites(reference, candidate):
    def locate(x, top, end):
        scores = [
            cosine(reference[top:end, x], candidate[top:end, x + offset])
            for offset in range(-3, 4)
        ]
        best = int(np.argmax(scores))
        return dict(
            dx=(best - 3) * 32,
            peak=scores[best],
            margin=scores[best] - sorted(scores)[-2],
            scores=scores,
        )

    result = {
        k: locate(x, 7, 10) for k, x in zip(("grip", "a", "b1", "b2"), (4, 6, 9, 11))
    }
    result.update({k: locate(x, 4, 7) for k, x in (("a_top", 6), ("b_top", 9))})
    return result


def site_ok(site, dx):
    return bool(
        site["peak"] >= PEAK and site["margin"] >= MARGIN and abs(site["dx"] - dx) <= 16
    )


def both_b(matches, dx):
    return all(site_ok(matches[k], dx) for k in ("b1", "b2"))


def driver_ok(matches, dx):
    # Half-token commands admit either nearest token, with no directional prior.
    return all(site_ok(matches[k], dx) for k in ("grip", "a"))


def latent_score(rows, source, final):
    if final.shape != (12, 4, 16, 16, 32) or not np.isfinite(final).all():
        raise ValueError("Expected finite [12,4,16,16,32] terminal")
    result = []
    for i, row in enumerate(rows):
        layout, joint = divmod(i, len(JOINTS))
        joint = JOINTS[joint]
        if (
            row["image"] != digest(render(layout, joint))
            or row["seed"] != SEEDS[layout]
        ):
            raise ValueError("Unexpected source order")
        neutral = final[i, 0]
        neutral_source = sites(source[i], neutral)
        neutral_b = both_b(neutral_source, 0)
        for j, dx in enumerate(MOVES):
            candidate = final[i, j]
            matched = sites(neutral, candidate)
            original = sites(source[i], candidate)
            goal = expected(joint, dx)
            a_ok = driver_ok(matched, dx)
            b_ok = both_b(matched, goal)
            delta = candidate.astype(float) - neutral
            result.append(
                dict(
                    layout=layout,
                    joint=joint,
                    command=dx,
                    expected_b=goal,
                    source_cosine=cosine(source[i], candidate),
                    neutral_source_cosine=cosine(source[i], neutral),
                    neutral_b_cosine=cosine(source[i, 6:10, 9:12], neutral[6:10, 9:12]),
                    neutral_joint_cosine=cosine(
                        source[i, 4:6, 6:10], neutral[4:6, 6:10]
                    ),
                    neutral_source_sites=neutral_source,
                    neutral_b_survives=neutral_b,
                    source_sites=original,
                    matched_sites=matched,
                    a_ok=a_ok,
                    b_ok=b_ok,
                    source_a_ok=driver_ok(original, dx),
                    source_b_ok=both_b(original, goal),
                    direction={
                        k: (
                            "untracked"
                            if matched[k]["peak"] < PEAK
                            or matched[k]["margin"] < MARGIN
                            else "left"
                            if matched[k]["dx"] < 0
                            else "right"
                            if matched[k]["dx"] > 0
                            else "stationary"
                        )
                        for k in ("b1", "b2")
                    },
                    background_rms=rms(np.concatenate((delta[:3], delta[13:]))),
                    marks_passed=bool(neutral_b and a_ok and b_ok),
                )
            )
    return result


def actuator(paired, edges, before, after, dx):
    """Reject moving print on a stationary fastener or a stretching plate."""
    x, y, quality = edges["left_pin"]
    camera = paired["tracks"]["camera"]
    valid = paired["stable"] and quality >= MIN_NCC
    pin_dx = x - camera[0] if valid else None
    follows = (
        valid and abs(pin_dx - dx) <= max(8, abs(dx) / 4) and abs(y - camera[1]) <= 8
    )
    old, new = before["left"], after["left"]
    width_change = (
        None if old is None or new is None else (new[1] - new[0]) - (old[1] - old[0])
    )
    consistent = (
        paired["grip"]
        and paired["witness"]
        and follows
        and width_change is not None
        and abs(width_change) <= 8
    )
    return dict(
        pin_dx=pin_dx,
        pin_follows=bool(follows),
        width_change=width_change,
        consistent=bool(consistent),
    )


def rgb_score(v39, run):
    def image(path):
        with Image.open(path) as im:
            return np.asarray(im.convert("RGB"))

    results = []
    for i, joint in enumerate(JOINTS):
        ref = render(0, joint)
        old = image(v39 / "audit" / f"wide-{i}-0.png")
        neutral = image(run / "audit" / f"{i}-0.png")
        old_source = measure(track(ref, old), 0, 0)
        neutral_source = measure(track(ref, neutral), 0, 0)
        preservation = measure(track(old, neutral), 0, 0)
        for j, dx in enumerate(MOVES):
            frame = image(run / "audit" / f"{i}-{j}.png")
            goal = expected(joint, dx)
            raw = measure(track(ref, frame), dx, goal)
            paired = measure(track(neutral, frame), dx, goal)
            edges = track_edges(neutral, frame)
            spans = painted_spans(neutral, frame)
            drive = actuator(paired, edges, painted_spans(neutral, neutral), spans, dx)
            results.append(
                dict(
                    joint=joint,
                    command=dx,
                    expected_b=goal,
                    source=raw,
                    paired=paired,
                    neutral_source=neutral_source,
                    v39_source=old_source,
                    preservation=preservation,
                    edges=edges,
                    actuator=drive,
                    source_edges=track_edges(ref, frame),
                    neutral_edges=track_edges(old, neutral),
                    spans=spans,
                    source_spans=painted_spans(ref, frame),
                    neutral_spans=painted_spans(old, neutral),
                    passed=bool(
                        neutral_source["passed"]
                        and raw["passed"]
                        and drive["consistent"]
                    ),
                    paired_passed=bool(
                        preservation["passed"]
                        and paired["passed"]
                        and drive["consistent"]
                    ),
                )
            )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("v39_root", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--rgb", action="store_true")
    args = parser.parse_args()
    rows, source = read_sources(args.v39_root)
    final = np.load(args.run / "final.npy", allow_pickle=False)
    latent = latent_score(rows, source, final)
    (args.run / "release-latent.json").write_text(
        json.dumps(latent, indent=2, allow_nan=False) + "\n"
    )
    for dx in MOVES:
        group = [r for r in latent if r["command"] == dx]
        directions = {
            k: {
                d: sum(r["direction"][k] == d for r in group)
                for d in ("left", "right", "stationary", "untracked")
            }
            for k in ("b1", "b2")
        }
        print(
            dx,
            "neutral B",
            sum(r["neutral_b_survives"] for r in group),
            "A",
            sum(r["a_ok"] for r in group),
            "B",
            sum(r["b_ok"] for r in group),
            "mark pass",
            sum(r["marks_passed"] for r in group),
            "/",
            len(group),
        )
        print(
            "neutral source cosine range",
            [
                round(f(r["neutral_source_cosine"] for r in group), 4)
                for f in (min, max)
            ],
            "background RMS range",
            [round(f(r["background_rms"] for r in group), 4) for f in (min, max)],
            "B directions",
            directions,
        )
    if args.rgb:
        rgb = rgb_score(args.v39_root, args.run)
        (args.run / "release-rgb.json").write_text(
            json.dumps(rgb, indent=2, allow_nan=False) + "\n"
        )
        print(
            "RGB source",
            sum(r["passed"] for r in rgb),
            "paired",
            sum(r["paired_passed"] for r in rgb),
            "/",
            len(rgb),
        )


if __name__ == "__main__":
    main()
