"""Paired schematic contacts with deliberately misleading centerline color."""

import cv2
import numpy as np


def decoys(*, seed=641209, group="decoy", painted=True):
    """Yield eight pairs. The intact post supports the bar by construction."""
    for i in range(8):
        rng = np.random.default_rng(seed + i)
        cx, cy = map(int, rng.integers([119, 65], [138, 85]))
        arm = int(rng.integers(48, 60))
        angle = float(rng.uniform(-12, 12))
        transform = cv2.getRotationMatrix2D((cx, cy), angle, 1)

        def world(x, y):
            return np.rint(transform @ [x, y, 1]).astype(int).tolist()

        points = [world(cx + s * arm, cy) for s in (-1, 1)]
        feet = [world(cx + s * arm, cy + 104) for s in (-1, 1)]
        grab = world(cx, cy)
        bg = rng.integers(18, 48, 3)
        metal = rng.integers(102, 151, 3).tolist()
        paint = rng.integers(185, 235, 3).tolist()
        bar = rng.integers(90, 175, 3).tolist()
        base = np.clip(bg + rng.normal(0, 1.5, (256, 256, 1)), 0, 255).astype(np.uint8)
        mid = int(rng.integers(39, 69))
        half_gap = int(rng.integers(6, 10))
        half_width = int(rng.integers(10, 14))

        for answer in (0, 1):
            im = base.copy()

            def line(a, b, color, width):
                cv2.line(im, a, b, color, width, cv2.LINE_8)

            def strip(x, lo, hi, color):
                polygon = np.array(
                    [
                        world(x - half_width, cy + lo),
                        world(x + half_width, cy + lo),
                        world(x + half_width, cy + hi),
                        world(x - half_width, cy + hi),
                    ],
                    np.int32,
                )
                cv2.fillConvexPoly(im, polygon, color)

            for j, s in enumerate((-1, 1)):
                x = cx + s * arm
                if j == answer:
                    strip(x, 0, 104, metal)
                    # Rasterize the same polygon even with the stripe off.
                    # Rounding two rotated edges independently can move a pixel.
                    strip(
                        x, mid - half_gap, mid + half_gap, paint if painted else metal
                    )
                else:
                    strip(x, 0, mid - half_gap, metal)
                    strip(x, mid + half_gap, 104, metal)
                    # A narrow decorative filament crosses the air gap.
                    line(
                        world(x, cy + mid - half_gap - 2),
                        world(x, cy + mid + half_gap + 2),
                        metal,
                        3,
                    )
            line(world(cx - arm - 18, cy), world(cx + arm + 18, cy), bar, 24)
            for p in points:
                cv2.circle(im, p, 7, (34, 38, 42), -1)
                cv2.circle(im, p, 4, (205, 199, 177), -1)
            pair = f"{group}-{i:02d}"
            yield dict(
                id=f"{pair}-{answer}",
                group=group,
                pair=pair,
                answer=answer,
                frames=np.repeat(im[None], 8, axis=0),
                caption="One intact post and one split post with a thin filament.",
                points=points,
                feet=feet,
                grab=grab,
            )


def flank_width(image, points, feet):
    """Minimum occupied transverse width over the middle of each post.

    Estimate background from nearby off-post pixels. This is a schematic
    geometry check and assumes contrasting, isolated posts.
    """
    scores = []
    for p, f in zip(points, feet):
        p, f = np.asarray(p, float), np.asarray(f, float)
        tangent = f - p
        normal = np.array([tangent[1], -tangent[0]]) / np.linalg.norm(tangent)
        widths = []
        for t in np.linspace(0.25, 0.75, 51):
            center = p + t * tangent

            def sample(offsets):
                xy = np.rint(center + np.asarray(offsets)[:, None] * normal).astype(int)
                return image[xy[:, 1], xy[:, 0]].astype(float)

            background = sample([-19, 19]).mean(axis=0)
            occupied = (
                np.linalg.norm(sample(np.arange(-13, 14)) - background, axis=1) > 45
            )
            widths.append(int(occupied.sum()))
        scores.append(min(widths))
    return scores


def transfer():
    """Fresh paired fixtures with and without the cosmetic stripe."""
    for painted in (True, False):
        yield from decoys(
            seed=780421, group="paint" if painted else "plain", painted=painted
        )


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    from hy_pivot_inputs import save

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--transfer", action="store_true")
    args = parser.parse_args()
    save(transfer() if args.transfer else decoys(), args.root / "decoys")
