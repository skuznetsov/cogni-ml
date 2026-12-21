"""Synthetic lever controls. These assume one flat, untextured, pinned rigid bar."""

import cv2
import numpy as np


def bar_axis(mask):
    xy = np.argwhere(mask)[:, ::-1]
    if len(xy) < 3:
        raise ValueError("Missing bar")
    center = xy.mean(axis=0)
    direction = np.linalg.eigh(np.cov(xy.T))[1][:, -1]
    angle = np.degrees(np.arctan2(direction[1], direction[0]))
    return center, direction, angle


def find_pivot(mask):
    """Use the widest interior interruption along the source bar axis."""
    center, direction, _ = bar_axis(mask)
    samples = (
        center + np.arange(-max(mask.shape), max(mask.shape) + 1)[:, None] * direction
    )
    xy = np.rint(samples).astype(int)
    xy = xy[np.all((xy >= 0) & (xy < np.array(mask.shape[::-1])), axis=1)]
    visible = np.flatnonzero(mask[xy[:, 1], xy[:, 0]])
    gaps = np.diff(visible)
    if len(gaps) == 0 or gaps.max() < 3:
        raise ValueError("No central gap")
    i = gaps.argmax()
    return xy[visible[[i, i + 1]]].mean(axis=0)


def registration(source, last, point):
    """Score the residual after a single rotation around the inferred pivot."""
    color = source[tuple(np.rint(point).astype(int)[::-1])]
    before, after = [
        np.all(img == color, axis=-1).astype(np.uint8) for img in (source, last)
    ]
    pivot = find_pivot(before)
    a, b = (bar_axis(m)[2] for m in (before, after))
    rot = cv2.getRotationMatrix2D(tuple(pivot), (a - b + 90) % 180 - 90, 1)
    aligned = cv2.warpAffine(before, rot, before.shape[::-1], flags=cv2.INTER_NEAREST)
    return int(np.count_nonzero(after != aligned)), pivot


def transfer_check(indices, distance):
    """Fresh cameras, inverted palette, and a changed drag length."""
    from scene_rank_inputs import MOTIONS, SUPPORTS, render, surface

    wins, errors, pairs = 0, [], 0
    for i in indices:
        data = surface(i)
        sources = render(data, "near", 0)
        choices = {m: render(data, m, distance) for m in MOTIONS}
        both = True
        for j, side in enumerate(SUPPORTS):
            scores = {}
            for m in MOTIONS:
                scores[m], pivot = registration(
                    255 - sources[j], 255 - choices[m][j], data[-2]
                )
            # Use the label only for evaluation.
            errors.append(np.linalg.norm(pivot - data[0]([SUPPORTS[side], 0])))
            correct = all(scores[side] < scores[m] for m in MOTIONS if m != side)
            wins += correct
            both &= correct
        pairs += both
    return dict(
        travel=distance,
        cases=len(errors),
        wins=wins,
        both=pairs,
        mean_px=float(np.mean(errors)),
        max_px=float(np.max(errors)),
    )


if __name__ == "__main__":
    import json

    print(
        json.dumps(
            [transfer_check(range(24, 32), -12), transfer_check(range(32, 40), 12)],
            indent=2,
        )
    )
