"""Paired drape and camera interventions on archived bodice assignments."""

import argparse
from pathlib import Path
from shutil import copyfile

import cv2
import numpy as np
from PIL import Image

from scene_bodice_fixtures import CUTS, render, texture, upper_crop
from scene_pivot_trace import digest, read, save

CONDITIONS = ("hidden", "sway", "independent", "roll", "both", "late")


def camera(angle):
    return cv2.getRotationMatrix2D((255.5, 159.5), angle, 1.0)


def pose(tops, angle):
    # Coordinates describe pixel boundaries. OpenCV uses the pixel centers.
    pts = np.array([[x - 0.5, y - 0.5, 1.0] for x, y in tops])
    return (pts @ camera(angle).T + 0.5).tolist()


def photograph(cut, bg, truth, drape, angle, late=False, *, route_dx=None, quintic=False):
    rgb = render(
        cut,
        bg,
        truth,
        "late" if late else "hidden",
        tuple(drape),
        route_dx=route_dx,
        quintic=quintic,
    )
    # At 8 degrees the first 256 camera rows sample y < 295.
    # Remove the skirts before the transform as an additional guard.
    if abs(angle) > 8:
        raise ValueError("Roll exceeds the tested field of view")
    if angle:
        rgb = cv2.warpAffine(
            rgb[:320],
            camera(angle),
            (512, 256),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )
    return upper_crop(rgb)


def perturbations(split, rng):
    # Pair indices were shuffled separately in the original experiment.
    signs = rng.permutation([-1, 1] * 6)
    angles = rng.choice([4, 6] if split == "train" else [7, 8], 12) * signs
    amps = rng.choice([4, 6, 8, 10] if split == "train" else [5, 7, 9], (12, 3))
    return (amps * rng.choice([-1, 1], (12, 3))).tolist(), angles.tolist()


def fixtures(root, previous):
    """Keep native work to new PNGs. Archived inputs are copied for the gallery."""
    frames = root / "frames"
    frames.mkdir(parents=True)
    old = read(previous / "design.json")
    sway = read(previous / "sway/design.json")
    info = dict(images={}, archived={}, cases={})
    cases = info["cases"]
    rng = np.random.default_rng(680107)
    layouts = {}

    def archive(folder, source, c):
        name = c["upper"]
        path = previous / folder / "frames" / (name + ".png")
        h = source["images"][name]
        if digest(path) != h:
            raise ValueError("Archived PNG changed")
        copyfile(path, frames / path.name)
        info["archived"][name] = [folder, h]
        return name

    for orig in old["cases"].values():
        cut, bg = orig["cut"], orig["background"]
        split, pair = orig["split"], orig["pair"]
        if orig["condition"] != "hidden":
            if split == "train" and -1 in orig["truth"]:
                archive(".", old, orig)
                cases[pair + "-visible"] = dict(orig, frame="frames/" + orig["upper"] + ".png")
            continue
        if (cut, bg) not in layouts:
            layouts[cut, bg] = (texture(bg), *perturbations(split, rng))
        background, shifts, angles = layouts[cut, bg]
        j = int(pair.rsplit("-", 1)[1])
        common = 8 if (cut == "wrap") == (bg == "tile") else -8
        if split == "train":
            common = 8 if j % 2 else -8
        for mode in CONDITIONS:
            if mode == "late" and split == "train":
                continue
            # In the ambiguity control all 12 assignments share one observation.
            i = 0 if mode == "late" else j
            angle = angles[i] if mode in ("both", "roll", "late") else 0
            drape = shifts[i] if mode in ("independent", "both", "late") else [0] * 3
            if mode == "sway":
                drape = [common] * 3
            key = pair + "-" + mode
            if mode == "hidden":
                name = archive(".", old, orig)
            elif mode == "sway" and split == "test":
                other = sway["cases"][key]
                if any(other[k] != orig[k] for k in ("truth", "tops", "pair")):
                    raise ValueError("Unpaired archived sway control")
                name = archive("sway", sway, other)
            else:
                rgb = photograph(cut, background, orig["truth"], drape, angle, mode == "late")
                name = key if mode != "late" else cut + "-" + bg + "-late"
                path = frames / (name + ".png")
                if name in info["images"]:
                    with Image.open(path) as prior:
                        if not np.array_equal(rgb, prior):
                            raise ValueError("Ambiguity control leaked a label")
                else:
                    Image.fromarray(rgb).save(path, compress_level=1)
                    info["images"][name] = digest(path)
            cases[key] = dict(
                orig,
                condition=mode,
                frame="frames/" + name + ".png",
                upper=name,
                image=None,
                tops=pose(orig["tops"], angle),
                drift=drape,
                roll=angle,
            )
    save(root / "design.json", info)
    return info


# Fraction of the hidden route visible at the last row before the opaque panel.
LIP = (31.0 / 160) ** 2 * (3 - 2 * 31.0 / 160)


def pull(c):
    tops, skirts, _ = CUTS[c["cut"]]
    return np.asarray([(skirts[j] - x) * LIP if j >= 0 else 0.0 for x, j in zip(tops, c["truth"])])


def challenges(root):
    """Reverse one route at fixed pose. Only the target centerline can change."""
    main = read(root / "design.json")
    folder = root / "challenge"
    frames = folder / "frames"
    frames.mkdir(parents=True)
    cases, images, sentinels = {}, {}, {}
    seen = set()
    for key, c in main["cases"].items():
        cut, bg = c["cut"], c["background"]
        if key in ("halter-wood-00-hidden", "boat-tile-11-hidden", "boat-tile-11-sway"):
            name = c["upper"]
            copyfile(root / c["frame"], frames / (name + ".png"))
            sentinels[key] = name
            images[name] = main["archived"][name][1]
        if (
            c["split"] != "test"
            or c["condition"] != "both"
            or -1 in c["truth"]
            or (cut, bg) in seen
        ):
            continue
        seen.add((cut, bg))
        background = texture(bg)
        for j in range(3):
            for mode, magnitude in (("small", 3), ("large", 14), ("cancel", 8)):
                pair = f"{cut}-{bg}-{j}-{mode}"
                for sign in (-1, 1):
                    dx = pull(c) / LIP
                    dx[j] = sign * magnitude / LIP
                    drape = c["drift"].copy()
                    if mode == "cancel":
                        # Keep this waist's total displacement at the lip equal to zero.
                        drape[j] = -sign * magnitude
                    rgb = photograph(cut, background, c["truth"], drape, c["roll"], route_dx=dx)
                    name = pair + ("-pos" if sign > 0 else "-neg")
                    path = frames / (name + ".png")
                    Image.fromarray(rgb).save(path, compress_level=1)
                    images[name] = digest(path)
                    cases[name] = dict(
                        tops=c["tops"],
                        upper=name,
                        source=key,
                        index=j,
                        pair=pair,
                        mode=mode,
                        signed=sign * magnitude,
                        drift=drape,
                    )
    if len(seen) != 4 or len(sentinels) != 3:
        raise ValueError("Missing reversal or replay controls")
    save(folder / "design.json", dict(images=images, cases=cases, sentinels=sentinels))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("previous", type=Path)
    args = cli.parse_args()
    meta = fixtures(args.root, args.previous)
    challenges(args.root)
    print("New frames", len(meta["images"]), "archived", len(meta["archived"]))
