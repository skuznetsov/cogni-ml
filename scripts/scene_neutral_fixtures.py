"""Strict upstream views and zero-pull counterfactuals for the single-frame probe."""

import argparse
from hashlib import sha256
from pathlib import Path
from shutil import copyfile

import numpy as np
from PIL import Image

from scene_bodice_fixtures import texture, upper_crop
from scene_drape_fixtures import photograph
from scene_pivot_trace import digest, read, save


def upstream(rgb, tops):
    """Erase the whole treatment side before encoding, including the reflected half."""
    a, _, b = np.asarray(tops, dtype=float)
    dx, dy = (b - a) / np.linalg.norm(b - a)
    y, x = np.ogrid[:256, :512]
    distance = (y + 0.5 - a[1]) * dx - (x + 0.5 - a[0]) * dy
    # Four original pixels of clearance for resampling under camera roll.
    return upper_crop(np.where((distance < -4)[..., None], rgb[:256], np.uint8(127)))


def fixtures(root, pull, drape):
    frames = root / "frames"
    frames.mkdir(parents=True)
    old, extra, fresh = [read(d / "design.json") for d in (drape, drape / "challenge", pull)]
    images, seen, upper, neutral, replay = {}, {}, {}, {}, {}
    patterns, targets = {}, {}

    def store(rgb, prefix):
        name = prefix + "-" + sha256(rgb.tobytes()).hexdigest()
        if name not in images:
            path = frames / (name + ".png")
            Image.fromarray(rgb).save(path, compress_level=1)
            images[name] = digest(path)
        return name

    for folder, data in ((drape, old), (drape / "challenge", extra), (pull, fresh)):
        for key, c in data["cases"].items():
            if c.get("condition") == "visible":
                continue
            name = c["upper"]
            path = folder / "frames" / (name + ".png")
            expected = data["images"].get(name) or data["archived"][name][1]
            if digest(path) != expected or key in upper:
                raise ValueError("Unmatched observation")
            with Image.open(path) as img:
                masked = upstream(np.asarray(img.convert("RGB")), c["tops"])
            upper[key] = store(masked, "top")
            layout = old["cases"][c["source"]] if data is extra else c
            group = (layout["cut"], layout["background"], layout["roll"])
            if seen.setdefault(group, upper[key]) != upper[key]:
                raise ValueError(f"Intervention leaked through upstream mask at {key}")
            if not (
                (data is fresh and c["split"] == "train")
                or (data is old and c["split"] == "test" and c["condition"] == "both")
            ):
                continue
            # Preserve all three nuisance bends. Remove all attachment displacements.
            state = (*group, tuple(c["drift"]))
            if state not in targets:
                cut, bg, angle = group
                if bg not in patterns:
                    patterns[bg] = texture(bg)
                z = photograph(
                    cut, patterns[bg], [0, 1, 2], c["drift"], angle, route_dx=np.zeros(3)
                )
                if not np.array_equal(upstream(z, c["tops"]), masked):
                    raise ValueError("Neutral context changed")
                targets[state] = store(z, "rest")
            neutral[key] = targets[state]
    for source in ("train-halter-wood-00-0", "curve-boat-tile-11-both"):
        key = "replay-" + source
        path = frames / (key + ".png")
        copyfile(pull / "frames" / (source + ".png"), path)
        replay[key] = source
        images[key] = digest(path)
    blank = store(np.full((512, 512, 3), 127, dtype=np.uint8), "blank")
    if len(upper) != 828 or len(neutral) != 192 or len(set(upper.values())) != len(seen):
        raise ValueError("Unexpected context coverage")
    info = dict(images=images, upper=upper, neutral=neutral, blank=blank, replay=replay)
    save(root / "design.json", info)
    return info


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "pull", "drape"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    info = fixtures(args.root, args.pull, args.drape)
    for k in ("upper", "neutral", "images"):
        print(k, len(info[k]), len(set(info[k].values())))
