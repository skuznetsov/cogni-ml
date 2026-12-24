"""Crossed training-only natural-drape and signed-pull scene fixtures."""

import argparse
from collections import Counter, defaultdict
import re
from pathlib import Path
from shutil import copyfile

import numpy as np
from PIL import Image

from scene_bodice_fixtures import BACKGROUNDS, CUTS, texture
from scene_drape_fixtures import LIP, photograph
from scene_neutral_fixtures import upstream
from scene_pivot_trace import digest, read, save

DRAPES = (-10, 0, 10)
PULLS = (-30, -8, 0, 8, 30)
ROLLS = (-4, 4)
REPLAY_SOURCES = ("train-halter-wood-00-0", "train-puff-knit-00-0")
SEED = 721103


def _image(folder, name, images):
    path = folder / "frames" / (name + ".png")
    if name not in images or digest(path) != images[name]:
        raise ValueError(f"Changed or missing image {path}")
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB")).copy()


def fixtures(root, prior, previous):
    """Build the crossed grid from v69 and bind it to v70's train masks."""
    old = read(prior / "design.json")
    masked = read(previous / "design.json")
    frames = root / "frames"
    frames.mkdir(parents=True)

    layouts = sorted(
        {
            (case["cut"], case["background"])
            for case in old["cases"].values()
            if case["split"] == "train"
        }
    )
    expected_layouts = {
        (cut, background)
        for cut, (_, _, split) in CUTS.items()
        if split == "train"
        for background in BACKGROUNDS[split]
    }
    if set(layouts) != expected_layouts:
        raise ValueError("Unexpected v69 training layouts")

    refs = {}
    for cut, background in layouts:
        for roll in ROLLS:
            sources = [
                key
                for key, case in old["cases"].items()
                if case["split"] == "train"
                and case["cut"] == cut
                and case["background"] == background
                and case["roll"] == roll
            ]
            top_ids = {masked["upper"].get(key) for key in sources}
            if not sources or len(top_ids) != 1 or None in top_ids:
                raise ValueError(
                    f"Missing or inconsistent v70 train mask for {cut}/{background}/{roll}"
                )
            top = top_ids.pop()
            reference = _image(previous, top, masked["images"])
            top_geometry = {tuple(map(tuple, old["cases"][key]["tops"])) for key in sources}
            if len(top_geometry) != 1:
                raise ValueError(f"Inconsistent v69 top geometry for {cut}/{background}/{roll}")
            refs[cut, background, roll] = (top, reference, old["cases"][sources[0]]["tops"])

    images, cases, replay = {}, {}, {}
    rng = np.random.default_rng(SEED)
    combinations = [(drape, signed) for drape in DRAPES for signed in PULLS]
    patterns = {background: texture(background) for _, background in layouts}
    for cut, background in layouts:
        for roll in ROLLS:
            group = f"grid-{cut}-{background}-{roll:d}"
            top, reference, tops = refs[cut, background, roll]
            waist_rows = [rng.permutation(len(combinations)) for _ in range(3)]
            for row in range(len(combinations)):
                drift = [combinations[waist_rows[waist][row]][0] for waist in range(3)]
                signed = [combinations[waist_rows[waist][row]][1] for waist in range(3)]
                key = f"{group}-{row:02d}"
                rgb = photograph(
                    cut,
                    patterns[background],
                    [0, 1, 2],
                    drift,
                    roll,
                    route_dx=np.asarray(signed, dtype=float) / LIP,
                )
                if not np.array_equal(upstream(rgb, tops), reference):
                    raise ValueError(f"Generated frame does not match v70 upstream mask: {key}")
                path = frames / (key + ".png")
                Image.fromarray(rgb).save(path, compress_level=1)
                images[key] = digest(path)
                cases[key] = dict(
                    upper=key,
                    top=top,
                    tops=tops,
                    cut=cut,
                    background=background,
                    split="train",
                    roll=roll,
                    group=group,
                    drift=drift,
                    signed=signed,
                )

    for source in REPLAY_SOURCES:
        case = old["cases"].get(source)
        if case is None or case["split"] != "train":
            raise ValueError(f"Replay source is not a v69 training case: {source}")
        alias = "replay-" + source
        source_path = prior / "frames" / (source + ".png")
        if digest(source_path) != old["images"].get(source):
            raise ValueError(f"Changed replay source {source_path}")
        copyfile(source_path, frames / (alias + ".png"))
        replay[alias] = source
        images[alias] = digest(frames / (alias + ".png"))

    info = dict(images=images, cases=cases, replay=replay)
    validate(info)
    save(root / "design.json", info)
    return info


def validate(info):
    """Check grid coverage, per-waist independence, and v70 mask identities."""
    cases = info["cases"]
    expected_layouts = {
        (cut, background)
        for cut, (_, _, split) in CUTS.items()
        if split == "train"
        for background in BACKGROUNDS[split]
    }
    expected_groups = {
        (cut, background, roll) for cut, background in expected_layouts for roll in ROLLS
    }
    grouped = defaultdict(list)
    if any(re.fullmatch(r"[A-Za-z0-9_-]+", name) is None for name in info["images"]):
        raise ValueError("Unsafe image ID")
    if len(cases) != 120 or len(info["replay"]) != 2:
        raise ValueError("Incomplete forward fixtures")
    if set(info["images"]) != set(cases) | set(info["replay"]):
        raise ValueError("Image inventory mismatch")
    for key, case in cases.items():
        if not key.startswith("grid-") or case["upper"] != key or case["split"] != "train":
            raise ValueError("Invalid forward case identity or split")
        if (case["cut"], case["background"]) not in expected_layouts or case["roll"] not in ROLLS:
            raise ValueError("Unexpected forward layout or roll")
        if len(case["drift"]) != 3 or len(case["signed"]) != 3:
            raise ValueError("Expected three waist labels")
        grouped[case["cut"], case["background"], case["roll"]].append(case)

    if set(grouped) != expected_groups:
        raise ValueError("Incomplete layout and roll coverage")
    for group, rows in grouped.items():
        if len(rows) != 15 or len({row["group"] for row in rows}) != 1:
            raise ValueError(f"Incomplete forward group {group}")
        if len({row["top"] for row in rows}) != 1 or len({str(row["tops"]) for row in rows}) != 1:
            raise ValueError(f"Mask identity changed within group {group}")
        expected = Counter((drape, signed) for drape in DRAPES for signed in PULLS)
        for waist in range(3):
            observed = Counter((row["drift"][waist], row["signed"][waist]) for row in rows)
            if observed != expected:
                raise ValueError(f"Incomplete independent waist grid in {group}, waist {waist}")

    if len({rows[0]["top"] for rows in grouped.values()}) != len(expected_groups):
        raise ValueError("Different layout and roll groups share a v70 mask")
    for alias, source in info["replay"].items():
        if alias != "replay-" + source or not source.startswith("train-"):
            raise ValueError("Invalid native replay mapping")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("prior", type=Path)
    cli.add_argument("previous", type=Path)
    args = cli.parse_args()
    info = fixtures(args.root, args.prior, args.previous)
    print("Images", len(info["images"]), "cases", len(info["cases"]), "replay", len(info["replay"]))
