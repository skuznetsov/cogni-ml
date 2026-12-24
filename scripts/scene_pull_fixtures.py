"""Training triples and unseen drape profiles for single-frame pull estimation."""

import argparse
from pathlib import Path
from shutil import copyfile

import numpy as np
from PIL import Image

from scene_bodice_fixtures import BACKGROUNDS, CUTS, texture
from scene_drape_fixtures import LIP, photograph, pose, pull
from scene_pivot_trace import digest, read, save


def triples(rng):
    """Each waist has its own randomized sign order, offset and magnitude."""
    for trial, angle in enumerate(rng.permutation([0, 4, -4, 6, -6, 0] * 2).tolist()):
        fixed = trial % 2 == 0
        amps = rng.choice([2, 4, 6, 10, 12, 16], 3)
        shifts = rng.choice([-6, -4, -2, 0, 2, 4, 6], 3)
        signs = np.stack([rng.permutation([-1, 0, 1]) for _ in range(3)], axis=1)
        signed = signs * amps
        drape = shifts - signed if fixed else np.broadcast_to(shifts, signed.shape)
        yield angle, fixed, signed.tolist(), drape.tolist()


def fixtures(root, previous):
    old = read(previous / "design.json")["cases"]
    frames = root / "frames"
    frames.mkdir(parents=True)
    images, cases, replay = {}, {}, {}
    rng = np.random.default_rng(690217)
    for cut, (xs, _, split) in CUTS.items():
        for bg in BACKGROUNDS[split]:
            pattern = texture(bg)
            layout = f"{cut}-{bg}"

            def add(key, mode, angle, signed, drape, **meta):
                tops = pose([[x, 160] for x in xs], angle)
                # All lower slots are discarded before encoding, even for random triples.
                rgb = photograph(
                    cut,
                    pattern,
                    [0, 1, 2],
                    drape,
                    angle,
                    route_dx=np.array(signed) / LIP,
                    quintic=split == "test",
                )
                path = frames / (key + ".png")
                Image.fromarray(rgb).save(path, compress_level=1)
                images[key] = digest(path)
                cases[key] = dict(
                    upper=key,
                    mode=mode,
                    cut=cut,
                    background=bg,
                    split=split,
                    tops=tops,
                    roll=angle,
                    signed=signed,
                    drift=drape,
                    **meta,
                )

            if split == "train":
                for i, (angle, fixed, values, drapes) in enumerate(triples(rng)):
                    group = f"train-{layout}-{i:02d}"
                    for j, (signed, drape) in enumerate(zip(values, drapes)):
                        add(
                            f"{group}-{j}",
                            "fixed_edge" if fixed else "fixed_drape",
                            angle,
                            signed,
                            drape,
                            group=group,
                        )
                continue
            group = [
                (k, c)
                for k, c in old.items()
                if c["condition"] == "both" and c["cut"] == cut and c["background"] == bg
            ]
            for k, c in group:
                add(
                    "curve-" + k,
                    "curve",
                    c["roll"],
                    pull(c).tolist(),
                    c["drift"],
                    source=k,
                    truth=c["truth"],
                )
            key, c = next((k, c) for k, c in group if -1 not in c["truth"])
            for j in range(3):
                for value, label in [(-8, "neg"), (0, "zero"), (8, "pos")]:
                    signed = pull(c).tolist()
                    signed[j] = value
                    drape = c["drift"].copy()
                    # Intervene at a nonzero common endpoint on a novel curve.
                    drape[j] = (-5 if (j + int(c["roll"] > 0)) % 2 else 5) - value
                    pair = f"reverse-{layout}-{j}"
                    add(
                        pair + "-" + label,
                        "reverse",
                        c["roll"],
                        signed,
                        drape,
                        group=pair,
                        index=j,
                        source=key,
                    )
    for source in ("halter-wood-00-both", "boat-tile-11-both"):
        key = "replay-" + source
        copyfile(previous / old[source]["frame"], frames / (key + ".png"))
        images[key] = digest(frames / (key + ".png"))
        replay[key] = source
    info = dict(images=images, cases=cases, replay=replay)
    validate(info, old)
    save(root / "design.json", info)
    return info


def validate(info, old):
    cases = info["cases"]
    tr = [c for c in cases.values() if c["split"] == "train"]
    test = [c for c in cases.values() if c["split"] == "test"]
    if len(tr) != 144 or len(test) != 84 or len(cases) != 228 or len(info["replay"]) != 2:
        raise ValueError("Incomplete pull fixtures")
    if set(info["images"]) != set(cases) | set(info["replay"]):
        raise ValueError("Image inventory mismatch")
    if any(k != c["upper"] for k, c in cases.items()):
        raise ValueError("Renamed observation")
    if (
        sum(c["mode"] == "fixed_edge" for c in tr) != 72
        or sum(c["mode"] == "fixed_drape" for c in tr) != 72
    ):
        raise ValueError("Unbalanced intervention types")
    for field in ("cut", "background"):
        if {c[field] for c in tr} & {c[field] for c in test}:
            raise ValueError("Training leakage")
    if {info["images"][c["upper"]] for c in tr} & {info["images"][c["upper"]] for c in test}:
        raise ValueError("Duplicate training frame")
    for group in {c["group"] for c in tr}:
        obs = [c for c in tr if c["group"] == group]
        signed = np.asarray([c["signed"] for c in obs])
        drape = np.asarray([c["drift"] for c in obs])
        if (
            len(obs) != 3
            or len({info["images"][c["upper"]] for c in obs}) != 3
            or any(
                c[k] != obs[0][k]
                for c in obs
                for k in ("tops", "cut", "background", "roll", "mode")
            )
        ):
            raise ValueError("Unmatched training group")
        if not (np.all((signed == 0).sum(0) == 1) and np.all(signed.sum(0) == 0)):
            raise ValueError("Missing zero or reversal")
        fixed = signed + drape if obs[0]["mode"] == "fixed_edge" else drape
        if not (fixed == fixed[0]).all():
            raise ValueError("Invalid intervention")
    held = [c["source"] for c in test if c["mode"] == "curve"]
    if len(held) != 48 or set(held) != {
        k for k, c in old.items() if c["split"] == "test" and c["condition"] == "both"
    }:
        raise ValueError("Incomplete novel curve comparison")
    for c in test:
        src = old[c["source"]]
        if (
            src["split"] != "test"
            or src["condition"] != "both"
            or any(src[k] != c[k] for k in ("tops", "cut", "background", "roll"))
        ):
            raise ValueError("Mismatched test geometry")
        if c["mode"] == "curve" and (
            c["truth"] != src["truth"]
            or c["drift"] != src["drift"]
            or c["signed"] != pull(src).tolist()
        ):
            raise ValueError("Mismatched novel curve label")
    groups = {c["group"] for c in test if c["mode"] == "reverse"}
    if len(groups) != 12:
        raise ValueError("Missing held-out triples")
    for g in groups:
        a, b, c = (cases[g + "-" + s] for s in ("neg", "zero", "pos"))
        j = a["index"]
        src = old[a["source"]]
        if (
            j not in range(3)
            or abs(b["drift"][j]) != 5
            or -1 in src["truth"]
            or len({info["images"][v["upper"]] for v in (a, b, c)}) != 3
            or any(
                v["signed"][i] != pull(src)[i] or v["drift"][i] != src["drift"][i]
                for v in (a, b, c)
                for i in range(3)
                if i != j
            )
        ):
            raise ValueError("Unmatched held-out reversal")
        if [v["signed"][j] for v in (a, b, c)] != [-8, 0, 8]:
            raise ValueError("Invalid held-out signs")
        for v in (a, c):
            if (
                v["source"] != b["source"]
                or v["index"] != b["index"]
                or not np.array_equal(
                    np.asarray(v["signed"]) + v["drift"], np.asarray(b["signed"]) + b["drift"]
                )
            ):
                raise ValueError("Endpoint changed")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("previous", type=Path)
    args = cli.parse_args()
    print("Images", len(fixtures(args.root, args.previous)["images"]))
