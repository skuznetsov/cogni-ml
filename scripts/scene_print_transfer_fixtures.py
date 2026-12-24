"""Transfer fixtures for hidden dress ownership under unfamiliar interventions."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from scene_print_occluded import FULL, PANEL, cover
from scene_print_probe import mask
from scene_print_trio import LAYOUTS, SEEDS, frame
from scene_pivot_trace import SIGMA, digest, read, save

FAMILIES = ("base", "curve", "asym", "decoy", "mixed")
PROTOCOL = dict(
    panel=list(PANEL),
    opaque=list(FULL),
    seeds=list(SEEDS),
    sigma=float(SIGMA),
    readout="train base only on other layout and other noise seeds, all blocks, free partial matching",
    branches=["edge", "shift_edge", "input", "shift_input"],
    families=list(FAMILIES),
)


def curve_frame(rgb, dress, desc, truth, strength=1.0):
    """Warp the routing inside the wide panel, leaving its exterior unchanged."""
    y, x = np.indices(dress.shape)
    t = np.clip((y - 176) / 160, 0, 1)
    ease = t * t * (3 - 2 * t)
    out = np.full_like(rgb, [214, 209, 205])
    for i in (2, 1, 0) if desc["source"] == "l2" else (0, 1, 2):
        col = truth[i]
        origin = desc["top"][i]
        end = desc["hem"][col] if col >= 0 else origin
        phase = i * 0.9 + (0.35 if desc["source"] == "l3" else 0.0)
        amplitude = (48 if i != 1 else -58) * (1 if desc["source"] == "l2" else -1)
        bend = strength * amplitude * np.sin(np.pi * t) ** 2 * np.cos(2 * np.pi * t + phase)
        center = origin + (end - origin) * ease + bend
        u = np.clip(np.rint(256 + (x - center) / desc["scale"]).astype(int), 0, 511)
        active = dress[y, u]
        if desc["source"] == "l3":
            active &= ~((y >= 176) & (y < 245) & (np.abs(u - 256) > 72))
        if col == -1:
            active &= y < 205
        out[active] = rgb[y[active], u[active]]
    if desc["source"] == "l3":
        for origin in desc["top"]:
            u = np.clip(np.rint(256 + (x - origin) / desc["scale"]).astype(int), 0, 511)
            sleeve = (y >= 176) & (y < 245) & (np.abs(u - 256) > 72) & dress[y, u]
            out[sleeve] = rgb[y[sleeve], u[sleeve]]
    return out


def decoys(scene, rgb, dress, desc):
    """Add identical short textile branches at every anchor, without using ownership."""
    out = scene.copy()
    y, x = np.indices(dress.shape)
    sign = 1 if desc["source"] == "l2" else -1
    # Both sides of every anchor get a taper. The continuation ends inside the panel.
    for anchors, start, direction in ((desc["top"], 176, 1), (desc["hem"], 335, -1)):
        for i, anchor in enumerate(anchors):
            d = (y - start) * direction
            q = np.clip(d / 30, 0, 1)
            side = sign * (1 if i != 1 else -1)
            center = anchor + side * (22 + (55 + 3 * i) * np.sin(q * np.pi / 2) ** 2)
            width = (12 + i) * (1 - q) + 2
            u = np.clip(np.rint(256 + (x - center) / 0.38).astype(int), 0, 511)
            # Use actual cloth texture at the source, including its printed dots.
            v = np.clip(145 + np.rint(q * 85).astype(int), 0, 511)
            branch = (d >= 0) & (d <= 35) & (np.abs(x - center) < width) & dress[v, u]
            # Preserve existing textile and its connection where branches overlap.
            background = np.all(out == [214, 209, 205], axis=2)
            take = branch & background
            out[take] = rgb[v[take], u[take]]
    return out


def asymmetric(rgb, layout):
    """Cover the core with two different, mildly irregular boundaries."""
    x = np.arange(512)
    if layout == "B":
        x = 511 - x
    upper = 192 - np.clip(np.rint(4 + 3 * np.sin(x / 38) + 2 * x / 511), 0, 9).astype(int)
    lower = 320 + np.clip(np.rint(4 + 3 * np.cos(x / 53) - 2 * x / 511), 0, 9).astype(int)
    out = rgb.copy()
    y = np.arange(512)[:, None]
    out[(y >= upper) & (y < lower)] = [63, 89, 112]
    out[(y >= upper) & (y < upper + 3)] = [118, 145, 163]
    out[(y >= lower - 3) & (y < lower)] = [29, 54, 71]
    return out


def rim_deltas(observed, reference):
    """Count changed RGB pixels in the visible upper and lower rims."""
    changed = np.any(observed != reference, axis=2)
    return int(changed[176:192].sum()), int(changed[320:336].sum())


def fixtures(root: Path, prior: Path, source: Path):
    """Write the 90 scenes, preserving the four original wide controls."""
    old = read(prior / "design.json")
    source_info = read(source / "design.json")
    for folder in ("frames", "clear", "opaque"):
        (root / folder).mkdir(parents=True)
    info = dict(
        protocol=PROTOCOL, cases={}, images={}, groups={k: [] for k in old["groups"]}, clear={}
    )

    def copy_image(src, dest, expected):
        if digest(src) != expected:
            raise ValueError(f"Changed source: {src.name}")
        dest.write_bytes(src.read_bytes())

    def store(key, pixels):
        path = root / "frames" / (key + ".png")
        Image.fromarray(pixels).save(path)
        info["images"][key] = digest(path)

    for key in ("blank", *old["groups"]):
        path = root / "frames" / (key + ".png")
        copy_image(prior / "frames" / path.name, path, old["images"][key])
        info["images"][key] = digest(path)

    sources = {}
    for layout, desc in LAYOUTS.items():
        src = desc["source"]
        photo, silhouette = source / "frames" / (src + "-source.png"), source / "masks" / (
            src + ".png"
        )
        if (
            digest(photo) != source_info["images"][photo.stem]
            or digest(silhouette) != source_info["masks"][src]
        ):
            raise ValueError("Changed source dress")
        sources[layout] = (np.asarray(Image.open(photo).convert("RGB")), mask(silhouette))

    for family in FAMILIES:
        for origin, case in old["cases"].items():
            key = f"{family}_{origin}"
            layout = case["layout"]
            desc = LAYOUTS[layout]
            rgb, dress = sources[layout]
            clear_path = root / "clear" / (key + ".png")
            old_clear = prior / case["clear"]
            if digest(old_clear) != old["clear"][origin]:
                raise ValueError("Changed clear reference")
            original = np.asarray(Image.open(old_clear).convert("RGB"))
            if family == "base" and not np.array_equal(
                frame(rgb, dress, desc, case["truth"]), original
            ):
                raise ValueError("Changed original routing")
            if family == "base" or family == "asym":
                clear_path.write_bytes(old_clear.read_bytes())
                clear = original
            else:
                clear = (
                    curve_frame(rgb, dress, desc, case["truth"])
                    if family in ("curve", "mixed")
                    else original.copy()
                )
                if family in ("decoy", "mixed"):
                    without_decoys = clear
                    clear = decoys(clear, rgb, dress, desc)
                    observe = (
                        (lambda a: asymmetric(a, layout))
                        if family == "mixed"
                        else (lambda a: cover(a, PANEL))
                    )
                    if min(rim_deltas(observe(clear), observe(without_decoys))) < 300:
                        raise ValueError("False continuation is absent from a visible rim")
                # All changes must disappear under the common wide cover.
                if not np.array_equal(cover(clear, FULL), cover(original, FULL)):
                    raise ValueError("Changed wide control")
                Image.fromarray(clear).save(clear_path)
            observed = (
                asymmetric(clear, layout) if family in ("asym", "mixed") else cover(clear, PANEL)
            )
            if not np.array_equal(cover(observed, FULL), cover(original, FULL)):
                raise ValueError("Wide control mismatch")
            if family == "base":
                copy_image(
                    prior / case["frame"], root / "frames" / (key + ".png"), old["images"][origin]
                )
                if not np.array_equal(
                    observed, np.asarray(Image.open(prior / case["frame"]).convert("RGB"))
                ):
                    raise ValueError("Changed base observation")
                info["images"][key] = digest(root / "frames" / (key + ".png"))
            else:
                store(key, observed)
            group = case["group"]
            opaque_path = root / "opaque" / (key + ".png")
            copy_image(prior / case["opaque"], opaque_path, old["images"][group])
            info["groups"][group].append(key)
            info["clear"][key] = digest(clear_path)
            info["cases"][key] = dict(
                case,
                family=family,
                origin=origin,
                frame=f"frames/{key}.png",
                clear=f"clear/{key}.png",
                opaque=f"opaque/{key}.png",
            )
    if len(info["cases"]) != 90 or len(set(info["images"].values())) != 95:
        raise ValueError("Duplicate or missing observations")
    save(root / "design.json", info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--prior", required=True, type=Path)
    parser.add_argument("--source", required=True, type=Path)
    args = parser.parse_args()
    fixtures(args.root, args.prior, args.source)
