"""Ask whether a clicked bodice attends to its skirt across a full occlusion."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from scene_dot_probe import encode
from scene_fabric_probe import field
from scene_pivot_trace import SIGMA, digest, forward, job, read, save
from scene_print_probe import TRAIN, TEST, silhouette

HEADS = {"qwen": 32, "ideo": 18}


def tile(x, y):
    """Four 16px image tokens around a point on a cell boundary."""
    return [(y // 16 + j) * 32 + x // 16 + i for j in (-1, 0) for i in (-1, 0)]


def layout(name):
    if name.startswith("cross-"):
        return dict(
            bodice=tile(192, 160),
            upper=tile(192, 112),
            second=tile(320, 160),
            second_upper=tile(320, 112),
            wall=tile(192, 16),
            second_wall=tile(320, 16),
            left=tile(128, 352),
            right=tile(384, 352),
            bar=tile(256, 256),
        )
    if name.startswith("twins"):
        other = 384 if name.endswith("left") else 128
        # The probe receives both candidate bridges for a bent object and
        # both for a vertical one. No path is chosen from the answer.
        return dict(
            bodice=tile(256, 160),
            upper=tile(256, 112),
            bar=tile(256, 256),
            wall=tile(256, 16),
            left=tile(128, 352),
            right=tile(384, 352),
            second=tile(other, 160),
            second_upper=tile(other, 112),
            **{f"bridge{x}": tile(x, 256) for x in (128, 192, 320, 384)},
        )
    dx = 64 if name.startswith("l3") else 96
    return dict(
        bodice=tile(256, 160),
        upper=tile(256, 112),
        bar=tile(256, 256),
        wall=tile(256, 16),
        left=tile(256 - dx, 352),
        right=tile(256 + dx, 352),
    )


def fixture(rgb, dress, name, sign, blank=False):
    """Move the skirt behind a screen. Place an identical detached swatch opposite it."""
    if sign not in (-1, 1):
        raise ValueError("Invalid side")
    dx = 64 if name.startswith("l3") else 96
    a, b = 256 + sign * dx, 256 - sign * dx
    cloth = np.roll(dress, sign * 48, axis=1)
    src = np.roll(rgb, sign * 48, axis=1)
    out = rgb.copy()
    out[224:] = [214, 209, 205]
    lower = cloth.copy()
    lower[:288] = False
    out[lower] = src[lower]
    if blank:
        out[:224] = [214, 209, 205]
    out[224:288] = [24, 107, 116]
    out[224:228] = [22, 78, 84]
    out[284:288] = [22, 78, 84]
    if not lower[336:368, a - 16 : a + 16].all() or lower[328:376, b - 24 : b + 24].any():
        raise ValueError("Invalid skirt or distractor")
    out[336:368, b - 16 : b + 16] = out[336:368, a - 16 : a + 16]
    return out


def fixtures(root):
    work = root / "links"
    folder = work / "frames"
    folder.mkdir()
    info = dict(images={}, cases={}, sigma=float(SIGMA))
    for i, name in enumerate(TRAIN + TEST):
        rgb = np.asarray(Image.open(root / "frames" / (name + ".png")).convert("RGB"))
        dress = silhouette(root, name)
        for sign in (-1, 1):
            for blank in ([False] if name in TRAIN else [False, True]):
                key = name + ("-left" if sign < 0 else "-right") + ("-blank" if blank else "")
                path = folder / (key + ".png")
                Image.fromarray(fixture(rgb, dress, name, sign, blank)).save(path)
                info["images"][key] = digest(path)
                info["cases"][key] = dict(
                    name=name, sign=sign, blank=blank, train=name in TRAIN, seed=8731 + i
                )
    save(work / "design.json", info)


def twin_frame(rgb, mask, sign, covered):
    """Two exact copies. One torso is equidistant from both skirt targets."""
    y, x = np.indices(mask.shape)
    t = np.clip((y - 176) / 160, 0, 1)
    t = t * t * (3 - 2 * t)
    out = np.full_like(rgb, [214, 209, 205])
    used = np.zeros_like(mask)
    for center in (256 + sign * 128 * t, 256 - sign * 128):
        u = np.rint(256 + (x - center) / 0.39).astype(int)
        u = np.clip(u, 0, 511)
        active = mask[y, u]
        if (active & used).any():
            raise ValueError("Overlapping garments")
        out[active] = rgb[y[active], u[active]]
        used |= active
    if covered:
        out[224:288] = [24, 107, 116]
    if out[336:368, 112:144].tobytes() != out[336:368, 368:400].tobytes():
        raise ValueError("Different bottom patches")
    return out


def twins(root):
    work = root / "twins"
    folder = work / "frames"
    folder.mkdir(parents=True)
    info = dict(images={}, cases={}, sigma=float(SIGMA))
    for kind in HEADS:
        (work / (kind + "-probe")).symlink_to(root / "links" / (kind + "-probe"))
    for i, name in enumerate(TEST[:2]):
        rgb = np.asarray(Image.open(root / "frames" / (name + ".png")).convert("RGB"))
        dress = silhouette(root, name)
        for sign in (-1, 1):
            for covered in (False, True):
                key = (
                    "twins-"
                    + name
                    + ("-covered" if covered else "-clear")
                    + ("-left" if sign < 0 else "-right")
                )
                path = folder / (key + ".png")
                Image.fromarray(twin_frame(rgb, dress, sign, covered)).save(path)
                info["images"][key] = digest(path)
                info["cases"][key] = dict(name=key, sign=sign, covered=covered, seed=9317 + i)
    save(work / "design.json", info)


def crossing_frame(rgb, mask, route):
    """Route identical fixed tops into identical fixed skirts in either depth order."""
    if route not in ("straight", "over", "under"):
        raise ValueError("Unknown route")
    y, x = np.indices(mask.shape)
    t = np.clip((y - 176) / 160, 0, 1)
    t = t * t * (3 - 2 * t)
    out = np.full_like(rgb, [214, 209, 205])
    for side in ((-1, 1) if route == "under" else (1, -1)):
        endpoint = side if route == "straight" else -side
        center = 256 + 64 * side * (1 - t) + 128 * endpoint * t
        u = np.clip(np.rint(256 + (x - center) / 0.39).astype(int), 0, 511)
        active = mask[y, u]
        out[active] = rgb[y[active], u[active]]
    return out


def crossings(root):
    work = root / "cross"
    folder = work / "frames"
    folder.mkdir(parents=True)
    info = dict(images={}, cases={}, sigma=float(SIGMA))
    for kind in HEADS:
        (work / (kind + "-probe")).symlink_to(root / "links" / (kind + "-probe"))
    for i, name in enumerate(TEST[:2]):
        rgb = np.asarray(Image.open(root / "frames" / (name + ".png")).convert("RGB"))
        dress = silhouette(root, name)
        anchor = "cross-" + name + "-straight"
        for route in ("straight", "over", "under"):
            key = "cross-" + name + "-" + route
            out = crossing_frame(rgb, dress, route)
            if route == "straight":
                reference = out
            if not np.array_equal(out[:176], reference[:176]) or not np.array_equal(
                out[336:], reference[336:]
            ):
                raise ValueError("Fixed anchors changed")
            if not np.array_equal(out[336:368, 112:144], out[336:368, 368:400]):
                raise ValueError("Different skirt patches")
            path = folder / (key + ".png")
            Image.fromarray(out).save(path)
            info["images"][key] = digest(path)
            info["cases"][key] = dict(
                name=key, sign=-1 if route == "straight" else 1, seed=9617 + i, anchor=anchor
            )
    save(work / "design.json", info)


def trace(root, kind, base, repeat=False):
    work = root / kind / ("trace-repeat" if repeat else "trace")
    work.mkdir()
    hashes = read(root / kind / "encode/hashes.json")
    jobs = []
    for key, case in read(root / "design.json")["cases"].items():
        path = root / kind / "encode" / (key + ".f32")
        if digest(path) != hashes[key]:
            raise ValueError("Stale source encoding")
        z = field(path)
        if "anchor" in case:
            reference = root / kind / "encode" / (case["anchor"] + ".f32")
            if digest(reference) != hashes[case["anchor"]]:
                raise ValueError("Unverified anchor")
            # Eliminate leakage from the VAE receptive field outside rows 11..20.
            z = z.copy()
            outer = (np.arange(1024) // 32 < 11) | (np.arange(1024) // 32 >= 21)
            z[outer] = field(reference)[outer]
        ids = layout(case["name"])
        rows = sorted(sum(ids.values(), []))
        noise = np.random.default_rng(case["seed"] + (1000 if repeat else 0)).standard_normal(
            z.shape, dtype=np.float32
        )
        x = (1 - SIGMA) * z + SIGMA * noise
        # Symmetric, independent of the answer. Equalize noise and content.
        x[ids["left"]] = x[ids["right"]] = (x[ids["left"]] + x[ids["right"]]) * np.float32(0.5)
        if x[ids["left"]].tobytes() != x[ids["right"]].tobytes():
            raise ValueError("Token mismatch")
        if not jobs and kind == "qwen":
            jobs.append(job(work, "warmup", x))
        jobs.append(job(work, key, x, trace=str(work / (key + ".trace")), rows=rows, qk_only=True))
    first = next(j for j in jobs if "trace" in j)
    jobs.append(job(work, "replay", Path(first["input"])))
    forward(base, work, kind, root / (kind + "-probe"), jobs, ideogram_noise_fraction=True)
    if digest(work / "replay.clean") != digest(Path(first["output"])):
        raise ValueError("Tracing changed output")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("fixtures", "trace"))
    cli.add_argument("root", type=Path)
    cli.add_argument("--base", type=Path)
    cli.add_argument("--kind", choices=tuple(HEADS))
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--twins", action="store_true")
    mode.add_argument("--cross", action="store_true")
    cli.add_argument("--repeat", action="store_true", help="Repeat fixed crossings with seed +1000")
    args = cli.parse_args()
    if args.repeat and (not args.cross or args.stage != "trace"):
        cli.error("--repeat requires trace --cross")
    root = args.root.resolve()
    variant, make = (
        ("cross", crossings)
        if args.cross
        else (("twins", twins) if args.twins else ("links", fixtures))
    )
    if args.stage == "fixtures":
        make(root)
    elif args.kind and args.base:
        root = root / variant
        if not args.repeat:
            encode(root, args.kind)
        trace(root, args.kind, args.base.resolve(), args.repeat)
    else:
        cli.error("Trace requires --kind and --base")
