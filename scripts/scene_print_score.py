"""Score frozen scene print readouts and edits without running a model."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scene_print_boundary import truth
from scene_print_field import spots
from scene_print_probe import TEST, mask

THRESHOLDS = (95, 115, 135)
MODES = ("larger", "denser", "sparser")


def image(path):
    """Keep alpha for exact support checks; require the native image geometry."""
    with Image.open(path) as im:
        data = np.asarray(im.convert("RGBA"))
    if data.shape != (512, 512, 4):
        raise ValueError(f"Unexpected image shape: {path}")
    return data


def binary(pred, target):
    pred, target = np.asarray(pred, bool), np.asarray(target, bool)
    if pred.shape != target.shape:
        raise ValueError("Unregistered masks")
    tp = int((pred & target).sum())
    p, t = int(pred.sum()), int(target.sum())
    return dict(
        tp=tp,
        predicted=p,
        target=t,
        precision=tp / max(1, p),
        recall=tp / max(1, t),
        f1=2 * tp / max(1, p + t),
    )


def changes(a, baseline, dress, bag, swatch=None):
    """Count RGB changes separately from byte changes including alpha."""
    rgb = (a[..., :3] != baseline[..., :3]).any(axis=2)
    rgba = (a != baseline).any(axis=2)
    out = dict(
        rgb=int(rgb.sum()),
        outside_dress=int(rgb[~dress].sum()),
        bag=int(rgb[bag].sum()),
        rgba_outside_dress=int(rgba[~dress].sum()),
    )
    if swatch is not None:
        out["swatch"] = int(rgb[swatch].sum())
    return out


def dot_count(ink, dress):
    dots, _ = spots(ink.astype(np.float32), dress)
    return len(dots)


def print_stats(a, dress, old, target=None, flat=None):
    result = {}
    skirt = np.indices(dress.shape)[0] >= 290
    for threshold in THRESHOLDS:
        ink = (a[..., 1] > threshold) & dress
        row = dict(white_area=int(ink.sum()), dots=dot_count(ink, dress))
        if target is not None:
            row.update(
                full=binary(ink, target),
                new=binary(ink & ~old, target & ~old),
                retention=float((ink & old).sum() / max(1, old.sum())),
                skirt=dict(
                    full=binary(ink & skirt, target & skirt),
                    new=binary(ink & ~old & skirt, target & ~old & skirt),
                ),
            )
        if flat is not None:
            row["flat_negative_new"] = binary(ink & ~old, flat & ~old)
        result[str(threshold)] = row
    return result


def reference(root, name):
    classes = truth(root, name)
    dress = (classes == 1) | (classes == 2)
    bag = classes == 3
    swatch = mask(root / "masks/challenge-swatch.png") if name == "challenge" else None
    if name == "original":
        old = (image(root / "frames/original.png")[..., 1] > 115) & dress
    else:
        old = classes == 2
    return dress, bag, swatch, old


def score(root):
    names = TEST + ["challenge"]
    refs = {n: reference(root, n) for n in names}
    result = dict(
        schema=1,
        definitions={
            "readout": "score >= 0.5; original uses green > 115 within SAM garment",
            "white": "decoded green > threshold within reference garment",
            "new": "white minus original ink against analytic target minus original ink",
            "skirt": "rows y >= 290",
            "changes": "RGB pixel counts versus native unedited feature reconstruction; source compares input RGB",
            "dots": "accepted connected islands from scene_print_field.spots",
        },
        models={},
    )
    for kind in ("qwen", "ideo"):
        folder = root / kind
        model = dict(readout={}, outputs={}, self={})
        for name in TEST:
            dress, _, _, old = refs[name]
            with np.load(folder / "edits" / (name + ".npz")) as fields:
                model["readout"][name] = {
                    arm: binary((fields[arm] >= 0.5) & dress, old) for arm in ("packed", "feature")
                }
        for name in names:
            dress, bag, swatch, old = refs[name]
            base_path = (
                folder / ("features" if name == "challenge" else "baseline") / (name + ".png")
            )
            base = image(base_path)
            source = image(root / "frames" / (name + ".png"))
            model.setdefault("baselines", {})[name] = dict(
                source_changes=changes(base, source, dress, bag, swatch),
                print=print_stats(base, dress, old),
            )
            arms = {"transport": MODES, "consensus": MODES}
            if name in TEST:
                arms["decoded"] = (*MODES, "midpoint", "larger-packed", "denser-packed")
            if name == "original":
                arms["protected"] = MODES
            for arm, modes in arms.items():
                support = None
                if arm in ("transport", "consensus"):
                    with Image.open(folder / arm / (name + "-mask.png")) as im:
                        support = np.asarray(im.convert("L")) != 0
                for mode in modes:
                    path = folder / arm / (name + "-" + mode + ".png")
                    a = image(path)
                    if arm == "protected" or (arm == "decoded" and not mode.endswith("-packed")):
                        if a[~dress].tobytes() != base[~dress].tobytes():
                            raise AssertionError(f"Changed protected exterior: {path}")
                    if support is not None and a[~support].tobytes() != base[~support].tobytes():
                        raise AssertionError(f"Changed outside automatic click: {path}")
                    target = flat = None
                    if name != "original" and name != "challenge":
                        layout = name.split("-")[0]
                        edit = mode.removesuffix("-packed")
                        if edit == "midpoint":
                            edit = "denser"
                        if edit in ("larger", "denser"):
                            target = mask(root / "masks" / f"{layout}-{edit}.png")
                            flat = mask(root / "masks" / f"{layout}-flat.png")
                    model["outputs"][f"{arm}/{name}-{mode}"] = dict(
                        changes=changes(a, base, dress, bag, swatch),
                        source_changes=changes(a, source, dress, bag, swatch),
                        print=print_stats(a, dress, old, target, flat),
                    )
        self_image = image(folder / "decoded/self.png")
        if self_image.tobytes() != image(folder / "baseline/original.png").tobytes():
            raise AssertionError("Self replay differs from baseline")
        model["self"] = dict(exact_rgba=True)
        result["models"][kind] = model
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    (args.root / "scores.json").write_text(json.dumps(score(args.root), indent=2) + "\n")
