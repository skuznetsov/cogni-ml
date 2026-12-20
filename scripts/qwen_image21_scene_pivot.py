"""Prepare source-only attention crops and a separate training-only hinge contrast."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from qwen_image21_scene_draft import Renderer, View, poses
from qwen_image21_scene_draft_preview import inputs


def commands():
    return inputs(poses()) + inputs(poses(True))


def registrations():
    rows = list(poses()) + list(poses(True))
    return list(
        {
            r["id"]: {k: r[k] for k in ("id", "palm", "elbow", "split")} for r in rows
        }.values()
    )


def hinge(offset, angle, side):
    """An abrupt rigid hinge. Only the transition strip may be learned."""
    t = np.deg2rad(np.float32(angle))
    x, y = offset[..., 0], offset[..., 1]
    along = side * (x * np.cos(t / 2) - y * np.sin(t / 2))
    a = t * (along >= 0)
    c, s = np.cos(a) - 1, np.sin(a)
    return np.stack((c * x - s * y, s * x + c * y), axis=-1), np.abs(along) < 9


def crop_center(view, shifted):
    center = np.rint(view.guess).astype(int)
    return center + np.array([8 * view.side, -8]) if shifted else center


def mirror_inputs(qk):
    return [
        dict(r, id=r["id"] + "_mirror", mirror=True, noise_number=j // 2)
        for j, r in enumerate(qk)
        if r["side"] < 0
    ]


def prepare(cache, prior, root, weights):
    crops = root / "crops"
    crops.mkdir()
    renderer = Renderer(root, weights, cache)
    qk = []
    train = []
    try:
        for r in registrations():
            ident = r["id"]
            view = View(cache, ident, r["elbow"], r["palm"])
            for shifted in (False, True):
                key = ident + ("_shift" if shifted else "")
                path = crops / (key + ".png")
                center = crop_center(view, shifted)
                renderer.render(SimpleNamespace(ident=ident, center=center), crop=path)
                qk.append(
                    dict(id=key, pose=str(path), center=center.tolist(), side=view.side)
                )
            if r["split"] != "train":
                continue
            for label in poses():
                if label["id"] != ident or label["split"] != "train":
                    continue
                key = label["key"]
                ref = crops / (key + "_reference.png")
                hard = crops / (key + "_hard.png")
                pivot = np.array(label["pivot"], np.float32)
                flow, _ = hinge(view.grid - pivot, label["angle"], view.side)
                renderer.render(view, flow, crop=hard)
                renderer.render(view, view.field(label["angle"], pivot), crop=ref)
                if ref.read_bytes() != (prior / "crops" / (key + ".png")).read_bytes():
                    raise ValueError(f"changed controlled reference {key}")
                if ref.read_bytes() == hard.read_bytes():
                    raise ValueError(f"missing hinge contrast {key}")
                train.append(dict(id=key, pose=str(ref), zero=str(hard)))
    finally:
        renderer.close()
    zero = train[0]["zero"]
    train.insert(0, dict(id="identity", pose=zero, zero=zero))
    (root / "pairs.json").write_text(json.dumps(train, indent=2) + "\n")
    (root / "queries.json").write_text(json.dumps(qk, indent=2) + "\n")
    (root / "mirror.json").write_text(json.dumps(mirror_inputs(qk), indent=2) + "\n")
    print("Source crops", len(qk), "training contrasts", len(train) - 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "prior", "root", "weights"):
        parser.add_argument(name, type=lambda s: Path(s).resolve())
    prepare(**vars(parser.parse_args()))
