"""Controlled wrist poses and cached Qwen feature transport for the draft probe."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
from scipy import ndimage as ndi

from qwen_image21_scene_connectivity import GRID

# Source-only cuff annotations, in the coordinate system of the registered toy.
# Held-out cuffs are used only by the target renderer and the independent scorer.
CUFFS = {
    21: {
        12: (121, 113),
        16: (126, 113),
        20: (143, 113),
        44: (156, 118),
        46: (142, 111),
        48: (141, 111),
        50: (148, 124),
    },
    22: {
        18: (50, 157),
        20: (29, 138),
        32: (39, 130),
        82: (41, 128),
        84: (31, 126),
        86: (40, 127),
        50: (116, 110),
        52: (136, 108),
        54: (145, 99),
        56: (141, 98),
        58: (140, 98),
        60: (134, 100),
    },
}
# The carton touches the fingers. Clip the moving layer to the visible
# side of its edge in these source crops, before applying any command.
BOX_EDGE = {
    "ninja22_052": 174,
    "ninja22_054": 177,
    "ninja22_056": 174,
    "ninja22_058": 171,
    "ninja22_060": 166,
}
TRAIN = (-45, -30, -15, 15, 30, 45)
TEST = (-34, -20, 20, 34)
LOCAL = GRID[:64, :64].copy() - 32


# Follow-up diagnostic, never used for model selection or optimization.
NEAR = {8: (128, 103), 18: (121, 107), 22: (130, 107), 32: (134, 117), 36: (136, 117)}


def poses(same_clip=False):
    path = (
        Path(__file__).resolve().parents[1]
        / "spec/fixtures/qwen_image21_scene_arms.json"
    )
    labels = json.loads(path.read_text())
    groups = (
        [(21, NEAR, False)]
        if same_clip
        else [(21, CUFFS[21], True), (22, CUFFS[22], False)]
    )
    for video, cuffs, train in groups:
        for index, pivot in cuffs.items():
            name = f"ninja{video}_{index:03}"
            subject = labels[name]
            arm = 0 if video == 22 and index in (18, 20, 32, 82, 84, 86) else 1
            rig = subject["arms"][arm]
            if not rig["clear"]:
                raise ValueError(f"unclear view {name}")
            for angle in TRAIN if train else TEST:
                yield dict(
                    id=name,
                    key=f"{name}_{'p' if angle > 0 else 'm'}{abs(angle)}",
                    angle=angle,
                    split="train" if train else "test",
                    pivot=list(pivot),
                    body=subject["body"],
                    **{k: rig[k] for k in ("elbow", "palm", "shoulder")},
                )


def smooth(x):
    u = np.clip(x, 0, 1)
    return u * u * (3 - 2 * u)


def inverse_flow(offset, degrees, side):
    """Positive command is visually counterclockwise on a y-down grid."""
    theta = np.deg2rad(np.float32(degrees))
    x, y = offset[..., 0], offset[..., 1]
    # Taper through the cuff, keep the distal hand rigid.
    along = side * (x * np.cos(theta / 2) - y * np.sin(theta / 2))
    amount = smooth((along + 9) / 18)
    a = theta * amount
    c, s = np.cos(a) - 1, np.sin(a)
    return np.stack((c * x - s * y, s * x + c * y), axis=-1)


class View:
    """All inputs available before an edit. Never ingest the labelled pivot."""

    def __init__(self, cache, ident, elbow, palm):
        self.ident = ident
        self.palm = np.array(palm, np.float32)
        arm = self.palm - np.asarray(elbow, np.float32)
        self.side = int(np.sign(arm[0]))
        self.guess = self.palm - 0.5 * arm
        self.center = np.rint(self.guess + [self.side * 10, 0]).astype(int)
        self.grid = LOCAL + self.center.astype(np.float32)
        self.valid = ((self.grid >= 0) & (self.grid < 192)).all(axis=-1)
        self.x, self.y = self.grid.clip(0, 191).astype(int).transpose(2, 0, 1)
        feats = np.fromfile(
            cache / "features" / "qwen" / f"{ident}.f32", "<f4"
        ).reshape(192, 192, 144)
        # Per-view feature PCs use only the currently cached, unedited object.
        patch = feats[self.y, self.x].reshape(-1, 144)
        patch -= patch.mean(0)
        _, v = np.linalg.eigh(patch.T @ patch)
        pcs = patch @ v[:, -4:]
        # The earlier conservative graph cut omits dark fingertip edges.
        # Isolate the hand component on the dark side of the dominant PC.
        pc = v[:, -1]
        level = feats @ pc
        near = np.linalg.norm(GRID - self.palm, axis=-1) < 5
        dark = np.median(level[near])
        lo, hi = np.percentile(level[self.y, self.x], (5, 90))
        if dark > (lo + hi) / 2:
            level, dark, lo, hi = -level, -dark, -hi, -lo
        dx, dy = (GRID - self.palm).transpose(2, 0, 1)
        self.visible = GRID[..., 0] < BOX_EDGE.get(ident, 192)
        window = (dx * self.side >= -40) & (dx * self.side <= 23)
        window &= (abs(dy) <= 21) | ((dx * self.side < -8) & (abs(dy) < 32))
        window &= self.visible
        blobs, _ = ndi.label(window & (level < lo + 0.45 * (hi - lo)), np.ones((3, 3)))
        hits = np.bincount(blobs[near], minlength=2)[1:]
        if hits.max() < 10:
            raise ValueError(f"missing hand {ident}")
        self.mask = mask = blobs == 1 + np.argmax(hits)
        self.region = ndi.binary_dilation(mask, iterations=3) & self.visible
        self.donor = ndi.distance_transform_edt(
            ndi.binary_dilation(
                self.region | ~self.visible | (level < lo + 0.45 * (hi - lo)),
                iterations=2,
            ),
            return_distances=False,
            return_indices=True,
        )[::-1].transpose(1, 2, 0)
        pcs *= np.sign(np.mean(pcs[mask[self.y, self.x].ravel()], axis=0))
        self.features = (pcs / (pcs.std(axis=0) + 1e-5)).reshape(64, 64, 4).clip(-4, 4)
        self.support = self.valid & self.visible[self.y, self.x]
        for anchor in (self.guess, self.palm):
            if not np.isfinite(anchor).all():
                raise ValueError("invalid registration")

    def distal(self, pivot):
        d = GRID - pivot
        return (
            self.mask
            & (self.side * d[..., 0] >= -2)
            & (self.side * (GRID[..., 0] - self.palm[0]) < 23)
            & (abs(GRID[..., 1] - self.palm[1]) <= 20)
        )

    def field(self, angle, pivot=None):
        if pivot is None:
            pivot = self.guess
        return inverse_flow(self.grid - np.asarray(pivot, np.float32), angle, self.side)

    def mapping(self, flow):
        """Transport features only inside source or destination foreground.

        A second disconnected object must not be swept along with the toy.
        Restrict the moving source to the hand end of the registered arm.
        """
        moved = self.grid + flow
        u, v = np.rint(moved).clip(0, 191).astype(int).transpose(2, 0, 1)
        dest = self.region[v, u] & ((moved >= 0) & (moved <= 191)).all(axis=-1)
        old = self.region[self.y, self.x]
        active = self.support & (old | dest) & (np.abs(flow).max(axis=-1) > 1e-5)
        coords = GRID.copy()
        # A newly exposed strip borrows background features instead of
        # extrapolating a sample outside the observed frame.
        selected = np.where(dest[..., None], moved, self.donor[self.y, self.x])
        coords[self.y[active], self.x[active]] = selected[active]
        return coords


class Renderer:
    def __init__(self, root, weights, cache):
        self.path = root / "current.f32"
        self.child = subprocess.Popen(
            [root / "render", weights, cache],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )

    def render(self, view, flow=None, out=None, crop=None):
        cmd = dict(id=view.ident, pivot=view.center.tolist())
        if flow is not None:
            view.mapping(flow).tofile(self.path)
            cmd["map"] = str(self.path)
        if out:
            cmd["out"] = str(out)
        if crop:
            cmd["crop"] = str(crop)
        self.child.stdin.write(json.dumps(cmd) + "\n")
        self.child.stdin.flush()
        reply = json.loads(self.child.stdout.readline())
        if not reply.get("ok"):
            raise RuntimeError(reply)
        return reply

    def close(self):
        self.child.stdin.close()
        if self.child.wait():
            raise RuntimeError("native renderer failed")
        self.path.unlink(missing_ok=True)


def prepare(cache, root, weights, same_clip=False):
    records = list(poses(same_clip))
    for name in ("hand", "source", "target", "coarse", "crops"):
        (root / name).mkdir(exist_ok=True)
    renderer = Renderer(root, weights, cache)
    training = []
    view = None
    try:
        for row in records:
            ident, key, angle = row["id"], row["key"], row["angle"]
            train = row["split"] == "train"
            src = root / "source" / f"{key}.png"
            zero = root / "crops" / f"{ident}_zero.png"
            pose = root / "crops" / f"{key}.png"
            if view is None or view.ident != ident:
                t = time.perf_counter()
                view = View(cache, ident, row["elbow"], row["palm"])
                ref = cache / "control" / "qwen" / f"{ident}.png"
                response = renderer.render(view, out=src, crop=zero if train else None)
                if src.read_bytes() != ref.read_bytes():
                    raise ValueError(f"direct decode mismatch {ident}")
                mask = view.distal(row["pivot"])
                mask.astype("u1").tofile(root / "hand" / f"{ident}.u8")
                print(
                    ident,
                    "hand px",
                    mask.sum(),
                    "cache+first frame ms",
                    round(1000 * (time.perf_counter() - t), 2),
                    response,
                    flush=True,
                )
            else:
                shutil.copyfile(ref, src)
            renderer.render(
                view,
                view.field(angle, row["pivot"]),
                root / "target" / f"{key}.png",
                pose if train else None,
            )
            renderer.render(view, view.field(angle), root / "coarse" / f"{key}.png")
            if train:
                training.append(dict(id=key, pose=str(pose), zero=str(zero)))
            row["center"] = view.center.tolist()
            row["guess"] = view.guess.tolist()
    finally:
        renderer.close()
    if training:
        zero = training[0]["zero"]
        training.insert(0, dict(id="identity", pose=zero, zero=zero))
    (root / "poses.json").write_text(json.dumps(records, indent=2) + "\n")
    (root / "ffn_input.json").write_text(json.dumps(training, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "root", "weights"):
        parser.add_argument(name, type=lambda s: Path(s).resolve())
    parser.add_argument("--same-clip", action="store_true")
    prepare(**vars(parser.parse_args()))
