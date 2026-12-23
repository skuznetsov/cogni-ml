"""Freeze field readouts and spatial edits before any target is scored."""

import argparse
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image

import scene_print_field as spatial
import scene_print_packed as packed
from scene_fabric_probe import field
from scene_pivot_trace import digest, read, save
from scene_print_probe import TRAIN, TEST, mask, silhouette, weights

MODES = ("larger", "denser", "midpoint", "sparser")


def features(folder, name):
    return np.memmap(
        folder / "features" / (name + ".f32"),
        mode="r",
        dtype="<f4",
        shape=(512, 512, 144 if folder.name == "qwen" else 128),
    )


def calibration(root, folder):
    samples = {}
    for name in TRAIN:
        samples[name] = (
            field(folder / "latent" / (name + ".clean")),
            features(folder, name),
            silhouette(root, name),
            mask(root / "masks" / (name + ".png")),
        )
    p = packed.fit((z, d, i) for z, _, d, i in samples.values())
    f = spatial.readout((a, d, i) for _, a, d, i in samples.values())

    def pairs(index):
        for layout in ("l0", "l1"):
            source = samples[layout + "-source"]
            for edit in ("larger", "denser"):
                target = samples[layout + "-" + edit]
                change = target[3].astype(np.float32) - source[3]
                yield source[index], target[index], change, source[2]

    return p, f, spatial.latent_writer(pairs(0)), spatial.feature_writer(pairs(1))


def emit(root, kind):
    folder = root / kind
    stamps = read(folder / "features.json")
    latent = read(folder / "encode/hashes.json")
    design = read(root / "design.json")
    for name in TRAIN + TEST:
        if (
            digest(folder / "features" / (name + ".f32")) != stamps[name]["features"]
            or digest(folder / "latent" / (name + ".clean")) != latent[name]
        ):
            raise ValueError("Stale VAE inputs")
        for stem in [name.split("-")[0]] + ([name] if name in TRAIN else []):
            if digest(root / "masks" / (stem + ".png")) != design["masks"][stem]:
                raise ValueError("Stale geometry")
    model, readout, zw, fw = calibration(root, folder)
    out = folder / "edits"
    out.mkdir()
    np.savez_compressed(out / "maps.npz", **model, w=readout[0], b=readout[1], zw=zw, fw=fw)
    logs = {}
    for name in TEST:
        dress = silhouette(root, name)
        z = field(folder / "latent" / (name + ".clean"))
        f = features(folder, name)
        balanced = packed.predict(model, z, dress)
        # Restore the empirical foreground prior before comparing coverage.
        prior = model["prior"]
        raw = balanced * prior / (balanced * prior + (1 - balanced) * (1 - prior))
        score = spatial.detect(f, dress, readout)
        dots, links, changes = spatial.edits(score, dress)
        if not links or not all(np.isfinite(x).all() for x in changes.values()):
            raise ValueError("Unusable spatial field")
        print(kind, name, len(dots), len(links), flush=True)
        np.savez_compressed(
            out / (name + ".npz"),
            packed=raw,
            feature=score,
            dots=dots,
            links=np.array(links),
            **changes
        )
        for key, data in (("packed", raw), ("field", score)):
            Image.fromarray(np.rint(255 * data).astype(np.uint8)).save(
                out / (name + "-" + key + ".png")
            )
        if name == "original":
            f.tofile(out / "self.f32")
        for mode, change in changes.items():
            key = name + "-" + mode
            updated, active = spatial.write_features(f, dress, change, fw)
            path = out / (key + ".f32")
            updated.tofile(path)
            logs[key] = dict(features=digest(path), active=int(active.sum()))
            del updated
            if mode in ("larger", "denser"):
                target = spatial.write_latent(z, dress, change, zw)
                path = out / (key + "-packed.clean")
                target.tofile(path)
                logs[key]["packed"] = digest(path)
    save(out / "hashes.json", logs)


def decode(root, kind):
    folder = root / kind
    out = folder / "edits"
    blobs = read(out / "hashes.json")
    files = [out / "self.f32"]
    if digest(files[0]) != read(folder / "features.json")["original"]["features"]:
        raise ValueError("Stale self control")
    packed_files = []
    for key, stamp in blobs.items():
        for fieldname, ext, dest in [
            ("features", ".f32", files),
            ("packed", "-packed.clean", packed_files),
        ]:
            if fieldname in stamp:
                path = out / (key + ext)
                if digest(path) != stamp[fieldname]:
                    raise ValueError("Edited data changed")
                dest.append(path)
    decoded = folder / "decoded"
    subprocess.run([root / "features", kind, weights(kind), "project", decoded, *files], check=True)
    if digest(decoded / "self.png") != digest(folder / "baseline/original.png"):
        raise ValueError("Stored activation replay changed the image")
    subprocess.run([root / "decode-probe", kind, weights(kind), decoded, *packed_files], check=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("emit", "decode"))
    cli.add_argument("root", type=Path)
    cli.add_argument("kind", choices=("qwen", "ideo"))
    args = cli.parse_args()
    (emit if args.stage == "emit" else decode)(args.root.resolve(), args.kind)
