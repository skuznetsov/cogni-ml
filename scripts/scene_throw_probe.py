"""Fixed-source six-phase throw probe for the native image transformers."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
from PIL import Image
from scene_rank_images import read_text
from scene_throw_analysis import (
    LAYOUTS,
    BRANCHES,
    PHASES,
    analyze,
    open_array,
    write_json,
)
from scene_throw_prompts import prompts

SEED = 9017
SOURCE = "6ebcc253c2390819e89d8222cf401630da65a89b1ce7593ec242bc7e1888e81c"
ENCODINGS = {
    "qwen": "90c8307afe0f388ad56efba5d98d59e696f69d6a89b988da79e5f23c5b95bf2c",
    "ideo": "52be92767bdcf526ce6d5584c38cf606bf2096eee80ca348b20a15458470aa2d",
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def sample_image(z, sigma):
    if not 0 < sigma < 1 or not np.isfinite(z).all():
        raise ValueError("Invalid source or noise fraction")
    noise = np.random.default_rng(SEED).standard_normal(z.shape, dtype=np.float32)
    return np.float32(1 - sigma) * z + np.float32(sigma) * noise


def condition(folder, phase, model):
    c = folder / phase
    prompt = prompts()[phase]
    if (c / "prepared.txt").read_text() != prompt:
        raise ValueError("Incorrect phase")
    if model == "qwen":
        meta = read(c / "qwen_image21_conditioning.json")
        payload = sha(c / "qwen_image21_conditioning.bin")
        if meta["prompt"] != prompt or meta["payload_sha256"] != payload:
            raise ValueError("Conditioning mismatch")
        return payload
    text, _ = read_text(c / "input.safetensors")
    return hashlib.sha256(text).hexdigest()


def native(dest, model, stage, phase, specs, sigma):
    """All interventions cover every image row, irrespective of scene content."""
    work = dest / "work" / stage
    work.mkdir(exist_ok=True, parents=True)
    cond = dest / "prompts" / phase
    binary = dest.parent / (model + "-probe")
    jobs = []
    for name, intervention in specs.items():
        path = work / (name + ".sample")
        if path.is_symlink():
            path.unlink()
        path.symlink_to(dest / "shared.sample")
        row = dict(
            id=name, input=str(path), output=str(work / (name + ".clean")), sigma=sigma
        )
        if intervention:
            row.update(rows=list(range(1024)), **intervention)
        jobs.append(row)
    manifest = work / "jobs.json"
    manifest.write_text(json.dumps(jobs))
    if model == "qwen":
        link = work / "cond"
        if link.is_symlink():
            link.unlink()
        link.symlink_to(cond, target_is_directory=True)
        cmd = [binary, "run", manifest, work]
    else:
        text, tokens = read_text(cond / "input.safetensors")
        (work / "text.f32").write_bytes(text)
        cmd = [
            binary,
            "forward-noise-fraction",
            os.environ["NF4"],
            work / "text.f32",
            str(tokens),
            str(sigma),
            manifest,
        ]
    print("forward", model, stage, list(specs), flush=True)
    subprocess.run(cmd, check=True)
    _, n, _, d = LAYOUTS[model]
    target = dest / ("patch" if stage == "swap" else "trace")
    for job in jobs:
        path = Path(job["output"])
        if not np.isfinite(open_array(path, (n, d))).all():
            raise ValueError("Nonfinite prediction")
        path.replace(target / path.name)


def trace(dest, model, previous, sigma):
    folder = dest / "trace"
    folder.mkdir(exist_ok=True, parents=True)
    photo = previous / "frames/skip25.png"
    encoded = previous / model / "encode/skip25.f32"
    if sha(photo) != SOURCE or sha(encoded) != ENCODINGS[model]:
        raise ValueError("Wrong source photo or packed VAE encoding")
    layers, n, dim, d = LAYOUTS[model]
    x = sample_image(open_array(encoded, (n, d)), sigma)
    manifest = dict(
        seed=SEED,
        sigma=sigma,
        source=SOURCE,
        encoding=sha(encoded),
        model=model,
        binary=sha(dest.parent / (model + "-probe")),
        sample=hashlib.sha256(x).hexdigest(),
        conditioning={p: condition(dest / "prompts", p, model) for p in PHASES},
    )
    if len(set(manifest["conditioning"].values())) != len(PHASES):
        raise ValueError("Duplicate phase conditioning")
    design = dest / "design.json"
    if design.exists() and read(design) != manifest:
        raise ValueError("Changed run inputs; use another destination")
    write_json(design, manifest)
    x.tofile(dest / "shared.sample")
    shutil.copyfile(encoded, dest / "roundtrip.clean")
    shutil.copyfile(photo, dest / "source.png")
    for phase in PHASES:
        path = folder / (phase + ".trace")
        clean = path.with_suffix(".clean")
        stamp = path.with_suffix(".json")
        if stamp.exists() and path.exists() and clean.exists():
            info = read(stamp)
            if info["trace"] == sha(path) and info["clean"] == sha(clean):
                continue
        start = time.monotonic()
        specs = {"untapped": {}} if phase == "held" else {}
        specs[phase] = dict(trace=str(path), branches_only=True)
        native(dest, model, phase, phase, specs, sigma)
        open_array(path, (layers, 2, n, dim))
        write_json(
            stamp,
            dict(seconds=time.monotonic() - start, trace=sha(path), clean=sha(clean)),
        )
    if model == "ideo" and sha(folder / "untapped.clean") != sha(folder / "held.clean"):
        raise ValueError("Tracing changed baseline")


def random_stream(held, apex, path, seed=20261226):
    """Flip each delta coordinate with a fair coin, preserving each row norm."""
    rng = np.random.default_rng(seed)
    worst = 0.0
    if held.shape != apex.shape or held.ndim != 2:
        raise ValueError("Invalid donor layout")
    with path.open("wb") as output:
        for start in range(0, len(held), 128):
            sl = slice(start, start + 128)
            original = held[sl].astype(np.float64)
            delta = apex[sl] - original
            signs = rng.integers(0, 2, size=delta.shape, dtype=np.int8) * 2 - 1
            control = (original + signs * delta).astype("<f4")
            if not np.isfinite(control).all():
                raise ValueError("Invalid control")
            norm = np.linalg.norm(delta, axis=1)
            after = np.linalg.norm(control - original, axis=1)
            err = np.abs(after - norm) / np.maximum(norm, 1e-20)
            worst = max(worst, float(err.max()))
            control.tofile(output)
    return worst


def check_donors(dest):
    folder = dest / "trace"
    for p in PHASES:
        stamp = read(folder / (p + ".json"))
        if any(
            sha(folder / (p + "." + ext)) != stamp[ext] for ext in ("clean", "trace")
        ):
            raise ValueError("Changed donor")


def prepare_swaps(dest, model):
    folder, patch = dest / "trace", dest / "patch"
    check_donors(dest)
    profile = analyze(dest, model)
    spatial(dest, model)
    sites = read(dest / "sites.json")
    print("sites", sites, flush=True)
    layers, n, dim, _ = LAYOUTS[model]
    shape = (layers * 2 * n, dim)
    randomized = patch / "signed.trace"
    worst = random_stream(
        open_array(folder / "held.trace", shape),
        open_array(folder / "apex.trace", shape),
        randomized,
    )
    if (
        max(
            [worst]
            + [v["row_relative_error_max"] for v in profile["patch_controls"].values()]
        )
        > 1e-4
    ):
        raise ValueError("Excessive control norm mismatch")
    write_json(
        dest / "stream.json",
        {
            "max_row_relative_error": worst,
            "sha256": sha(randomized),
            "sites": sites,
            "controls": {p.name: sha(p) for p in control_paths(patch)},
        },
    )


def response_map(src, donor):
    """Per-token length, linearly quantized for display only, with the raw peak."""
    if src.shape != donor.shape or src.ndim != 2 or src.shape[0] != 1024:
        raise ValueError("Expected all 1024 tokens")
    delta = np.subtract(donor, src, dtype=np.float32)
    values = np.sqrt(np.einsum("ij,ij->i", delta, delta, dtype=np.float64))
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite spatial response")
    peak = float(values.max())
    return dict(
        peak=peak,
        mean=float(values.mean()),
        token=int(values.argmax()) if peak else None,
        level=np.rint(values * (255 / peak if peak else 0)).astype("u1").tolist(),
    )


def spatial(dest, model):
    layers, n, dim, channels = LAYOUTS[model]
    folder = dest / "trace"

    def arrays(phase):
        return (
            open_array(folder / (phase + ".trace"), (layers, 2, n, dim)),
            open_array(folder / (phase + ".clean"), (n, channels)),
        )

    base, clean = arrays("held")
    result = {}
    for phase in PHASES[1:]:
        trace_z, z = arrays(phase)
        result[phase] = {"clean": response_map(clean, z)}
        for i, branch in enumerate(BRANCHES):
            result[phase][branch] = [
                response_map(base[layer, i], trace_z[layer, i])
                for layer in range(layers)
            ]
    path = dest / "spatial.json"
    path.write_text(json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n")


def other_donors(dest, model):
    layers, n, dim, _ = LAYOUTS[model]
    sites = read(dest / "sites.json")
    for phase in PHASES[1:]:
        donor = open_array(dest / "trace" / (phase + ".trace"), (layers, 2, n, dim))
        for b, branch in enumerate(BRANCHES):
            donor[sites[branch], b].tofile(dest / "patch" / f"{branch}-{phase}.f32")


def control_paths(patch):
    return [patch / f"{b}-{t}.f32" for b in BRANCHES for t in ("self", "random")]


def check_swap_inputs(dest, model):
    design = read(dest / "design.json")
    if (
        design["model"] != model
        or design["binary"] != sha(dest.parent / (model + "-probe"))
        or design["conditioning"]["held"] != condition(dest / "prompts", "held", model)
    ):
        raise ValueError("Changed recipient model or conditioning")
    check_donors(dest)
    patch = dest / "patch"
    receipt = read(dest / "stream.json")
    if (
        receipt["sha256"] != sha(patch / "signed.trace")
        or receipt["sites"] != read(dest / "sites.json")
        or receipt["controls"] != {p.name: sha(p) for p in control_paths(patch)}
    ):
        raise ValueError("Changed intervention or control")


def swap(dest, model, sigma):
    check_swap_inputs(dest, model)
    folder, patch = dest / "trace", dest / "patch"
    sites = read(dest / "sites.json")
    other_donors(dest, model)
    # The cold Qwen prefix and cached suffix are different compute paths.
    # All donors, shams and recipients must use the same warmed path.
    specs = {"cold": {}, "replay": {}} if model == "qwen" else {"replay": {}}
    for branch in BRANCHES:
        for control in ("self", "random", *PHASES[1:]):
            name = f"{branch}-{control}"
            specs[name] = dict(
                layer=sites[branch], branch=branch, patch=str(patch / (name + ".f32"))
            )
    for phase in PHASES:
        specs["stream-" + phase] = dict(branch_stream=str(folder / (phase + ".trace")))
    specs["stream-random"] = dict(branch_stream=str(patch / "signed.trace"))
    native(dest, model, "swap", "held", specs, sigma)
    for sham in ("replay", "attn-self", "ffn-self", "stream-held"):
        if sha(patch / (sham + ".clean")) != sha(folder / "held.clean"):
            raise ValueError(f"Failed self-replacement: {sham}")
    if model == "qwen" and sha(patch / "cold.clean") != sha(folder / "untapped.clean"):
        raise ValueError("Unstable cold prefix")


def decode(dest, model):
    files = [dest / "roundtrip.clean"]
    files += [dest / "trace" / (p + ".clean") for p in PHASES]
    files += sorted((dest / "patch").glob("*.clean"))
    weights = os.environ["QWEN_IMAGE21_MODEL_DIR" if model == "qwen" else "IDEO"]
    subprocess.run(
        [dest.parent / "decode", model, weights, dest / "decoded", *files], check=True
    )


def relative_metrics(x, base, target):
    d = target.astype(np.float64) - base
    change = x.astype(np.float64) - base
    den = np.sum(d * d)
    if not den or not np.isfinite(den) or not np.isfinite(change).all():
        raise ValueError("Undefined direction")
    return dict(
        projection=float(np.sum(d * change) / den),
        latent_rms=float(np.sqrt(np.mean(change**2))),
        relative_error=float(np.sqrt(np.sum((change - d) ** 2) / den)),
        identical=x.tobytes() == base.tobytes(),
    )


def path_rank(dist):
    """Count paths at most as long as the scripted order, including reversals."""
    from itertools import permutations

    d = np.asarray(dist, np.float64)
    if d.shape != (6, 6) or not np.isfinite(d).all():
        raise ValueError("Expected six phases")
    orders = np.array(list(permutations(range(6))))
    lengths = d[orders[:, :-1], orders[:, 1:]].sum(axis=1)
    return dict(
        at_most=int((lengths <= lengths[0] + 1e-10 * lengths.mean()).sum()),
        shortest=orders[lengths.argmin()].tolist(),
        scripted=float(lengths[0]),
        average=float(lengths.mean()),
    )


def text_controls(dest, model):
    fields = []
    for phase in PHASES:
        c = dest / "prompts" / phase
        if model == "qwen":
            meta = read(c / "qwen_image21_conditioning.json")["tensors"]

            def tensor(name, dtype):
                t = meta[name]
                return np.fromfile(
                    c / "qwen_image21_conditioning.bin",
                    dtype,
                    count=int(np.prod(t["shape"])),
                    offset=t["offset_bytes"],
                ).reshape(t["shape"])

            z = tensor("encoder_hidden_states", "<f4")[
                tensor("encoder_hidden_states_mask", "u1").astype(bool)
            ]
        else:
            data, n = read_text(c / "input.safetensors")
            z = np.frombuffer(data, "<f4").reshape(n, -1)
        fields.append(z)

    def rank(x):
        v = np.stack(x).astype(np.float64)
        return path_rank(np.linalg.norm(v[:, None] - v[None, :], axis=-1))

    return dict(
        mean_text=rank([z.mean(axis=0) for z in fields]),
        length=rank([[len(z)] for z in fields]),
        rows=[len(z) for z in fields],
    )


def pixels(path):
    with Image.open(path) as image:
        if image.size != (512, 512):
            raise ValueError("Unexpected image size")
        return np.asarray(image.convert("RGB"), dtype=np.float32)


def report(dest):
    design = read(dest / "design.json")
    if (
        sha(dest / "source.png") != design["source"]
        or sha(dest / "roundtrip.clean") != design["encoding"]
        or design["conditioning"]
        != {p: condition(dest / "prompts", p, design["model"]) for p in PHASES}
    ):
        raise ValueError("Changed source, encoding or conditioning")
    for p in PHASES:
        if read(dest / "trace" / (p + ".json"))["clean"] != sha(
            dest / "trace" / (p + ".clean")
        ):
            raise ValueError("Changed donor prediction")
    profile = read(dest / "profile.json")
    order = text_controls(dest, design["model"])

    def ranks(site):
        result = path_rank(site["phase_distance"])
        for part in ("broadcast", "residual"):
            result[part + "_at_most"] = path_rank(site[part + "_distance"])["at_most"]
        return result

    order["clean"] = ranks(profile["clean_latent"])
    for b in BRANCHES:
        branch = profile["branches"][b]
        order[b] = [ranks(s) for s in branch["sites"]]
    write_json(dest / "order.json", order)
    paths = [dest / "roundtrip.clean"] + [
        dest / "trace" / (p + ".clean") for p in PHASES
    ]
    paths += sorted((dest / "patch").glob("*.clean"))
    z = {p.stem: np.fromfile(p, dtype="<f4") for p in paths}
    png = dest / "decoded"
    base = pixels(png / "held.png")
    metrics = {}
    for name, value in z.items():
        image = png / (name + ".png")
        rgb = pixels(image)
        diff = np.abs(rgb - base)
        hit = name.split("-")[-1]
        entry = relative_metrics(value, z["held"], z["apex"])
        if hit in PHASES and hit != "held":
            entry["own_donor_projection"] = relative_metrics(value, z["held"], z[hit])[
                "projection"
            ]
            entry["donor_identical"] = value.tobytes() == z[hit].tobytes()
            entry["donor_png_identical"] = sha(image) == sha(png / (hit + ".png"))
        entry.update(
            mae=float(diff.mean()),
            background_mae=float(diff[:150].mean()),
            max_rgb=int(diff.max()),
            peak_rgb_cell=int(
                diff.reshape(32, 16, 32, 16, 3).mean(axis=(1, 3, 4)).argmax()
            )
            if diff.max()
            else None,
            fraction_changed=float((diff.max(axis=2) > 0).mean()),
            png_identical=sha(image) == sha(png / "held.png"),
            png=sha(image),
            latent=hashlib.sha256(value).hexdigest(),
        )
        metrics[name] = entry
    for name in ("replay", "stream-held", "attn-self", "ffn-self"):
        if not metrics[name]["identical"] or not metrics[name]["png_identical"]:
            raise ValueError(f"Replay diverged: {name}")
    for phase in PHASES[1:]:
        entry = metrics["stream-" + phase]
        if not (entry["donor_identical"] and entry["donor_png_identical"]):
            raise ValueError(f"Whole-stream replay diverged from donor: {phase}")
    write_json(dest / "metrics.json", metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("model", choices=LAYOUTS)
    parser.add_argument("--sigma", type=float, default=0.35)
    stages = ("trace", "prepare", "swap", "decode", "report")
    parser.add_argument("--stage", choices=(*stages, "all"), default="all")
    args = parser.parse_args()
    dest = args.root.resolve() / args.model
    start = time.monotonic()
    for step in stages:
        if args.stage not in ("all", step):
            continue
        print(step, args.model, flush=True)
        if step == "trace":
            trace(dest, args.model, args.previous.resolve(), args.sigma)
        else:
            design = read(dest / "design.json")
            if (
                design["sigma"] != args.sigma
                or sha(dest / "shared.sample") != design["sample"]
            ):
                raise ValueError("Mismatched sample")
            if step == "prepare":
                prepare_swaps(dest, args.model)
            elif step == "swap":
                swap(dest, args.model, args.sigma)
            elif step == "decode":
                decode(dest, args.model)
            else:
                report(dest)
        print("elapsed", time.monotonic() - start, flush=True)


if __name__ == "__main__":
    main()
