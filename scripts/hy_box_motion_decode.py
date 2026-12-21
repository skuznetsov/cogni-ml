"""Decode and measure validated motion-transfer samples against their baseline."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import cv2
import numpy as np

import hy_box_i2v_decode as decoder
from hy_box_i2v_motion import measure


def raw_hash(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def load_baseline(root):
    source = json.loads((root / "reference.json").read_text())
    decoder.check_hash(root / "cube.png", source["image_sha256"])
    reference = decoder.read_latents(root / "reference.npy")
    if raw_hash(reference) != source["reference_sha256"]:
        raise ValueError("Wrong reference latents")
    image = cv2.imread(str(root / "cube.png"))
    if image is None:
        raise ValueError("Unreadable reference image")
    return source, reference, image


def load_case(root, folder, source):
    case = json.loads((folder / "case.json").read_text())
    seed = case["seed"]
    if type(seed) is not int or seed < 0:
        raise ValueError("Invalid seed")
    if case["arm"] not in ("left", "right") or case["expected_direction"] not in (
        "left",
        "right",
    ):
        raise ValueError("Invalid arm or direction")
    run = json.loads((root / f"seed{seed}" / "run.json").read_text())
    if (
        run["seed"] != seed
        or not run["full_segment_attention"]
        or run["source"] != source["reference_sha256"]
        or any(case[k] != run[k] for k in ("source", "noise", "history"))
    ):
        raise ValueError("Mismatched baseline inputs")
    arm = run["arms"][case["arm"]]
    baseline_sample = decoder.read_latents(
        root / f"seed{seed}" / (case["arm"] + ".npy")
    )
    if arm["noise"] != run["noise"] or raw_hash(baseline_sample) != arm["sha256"]:
        raise ValueError("Mismatched baseline arm")
    baseline_decode = json.loads(
        (root / f"seed{seed}" / case["arm"] / "motion.json").read_text()
    )
    shared_hashes = {
        key: baseline_decode["hashes"][key] for key in ("cos", "sin", "noise")
    }
    sample = decoder.read_latents(folder / "sample.npy")
    if raw_hash(sample) != case["sha256"]:
        raise ValueError("Mismatched transfer sample")
    return case, sample, shared_hashes


def decode_case(folder, case, sample, reference, image, shared, executable, scratch):
    target = folder / "decoded"
    if target.exists():
        raise FileExistsError(target)
    latent = decoder.write_f32(
        scratch, "latent", decoder.join(reference, sample).transpose(3, 0, 1, 2)[None]
    )
    output = scratch / "display.rgb"
    common = [v for key, path in shared.items() for v in ("--" + key, str(path))]
    subprocess.run(
        [str(executable), *common, "--latent", str(latent), "--output", str(output)],
        check=True,
    )
    frames = decoder.display(output)
    bgr = np.rint(frames[:, :, :, ::-1] * 255).astype(np.uint8)
    result = measure(image, bgr, (0, 0, 1, 1), case["expected_direction"])
    result["hashes"] = {
        key: decoder.sha256(path)
        for key, path in dict(shared, latent=latent, display=output).items()
    }
    result["case"] = case
    # Publish all outputs together only after measurement and rendering succeed.
    with tempfile.TemporaryDirectory(prefix=".motion-", dir=folder) as tmp:
        stage = Path(tmp) / "decoded"
        decoder.render(frames, stage, 24)
        (stage / "motion.json").write_text(json.dumps(result, allow_nan=False) + "\n")
        if target.exists():
            raise FileExistsError(target)
        stage.rename(target)
    print(folder, result["summary"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("cases", nargs="+", type=Path)
    parser.add_argument("--decoder", required=True, type=Path)
    args = parser.parse_args()
    executable = args.decoder.resolve()
    if not executable.is_file() or not shutil.which("ffmpeg"):
        parser.error("Native decoder and ffmpeg are required")
    folders = [p.resolve() for p in args.cases]
    if len(set(folders)) != len(folders):
        parser.error("Duplicate case directory")
    source, reference, image = load_baseline(args.baseline)
    cases = []
    for folder in folders:
        if (folder / "decoded").exists():
            raise FileExistsError(folder / "decoded")
        cases.append(load_case(args.baseline, folder, source))
    # Generate exactly the shared noise and rotary tables used by the baseline.
    with tempfile.TemporaryDirectory(prefix=".motion-inputs-") as tmp:
        shared = decoder.shared_inputs(Path(tmp))
        for folder, (case, sample, expected_shared) in zip(folders, cases):
            if any(
                decoder.sha256(shared[key]) != digest
                for key, digest in expected_shared.items()
            ):
                raise ValueError("Decoder inputs differ from baseline")
            with tempfile.TemporaryDirectory(prefix=".motion-decode-") as work:
                decode_case(
                    folder,
                    case,
                    sample,
                    reference,
                    image,
                    shared,
                    executable,
                    Path(work),
                )


if __name__ == "__main__":
    main()
