#!/usr/bin/env python3
"""Prepare the grip-caption ablation and verify its fixed inputs before viewing."""

import argparse
from pathlib import Path

import numpy as np

from scene_throw_hy import (
    SHAPE,
    SKIP_ACTION,
    SKIP_SEEDS,
    check_input,
    file_sha,
    prepare,
    read_json,
    sha,
    write_json,
)
from scene_throw_prompts import PHASES, prompts


def without_hold():
    phases = prompts()
    sentence = PHASES["held"] + " "
    if phases["held"].count(sentence) != 1:
        raise ValueError("Expected one grip sentence in the original reference")
    phases["held"] = phases["held"].replace(sentence, "")
    return phases


def check_captions(path, seed, expected):
    record = check_input(path)
    if (
        record["seed"] != seed
        or read_json(path / "phase-prompts.json") != expected
        or read_json(path / "prompts.json")
        != {"reference": expected["held"], "action": SKIP_ACTION}
    ):
        raise ValueError(f"{path}: wrong seed or captions")
    return record["source_sha256"]


def prepare_pair(baseline, root):
    """Use the control's local copy of the photo, even if the master moved."""
    photos = {check_captions(baseline / str(s), s, prompts()) for s in SKIP_SEEDS}
    if len(photos) != 1:
        raise ValueError("Inconsistent control photos")
    root.mkdir()
    phases = root / "without-hold.json"
    write_json(phases, without_hold())
    for seed in SKIP_SEEDS:
        prepare(
            root / str(seed),
            baseline / str(seed) / "source.png",
            phases,
            skip_seed=seed,
        )


def controls(path, seed, phases):
    """Validate the sample-to-decoder handoff and return the invariant fields."""
    photo = check_captions(path, seed, phases)
    text = {}
    for key, caption in read_json(path / "prompts.json").items():
        meta = read_json(path / f"{key}.text.json")
        if meta["array_sha256"] != file_sha(path / f"{key}.text.npy") or meta[
            "prompt_sha256"
        ] != sha(caption.encode()):
            raise ValueError(f"{path}: stale {key} embedding")
        text[key] = meta
    ref_text = text["reference"]
    # Only the reference caption and its tokenization may change.
    for key in (
        "array_sha256",
        "attention_mask",
        "prompt_sha256",
        "shape",
        "token_ids",
    ):
        ref_text.pop(key, None)

    run = read_json(path / "run.json")
    decoder = read_json(path / "decode.json")
    inputs = decoder["inputs_sha256"]
    ref, sample = (
        np.load(path / f"{name}.npy", allow_pickle=False)
        for name in ("reference", "sample")
    )
    if (
        run["seed"] != seed
        or len(run["steps"]) != 8
        or ref.shape != SHAPE
        or sample.shape != SHAPE
        or sha(ref.tobytes()) != run["reference_sha256"]
        or sha(sample.tobytes()) != run["sample_sha256"]
        or run["steps"][-1]["sha256"] != run["sample_sha256"]
    ):
        raise ValueError(f"{path}: inconsistent sample")
    latent = np.concatenate((ref[-5:], sample)).transpose(3, 0, 1, 2)
    if sha(latent.astype("<f4", copy=False).tobytes()) != inputs["latent"]:
        raise ValueError(f"{path}: stale decoder input")
    return (
        photo,
        text,
        decoder["decoder_sha256"],
        *(inputs[k] for k in ("noise", "cos", "sin")),
        *(
            run[k]
            for k in (
                "reference_sha256",
                "history_sha256",
                "noise_sha256",
                "sigmas",
                "cache_sigma",
                "torch",
            )
        ),
    )


def check_pair(baseline, root):
    """Check the three pairs, returning the only deleted sentence for display."""
    shared = None
    for seed in SKIP_SEEDS:
        a, b = baseline / str(seed), root / str(seed)
        if controls(a, seed, prompts()) != controls(b, seed, without_hold()):
            raise ValueError(f"{seed}: matched inputs differ")
        old, new = (file_sha(folder / "reference.text.npy") for folder in (a, b))
        if old == new:
            raise ValueError(f"{seed}: reference embedding unchanged")
        common = (old, new, file_sha(b / "action.text.npy"), file_sha(b / "source.png"))
        if shared is not None and common != shared:
            raise ValueError(f"{seed}: conditioning differs across seeds")
        shared = common
    return PHASES["held"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("prepare", "check"))
    cli.add_argument("baseline", type=Path)
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    (prepare_pair if args.stage == "prepare" else check_pair)(args.baseline, args.root)
