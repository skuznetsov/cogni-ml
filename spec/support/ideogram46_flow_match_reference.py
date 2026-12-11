#!/usr/bin/env python3
"""Emit scheduler and Euler witnesses from pinned Ideogram 4.6 upstream code."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import subprocess
import sys
import types
from pathlib import Path

import torch


UPSTREAM_REVISION = "8d4685de27e2ba222dee8c757842c923f4cbb67d"
RESOLUTIONS = ((512, 512), (1024, 1024), (1024, 1536))
WITNESS_STEPS = (0, 5, 11)
WITNESS_SAMPLE = (0.25, -0.5, 1.25)
WITNESS_VELOCITY = (-1.5, 0.375, 0.125)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_upstream_modules(source_root: Path):
    # Avoid ideogram4.__init__: it imports the full inference stack. The pinned
    # scheduler and preset modules are self-contained apart from Torch.
    package = types.ModuleType("ideogram4")
    package.__path__ = [str(source_root / "ideogram4")]
    sys.modules["ideogram4"] = package
    scheduler = importlib.import_module("ideogram4.scheduler")
    presets = importlib.import_module("ideogram4.sampler_configs")
    return scheduler, presets


def build_case(height: int, width: int, preset, scheduler_module) -> dict:
    schedule = scheduler_module.get_schedule_for_resolution(
        (height, width),
        known_mean=preset.mu,
        std=preset.std,
        alpha=preset.alpha,
    )
    intervals = scheduler_module.make_step_intervals(preset.num_steps)

    timesteps = []
    deltas = []
    bfloat16_timestep_bits = []
    euler_witnesses = []
    for pipeline_index in range(preset.num_steps - 1, -1, -1):
        timestep = float(schedule(intervals[pipeline_index + 1].unsqueeze(0)).item())
        previous_timestep = float(schedule(intervals[pipeline_index].unsqueeze(0)).item())
        delta = previous_timestep - timestep
        timesteps.append(timestep)
        deltas.append(delta)
        bf16 = torch.tensor(timestep, dtype=torch.float32).to(torch.bfloat16)
        bfloat16_timestep_bits.append(int(bf16.view(torch.uint16).item()))

        if len(timesteps) - 1 in WITNESS_STEPS:
            sample = torch.tensor(WITNESS_SAMPLE, dtype=torch.float32)
            velocity = torch.tensor(WITNESS_VELOCITY, dtype=torch.float32)
            updated = sample + velocity * delta
            euler_witnesses.append(
                {
                    "step_index": len(timesteps) - 1,
                    "sample": WITNESS_SAMPLE,
                    "velocity": WITNESS_VELOCITY,
                    "updated_sample": [float(value) for value in updated.tolist()],
                }
            )

    return {
        "height": height,
        "width": width,
        "mean": schedule.mean,
        "num_steps": preset.num_steps,
        "timesteps": timesteps,
        "step_deltas": deltas,
        "bfloat16_timestep_bits": bfloat16_timestep_bits,
        "euler_witnesses": euler_witnesses,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--upstream",
        type=Path,
        default=Path("/opt/mldata_ssd/runtimes/ideogram46/upstream"),
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    upstream = args.upstream.resolve()
    revision = subprocess.run(
        ["git", "-C", str(upstream), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if revision != UPSTREAM_REVISION:
        parser.error(f"expected upstream {UPSTREAM_REVISION}, found {revision}")

    source_root = upstream / "src"
    scheduler_module, presets_module = load_upstream_modules(source_root)
    preset = presets_module.PRESETS_4_6["V4_6_TURBO_12"]
    scheduler_path = source_root / "ideogram4" / "scheduler.py"
    preset_path = source_root / "ideogram4" / "sampler_configs.py"
    pipeline_path = source_root / "ideogram4" / "pipeline_ideogram4_6.py"

    result = {
        "provenance": {
            "upstream_revision": revision,
            "scheduler_source_sha256": sha256(scheduler_path),
            "sampler_config_source_sha256": sha256(preset_path),
            "pipeline_source_sha256": sha256(pipeline_path),
            "torch_version": torch.__version__,
            "preset": "V4_6_TURBO_12",
            "generation_path": (
                "LogitNormalSchedule(get_schedule_for_resolution), "
                "torch.linspace Float32 intervals, reverse-index Euler update"
            ),
        },
        "parameters": {
            "num_steps": preset.num_steps,
            "mu": preset.mu,
            "std": preset.std,
            "alpha": preset.alpha,
            "known_resolution": [512, 512],
        },
        "schedules": [
            build_case(height, width, preset, scheduler_module)
            for height, width in RESOLUTIONS
        ],
    }

    encoded = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(encoded)
    else:
        sys.stdout.write(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
