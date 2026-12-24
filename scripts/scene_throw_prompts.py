"""Coordinate-free phase descriptions for the native throw intervention."""

import argparse
import json
import subprocess
from pathlib import Path

PHASES = {
    "held": "The stone is still held firmly in his throwing hand before the throw.",
    "release": "The stone has just separated from his fingertips at the instant of release.",
    "rising": "The stone is flying freely through the air, still rising after release.",
    "apex": "The stone is in free flight at the highest point of its arc.",
    "falling": "The stone is in free flight, descending toward the water after the peak.",
    "impact": "The stone is hitting the lake surface, producing a small splash.",
}
COMMON = (
    "A documentary photograph of a shirtless man wearing sunglasses standing waist-deep "
    "in a wooded lake, throwing a single small dark stone. "
)
END = " The stone is clearly visible. Natural light, forest in the background, fixed camera."


def prompts():
    return {key: COMMON + clause + END for key, clause in PHASES.items()}


def prepare(out, binaries, qwen, ideo):
    out.mkdir(exist_ok=True, parents=True)
    text = prompts()
    manifest = out / "prompts.json"
    if manifest.exists() and json.loads(manifest.read_text()) != text:
        raise ValueError("Phase descriptions changed")
    manifest.write_text(json.dumps(text, indent=2) + "\n")
    for kind, model, binary in [
        ("qwen", qwen, "qwen_image21_prepare_native_conditioning"),
        ("ideo", ideo, "ideogram46-prepare-native-input"),
    ]:
        for phase, prompt in text.items():
            dest = out / kind / "prompts" / phase
            dest.parent.mkdir(exist_ok=True, parents=True)
            if (dest / "prepared.txt").exists():
                if (dest / "prepared.txt").read_text() != prompt:
                    raise ValueError("Stale prompt")
                continue
            print(kind, phase, flush=True)
            subprocess.run(
                [binaries / binary, model, dest, "512", "512", "9017", prompt],
                check=True,
            )
            (dest / "prepared.txt").write_text(prompt)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "binaries", "qwen", "ideo"):
        cli.add_argument(arg, type=Path)
    prepare(**vars(cli.parse_args()))
