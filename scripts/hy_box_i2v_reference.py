"""Encode a fixed five-second T0 using the locally pinned reference-image path."""

import argparse
import importlib.util
import json
import logging
from pathlib import Path
import sys
from types import SimpleNamespace
import time
from unittest.mock import patch

import torch

import hy_nomas_scene_response as scene
from hy_box_film import GRID, digest, write_array


def source(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@torch.inference_mode()
def encode(root):
    start = time.monotonic()
    image = root / "cube.png"
    result = root / "reference.npy"
    if result.exists():
        raise FileExistsError(result)
    scene.ref._install_upstream_modules(scene.UPSTREAM)
    encoder = scene.load_encoder(torch.device("mps"))
    vae = sys.modules["hy_dcae_source"]
    with torch.device("meta"):
        model = vae.DCAEV(vae.dc_ae_v_f32t4c32_config())
    model.encoder = encoder
    wrapper = vae.AutoencoderDCAEV(model).eval()
    # The upload helper uses Loguru only to announce the clip dimensions.
    utils = source("resize", scene.UPSTREAM / "hymm/utils/image_resize.py")
    with patch.dict(
        sys.modules,
        {
            "loguru": SimpleNamespace(logger=logging.getLogger()),
            "hymm.utils.image_resize": utils,
        },
    ):
        reference = source(
            "reference", scene.UPSTREAM / "hymm/pipeline/reference_image.py"
        )

    def progress(_module, _inputs, _output):
        torch.mps.synchronize()
        print("T0 tile", time.monotonic() - start, flush=True)

    encoder.register_forward_hook(progress)
    print("DCAE-V encoder loaded", flush=True)
    z = reference.encode_reference_image(
        wrapper,
        image,
        height=GRID[1] * 32,
        width=GRID[2] * 32,
        num_frames=GRID[0] * 4,
        device="mps",
        dtype=torch.bfloat16,
    )
    sha = write_array(result, z[0].permute(1, 2, 3, 0))
    report = dict(
        image_sha256=digest(image.read_bytes()),
        reference_sha256=sha,
        seconds=time.monotonic() - start,
        torch=torch.__version__,
    )
    (root / "reference.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    encode(parser.parse_args().root)
