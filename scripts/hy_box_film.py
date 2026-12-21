"""Paired, first-segment HyNomas T2V probe. No pose, history or masked latents.

Trace the image residual before and after each sublayer. A third path takes
the right image stream after block 31 on step one and uses the left text
stream there and throughout the remaining trajectory.
"""

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time
from types import ModuleType

import numpy as np
import torch
from torch.nn import functional as F
from safetensors import safe_open

import hy_nomas_scene_response as scene

GRID = (30, 9, 16)
SHAPE = (*GRID, 32)
ARMS = ("left", "right", "splice")
CUT = 31
SWEEP = (-1, 0, 11, 21, CUT, 41, 50, 53)
DEVICE = "mps"
DTYPE = torch.bfloat16


def schedule():
    u = np.linspace(1, 0, 5, dtype=np.float32)
    return 5 * u / (1 + 4 * u)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def read_text(root):
    prompts = json.loads((root / "prompts.json").read_text())
    ids, rows = [], []
    if (
        prompts["left"].replace("to the left across", "to the right across")
        != prompts["right"]
    ):
        raise ValueError("Unmatched captions")
    for arm in ARMS[:2]:
        path = root / f"{arm}.text.npy"
        meta = json.loads(path.with_suffix(".json").read_text())
        if (
            meta["array_sha256"] != digest(path.read_bytes())
            or meta["prompt_sha256"] != digest(prompts[arm].encode())
            or meta["state"] != 26
            or meta["crop_start"] != 108
            or meta["final_norm"]
        ):
            raise ValueError("Conditioning provenance mismatch")
        arr = np.load(path, allow_pickle=False)
        size = len(arr)
        if (
            arr.shape != (size, 3584)
            or arr.dtype != np.float32
            or not 1 <= size <= 1280
            or not np.isfinite(arr).all()
            or meta["attention_mask"] != [1] * (108 + size) + [0] * (1280 - size)
            or len(meta["token_ids"]) != 1388
        ):
            raise ValueError("Bad Qwen state or mask")
        ids.append(meta["token_ids"])
        rows.append(arr)
    changed = np.flatnonzero(np.asarray(ids[0]) != ids[1]) - 108
    if (
        len(changed) != 1
        or rows[0].shape != rows[1].shape
        or not 0 <= changed[0] < len(rows[0])
        or not np.array_equal(rows[0][: changed[0]], rows[1][: changed[0]])
        or np.array_equal(rows[0][changed[0]], rows[1][changed[0]])
    ):
        raise ValueError("Expected exactly one changed token with a causal Qwen prefix")
    return np.stack(rows), int(changed[0])


def text_sdpa(q, k, v, *, attn_mask):
    return (
        F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            attn_mask=attn_mask[:, None, None, :],
        )
        .transpose(1, 2)
        .flatten(2)
    )


def module_weights(module, prefix):
    with safe_open(str(scene.DIT), framework="pt") as f:
        state = {
            k[len(prefix) :]: f.get_tensor(k).to(device=DEVICE, dtype=DTYPE)
            for k in f.keys()
            if k.startswith(prefix)
        }
    module.load_state_dict(state, strict=True, assign=True)
    return module.eval()


def prelude():
    helpers = scene.ref._install_upstream_modules(scene.UPSTREAM)
    scene.ref._namespace(
        "hymm.models.text_encoder", scene.UPSTREAM / "hymm/models/text_encoder"
    )
    name = "hymm.models.dit.modules.attention"
    stub = ModuleType(name)
    stub.attention = text_sdpa
    sys.modules[name] = stub
    text = importlib.import_module("hymm.models.text_encoder.token_refiner")
    embed = importlib.import_module("hymm.models.dit.modules.embed_layers")
    mlp = importlib.import_module("hymm.models.dit.modules.mlp_layers")
    with torch.device("meta"):
        refiner = text.SingleTokenRefinerPerBlock(3584, 2048, 16, depth=2)
        time_in = embed.TimestepEmbedder(2048, torch.nn.SiLU)
        head = mlp.FinalLayerPerBlock(2048, (1, 1, 1), 32, torch.nn.SiLU)
        patch = embed.PatchEmbed((1, 1, 1), 32, 2048)
    rope = helpers[-1].get_nd_rotary_pos_embed(
        [16, 56, 56], GRID, theta=256, use_real=True, device=DEVICE
    )
    return (
        helpers,
        rope,
        module_weights(refiner, "txt_in."),
        module_weights(time_in, "time_in."),
        module_weights(patch, "img_in."),
        module_weights(head, "final_layer."),
    )


def splice(image, text, donor=1):
    """Keep reference arms unchanged. Only the hybrid receives crossed states."""
    return torch.cat([image, image[donor, None]]), torch.cat(
        [text, text[1 - donor, None]]
    )


def interventions(sweep):
    # At -1 the two visual inputs are identical. The branch is a null control.
    arms = {CUT: [("splice", 1)]}
    if sweep:
        for cut in SWEEP:
            if cut != CUT:
                arms[cut] = [("null" if cut < 0 else f"cut{cut:02d}", 1)]
        arms[CUT].append(("reverse", 0))
    return arms


def check_controls(arms, x, step):
    if "null" in arms:
        if not torch.equal(x[arms.index("null")], x[0]):
            raise ValueError("Pre-block null did not reproduce left")
        if step == 1 and not torch.equal(x[arms.index("cut53")], x[1]):
            raise ValueError("Terminal cut did not reproduce right on step one")


def observe(before, middle, after, head, vector):
    # Readouts use the trained final head on intermediate activations. Only
    # the last readout of each step is a calibrated denoiser prediction.
    maps, lenses = [], []
    old = before[1].float() - before[0].float()
    for boundary in (middle, after):
        delta = boundary[1].float() - boundary[0].float()
        maps.append(
            torch.stack([delta.square().mean(-1), (delta - old).square().mean(-1)])
        )
        readout = head(boundary[:2], vector[:2]).float()
        lenses.append(readout[1] - readout[0])
        old = delta
    return torch.stack(maps), torch.stack(lenses)


def run_block(block, image, text, vector, rope, tap=True):
    # Keep microbatch geometry constant even when a third stream is spliced.
    middle = []
    handle = (
        block.img_norm2.register_forward_pre_hook(
            lambda _m, args: middle.append(args[0])
        )
        if tap
        else None
    )
    try:
        parts = [
            block(i, t, v, v, freqs_cis=rope, text_mask=None)
            for i, t, v in zip(
                image.split(1), text.split(1), vector.split(1), strict=True
            )
        ]
    finally:
        if handle:
            handle.remove()
    out, txt = (torch.cat(xs) for xs in zip(*parts, strict=True))
    if tap and len(middle) != len(parts):
        raise ValueError("Missing or repeated post-attention residual")
    return out, txt, torch.cat(middle) if tap else None


def write_array(path, value):
    a = value.float().cpu().numpy()
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite tensor")
    with path.open("xb") as f:
        np.save(f, a, allow_pickle=False)
    return digest(a.tobytes())


@torch.inference_mode()
def run(root, seed, pilot=False, sweep=False):
    rows, token = read_text(root)
    if not pilot and any(root.glob("*.step*.npy")):
        raise FileExistsError("Use a fresh run directory")
    start = time.monotonic()
    helpers, rope, refiner, time_in, patch, head = prelude()
    qwen = torch.from_numpy(rows).to(DEVICE, DTYPE)
    noise = torch.randn(
        (1, 32, *GRID),
        generator=torch.Generator(device=DEVICE).manual_seed(seed),
        device=DEVICE,
        dtype=torch.float32,
    ).to(DTYPE)
    x = noise.permute(0, 2, 3, 4, 1).reshape(1, -1, 32).repeat(2, 1, 1)
    sigmas = schedule()
    record = dict(
        seed=seed,
        grid=GRID,
        token=token,
        length=rows.shape[1],
        torch=torch.__version__,
        sigmas=sigmas.tolist(),
        steps=[],
        cut=CUT,
        noise_sha256=digest(x[0].float().cpu().numpy().tobytes()),
    )
    blocks = []
    arms, sources = list(ARMS[:2]), [0, 1]
    cuts = interventions(sweep)
    record["sweep"] = sweep
    with torch.autocast(device_type=DEVICE, dtype=DTYPE, cache_enabled=False):
        for step, (s, end) in enumerate(zip(sigmas[:-1], sigmas[1:], strict=True), 1):
            t = torch.full((2,), float(s * 1000), device=DEVICE, dtype=torch.float32)
            vec = time_in(t)
            txt = refiner(
                qwen, t, torch.ones(qwen.shape[:2], device=DEVICE, dtype=torch.bool)
            )
            image = patch.forward_flat(x)
            if step > 1:
                txt = torch.cat([txt[i : i + 1] for i in sources])
                vec = torch.cat([vec[i : i + 1] for i in sources])

            def branch(cut):
                nonlocal image, txt, vec, x
                if step != 1:
                    return
                for name, donor in cuts.get(cut, ()):
                    image, txt = splice(image, txt, donor)
                    vec = torch.cat([vec, vec[:1]])
                    x = torch.cat([x, x[:1]])
                    arms.append(name)
                    sources.append(1 - donor)

            branch(-1)
            maps, lenses, texts = [], [], []

            def text_difference():
                return (txt[1].float() - txt[0].float()).square().mean(-1)

            texts.append(text_difference())
            if step == 1 and not torch.equal(image[0], image[1]):
                raise ValueError("Initial image streams disagree")
            for j in range(54):
                if step == 1:
                    blocks.append(
                        scene.make_block(j, helpers, torch.device(DEVICE)).to(DTYPE)
                    )
                block = blocks[j]
                out, new_txt, mid = run_block(block, image, txt, vec, rope)
                if step == 1 and j == 0:
                    replay, rt, _ = run_block(block, image, txt, vec, rope, False)
                    if not (torch.equal(out, replay) and torch.equal(new_txt, rt)):
                        raise ValueError("Observer altered post-block values")
                    print("block 0 observer replay exact", flush=True)
                m, readouts = observe(image, mid, out, head, vec)
                maps.append(m)
                lenses.append(readouts)
                image, txt = out, new_txt
                texts.append(text_difference())
                branch(j)
                if j % 6 == 5 or j == 0:
                    torch.mps.synchronize()
                    print(
                        step,
                        j,
                        round(time.monotonic() - start, 2),
                        round(torch.mps.driver_allocated_memory() / 2**30, 2),
                        flush=True,
                    )
                if pilot:
                    print(
                        "pilot",
                        tuple(out.shape),
                        tuple(txt.shape),
                        float(m.mean()),
                        float(readouts.std()),
                    )
                    return
            velocity = torch.cat(
                [head(image[:2], vec[:2])]
                + [
                    head(i, v)
                    for i, v in zip(image[2:].split(1), vec[2:].split(1), strict=True)
                ]
            ).float()
            if not torch.equal(lenses[-1][-1], velocity[1] - velocity[0]):
                raise ValueError("Lens does not reproduce the final prompt difference")
            clean = x.float() - float(s) * velocity
            x = (x.float() + float(end - s) * velocity).to(DTYPE)
            check_controls(arms, x, step)
            hashes = {}
            for arm, a, z in zip(arms, x, clean, strict=True):
                hashes[arm] = write_array(
                    root / f"{arm}.step{step}.npy", a.reshape(SHAPE)
                )
                write_array(root / f"{arm}.clean{step}.npy", z.reshape(SHAPE))
            arrays = dict(
                image_mse=torch.stack(maps).reshape(54, 2, 2, *GRID),
                head_delta=torch.stack(lenses).reshape(54, 2, *SHAPE),
                text_mse=torch.stack(texts),
            )
            for key, value in arrays.items():
                write_array(root / f"{key}.{step}.npy", value)
            record["steps"].append(
                dict(seconds=time.monotonic() - start, hashes=hashes)
            )
            print("step", step, hashes, flush=True)
    (root / "film.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--seed", type=int, default=9017)
    p.add_argument("--pilot", action="store_true")
    p.add_argument(
        "--sweep",
        action="store_true",
        help="Test additional visual cut depths, reverse and null",
    )
    args = p.parse_args()
    run(args.directory, args.seed, args.pilot, args.sweep)
