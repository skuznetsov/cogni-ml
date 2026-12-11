#!/usr/bin/env python3
"""Emit a compact BF16 Q/K RMSNorm and MRoPE CPU witness from pinned upstream."""

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib
import json
import subprocess
import sys
import types
from pathlib import Path

import torch

UPSTREAM_REVISION = "8d4685de27e2ba222dee8c757842c923f4cbb67d"
HEADS = 18
HEAD_DIM = 256
TOKENS = 2
POSITIONS = ((0, 0, 0), (17, 29, 43))
WITNESS_HEADS = (0, 7, 17)
WITNESS_DIMS = (0, 1, 2, 58, 59, 60, 61, 62, 127, 128, 129, 130, 187, 188, 255)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bfloat16_bytes(value: torch.Tensor) -> bytes:
    return value.contiguous().view(torch.uint16).cpu().numpy().astype("<u2", copy=False).tobytes()


def load_upstream(source_root: Path):
    # Import the pinned implementation without running ideogram4.__init__.
    package = types.ModuleType("ideogram4")
    package.__path__ = [str(source_root / "ideogram4")]
    sys.modules["ideogram4"] = package
    modeling = importlib.import_module("ideogram4.modeling_ideogram4_6")
    return modeling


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
    model = load_upstream(source_root)
    source = source_root / "ideogram4" / "modeling_ideogram4_6.py"

    # Exact binary fractions make the fixture inputs stable before their BF16 cast.
    indices = torch.arange(TOKENS * 3 * HEADS * HEAD_DIM, dtype=torch.int64)
    qkv_float = ((indices * 37 + 23) % 257 - 128).to(torch.float32) / 64.0
    qkv = qkv_float.to(torch.bfloat16).reshape(1, TOKENS, 3, HEADS, HEAD_DIM)
    q_weight = (0.5 + (torch.arange(HEAD_DIM) * 3 % 33).to(torch.float32) / 32.0).to(torch.bfloat16)
    k_weight = (0.75 + (torch.arange(HEAD_DIM) * 5 % 25).to(torch.float32) / 32.0).to(torch.bfloat16)

    norm_q = model.Ideogram4_6RMSNorm(HEAD_DIM, eps=1e-5).to(dtype=torch.bfloat16)
    norm_k = model.Ideogram4_6RMSNorm(HEAD_DIM, eps=1e-5).to(dtype=torch.bfloat16)
    with torch.no_grad():
        norm_q.weight.copy_(q_weight)
        norm_k.weight.copy_(k_weight)

    q, k, v = qkv.unbind(dim=2)
    q = norm_q(q).transpose(1, 2)
    k = norm_k(k).transpose(1, 2)
    rotary = model.Ideogram4_6MRoPE(
        HEAD_DIM, base=5_000_000, mrope_section=(24, 20, 20)
    )
    position_ids = torch.tensor(POSITIONS, dtype=torch.int64).unsqueeze(0)
    cos, sin = rotary(position_ids)
    cos = cos.to(dtype=q.dtype)
    sin = sin.to(dtype=q.dtype)
    q, k = model._apply_rotary_pos_emb(q, k, cos, sin)
    q = q.transpose(1, 2).contiguous()
    k = k.transpose(1, 2).contiguous()
    v = v.contiguous()

    witnesses = []
    for token in range(TOKENS):
        for head in WITNESS_HEADS:
            for dim in WITNESS_DIMS:
                q_bits = int(q[0, token, head, dim].view(torch.uint16).item())
                k_bits = int(k[0, token, head, dim].view(torch.uint16).item())
                v_bits = int(v[0, token, head, dim].view(torch.uint16).item())
                witnesses.append(
                    {
                        "token": token,
                        "head": head,
                        "dimension": dim,
                        "q_bf16_bits": q_bits,
                        "k_bf16_bits": k_bits,
                        "v_bf16_bits": v_bits,
                    }
                )

    result = {
        "provenance": {
            "upstream_revision": revision,
            "modeling_source_sha256": sha256(source),
            "torch_version": torch.__version__,
            "generation_path": (
                "official Ideogram4_6RMSNorm and Ideogram4_6MRoPE; "
                "BF16 QKV, BF16 norm weights, BF16 cos/sin and BF16 rotary ops"
            ),
        },
        "shape": {
            "tokens": TOKENS,
            "heads": HEADS,
            "head_dim": HEAD_DIM,
            "epsilon": 1e-5,
            "rope_theta": 5_000_000,
            "mrope_section": [24, 20, 20],
        },
        "positions": [list(position) for position in POSITIONS],
        "inputs_bf16_le_base64": base64.b64encode(bfloat16_bytes(qkv)).decode("ascii"),
        "q_norm_bf16_le_base64": base64.b64encode(bfloat16_bytes(norm_q.weight)).decode("ascii"),
        "k_norm_bf16_le_base64": base64.b64encode(bfloat16_bytes(norm_k.weight)).decode("ascii"),
        "witnesses": witnesses,
    }

    encoded = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(encoded)
    else:
        sys.stdout.write(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
