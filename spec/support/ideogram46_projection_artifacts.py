#!/usr/bin/env python3
"""Extract only block-0 BF16 Q/K/V and capture tensors for the Metal spec.

The extractor reads safetensors headers and streams the selected byte ranges.
It never loads or copies a complete checkpoint shard into memory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import tempfile
from typing import Any


UPSTREAM_REVISION = "8d4685de27e2ba222dee8c757842c923f4cbb67d"
WEIGHTS_REVISION = "3293483fef40536b15b2edbb9696ecb870432493"
TRANSFORMER_INDEX = "transformer/diffusion_pytorch_model.safetensors.index.json"
INPUT_DIM = 4608
QKV_DIM = 3 * INPUT_DIM
CHUNK_BYTES = 1024 * 1024
MAX_HEADER_BYTES = 64 * 1024 * 1024
QKV_TENSORS = (
    "layers.0.attention.to_q.weight",
    "layers.0.attention.to_k.weight",
    "layers.0.attention.to_v.weight",
)


class ArtifactError(ValueError):
    pass


def read_safetensors_header(path: Path) -> tuple[int, dict[str, dict[str, Any]], int]:
    file_size = path.stat().st_size
    if file_size < 10:
        raise ArtifactError(f"safetensors file is too short: {path}")
    with path.open("rb") as source:
        prefix = source.read(8)
        if len(prefix) != 8:
            raise ArtifactError(f"safetensors length prefix is truncated: {path}")
        header_bytes = struct.unpack("<Q", prefix)[0]
        if header_bytes < 2 or header_bytes > MAX_HEADER_BYTES:
            raise ArtifactError(f"safetensors header size is invalid: {path}")
        raw_header = source.read(header_bytes)
        if len(raw_header) != header_bytes:
            raise ArtifactError(f"safetensors header is truncated: {path}")
    try:
        header = json.loads(raw_header.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ArtifactError(f"safetensors header is invalid: {path}") from error
    if not isinstance(header, dict):
        raise ArtifactError(f"safetensors header must be an object: {path}")
    data_start = 8 + header_bytes
    data_bytes = file_size - data_start
    if data_bytes < 0:
        raise ArtifactError(f"safetensors header extends past end of file: {path}")
    tensors: dict[str, dict[str, Any]] = {}
    for name, descriptor in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(name, str) or not isinstance(descriptor, dict):
            raise ArtifactError(f"invalid safetensors tensor descriptor: {path}")
        shape = descriptor.get("shape")
        offsets = descriptor.get("data_offsets")
        dtype = descriptor.get("dtype")
        if (
            not isinstance(shape, list)
            or not shape
            or any(type(dimension) is not int or dimension <= 0 for dimension in shape)
            or not isinstance(offsets, list)
            or len(offsets) != 2
            or any(type(offset) is not int for offset in offsets)
            or dtype != "BF16"
        ):
            raise ArtifactError(f"invalid BF16 tensor metadata for {name}: {path}")
        start, end = offsets
        element_count = 1
        for dimension in shape:
            element_count *= dimension
        if start < 0 or end < start or end > data_bytes or end - start != element_count * 2:
            raise ArtifactError(f"invalid BF16 data range for {name}: {path}")
        tensors[name] = {"dtype": dtype, "shape": shape, "start": start, "end": end}
    return data_start, tensors, file_size


def stream_range(source_path: Path, data_start: int, start: int, end: int, target: Path) -> str:
    digest = hashlib.sha256()
    remaining = end - start
    with source_path.open("rb") as source, target.open("xb") as destination:
        source.seek(data_start + start)
        while remaining:
            chunk = source.read(min(CHUNK_BYTES, remaining))
            if not chunk:
                raise ArtifactError(f"truncated safetensors payload: {source_path}")
            destination.write(chunk)
            digest.update(chunk)
            remaining -= len(chunk)
    return digest.hexdigest()


def safe_shard_path(transformer_dir: Path, filename: str) -> Path:
    candidate = (transformer_dir / filename).resolve(strict=True)
    root = transformer_dir.resolve(strict=True)
    if os.path.commonpath((str(root), str(candidate))) != str(root) or not candidate.is_file():
        raise ArtifactError("checkpoint index references a shard outside transformer/")
    return candidate


def validate_capture(run_path: Path, capture_path: Path) -> tuple[int, dict[str, dict[str, Any]], int]:
    try:
        run = json.loads(run_path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ArtifactError(f"cannot read reference run metadata: {run_path}") from error
    if (
        run.get("upstream_revision") != UPSTREAM_REVISION
        or run.get("expected_weights_revision") != WEIGHTS_REVISION
        or run.get("compute_dtype") != "bf16"
    ):
        raise ArtifactError("reference run must use the pinned upstream, checkpoint, and BF16 dtype")

    data_start, tensors, file_size = read_safetensors_header(capture_path)
    if set(tensors) != {"input", "qkv"}:
        raise ArtifactError("QKV capture must contain exactly input and qkv")
    input_tensor = tensors["input"]
    qkv_tensor = tensors["qkv"]
    input_shape = input_tensor["shape"]
    qkv_shape = qkv_tensor["shape"]
    if (
        len(input_shape) != 3
        or len(qkv_shape) != 3
        or input_shape[0] != 1
        or qkv_shape[0] != 1
        or input_shape[1] <= 0
        or input_shape[1] != qkv_shape[1]
        or input_shape[2] != INPUT_DIM
        or qkv_shape[2] != QKV_DIM
    ):
        raise ArtifactError("QKV capture shapes must be [1, tokens, 4608] and [1, tokens, 13824]")
    return data_start, tensors, file_size


def extract(weights: Path, run_path: Path, capture_path: Path, output: Path) -> None:
    weights = weights.resolve(strict=True)
    if WEIGHTS_REVISION[:8] not in weights.parts:
        raise ArtifactError("weights path must point to the pinned 3293483f snapshot")
    transformer_dir = (weights / "transformer").resolve(strict=True)
    try:
        index = json.loads((weights / TRANSFORMER_INDEX).read_text())
        weight_map = index["weight_map"]
    except (OSError, KeyError, json.JSONDecodeError) as error:
        raise ArtifactError("cannot read the pinned transformer safetensors index") from error

    shards = {weight_map.get(name) for name in QKV_TENSORS}
    if None in shards or len(shards) != 1:
        raise ArtifactError("block-0 Q/K/V must map to one indexed transformer shard")
    shard_name = next(iter(shards))
    if not isinstance(shard_name, str) or Path(shard_name).name != shard_name:
        raise ArtifactError("checkpoint index has an invalid shard filename")
    shard_path = safe_shard_path(transformer_dir, shard_name)
    shard_data_start, shard_tensors, _ = read_safetensors_header(shard_path)
    for name in QKV_TENSORS:
        descriptor = shard_tensors.get(name)
        if descriptor is None or descriptor["shape"] != [INPUT_DIM, INPUT_DIM]:
            raise ArtifactError(f"indexed block-0 BF16 tensor has unexpected metadata: {name}")

    capture_data_start, capture_tensors, _ = validate_capture(run_path, capture_path)
    output = output.resolve()
    if output.exists():
        raise ArtifactError(f"output directory already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        manifest: dict[str, Any] = {
            "schema_version": 1,
            "upstream_revision": UPSTREAM_REVISION,
            "weights_revision": WEIGHTS_REVISION,
            "checkpoint_index": TRANSFORMER_INDEX,
            "source_shard": shard_name,
            "tensors": {},
        }
        for name, filename in zip(QKV_TENSORS, ("to_q.bf16", "to_k.bf16", "to_v.bf16")):
            descriptor = shard_tensors[name]
            digest = stream_range(
                shard_path, shard_data_start, descriptor["start"], descriptor["end"], temporary / filename
            )
            manifest["tensors"][name] = {
                "filename": filename,
                "dtype": "BF16",
                "shape": descriptor["shape"],
                "sha256": digest,
            }
        for name, filename in (("input", "input.bf16"), ("qkv", "qkv.bf16")):
            descriptor = capture_tensors[name]
            digest = stream_range(
                capture_path,
                capture_data_start,
                descriptor["start"],
                descriptor["end"],
                temporary / filename,
            )
            manifest["tensors"][name] = {
                "filename": filename,
                "dtype": "BF16",
                "shape": descriptor["shape"],
                "sha256": digest,
            }
        (temporary / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        temporary.rename(output)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True, help="Pinned local HF snapshot")
    parser.add_argument("--reference-run", type=Path, required=True, help="run.json from ideogram46_reference.py")
    parser.add_argument("--capture", type=Path, required=True, help="first-qkv.safetensors capture")
    parser.add_argument("--output", type=Path, required=True, help="New sidecar directory")
    args = parser.parse_args()
    try:
        extract(args.weights, args.reference_run, args.capture, args.output)
    except ArtifactError as error:
        parser.error(str(error))
    print(args.output.resolve())


if __name__ == "__main__":
    main()
