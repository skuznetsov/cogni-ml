"""Pack Dory2's BF16 output head to a standard row-major GGML Q4_K sidecar.

The script reads the real GGUF tensor through a read-only mmap and quantizes
bounded row batches with local libggml. `--importance gamma2` uses the static
square of BF16 `output_norm.weight`; `--importance result_norm` reads empirical
second moments for `collect_activations.cr`'s `output` trace. Output files
contain only the packed matrix bytes and a JSON provenance/validation manifest.
"""
from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import stat
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import gemma4_prune_layers as gguf_header  # noqa: E402
from lut8_down import decode as decode_q4k  # noqa: E402
from lut8_q4_source import Q4Source  # noqa: E402

ROWS = 131_072
WIDTH = 3_072
GGUF_DIMENSIONS = (WIDTH, ROWS)
GGML_TYPE_F32 = 0
GGML_TYPE_Q4_K = 12
GGML_TYPE_Q6_K = 14
GGML_TYPE_BF16 = 30
BLOCK_ELEMENTS = 256
Q4_BLOCK_BYTES = 144
Q6_BLOCK_BYTES = 210
Q4_ROW_BYTES = (WIDTH // BLOCK_ELEMENTS) * Q4_BLOCK_BYTES
Q6_TENSOR_BYTES = ROWS * (WIDTH // BLOCK_ELEMENTS) * Q6_BLOCK_BYTES
Q4_TENSOR_BYTES = ROWS * Q4_ROW_BYTES
BF16_TENSOR_BYTES = ROWS * WIDTH * 2
HASH_CHUNK_BYTES = 8 * 1024 * 1024
Q4_VALIDATION_CHUNK_BYTES = Q4_BLOCK_BYTES * 65_536
MAX_BATCH_ROWS = 256
DEFAULT_BATCH_ROWS = 64
DEFAULT_SAMPLE_ROWS = 16
TYPE_NAMES = {GGML_TYPE_F32: "F32", GGML_TYPE_BF16: "BF16",
              GGML_TYPE_Q4_K: "Q4_K", GGML_TYPE_Q6_K: "Q6_K"}
RESULT_NORM_IMPORTANCE_METHOD = (
    "max(1e-8, damping + (1 - damping) * (energy / mean(energy))), cast to float32"
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _validate_damping(value) -> float:
    require(not isinstance(value, bool) and isinstance(value, (int, float)),
            "damping must be a finite number between 0 and 1")
    damping = float(value)
    require(math.isfinite(damping) and 0.0 <= damping <= 1.0,
            "damping must be a finite number between 0 and 1")
    return damping


def _importance_arguments(args) -> tuple[str, Path | None, float]:
    """Validate mode-only flags while retaining older pack(args) namespaces."""
    mode = getattr(args, "importance", "none")
    moments = getattr(args, "moments", None)
    supplied_damping = getattr(args, "damping", None)
    require(mode in ("none", "gamma2", "result_norm"),
            "importance must be none, gamma2 or result_norm")
    if mode == "result_norm":
        require(moments is not None, "result_norm importance requires --moments PATH")
        damping = 0.0 if supplied_damping is None else _validate_damping(supplied_damping)
        return mode, Path(moments), damping
    require(moments is None and supplied_damping is None,
            "--moments and --damping are only valid with --importance result_norm")
    return mode, None, 0.0


def _validated_result_norm_energy(energy, width: int) -> np.ndarray:
    require(type(width) is int and width > 0, "invalid result_norm width")
    try:
        values = np.asarray(energy, dtype=object)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("result_norm energy must be a rank-1 array") from error
    require(values.ndim == 1, "result_norm energy must be a rank-1 array")
    require(values.size == width, f"result_norm energy has length {values.size}, expected {width}")
    converted = []
    for value in values.tolist():
        require(not isinstance(value, bool) and isinstance(value, (int, float)),
                "result_norm energy must contain only numbers")
        try:
            number = float(value)
        except (OverflowError, ValueError) as error:
            raise ValueError("overflow in result_norm energy") from error
        require(math.isfinite(number) and number >= 0.0,
                "result_norm energy must be finite and nonnegative")
        converted.append(number)
    total = sum(converted)
    mean = total / width
    require(math.isfinite(mean), "overflow in result_norm second moments")
    require(mean > 0.0, "result_norm second moments must not be all zero")
    return np.asarray(converted, dtype=np.float64)


def _result_norm_importance(energy, damping, *, width: int = WIDTH) -> np.ndarray:
    """Apply ActivationQuant::Moments.importance to one validated energy row."""
    damping = _validate_damping(damping)
    values = _validated_result_norm_energy(energy, width)
    mean = sum(values.tolist()) / width
    normalized = [
        max(1e-8, damping + (1.0 - damping) * (float(value) / mean))
        for value in values
    ]
    require(all(math.isfinite(value) for value in normalized),
            "overflow while normalizing result_norm importance")
    with np.errstate(over="ignore", invalid="ignore"):
        importance = np.asarray(normalized, dtype="<f4")
    require(importance.shape == (width,) and np.isfinite(importance).all()
            and np.all(importance > 0.0),
            "result_norm importance is not representable as positive float32")
    return importance


def _unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"duplicate key in moments JSON: {key}")
        result[key] = value
    return result


def _reject_json_constant(value):
    raise ValueError(f"non-standard JSON numeric constant: {value}")


def _read_result_norm_moments(path: Path, *, width: int = WIDTH) -> tuple[int, np.ndarray, str, str | None]:
    path = _regular_path(Path(path), "moments file")
    with path.open("rb", buffering=0) as stream:
        before = os.fstat(stream.fileno())
        raw = stream.read()
        after = os.fstat(stream.fileno())
    require(_stat_key(before) == _stat_key(after) == _stat_key(path.stat()),
            "moments file changed while reading")
    require(len(raw) == before.st_size, "short read from moments file")
    try:
        document = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_json_object,
                              parse_constant=_reject_json_constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("moments file is not valid UTF-8 JSON") from error
    require(isinstance(document, dict), "moments JSON must be an object")
    output = document.get("output")
    require(isinstance(output, dict), "moments JSON must contain an output object")
    require(set(output) == {"count", "energy"},
            "moments output must contain exactly count and energy")
    count = output["count"]
    require(type(count) is int and 1 <= count <= 2_147_483_647,
            "moments output count must be a positive Int32")
    energy = output["energy"]
    require(isinstance(energy, list), "moments output energy must be a rank-1 array")
    energy_f64 = _validated_result_norm_energy(energy, width)
    declared_source_sha = document.get("source_gguf_sha256")
    if "source_gguf_sha256" in document:
        require(isinstance(declared_source_sha, str),
                "source_gguf_sha256 in moments JSON must be a string")
        require(len(declared_source_sha) == 64
                and all(character in "0123456789abcdef" for character in declared_source_sha),
                "source_gguf_sha256 in moments JSON must be a lowercase SHA-256")
    return count, energy_f64, hashlib.sha256(raw).hexdigest(), declared_source_sha


def _check_moments_source(declared_source_sha: str | None, source_sha: str) -> None:
    if declared_source_sha is not None:
        require(declared_source_sha == source_sha,
                "moments source_gguf_sha256 does not match the BF16 source GGUF")


def _result_norm_quantization_record(count: int, damping: float,
                                     moments_sha256: str,
                                     importance: np.ndarray) -> dict:
    weights = np.ascontiguousarray(importance, dtype="<f4")
    require(weights.ndim == 1 and weights.size > 0 and np.isfinite(weights).all()
            and np.all(weights > 0.0), "invalid result_norm importance for manifest")
    return {
        "importance": "result_norm",
        "importance_method": RESULT_NORM_IMPORTANCE_METHOD,
        "importance_count": count,
        "importance_damping": damping,
        "importance_moments_sha256": moments_sha256,
        "importance_f32_sha256": hashlib.sha256(weights.tobytes()).hexdigest(),
    }


def _stat_key(info: os.stat_result) -> tuple[int, int, int, int, int]:
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _regular_path(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve(strict=True)
    info = resolved.stat()
    require(stat.S_ISREG(info.st_mode), f"{label} must be a regular file: {resolved}")
    return resolved


def _parse_gguf(path: Path):
    # The shared strict parser already checks the complete GGUF header, offsets,
    # tensor extents and overlaps. Dory2's BF16 source needs this standard type
    # added to its in-memory layout table (the Gemma tool intentionally omits it).
    gguf_header.GGML_BLOCKS[GGML_TYPE_BF16] = (1, 2)
    parsed = gguf_header._parse(path)
    require(parsed.architecture == "dory2", f"expected Dory2 GGUF, found {parsed.architecture}")
    return parsed


def _tensor(parsed, name: str):
    matches = [tensor for tensor in parsed.tensors if tensor.name == name]
    require(len(matches) == 1, f"expected exactly one GGUF tensor {name}")
    return matches[0]


def _check_tensor(tensor, name: str, type_code: int, nbytes: int):
    require(tensor.name == name, f"wrong tensor name for {name}")
    require(tuple(tensor.dimensions) == GGUF_DIMENSIONS,
            f"{name} has GGUF dimensions {tensor.dimensions}, expected {list(GGUF_DIMENSIONS)}")
    require(tensor.tensor_type == type_code,
            f"{name} has GGML type {tensor.tensor_type}, expected {TYPE_NAMES[type_code]}")
    require(tensor.payload_bytes == nbytes,
            f"{name} has {tensor.payload_bytes} bytes, expected {nbytes}")


def _absolute_offset(parsed, tensor) -> int:
    return parsed.data_start + tensor.offset


def _hash_file(path: Path, spans: dict[str, tuple[int, int]] | None = None):
    """Hash a file and requested ranges in one bounded sequential pass."""
    spans = spans or {}
    for label, (start, length) in spans.items():
        require(start >= 0 and length >= 0 and start + length <= path.stat().st_size,
                f"invalid {label} hash range")
    whole = hashlib.sha256()
    range_hashes = {label: hashlib.sha256() for label in spans}
    range_seen = {label: 0 for label in spans}
    position = 0
    with path.open("rb", buffering=0) as stream:
        before = os.fstat(stream.fileno())
        require(stat.S_ISREG(before.st_mode), f"not a regular file: {path}")
        while chunk := stream.read(HASH_CHUNK_BYTES):
            whole.update(chunk)
            end = position + len(chunk)
            for label, (start, length) in spans.items():
                span_end = start + length
                left, right = max(position, start), min(end, span_end)
                if left < right:
                    range_hashes[label].update(memoryview(chunk)[left - position:right - position])
                    range_seen[label] += right - left
            position = end
        after = os.fstat(stream.fileno())
    require(position == before.st_size, f"short read while hashing {path}")
    require(_stat_key(before) == _stat_key(after) == _stat_key(path.stat()),
            f"input changed while hashing: {path}")
    for label, (_, length) in spans.items():
        require(range_seen[label] == length, f"short read while hashing {label}")
    return whole.hexdigest(), {label: hasher.hexdigest() for label, hasher in range_hashes.items()}


def _read_float_rows(mapped: mmap.mmap, offset: int, source_type: int,
                     first_row: int, count: int, width: int) -> np.ndarray:
    require(source_type in (GGML_TYPE_BF16, GGML_TYPE_F32), "source rows must be BF16 or F32")
    dtype = "<u2" if source_type == GGML_TYPE_BF16 else "<f4"
    element_bytes = 2 if source_type == GGML_TYPE_BF16 else 4
    count_values = count * width
    start = offset + first_row * width * element_bytes
    values = np.frombuffer(mapped, dtype=dtype, count=count_values, offset=start)
    if source_type == GGML_TYPE_BF16:
        values = (values.astype(np.uint32) << 16).view("<f4")
    else:
        values = values.astype(np.float32, copy=False)
    return values.reshape(count, width)


def _quantize_batch(source: Q4Source, values: np.ndarray,
                    importance: np.ndarray | None) -> bytes:
    matrix = np.ascontiguousarray(values, dtype=np.float32)
    require(matrix.ndim == 2 and matrix.shape[0] > 0 and matrix.shape[1] % BLOCK_ELEMENTS == 0,
            "invalid Q4_K quantization batch shape")
    require(np.isfinite(matrix).all(), "non-finite source values")
    require(float(np.max(np.abs(matrix))) <= 65_504.0, "source values exceed Q4_K header range")
    if importance is None:
        importance_ptr = None
    else:
        weights = np.ascontiguousarray(importance, dtype=np.float32)
        require(weights.shape == (matrix.shape[1],) and np.isfinite(weights).all()
                and np.all(weights > 0.0), "invalid Q4_K importance vector")
        importance_ptr = weights.ctypes.data_as(ct.POINTER(ct.c_float))
    rows, width = matrix.shape
    nbytes = rows * (width // BLOCK_ELEMENTS) * Q4_BLOCK_BYTES
    output = (ct.c_ubyte * nbytes)()
    written = source._lib.ggml_quantize_chunk(
        source._type, matrix.ctypes.data_as(ct.POINTER(ct.c_float)), output,
        0, rows, width, importance_ptr)
    require(written == nbytes, f"libggml wrote {written} Q4_K bytes, expected {nbytes}")
    return bytes(output)


def _validate_q4_payload(path: Path, expected_sha256: str) -> None:
    require(path.stat().st_size == Q4_TENSOR_BYTES, "wrong Q4_K payload size")
    digest = hashlib.sha256()
    total = 0
    with path.open("rb", buffering=0) as stream:
        while chunk := stream.read(Q4_VALIDATION_CHUNK_BYTES):
            require(len(chunk) % Q4_BLOCK_BYTES == 0, "Q4_K payload ends inside a block")
            blocks = np.frombuffer(chunk, dtype=np.uint8).reshape(-1, Q4_BLOCK_BYTES)
            headers = blocks[:, :4].copy().view("<f2").reshape(-1, 2)
            require(np.isfinite(headers).all(), "Q4_K payload contains a non-finite block header")
            digest.update(chunk)
            total += len(chunk)
    require(total == Q4_TENSOR_BYTES and digest.hexdigest() == expected_sha256,
            "Q4_K payload size or SHA-256 mismatch")


def _sample_rows(total_rows: int, count: int) -> list[int]:
    require(1 <= count <= total_rows, "sample count must be within the tensor row count")
    return sorted(set(int(index) for index in np.linspace(0, total_rows - 1, count, dtype=np.int64)))


def _validate_samples(source: Q4Source, mapped: mmap.mmap, source_offset: int,
                      source_type: int, payload_path: Path, rows: list[int]) -> dict:
    expected, packed_rows = [], []
    with payload_path.open("rb", buffering=0) as stream:
        for row in rows:
            expected.append(_read_float_rows(mapped, source_offset, source_type, row, 1, WIDTH)[0].copy())
            stream.seek(row * Q4_ROW_BYTES)
            packed = stream.read(Q4_ROW_BYTES)
            require(len(packed) == Q4_ROW_BYTES, f"short packed row {row}")
            packed_rows.append(packed)
    targets = np.asarray(expected, dtype=np.float32)
    packed_bytes = b"".join(packed_rows)
    native_decoded = source.decode(packed_bytes, (len(rows), WIDTH))
    independent_decoded = decode_q4k(packed_bytes, "Q4_K", (len(rows), WIDTH))
    require(np.isfinite(native_decoded).all() and np.isfinite(independent_decoded).all(),
            "sample decode produced non-finite values")
    disagreement = float(np.max(np.abs(native_decoded - independent_decoded)))
    require(disagreement <= 1e-5, f"independent Q4_K decoders disagree by {disagreement}")
    delta = independent_decoded.astype(np.float64) - targets.astype(np.float64)
    target_energy = np.einsum("ij,ij->i", targets, targets, dtype=np.float64)
    error_energy = np.einsum("ij,ij->i", delta, delta, dtype=np.float64)
    require(np.isfinite(target_energy).all() and np.all(target_energy > 0.0),
            "sample source row has zero or invalid energy")
    relative = np.sqrt(error_energy / target_energy)
    require(np.isfinite(relative).all() and float(np.max(relative)) < 0.5,
            "Q4_K sample error is inconsistent with a valid quantized row")
    row_bytes = np.asarray(rows, dtype="<u4").tobytes()
    return {
        "sample_rows": rows,
        "sample_rows_sha256": hashlib.sha256(row_bytes).hexdigest(),
        "decoder": "libggml dequantize_row_q4_K cross-checked with lut8_down.decode",
        "max_abs_error": float(np.max(np.abs(delta))),
        "max_relative_l2": float(np.max(relative)),
        "mean_relative_l2": float(np.mean(relative)),
    }


def _write_payload(source: Q4Source, mapped: mmap.mmap, source_offset: int,
                   source_type: int, importance: np.ndarray | None,
                   out_dir: Path, batch_rows: int) -> tuple[Path, str]:
    output_path = out_dir / "output.q4k"
    require(not output_path.exists() and not output_path.is_symlink(),
            f"refusing to overwrite {output_path}")
    temp_path = out_dir / f".output.q4k.{os.getpid()}.partial"
    fd = os.open(temp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    digest = hashlib.sha256()
    total = 0
    try:
        with os.fdopen(fd, "wb", buffering=0) as stream:
            for first in range(0, ROWS, batch_rows):
                count = min(batch_rows, ROWS - first)
                values = _read_float_rows(mapped, source_offset, GGML_TYPE_BF16,
                                          first, count, WIDTH)
                packed = _quantize_batch(source, values, importance)
                stream.write(packed)
                digest.update(packed)
                total += len(packed)
            stream.flush()
            os.fsync(stream.fileno())
        require(total == Q4_TENSOR_BYTES, f"wrote {total} Q4_K bytes, expected {Q4_TENSOR_BYTES}")
        result_sha = digest.hexdigest()
        _validate_q4_payload(temp_path, result_sha)
        return temp_path, result_sha
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise


def _tensor_record(parsed, tensor, *, type_code: int, nbytes: int,
                   sha256: str) -> dict:
    return {
        "name": tensor.name,
        "shape": [ROWS, WIDTH],
        "gguf_dimensions": list(tensor.dimensions),
        "type": TYPE_NAMES[type_code],
        "offset": _absolute_offset(parsed, tensor),
        "bytes": nbytes,
        "sha256": sha256,
    }


def _publish_json(path: Path, manifest: dict) -> None:
    temp = path.with_name(f".{path.name}.{os.getpid()}.partial")
    try:
        with temp.open("x", encoding="utf-8") as stream:
            json.dump(manifest, stream, indent=2, allow_nan=False, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temp, path)
        temp.unlink()
    except BaseException:
        temp.unlink(missing_ok=True)
        raise


def pack(args) -> dict:
    require(sys.byteorder == "little", "libggml Q4_K packing requires a little-endian host")
    require(1 <= args.batch_rows <= MAX_BATCH_ROWS,
            f"batch_rows must be between 1 and {MAX_BATCH_ROWS}")
    importance_mode, moments_path, damping = _importance_arguments(args)
    require(1 <= args.sample_rows <= ROWS, "invalid sample row count")
    moments_data = None
    if importance_mode == "result_norm":
        moments_data = _read_result_norm_moments(moments_path)
    source_path = _regular_path(args.bf16, "BF16 source")
    native_path = _regular_path(args.native, "native Q6_K source")
    library_path = _regular_path(args.library, "libggml library")
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    require(out_dir.is_dir() and not out_dir.is_symlink(), f"invalid output directory {out_dir}")
    output_path = out_dir / "output.q4k"
    manifest_path = out_dir / "output.json"
    require(not output_path.exists() and not output_path.is_symlink()
            and not manifest_path.exists() and not manifest_path.is_symlink(),
            f"output sidecar already exists in {out_dir}")

    source_before, native_before = source_path.stat(), native_path.stat()
    source_gguf = _parse_gguf(source_path)
    native_gguf = _parse_gguf(native_path)
    require(source_gguf.block_count == native_gguf.block_count,
            "BF16 and native GGUF Dory2 block counts differ")
    teacher = _tensor(source_gguf, "output.weight")
    native = _tensor(native_gguf, "output.weight")
    _check_tensor(teacher, "output.weight", GGML_TYPE_BF16, BF16_TENSOR_BYTES)
    _check_tensor(native, "output.weight", GGML_TYPE_Q6_K, Q6_TENSOR_BYTES)
    source_spans = {"output.weight": (_absolute_offset(source_gguf, teacher), BF16_TENSOR_BYTES)}
    importance_tensor = None
    if importance_mode == "gamma2":
        importance_tensor = _tensor(source_gguf, "output_norm.weight")
        require(tuple(importance_tensor.dimensions) == (WIDTH,),
                f"output_norm.weight has dimensions {importance_tensor.dimensions}, expected [{WIDTH}]")
        require(importance_tensor.tensor_type in (GGML_TYPE_F32, GGML_TYPE_BF16),
                "output_norm.weight must be F32 or BF16")
        expected_norm_bytes = WIDTH * (4 if importance_tensor.tensor_type == GGML_TYPE_F32 else 2)
        require(importance_tensor.payload_bytes == expected_norm_bytes,
                "output_norm.weight has an invalid payload size")
        source_spans["output_norm.weight"] = (
            _absolute_offset(source_gguf, importance_tensor), expected_norm_bytes)
    native_spans = {"output.weight": (_absolute_offset(native_gguf, native), Q6_TENSOR_BYTES)}

    source_sha, source_tensor_hashes = _hash_file(source_path, source_spans)
    native_sha, native_tensor_hashes = _hash_file(native_path, native_spans)
    library_sha, _ = _hash_file(library_path)
    require(_stat_key(source_before) == _stat_key(source_path.stat())
            and _stat_key(native_before) == _stat_key(native_path.stat()),
            "a source GGUF changed during header/hash validation")
    if moments_data is not None:
        _, _, _, declared_source_sha = moments_data
        _check_moments_source(declared_source_sha, source_sha)
    encoder = Q4Source(library_path)

    source_offset = _absolute_offset(source_gguf, teacher)
    importance = None
    importance_record = None
    result_norm_record = None
    if importance_mode == "result_norm":
        count, energy, moments_sha256, _ = moments_data
        importance = _result_norm_importance(energy, damping)
        result_norm_record = _result_norm_quantization_record(
            count, damping, moments_sha256, importance)
    elif importance_tensor is not None:
        with source_path.open("rb") as source_file:
            require(_stat_key(os.fstat(source_file.fileno())) == _stat_key(source_before),
                    "BF16 source changed before importance extraction")
            with mmap.mmap(source_file.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
                gamma = _read_float_rows(mapped, _absolute_offset(source_gguf, importance_tensor),
                                         importance_tensor.tensor_type, 0, 1, WIDTH)[0].copy()
        require(np.isfinite(gamma).all(), "output_norm.weight contains non-finite values")
        importance = np.square(gamma, dtype=np.float32)
        require(np.isfinite(importance).all() and np.all(importance > 0.0),
                "output_norm.weight squared must be finite and positive")
        importance_record = {
            "name": importance_tensor.name,
            "shape": [WIDTH],
            "type": TYPE_NAMES[importance_tensor.tensor_type],
            "offset": _absolute_offset(source_gguf, importance_tensor),
            "bytes": importance_tensor.payload_bytes,
            "sha256": source_tensor_hashes["output_norm.weight"],
        }

    try:
        with source_path.open("rb") as source_file:
            require(_stat_key(os.fstat(source_file.fileno())) == _stat_key(source_before),
                    "BF16 source changed before packing")
            with mmap.mmap(source_file.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
                temp_payload, payload_sha = _write_payload(
                    encoder, mapped, source_offset, GGML_TYPE_BF16, importance,
                    out_dir, args.batch_rows)
                samples = _validate_samples(
                    encoder, mapped, source_offset, GGML_TYPE_BF16, temp_payload,
                    _sample_rows(ROWS, args.sample_rows))
        require(_stat_key(source_before) == _stat_key(source_path.stat())
                and _stat_key(native_before) == _stat_key(native_path.stat()),
                "a source GGUF changed during packing")
        manifest = {
            "schema": "dory2-output-head-q4k",
            "version": 1,
            "tensor": {
                "name": "output.weight", "shape": [ROWS, WIDTH],
                "gguf_dimensions": list(GGUF_DIMENSIONS), "type": "Q4_K",
                "row_bytes": Q4_ROW_BYTES, "bytes": Q4_TENSOR_BYTES,
                "sha256": payload_sha,
            },
            "source_gguf": {
                "path": str(source_path), "bytes": source_gguf.file_bytes,
                "sha256": source_sha, "architecture": source_gguf.architecture,
                "block_count": source_gguf.block_count,
            },
            "source_tensor": _tensor_record(
                source_gguf, teacher, type_code=GGML_TYPE_BF16,
                nbytes=BF16_TENSOR_BYTES,
                sha256=source_tensor_hashes["output.weight"]),
            "native_q6_gguf": {
                "path": str(native_path), "bytes": native_gguf.file_bytes,
                "sha256": native_sha, "architecture": native_gguf.architecture,
                "block_count": native_gguf.block_count,
            },
            "native_q6_tensor": _tensor_record(
                native_gguf, native, type_code=GGML_TYPE_Q6_K,
                nbytes=Q6_TENSOR_BYTES,
                sha256=native_tensor_hashes["output.weight"]),
            "quantization": {
                "algorithm": "ggml_quantize_chunk",
                "importance": ("output_norm.weight**2" if importance_tensor is not None
                               else None if importance is None else "result_norm"),
                "importance_tensor": importance_record,
                "library": {"path": str(library_path), "sha256": library_sha},
                "batch_rows": args.batch_rows,
            },
            "validation": samples,
        }
        if result_norm_record is not None:
            manifest["quantization"].update(result_norm_record)
        _validate_q4_payload(temp_payload, payload_sha)
        require(not manifest_path.exists() and not manifest_path.is_symlink(),
                f"refusing to overwrite {manifest_path}")
        os.link(temp_payload, output_path)
        temp_payload.unlink()
        try:
            _publish_json(manifest_path, manifest)
        except BaseException:
            output_path.unlink(missing_ok=True)
            raise
        return manifest
    except BaseException:
        partial = out_dir / f".output.q4k.{os.getpid()}.partial"
        partial.unlink(missing_ok=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", nargs="?", choices=("pack",), default="pack")
    parser.add_argument("--bf16", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True,
                        help="native Dory2 Q4_K_M GGUF with Q6_K output.weight")
    parser.add_argument("--library", type=Path, required=True,
                        help="local libggml-base dynamic library")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--importance", choices=("none", "gamma2", "result_norm"), default="none")
    parser.add_argument("--moments", type=Path,
                        help="collect_activations.cr JSON; required by result_norm")
    parser.add_argument("--damping", type=float, default=None,
                        help="uniform imatrix damping in [0, 1] (result_norm default: 0.0)")
    parser.add_argument("--batch-rows", type=int, default=DEFAULT_BATCH_ROWS)
    parser.add_argument("--sample-rows", type=int, default=DEFAULT_SAMPLE_ROWS)
    args = parser.parse_args()
    try:
        manifest = pack(args)
        print(json.dumps({"output": str(args.out_dir / "output.q4k"),
                          "bytes": manifest["tensor"]["bytes"],
                          "sha256": manifest["tensor"]["sha256"],
                          "importance": manifest["quantization"]["importance"],
                          "validation": manifest["validation"]},
                         sort_keys=True, allow_nan=False))
        return 0
    except (OSError, RuntimeError, ValueError) as error:
        print(f"head_q4_pack: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
