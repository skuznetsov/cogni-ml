#!/usr/bin/env python3
"""Choose Dory2 output-head rows for a fixed Q6_K budget from calibration logits."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile

import numpy as np


_VOCAB_SIZE = 131072
_HEADER_SIZE = 65
_HEADER_RE = re.compile(rb"[0-9a-f]{64}\n\Z")
_CHUNK_BYTES = 1024 * 1024


def _read_header(path: Path) -> str:
    with path.open("rb") as stream:
        raw = stream.read(_HEADER_SIZE)
    if not _HEADER_RE.fullmatch(raw):
        raise ValueError(f"{path}: expected 64 lowercase SHA256 hex characters followed by LF")
    return raw[:-1].decode("ascii")


def _list_rows(directory: Path, *, vocab_size: int) -> dict[str, Path]:
    if not directory.is_dir():
        raise ValueError(f"not a directory: {directory}")
    rows = {path.name: path for path in sorted(directory.glob("*.ids.bfrows")) if path.is_file()}
    if not rows:
        raise ValueError(f"no *.ids.bfrows files in {directory}")
    record_size = 4 + 4 * vocab_size
    for name, path in rows.items():
        _read_header(path)
        payload_size = path.stat().st_size - _HEADER_SIZE
        if payload_size < 0 or payload_size % record_size:
            raise ValueError(f"{path}: payload is not a whole number of {record_size}-byte records")
        count = payload_size // record_size
        if count < 1 or count > 64:
            raise ValueError(f"{path}: expected between 1 and 64 records, got {count}")
    return rows


def _calibration_triplets(teacher_dir: Path, q6_dir: Path, q4_dir: Path,
                          heldout_dirs: list[Path], *, vocab_size: int,
                          extra_calibration=()):
    panels = [(teacher_dir, q6_dir, q4_dir), *extra_calibration]
    seen_headers: set[str] = set()
    seen_names: set[str] = set()
    triplets = []
    record_size = 4 + 4 * vocab_size
    for panel in panels:
        if len(panel) != 3:
            raise ValueError("each calibration panel must contain teacher, q6, and q4 directories")
        sources = {
            "teacher": _list_rows(Path(panel[0]), vocab_size=vocab_size),
            "q6": _list_rows(Path(panel[1]), vocab_size=vocab_size),
            "q4": _list_rows(Path(panel[2]), vocab_size=vocab_size),
        }
        names = set(sources["teacher"])
        if set(sources["q6"]) != names or set(sources["q4"]) != names:
            raise ValueError("teacher, q6, and q4 directories must contain the same filenames")

        for name in sorted(names):
            if name in seen_names:
                raise ValueError(f"duplicate calibration filename across panels: {name}")
            paths = tuple(sources[kind][name] for kind in ("teacher", "q6", "q4"))
            headers = tuple(_read_header(path) for path in paths)
            if len(set(headers)) != 1:
                raise ValueError(f"{name}: prompt identity headers differ across teacher/q6/q4")
            header = headers[0]
            if header in seen_headers:
                raise ValueError(f"duplicate calibration prompt header: {header}")
            seen_names.add(name)
            seen_headers.add(header)
            counts = {(path.stat().st_size - _HEADER_SIZE) // record_size for path in paths}
            if len(counts) != 1:
                raise ValueError(f"{name}: record counts differ across teacher/q6/q4")
            triplets.append((name, paths, header))

    triplets.sort(key=lambda item: item[0])

    heldout_sources = []
    heldout_headers: set[str] = set()
    for directory in heldout_dirs:
        rows = _list_rows(directory, vocab_size=vocab_size)
        files = []
        for name, path in sorted(rows.items()):
            header = _read_header(path)
            if header in seen_headers:
                raise ValueError(f"heldout prompt overlaps calibration prompt: {header}")
            heldout_headers.add(header)
            files.append({"name": name, "header_sha256": header})
        heldout_sources.append({"directory": str(directory.resolve()), "files": files})
    return triplets, heldout_sources, len(heldout_headers)


def _logsumexp(values: np.ndarray) -> float:
    maximum = float(np.max(values))
    return maximum + math.log(float(np.exp(values - maximum).sum(dtype=np.float64)))


def _checked_logits(raw: bytes, path: Path, *, vocab_size: int):
    if len(raw) != 4 + 4 * vocab_size:
        raise ValueError(f"{path}: truncated or mismatched record")
    greedy_id = int(np.frombuffer(raw, dtype="<i4", count=1)[0])
    logits = np.frombuffer(raw, dtype="<f4", count=vocab_size, offset=4)
    if greedy_id < 0 or greedy_id >= vocab_size:
        raise ValueError(f"{path}: greedy ID {greedy_id} is outside the vocabulary")
    if not np.isfinite(logits).all():
        raise ValueError(f"{path}: logits contain a non-finite value")
    if float(logits[greedy_id]) != float(np.max(logits)):
        raise ValueError(f"{path}: greedy ID does not identify a maximum logit")
    return logits


def _softmax(logits: np.ndarray) -> tuple[np.ndarray, float]:
    values = logits.astype(np.float64)
    log_z = _logsumexp(values)
    return np.exp(values - log_z), log_z


def _bound_score(q6_logits: np.ndarray, q4_logits: np.ndarray) -> np.ndarray:
    """Return negative per-row upper-bound contributions, lower is better."""
    q6 = q6_logits.astype(np.float64)
    q4 = q4_logits.astype(np.float64)
    delta = q6 - q4
    _, log_z6 = _softmax(q6)
    log_p6 = q6 - log_z6
    d = -delta  # d = q4 - q6
    log_f = np.empty_like(d)

    zero = d == 0.0
    small = (np.abs(d) < 1e-4) & ~zero
    regular = (d <= 50.0) & ~small & ~zero
    large = d > 50.0
    log_f[zero] = -np.inf
    if np.any(small):
        ds = d[small]
        # expm1(d)-d = d^2 * (1/2 + d/6 + d^2/24 + ...).
        factor = 0.5 + ds / 6.0 + ds * ds / 24.0 + ds**3 / 120.0 + ds**4 / 720.0
        log_f[small] = 2.0 * np.log(np.abs(ds)) + np.log(factor)
    if np.any(regular):
        f = np.expm1(d[regular]) - d[regular]
        log_f[regular] = np.log(f)
    if np.any(large):
        dl = d[large]
        # expm1(d)-d = exp(d) * (1 - (1+d)*exp(-d)).
        log_f[large] = dl + np.log1p(-(1.0 + dl) * np.exp(-dl))

    log_bound = log_p6 + log_f
    max_log = math.log(np.finfo(np.float64).max)
    if np.isnan(log_bound).any() or np.any(log_bound > max_log):
        raise ValueError("per-row KL bound overflowed float64")
    with np.errstate(under="ignore"):
        bound = np.exp(log_bound)
    result = -bound
    if not np.isfinite(result).all():
        raise ValueError("non-finite per-row KL bound")
    return result


def _visit_triplets(triplets, *, vocab_size: int, consume, expected_hashes=None):
    provenance = []
    records = 0
    for name, paths, expected_header in triplets:
        hashes = [hashlib.sha256() for _ in paths]
        with paths[0].open("rb") as teacher, paths[1].open("rb") as q6, paths[2].open("rb") as q4:
            streams = (teacher, q6, q4)
            headers = [stream.read(_HEADER_SIZE) for stream in streams]
            if any(not _HEADER_RE.fullmatch(header) for header in headers):
                raise ValueError(f"{name}: invalid header while reading calibration records")
            if any(header[:-1].decode("ascii") != expected_header for header in headers):
                raise ValueError(f"{name}: prompt header changed while reading calibration records")
            for digest, header in zip(hashes, headers):
                digest.update(header)
            count = 0
            while True:
                raw = [stream.read(4 + 4 * vocab_size) for stream in streams]
                if all(not item for item in raw):
                    break
                if any(not item for item in raw):
                    raise ValueError(f"{name}: teacher/q6/q4 record counts differ")
                logits = [_checked_logits(item, path, vocab_size=vocab_size)
                          for item, path in zip(raw, paths)]
                for digest, item in zip(hashes, raw):
                    digest.update(item)
                consume(*logits)
                count += 1
                records += 1
        file_hashes = [digest.hexdigest() for digest in hashes]
        if expected_hashes is not None and file_hashes != expected_hashes[name]:
            raise ValueError(f"{name}: calibration file changed between streaming passes")
        provenance.append({
            "name": name,
            "header_sha256": expected_header,
            "record_count": count,
            "teacher_sha256": file_hashes[0],
            "q6_sha256": file_hashes[1],
            "q4_sha256": file_hashes[2],
        })
    return provenance, records


def _order(scores: np.ndarray, prefix: int, max_swaps: int):
    if scores.ndim != 1 or scores.size != _VOCAB_SIZE or not np.isfinite(scores).all():
        raise ValueError(f"scores must be a finite vector of {_VOCAB_SIZE} values")
    if prefix < 4 or prefix > _VOCAB_SIZE - 4 or prefix % 4:
        raise ValueError(f"prefix must be a multiple of four in [4, {_VOCAB_SIZE - 4}]")
    if max_swaps < 0:
        raise ValueError("max-swaps must be nonnegative")
    base_q6 = np.arange(prefix, dtype=np.uint32)
    base_q4 = np.arange(prefix, _VOCAB_SIZE, dtype=np.uint32)
    cap = min(max_swaps, len(base_q6), len(base_q4))
    if cap == 0:
        return base_q6, base_q4, np.empty(0, dtype=np.uint32), np.empty(0, dtype=np.uint32)

    # Scores are negative bound contributions. Evict the least costly prefix
    # rows first and admit the most costly suffix rows first, with ID tie breaks.
    evict_rank = base_q6[np.lexsort((base_q6, -scores[base_q6]))]
    admit_rank = base_q4[np.lexsort((base_q4, scores[base_q4]))]
    evict = evict_rank[:cap]
    admit = admit_rank[:cap]
    improves = scores[admit] < scores[evict]
    first_failure = np.flatnonzero(~improves)
    swaps = int(first_failure[0]) if first_failure.size else cap
    evicted = evict[:swaps]
    admitted = admit[:swaps]

    q6_mask = np.zeros(_VOCAB_SIZE, dtype=bool)
    q6_mask[:prefix] = True
    q6_mask[evicted] = False
    q6_mask[admitted] = True
    ids = np.arange(_VOCAB_SIZE, dtype=np.uint32)
    return ids[q6_mask], ids[~q6_mask], evicted, admitted


def _kl(target_logits: np.ndarray, model_logits: np.ndarray) -> float:
    target = target_logits.astype(np.float64)
    model = model_logits.astype(np.float64)
    p, log_z_target = _softmax(target)
    _, log_z_model = _softmax(model)
    return float(np.dot(p, (target - log_z_target) - (model - log_z_model)))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _write_atomic(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    except BaseException:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise


def _finite_sum(values: np.ndarray) -> float:
    try:
        total = math.fsum(float(value) for value in values)
    except OverflowError as error:
        raise ValueError("aggregate KL bound overflowed float64") from error
    if not math.isfinite(total):
        raise ValueError("aggregate KL bound is non-finite")
    return total


def generate(*, teacher_dir: Path, q6_dir: Path, q4_dir: Path, heldout_dirs: list[Path],
             output_dir: Path, selection_path: Path, q4_head: Path, base_gguf: Path,
             prefix: int, max_swaps: int = 2048, extra_calibration=()) -> dict:
    """Generate order files and return the selection evidence object."""
    extra_calibration = tuple(tuple(Path(path) for path in panel) for panel in (extra_calibration or ()))
    if not q4_head.is_file() or not base_gguf.is_file() or not selection_path.is_file():
        raise ValueError("q4 head, base GGUF, and selection input must be existing files")
    if prefix < 4 or prefix > _VOCAB_SIZE - 4 or prefix % 4:
        raise ValueError(f"prefix must be a multiple of four in [4, {_VOCAB_SIZE - 4}]")
    if max_swaps < 0:
        raise ValueError("max-swaps must be nonnegative")
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise ValueError(f"output directory already exists: {output_dir}")
    selection_sha256 = _sha256_file(selection_path)
    selection_path = Path(selection_path)
    output_paths = (output_dir / "order.u32", output_dir / "order.json", output_dir / "calibration.json")
    resolved = {path.resolve() for path in (*output_paths, selection_path)}
    if len(resolved) != 4:
        raise ValueError("selection input must differ from order.u32, order.json, and calibration.json")

    triplets, heldout_sources, heldout_count = _calibration_triplets(
        Path(teacher_dir), Path(q6_dir), Path(q4_dir), heldout_dirs, vocab_size=_VOCAB_SIZE,
        extra_calibration=extra_calibration)
    scores = np.zeros(_VOCAB_SIZE, dtype=np.float64)

    def add_score(teacher, q6, q4):
        scores[:] += _bound_score(q6, q4)
        if not np.isfinite(scores).all():
            raise ValueError("cumulative row score overflowed float64")

    calibration_files, record_count = _visit_triplets(
        triplets, vocab_size=_VOCAB_SIZE, consume=add_score)
    if record_count == 0:
        raise ValueError("calibration data contains no logit records")
    score_hashes = {
        item["name"]: [item["teacher_sha256"], item["q6_sha256"], item["q4_sha256"]]
        for item in calibration_files
    }

    q6_ids, q4_ids, evicted_ids, admitted_ids = _order(scores, prefix, max_swaps)
    q6_mask = np.zeros(_VOCAB_SIZE, dtype=bool)
    q6_mask[q6_ids] = True
    kl_totals = {"all_q4": 0.0, "all_q6": 0.0, "hybrid": 0.0}
    q6_hybrid_kl = 0.0

    def add_kl(teacher, q6, q4):
        nonlocal q6_hybrid_kl
        hybrid = np.where(q6_mask, q6, q4)
        kl_totals["all_q4"] += _kl(teacher, q4)
        kl_totals["all_q6"] += _kl(teacher, q6)
        kl_totals["hybrid"] += _kl(teacher, hybrid)
        q6_hybrid_kl += _kl(q6, hybrid)

    _, checked_records = _visit_triplets(
        triplets, vocab_size=_VOCAB_SIZE, consume=add_kl, expected_hashes=score_hashes)
    if checked_records != record_count:
        raise ValueError("record count changed between streaming passes")

    baseline_omitted_bound = _finite_sum(-scores[prefix:])
    omitted_bound = _finite_sum(-scores[q4_ids])
    selected_bound = _finite_sum(-scores[q6_ids])
    if q6_hybrid_kl > omitted_bound + 1e-10 * max(1.0, omitted_bound):
        raise ValueError("exact Six-to-hybrid KL exceeds its per-row upper bound")
    swaps = [
        {
            "evicted_prefix_id": int(old),
            "admitted_suffix_id": int(new),
            "bound_reduction": float(scores[old] - scores[new]),
        }
        for old, new in zip(evicted_ids, admitted_ids)
    ]
    if _sha256_file(selection_path) != selection_sha256:
        raise ValueError("selection input changed during calibration")
    selection = {
        "schema": "dory2-head-calibration",
        "version": 1,
        "vocab_size": _VOCAB_SIZE,
        "prefix": prefix,
        "max_swaps": max_swaps,
        "swaps_applied": len(swaps),
        "algorithm": {
            "score": "negative p6 * (expm1(q4-q6) - (q4-q6)); lower is better",
            "interpretation": "row contributions upper-bound KL(Six || hybrid) for rows assigned Q4 by log1p(x) <= x",
            "swap_rule": "admit suffix row only when its positive bound contribution strictly exceeds the evicted prefix row",
            "tie_break": "ascending token ID",
        },
        "calibration_record_count": record_count,
        "calibration_prompt_count": len(calibration_files),
        "heldout_header_count": heldout_count,
        "q6_bound_nats": {
            "baseline_prefix_omitted_sum": baseline_omitted_bound,
            "selected_hybrid_omitted_sum": omitted_bound,
            "selected_q6_rows_sum": selected_bound,
            "reduction_from_swaps": baseline_omitted_bound - omitted_bound,
        },
        "swaps": swaps,
        "bf16_kl_nats": {
            "all_q4_sum": kl_totals["all_q4"],
            "all_q6_sum": kl_totals["all_q6"],
            "hybrid_sum": kl_totals["hybrid"],
            "all_q4_mean": kl_totals["all_q4"] / record_count,
            "all_q6_mean": kl_totals["all_q6"] / record_count,
            "hybrid_mean": kl_totals["hybrid"] / record_count,
        },
        "q6_kl_nats": {
            "hybrid_sum": q6_hybrid_kl,
            "hybrid_mean": q6_hybrid_kl / record_count,
            "upper_bound_sum": omitted_bound,
        },
        "heads": {
            "q4_head_path": str(q4_head.resolve()),
            "q4_head_sha256": _sha256_file(q4_head),
            "base_gguf_path": str(base_gguf.resolve()),
            "base_gguf_sha256": _sha256_file(base_gguf),
        },
        "selection_input": {
            "path": str(selection_path.resolve()),
            "sha256": selection_sha256,
        },
        "calibration_directories": {
            "teacher": str(Path(teacher_dir).resolve()),
            "q6": str(Path(q6_dir).resolve()),
            "q4": str(Path(q4_dir).resolve()),
        },
        "calibration_files": calibration_files,
        "heldout_sources": heldout_sources,
    }
    if extra_calibration:
        selection["additional_calibration_directories"] = [
            {
                "teacher": str(Path(panel[0]).resolve()),
                "q6": str(Path(panel[1]).resolve()),
                "q4": str(Path(panel[2]).resolve()),
            }
            for panel in extra_calibration
        ]
    calibration_bytes = (json.dumps(selection, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
    order = np.concatenate((q6_ids, q4_ids)).astype("<u4", copy=False)
    order_bytes = order.tobytes()
    order_document = {
        "schema": "dory2-head-order",
        "version": 1,
        "prefix": prefix,
        "sha256": hashlib.sha256(order_bytes).hexdigest(),
        "q4_sha256": selection["heads"]["q4_head_sha256"],
        "base_sha256": selection["heads"]["base_gguf_sha256"],
        "selection_sha256": selection_sha256,
    }
    order_json_bytes = (json.dumps(order_document, separators=(",", ":")) + "\n").encode("utf-8")
    output_dir.mkdir(parents=True, exist_ok=False)
    _write_atomic(output_paths[0], order_bytes)
    _write_atomic(output_paths[1], order_json_bytes)
    _write_atomic(output_paths[2], calibration_bytes)
    return selection


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher-dir", type=Path, required=True)
    parser.add_argument("--q6-dir", type=Path, required=True)
    parser.add_argument("--q4-dir", type=Path, required=True)
    parser.add_argument("--extra-calibration", type=Path, nargs=3, action="append",
                        metavar=("TEACHER_DIR", "Q6_DIR", "Q4_DIR"),
                        help="additional aligned calibration panel; repeat for more panels")
    parser.add_argument("--heldout-dir", type=Path, action="append", required=True,
                        help="directory containing heldout *.ids.bfrows headers; repeatable")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="new directory for order.u32, order.json, and calibration.json")
    parser.add_argument("--selection", type=Path, required=True,
                        help="existing model selection.json input, read only and hashed")
    parser.add_argument("--q4-head", type=Path, required=True,
                        help="raw gamma/output.q4k head file")
    parser.add_argument("--base-gguf", type=Path, required=True,
                        help="base Q4_K_M GGUF file")
    parser.add_argument("--prefix", type=int, default=65536,
                        help="number of vocabulary rows assigned to Q6_K (default: 65536)")
    parser.add_argument("--max-swaps", type=int, default=2048,
                        help="maximum beneficial exchanges across the fixed prefix (default: 2048)")
    return parser


def main(argv=None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        selection = generate(
            teacher_dir=args.teacher_dir, q6_dir=args.q6_dir, q4_dir=args.q4_dir,
            heldout_dirs=args.heldout_dir, output_dir=args.output_dir,
            selection_path=args.selection, q4_head=args.q4_head, base_gguf=args.base_gguf,
            prefix=args.prefix, max_swaps=args.max_swaps,
            extra_calibration=args.extra_calibration or (),
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps({
        "records": selection["calibration_record_count"],
        "prefix": selection["prefix"],
        "swaps": selection["swaps_applied"],
        "bf16_hybrid_kl_mean": selection["bf16_kl_nats"]["hybrid_mean"],
        "order": str((args.output_dir / "order.u32").resolve()),
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
