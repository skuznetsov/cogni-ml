"""Materialize a physical-layer selection of existing GDP V Q4_K banks.

The omitted physical IDs keep the runtime's Q6_K weights. A selected ID covers
every logical visit. Banks must describe the complete 4B Q6_K GDP V experiment.
The runtime independently checks the source hashes against the actual GGUF.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import sys

import numpy as np

import gdp_v_policy as policy_rules

# The 4B Q4_K_M source used by this experiment has 13 Q6_K GDP V tensors.
# The logical indices follow the two-loop layout in src/ml/models/dory2/layout.cr.
VISITS = ((0, 0), (2, 2), (4, 4), (9, 9), (14, 14), (25, 25),
          (30, 30), (35, 35), (14, 38), (25, 49), (30, 54), (35, 59),
          (41, 65), (44, 68), (46, 70), (48, 72), (50, 74))
PHYSICAL = tuple(sorted({physical for physical, _ in VISITS}))
Q4_BYTES = 15_925_248
Q6_BYTES = 23_224_320
BLOCK_BYTES = 144
SHA256 = re.compile(r"[0-9a-f]{64}\Z")
LABEL = re.compile(r"[a-zA-Z][a-zA-Z0-9_-]*\Z")
POLICY_ID = re.compile(r"p[0-9a-f]{16}\Z")
MAX_MANIFEST = 1024 * 1024


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"duplicate JSON key {key}")
        result[key] = value
    return result


@contextmanager
def regular_file(path):
    # O_NONBLOCK also prevents a substituted FIFO from hanging the process.
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as f:
        require(stat.S_ISREG(os.fstat(f.fileno()).st_mode), f"not a regular file: {path}")
        yield f


def checked_payload(path, expected_hash, destination=None):
    """Hash and check Q4_K block metadata, optionally copying the same bytes."""
    h = hashlib.sha256()
    total = 0
    # Read a whole number of Q4_K blocks, including on the final read.
    with regular_file(path) as f:
        require(os.fstat(f.fileno()).st_size == Q4_BYTES, f"wrong payload size: {path}")
        while chunk := f.read(BLOCK_BYTES * 8192):
            require(len(chunk) % BLOCK_BYTES == 0, f"incomplete Q4_K block: {path}")
            blocks = np.frombuffer(chunk, dtype=np.uint8).reshape(-1, BLOCK_BYTES)
            # IEEE binary16 d and dmin must be finite.
            require(not np.any((blocks[:, 1] & 0x7c) == 0x7c) and
                    not np.any((blocks[:, 3] & 0x7c) == 0x7c),
                    f"nonfinite Q4_K metadata: {path}")
            h.update(chunk)
            total += len(chunk)
            if destination is not None:
                destination.write(chunk)
    require(total == Q4_BYTES and h.hexdigest() == expected_hash,
            f"payload hash mismatch: {path}")


def make_manifest(sources, payloads, selected):
    tensors = []
    for physical in PHYSICAL:
        if physical not in selected:
            continue
        tensors.append({
            "physical_id": physical, "name": f"blk.{physical}.attn_v.weight",
            "shape": [3072, 9216],
            "visit_count": sum(p == physical for p, _ in VISITS),
            "source": {"type": "Q6_K", "nbytes": Q6_BYTES, "sha256": sources[physical]},
            "payload": {"file": f"{physical}.q4", "type": "Q4_K", "nbytes": Q4_BYTES,
                        "sha256": payloads[physical]},
        })
    return {"schema": "dory2-gdp-v-q4k-ac", "version": 1, "loops": 2,
            "cache_mode": "per_loop",
            "visits": [[p, v] for p, v in VISITS if p in selected],
            "tensors": tensors}


def read_bank(root):
    require(not root.is_symlink() and root.is_dir(), f"invalid bank directory: {root}")
    root = root.resolve()
    with regular_file(root / "manifest.json") as f:
        raw = f.read(MAX_MANIFEST + 1)
    require(len(raw) <= MAX_MANIFEST, f"oversized manifest: {root}")
    doc = json.loads(raw, object_pairs_hook=unique_object)
    require(isinstance(doc, dict) and isinstance(doc.get("tensors"), list),
            f"invalid manifest: {root}")
    sources, payloads = {}, {}
    for t in doc["tensors"]:
        require(isinstance(t, dict), f"invalid tensor: {root}")
        p = t.get("physical_id")
        require(type(p) is int and p in PHYSICAL and p not in sources,
                f"duplicate or unknown physical ID in {root}: {p}")
        try:
            src, payload = t["source"]["sha256"], t["payload"]["sha256"]
        except (KeyError, TypeError):
            raise ValueError(f"invalid tensor hashes: {root}") from None
        require(isinstance(src, str) and SHA256.fullmatch(src) and
                isinstance(payload, str) and SHA256.fullmatch(payload),
                f"invalid tensor hashes: {root}")
        sources[p], payloads[p] = src, payload
    require(set(sources) == set(PHYSICAL), f"missing physical IDs: {root}")
    expected = make_manifest(sources, payloads, set(PHYSICAL))
    # Comparing serialized JSON also distinguishes booleans from integers.
    require(json.dumps(doc, sort_keys=True) == json.dumps(expected, sort_keys=True),
            f"invalid manifest layout, visits or metadata: {root}")
    for p in PHYSICAL:
        checked_payload(root / f"{p}.q4", payloads[p])
    return root, sources, payloads


def parse_bank(value):
    label, sep, path = value.partition("=")
    if not sep or not LABEL.fullmatch(label) or not path:
        raise argparse.ArgumentTypeError("expected LABEL=DIR")
    return label, Path(path)


def parse_selection(value):
    label, sep, ids = value.partition("=")
    if not sep or not LABEL.fullmatch(label) or not re.fullmatch(r"[0-9]+(?:,[0-9]+)*", ids):
        raise argparse.ArgumentTypeError("expected LABEL=ID,ID,...")
    return label, [int(i) for i in ids.split(",")]


def read_json_file(path, label):
    with regular_file(path) as f:
        raw = f.read(MAX_MANIFEST + 1)
    require(len(raw) <= MAX_MANIFEST, f"oversized {label}")

    def invalid_number(value):
        raise ValueError(f"invalid JSON number: {value}")

    return json.loads(raw, object_pairs_hook=unique_object, parse_constant=invalid_number)


def policy_selections(path, probe_path=None):
    """Check a select() result against the same complete layout used for banks.

    The policy ID also binds the probe identity, which is absent from this
    result. Its hash cannot be recomputed from the selection alone.
    """
    doc = read_json_file(path, "policy selection")
    policy_rules.keys(doc, ("version", "format", "policy", "scores", "native", "six", "checks"), "selection")
    require(type(doc["version"]) is int and doc["version"] == 1 and doc["format"] == "overlay",
            "selection must be a version 1 overlay")
    native = policy_rules.metric(doc["native"])
    policy_rules.metric(doc["six"])
    scores = policy_rules.metric(doc["scores"])
    checks = doc["checks"]
    require(isinstance(checks, list) and 1 <= len(checks) <= policy_rules.MAX_POLICIES,
            "missing or excessive policy checks")
    checked = {}
    for check in checks:
        policy_rules.keys(check, ("id", "scores", "accepted"), "policy check")
        pid = check["id"]
        require(isinstance(pid, str) and POLICY_ID.fullmatch(pid) and pid not in checked,
                "invalid or duplicate checked policy ID")
        score = policy_rules.metric(check["scores"])
        accepted = score[0] < native[0] and score[1] >= native[1]
        require(type(check["accepted"]) is bool and check["accepted"] == accepted,
                "policy acceptance disagrees with scores")
        checked[pid] = score, accepted
    chosen = doc["policy"]
    policy_rules.keys(chosen, ("id", "choices", "saved_visit_bytes", "saved_storage_bytes", "predicted"),
                      "policy")
    pid = chosen["id"]
    require(isinstance(pid, str) and pid in checked and checked[pid] == (scores, True),
            "chosen policy must have matching accepted scores")
    predicted = chosen["predicted"]
    policy_rules.keys(predicted, ("kl", "top1"), "prediction")
    require(all(type(x) in (int, float) and math.isfinite(x) for x in predicted.values()),
            "invalid predicted metric")
    choices = chosen["choices"]
    require(isinstance(choices, list) and choices, "empty policy choices")
    selected, by_variant = set(), {}
    for choice in choices:
        policy_rules.keys(choice, ("physical_id", "variant", "visits"), "choice")
        p, variant = choice["physical_id"], choice["variant"]
        require(type(p) is int and p in PHYSICAL and p not in selected,
                "unknown or duplicate policy physical ID")
        require(variant in policy_rules.VARIANTS, "unknown policy variant")
        expected = [v for physical, v in VISITS if physical == p]
        require(json.dumps(choice["visits"]) == json.dumps(expected),
                f"policy visits disagree for physical ID {p}")
        selected.add(p)
        by_variant.setdefault(variant, []).append(p)
    require([c["physical_id"] for c in choices] == sorted(selected), "unordered policy choices")
    saved = Q6_BYTES - Q4_BYTES
    visits = sum(physical in selected for physical, _ in VISITS)
    require(type(chosen["saved_visit_bytes"]) is int and chosen["saved_visit_bytes"] == saved * visits
            and type(chosen["saved_storage_bytes"]) is int
            and chosen["saved_storage_bytes"] == saved * len(selected), "policy savings mismatch")
    if probe_path is not None:
        probe = read_json_file(probe_path, "policy probe")
        layers, *_ = policy_rules.validate_input(probe)
        require(set(layers) == set(PHYSICAL) and all(
            layers[p]["visits"] == [v for i, v in VISITS if i == p] for p in PHYSICAL),
            "policy probe layout mismatch")
        candidates = policy_rules.shortlist(probe, len(checks))["policies"]
        require([p["id"] for p in candidates] == [c["id"] for c in checks],
                "checked IDs disagree with probe shortlist")
        by_id = {p["id"]: p for p in candidates}
        require(pid in by_id and policy_rules.canonical(chosen) == policy_rules.canonical(by_id[pid]),
                "chosen policy disagrees with probe shortlist")
        accepted = [p for p in candidates if checked[p["id"]][1]]
        winner = min(accepted, key=lambda p: (-p["saved_visit_bytes"], -checked[p["id"]][0][1],
                                              checked[p["id"]][0][0], p["id"]))
        require(winner["id"] == pid, "chosen policy disagrees with selection ranking")
    return list(by_variant.items())


def materialize(banks, selections, output):
    require(banks, "at least one bank is required")
    paths = {}
    for label, path in banks:
        require(isinstance(label, str) and LABEL.fullmatch(label), f"invalid bank label: {label}")
        require(label not in paths, f"duplicate bank label: {label}")
        paths[label] = path
    chosen = {}
    selected_labels = set()
    for label, ids in selections:
        require(label in paths and label not in selected_labels, f"unknown or repeated selection: {label}")
        require(ids, f"empty selection: {label}")
        selected_labels.add(label)
        for p in ids:
            require(type(p) is int and p in PHYSICAL and p not in chosen,
                    f"unknown or duplicate physical ID: {p}")
            chosen[p] = label
    require(chosen, "empty selection is not a runtime-loadable overlay")
    # Validate all banks before creating the output, including unselected files.
    loaded = {}
    sources = None
    for label, path in paths.items():
        root, src, hashes = read_bank(path)
        if sources is None:
            sources = src
        else:
            require(src == sources, f"Q6_K source hash mismatch in bank {label}")
        loaded[label] = root, hashes
    target = output.resolve()
    require(all(target != root and root not in target.parents for root, _ in loaded.values()),
            "output must be outside all banks")
    # mkdir and every file use exclusive creation. Existing output is never replaced.
    output.mkdir(mode=0o700)
    created = []
    try:
        hashes = {}
        for p, label in sorted(chosen.items()):
            root, bank_hashes = loaded[label]
            path = output / f"{p}.q4"
            with path.open("xb") as f:
                created.append(path)
                checked_payload(root / path.name, bank_hashes[p], f)
            hashes[p] = bank_hashes[p]
        path = output / "manifest.json"
        with path.open("x") as f:
            created.append(path)
            json.dump(make_manifest(sources, hashes, set(chosen)), f, indent=2, allow_nan=False)
            f.write("\n")
    except BaseException:
        # Remove only paths created by this invocation, then its empty directory.
        for path in reversed(created):
            path.unlink(missing_ok=True)
        output.rmdir()
        raise
    return {"output": str(output), "selected": {label: sorted(p for p, l in chosen.items() if l == label)
                                                  for label in paths if label in selected_labels},
            "q6_fallback": sorted(set(PHYSICAL) - set(chosen))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", action="append", type=parse_bank, required=True, metavar="LABEL=DIR")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--select", action="append", type=parse_selection, metavar="LABEL=ID,ID,...")
    selection.add_argument("--policy", type=Path, metavar="SELECTION_JSON",
                           help="validated overlay result from gdp_v_policy.py select")
    parser.add_argument("--policy-probe", type=Path, metavar="PROBE_JSON",
                        help="recompute the policy shortlist and verify the selected choices")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.policy_probe and not args.policy:
        parser.error("--policy-probe requires --policy")
    try:
        selections = policy_selections(args.policy, args.policy_probe) if args.policy else args.select
        if args.policy:
            require(all(label in ("plain", "fit") for label, _ in args.bank),
                    "policy banks must be labelled plain or fit")
        print(json.dumps(materialize(args.bank, selections, args.output), sort_keys=True))
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as error:
        print(f"gdp_v_mix: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
