#!/usr/bin/env python3
"""CPU-only replay of the Dory2 k46-tie score and page-map decisions."""

import argparse
import hashlib
import json
import math
import struct
import sys
from pathlib import Path

from p6_quality import index_rows, lines, parse, prompt_hash
from k6_pages import validate_tie_transitions


SLOTS = 9
HOT_ROWS = 1024
PAGE_ROWS = 64
HEADS_PER_PAGE = 8
VISIT_BYTES = (3 << 30) // 9 // 16384 * 16384 - 32768
REFERENCE_COLD = VISIT_BYTES - 1024 * 4096
REFERENCE_ENTRIES = (262144 - 1024) // 64 * HEADS_PER_PAGE


def float32(value):
    """Round a JSON number through the same Float32 storage as Metal readback."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("score is not numeric")
    try:
        result = struct.unpack("<f", struct.pack("<f", float(value)))[0]
    except (OverflowError, struct.error) as exc:
        raise ValueError("score is outside Float32 range") from exc
    if not math.isfinite(result) or result < 0:
        raise ValueError("score is not a finite non-negative Float32")
    return result


def f32_sub(left, right):
    """Perform a subtraction with Float32 result rounding."""
    try:
        return struct.unpack("<f", struct.pack("<f", left - right))[0]
    except (OverflowError, struct.error) as exc:
        raise ValueError("Float32 score subtraction overflowed") from exc


def score_pairs(raw, expected_entries, name):
    if not isinstance(raw, list) or len(raw) != expected_entries:
        raise ValueError(f"{name} score count does not match page entries")
    result = []
    for index, pair in enumerate(raw):
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError(f"{name} score {index} is not a two-value pair")
        try:
            result.append((float32(pair[0]), float32(pair[1])))
        except ValueError as exc:
            raise ValueError(f"{name} score {index}: {exc}") from exc
    return result


def read_probe_log(path):
    """Read probe JSON records while ignoring non-JSON run_safe wrapper lines."""
    records = []
    for line_number, line in enumerate(Path(path).read_text().splitlines(), 1):
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("[EXIT:") and not stripped.startswith("[EXIT: 0]"):
            raise ValueError(f"probe log line {line_number}: unsuccessful probe run")
        try:
            row = parse(stripped)
        except json.JSONDecodeError as exc:
            # run_safe emits human-readable status lines around the probe's
            # JSONL. A malformed object-looking line could instead be a lost
            # or damaged probe result, so keep that failure visible.
            if stripped.startswith("{"):
                raise ValueError(f"probe log line {line_number}: malformed JSON object") from exc
            continue
        if not isinstance(row, dict):
            raise ValueError(f"probe log line {line_number}: expected a JSON object")
        case = row.get("id")
        if not isinstance(case, str) or not case:
            raise ValueError(f"probe log line {line_number}: missing case id")
        if "tie_scores" not in row:
            raise ValueError(f"probe log line {line_number} ({case}): missing tie_scores")
        records.append(row)
    if not records:
        raise ValueError("probe log contains no tie-score records")
    return records


def page_quotas(cold, context):
    """Recompute K6PagePlan's entry and precision quotas from its byte bound."""
    if (type(cold) is not int or type(context) is not int or
            not 0 < cold < context <= 262144):
        raise ValueError("invalid cold/context dimensions")
    entries = (cold + PAGE_ROWS - 1) // PAGE_ROWS * HEADS_PER_PAGE
    exact = entries // 64
    hot = (context - cold + 3) // 4 * 16384
    limit = min(VISIT_BYTES - hot, REFERENCE_COLD * entries // REFERENCE_ENTRIES)
    extra = limit - entries * 9732
    if extra < 0:
        raise ValueError("dense suffix exceeds the K6 page budget")
    exact = min(exact, extra // 23040)
    six = min(entries - exact, (extra - exact * 23040) // 4096)
    return entries, exact, six


def relative_gap(left, right):
    denominator = max(abs(left), abs(right))
    if denominator == 0:
        return 0.0
    return abs(left - right) / denominator


def close_at_cutoff(left, right):
    """Mirror K6PagePlan.close? after its Float32-to-Float64 widening."""
    return (left - right) * 20.0 <= max(abs(left), abs(right))


def primary_route(primary, exact, six):
    entries = len(primary)
    order = sorted(range(entries), key=lambda index: (-primary[index][1], index))
    if six < entries - exact:
        rest = order[exact:]
        # Crystal performs this subtraction as Float32 before sorting.
        rest.sort(key=lambda index: (f32_sub(primary[index][1], primary[index][0]), index))
        order = order[:exact] + rest
    modes = [4] * entries
    for index in order[:exact]:
        modes[index] = 16
    for index in order[exact:exact + six]:
        modes[index] = 6
    return modes, order


def replay_slot(primary, early, exact, six):
    """Reconstruct baseline and tie maps for one logical KV slot."""
    if not primary or len(primary) != len(early):
        raise ValueError("primary and early score arrays must have equal nonzero length")
    entries = len(primary)
    if type(exact) is not int or type(six) is not int or min(exact, six) < 0 or exact + six > entries:
        raise ValueError("invalid precision cutoffs")
    primary = [(float32(pair[0]), float32(pair[1])) for pair in primary]
    early = [(float32(pair[0]), float32(pair[1])) for pair in early]
    baseline, order = primary_route(primary, exact, six)
    modes = baseline.copy()
    swaps = {"e4_e6": 0, "e6_e16": 0}
    gaps = []
    changed_entries = set()

    def swap(a, b, left_mode, right_mode, tier, gap):
        if a == b or a in changed_entries or b in changed_entries:
            raise ValueError("a page head changes more than once")
        if baseline[a] != left_mode or baseline[b] != right_mode:
            raise ValueError("tie replay crossed an original precision cutoff")
        changed_entries.update((a, b))
        modes[a], modes[b] = right_mode, left_mode
        swaps[tier] += 1
        gaps.append(gap)

    six_winners = order[exact:exact + six]
    if exact > 0:
        by_residual = sorted(six_winners, key=lambda index: (-primary[index][1], index))
        for distance in range(min(exact, six)):
            a = order[exact - distance - 1]
            b = by_residual[distance]
            left = primary[a][1]
            right = primary[b][1]
            if left < right:
                raise ValueError("FP16-to-K6 cutoff order is not descending")
            gap = relative_gap(left, right)
            if not close_at_cutoff(left, right):
                break
            if early[b][1] > early[a][1]:
                swap(a, b, 16, 6, "e6_e16", gap)

    low = exact + six
    for a in reversed(six_winners):
        if modes[a] != 6:
            continue
        if low >= entries:
            break
        b = order[low]
        left = f32_sub(primary[a][0], primary[a][1])
        right = f32_sub(primary[b][0], primary[b][1])
        if left < right:
            raise ValueError("K6-to-K4 cutoff order is not descending")
        gap = relative_gap(left, right)
        if not close_at_cutoff(left, right):
            break
        early_left = f32_sub(early[a][0], early[a][1])
        early_right = f32_sub(early[b][0], early[b][1])
        if early_right > early_left:
            swap(a, b, 6, 4, "e4_e6", gap)
        low += 1

    if {index for index, (before, after) in enumerate(zip(baseline, modes)) if before != after} != changed_entries:
        raise ValueError("tie replay changed an untracked page head")
    if any(gap > 0.05 + 1e-12 for gap in gaps):
        raise ValueError("a swapped score gap exceeds five percent")
    return baseline, modes, swaps, max(gaps, default=0.0)


def mode_digest(modes):
    payload = json.dumps(modes, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(payload).hexdigest()


def audit(probe_path, suite_dir):
    suite_dir = Path(suite_dir)
    records = read_probe_log(probe_path)
    samples = lines(suite_dir / "inputs.jsonl")
    if not samples:
        raise ValueError("suite inputs are empty")
    samples_by_id = {row["id"]: row for row in samples}
    if len(samples_by_id) != len(samples):
        raise ValueError("suite inputs have duplicate ids")
    out_rows = index_rows(samples, lines(suite_dir / "k46-out.jsonl"), "k46-out")
    tie_rows = index_rows(samples, lines(suite_dir / "k46-tie.jsonl"), "k46-tie")

    seen = set()
    swaps_by_tier = {"e4_e6": 0, "e6_e16": 0}
    max_gap = 0.0
    affected = set()
    visits = 0
    total_entries = 0
    for record in records:
        case = record["id"]
        if case in seen:
            raise ValueError(f"duplicate probe record for {case}")
        seen.add(case)
        if case not in samples_by_id or case not in out_rows or case not in tie_rows:
            raise ValueError(f"probe case {case} is absent from the suite arms")
        sample = samples_by_id[case]
        expected_digest = prompt_hash(sample["ids"])
        if record.get("prompt_sha256") != expected_digest:
            raise ValueError(f"{case}: probe prompt digest mismatch")
        out_row = out_rows[case]
        tie_row = tie_rows[case]
        if out_row["prompt_sha256"] != expected_digest or tie_row["prompt_sha256"] != expected_digest:
            raise ValueError(f"{case}: suite prompt digest mismatch")
        if sample.get("holdout") != 1:
            raise ValueError(f"{case}: tie-score replay requires holdout=1")

        masks = record.get("masks")
        if not isinstance(masks, dict):
            raise ValueError(f"{case}: missing probe mask digests")
        for arm, row in (("k46-out", out_row), ("k46-tie", tie_row)):
            if masks.get(arm) != mode_digest(row["page_modes"]):
                raise ValueError(f"{case}: logged {arm} mask digest differs from suite")

        cold = len(sample["ids"]) - HOT_ROWS
        context = len(sample["ids"]) + sample["max_new"] - 1
        entries, exact, six = page_quotas(cold, context)
        raw_slots = record["tie_scores"]
        if not isinstance(raw_slots, list) or len(raw_slots) != SLOTS:
            raise ValueError(f"{case}: expected exactly {SLOTS} tie-score slots")
        by_slot = {}
        for raw_slot in raw_slots:
            if not isinstance(raw_slot, dict) or type(raw_slot.get("slot")) is not int:
                raise ValueError(f"{case}: malformed tie-score slot")
            slot = raw_slot["slot"]
            if slot not in range(SLOTS) or slot in by_slot:
                raise ValueError(f"{case}: duplicate or invalid tie-score slot")
            primary = score_pairs(raw_slot.get("primary"), entries, f"{case} slot {slot} primary")
            early = score_pairs(raw_slot.get("early"), entries, f"{case} slot {slot} early")
            by_slot[slot] = (primary, early)
        if set(by_slot) != set(range(SLOTS)):
            raise ValueError(f"{case}: tie-score slots are incomplete")

        for slot in range(SLOTS):
            primary, early = by_slot[slot]
            baseline, reconstructed_tie, slot_swaps, slot_gap = replay_slot(primary, early, exact, six)
            if baseline != out_row["page_modes"][slot]:
                raise ValueError(f"{case} slot {slot}: reconstructed k46-out mask differs from suite")
            if reconstructed_tie != tie_row["page_modes"][slot]:
                raise ValueError(f"{case} slot {slot}: reconstructed k46-tie mask differs from suite")
            validate_tie_transitions([baseline], [reconstructed_tie])
            for tier, count in slot_swaps.items():
                swaps_by_tier[tier] += count
            if slot_gap > max_gap:
                max_gap = slot_gap
            if sum(slot_swaps.values()):
                affected.add(case)
            visits += 1
            total_entries += entries

    return {
        "prompts": len(records),
        "visits": visits,
        "total_entries": total_entries,
        "swaps_by_tier": swaps_by_tier,
        "maximum_relative_swapped_gap": max_gap,
        "affected_prompts": sorted(affected),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe_log", type=Path)
    parser.add_argument("suite_dir", type=Path)
    args = parser.parse_args(argv)
    try:
        result = audit(args.probe_log, args.suite_dir)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}, separators=(",", ":")), file=sys.stderr)
        return 2
    print(json.dumps(result, separators=(",", ":"), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
