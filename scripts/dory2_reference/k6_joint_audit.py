#!/usr/bin/env python3
"""CPU-only audit of Dory2 joint and split probe maps and head rollback."""

import argparse
import hashlib
import json
import math
import struct
from pathlib import Path

from p6_quality import index_rows, lines, parse, prompt_hash


SLOTS = 9
PAGE_ROWS = 64
HEADS_PER_PAGE = 8
VISIT_BYTES = (3 << 30) // 9 // 16384 * 16384 - 32768
REFERENCE_COLD = VISIT_BYTES - 1024 * 4096
REFERENCE_ENTRIES = (262144 - 1024) // PAGE_ROWS * HEADS_PER_PAGE


def float32(value, name="score"):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} is not numeric")
    try:
        result = struct.unpack("<f", struct.pack("<f", float(value)))[0]
    except (OverflowError, struct.error) as exc:
        raise ValueError(f"{name} is outside Float32 range") from exc
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{name} is not a finite non-negative Float32")
    return result


def f32_sub(left, right):
    """Round the output-score marginal like Crystal's Float32 subtraction."""
    try:
        result = struct.unpack("<f", struct.pack("<f", left - right))[0]
    except (OverflowError, struct.error) as exc:
        raise ValueError("Float32 output-score subtraction overflowed") from exc
    if not math.isfinite(result):
        raise ValueError("Float32 output-score subtraction is not finite")
    return result


def page_quotas(cold, context):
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


def joint_scratch_bytes(cold, visible):
    """Recompute the Metal workspace bound per visit, excluding borrowed views."""
    pages = (visible + PAGE_ROWS - 1) // PAGE_ROWS
    cold_pages = (cold + PAGE_ROWS - 1) // PAGE_ROWS
    entries = cold_pages * HEADS_PER_PAGE
    # A tile has 8 queries and four 33-float4 states per visible page.
    states = 8 * pages * 4 * 33 * 16
    # Three-mode replacement scoring bounds the two-mode output scorer
    # and the head reduction for every nonempty cold prefix. The later
    # block has at least as many visible pages as the earlier block.
    gains = 8 * 24 * cold_pages * 3 * 4
    return states + entries + gains + entries * 3 * 4 + 4


def score_pairs(raw, entries, name):
    if not isinstance(raw, list) or len(raw) != entries:
        raise ValueError(f"{name} score count does not match page entries")
    result = []
    for index, pair in enumerate(raw):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"{name} score {index} is not a pair")
        result.append((float32(pair[0], name), float32(pair[1], name)))
    return result


def mixed_scores(raw, entries):
    if not isinstance(raw, list) or len(raw) != entries:
        raise ValueError("mixed score count does not match page entries")
    result = []
    for index, triple in enumerate(raw):
        if not isinstance(triple, (list, tuple)) or len(triple) != 3:
            raise ValueError(f"mixed score {index} is not a triple")
        result.append(tuple(float32(value, f"mixed score {index}") for value in triple))
    return result


def mode_map(raw, entries, name):
    if (not isinstance(raw, list) or len(raw) != entries or
            any(type(mode) is not int or mode not in (4, 6, 16) for mode in raw)):
        raise ValueError(f"{name} map has invalid modes or length")
    return raw


def mode_digest(modes):
    payload = json.dumps(modes, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(payload).hexdigest()


def route_seed(primary, exact, six):
    entries = len(primary)
    order = sorted(range(entries), key=lambda index: (-primary[index][1], index))
    if six < entries - exact:
        rest = order[exact:]
        rest.sort(key=lambda index: (f32_sub(primary[index][1], primary[index][0]), index))
        order = order[:exact] + rest
    modes = [4] * entries
    for index in order[:exact]:
        modes[index] = 16
    for index in order[exact:exact + six]:
        modes[index] = 6
    return modes


def head_quota(modes, head):
    selected = modes[head::HEADS_PER_PAGE]
    return selected.count(16), selected.count(6), selected.count(4)


def joint_proposal(seed, costs):
    if len(seed) != len(costs) or len(seed) == 0 or len(seed) % HEADS_PER_PAGE:
        raise ValueError("joint proposal arrays have inconsistent shape")
    proposal = [4] * len(seed)
    for head in range(HEADS_PER_PAGE):
        indices = list(range(head, len(seed), HEADS_PER_PAGE))
        exact_quota, six_quota, _ = head_quota(seed, head)
        exact = sorted(indices, key=lambda index: (
            -(float(costs[index][1]) - float(costs[index][2])),
            0 if seed[index] == 16 else 1,
            index,
        ))[:exact_quota]
        for index in exact:
            proposal[index] = 16
        remaining = [index for index in indices if proposal[index] != 16]
        six = sorted(remaining, key=lambda index: (
            -(float(costs[index][0]) - float(costs[index][1])),
            0 if seed[index] == 6 else 1,
            index,
        ))[:six_quota]
        for index in six:
            proposal[index] = 6
    return proposal


def joint_accept(seed, proposal, errors):
    if (len(seed) != len(proposal) or len(seed) == 0 or
            len(seed) % HEADS_PER_PAGE or len(errors) != HEADS_PER_PAGE):
        raise ValueError("joint acceptance arrays have inconsistent shape")
    accepted = seed.copy()
    for head, (seed_sse, proposal_sse) in enumerate(errors):
        if proposal_sse < seed_sse:
            for index in range(head, len(seed), HEADS_PER_PAGE):
                accepted[index] = proposal[index]
    return accepted


def _read_probe(path):
    records = []
    for line_number, text in enumerate(Path(path).read_text().splitlines(), 1):
        text = text.strip()
        if not text:
            continue
        if text.startswith("[EXIT:") and not text.startswith("[EXIT: 0]"):
            raise ValueError(f"probe log line {line_number}: unsuccessful probe run")
        try:
            row = parse(text)
        except json.JSONDecodeError as exc:
            if text.startswith("{"):
                raise ValueError(f"probe log line {line_number}: malformed JSON object") from exc
            continue
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]:
            raise ValueError(f"probe log line {line_number}: expected a record with id")
        if "joint" not in row or "masks" not in row or "held_out" not in row:
            raise ValueError(f"probe log line {line_number} ({row['id']}): missing joint summary")
        records.append(row)
    if not records:
        raise ValueError("probe log contains no joint records")
    return records


def _read_scores(path):
    rows = []
    for line_number, text in enumerate(Path(path).read_text().splitlines(), 1):
        if not text.strip():
            continue
        try:
            row = parse(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"joint score line {line_number}: malformed JSON") from exc
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]:
            raise ValueError(f"joint score line {line_number}: expected a record with id")
        rows.append(row)
    if not rows:
        raise ValueError("joint score file is empty")
    return rows


def _validate_slot(detail, summary, baseline, entries, exact, six, case):
    if not isinstance(detail, dict) or not isinstance(summary, dict):
        raise ValueError(f"{case}: malformed joint slot record")
    slot = detail.get("slot")
    if type(slot) is not int or not 0 <= slot < SLOTS or summary.get("slot") != slot:
        raise ValueError(f"{case}: invalid or unmatched slot")
    seed = mode_map(detail.get("seed_modes"), entries, f"{case} slot {slot} seed")
    proposal = mode_map(detail.get("proposal_modes"), entries, f"{case} slot {slot} proposal")
    accepted = mode_map(detail.get("accepted_modes"), entries, f"{case} slot {slot} accepted")
    expected_seed = route_seed(score_pairs(detail.get("original_output_scores"), entries,
                                           f"{case} slot {slot} output"), exact, six)
    if seed != expected_seed or seed != baseline:
        raise ValueError(f"{case} slot {slot}: seed map does not match k46-out ranking")
    for head in range(HEADS_PER_PAGE):
        if head_quota(seed, head) != head_quota(proposal, head):
            raise ValueError(f"{case} slot {slot}: proposal changed KV head {head} quota")
        if head_quota(seed, head) != head_quota(accepted, head):
            raise ValueError(f"{case} slot {slot}: accepted map changed KV head {head} quota")
    costs = mixed_scores(detail.get("raw_mixed_costs"), entries)
    expected_proposal = joint_proposal(seed, costs)
    if proposal != expected_proposal:
        raise ValueError(f"{case} slot {slot}: proposal differs from CPU mixed-cost ranking")

    raw_errors = detail.get("head_sse")
    if not isinstance(raw_errors, list) or len(raw_errors) != HEADS_PER_PAGE:
        raise ValueError(f"{case} slot {slot}: expected eight per-head SSE pairs")
    errors = []
    for head, pair in enumerate(raw_errors):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"{case} slot {slot} head {head}: invalid SSE pair")
        errors.append((float32(pair[0], "seed SSE"), float32(pair[1], "proposal SSE")))
    expected_accepted = joint_accept(seed, proposal, errors)
    if accepted != expected_accepted:
        raise ValueError(f"{case} slot {slot}: non-improving head did not roll back")

    seed_hash = mode_digest(seed)
    proposal_hash = mode_digest(proposal)
    accepted_hash = mode_digest(accepted)
    if (summary.get("seed_sha256") != seed_hash or
            summary.get("proposal_sha256") != proposal_hash or
            summary.get("accepted_sha256") != accepted_hash):
        raise ValueError(f"{case} slot {slot}: compact joint map digest mismatch")
    head_sse = summary.get("head_sse")
    if not isinstance(head_sse, list) or len(head_sse) != HEADS_PER_PAGE:
        raise ValueError(f"{case} slot {slot}: compact SSE summary has wrong head count")
    for head, pair in enumerate(errors):
        item = head_sse[head]
        improved = pair[1] < pair[0]
        after = pair[1] if improved else pair[0]
        if not isinstance(item, dict):
            raise ValueError(f"{case} slot {slot} head {head}: malformed compact SSE row")
        before = float32(item.get("before"), "summary seed SSE")
        proposed = float32(item.get("proposal"), "summary proposal SSE")
        reported_after = float32(item.get("after"), "summary accepted SSE")
        if (item.get("head") != head or before != pair[0] or proposed != pair[1] or
                reported_after != after or
                item.get("accepted") is not improved):
            raise ValueError(f"{case} slot {slot} head {head}: compact SSE decision mismatch")

    # An additive approximation ignores the interaction between simultaneous
    # moves. Count strict sign reversals separately from ties and unchanged maps.
    tier = {4: 0, 6: 1, 16: 2}
    inversions = 0
    changed_proposals = 0
    unchanged_rejections = 0
    for head, (seed_sse, proposal_sse) in enumerate(errors):
        if proposal[head::HEADS_PER_PAGE] == seed[head::HEADS_PER_PAGE]:
            if proposal_sse != seed_sse:
                raise ValueError(f"{case} slot {slot} head {head}: identical maps have different SSE")
            unchanged_rejections += 1
            continue
        if proposal_sse > seed_sse:
            additive_gain = math.fsum(costs[i][tier[seed[i]]] - costs[i][tier[proposal[i]]]
                                      for i in range(head, entries, HEADS_PER_PAGE))
            inversions += int(additive_gain > 0)
        if proposal_sse >= seed_sse:
            changed_proposals += 1

    return {
        "slot": slot,
        "seed_modes": seed,
        "proposal_modes": proposal,
        "accepted_modes": accepted,
        "improved_heads": sum(proposal_sse < seed_sse for seed_sse, proposal_sse in errors),
        "rolled_back_heads": sum(proposal_sse >= seed_sse for seed_sse, proposal_sse in errors),
        "additive_gain_joint_loss": inversions,
        "rolled_back_changed_proposals": changed_proposals,
        "rolled_back_unchanged_maps": unchanged_rejections,
    }


def audit_record(probe, detail, sample, baseline_row):
    case = sample["id"]
    ids = sample["ids"]
    cold = len(ids) - 1024
    context = len(ids) + sample["max_new"] - 1
    entries, exact, six = page_quotas(cold, context)
    expected_hash = prompt_hash(ids)
    if probe.get("prompt_sha256") != expected_hash or detail.get("prompt_sha256") != expected_hash:
        raise ValueError(f"{case}: prompt digest mismatch")
    if detail.get("cold_rows") != cold or detail.get("context") != context:
        raise ValueError(f"{case}: joint score dimensions differ from the suite")
    if (type(detail.get("scratch_bytes_per_slot")) is not int or
            detail["scratch_bytes_per_slot"] != joint_scratch_bytes(cold, len(ids) - 1)):
        raise ValueError(f"{case}: invalid joint scratch byte count")
    baseline_slots = baseline_row.get("page_modes")
    if not isinstance(baseline_slots, list) or len(baseline_slots) != SLOTS:
        raise ValueError(f"{case}: k46-out suite row has invalid page maps")
    summary = probe.get("joint")
    slots = detail.get("slots")
    if not isinstance(summary, list) or len(summary) != SLOTS or not isinstance(slots, list) or len(slots) != SLOTS:
        raise ValueError(f"{case}: expected nine joint slot records")
    if [row.get("slot") for row in summary] != list(range(SLOTS)) or [row.get("slot") for row in slots] != list(range(SLOTS)):
        raise ValueError(f"{case}: joint slots are missing, reordered, or duplicated")
    checked = [_validate_slot(row, summary[row["slot"]], baseline_slots[row["slot"]],
                              entries, exact, six, case) for row in slots]
    accepted_slots = [row["accepted_modes"] for row in checked]
    all_16_slots = [[16] * entries for _ in range(SLOTS)]
    if probe["masks"].get("all-16") != mode_digest(all_16_slots):
        raise ValueError(f"{case}: all-16 mask digest mismatch")
    if probe["masks"].get("k46-out") != mode_digest(baseline_slots):
        raise ValueError(f"{case}: k46-out mask digest mismatch")
    if probe["masks"].get("k46-joint") != mode_digest(accepted_slots):
        raise ValueError(f"{case}: k46-joint mask digest mismatch")
    return checked


def _validate_split_metadata(row, query_end, case, where):
    if not isinstance(row, dict) or row.get("mode") != "split":
        raise ValueError(f"{case}: missing split mode or metadata in {where}")
    for key in ("query_span", "early_query_span", "early_query_rows", "query_end"):
        if type(row.get(key)) is not int:
            raise ValueError(f"{case}: split {where} {key} is not an integer")
    expected = {
        "query_span": 8,
        "early_query_span": 8,
        "early_query_rows": 8,
        "query_end": query_end,
        "early_query_range": [query_end - 16, query_end - 8],
        "validation_query_range": [query_end - 8, query_end],
        "output_scores_query_range": [query_end - 16, query_end - 8],
        "joint_scores_query_range": [query_end - 16, query_end - 8],
        "joint_errors_query_range": [query_end - 8, query_end],
    }
    for key, value in expected.items():
        actual = row.get(key)
        if key.endswith("_range") and (
                not isinstance(actual, list) or len(actual) != 2 or
                any(type(position) is not int for position in actual)):
            raise ValueError(f"{case}: split {where} {key} is not a pair of integer boundaries")
        if actual != value:
            raise ValueError(f"{case}: split {where} {key} does not match causal query boundary")


def _split_errors(raw, case, slot, phase):
    if not isinstance(raw, list) or len(raw) != HEADS_PER_PAGE:
        raise ValueError(f"{case} slot {slot}: expected eight {phase} SSE pairs")
    errors = []
    for head, pair in enumerate(raw):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"{case} slot {slot} head {head}: invalid {phase} SSE pair")
        errors.append((float32(pair[0], f"{phase} seed SSE"),
                       float32(pair[1], f"{phase} proposal SSE")))
    return errors


def _check_split_summary(summary, errors, case, slot, phase):
    rows = summary.get("head_sse")
    if not isinstance(rows, list) or len(rows) != HEADS_PER_PAGE:
        raise ValueError(f"{case} slot {slot}: compact {phase} SSE summary has wrong head count")
    for head, pair in enumerate(errors):
        item = rows[head]
        improved = pair[1] < pair[0]
        after = pair[1] if improved else pair[0]
        if not isinstance(item, dict):
            raise ValueError(f"{case} slot {slot} head {head}: malformed compact {phase} SSE row")
        before = float32(item.get("before"), f"summary {phase} seed SSE")
        proposed = float32(item.get("proposal"), f"summary {phase} proposal SSE")
        reported_after = float32(item.get("after"), f"summary {phase} accepted SSE")
        if (type(item.get("head")) is not int or item["head"] != head or
                before != pair[0] or proposed != pair[1] or
                reported_after != after or item.get("accepted") is not improved):
            raise ValueError(f"{case} slot {slot} head {head}: compact {phase} SSE decision mismatch")


def _validate_split_slot(detail, summary, entries, exact, six, case):
    if not isinstance(detail, dict) or not isinstance(summary, dict):
        raise ValueError(f"{case}: malformed split slot record")
    slot = detail.get("slot")
    if (type(slot) is not int or not 0 <= slot < SLOTS or
            type(summary.get("slot")) is not int or summary["slot"] != slot):
        raise ValueError(f"{case}: invalid or unmatched split slot")
    seed = mode_map(detail.get("seed_modes"), entries, f"{case} slot {slot} early seed")
    proposal = mode_map(detail.get("proposal_modes"), entries, f"{case} slot {slot} early proposal")
    accepted = mode_map(detail.get("accepted_modes"), entries, f"{case} slot {slot} final accepted")
    early_accepted = mode_map(detail.get("early_accepted_modes"), entries,
                              f"{case} slot {slot} early accepted")
    expected_seed = route_seed(score_pairs(detail.get("original_output_scores"), entries,
                                           f"{case} slot {slot} early output"), exact, six)
    if seed != expected_seed:
        raise ValueError(f"{case} slot {slot}: early seed map does not match early output-score ranking")
    for head in range(HEADS_PER_PAGE):
        quota = head_quota(seed, head)
        if (quota != head_quota(proposal, head) or quota != head_quota(accepted, head) or
                quota != head_quota(early_accepted, head)):
            raise ValueError(f"{case} slot {slot}: split map changed KV head {head} quota")
    costs = mixed_scores(detail.get("raw_mixed_costs"), entries)
    expected_proposal = joint_proposal(seed, costs)
    if proposal != expected_proposal:
        raise ValueError(f"{case} slot {slot}: split proposal differs from early mixed-cost ranking")

    final_errors = _split_errors(detail.get("head_sse"), case, slot, "final-block")
    early_errors = _split_errors(detail.get("early_head_sse"), case, slot, "early-block")
    expected_accepted = joint_accept(seed, proposal, final_errors)
    if accepted != expected_accepted:
        raise ValueError(f"{case} slot {slot}: final non-improving head did not roll back")
    expected_early_accepted = joint_accept(seed, proposal, early_errors)
    if early_accepted != expected_early_accepted:
        raise ValueError(f"{case} slot {slot}: early non-improving head did not roll back")

    hashes = {
        "seed_sha256": mode_digest(seed),
        "proposal_sha256": mode_digest(proposal),
        "accepted_sha256": mode_digest(accepted),
        "early_accepted_sha256": mode_digest(early_accepted),
    }
    if any(summary.get(key) != value for key, value in hashes.items()):
        raise ValueError(f"{case} slot {slot}: compact split map digest mismatch")
    _check_split_summary(summary, final_errors, case, slot, "final-block")

    tier = {4: 0, 6: 1, 16: 2}
    inversions = changed_rejections = unchanged_rejections = 0
    for head, (seed_sse, proposal_sse) in enumerate(final_errors):
        head_seed = seed[head::HEADS_PER_PAGE]
        head_proposal = proposal[head::HEADS_PER_PAGE]
        if head_proposal == head_seed:
            if proposal_sse != seed_sse:
                raise ValueError(f"{case} slot {slot} head {head}: identical final maps have different SSE")
            unchanged_rejections += 1
            continue
        if proposal_sse > seed_sse:
            additive_gain = math.fsum(costs[i][tier[seed[i]]] - costs[i][tier[proposal[i]]]
                                      for i in range(head, entries, HEADS_PER_PAGE))
            inversions += int(additive_gain > 0)
        if proposal_sse >= seed_sse:
            changed_rejections += 1
    for head, (seed_sse, proposal_sse) in enumerate(early_errors):
        if proposal[head::HEADS_PER_PAGE] == seed[head::HEADS_PER_PAGE] and proposal_sse != seed_sse:
            raise ValueError(f"{case} slot {slot} head {head}: identical early maps have different SSE")
    return {
        "slot": slot,
        "seed_modes": seed,
        "proposal_modes": proposal,
        "accepted_modes": accepted,
        "early_accepted_modes": early_accepted,
        "improved_heads": sum(proposal_sse < seed_sse for seed_sse, proposal_sse in final_errors),
        "early_improved_heads": sum(proposal_sse < seed_sse for seed_sse, proposal_sse in early_errors),
        "rolled_back_heads": sum(proposal_sse >= seed_sse for seed_sse, proposal_sse in final_errors),
        "additive_gain_joint_loss": inversions,
        "rolled_back_changed_proposals": changed_rejections,
        "rolled_back_unchanged_maps": unchanged_rejections,
    }


def held_out_sums(probe, decisions, *, first_eight=False,
                  arms=("all-16", "k46-out", "k46-joint")):
    """Require matched histories and the all-16 control before summing SSE."""
    steps = probe["held_out"]
    expected = min(8, decisions) if first_eight else decisions
    if not isinstance(steps, list) or not expected or len(steps) != expected:
        raise ValueError(f"{probe['id']}: unexpected held-out decision count")
    for step in steps:
        if not isinstance(step, dict) or set(step) != set(arms):
            raise ValueError(f"{probe['id']}: missing or unexpected replay policy")
        for values in step.values():
            if not isinstance(values, list) or len(values) != SLOTS or any(
                    type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in values):
                raise ValueError(f"{probe['id']}: expected nine finite nonnegative visit errors")
        if any(step["all-16"]):
            raise ValueError(f"{probe['id']}: nonzero all-16 dense control")
    return tuple(math.fsum(x for step in steps for x in step[arm]) for arm in arms[1:])


def _audit_split(probes, details, samples, suite_dir, *, first_eight=False):
    samples_by_id = {row["id"]: row for row in samples}
    if len(samples_by_id) != len(samples):
        raise ValueError("suite inputs have duplicate ids")
    baseline_rows = index_rows(samples, lines(suite_dir / "k46-out.jsonl"), "k46-out")
    split_rows = index_rows(samples, lines(suite_dir / "k46-split.jsonl"), "k46-split")
    dense_rows = index_rows(samples, lines(suite_dir / "fp16.jsonl"), "fp16")
    probe_by_id = {row["id"]: row for row in probes}
    detail_by_id = {row["id"]: row for row in details}
    if len(probe_by_id) != len(probes) or len(detail_by_id) != len(details):
        raise ValueError("duplicate split probe or score record")
    if probe_by_id.keys() != detail_by_id.keys():
        raise ValueError("probe and detailed split score records do not cover the same cases")
    if probe_by_id.keys() != samples_by_id.keys() or detail_by_id.keys() != samples_by_id.keys():
        raise ValueError("split probe and score files must cover every suite case exactly once")

    arms = ("all-16", "k46-out", "k46-early", "k46-early-joint", "k46-split")
    replay_by_case = {}
    checked_by_case = {}
    for case, probe in probe_by_id.items():
        sample = samples_by_id[case]
        ids = sample["ids"]
        if (not isinstance(ids, list) or type(sample.get("holdout")) is not int or
                sample["holdout"] != 1 or type(sample.get("max_new")) is not int or
                sample["max_new"] <= 0 or len(ids) <= 1024 or
                any(type(token) is not int or not 0 <= token < 131072 for token in ids)):
            raise ValueError(f"{case}: split audit requires a valid prompt and exactly one held-out query row")
        detail = detail_by_id[case]
        query_end = len(ids) - 1
        if probe.get("prompt_sha256") != prompt_hash(ids) or detail.get("prompt_sha256") != prompt_hash(ids):
            raise ValueError(f"{case}: prompt digest mismatch")
        if detail.get("cold_rows") != len(ids) - 1024 or detail.get("context") != len(ids) + sample["max_new"] - 1:
            raise ValueError(f"{case}: split score dimensions differ from the suite")
        if (type(detail.get("scratch_bytes_per_slot")) is not int or
                detail["scratch_bytes_per_slot"] != joint_scratch_bytes(len(ids) - 1024, query_end)):
            raise ValueError(f"{case}: invalid split scratch byte count")
        _validate_split_metadata(probe, query_end, case, "probe")
        _validate_split_metadata(detail, query_end, case, "score sidecar")
        baseline = baseline_rows[case]
        split_row = split_rows[case]
        baseline_slots = baseline.get("page_modes")
        split_slots = split_row.get("page_modes")
        if not isinstance(baseline_slots, list) or len(baseline_slots) != SLOTS:
            raise ValueError(f"{case}: k46-out suite row has invalid page maps")
        if not isinstance(split_slots, list) or len(split_slots) != SLOTS:
            raise ValueError(f"{case}: k46-split suite row has invalid page maps")
        summary = probe.get("joint")
        slots = detail.get("slots")
        if (not isinstance(summary, list) or len(summary) != SLOTS or
                not isinstance(slots, list) or len(slots) != SLOTS):
            raise ValueError(f"{case}: expected nine split slot records")
        if any(not isinstance(row, dict) for row in summary + slots):
            raise ValueError(f"{case}: malformed split slot list")
        if ([row.get("slot") for row in summary] != list(range(SLOTS)) or
                [row.get("slot") for row in slots] != list(range(SLOTS))):
            raise ValueError(f"{case}: split slots are missing, reordered, or duplicated")
        entries, exact, six = page_quotas(len(ids) - 1024,
                                          len(ids) + sample["max_new"] - 1)
        checked = [_validate_split_slot(row, summary[row["slot"]], entries, exact, six, case)
                   for row in slots]
        seed_slots = [row["seed_modes"] for row in checked]
        accepted_slots = [row["accepted_modes"] for row in checked]
        early_accepted_slots = [row["early_accepted_modes"] for row in checked]
        masks = probe.get("masks")
        if not isinstance(masks, dict):
            raise ValueError(f"{case}: missing split masks")
        expected_masks = {
            "all-16": mode_digest([[16] * entries for _ in range(SLOTS)]),
            "k46-out": mode_digest(baseline_slots),
            "k46-early": mode_digest(seed_slots),
            "k46-early-joint": mode_digest(early_accepted_slots),
            "k46-split": mode_digest(accepted_slots),
        }
        if set(masks) != set(expected_masks):
            raise ValueError(f"{case}: split masks have missing or unexpected policies")
        for arm, digest in expected_masks.items():
            if masks.get(arm) != digest:
                raise ValueError(f"{case}: {arm} mask digest mismatch")
        if mode_digest(split_slots) != masks["k46-split"]:
            raise ValueError(f"{case}: accepted split map differs from k46-split suite row")

        expected_history = dense_rows[case]["ids"]
        if first_eight:
            expected_history = expected_history[:8]
        held_out_ids = probe.get("held_out_ids")
        if (not isinstance(held_out_ids, list) or held_out_ids != expected_history or
                any(type(token) is not int or not 0 <= token < 131072 for token in held_out_ids)):
            raise ValueError(f"{case}: held-out token history does not match fp16 suite history")
        replay_by_case[case] = held_out_sums(
            probe, len(dense_rows[case]["ids"]), first_eight=first_eight, arms=arms)
        checked_by_case[case] = checked

    total_entries = sum(len(rows[0]["seed_modes"]) * SLOTS for rows in checked_by_case.values())
    flattened = [row for slots in checked_by_case.values() for row in slots]
    replay = list(replay_by_case.values())
    return {
        "prompts": len(probe_by_id),
        "decisions": sum(len(probe["held_out"]) for probe in probes),
        "held_out_k46_out_sse": math.fsum(values[0] for values in replay),
        "held_out_seed_sse": math.fsum(values[1] for values in replay),
        "held_out_early_joint_sse": math.fsum(values[2] for values in replay),
        "held_out_joint_sse": math.fsum(values[3] for values in replay),
        "prompts_improved": sum(values[3] < values[1] for values in replay),
        "visits": len(probe_by_id) * SLOTS,
        "total_entries": total_entries,
        "improved_heads": sum(row["improved_heads"] for row in flattened),
        "early_improved_heads": sum(row["early_improved_heads"] for row in flattened),
        "rolled_back_heads": sum(row["rolled_back_heads"] for row in flattened),
        "additive_gain_joint_loss": sum(row["additive_gain_joint_loss"] for row in flattened),
        "rolled_back_changed_proposals": sum(row["rolled_back_changed_proposals"] for row in flattened),
        "rolled_back_unchanged_maps": sum(row["rolled_back_unchanged_maps"] for row in flattened),
        "free_history_matches_fp16": {
            "k46-out": sum(baseline_rows[case]["ids"] == dense_rows[case]["ids"]
                            for case in probe_by_id),
            "k46-split": sum(split_rows[case]["ids"] == dense_rows[case]["ids"]
                              for case in probe_by_id),
        },
    }


def audit(probe_path, score_path, suite_dir, *, first_eight=False, split=False):
    suite_dir = Path(suite_dir)
    probes = _read_probe(probe_path)
    details = _read_scores(score_path)
    samples = lines(suite_dir / "inputs.jsonl")
    if not samples:
        raise ValueError("suite inputs are empty")
    if split:
        return _audit_split(probes, details, samples, suite_dir, first_eight=first_eight)
    samples_by_id = {row["id"]: row for row in samples}
    if len(samples_by_id) != len(samples):
        raise ValueError("suite inputs have duplicate ids")
    baseline_rows = index_rows(samples, lines(suite_dir / "k46-out.jsonl"), "k46-out")
    joint_rows = index_rows(samples, lines(suite_dir / "k46-joint.jsonl"), "k46-joint")
    probe_by_id = {row["id"]: row for row in probes}
    detail_by_id = {row["id"]: row for row in details}
    if len(probe_by_id) != len(probes) or len(detail_by_id) != len(details):
        raise ValueError("duplicate joint probe or score record")
    if probe_by_id.keys() != detail_by_id.keys():
        raise ValueError("probe and detailed score records do not cover the same cases")
    if (probe_by_id.keys() != samples_by_id.keys() or
            detail_by_id.keys() != samples_by_id.keys()):
        raise ValueError("probe and detailed score files must cover every suite case exactly once")

    dense = index_rows(samples, lines(suite_dir / "fp16.jsonl"), "fp16")
    replay = [held_out_sums(probe, len(dense[case]["ids"]), first_eight=first_eight)
              for case, probe in probe_by_id.items()]
    total_entries = 0
    inversions = 0
    improved_heads = 0
    rolled_back_heads = 0
    rolled_back_changed = 0
    rolled_back_unchanged = 0
    for case, probe in probe_by_id.items():
        baseline = baseline_rows[case]
        joint = joint_rows[case]
        if probe["masks"].get("k46-joint") != mode_digest(joint["page_modes"]):
            raise ValueError(f"{case}: accepted map differs from k46-joint suite row")
        checked = audit_record(probe, detail_by_id[case], samples_by_id[case], baseline)
        entries = len(checked[0]["seed_modes"])
        total_entries += entries * SLOTS
        inversions += sum(row["additive_gain_joint_loss"] for row in checked)
        improved_heads += sum(row["improved_heads"] for row in checked)
        rolled_back_heads += sum(row["rolled_back_heads"] for row in checked)
        rolled_back_changed += sum(row["rolled_back_changed_proposals"] for row in checked)
        rolled_back_unchanged += sum(row["rolled_back_unchanged_maps"] for row in checked)
    return {
        "prompts": len(probe_by_id),
        "decisions": sum(len(probe["held_out"]) for probe in probes),
        "held_out_seed_sse": math.fsum(a for a, _ in replay),
        "held_out_joint_sse": math.fsum(b for _, b in replay),
        "prompts_improved": sum(b < a for a, b in replay),
        "visits": len(probe_by_id) * SLOTS,
        "total_entries": total_entries,
        "additive_gain_joint_loss": inversions,
        "improved_heads": improved_heads,
        "rolled_back_heads": rolled_back_heads,
        "rolled_back_changed_proposals": rolled_back_changed,
        "rolled_back_unchanged_maps": rolled_back_unchanged,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe_log", type=Path)
    parser.add_argument("joint_scores", type=Path)
    parser.add_argument("suite_dir", type=Path)
    parser.add_argument("--first-eight", action="store_true",
                        help="require the first eight available decisions instead of the full replay")
    parser.add_argument("--split", action="store_true",
                        help="audit disjoint early-query seed/proposal and final-query acceptance")
    args = parser.parse_args(argv)
    result = audit(args.probe_log, args.joint_scores, args.suite_dir,
                   first_eight=args.first_eight, split=args.split)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
