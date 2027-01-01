"""CPU-only checks for the k46-joint and k46-split score audits."""

import json
import tempfile
import unittest
from pathlib import Path

from k6_joint_audit import (
    audit,
    audit_record,
    held_out_sums,
    float32,
    head_quota,
    joint_accept,
    joint_proposal,
    mode_digest,
    page_quotas,
    route_seed,
)
from k6_pages import cold_bytes
from p6_quality import prompt_hash


def make_records(case="case_a", ids=None):
    ids = ids or [1000] * 5120
    sample = dict(id=case, ids=ids, max_new=1, holdout=1, eos=False)
    cold = len(ids) - 1024
    context = len(ids) + sample["max_new"] - 1
    entries, exact, six = page_quotas(cold, context)
    primary = [(float(index), float(index + 1)) for index in range(entries)]
    seed = route_seed(primary, exact, six)

    seed_slots = []
    accepted_slots = []
    details = []
    summaries = []
    for slot in range(9):
        costs = []
        for index in range(entries):
            page, head = divmod(index, 8)
            if head == 4:
                exact_gain = 100.0 if seed[index] == 16 else 0.0
                six_gain = 100.0 if seed[index] == 6 else 0.0
            else:
                exact_gain = float(8 - page)
                six_gain = float(8 - page)
            c16 = 200.0
            c6 = c16 + exact_gain
            c4 = c6 + six_gain
            costs.append((c4, c6, c16))
        proposal = joint_proposal(seed, costs)
        errors = []
        for head in range(8):
            if head in (1, 4):
                errors.append((float32(1.123456789), float32(1.123456789)))
            elif head == 2:
                errors.append((float32(1.123456789), float32(1.223456789)))
            else:
                errors.append((float32(1.123456789), float32(1.023456789)))
        accepted = joint_accept(seed, proposal, errors)
        seed_slots.append(seed)
        accepted_slots.append(accepted)
        details.append(dict(slot=slot, original_output_scores=primary, raw_mixed_costs=costs,
                            seed_modes=seed, proposal_modes=proposal, accepted_modes=accepted,
                            head_sse=errors))
        heads = []
        for head, (before, proposed) in enumerate(errors):
            improved = proposed < before
            # Crystal serializes Float32 values with a short decimal. Preserve
            # that wire shape so the audit must round compact SSE values back
            # through Float32 before comparing them with the detailed pairs.
            short = lambda value: float(format(value, ".8g"))
            heads.append(dict(head=head, before=short(before), proposal=short(proposed),
                              after=short(proposed if improved else before), accepted=improved))
        summaries.append(dict(slot=slot, seed_sha256=mode_digest(seed),
                              proposal_sha256=mode_digest(proposal),
                              accepted_sha256=mode_digest(accepted), head_sse=heads))

    digest = prompt_hash(ids)
    base = dict(arm="k46-out", id=case, ids=[42], prompt_tokens=len(ids), cold_rows=cold,
                packed_cold_bytes=cold_bytes("k46-out", cold, context, seed_slots),
                page_modes=seed_slots, prompt_sha256=digest, holdout=1, max_new=1, eos=False)
    joint = dict(arm="k46-joint", id=case, ids=[43], prompt_tokens=len(ids), cold_rows=cold,
                 packed_cold_bytes=cold_bytes("k46-joint", cold, context, accepted_slots),
                 page_modes=accepted_slots, prompt_sha256=digest, holdout=1, max_new=1,
                 eos=False, query_span=8)
    probe = dict(id=case, prompt_sha256=digest,
                 masks={"all-16": mode_digest([[16] * entries for _ in range(9)]),
                        "k46-out": mode_digest(seed_slots),
                        "k46-joint": mode_digest(accepted_slots)},
                 held_out=[{"all-16": [0.0] * 9, "k46-out": [1.5] * 9,
                            "k46-joint": [1.0] * 9}], joint=summaries)
    detail = dict(id=case, prompt_sha256=digest, scratch_bytes_per_slot=1_505_796,
                  cold_rows=cold, context=context, slots=details)
    return sample, probe, detail, base, joint


def make_split_records(case="split_case", ids=None):
    ids = ids or [1000] * 5120
    sample = dict(id=case, ids=ids, max_new=1, holdout=1, eos=False)
    cold = len(ids) - 1024
    context = len(ids) + sample["max_new"] - 1
    query_end = len(ids) - 1
    entries, exact, six = page_quotas(cold, context)
    # Early Q assigns its global quota from the tail of the page order. The
    # legacy late baseline deliberately concentrates exact quota in head zero.
    primary = [(float(index), float(index + 1)) for index in range(entries)]
    seed = route_seed(primary, exact, six)
    late_primary = [(0.0, 10000.0 if index % 8 == 0 else 0.0) for index in range(entries)]
    baseline_modes = route_seed(late_primary, exact, six)
    costs = []
    for mode in seed:
        # Force each available tier quota to move while retaining its per-head
        # counts: exact candidates come from non-exact rows, then K6 from K4.
        c16 = 0.0
        c6 = 100.0 if mode != 16 else 0.0
        c4 = c6 + (100.0 if mode == 4 else 0.0)
        costs.append((c4, c6, c16))
    proposal = joint_proposal(seed, costs)

    final_errors = []
    early_errors = []
    for head in range(8):
        final_errors.append((float32(10.0), float32(9.0 if head % 3 == 0 else
                                                      11.0 if head % 3 == 1 else 10.0)))
        early_errors.append((float32(10.0), float32(11.0 if head % 3 == 0 else
                                                      9.0 if head % 3 == 1 else 10.0)))
    accepted = joint_accept(seed, proposal, final_errors)
    early_accepted = joint_accept(seed, proposal, early_errors)
    seed_slots = [seed.copy() for _ in range(9)]
    baseline_slots = [baseline_modes.copy() for _ in range(9)]
    accepted_slots = [accepted.copy() for _ in range(9)]
    early_accepted_slots = [early_accepted.copy() for _ in range(9)]

    slots = []
    summaries = []
    for slot in range(9):
        slots.append(dict(slot=slot, original_output_scores=primary, raw_mixed_costs=costs,
                          seed_modes=seed.copy(), proposal_modes=proposal.copy(),
                          accepted_modes=accepted.copy(), early_accepted_modes=early_accepted.copy(),
                          head_sse=final_errors, early_head_sse=early_errors))
        heads = []
        for head, (before, proposed) in enumerate(final_errors):
            improved = proposed < before
            short = lambda value: float(format(value, ".8g"))
            heads.append(dict(head=head, before=short(before), proposal=short(proposed),
                              after=short(proposed if improved else before), accepted=improved))
        summaries.append(dict(slot=slot, seed_sha256=mode_digest(seed),
                              proposal_sha256=mode_digest(proposal),
                              accepted_sha256=mode_digest(accepted),
                              early_accepted_sha256=mode_digest(early_accepted), head_sse=heads))

    digest = prompt_hash(ids)
    early_range = [query_end - 16, query_end - 8]
    validation_range = [query_end - 8, query_end]
    metadata = dict(mode="split", query_span=8, early_query_span=8, early_query_rows=8,
                    query_end=query_end, early_query_range=early_range,
                    validation_query_range=validation_range,
                    output_scores_query_range=early_range,
                    joint_scores_query_range=early_range,
                    joint_errors_query_range=validation_range)
    baseline = dict(arm="k46-out", id=case, ids=[9], prompt_tokens=len(ids), cold_rows=cold,
                    packed_cold_bytes=cold_bytes("k46-out", cold, context, baseline_slots),
                    page_modes=baseline_slots, prompt_sha256=digest, holdout=1, max_new=1, eos=False)
    split = dict(arm="k46-split", id=case, ids=[8], prompt_tokens=len(ids), cold_rows=cold,
                 packed_cold_bytes=cold_bytes("k46-split", cold, context, accepted_slots),
                 page_modes=accepted_slots, prompt_sha256=digest, holdout=1, max_new=1, eos=False,
                 query_span=8, early_query_span=8, early_query_rows=8)
    fp = dict(arm="fp16", id=case, ids=[7], prompt_tokens=len(ids), cold_rows=0,
              packed_cold_bytes=0, prompt_sha256=digest, holdout=1, max_new=1, eos=False)
    probe = dict(id=case, prompt_sha256=digest, **metadata,
                 masks={"all-16": mode_digest([[16] * entries for _ in range(9)]),
                        "k46-out": mode_digest(baseline_slots),
                        "k46-early": mode_digest(seed_slots),
                        "k46-early-joint": mode_digest(early_accepted_slots),
                        "k46-split": mode_digest(accepted_slots)},
                 held_out_ids=[7],
                 held_out=[{"all-16": [0.0] * 9, "k46-out": [2.0] * 9,
                            "k46-early": [1.5] * 9, "k46-early-joint": [1.25] * 9,
                            "k46-split": [1.0] * 9}], joint=summaries)
    detail = dict(id=case, prompt_sha256=digest, scratch_bytes_per_slot=1_505_796,
                  cold_rows=cold, context=context, **metadata, slots=slots)
    return sample, probe, detail, fp, baseline, split, seed, baseline_modes


class JointAuditTests(unittest.TestCase):
    def test_joint_proposal_uses_incumbent_then_flat_index_tiebreaks(self):
        seed = [4] * 16
        seed[0], seed[8] = 6, 16
        costs = [(1.0, 1.0, 1.0)] * 16
        self.assertEqual(joint_proposal(seed, costs), seed)

        # A larger widened c6-c16 marginal moves E16 to index 0. The remaining
        # quota moves to K6 at index 8, preserving this head's counts.
        costs[0] = (1.0, 102.0, 1.0)
        proposal = joint_proposal(seed, costs)
        self.assertEqual((proposal[0], proposal[8]), (16, 6))
        self.assertEqual((proposal.count(16), proposal.count(6)), (1, 1))

    def test_joint_accept_is_strict_and_rolls_back_each_non_improving_head(self):
        seed = [4] * 16
        proposal = seed.copy()
        for head in (0, 1):
            seed[head], seed[head + 8] = 6, 16
            proposal[head], proposal[head + 8] = 16, 6
        errors = [(10.0, 9.0), (10.0, 10.0), (10.0, 11.0), (1.0, 1.0),
                  (0.0, 0.0), (2.0, 1.0), (2.0, 3.0), (4.0, 4.0)]
        accepted = joint_accept(seed, proposal, errors)
        self.assertEqual((accepted[0], accepted[8]), (16, 6))
        self.assertEqual((accepted[1], accepted[9]), (6, 16))
        for head in range(2, 8):
            self.assertEqual(accepted[head::8], seed[head::8])

    def test_replay_coverage_and_dense_control(self):
        _, probe, _, _, _ = make_records()
        probe["held_out"] *= 8
        self.assertEqual(held_out_sums(probe, 12, first_eight=True), (108, 72))
        with self.assertRaisesRegex(ValueError, "decision count"):
            held_out_sums(probe, 12)
        probe["held_out"][0]["all-16"][0] = 1e-6
        with self.assertRaisesRegex(ValueError, "dense control"):
            held_out_sums(probe, 8)
        probe["held_out"][0]["all-16"][0] = 0
        probe["held_out"][1]["k46-joint"].pop()
        with self.assertRaisesRegex(ValueError, "nine"):
            held_out_sums(probe, 8)

    def test_full_audit_checks_seed_proposal_acceptance_and_float32_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sample, probe, detail, baseline, joint = make_records()
            (root / "inputs.jsonl").write_text(json.dumps(sample) + "\n")
            fp = dict(baseline, arm="fp16", cold_rows=0, packed_cold_bytes=0)
            del fp["page_modes"]
            (root / "fp16.jsonl").write_text(json.dumps(fp) + "\n")
            (root / "k46-out.jsonl").write_text(json.dumps(baseline) + "\n")
            (root / "k46-joint.jsonl").write_text(json.dumps(joint) + "\n")
            probe_log = root / "probe.jsonl"
            score_log = root / "joint-scores.jsonl"
            probe_log.write_text(json.dumps(probe) + "\n")
            score_log.write_text(json.dumps(detail) + "\n")

            result = audit(probe_log, score_log, root)
            self.assertEqual(result["prompts"], 1)
            self.assertEqual(result["decisions"], 1)
            self.assertEqual(result["held_out_seed_sse"], 13.5)
            self.assertEqual(result["held_out_joint_sse"], 9)
            self.assertEqual(result["prompts_improved"], 1)
            self.assertEqual(result["visits"], 9)
            self.assertEqual(result["total_entries"], 9 * len(baseline["page_modes"][0]))
            self.assertEqual(result["rolled_back_heads"], 27)
            self.assertEqual(result["rolled_back_changed_proposals"], 18)
            self.assertEqual(result["rolled_back_unchanged_maps"], 9)
            # Head 2 has favorable single moves, yet swapping them jointly
            # increases error. Head 1 ties and must not count as an inversion.
            self.assertEqual(result["additive_gain_joint_loss"], 9)

            summary_before = probe["joint"][0]["head_sse"][0]["before"]
            detail_before = detail["slots"][0]["head_sse"][0][0]
            self.assertNotEqual(summary_before, detail_before)

            probe["masks"]["all-16"] = "0" * 64
            probe_log.write_text(json.dumps(probe) + "\n")
            with self.assertRaisesRegex(ValueError, "all-16 mask digest mismatch"):
                audit(probe_log, score_log, root)

    def test_unchanged_map_cannot_claim_an_improvement(self):
        sample, probe, detail, baseline, _ = make_records()
        slot = detail["slots"][0]
        self.assertEqual(slot["seed_modes"][4::8], slot["proposal_modes"][4::8])
        slot["head_sse"][4] = (1.0, 0.5)
        probe["joint"][0]["head_sse"][4].update(before=1.0, proposal=0.5, after=0.5, accepted=True)
        with self.assertRaisesRegex(ValueError, "identical maps"):
            audit_record(probe, detail, sample, baseline)

    def test_non_improving_changed_proposal_cannot_remain_in_accepted_map(self):
        sample, probe, detail, baseline, _ = make_records()
        slot = detail["slots"][0]
        seed = slot["seed_modes"]
        proposal = slot["proposal_modes"]
        accepted = slot["accepted_modes"]
        head = 1
        for index in range(head, len(seed), 8):
            accepted[index] = proposal[index]
        probe["joint"][0]["accepted_sha256"] = mode_digest(accepted)
        with self.assertRaisesRegex(ValueError, "non-improving head did not roll back"):
            audit_record(probe, detail, sample, baseline)

    def test_audit_rejects_missing_case_even_when_probe_and_sidecar_drop_it_together(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sample, probe, detail, baseline, joint = make_records()
            sample2, _, _, baseline2, joint2 = make_records("case_b", [1001] * len(sample["ids"]))
            (root / "inputs.jsonl").write_text("\n".join(map(json.dumps, (sample, sample2))) + "\n")
            (root / "k46-out.jsonl").write_text("\n".join(map(json.dumps, (baseline, baseline2))) + "\n")
            (root / "k46-joint.jsonl").write_text("\n".join(map(json.dumps, (joint, joint2))) + "\n")
            probe_log = root / "probe.jsonl"
            score_log = root / "joint-scores.jsonl"
            probe_log.write_text(json.dumps(probe) + "\n")
            score_log.write_text(json.dumps(detail) + "\n")
            with self.assertRaisesRegex(ValueError, "cover every suite case"):
                audit(probe_log, score_log, root)


class SplitAuditTests(unittest.TestCase):
    def write_suite(self, root, sample, fp, baseline, split):
        (root / "inputs.jsonl").write_text(json.dumps(sample) + "\n")
        (root / "fp16.jsonl").write_text(json.dumps(fp) + "\n")
        (root / "k46-out.jsonl").write_text(json.dumps(baseline) + "\n")
        (root / "k46-split.jsonl").write_text(json.dumps(split) + "\n")

    def run_audit(self, root, probe, detail):
        probe_path = root / "split-probe.jsonl"
        score_path = root / "split-scores.jsonl"
        probe_path.write_text(json.dumps(probe) + "\n")
        score_path.write_text(json.dumps(detail) + "\n")
        return audit(probe_path, score_path, root, split=True)

    def test_split_audit_checks_early_seed_final_acceptance_and_different_legacy_quotas(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sample, probe, detail, fp, baseline, split, seed, legacy = make_split_records()
            self.write_suite(root, sample, fp, baseline, split)
            self.assertTrue(any(head_quota(seed, head) != head_quota(legacy, head)
                                for head in range(8)))
            result = self.run_audit(root, probe, detail)
            self.assertEqual(result["prompts"], 1)
            self.assertEqual(result["held_out_k46_out_sse"], 18)
            self.assertEqual(result["held_out_seed_sse"], 13.5)
            self.assertEqual(result["held_out_early_joint_sse"], 11.25)
            self.assertEqual(result["held_out_joint_sse"], 9)
            self.assertEqual(result["prompts_improved"], 1)
            self.assertEqual(result["free_history_matches_fp16"], {"k46-out": 0, "k46-split": 0})

    def test_split_audit_rejects_plausible_but_stale_scratch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sample, probe, detail, fp, baseline, split, _, _ = make_split_records()
            self.write_suite(root, sample, fp, baseline, split)
            detail["scratch_bytes_per_slot"] += 4
            with self.assertRaisesRegex(ValueError, "scratch"):
                self.run_audit(root, probe, detail)

    def test_split_audit_rejects_phase_metadata_mixup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sample, probe, detail, fp, baseline, split, _, _ = make_split_records()
            self.write_suite(root, sample, fp, baseline, split)
            detail["output_scores_query_range"] = detail["joint_errors_query_range"]
            with self.assertRaisesRegex(ValueError, "output_scores_query_range.*causal"):
                self.run_audit(root, probe, detail)

    def test_split_audit_rejects_noninteger_boundary_and_head_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sample, probe, detail, fp, baseline, split, _, _ = make_split_records()
            self.write_suite(root, sample, fp, baseline, split)
            probe["query_span"] = 8.0
            with self.assertRaisesRegex(ValueError, "query_span is not an integer"):
                self.run_audit(root, probe, detail)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sample, probe, detail, fp, baseline, split, _, _ = make_split_records()
            self.write_suite(root, sample, fp, baseline, split)
            probe["joint"][0]["head_sse"][0]["head"] = False
            with self.assertRaisesRegex(ValueError, "compact final-block SSE decision mismatch"):
                self.run_audit(root, probe, detail)

    def test_split_audit_binds_legacy_baseline_mask_without_comparing_head_quotas(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sample, probe, detail, fp, baseline, split, seed, legacy = make_split_records()
            self.write_suite(root, sample, fp, baseline, split)
            # The unmodified legacy mask has a different per-head distribution
            # from the early seed, and the audit accepts it above. A stale mask
            # digest must still be rejected as a broken baseline control.
            self.assertTrue(any(head_quota(seed, head) != head_quota(legacy, head)
                                for head in range(8)))
            baseline["page_modes"][0][0], baseline["page_modes"][0][1] = (
                baseline["page_modes"][0][1], baseline["page_modes"][0][0])
            (root / "k46-out.jsonl").write_text(json.dumps(baseline) + "\n")
            with self.assertRaisesRegex(ValueError, "k46-out mask digest mismatch"):
                self.run_audit(root, probe, detail)

    def test_split_audit_rejects_early_and_final_error_phase_swap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sample, probe, detail, fp, baseline, split, _, _ = make_split_records()
            self.write_suite(root, sample, fp, baseline, split)
            for slot in detail["slots"]:
                slot["head_sse"], slot["early_head_sse"] = slot["early_head_sse"], slot["head_sse"]
            with self.assertRaisesRegex(ValueError, "final non-improving head did not roll back|early non-improving head"):
                self.run_audit(root, probe, detail)

    def test_split_audit_rejects_heldout_history_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sample, probe, detail, fp, baseline, split, _, _ = make_split_records()
            self.write_suite(root, sample, fp, baseline, split)
            probe["held_out_ids"] = [99]
            with self.assertRaisesRegex(ValueError, "held-out token history"):
                self.run_audit(root, probe, detail)


if __name__ == "__main__":
    unittest.main()
