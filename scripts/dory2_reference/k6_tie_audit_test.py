import copy
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from k6_pages import cold_bytes
from k6_tie_audit import audit, float32, main, mode_digest, page_quotas, replay_slot
from p6_quality import prompt_hash


def boundary_scores(entries):
    primary = [(100.0, 100.0)] * entries
    early = [(100.0, 100.0)] * entries
    # Tie the nearest E16/E6 scores, then give the early query the opposite
    # winner. The E6/E4 cutoff gets an independent pair at entries 11 and 12.
    early[1] = (100.0, 101.0)
    early[12] = (103.0, 100.0)
    return primary, early


def make_suite(root):
    ids = [1000] * 1536
    sample = dict(id="case_a", ids=ids, max_new=1, holdout=1, eos=False)
    (root / "inputs.jsonl").write_text(json.dumps(sample) + "\n")
    cold = len(ids) - 1024
    context = len(ids) + sample["max_new"] - 1
    entries, exact, six = page_quotas(cold, context)
    primary, early = boundary_scores(entries)
    base, tied, _, _ = replay_slot(primary, early, exact, six)
    base_modes = [base.copy() for _ in range(9)]
    tie_modes = [tied.copy() for _ in range(9)]
    rows = {}
    for arm, modes in (("k46-out", base_modes), ("k46-tie", tie_modes)):
        row = dict(id=sample["id"], arm=arm, ids=[42], prompt_tokens=len(ids),
                   cold_rows=cold, packed_cold_bytes=cold_bytes(arm, cold, context, modes),
                   page_modes=modes, prompt_sha256=prompt_hash(ids), holdout=1,
                   max_new=sample["max_new"], eos=False)
        if arm == "k46-tie":
            row.update(query_span=8, early_query_span=1024 - sample["holdout"] - 8,
                       early_query_rows=8)
        (root / f"{arm}.jsonl").write_text(json.dumps(row) + "\n")
        rows[arm] = row
    tie_scores = [dict(slot=slot, primary=primary, early=early) for slot in range(9)]
    record = dict(id=sample["id"], prompt_sha256=prompt_hash(ids),
                  masks={arm: mode_digest(row["page_modes"]) for arm, row in rows.items()},
                  tie_scores=tie_scores)
    return sample, rows, record


class TieAuditTests(unittest.TestCase):
    def test_replays_both_tiers_and_reports_exactly_five_percent_cutoff(self):
        entries = 64
        exact, six = 1, 11
        primary = [(100.0, 100.0)] * entries
        early = [(100.0, 100.0)] * entries
        primary[0] = (220.0, 120.0)
        for index in range(1, 12):
            primary[index] = (200.0, 100.0)
        primary[12] = (195.0, 100.0)
        early[11] = (150.0, 0.0)
        early[12] = (200.0, 0.0)

        base, tied, swaps, maximum_gap = replay_slot(primary, early, exact, six)
        self.assertEqual((base[11], base[12]), (6, 4))
        self.assertEqual((tied[11], tied[12]), (4, 6))
        self.assertEqual(swaps, {"e4_e6": 1, "e6_e16": 0})
        self.assertEqual(maximum_gap, 0.05)

    def test_rejects_swap_just_outside_five_percent_cutoff(self):
        primary = [(100.0, 100.0)] * 64
        early = [(100.0, 100.0)] * 64
        primary[0] = (220.0, 120.0)
        for index in range(1, 12):
            primary[index] = (200.0, 100.0)
        primary[12] = (194.0, 100.0)
        early[11] = (150.0, 0.0)
        early[12] = (200.0, 0.0)

        base, tied, swaps, maximum_gap = replay_slot(primary, early, 1, 11)
        self.assertEqual(tied, base)
        self.assertEqual(swaps["e4_e6"], 0)
        self.assertEqual(maximum_gap, 0.0)

    def test_e6_e16_cutoff_accepts_five_percent_and_rejects_more(self):
        primary = [(0.0, 100.0), (0.0, 95.0)]
        early = [(0.0, 100.0), (0.0, 101.0)]
        base, tied, swaps, maximum_gap = replay_slot(primary, early, 1, 1)
        self.assertEqual(base, [16, 6])
        self.assertEqual(tied, [6, 16])
        self.assertEqual(swaps, {"e4_e6": 0, "e6_e16": 1})
        self.assertEqual(maximum_gap, 0.05)

        primary[1] = (0.0, 94.0)
        base, tied, swaps, maximum_gap = replay_slot(primary, early, 1, 1)
        self.assertEqual(tied, base)
        self.assertEqual(swaps, {"e4_e6": 0, "e6_e16": 0})
        self.assertEqual(maximum_gap, 0.0)

    def test_float32_readback_precedes_ranking(self):
        self.assertEqual(float32(100.0000001), 100.0)
        primary = [(0.0, 100.0), (0.0, 100.0000001)]
        early = [(0.0, 100.0), (0.0, 100.0)]
        base, tied, swaps, _ = replay_slot(primary, early, 1, 1)
        self.assertEqual(base, [16, 6])
        self.assertEqual(tied, base)
        self.assertEqual(swaps, {"e4_e6": 0, "e6_e16": 0})

    def test_e16_upgrade_is_not_changed_again_at_the_e6_e4_cutoff(self):
        primary = [(100.0, 100.0), (200.0, 100.0), (195.0, 100.0)]
        early = [(100.0, 50.0), (200.0, 60.0), (200.0, 0.0)]
        base, tied, swaps, _ = replay_slot(primary, early, 1, 1)
        self.assertEqual(base, [16, 6, 4])
        self.assertEqual(tied, [6, 16, 4])
        self.assertEqual(swaps, {"e4_e6": 0, "e6_e16": 1})

    def test_full_audit_skips_run_safe_lines_and_reports_slot_totals(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, _, record = make_suite(root)
            probe_log = root / "probe.log"
            probe_log.write_text("[WAIT] Host busy before run_safe launch\n" + json.dumps(record) + "\n")

            result = audit(probe_log, root)
            self.assertEqual(result["prompts"], 1)
            self.assertEqual(result["visits"], 9)
            self.assertEqual(result["total_entries"], 9 * 64)
            self.assertEqual(result["swaps_by_tier"], {"e4_e6": 9, "e6_e16": 9})
            self.assertEqual(result["maximum_relative_swapped_gap"], 0.0)
            self.assertEqual(result["affected_prompts"], ["case_a"])
            output = StringIO()
            with redirect_stdout(output):
                self.assertEqual(main([str(probe_log), str(root)]), 0)
            self.assertEqual(json.loads(output.getvalue()), result)

    def test_rejects_failed_run_and_ambiguous_json_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, _, record = make_suite(root)
            log = root / "probe.log"
            valid = json.dumps(record)
            log.write_text(valid + "\n[EXIT: 1] after ~33s\n")
            with self.assertRaisesRegex(ValueError, "unsuccessful"):
                audit(log, root)
            log.write_text('{"id":"stale",' + valid[1:] + "\n")
            with self.assertRaisesRegex(ValueError, "duplicate JSON field"):
                audit(log, root)

    def test_rejects_digest_and_logged_route_mismatches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, _, record = make_suite(root)
            probe_log = root / "probe.log"

            wrong_digest = copy.deepcopy(record)
            wrong_digest["prompt_sha256"] = "0" * 64
            probe_log.write_text(json.dumps(wrong_digest) + "\n")
            with self.assertRaisesRegex(ValueError, "prompt digest mismatch"):
                audit(probe_log, root)

            wrong_masks = copy.deepcopy(record)
            wrong_masks["masks"]["k46-tie"] = "0" * 64
            probe_log.write_text(json.dumps(wrong_masks) + "\n")
            with self.assertRaisesRegex(ValueError, "logged k46-tie mask digest"):
                audit(probe_log, root)

    def test_rejects_suite_mask_that_does_not_follow_raw_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, rows, record = make_suite(root)
            bad = copy.deepcopy(rows["k46-tie"])
            modes = bad["page_modes"][0]
            six = modes.index(6)
            four = modes.index(4)
            modes[six], modes[four] = modes[four], modes[six]
            (root / "k46-tie.jsonl").write_text(json.dumps(bad) + "\n")
            record["masks"]["k46-tie"] = mode_digest(bad["page_modes"])
            probe_log = root / "probe.log"
            probe_log.write_text(json.dumps(record) + "\n")

            with self.assertRaisesRegex(ValueError, "reconstructed k46-tie mask differs"):
                audit(probe_log, root)

    def test_rejects_missing_slot_score_entries_and_duplicate_probe_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, _, record = make_suite(root)
            probe_log = root / "probe.log"

            bad_scores = copy.deepcopy(record)
            bad_scores["tie_scores"][0]["primary"].pop()
            probe_log.write_text(json.dumps(bad_scores) + "\n")
            with self.assertRaisesRegex(ValueError, "primary score count"):
                audit(probe_log, root)

            probe_log.write_text(json.dumps(record) + "\n" + json.dumps(record) + "\n")
            with self.assertRaisesRegex(ValueError, "duplicate probe record"):
                audit(probe_log, root)

    def test_query_shape_and_cutoffs_match_small_dory2_probe(self):
        entries, exact, six = page_quotas(512, 1536)
        self.assertEqual(entries, 64)
        self.assertEqual(exact, 1)
        self.assertGreater(six, 0)
        primary = [(100.0, 100.0)] * entries
        early = [(100.0, 100.0)] * entries
        base, tied, swaps, _ = replay_slot(primary, early, exact, six)
        self.assertEqual(base.count(16), exact)
        self.assertEqual(base.count(6), six)
        self.assertEqual(tied.count(4), entries - exact - six)
        self.assertEqual(swaps, {"e4_e6": 0, "e6_e16": 0})


if __name__ == "__main__":
    unittest.main()
