"""CPU falsifiers for GDP V bank selection and overlay materialization."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import gdp_v_mix as mix
import gdp_v_policy as policy


class GDPVMixTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.size = patch.object(mix, "Q4_BYTES", mix.BLOCK_BYTES * 2)
        self.size.start()
        self.addCleanup(self.size.stop)
        self.sources = {p: f"{p:064x}" for p in mix.PHYSICAL}
        self.banks = {}
        for label, value in (("plain", 1), ("fit", 2)):
            root = self.root / label
            root.mkdir()
            hashes = {}
            for p in mix.PHYSICAL:
                raw = bytes([value + p]) * mix.Q4_BYTES
                (root / f"{p}.q4").write_bytes(raw)
                hashes[p] = hashlib.sha256(raw).hexdigest()
            self.write(root, mix.make_manifest(self.sources, hashes, set(mix.PHYSICAL)))
            self.banks[label] = root

    @staticmethod
    def write(root, doc):
        (root / "manifest.json").write_text(json.dumps(doc))

    @staticmethod
    def read(root):
        return json.loads((root / "manifest.json").read_text())

    def run_mix(self, selections, output=None):
        return mix.materialize(list(self.banks.items()), selections, output or self.root / "out")

    def test_mixed_selection_preserves_both_visits_and_q6_omission(self):
        result = self.run_mix([("plain", [0, 14]), ("fit", [25, 50])])
        out = self.root / "out"
        doc = self.read(out)
        self.assertEqual([t["physical_id"] for t in doc["tensors"]], [0, 14, 25, 50])
        self.assertEqual(doc["visits"], [[0, 0], [14, 14], [25, 25], [14, 38], [25, 49], [50, 74]])
        self.assertEqual([t["visit_count"] for t in doc["tensors"]], [1, 2, 2, 1])
        self.assertEqual((out / "14.q4").read_bytes(), (self.banks["plain"] / "14.q4").read_bytes())
        self.assertEqual((out / "25.q4").read_bytes(), (self.banks["fit"] / "25.q4").read_bytes())
        self.assertEqual(result["q6_fallback"], sorted(set(mix.PHYSICAL) - {0, 14, 25, 50}))
        self.assertFalse((out / "2.q4").exists())

    def test_duplicate_unknown_and_unassigned_selections_fail_before_output(self):
        for selections in ([], [("missing", [0])], [("plain", [])], [("plain", [False])], [("plain", [0, 0])],
                           [("plain", [14]), ("fit", [14])],
                           [("plain", [0]), ("plain", [2])],
                           [("fit", [1])], [("fit", [999])]):
            with self.subTest(selections=selections), self.assertRaises(ValueError):
                self.run_mix(selections)
            self.assertFalse((self.root / "out").exists())
        with self.assertRaises(ValueError):
            mix.materialize([("plain", self.banks["plain"])] * 2,
                            [("plain", [0])], self.root / "out")

    def test_missing_duplicate_partial_and_reordered_layout_rejected(self):
        root = self.banks["fit"]
        original = self.read(root)
        for change in ("missing", "duplicate", "partial", "reordered", "count", "bounds", "bool"):
            doc = json.loads(json.dumps(original))
            if change == "missing":
                doc["tensors"].pop()
            elif change == "duplicate":
                doc["tensors"].append(doc["tensors"][0])
            elif change == "partial":
                doc["visits"].remove([14, 38])
                next(t for t in doc["tensors"] if t["physical_id"] == 14)["visit_count"] = 1
            elif change == "reordered":
                doc["visits"].reverse()
            elif change == "count":
                doc["tensors"][0]["visit_count"] = 2
            elif change == "bounds":
                doc["tensors"][0]["physical_id"] = 52
            else:
                doc["version"] = True
            self.write(root, doc)
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.run_mix([("plain", [0])])
            self.assertFalse((self.root / "out").exists())
        self.write(root, original)

    def test_q6_source_hash_must_agree(self):
        root = self.banks["fit"]
        doc = self.read(root)
        doc["tensors"][0]["source"]["sha256"] = "f" * 64
        self.write(root, doc)
        with self.assertRaisesRegex(ValueError, "source hash mismatch"):
            self.run_mix([("plain", [0])])
        self.assertFalse((self.root / "out").exists())

    def test_unselected_payload_size_hash_metadata_and_symlink_rejected(self):
        root = self.banks["fit"]
        path = root / "50.q4"
        raw = path.read_bytes()
        for bad in (b"x", bytes(mix.Q4_BYTES), bytes([0, 0x7c]) + raw[2:]):
            path.write_bytes(bad)
            with self.subTest(size=len(bad)), self.assertRaises(ValueError):
                self.run_mix([("plain", [0])])
        path.unlink()
        path.symlink_to(self.banks["plain"] / "50.q4")
        with self.assertRaises(OSError):
            self.run_mix([("plain", [0])])
        self.assertFalse((self.root / "out").exists())

    def test_manifest_symlink_and_duplicate_json_keys_rejected(self):
        root = self.banks["fit"]
        manifest = root / "manifest.json"
        manifest.unlink()
        manifest.symlink_to(self.banks["plain"] / "manifest.json")
        with self.assertRaises(OSError):
            self.run_mix([("plain", [0])])
        manifest.unlink()
        manifest.write_text('{"tensors": [], "tensors": []}')
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            self.run_mix([("plain", [0])])

    def test_existing_output_and_bank_subdirectory_never_overwritten(self):
        out = self.root / "out"
        out.mkdir()
        marker = out / "keep"
        marker.write_text("user data")
        with self.assertRaises(FileExistsError):
            self.run_mix([("plain", [0])], out)
        self.assertEqual(marker.read_text(), "user data")
        with self.assertRaisesRegex(ValueError, "outside all banks"):
            self.run_mix([("plain", [0])], self.banks["plain"] / "out")

    def test_bank_directory_symlink_and_failed_copy(self):
        link = self.root / "bank-link"
        link.symlink_to(self.banks["plain"], target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "invalid bank directory"):
            mix.materialize([("plain", link)], [("plain", [0])], self.root / "out")

        checked = mix.checked_payload

        def fail_copy(path, expected_hash, destination=None):
            if destination is not None:
                raise ValueError("injected copy failure")
            return checked(path, expected_hash)

        with patch.object(mix, "checked_payload", side_effect=fail_copy):
            with self.assertRaisesRegex(ValueError, "injected copy failure"):
                self.run_mix([("plain", [0])])
        self.assertFalse((self.root / "out").exists())
        self.assertTrue((self.banks["plain"] / "0.q4").is_file())

    def selected_policy(self):
        def metric(kl, top):
            return dict(kl=kl, top1=top)

        layers = [dict(physical_id=p, visits=[v for i, v in mix.VISITS if i == p],
                       q6_bytes=policy.Q6_BYTES, q4_bytes=policy.Q4_BYTES) for p in mix.PHYSICAL]
        singles = {str(p): dict(plain=metric(.011, .90), fit=metric(.010, .91))
                   for p in mix.PHYSICAL}
        probe = dict(version=1, layers=layers, scores=dict(probe=dict(
            prompt_sha256=["a" * 64], rows=128, six=metric(.010, .90),
            native=metric(.020, .87), singles=singles)))
        self.probe = probe
        candidates = policy.shortlist(probe)["policies"]
        joint = dict(version=1, scores=dict(prompt_sha256=["b" * 64], rows=128,
            six=metric(.010, .90), native=metric(.020, .87),
            policies={p["id"]: metric(.030, .86) for p in candidates}))
        joint["scores"]["policies"][candidates[0]["id"]] = metric(.015, .90)
        return policy.select(probe, joint)

    def test_policy_select_result_matches_manifest_and_materializes(self):
        result = self.selected_policy()
        path = self.root / "selection.json"
        path.write_text(json.dumps(result))
        probe_path = self.root / "probe.json"
        probe_path.write_text(json.dumps(self.probe))
        # The fixture payloads are small. Validate savings using the real matrix size.
        with patch.object(mix, "Q4_BYTES", policy.Q4_BYTES):
            selections = mix.policy_selections(path, probe_path)
        expected = {c["physical_id"]: c["variant"] for c in result["policy"]["choices"]}
        self.assertEqual({p: label for label, ids in selections for p in ids}, expected)
        self.run_mix(selections)
        self.assertEqual({t["physical_id"] for t in self.read(self.root / "out")["tensors"]}, set(expected))

    def test_invalid_policy_results_rejected(self):
        original = self.selected_policy()
        path = self.root / "selection.json"
        def change_format(doc):
            doc.update(format="native", policy=None)
        def change_id(doc):
            doc["policy"]["id"] = "p" + "0" * 16
        def change_accepted(doc):
            doc["checks"][0]["accepted"] = not doc["checks"][0]["accepted"]
        def change_variant(doc):
            doc["policy"]["choices"][0]["variant"] = "unknown"
        def change_visits(doc):
            doc["policy"]["choices"][0]["visits"] = [999]
        def change_duplicate(doc):
            doc["policy"]["choices"].append(doc["policy"]["choices"][0])
        def change_savings(doc):
            doc["policy"]["saved_visit_bytes"] += 1
        def change_scores(doc):
            doc["scores"]["kl"] = .001
        for change in (change_format, change_id, change_accepted, change_variant, change_visits,
                       change_duplicate, change_savings, change_scores):
            doc = json.loads(json.dumps(original))
            change(doc)
            path.write_text(json.dumps(doc))
            with self.subTest(change=change.__name__), patch.object(mix, "Q4_BYTES", policy.Q4_BYTES):
                with self.assertRaises(ValueError):
                    mix.policy_selections(path)

    def test_probe_detects_valid_but_substituted_variant_and_changed_identity(self):
        original = self.selected_policy()
        path, probe_path = self.root / "selection.json", self.root / "probe.json"
        probe_path.write_text(json.dumps(self.probe))
        choice = original["policy"]["choices"][0]
        choice["variant"] = "plain" if choice["variant"] == "fit" else "fit"
        path.write_text(json.dumps(original))
        with patch.object(mix, "Q4_BYTES", policy.Q4_BYTES):
            with self.assertRaisesRegex(ValueError, "chosen policy disagrees with probe"):
                mix.policy_selections(path, probe_path)
            # A changed probe also changes its bound policy IDs.
            self.probe["scores"]["probe"]["rows"] += 1
            probe_path.write_text(json.dumps(self.probe))
            with self.assertRaisesRegex(ValueError, "checked IDs disagree"):
                mix.policy_selections(path, probe_path)


if __name__ == "__main__":
    unittest.main()
