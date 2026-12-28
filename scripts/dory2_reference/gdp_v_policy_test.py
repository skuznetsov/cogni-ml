import copy
import json
from pathlib import Path
import tempfile
import unittest

import gdp_v_policy as p


def metric(kl, top):
    return dict(kl=kl, top1=top)


def fixture():
    layers = [dict(physical_id=i, visits=[i, i + 20] if i < 4 else [i],
                   q6_bytes=p.Q6_BYTES, q4_bytes=p.Q4_BYTES) for i in range(8)]
    singles = {str(i): dict(plain=metric(.010 + .0003 * (i + 1), .90 - .001 * (i + 1)),
                             fit=metric(.010 + .0001 * (i + 1), .90 - .0003 * (i + 1)))
               for i in range(8)}
    return dict(version=1, layers=layers, scores=dict(probe=dict(
        prompt_sha256=["a" * 64], rows=128, six=metric(.010, .90),
        native=metric(.020, .87), singles=singles)))


def joint(doc):
    policies = p.shortlist(doc)["policies"]
    return dict(version=1, scores=dict(prompt_sha256=["b" * 64], rows=64,
        six=metric(.011, .90), native=metric(.020, .87),
        policies={q["id"]: metric(.03, .86) for q in policies}))


class PolicyTest(unittest.TestCase):
    def test_deterministic_bounded_and_layout_accounting(self):
        doc = fixture()
        out = p.shortlist(doc)
        self.assertEqual(out, p.shortlist(json.loads(json.dumps(doc))))
        self.assertEqual(len(out["policies"]), 8)
        self.assertEqual(len({q["id"] for q in out["policies"]}), 8)
        for q in out["policies"]:
            self.assertGreaterEqual(len(q["choices"]), 2)
            self.assertEqual(q["saved_storage_bytes"], len(q["choices"]) * (p.Q6_BYTES - p.Q4_BYTES))
            self.assertEqual(q["saved_visit_bytes"],
                             sum(len(c["visits"]) for c in q["choices"]) * (p.Q6_BYTES - p.Q4_BYTES))
        self.assertTrue(any(len(q["choices"]) == 2 for q in out["policies"]))
        self.assertTrue(any(any(len(c["visits"]) == 2 for c in q["choices"])
                            for q in out["policies"]))
        self.assertEqual(len(p.shortlist(doc, 1)["policies"]), 1)
        with self.assertRaises(ValueError):
            p.shortlist(doc, 0)

    def test_selection_gate_priority_and_fallback(self):
        doc = fixture()
        candidates = p.shortlist(doc)["policies"]
        measured = joint(doc)
        self.assertEqual(p.select(doc, measured)["format"], "native")
        self.assertEqual(p.select(doc, measured, allow_six=True)["format"], "six")
        measured["scores"]["six"] = metric(.020, .99)
        self.assertEqual(p.select(doc, measured, allow_six=True)["format"], "native")
        # A top1 regression or a KL tie is rejected even with good other metrics.
        a, b, c = candidates[:3]
        measured["scores"]["policies"][a["id"]] = metric(.001, .86)
        measured["scores"]["policies"][b["id"]] = metric(.020, .99)
        measured["scores"]["policies"][c["id"]] = metric(.019, .87)
        result = p.select(doc, measured)
        self.assertEqual(result["policy"]["id"], c["id"])
        self.assertEqual(sum(c["accepted"] for c in result["checks"]), 1)
        for q in candidates:
            measured["scores"]["policies"][q["id"]] = metric(.018, .90)
        expected = min(candidates, key=lambda q: (-q["saved_visit_bytes"], q["id"]))
        self.assertEqual(p.select(doc, measured)["policy"]["id"], expected["id"])

    def test_overlap_missing_extra_nonfinite_and_unknown_splits_rejected(self):
        doc = fixture()
        measured = joint(doc)
        for change in (
            lambda j: j["scores"].update(prompt_sha256=["a" * 64]),
            lambda j: j["scores"].update(rows=0),
            lambda j: j["scores"]["policies"].pop(next(iter(j["scores"]["policies"]))),
            lambda j: j["scores"]["policies"].update(extra=metric(.01, .9)),
            lambda j: j["scores"]["policies"].update({next(iter(j["scores"]["policies"])): metric(float("nan"), .9)}),
            lambda j: j["scores"].update(audit={}),
        ):
            bad = copy.deepcopy(measured)
            change(bad)
            with self.assertRaises(ValueError):
                p.select(doc, bad)
        bad = copy.deepcopy(doc)
        bad["scores"]["audit"] = {}
        with self.assertRaises(ValueError):
            p.shortlist(bad)
        bad = copy.deepcopy(doc)
        bad["layers"][1]["visits"] = [0]
        with self.assertRaises(ValueError):
            p.shortlist(bad)

    def test_strict_json_reader(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.json"
            for raw in ('{"version":1,"version":2}', '{"kl":NaN}', '{"kl":Infinity}'):
                path.write_text(raw)
                with self.assertRaises(ValueError):
                    p.read_json(path)
            path.write_text('{"version":1}')
            self.assertEqual(p.read_json(path), {"version": 1})

    def test_ids_bind_probe_and_manifest_validation(self):
        doc = fixture()
        measured = joint(doc)
        doc["scores"]["probe"]["rows"] += 1
        with self.assertRaises(ValueError):
            p.select(doc, measured)
        layers, *_ = p.validate_input(doc)
        manifest = dict(schema="dory2-gdp-v-q4k-ac", version=1, loops=2, cache_mode="per_loop",
                        visits=sorted(([i, v] for i, l in layers.items() for v in l["visits"]),
                                      key=lambda pair: pair[1]), tensors=[])
        for i, l in layers.items():
            manifest["tensors"].append(dict(physical_id=i, name=f"blk.{i}.attn_v.weight",
                shape=[3072, 9216], visit_count=len(l["visits"]),
                source=dict(type="Q6_K", nbytes=p.Q6_BYTES, sha256="a" * 64),
                payload=dict(type="Q4_K", nbytes=p.Q4_BYTES, sha256="b" * 64, file=f"{i}.q4")))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            path.write_text(json.dumps(manifest))
            p.check_manifest(path, layers)
            manifest["visits"].pop()
            path.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                p.check_manifest(path, layers)


if __name__ == "__main__":
    unittest.main()
