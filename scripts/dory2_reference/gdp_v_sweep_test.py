"""Exercise the isolated search and its data boundaries without Metal."""
import argparse
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import gdp_v_mix as mix
import gdp_v_sweep as sweep


def log(mode, selected, rows):
    q4 = ",".join(map(str, sorted(selected)))
    q6 = ",".join(str(i) for i in mix.PHYSICAL if i not in selected)
    return f"gdp_v_q4={q4} gdp_v_q6={q6} visits=34 eligible_visits=17\n" + "".join(
        f"mode={mode} prompt={name} rows={n} retained={hits} mean_kl={kl} rms=0.2\n"
        for name, n, hits, kl in rows)


class SweepTest(unittest.TestCase):
    def test_gpu_requires_three_consecutive_fresh_samples(self):
        log = io.StringIO()
        with patch.object(sweep.bench_prefill, "gpu_utilization",
                          side_effect=[0, 0, None, 0, 0, 11, 10, 2, 0]), patch.object(sweep.time, "sleep"):
            sweep.wait_for_gpu(log)
        self.assertIn("idle samples: [10, 2, 0]", log.getvalue())
        with patch.object(sweep.time, "monotonic", side_effect=[0, 301]), self.assertRaises(ValueError):
            sweep.wait_for_gpu(io.StringIO())

    def test_weighted_scores_and_matching_continuations(self):
        text = log("variant", [14], [("a", 2, 1, .25), ("b", 6, 5, .5)])
        rows, score = sweep.reduce_run(text, "variant", ["a", "b"], [14])
        self.assertEqual(rows, [2, 6])
        self.assertEqual(score, {"top1": .75, "kl": .4375})
        for bad in (text.replace("visits=34", "visits=33"), text.replace("0.25", "nan"),
                    text.replace("prompt=b", "prompt=a"), text.replace("retained=5", "retained=7"),
                    text.replace("rows=2", "rows=3"), text + text):
            with self.assertRaises(ValueError):
                sweep.reduce_run(bad, "variant", ["a", "b"], [14], rows)
        with self.assertRaises(ValueError):
            sweep.reduce_run(text, "variant", ["a", "b"], [25])

    def test_search_stages_and_prompt_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a, b = root / "a.ids", root / "b.ids"
            c = root / "c.ids"
            c.write_text("1,4")
            a.write_text("1,2")
            b.write_text("1, 2")
            args = argparse.Namespace(probe=[a], choice=[b], audit=[c], screen=root / "screen",
                                      output=root / "run", refs=root, six=root / "six", rows=4,
                                      plain=root / "plain", fit=root / "fit")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                sweep.search(args)
            self.assertFalse(args.output.exists())
            b.write_text("1,3")
            for p in (a, b, c):
                (root / (p.name + ".bfrows")).write_text(sweep.prompt_digest(p) + "\n")
            hashes = {i: f"{i:064x}" for i in mix.PHYSICAL}
            for bank in (args.plain, args.fit):
                bank.mkdir()
                (bank / "manifest.json").write_text(json.dumps(mix.make_manifest(hashes, hashes, mix.PHYSICAL)))
            selected = {}

            def materialize(banks, groups, out):
                selected[out] = [i for _, ids in groups for i in ids]

            def launch(cmd, stdout, stderr, check):
                self.assertTrue(check)
                self.assertEqual(cmd[0].name, "run_safe.sh")
                self.assertEqual(cmd[1], args.screen)
                mode = cmd[4]
                ids = selected[cmd[-2]] if mode == "variant" else []
                kl = {"base": .03, "six": .02, "variant": .019}[mode]
                stdout.write(log(mode, ids, [(cmd[-1].name, 4, 3, kl)]))

            with patch.object(sweep, "wait_for_gpu") as guard, patch.object(mix, "materialize", side_effect=materialize), \
                    patch.object(sweep.subprocess, "run", side_effect=launch) as run, \
                    contextlib.redirect_stdout(io.StringIO()):
                sweep.search(args)
            self.assertEqual(run.call_count, 2 + 26 + 2 + 8 + 3)
            self.assertEqual(guard.call_count, run.call_count)
            doc = json.loads((args.output / "selection.json").read_text())
            self.assertEqual(doc["format"], "overlay")
            audit = json.loads((args.output / "audit.json").read_text())
            self.assertEqual(audit["evaluated"], doc["policy"]["id"])
            self.assertFalse(audit["quality_pass"])
            self.assertEqual(audit["quality_choice"], "native")
            scores = audit["scores"]
            scores[audit["evaluated"]]["top1"] = 1.
            self.assertTrue(sweep.audit_result(doc, scores)["quality_pass"])
            self.assertEqual(doc["policy"]["saved_visit_bytes"], 17 * (mix.Q6_BYTES - mix.Q4_BYTES))
            with self.assertRaises(FileExistsError):
                sweep.search(args)


if __name__ == "__main__":
    unittest.main()
