import copy
import importlib.util
from pathlib import Path
import unittest


spec = importlib.util.spec_from_file_location(
    "macos_benchmark", Path(__file__).resolve().parents[1] / "scripts/macos_benchmark.py"
)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


class ComparisonTest(unittest.TestCase):
    def setUp(self):
        self.baseline = {
            "contract": {"schema": 1, "revision": "abc", "models": {"backbone": "123"}},
            "cases": {
                "code-greedy": {
                    "inputs": 1536,
                    "prefix": 0,
                    "outputs": 128,
                    "prompt_sha256": "prompt",
                    "output_sha256": "output",
                    "metrics": {"tg_tps": {"median": 50.0, "min": 45.0, "max": 55.0}},
                }
            },
        }
        self.candidate = copy.deepcopy(self.baseline)
        self.candidate["cases"]["code-greedy"]["metrics"]["tg_tps"].update(
            median=60.0, min=48.0, max=77.0,
        )

    def test_matched_workload_gets_ratio_despite_different_warmup(self):
        self.baseline["cases"]["code-greedy"]["warmup_profile"] = {"decode": {"gpu_busy_pct": 70.0}}
        self.candidate["cases"]["code-greedy"]["warmup_profile"] = {"decode": {"gpu_busy_pct": 90.0}}
        self.assertEqual(
            bench.compare_reports(self.baseline, self.candidate),
            [("code-greedy", "tg_tps", 50.0, 60.0, 1.2, 55.0, 77.0, 1.4)],
        )

    def test_different_weights_or_engine_revision_reject_comparison(self):
        for field in ("models", "revision"):
            with self.subTest(field=field):
                candidate = copy.deepcopy(self.candidate)
                candidate["contract"][field] = "different"
                with self.assertRaisesRegex(ValueError, field):
                    bench.compare_reports(self.baseline, candidate)

    def test_different_tokens_reject_comparison(self):
        for field in ("prefix", "prompt_sha256", "output_sha256"):
            with self.subTest(field=field):
                candidate = copy.deepcopy(self.candidate)
                candidate["cases"]["code-greedy"][field] = "different"
                with self.assertRaisesRegex(ValueError, field):
                    bench.compare_reports(self.baseline, candidate)

    def test_matching_prefill_remains_comparable_when_decode_differs(self):
        for report in (self.baseline, self.candidate):
            report["cases"]["pp-2048"] = {
                "inputs": 2048, "prefix": 0, "outputs": 0,
                "prompt_sha256": "prefill", "output_sha256": None,
                "metrics": {"prefill_ms": {"median": 10.0, "min": 9.0, "max": 12.0}},
            }
        self.candidate["cases"]["code-greedy"]["output_sha256"] = "different"
        self.candidate["cases"]["pp-2048"]["metrics"]["prefill_ms"].update(
            median=5.0, min=3.0, max=7.0,
        )
        self.assertEqual(
            bench.compare_reports(self.baseline, self.candidate, ["pp-2048"]),
            [("pp-2048", "prefill_ms", 10.0, 5.0, 2.0, 9.0, 3.0, 3.0)],
        )

    def test_kernel_profiles_are_optional_report_metadata_for_comparison(self):
        self.candidate["kernel_profiles"] = {"prose-w1": {"kernels": [{"name": "candidate"}]}}
        self.assertEqual(
            bench.compare_reports(self.baseline, self.candidate),
            [("code-greedy", "tg_tps", 50.0, 60.0, 1.2, 55.0, 77.0, 1.4)],
        )


class WarmupProfileTest(unittest.TestCase):
    def setUp(self):
        self.sample = {
            "inputs": 2048, "prefix": 0, "outputs": 0,
            "prompt_sha256": "prompt", "output_sha256": None,
            "metrics": {"prefill_ms": 10.0},
        }
        self.profile = {
            "prefill": {
                "wall_ms": 30.0, "gpu_ms": 24.0, "gpu_busy_pct": 80.0,
                "ple_read_ms": 2.0, "command_encode_ms": 3.0,
                "gpu_start_wait_ms": 5.0, "first_gpu_start_wait_ms": 4.0,
                "first_commit_ms": 1.0,
            },
        }
        self.warmup = {
            **self.sample, "metrics": {"prefill_ms": 30.0}, "warmup_profile": self.profile,
        }

    def test_warmup_profile_is_reported_outside_measured_statistics(self):
        result = bench.summarize_samples({"pp-2048": [self.warmup, self.sample]}, 1)
        self.assertEqual(result["pp-2048"]["warmup_profile"], self.profile)
        self.assertEqual(result["pp-2048"]["metrics"]["prefill_ms"]["samples"], [10.0])

    def test_profile_is_only_allowed_on_warmup(self):
        for records in (
            [self.sample, self.sample],
            [self.warmup, {**self.sample, "warmup_profile": self.profile}],
        ):
            with self.subTest(records=records):
                with self.assertRaisesRegex(ValueError, "warmup profile"):
                    bench.summarize_samples({"pp-2048": records}, 1)


class KernelProfileTest(unittest.TestCase):
    def setUp(self):
        self.cases = {
            "prose-greedy": {"prompt_sha256": "prose-prompt"},
            "pp-2048": {"prompt_sha256": "prefill-prompt"},
        }
        self.profiles = {
            "prose-w1": {
                "case": "prose-w1", "width": 1, "position": 96,
                "prompt_sha256": "prose-prompt", "output_id": 42,
                "metadata": {"source": "warmup"}, "dispatches": 1, "omitted_dispatches": 0,
                "kernels": [{"launches": 1, "timed_launches": 1, "gpu_ms": 1.0}],
            },
            "prose-w2": {
                "case": "prose-w2", "width": 2, "position": 96,
                "prompt_sha256": "prose-prompt", "output_id": 42,
                "metadata": {"source": "warmup"}, "dispatches": 1, "omitted_dispatches": 0,
                "kernels": [{"launches": 1, "timed_launches": 1, "gpu_ms": 1.0}],
            },
            "pp-w2048": {
                "case": "pp-w2048", "width": 2048, "position": 0,
                "prompt_sha256": "prefill-prompt", "output_id": 7,
                "metadata": {"source": "warmup"}, "dispatches": 1, "omitted_dispatches": 0,
                "kernels": [{"launches": 1, "timed_launches": 1, "gpu_ms": 1.0}],
            },
        }

    def test_profiles_are_routed_outside_scored_samples_and_preserved(self):
        samples = {}
        profiles = {}
        scored = {
            "case": "prose-greedy", "inputs": 1536, "prefix": 0, "outputs": 128,
            "prompt_sha256": "prose-prompt", "output_sha256": "out",
            "metrics": {"tg_tps": 50.0},
        }
        for record in (
            scored,
            {"kernel_profile": self.profiles["prose-w1"]},
            {"kernel_profile": self.profiles["prose-w2"]},
            {"kernel_profile": self.profiles["pp-w2048"]},
        ):
            bench.ingest_runner_record(record, samples, profiles)

        result = bench.validate_kernel_profiles(profiles, "qwen4", self.cases)
        self.assertEqual(samples, {"prose-greedy": [scored]})
        self.assertEqual(result, self.profiles)
        self.assertEqual(result["prose-w1"]["metadata"], {"source": "warmup"})

    def test_requires_exactly_the_three_qwen4_profiles(self):
        for profiles in (
            {name: profile for name, profile in self.profiles.items() if name != "pp-w2048"},
            {**self.profiles, "unexpected": {"case": "unexpected"}},
        ):
            with self.subTest(profiles=profiles):
                with self.assertRaisesRegex(ValueError, "kernel profile"):
                    bench.validate_kernel_profiles(profiles, "qwen4", self.cases)

    def test_rejects_wrong_geometry_digest_output_id_and_kernel_shape(self):
        mutations = (
            ("width", 2, "width"),
            ("position", 95, "position"),
            ("prompt_sha256", "other-prompt", "prompt_sha256"),
            ("output_id", "42", "output_id"),
            ("kernels", [], "kernels"),
        )
        for field, value, message in mutations:
            with self.subTest(field=field):
                profiles = copy.deepcopy(self.profiles)
                profiles["prose-w1"][field] = value
                with self.assertRaisesRegex(ValueError, message):
                    bench.validate_kernel_profiles(profiles, "qwen4", self.cases)

        profiles = copy.deepcopy(self.profiles)
        profiles["prose-w2"]["output_id"] = 43
        with self.assertRaisesRegex(ValueError, "output_id"):
            bench.validate_kernel_profiles(profiles, "qwen4", self.cases)

    def test_rejects_inconsistent_dispatch_and_sample_counts(self):
        profiles = copy.deepcopy(self.profiles)
        profiles["prose-w1"]["dispatches"] = 2
        with self.assertRaisesRegex(ValueError, "dispatch"):
            bench.validate_kernel_profiles(profiles, "qwen4", self.cases)

        profiles = copy.deepcopy(self.profiles)
        profiles["prose-w1"]["kernels"][0]["timed_launches"] = 2
        with self.assertRaisesRegex(ValueError, "sampled"):
            bench.validate_kernel_profiles(profiles, "qwen4", self.cases)

    def test_unsupported_counter_samples_still_allow_recorded_launch_geometry(self):
        profiles = copy.deepcopy(self.profiles)
        profile = profiles["prose-w1"]
        profile["dispatches"] = 3
        profile["omitted_dispatches"] = 2
        profile["kernels"][0]["timed_launches"] = 0
        profile["kernels"][0]["gpu_ms"] = None
        self.assertEqual(bench.validate_kernel_profiles(profiles, "qwen4", self.cases), profiles)

    def test_kernel_profiles_are_rejected_for_inkling(self):
        self.assertEqual(bench.validate_kernel_profiles({}, "inkling2", {}), {})
        with self.assertRaisesRegex(ValueError, "Qwen4"):
            bench.validate_kernel_profiles(self.profiles, "inkling2", self.cases)

    def test_duplicate_profile_record_is_rejected(self):
        profiles = {}
        samples = {}
        record = {"kernel_profile": self.profiles["prose-w1"]}
        bench.ingest_runner_record(record, samples, profiles)
        with self.assertRaisesRegex(ValueError, "duplicate kernel profile"):
            bench.ingest_runner_record(record, samples, profiles)


if __name__ == "__main__":
    unittest.main()
