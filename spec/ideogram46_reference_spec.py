import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
from ideogram4.pipeline_ideogram4_6 import Ideogram4_6Pipeline, Ideogram4_6PipelineConfig
from ideogram4.scheduler import get_schedule_for_resolution, make_step_intervals

spec = importlib.util.spec_from_file_location(
    "ideogram46_reference", Path(__file__).parents[1] / "scripts" / "ideogram46_reference.py"
)
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)


class TinyTransformer:
    config = SimpleNamespace(in_channels=4)

    def __call__(self, *, llm_features, x, t, **kwargs):
        return x * t.reshape(-1, 1, 1) + llm_features


class TinyPipeline(Ideogram4_6Pipeline):
    def __init__(self):
        self.config = Ideogram4_6PipelineConfig()
        self.conditional_transformer = TinyTransformer()
        self.device = torch.device("cpu")

    def _build_inputs(self, prompts, references, *, height, width):
        image_tokens = (height // 16) * (width // 16)
        cond_len = 3
        total = cond_len + image_tokens
        indicator = torch.zeros((1, total), dtype=torch.long)
        indicator[:, :cond_len] = 1
        return {
            "grid_h": height // 16,
            "grid_w": width // 16,
            "cond_len": cond_len,
            "num_image_tokens": image_tokens,
            "token_ids": torch.arange(total).reshape(1, -1),
            "text_position_ids": torch.zeros((1, total, 3), dtype=torch.long),
            "position_ids": None,
            "segment_ids": None,
            "indicator": indicator,
            "ref_latents": None,
        }

    def _encode_text(self, token_ids, text_position_ids, indicator):
        features = token_ids.float() * indicator
        return features.unsqueeze(-1).expand(-1, -1, 4).contiguous()

    def _decode(self, z, *, grid_h, grid_w):
        return [z.clone()]


class IdeogramReferenceSpec(unittest.TestCase):
    def test_schedule_matches_official_scalar_timesteps(self):
        for height, width in [(256, 256), (512, 512), (768, 1024), (4096, 4096)]:
            transform = get_schedule_for_resolution(
                (height, width), known_mean=1.25, std=2.25, alpha=0.25
            )
            intervals = make_step_intervals(12)
            sigmas = [transform(interval.unsqueeze(0)).item() for interval in intervals]
            expected = [(sigmas[i + 1], sigmas[i]) for i in range(11, -1, -1)]
            self.assertEqual(reference.local_schedule(height, width), expected)

    def test_seeded_reverse_euler_loop_matches_official_pipeline(self):
        pipeline = TinyPipeline()
        (expected,) = pipeline("A red teapot", height=256, width=256, seed=1729)
        for compact in (False, True):
            actual, timings = reference.generate(
                pipeline, "A red teapot", 256, 256, 1729, compact_text=compact
            )
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            self.assertEqual(
                set(timings), {"conditioning_seconds", "denoise_seconds", "decode_seconds"}
            )


    def test_conditioning_ab_checks_only_the_real_text_positions(self):
        pipeline = TinyPipeline()
        inputs = pipeline._build_inputs(["A red teapot"], [[]], height=256, width=256)
        measurements = reference.compare_conditioning(pipeline, inputs)
        self.assertTrue(measurements["identical"])
        self.assertEqual(measurements["max_abs_delta"], 0)
        self.assertEqual(measurements["text_tokens"], 3)
        self.assertEqual(measurements["image_tokens"], 256)
        self.assertEqual(len(measurements["elapsed_seconds"]["full"]), 3)
        self.assertEqual(len(measurements["elapsed_seconds"]["compact"]), 3)


if __name__ == "__main__":
    unittest.main()
