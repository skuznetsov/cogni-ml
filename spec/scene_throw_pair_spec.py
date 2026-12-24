"""Negative controls for the reference-caption ablation."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import scene_skip_pair as pair
import scene_throw_hy as hy
from scene_throw_prompts import PHASES, prompts


class GripCaptionPair(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.a, self.b = root / "a", root / "b"
        photo, phases = root / "source.png", root / "prompts.json"
        Image.new("RGB", (512, 512)).save(photo)
        hy.write_json(phases, prompts())
        for seed in hy.SKIP_SEEDS:
            hy.prepare(self.a / str(seed), photo, phases, skip_seed=seed)
        pair.prepare_pair(self.a, self.b)

    def test_remove_one_sentence_only(self):
        for seed in hy.SKIP_SEEDS:
            a, b = (
                hy.read_json(p / str(seed) / "prompts.json") for p in (self.a, self.b)
            )
            self.assertIn(PHASES["held"], a["reference"])
            self.assertEqual(
                b, {**a, "reference": a["reference"].replace(PHASES["held"] + " ", "")}
            )
        with self.assertRaises(FileExistsError):
            pair.prepare_pair(self.a, self.b)
        with self.assertRaises(ValueError):
            pair.prepare_pair(self.b, self.a.parent / "c")

    def test_rejects_second_edit_with_valid_file_hashes(self):
        path = self.b / "9017"
        phases = hy.read_json(path / "phase-prompts.json")
        phases["held"] = phases["held"].replace("fixed camera", "moving camera")
        inp = hy.check_input(path)
        for filename, field, value in (
            ("phase-prompts.json", "phase_prompts_sha256", phases),
            (
                "prompts.json",
                "prompts_sha256",
                {"reference": phases["held"], "action": hy.SKIP_ACTION},
            ),
        ):
            (path / filename).write_text(json.dumps(value))
            inp[field] = hy.file_sha(path / filename)
        (path / "input.json").write_text(json.dumps(inp))
        hy.check_input(path)
        with self.assertRaisesRegex(ValueError, "captions"):
            pair.check_captions(path, 9017, pair.without_hold())

    def test_matching_inputs_even_if_output_does_not_change(self):
        for root in (self.a, self.b):
            for seed in hy.SKIP_SEEDS:
                path = root / str(seed)
                for key, caption in hy.read_json(path / "prompts.json").items():
                    data = path / f"{key}.text.npy"
                    np.save(data, np.array([len(caption)]))
                    hy.write_json(
                        path / f"{key}.text.json",
                        dict(
                            array_sha256=hy.file_sha(data),
                            prompt_sha256=hy.sha(caption.encode()),
                            state=26,
                        ),
                    )
                ref = np.zeros(hy.SHAPE, dtype=np.float32)
                digest = hy.save_array(path / "reference.npy", ref)
                hy.save_array(path / "sample.npy", ref)
                hy.write_json(
                    path / "run.json",
                    dict(
                        seed=seed,
                        reference_sha256=digest,
                        sample_sha256=digest,
                        steps=[{"sha256": digest}] * 8,
                        noise_sha256=str(seed),
                        history_sha256="history",
                        sigmas=list(range(9)),
                        cache_sigma=0.2,
                        torch="test",
                    ),
                )
                latent = hy.sha(
                    np.concatenate((ref[-5:], ref)).transpose(3, 0, 1, 2).tobytes()
                )
                hy.write_json(
                    path / "decode.json",
                    dict(
                        decoder_sha256="binary",
                        inputs_sha256=dict(
                            latent=latent, noise="noise", cos="cos", sin="sin"
                        ),
                    ),
                )
        pair.check_pair(self.a, self.b)
        for file, key in (
            ("run", "noise_sha256"),
            ("run", "history_sha256"),
            ("run", "seed"),
            ("reference.text", "prompt_sha256"),
            ("action.text", "array_sha256"),
            ("decode", "decoder_sha256"),
        ):
            with self.subTest(key=key):
                path = self.b / "35161" / (file + ".json")
                original = path.read_text()
                path.write_text(json.dumps({**json.loads(original), key: "swapped"}))
                with self.assertRaises(ValueError):
                    pair.check_pair(self.a, self.b)
                path.write_text(original)
