"""Fixed-source controls for the two HyNomas throw protocols."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import scene_skip_gallery as gallery
import scene_throw_hy as hy
from scene_throw_prompts import prompts


class SkipShots(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.photo = self.path / "photo.png"
        self.phases = self.path / "phases.json"
        Image.new("RGB", (512, 512)).save(self.photo)
        self.phases.write_text(json.dumps(prompts()))

    def test_same_reference_and_action_across_seeds(self):
        base = self.path / "high"
        hy.prepare(base, self.photo, self.phases)
        old = hy.check_input(base)
        self.assertEqual(old["seed"], 9017)
        self.assertEqual(hy.read_json(base / "prompts.json")["action"], hy.ACTION)
        hashes = set()
        for seed in (9017, 35161, 52489):
            run = self.path / str(seed)
            hy.prepare(run, self.photo, self.phases, skip_seed=seed)
            info = hy.check_input(run)
            self.assertEqual(info["seed"], seed)
            self.assertEqual(info["source_sha256"], old["source_sha256"])
            text = hy.read_json(run / "prompts.json")
            self.assertEqual(text["reference"], prompts()["held"])
            self.assertIn("skipping stones", text["action"])
            self.assertNotRegex(text["action"], r"\d|meters per second")
            hashes.add(info["prompts_sha256"])
        self.assertEqual(len(hashes), 1)
        self.assertNotIn(old["prompts_sha256"], hashes)

    def test_rejects_mixed_experiments(self):
        run = self.path / "trial"
        with self.assertRaises(ValueError):
            hy.prepare(run, self.photo, self.phases, skip_seed=0)
        self.assertFalse(run.exists())
        hy.prepare(run, self.photo, self.phases)
        info = hy.check_input(run)
        info["seed"] = 35161
        (run / "input.json").write_text(json.dumps(info))
        with self.assertRaisesRegex(ValueError, "seed"):
            hy.check_input(run)

    def test_seed_changes_both_noise_streams_without_mutating_photo(self):
        ref = torch.zeros(hy.SHAPE)
        old = hy.noise_pair(torch, ref)
        variants = [hy.noise_pair(torch, ref, s) for s in (9017, 35161, 52489)]
        for i in (0, 1):
            self.assertTrue(torch.equal(old[i], variants[0][i]))
            for j in range(3):
                for k in range(j):
                    self.assertFalse(torch.equal(variants[j][i], variants[k][i]))
        self.assertFalse(ref.count_nonzero())

    @patch.object(gallery, "check_video")
    def test_review_must_belong_to_the_correct_render(self, probe):
        for seed in hy.SKIP_SEEDS:
            folder = self.path / str(seed)
            hy.prepare(folder, self.photo, self.phases, skip_seed=seed)
            video = folder / "throw.mp4"
            video.write_bytes(str(seed).encode())
            hy.write_json(
                folder / "run.json",
                {
                    "seed": seed,
                    "sigmas": [1, 0],
                    "cache_sigma": 0.206897,
                    "reference_sha256": "b" * 64,
                    "history_sha256": hy.sha(b"history" + video.read_bytes()),
                    "noise_sha256": hy.sha(b"noise" + video.read_bytes()),
                },
            )
            hy.write_json(
                folder / "decode.json",
                {
                    "width": 416,
                    "height": 416,
                    "frames": 120,
                    "fps": 24,
                    "decoder_sha256": "c" * 64,
                    "inputs_sha256": {"noise": "d" * 64},
                    "video_sha256": hy.file_sha(video),
                },
            )
        review = {
            "sha256": hy.file_sha(self.path / "9017/throw.mp4"),
            "frames": [[0, "A"], [10, "B"], [30, "C"], [119, "D"]],
            "note": "Manual check",
        }
        path = self.path / "review.json"
        hy.write_json(path, {"9017": review})
        clips, _ = gallery.load_clips(self.path)
        self.assertEqual(probe.call_count, 3)
        self.assertEqual(clips[0]["frames"], review["frames"])
        path.write_text(json.dumps({"35161": review}))
        with self.assertRaisesRegex(ValueError, "another video"):
            gallery.load_clips(self.path)
        review["frames"][-1][0] = 120
        path.write_text(json.dumps({"9017": review}))
        with self.assertRaisesRegex(ValueError, "bookmark"):
            gallery.load_clips(self.path)

    def test_decode_rejects_swapped_seed_before_gpu(self):
        root = self.path / "9017"
        hy.prepare(root, self.photo, self.phases, skip_seed=9017)
        hy.write_json(root / "run.json", {"seed": 35161})
        with self.assertRaisesRegex(ValueError, "seed"):
            hy.decode(root)
