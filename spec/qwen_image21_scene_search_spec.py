"""Adversarial checks for offline full-frame and local Qwen probes."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from qwen_image21_scene_search import (
    PARTS,
    condition,
    fixtures,
    linear,
    mirror_consistency,
    peak,
    same_arm,
    targets,
    train_labels,
    validate,
    verify_native,
)
from qwen_image21_scene_search_wrist import localize


class SceneSearchSpec(unittest.TestCase):
    def test_only_clear_arms_are_scored_and_mirroring_preserves_identity(self):
        subjects, train, test = fixtures()
        self.assertEqual(len(set(train + test)), 38)
        self.assertEqual(sum(i.startswith("ninja22_") for i in test), 25)
        row = subjects["ninja22_044"]
        self.assertEqual(targets(row, False)["palm"], [[69, 161]])
        self.assertEqual(targets(row, True)["palm"], [[122, 161]])
        t = [targets(subjects[i], False) for i in train]
        labels = train_labels(t)
        np.testing.assert_allclose(labels.sum(1), 1, atol=1e-5)
        flipped = train_labels([targets(subjects[i], True) for i in train])
        np.testing.assert_allclose(
            labels.reshape(-1, 16, 16, 4)[:, :, ::-1, :],
            flipped.reshape(-1, 16, 16, 4),
            atol=1e-6,
        )

    def test_ridge_fit_cannot_use_test_features(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(4, 8, 16))
        labels = rng.normal(size=(2, 8, 4))
        a = linear(x, labels)
        x[-1] *= 1e5
        b = linear(x, labels)
        np.testing.assert_array_equal(a[0], b[0])
        self.assertFalse(np.allclose(a[-1], b[-1]))
        with self.assertRaises(ValueError):
            linear(np.zeros_like(x), labels)

    def test_guard_against_old_exporter_and_mismatched_noise(self):
        entries = [
            dict(id=i, noise_number=n, mirror=f, pose=i.removesuffix("_flip") + ".png")
            for i, n, f in [("a", 0, False), ("b", 1, False), ("b_flip", 1, True)]
        ]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "frames.json").write_text(json.dumps(entries))

            def write_log():
                (root / "capture.log").write_text(
                    "\n".join(
                        json.dumps(dict(r, duplicate_checked=j == 0))
                        for j, r in enumerate(entries)
                    )
                )

            write_log()
            self.assertEqual(validate(root, ["a"], ["b"]), ["a", "b", "b_flip"])
            entries[1]["noise_number"] = 0
            write_log()
            with self.assertRaises(ValueError):
                validate(root, ["a"], ["b"])

    def test_two_hits_can_be_on_different_arms(self):
        target = dict(palm=[[0, 0], [150, 0]], elbow=[[0, 20], [150, 20]])
        pred = dict(palm=dict(q=[0, 0]), elbow=dict(q=[150, 20]))
        self.assertFalse(same_arm(target, pred, "q"))
        rows = [
            dict(id="a", flip=False, targets=target, pred=pred),
            dict(
                id="a",
                flip=True,
                targets=dict(palm=[[191, 0], [41, 0]]),
                pred=dict(palm=dict(q=[41, 0])),
            ),
        ]
        self.assertEqual(mirror_consistency(rows)["q"], dict(both=1, same=0))

    def test_forearm_reranking_preserves_the_palm(self):
        scores = np.zeros((4, 256))
        scores[0, 0] = 10
        scores[1, 255] = 10
        scores[1, 2] = 9
        result = condition(scores, 24, 6)
        np.testing.assert_array_equal(result[[0, 2, 3]], scores[[0, 2, 3]])
        self.assertEqual(result[1].argmax(), 2)
        self.assertEqual(scores[1].argmax(), 255)
        with self.assertRaises(ValueError):
            peak(scores[2])

    def test_vae_disagreement_falls_back_without_anatomical_labels(self):
        arm = dict(elbow=[50, 100], palm=[80, 100])
        maps = dict(qmid=np.arange(64), kmid=np.arange(64))
        for direction in (-1, 1):
            row = localize(maps, [65, 100], arm, ([0, 0], [direction, 0]))
            self.assertEqual(row["accepted"], direction > 0)
            p = row["points"]
            self.assertEqual(p["hybrid"], p["axis" if direction > 0 else "midpoint"])

    def test_native_parity_is_required_even_on_training_frames(self):
        ids = ["a", "b"]
        lines = [
            dict(
                id=i,
                layer=3,
                isolated=False,
                points=[[12, 0]] * 4,
                parity_checked=True,
                encode_ms=1,
                prefix_ms=2,
                readout_ms=3,
                total_ms=6,
            )
            for i in ids
        ]
        rows = [
            dict(
                id="b",
                flip=False,
                pred={p: {"q3": [12, 0]} for p in PARTS},
                targets={p: [[0, 0]] for p in PARTS},
            )
        ]
        self.assertEqual(verify_native(lines, ids, rows, 3, False)["max_abs_px"], 0)
        lines[0]["parity_checked"] = False
        with self.assertRaises(ValueError):
            verify_native(lines, ids, rows, 3, False)
        lines[0]["parity_checked"] = True
        lines[1]["points"][0] = [12.0001, 0]
        with self.assertRaisesRegex(ValueError, "hit changed"):
            verify_native(lines, ids, rows, 3, False)
