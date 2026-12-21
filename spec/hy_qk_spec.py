"""CPU falsifiers for joint probes, including paired selection and class leakage."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

import hy_qk_score as score
from hy_qk_probe import directional, locations, sample, signature, verify, HEADS, DEPTH
from hy_qk_families import class_scores, evaluate, role_score, arm_report, recalibrate


class StillQueries(unittest.TestCase):
    def setUp(self):
        self.job = dict(
            points=[[64, 80], [161, 102]], feet=[[56, 192], [163, 205]], grab=[112, 95]
        )
        self.w = torch.from_numpy(locations(self.job))[None]

    def test_interpolation_and_channel_centering(self):
        w = self.w
        x = torch.arange(64, dtype=torch.float64).reshape(1, 64, 1, 1)
        expected = w @ (x.reshape(64, 1) - 31.5)
        torch.testing.assert_close(sample(x, w), expected)
        torch.testing.assert_close(sample(x + 100, w), expected)
        v = locations(dict(self.job, feet=None))
        np.testing.assert_equal(v[:5], v[[0] * 5])
        np.testing.assert_equal(v[5:10], v[[5] * 5])
        np.testing.assert_allclose(v.sum(-1), 1)

    def test_direction_against_all_logits(self):
        g = torch.Generator().manual_seed(83)
        q, k = [
            torch.randn(1, 64, HEADS, DEPTH, dtype=torch.float64, generator=g)
            for _ in range(2)
        ]
        raw = (q.transpose(1, 2) @ k.transpose(1, 2).transpose(-2, -1)) / DEPTH**0.5
        w = self.w[:, None, [0, 5, 10]]
        ab = w @ raw @ w.transpose(-2, -1)
        want = torch.stack([ab[:, :, 2, :2], ab[:, :, :2, 2]], dim=1).transpose(-1, -2)
        torch.testing.assert_close(directional(q, k, self.w), want)
        torch.testing.assert_close(directional(k, q, self.w), want.flip(1))

    def test_corrupt_replay_fails(self):
        a = np.ones((3, 2))
        verify({"q": a}, 2, 0)
        for value in (0, np.nan):
            a[2, 0] = value
            with self.assertRaises(ValueError):
                verify({"q": a}, 2, 0)
        with self.assertRaises(ValueError):
            verify({"k": np.ones((2, 2))}, 1, 1e-7)

    def test_reject_reordered_sites(self):
        with TemporaryDirectory() as t, patch.object(score, "BLOCKS", 1):
            d = Path(t)
            (d / "maps").mkdir()
            x = np.ones((64, 32), np.float32)
            w = self.w[0].numpy()
            np.savez(d / "maps/00.npz", block=0, signature=[signature("a", x, w)])
            with self.assertRaisesRegex(ValueError, "reordered"):
                list(score.layers(d, [("a", x, w[::-1])], False))

    def test_reusing_reference_image_in_test_fails_even_under_another_key(self):
        rows, jobs = [], {}
        for group, n in (("near", 8), ("remote", 8), ("paint", 1)):
            for i in range(n):
                for ans in (0, 1):
                    key = f"{group}-{i}-{ans}"
                    rows.append(
                        dict(
                            group=group,
                            pair=f"{group}-{i}",
                            key=key,
                            id=key,
                            answer=ans,
                        )
                    )
                    jobs[key] = self.job | dict(image=f"/first/{key}.png")
        reference, test = score.split(rows, jobs)
        self.assertEqual((len(reference), len(test)), (32, 2))
        jobs["paint-0-0"]["image"] = "/other/near-0-1.png"
        with self.assertRaisesRegex(ValueError, "reference split"):
            score.split(rows, jobs)

    def test_pair_exclusion_and_candidate_permutation(self):
        x = np.zeros((5, 2, 1, 1, 2))
        for i in range(4):
            x[i, i % 2, 0, 0, i // 2] = 1
        x[4, 0, 0, 0] = [1, 1]
        pairs = np.array([[0, 1], [2, 3]])
        s, cv = score.role(x, pairs)
        # Unique pair features are useless once the companion view is also held out.
        self.assertEqual(cv.max(), 0)
        self.assertEqual(float(s[4, 0, 0, 0]), 1)
        x[4] = x[4, ::-1].copy()
        swapped, cv2 = score.role(x, pairs)
        np.testing.assert_equal(swapped[4], s[4, ::-1])
        np.testing.assert_equal(cv2, cv)
        np.testing.assert_equal(swapped[:4], s[:4])

    def test_pairs_take_priority_over_more_single_hits(self):
        a = np.zeros((4, 2, 2))
        a[:, 0, 0] = 1
        a[0, :, 1] = 1
        best = score.choose([a, a])
        self.assertEqual(best, dict(block=0, head=1, both=1, wins=2))

    def test_held_out_labels_cannot_affect_directions(self):
        x = np.tile(np.eye(3), (2, 1))[:, None, None]
        ref = np.array([True] * 3 + [False] * 3)
        a = class_scores(x, np.array([0, 1, 2, 0, 1, 2]), ref)
        b = class_scores(x, np.array([0, 1, 2, 2, 0, 1]), ref)
        np.testing.assert_equal(a, b)
        np.testing.assert_equal(b[3:, 0], np.eye(3))

    def test_withheld_family_has_no_vote(self):
        scores = np.array([[0, 0, 0], [0, 2, 80], [2, 1, 80]], float)
        report = evaluate(scores, np.arange(3))
        self.assertEqual(report["correct"], 1)
        self.assertEqual(report["confusion"][0][-1], 1)
        unseen = report["by_reference"]["seesaw"]
        self.assertEqual((unseen["hinge_hits"], unseen["slide_hits"]), (1, 1))
        self.assertEqual(arm_report(np.zeros((1, 3, 3)))["correct"], 0)

    def test_disjoint_calibration_halves(self):
        x = np.tile(np.eye(3)[None, :, None, :], (24, 1, 1, 1))
        split = np.repeat(["reference", "transfer"], 12)
        index = np.tile(np.arange(12), 2)
        x[12:] = x[12:, [2, 0, 1]]
        old = recalibrate(x, split, index, "reference")
        new = recalibrate(x, split, index, "transfer")
        self.assertEqual(arm_report(old)["correct"], 0)
        self.assertEqual(arm_report(new)["complete"], 12)
        x[12:18] = 0
        # Erasing half the reference bank must remove the other half's predictions.
        self.assertEqual(
            arm_report(recalibrate(x, split, index, "transfer"))["correct"], 0
        )

    def test_within_frame_predictions_follow_descriptors(self):
        x = np.tile(np.eye(3)[None, :, None, :], (3, 1, 1, 1))
        ref = np.array([True, True, False])
        scores = role_score(x, ref)
        self.assertEqual(arm_report(scores[-1:])["complete"], 1)
        x[-1] = x[-1, [2, 0, 1]]
        p = role_score(x, ref)
        np.testing.assert_equal(p[-1], scores[-1, [2, 0, 1]])
        self.assertEqual(arm_report(p[-1:])["correct"], 0)
