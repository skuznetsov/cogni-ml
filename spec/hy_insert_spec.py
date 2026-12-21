"""Falsifiers for paired insert probes and transfer without test calibration."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from hy_insert_panel import build
from hy_insert_score import (
    aggregate,
    features,
    pixel_features,
    project,
    recenter,
    report,
    shifts,
    validate,
)
from hy_pivot_encode import pixels, requests
from hy_qk_probe import DEPTH, HEADS, joint_logits, records


class InsertFixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.root = Path(folder.name)
        build(cls.root)
        cls.jobs = requests(cls.root)
        cls.labels = json.loads((cls.root / "labels.json").read_text())
        cls.sites = json.loads((cls.root / "sites.json").read_text())
        cls.images = {k: pixels(job["image"]) for k, job in cls.jobs.items()}

    def test_one_still_opaque_cover_and_controlled_variants(self):
        validate(self.labels, self.jobs, self.sites, self.images)
        self.assertEqual(len(self.jobs), 88)
        self.assertEqual(sum(r["keys"][0] == r["keys"][1] for r in self.labels), 8)
        for i in range(8):
            variants = {r["group"]: r["keys"] for r in self.labels if r["layout"] == i}
            for side, key in enumerate(variants["new"]):
                x, y = self.sites[key][0]
                v, u = np.indices((256, 256))
                for g, radius in (("cap", 18), ("insert", 40), ("hidden", 40)):
                    diff = np.any(
                        self.images[key] != self.images[variants[g][side]], axis=2
                    )
                    self.assertTrue(diff.any())
                    self.assertFalse(
                        diff[(u - x) ** 2 + (v - y) ** 2 > radius**2].any()
                    )
                self.assertEqual(
                    pixel_features(self.images[key], self.sites[key])["rgb"].shape,
                    (65, 65, 3),
                )

    def test_displaced_site_leak_and_contaminated_background_fail(self):
        a, b = self.labels[0]["keys"]
        sites = self.sites | {b: self.sites[b][::-1]}
        with self.assertRaisesRegex(ValueError, "geometry"):
            validate(self.labels, self.jobs, sites, self.images)
        leaked = self.jobs | {a: self.jobs[self.labels[8]["keys"][0]]}
        with self.assertRaisesRegex(ValueError, "reuse"):
            validate(self.labels, leaked, self.sites, self.images)
        changed = self.images[a].copy()
        changed[0, 0, 0] ^= 1
        with self.assertRaisesRegex(ValueError, "annulus"):
            validate(self.labels, self.jobs, self.sites, self.images | {a: changed})

    def test_capture_can_read_five_sites_without_labels(self):
        enc = self.root / "encodings"
        enc.mkdir()
        for job in self.jobs.values():
            np.save(enc / Path(job["image"]).stem, np.zeros((8, 8, 32), np.float32))
        labels = self.root / "labels.json"
        old = labels.read_bytes()
        try:
            labels.unlink()
            rows = list(records(self.root, False, inserts=True))
            self.assertEqual([k for k, _, _ in rows], list(self.jobs))
            self.assertEqual(rows[0][2].shape, (5, 64))
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                list(records(self.root, True, inserts=True))
        finally:
            labels.write_bytes(old)


class DirectedReadout(unittest.TestCase):
    def test_logits_agree_with_interpolation_of_full_attention_matrix(self):
        rng = torch.Generator().manual_seed(6712)
        q, k = [
            torch.randn(2, 64, HEADS, DEPTH, dtype=torch.float64, generator=rng)
            for _ in range(2)
        ]
        w = torch.rand(2, 5, 64, dtype=q.dtype, generator=rng)
        w = w / w.sum(-1, keepdim=True)
        logits = torch.einsum("bihd,bjhd->bhij", q, k) / DEPTH**0.5
        expected = w[:, None] @ logits @ w[:, None].transpose(-1, -2)
        torch.testing.assert_close(joint_logits(q, k, w), expected.permute(0, 2, 3, 1))

    def test_direction_and_site_ablation(self):
        q = np.zeros((4, 5, 1, 2))
        k = np.zeros_like(q)
        q[:, 0, 0, 0] = 1
        k[:, 1, 0, 0] = [1, -1, 1, -1]
        ref = np.array([[0, 1]])
        f = dict(features(dict(q=q, k=k, logits=np.zeros((4, 5, 5, 1))), ref))
        self.assertEqual(f["qk"].shape, (4, 20, 1))
        self.assertEqual(f["qk"][0, 0, 0], 1)
        self.assertEqual(f["qk"][0, 4, 0], 0)
        for name in ("qk_outer", "qk_base", "qk_fixed", "q", "k"):
            self.assertFalse(
                f[name].any() if name != "q" else np.ptp(f[name], axis=0).any()
            )
        s, _ = aggregate([project(f["qk"], ref)])
        np.testing.assert_allclose(s, [0.5, -0.5, 0.5, -0.5])

    def test_fixed_threshold_order_and_ties(self):
        x = np.array([[4.0, 0], [2.0, 0], [8.0, 1], [6.0, 1], [3.0, 0], [3.0, 0]])
        ref = np.array([[0, 1]])
        s, _ = aggregate([project(x, ref)])
        np.testing.assert_allclose(s, [0.5, -0.5, 2.5, 1.5, 0, 0])
        self.assertEqual(
            report(s[2:].reshape(2, 2)), dict(hinge=1, slide=0, both=0, order=1, ties=1)
        )
        x[-1, 0] = 1e6
        a, _ = aggregate([project(x, ref)])
        np.testing.assert_array_equal(a[:-1], s[:-1])
        b, _ = aggregate([project(x, ref[:, ::-1])])
        np.testing.assert_array_equal(b, -a)
        z, p = aggregate([project(np.ones_like(x), ref)])
        self.assertFalse(z.any() or p.any())

    def test_style_and_class_changes_use_the_same_layout(self):
        x = np.array([1.0, 3.0, 10.0, 12.0, 15.0, 17.0, 6.0, 8.0])[:, None]
        matched = {
            "new": np.array([[0, 1], [2, 3]]),
            "finish": np.array([[6, 7], [4, 5]]),
        }
        self.assertEqual(shifts(x, matched), {"finish": 25.0, "swap": 4.0})

    def test_calibration_never_sees_own_layout_or_companion_view(self):
        x = np.tile([4.0, 2.0], (8, 1))
        bank = x.copy()
        bank[0, 0] += 800
        adjusted = recenter(x, bank)
        np.testing.assert_array_equal(adjusted[::2], np.tile([1.0, -1.0], (4, 1)))
        np.testing.assert_array_equal(adjusted[1::2], np.tile([-99.0, -101.0], (4, 1)))
        self.assertEqual(report(adjusted)["both"], 4)

    def test_all_blocks_share_one_denominator(self):
        x = np.array([[1.0], [-1.0], [1.0]])
        y = np.array([[2.0], [-2.0], [-2.0]])
        ref = np.array([[0, 1]])
        s, p = aggregate([project(v, ref) for v in (x, y)])
        np.testing.assert_allclose(p[:, 2], [0.5, -0.5])
        self.assertAlmostEqual(s[2], -0.3)
