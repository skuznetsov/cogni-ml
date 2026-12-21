"""Falsifiers for the misleading trim experiment."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from hy_decoy_panel import TRIMS, axes, build, contacts
from hy_decoy_score import (
    banks,
    disjoint,
    peripheral,
    statistics,
    validate,
    validate_holdout,
)
from hy_pivot_encode import pixels, requests


class DecoyFixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        root = Path(tmp.name)
        build(root)
        cls.jobs = requests(root)
        cls.rows = json.loads((root / "labels.json").read_text())
        cls.sites = json.loads((root / "sites.json").read_text())
        cls.images = {k: pixels(j["image"]) for k, j in cls.jobs.items()}

    def test_free_twist_from_maintained_contacts(self):
        for hinge in (True, False):
            p, n = contacts(hinge)
            constraint = np.column_stack((n, p[:, 0] * n[:, 1] - p[:, 1] * n[:, 0]))
            self.assertEqual(np.linalg.matrix_rank(constraint), 2)
            velocity = [0, 0, 1] if hinge else [1, 0, 0]
            np.testing.assert_allclose(constraint @ velocity, 0, atol=1e-10)

    def test_matched_effect_and_held_out_folds(self):
        keys = validate(self.rows, self.jobs, self.sites, self.images)
        self.assertEqual(len(self.jobs), 56)
        index = {k: i for i, k in enumerate(self.jobs)}
        refs = banks(index, keys, [])
        for i in range(8):
            self.assertEqual(keys[i, "hidden"][0], keys[i, "hidden"][1])
            test = {index[k] for t in TRIMS for k in keys[i, t]}
            fit = set(refs[1 + i % 2].flat)
            self.assertFalse(test & fit)
            self.assertEqual(
                fit,
                {
                    index[k]
                    for j in range(8)
                    if j % 2 != i % 2
                    for k in keys[j, "plain"]
                },
            )

    def test_replication_excludes_all_previous_images_and_rejects_reversed_truth(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            build(root, holdout=True)
            jobs = requests(root)
            sites, rows = [
                json.loads((root / f"{n}.json").read_text())
                for n in ("sites", "labels")
            ]
            images = {k: pixels(j["image"]) for k, j in jobs.items()}
            disjoint(self.jobs, jobs)
            validate_holdout(rows, jobs, sites, images)
            with self.assertRaisesRegex(ValueError, "overlap"):
                disjoint(jobs, jobs)
            rows[0]["keys"].reverse()
            with self.assertRaisesRegex(ValueError, "holdout"):
                validate_holdout(rows, jobs, sites, images)

    def test_exchanging_trim_names_fails_even_with_disjoint_masks(self):
        names = {"ring": "rails", "rails": "ring"}
        swapped = [r | {"trim": names.get(r["trim"], r["trim"])} for r in self.rows]
        with self.assertRaisesRegex(ValueError, "trim identity"):
            validate(swapped, self.jobs, self.sites, self.images)

    def test_geometry_center_and_contact_mutations_fail(self):
        key = self.rows[1]["keys"][0]
        points = self.sites[key]
        with self.assertRaisesRegex(ValueError, "geometry"):
            validate(
                self.rows, self.jobs, self.sites | {key: points[::-1]}, self.images
            )
        witness = np.rint(contacts(True)[0][0] @ axes(points) + points[0]).astype(int)
        for (x, y), msg in [
            (points[0], "center"),
            (witness, "contact"),
            ([0, 0], "background"),
        ]:
            changed = self.images[key].copy()
            changed[y, x, 0] ^= 1
            with self.assertRaisesRegex(ValueError, msg):
                validate(self.rows, self.jobs, self.sites, self.images | {key: changed})

    def test_trim_placed_on_working_surface_fails_even_when_delta_is_preserved(self):
        a, b = self.rows[0]["keys"]
        c, d = self.rows[1]["keys"]
        y, x = np.argwhere(np.any(self.images[a] != self.images[b], axis=-1))[0]
        changed = {k: self.images[k].copy() for k in (c, d)}
        for im in changed.values():
            im[y, x, 0] += 1
        with self.assertRaisesRegex(ValueError, "trim"):
            validate(self.rows, self.jobs, self.sites, self.images | changed)


class DecoyScoring(unittest.TestCase):
    def test_outer_readout_omits_center_and_preserves_head_site_order(self):
        obs = {
            n: np.arange(2 * 5 * 3 * 4).reshape(2, 5, 3, 4) + offset
            for n, offset in [("q", 0), ("k", 1000)]
        }
        original = {k: x.copy() for k, x in obs.items()}
        for x in obs.values():
            x[:, 0] = -1
        outer = dict(peripheral(obs))
        self.assertEqual(set(outer), {"q_outer", "k_outer"})
        for n in ("q", "k"):
            np.testing.assert_array_equal(outer[n + "_outer"], original[n][:, 1:])

    def test_oracle_decoration_and_inverted_predictions(self):
        plain = np.tile([1.0, -1.0], (8, 1))
        hidden = np.zeros_like(plain)
        for strength, expected in [(0, 8), (2, 0)]:
            s = statistics(
                dict(
                    plain=plain,
                    ring=plain + strength,
                    rails=plain - strength,
                    hidden=hidden,
                )
            )
            self.assertEqual(s["all_six"], expected)
            self.assertEqual(s["stronger_trim"], 8 - expected)
            self.assertEqual(s["groups"]["matching"]["both"], 8)
            g = s["groups"]["misleading"]
            self.assertEqual(g["both"], expected)
            self.assertEqual(g["reversed"], 8 - expected)
            self.assertEqual(g["lost"], 2 * (8 - expected))
            self.assertEqual(s["groups"]["hidden"]["ties"], 8)
            np.testing.assert_allclose(
                np.subtract(s["joint"], s["trim"]), 2 - 2 * strength
            )

    def test_order_is_insufficient_and_hidden_divergence_fails(self):
        table = {t: np.tile([2.0, 1.0], (8, 1)) for t in TRIMS}
        with self.assertRaisesRegex(ValueError, "hidden"):
            statistics(table)
        table["hidden"] *= 0
        table["plain"][0, 1] = 0
        s = statistics(table)
        self.assertEqual(s["groups"]["plain"]["order"], 8)
        self.assertEqual(s["groups"]["plain"]["both"], 0)
        self.assertEqual(s["all_six"], 0)
