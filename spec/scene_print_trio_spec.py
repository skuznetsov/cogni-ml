"""Falsifiers for three-way ownership, absence, and score transport."""

import unittest
from itertools import permutations

import numpy as np

from scene_print_controls import render
from scene_print_trio import LAYOUTS, OUTER, SEEDS, frame, routes, sample, sites
from scene_print_trio_bends import bend
from scene_print_trio_score import MATCHES, assign, flexible, latent, matrices, metrics, paths
from scene_print_twins import routing_scores


class FixtureSpec(unittest.TestCase):
    def test_balanced_roles_distinct_layouts_and_fixed_endpoints(self):
        tops, skirts = set(), set()
        for desc in LAYOUTS.values():
            tops.update((x, desc["y"]) for x in desc["top"])
            skirts.update((x, desc["bottom"]) for x in desc["hem"])
            rgb, dress, _ = render(np.ones((512, 512), bool), int(desc["source"][-1]))
            batch = routes(desc)
            self.assertEqual(len(set(batch)), 9)
            expected = [-1] + [i for i in range(3) if i != desc["absent"]]
            for roles in zip(*batch[:6]):
                self.assertEqual(sorted(roles), sorted(expected * 2))
            for roles in zip(*batch[6:]):
                self.assertEqual(sorted(roles), [0, 1, 2])
            groups = {}
            images = set()
            for truth in batch:
                out = frame(rgb, dress, desc, truth)
                images.add(out.tobytes())
                outer = out[np.r_[:176, 336:512]].tobytes()
                self.assertTrue(groups.setdefault(-1 in truth, outer) == outer)
                if desc["source"] == "l3":
                    # The disconnected top must retain its sleeve ends.
                    for x in desc["top"]:
                        self.assertGreater((out[218:230, x + 31 : x + 60, 0] > 220).sum(), 10)
            self.assertEqual(len(images), 9)
        self.assertEqual((len(tops), len(skirts)), (6, 6))
        self.assertEqual(int(OUTER.sum()), 704)

    def test_bending_is_interior_only_and_does_not_erase_foreground(self):
        rgb, dress, _ = render(np.ones((512, 512), bool), 3)
        image = frame(rgb, dress, LAYOUTS["B"], [1, -1, 0])
        curved = bend(image, -1)
        self.assertFalse(np.array_equal(image, curved))
        for start, end in [(0, 208), (336, 512)]:
            np.testing.assert_array_equal(image[start:end], curved[start:end])
        np.testing.assert_array_equal(np.sort(image, axis=1), np.sort(curved, axis=1))

    def test_native_sites_and_equalized_samples(self):
        for desc in LAYOUTS.values():
            case = dict(
                tops=[[x, desc["y"]] for x in desc["top"]],
                skirts=[[x, desc["bottom"]] for x in desc["hem"]],
            )
            all_rows = sum(sites(case).values(), [])
            self.assertEqual(len(set(all_rows)), 52)
            self.assertTrue(all(0 <= v < 1024 for v in all_rows))
            clean = np.random.default_rng(88).normal(size=(1024, 64)).astype("f")
            for seed in SEEDS:
                for truth in routes(desc):
                    case["truth"] = truth
                    z = sample(clean, case, seed)
                    patches = [z[sites(case)[f"hem{i}"]].tobytes() for i in range(3) if i in truth]
                    self.assertEqual(len(set(patches)), 1)
                    case["truth"] = truth[::-1]
                    self.assertTrue(np.array_equal(z, sample(clean, case, seed)))


class DetectionSpec(unittest.TestCase):
    def test_all_injections_and_the_forced_median(self):
        self.assertEqual(len(MATCHES), 34)
        for values in permutations((-5, 2, 8)):
            x = np.zeros((3, 3))
            x[:, 2] = values
            pred, ties = assign(x, [0, 2])
            self.assertEqual(ties, 1)
            self.assertEqual(pred.index(-1), values.index(2))
            self.assertEqual(pred.index(2), values.index(8))
            self.assertEqual(assign(x + np.array([[1], [-10], [7]]), [0, 2])[0], pred)
        self.assertEqual(assign(np.zeros((3, 3))), ([-1, -1, -1], 34))
        self.assertEqual(assign(np.zeros((3, 3)), [0, 2])[1], 6)
        self.assertEqual(assign(-np.ones((3, 3)))[0], [-1, -1, -1])
        self.assertEqual(assign(np.eye(3) - 0.1)[0], [0, 1, 2])
        with self.assertRaises(ValueError):
            assign(np.full((3, 3), np.nan))

    def test_prediction_cannot_get_credit_for_extra_missing_tops(self):
        cases = {"p": {"truth": [1, 0, -1]}, "f": {"truth": [0, 1, 2]}}
        m = metrics(cases, [("p", [-1, 0, -1]), ("f", [0, -1, 2])])
        self.assertEqual(m["missing_owner"], 0)
        self.assertEqual(m["missing_tp"], 1)
        self.assertEqual(m["missing_fp"], 2)
        self.assertEqual(m["full_false_missing"], 1)
        self.assertEqual(m["correct_links"], 3)
        self.assertEqual(m["links"], 5)

    def test_two_way_difference_agrees_with_previous_readout(self):
        rng = np.random.default_rng(88)
        names = ["bar"] + [
            f"{site}{i}" for site in ("top", "upper", "wall", "hem") for i in range(3)
        ]
        taps = {name: rng.normal(size=(3, 2, 4, 5, 8)).astype("f") for name in names}
        selected = [
            dict(query=q, layer=i % 3, head=i % 5)
            for i, q in enumerate(("upper", "bodice", "upper_minus_bar", "bodice_minus_bar") * 2)
        ]
        scores = matrices(taps, selected)
        for i, j in permutations(range(3), 2):
            q = dict(
                bodice=taps[f"top{i}"],
                upper=taps[f"upper{i}"],
                wall=taps[f"wall{i}"],
                second=taps[f"top{j}"],
                second_upper=taps[f"upper{j}"],
                second_wall=taps[f"wall{j}"],
                bar=taps["bar"],
            )
            k = dict(left=taps["hem0"], right=taps["hem2"])
            old = routing_scores(q, k, selected)
            for name, a in scores.items():
                expected = old["global_bodice" if name == "all_heads" else name]
                self.assertAlmostEqual(a[i, 2] - a[i, 0] - a[j, 2] + a[j, 0], expected, places=11)

    def test_unknown_count_depends_on_connecting_evidence(self):
        tops = [(96, 144), (240, 144), (400, 144)]
        hems = [(x, 352) for x, _ in tops]
        z = np.zeros((32, 32, 64), dtype="f")
        z[6:25, 5:7] = 1
        z[6:12, 14:16] = 1
        z[6:25, 24:26] = 1
        self.assertEqual(assign(latent(z.reshape(1024, 64), tops, hems))[0], [0, -1, 2])
        z[12:25, 14:16] = 1
        self.assertEqual(assign(latent(z.reshape(1024, 64), tops, hems))[0], [0, 1, 2])
        evidence = z[..., 0].copy()
        evidence[12:19] = 0
        for tracker in (paths, flexible):
            self.assertEqual(assign(tracker(evidence, tops, hems))[0], [-1, -1, -1])
            self.assertEqual(assign(tracker(z[..., 0], tops, hems))[0], [0, 1, 2])
        with self.assertRaises(ValueError):
            flexible(evidence, tops, tops)
        self.assertEqual(assign(latent(np.zeros((1024, 128)), tops, hems))[0], [-1, -1, -1])
