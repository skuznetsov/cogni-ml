"""Falsifiers for the occlusion experiment, independent of local model weights."""

import unittest

import numpy as np

from scene_print_controls import render
from scene_print_occluded import FULL, HIDDEN, PANEL, SEEDS, cover, samples, sites
from scene_print_occluded_score import (
    anchors,
    assign,
    contrast_gram,
    loose_probe,
    loose_counts,
    partners,
    evaluate,
    folds,
    gram,
    patches,
    pooled,
    predict,
    readout,
    records,
    slope_control,
    swap_check,
)
from scene_print_trio import LAYOUTS, frame, routes


def design():
    info = dict(cases={}, groups={})
    for name, d in LAYOUTS.items():
        for n, truth in enumerate(routes(d)):
            group = "blind-" + name + str(int(n >= 6))
            case = dict(
                layout=name,
                group=group,
                truth=list(truth),
                tops=[[x, d["y"]] for x in d["top"]],
                skirts=[[x, d["bottom"]] for x in d["hem"]],
            )
            key = name + str(n)
            info["cases"][key] = case
            info["groups"].setdefault(group, []).append(key)
    return info


class OccludedSpec(unittest.TestCase):
    def test_panel_leaves_information_only_at_the_two_lips(self):
        info = design()
        partial = set()
        hidden = {}
        for name, d in LAYOUTS.items():
            rgb, dress, _ = render(np.ones((512, 512), bool), int(d["source"][-1]))
            for n, t in enumerate(routes(d)):
                case = info["cases"][name + str(n)]
                clear = frame(rgb, dress, d, t)
                x = cover(clear, PANEL)
                full = cover(clear, FULL)
                np.testing.assert_array_equal(clear[:192], x[:192])
                np.testing.assert_array_equal(clear[320:], x[320:])
                partial.add(x.tobytes())
                self.assertEqual(hidden.setdefault(case["group"], full.tobytes()), full.tobytes())
                self.assertEqual(assign(slope_control(x, case))[0], list(t))
                self.assertEqual(assign(slope_control(full, case))[0], [-1] * 3)
        self.assertEqual((len(partial), len(set(hidden.values()))), (18, 4))

    def test_clamp_after_vae_and_shared_noise(self):
        rng = np.random.default_rng(77)
        self.assertEqual(HIDDEN.sum(), 256)
        for dim in (64, 128):
            z = rng.standard_normal((1024, dim), dtype=np.float32)
            altered = z.copy()
            altered[HIDDEN] += 10
            data = dict(blank=z * 0, a=z, b=altered)
            for s in SEEDS:
                fields = samples(data, s)
                self.assertEqual(fields["a"].tobytes(), fields["b"].tobytes())
                self.assertEqual(fields["a"][HIDDEN].tobytes(), fields["blank"][HIDDEN].tobytes())
                self.assertFalse(np.array_equal(fields["a"], fields["blank"]))
            self.assertFalse(
                np.array_equal(samples(data, SEEDS[0])["a"], samples(data, SEEDS[1])["a"])
            )

    def test_gather_respects_row_ids_and_regions(self):
        info = design()
        for k in records(info):
            regions = patches(anchors(info, k))
            self.assertTrue(HIDDEN[regions[0]].all())
            self.assertFalse(HIDDEN[regions[1:]].any())
            for key in ("blank", k):
                rows = sites(info, key)
                t = np.asarray(rows)[None, :, None]
                np.testing.assert_array_equal(
                    pooled(t, rows, regions)[0, :, :, 0], regions.mean(-1)
                )

    def test_folds_exclude_opaque_training_same_cut_and_same_noise(self):
        info = design()
        events = [(s, k) for s in SEEDS for k in records(info)]
        tested = []
        for train, test, y in folds(info):
            self.assertEqual((len(train), len(test), len(y)), (18, 11, 18))
            for i in train:
                s, k = events[i]
                self.assertIn(k, info["cases"])
                for j in test:
                    other, target = events[j]
                    self.assertNotEqual(s, other)
                    self.assertNotEqual(anchors(info, k)["layout"], anchors(info, target)["layout"])
            tested.extend(test)
        self.assertEqual(sorted(tested), list(range(66)))
        with self.assertRaises(ValueError):
            predict(np.eye(9), [0], [0], [[0, 1, 2]])

    def test_shared_probe_recovers_explicit_codes_and_cannot_break_blind_ties(self):
        info = design()
        features = np.zeros((1, len(records(info)), 6, 3))
        for n, key in enumerate(records(info)):
            for i, j in enumerate(anchors(info, key)["truth"]):
                if j >= 0:
                    features[0, n, i, i] = features[0, n, 3 + j, i] = 1
        sim = gram([features] * len(SEEDS))
        scores = readout(sim, info)
        result = evaluate(info, {"attn": scores})
        a = result["counts"]["attn"]
        self.assertEqual(a["total"]["partial_exact"], 36)
        self.assertEqual(a["total"]["full_exact"], 18)
        self.assertEqual(a["swaps"]["both"], 18)
        self.assertEqual(a["opaque"]["partial_exact"], 6)
        self.assertEqual(a["opaque"]["missing_owner"], 12)
        self.assertEqual(a["opaque"]["full_exact"], 6)
        # With identical vectors no assignment can follow a hidden change.
        constant = readout(np.ones_like(sim), info)
        self.assertTrue(np.allclose(constant, 0, atol=1e-10))
        unchanged = {k: np.eye(3) for k in info["cases"]}
        self.assertEqual(swap_check(info["cases"], unchanged)["ties"], 6)

    def test_contrast_matches_explicit_feature_subtraction(self):
        info = design()
        f = np.random.default_rng(7).normal(size=(3, 2, 22, 6, 8))
        x = f / np.linalg.norm(f, axis=-1, keepdims=True)
        delta = x - x[:, :, partners(info)]
        v = delta.transpose(0, 2, 3, 1, 4).reshape(396, -1)
        v /= np.maximum(1e-12, np.linalg.norm(v, axis=1, keepdims=True))
        np.testing.assert_allclose(contrast_gram(gram(f), info), v @ v.T, atol=1e-12)

    def test_lone_top_detector_is_independent_of_the_hem_features(self):
        info = design()
        f = np.zeros((1, len(records(info)), 6, 2))
        for n, key in enumerate(records(info)):
            for i, j in enumerate(anchors(info, key)["truth"]):
                f[0, n, i, int(j < 0)] = 1.0
        logits = loose_probe(gram([f] * 3), info)
        self.assertEqual(loose_counts(logits, info), dict(missing_owner=36, full_false_missing=0))
        f[:, :, 3:] = np.random.default_rng(42).normal(size=f[:, :, 3:].shape)
        np.testing.assert_allclose(loose_probe(gram([f] * 3), info), logits, atol=1e-12)

    def test_shared_opaque_control_requires_identical_anchors(self):
        info = design()
        info["cases"]["A0"]["tops"][0][0] += 1
        with self.assertRaisesRegex(ValueError, "anchors"):
            records(info)

    def test_held_out_labels_do_not_change_scores_on_their_own_layout(self):
        info = design()
        f = np.random.default_rng(123).normal(size=(2, 22, 6, 8))
        sim = gram([f] * 3)
        before = readout(sim, info)
        for case in info["cases"].values():
            if case["layout"] == "A":
                case["truth"].reverse()
        after = readout(sim, info)
        np.testing.assert_array_equal(before[:, :9], after[:, :9])
        self.assertFalse(np.allclose(before[:, 9:18], after[:, 9:18]))


if __name__ == "__main__":
    unittest.main()
