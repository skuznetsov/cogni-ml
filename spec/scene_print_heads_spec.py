"""Test attention ranking, sign balance and positional controls."""

import unittest

import numpy as np

from scene_print_heads import choose, odds
from scene_print_links import fixture, layout
from scene_print_controls import render


class RelationSpec(unittest.TestCase):
    def test_equal_patches_and_no_contiguous_path(self):
        rgb, dress, _ = render(np.ones((512, 512), bool), 2)
        for sign in (-1, 1):
            out = fixture(rgb, dress, "l2-source", sign)
            a = out[336:368, 144:176]
            b = out[336:368, 336:368]
            self.assertEqual(a.tobytes(), b.tobytes())
            self.assertEqual(len(np.unique(out[256], axis=0)), 1)
            groups = layout("l2-source")
            self.assertEqual(len(set(sum(groups.values(), []))), 24)
            blank = fixture(rgb, dress, "l2-source", sign, True)
            self.assertEqual(out[224:].tobytes(), blank[224:].tobytes())

    def test_log_odds_ignores_irrelevant_keys(self):
        q = np.ones((1, 4, 1, 4))
        left = np.zeros((1, 2, 4, 1, 4))
        right = left.copy()
        right[:, 1] = 1
        self.assertAlmostEqual(odds(q, dict(left=left, right=right)).item(), 2)
        self.assertAlmostEqual(odds(q, dict(left=right, right=left)).item(), -2)

    def test_select_by_worst_case_not_easy_direction(self):
        z = np.zeros((2, 4, 1, 3))
        z[:, 0, 0, 0] = [99, -1]
        z[:, 1, 0, 2] = [2, 2]
        z[:, 3, 0, 2] = [4, 4]
        z[:, 2, 0, 1] = [2, 2]
        self.assertEqual(choose(z, 2), [(3, 0, 2), (2, 0, 1)])


class TwinSpec(unittest.TestCase):
    def test_ownership_requires_both_queries_to_flip(self):
        from scene_print_twins import tally, transition

        records = [{"head": [2, -1]}, {"head": [1, 1]}]
        result = tally(records)["head"]
        self.assertEqual(result["both"], 1)
        self.assertEqual(result["ordered"], 2)
        q = np.ones((4, 3))
        np.testing.assert_allclose(transition(q, [q, q]), [0.5, 0.5])

    def test_twins_keep_distinct_click_sites_and_matched_targets(self):
        from scene_print_links import twin_frame

        for n in (2, 3):
            rgb, mask, _ = render(np.ones((512, 512), bool), n)
            for sign in (-1, 1):
                a = twin_frame(rgb, mask, sign, False)
                self.assertEqual(a[336:368, 112:144].tobytes(), a[336:368, 368:400].tobytes())
                self.assertTrue((a[160, 256, 0] > 210))
                rows = layout("twins-left" if sign < 0 else "twins-right")
                self.assertEqual(len(set(sum(rows.values(), []))), 48)

    def test_routing_changes_only_in_the_middle(self):
        from scene_print_links import crossing_frame

        for n in (2, 3):
            rgb, mask, _ = render(np.ones((512, 512), bool), n)
            images = [crossing_frame(rgb, mask, r) for r in ("straight", "over", "under")]
            self.assertEqual(len({s.tobytes() for s in images}), 3)
            for s in images:
                self.assertEqual(s[:176].tobytes(), images[0][:176].tobytes())
                self.assertEqual(s[336:].tobytes(), images[0][336:].tobytes())
                self.assertEqual(s[336:368, 112:144].tobytes(), s[336:368, 368:400].tobytes())
            rows = layout("cross-example")
            self.assertEqual(len(set(sum(rows.values(), []))), 36)

    def test_joint_matching_cancels_a_shared_key_bias(self):
        from scene_print_twins import routing_change, routing_scores

        def trace(direction):
            a = np.zeros((1, 2, 4, 1, 2), dtype=np.float32)
            q = a.copy()
            q[:, 0] = direction
            k = a.copy()
            k[:, 1] = 1
            return dict(
                bodice=q,
                upper=q,
                second=-q,
                second_upper=-q,
                bar=a,
                wall=a,
                second_wall=a,
                left=a,
                right=k,
            )

        site = [dict(query="bodice", layer=0, head=0)]
        one, two = trace(-1), trace(1)
        change = routing_change(one, two, site)["first_top8"]
        self.assertGreater(change["delta"], 0)
        self.assertAlmostEqual(change["delta_q"], change["delta"])
        self.assertAlmostEqual(change["delta_k"], 0)
        common = dict(one, second=one["bodice"])
        self.assertAlmostEqual(routing_scores(common, one, site)["global_bodice"], 0)
