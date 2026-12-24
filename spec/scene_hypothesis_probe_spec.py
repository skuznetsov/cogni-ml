"""Check hypothesis identity, row isolation, transfer splits and independent selection."""

from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

import scene_hypothesis_probe as h


class DrapeHypotheses(TestCase):
    def test_registered_row_order_and_no_waist_leak_into_selector(self):
        patches = np.arange(3 * 24 * 8, dtype=np.float32).reshape(3, 24, 8)
        rows = h.bands(patches)
        for i in range(2):
            np.testing.assert_array_equal(
                rows[:, i], patches[:, 12 + 6 * i : 18 + 6 * i].reshape(3, -1)
            )
        delta = torch.zeros(5, 11, h.WIDTH + 2 * h.RANK)
        delta[:, :, : h.WIDTH] = float("nan")
        delta[:, :, -h.RANK :] = 1
        self.assertEqual(h.row_errors(delta, h.BANDS["high"]).sum(), 0)
        self.assertTrue((h.row_errors(delta, h.BANDS["low"]) == 1).all())
        self.assertTrue(torch.isfinite(h.row_errors(delta, h.BANDS["multi"])).all())

    def test_bank_learns_distinct_states_even_for_identical_tops(self):
        d = h.LEVELS.repeat(3)
        ctx = torch.ones(len(d), 4)
        width = h.WIDTH + 2 * h.RANK
        truth = d[:, None].expand(-1, width) / 10
        bank = h.fit_bank(ctx, truth, d, epochs=80)
        candidates = h.propose(ctx[:3], bank, h.LEVELS)
        torch.testing.assert_close(candidates[0], candidates[1])
        self.assertLess(float((candidates[0] - truth[:11]).abs().mean()), 0.08)
        self.assertEqual(h.latent_error(candidates, truth[[1, 5, 9]]).argmin(1).tolist(), [1, 5, 9])

    def test_candidate_independent_scoring_reflects_only_the_exposed_band(self):
        # SiLU(x) - SiLU(-x) = x, so this selector reads the first available coordinate.
        selectors = {}
        for m, rows in (h.BANDS | {"transfer": [0, 1]}).items():
            n = len(rows) * h.RANK
            net = h.scorer(n)
            with torch.no_grad():
                for p in net.parameters():
                    p.zero_()
                net[0].weight[0, 0] = net[2].weight[0, 0] = 1
                net[0].weight[1, 0] = net[2].weight[0, 1] = -1
            selectors[m] = dict(weights=net.state_dict(), sigma=torch.ones(n))
        pack = dict(levels=h.LEVELS, selectors=selectors)
        residual = torch.zeros(3, 11, h.WIDTH + 2 * h.RANK)
        residual[:, :, h.WIDTH] = h.LEVELS - torch.tensor([-12, 4, 0])[:, None]
        residual[:, :, h.WIDTH + h.RANK] = h.LEVELS - 16
        picks = h.choose(residual, pack)
        self.assertEqual(picks["multi"].tolist(), [2, 6, 5])
        self.assertEqual(picks["low"].tolist(), [9, 9, 9])
        self.assertEqual(picks["fixed"].tolist(), [5, 5, 5])
        self.assertEqual(picks["reverse_bank"].tolist(), [8, 4, 5])
        shuffled = torch.randperm(11)
        other = h.choose(residual[:, shuffled], pack)
        for m in (*h.BANDS, "transfer"):
            self.assertTrue(torch.equal(shuffled[other[m]], picks[m]))
        with self.assertRaisesRegex(ValueError, "Invalid candidate"):
            h.choose(residual.fill_(float("nan")), pack)

    def test_transfer_bank_never_trains_on_its_scoring_cut(self):
        width = h.WIDTH + 2 * h.RANK
        ctx = torch.tensor([[0.0], [1.0], [1.0], [0.0]])
        rest = torch.zeros(4, width)
        rest[:, 0] = torch.tensor([-4.0, 8.0, 0.0, 12.0])

        def train(x, *args):
            self.assertEqual(len(x.unique()), 1)
            return x.unique().item()

        def apply(x, seen, levels):
            self.assertTrue((x != seen).all())
            pred = torch.zeros(len(x), len(levels), width)
            pred[:, :, 0] = levels
            return pred

        with patch.object(h, "fit_bank", side_effect=train), patch.object(
            h, "propose", side_effect=apply
        ):
            errors, labels = h.transfer_examples(
                ctx, rest, rest, torch.zeros(4), ["a", "b", "b", "a"]
            )
        self.assertEqual(tuple(errors.shape), (4, 11, 2 * h.RANK))
        torch.testing.assert_close(labels, rest[:, 0])
        with self.assertRaises(ValueError):
            h.transfer_examples(ctx, rest, rest, torch.zeros(4), ["same"] * 4)

    def test_only_identical_observed_views_share_inference(self):
        anchors = [[96, 160], [256, 160], [416, 160]]
        inputs = {k: ("frame", anchors) for k in ("a", "b", "c")}
        inputs["d"] = ("frame", np.add(anchors, [1, 0]))
        inputs["e"] = ("other", anchors)
        upper = {k: ("different" if k == "c" else "top") for k in inputs}
        rows = [("9017", k) for k in "abcde"] + [("35161", "a"), ("9017", "b")]
        unique, restore = h.unique_views(rows, inputs, upper)
        self.assertEqual(unique, [rows[i] for i in [0, 2, 3, 4, 5]])
        np.testing.assert_array_equal(restore, [0, 0, 1, 2, 3, 4, 0])

    def test_constant_interventions_cannot_define_height_axes(self):
        with self.assertRaisesRegex(ValueError, "height variation"):
            h.fit_bands(torch.zeros(36, 2, 64))
