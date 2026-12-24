"""Check that joint response fitting and inference use distinct, identifiable signals."""

import unittest

import numpy as np
import torch

import scene_forward_probe as f


class ResponseTest(unittest.TestCase):
    def test_equal_endpoints_need_a_second_axis(self):
        d = torch.arange(-12, 13, 3, dtype=torch.float32)
        x = torch.cartesian_prod(d, d)
        y = torch.stack((0.2 * x[:, 0] + 0.08 * x[:, 1], x.sum(1)), 1)
        pair = torch.tensor([[-8.0, 8], [8.0, -8]])
        joint = f.fit(x, y, False)
        end = f.fit(x, y, True)
        exact = torch.tensor([[-0.96, 0], [0.96, 0]])
        torch.testing.assert_close(f.response(end, pair)[0], f.response(end, pair)[1])
        self.assertLess(float((f.response(joint, pair) - exact).abs().max()), 0.2)
        state = f.metric(joint, x, y, plain=False)
        stats, mass = f.estimate(joint, state, exact)
        self.assertTrue(stats[0, 1] > 0 > stats[1, 1])
        np.testing.assert_allclose(mass.sum(1), 1, atol=1e-9)
        np.testing.assert_allclose(stats, mass @ f.GRID.double().numpy(), atol=1e-9)

    def test_fixed_candidate_scores_are_order_and_batch_invariant(self):
        torch.manual_seed(0)
        x = torch.randn(80, 2)
        y = torch.stack((x[:, 0], 2 * x[:, 1], x.sum(1)), 1)
        fit = f.fit(x, y, False, epochs=10)
        state = f.metric(fit, x, y, plain=True)
        single = f.estimate(fit, state, y[:1])[0][0]
        batch = f.estimate(fit, state, y.flip(0))[0][-1]
        np.testing.assert_allclose(single, batch, atol=1e-9)
        with self.assertRaises(ValueError):
            f.estimate(fit, state, torch.full_like(y[:1], float("nan")))

    def test_grid_has_all_signs_and_independent_zeros(self):
        self.assertEqual(tuple(f.GRID.shape), (21 * 73, 2))
        self.assertEqual(len(f.GRID.unique(dim=0)), len(f.GRID))
        self.assertEqual((f.GRID[:, 1] == 0).sum(), 21)
        self.assertEqual((f.GRID[:, 0] == 0).sum(), 73)
        self.assertEqual(f.GRID[73].tolist(), [-18, -36])

    def test_change_is_relative_to_each_natural_bend(self):
        d = torch.arange(-10, 11, 2, dtype=torch.float32)
        x = torch.cartesian_prod(d, d)
        y = torch.stack((x.sum(1), x[:, 0] - x[:, 1]), 1)
        net = f.fit(x, y, False)
        measured = torch.stack((x[:, 1], -x[:, 1]), 1)
        s = f.contrast(net, x, measured)
        self.assertEqual(s["n"], len(x) - len(d))
        self.assertEqual(s["closer"], s["n"])
        self.assertLess(s["relative_rmse"], 0.08)
        self.assertGreater(s["reversed_rmse"], 1.9)
        reverse = f.contrast(net, x, -measured)
        self.assertEqual(reverse["closer"], 0)
        self.assertEqual(reverse["beats_zero"], 0)

    def test_matched_inverse_uses_only_observations(self):
        d = torch.arange(-10, 11, 2, dtype=torch.float32)
        x = torch.cartesian_prod(d, d)
        y = torch.stack((x.sum(1), x[:, 0] - x[:, 1]), 1)
        stats = dict(bias=y.mean(0), scale=y.std(0))
        weights = f.fit_inverse(x, y, stats)
        pred = f.regress(weights, stats, y.flip(0))
        np.testing.assert_allclose(pred, x.flip(0).numpy(), atol=0.4)

    def test_raw_control_has_a_nonzero_projection_floor(self):
        x = torch.tensor([[-1.0, 2], [0.0, 0], [1.0, -2]])
        y = torch.zeros((len(x), f.h.WIDTH + 2))
        model = f.fit(x, y, False, epochs=3)
        for weight in model["weights"].values():
            weight.zero_()
        rows = torch.tensor([[[1.0, 0]], [[0, 1.0]]])
        measured = torch.ones((len(x), 2, 2))
        measured[1] *= 100
        s = f.raw_change(model, dict(rows=rows), x, measured)
        self.assertEqual(s["n"], 2)
        self.assertAlmostEqual(s["projection_floor"], 0.5**0.5)
        self.assertAlmostEqual(s["relative_rmse"], 1)
        with self.assertRaises(ValueError):
            f.raw_change(model, dict(rows=rows), x, torch.zeros_like(measured))

    def test_fixed_edge_control_rejects_a_changed_endpoint(self):
        cases = {}
        for index in range(12):
            key = f"example-{index:02d}"
            for sign, tag in [(-1, "neg"), (1, "pos")]:
                cases[key + "-" + tag] = dict(
                    mode="cancel", pair=key, index=0, signed=8 * sign, drift=[-8 * sign, 0, 0]
                )
        cases["example-00-pos"]["drift"][0] += 1
        with self.assertRaisesRegex(ValueError, "Changed fixed-edge"):
            f.fixed_edge({}, {}, {}, cases, "9017")
