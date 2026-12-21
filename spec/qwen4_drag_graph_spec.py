import unittest
import numpy as np
from qwen4_drag_scenes import make_scene


class GraphSpec(unittest.TestCase):
    def test_original_parts(self):
        scene = make_scene("chain", "train", 0)
        part = scene["part_ids"]
        np.testing.assert_array_equal(part != 0, scene["object_mask"])
        self.assertGreater(len(np.unique(part[~scene["anchor_mask"]])), 2)

    def test_no_wrap_and_link_cuts(self):
        from qwen4_drag_graph_data import edges

        ids = np.array([[[1, 1, 2], [0, 0, 2], [1, 1, 0]]])
        anchor = np.zeros_like(ids, bool)
        anchor[:, 2, 1] = True
        label, cuts = edges(ids, ids != 0, anchor)
        np.testing.assert_array_equal(
            label[0, 0], [[1, 0, -1], [-1, 0, -1], [0, -1, -1]]
        )
        np.testing.assert_array_equal(
            label[0, 1], [[0, 0, 1], [0, -1, 0], [-1, -1, -1]]
        )
        self.assertEqual(cuts.sum(), 1)
        self.assertTrue(cuts[0, 0, 0, 1])

    def test_conservative_exchange_and_barrier(self):
        import torch
        from qwen4_drag_graph import exchange

        x = torch.tensor([[[[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]]])
        edges = torch.zeros(1, 2, 2, 3)
        edges[0, 0, 0, 0] = 1
        edges[0, 0, :, -1] = edges[0, 1, -1, :] = 1
        got = exchange(x, edges)
        torch.testing.assert_close(
            got, torch.tensor([[[[-0.25, 0.25, 0.0], [0.0, 0.0, 0.0]]]])
        )
        self.assertEqual(got.sum().item(), 0)

    def test_response_uses_edges_and_cached_click(self):
        import torch
        from qwen4_drag_graph import GraphField, edge_loss
        from qwen4_drag_field import drag_field

        torch.manual_seed(12)
        torch.set_num_threads(1)
        net = GraphField().eval()
        f = torch.randn(2, 28, 32, 32)
        pt = torch.tensor([[41.0, 23.0], [340.0, 133.0]])
        cache = net.encode(f)
        c, logits = net.click(cache, pt)
        torch.testing.assert_close(net(f, pt)[0], c, rtol=0, atol=0)
        torch.testing.assert_close(
            net.response(f, pt)[0] * logits.sigmoid()[:, None, None], c
        )
        self.assertEqual(drag_field(c, torch.zeros(2, 1, 2)).count_nonzero(), 0)
        c.square().mean().backward()
        self.assertGreater(net.edge_head.weight.grad.abs().max().item(), 0)
        blank = (f, torch.full_like(cache[1], -50.0))
        self.assertFalse(torch.equal(net.click(blank, pt)[0], c))
        for mode in ("self", "uniform"):
            torch.testing.assert_close(
                net.click(cache, pt, mode)[0],
                net.click(blank, pt, mode)[0],
                rtol=0,
                atol=0,
            )
        unscored = torch.full_like(cache[1], -1)
        self.assertEqual(edge_loss(cache[1], unscored, unscored == 1).item(), 0.0)

    def test_components_barrier_and_hidden_islands(self):
        from qwen4_drag_graph_eval import components, part_target, overlap

        p = np.zeros((1, 2, 32, 32))
        p[0, 0, 0, 0] = p[0, 1, 0, 1] = 1
        p[0, 0, 0, -1] = p[0, 1, -1, 0] = 1
        pt = np.array([[[7.5, 7.5], [503.5, 7.5]]])
        region = components(p, pt, 0.5)
        np.testing.assert_array_equal(region.sum((2, 3)), [[3, 1]])
        parts = np.zeros((1, 32, 32), int)
        parts[0, 0, :2] = parts[0, 1, 1] = parts[0, 0, -1] = 1
        target = part_target(
            parts, dict(point=pt, object_mask=parts != 0, anchor_mask=parts < 0)
        )
        np.testing.assert_allclose(overlap(region, target), [[0.75, 0.25]])
        with self.assertRaises(ValueError):
            part_target(
                parts, dict(point=pt, object_mask=parts != 0, anchor_mask=parts > 0)
            )

    def test_cut_metrics_do_not_count_background(self):
        from qwen4_drag_graph_eval import links

        r = links(
            np.array([0.9, 0.8, 0.2, 0.9]),
            np.array([1, 0, 0, -1]),
            np.array([0, 1, 0, 0], bool),
        )
        self.assertEqual(r["balanced"], 0.75)
        self.assertEqual(r["cut_recall"], 0)
        self.assertEqual(r["negative"], 2)
