import unittest
import numpy as np
import torch
from hy_pivot_probe import interventions, reciprocal, cosine_map, influence
from hy_pivot_encode import static_input


class ProbeSpec(unittest.TestCase):
    def test_no_motion_input(self):
        x = static_input(
            np.random.default_rng(0).integers(256, size=(256, 256, 3), dtype=np.uint8)
        )
        self.assertEqual(x.shape, (1, 3, 4, 256, 256))
        self.assertTrue(torch.equal(x, x[:, :, :1].expand_as(x)))

    def test_virtual_click_local_and_balanced(self):
        x = np.random.default_rng(8).standard_normal((8, 8, 32), dtype=np.float32)
        y, token = interventions(x, [82, 203])
        self.assertEqual(token, 50)
        self.assertTrue(np.array_equal(y[0], x.reshape(-1, 32)))
        for a, b in ((1, 2), (3, 4)):
            diff = y[a] - y[b]
            self.assertEqual(np.where(np.any(diff, axis=1))[0].tolist(), [token])
            np.testing.assert_allclose(y[a] + y[b], y[0] * 2, atol=5e-7)

    def test_reciprocal_is_symmetric_and_text_in_denominator(self):
        q = torch.ones((2, 3, 5, 2))
        a = reciprocal(q, q)
        self.assertEqual(tuple(a.shape), (2, 4, 4))
        torch.testing.assert_close(a, torch.full_like(a, 0.2))
        torch.manual_seed(42)
        q, k = torch.randn_like(q), torch.randn_like(q)
        a = reciprocal(q, k)
        torch.testing.assert_close(a, a.transpose(-1, -2))

    def test_gated_feature_centering_and_response(self):
        x = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
        torch.testing.assert_close(
            cosine_map(x), torch.tensor([[[1.0, -1.0], [-1.0, 1.0]]])
        )
        y = torch.zeros(1, 5, 4, 2)
        y[0, 1, 0, 0] = 1000
        y[0, 1, 3, 0] = 1
        result = influence(y, torch.tensor([0]))
        torch.testing.assert_close(result, torch.tensor([[0.0, 0.0, 0.0, 3.0]]))
