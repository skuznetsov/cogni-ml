"""Exercise decoder routing with small deterministic stand-ins for convolutions."""

import unittest

import mlx.core as mx

from qwen_image21_yale_qwen_decoder import Decoder as Qwen
from qwen_image21_yale_ideogram_decoder import Decoder as Ideogram


class QwenFixture(Qwen):
    def __init__(self):
        self.dtype = mx.float32
        self.mean = mx.zeros((64,))
        self.std = mx.ones((64,))

    def conv(self, x, name):
        return x

    def res(self, x, name):
        return x + 1

    def attention(self, x, name):
        return x

    def norm(self, x, name):
        return x

    @staticmethod
    def silu(x):
        return x

    @staticmethod
    def duplicate(x, channels, temporal):
        b, h, w, c = x.shape
        return mx.zeros((b, h * 2, w * 2, c))


class IdeogramFixture(Ideogram):
    def __init__(self):
        self.scale = mx.ones((128,))
        self.shift = mx.zeros((128,))

    def conv(self, x, name):
        return x

    def residual(self, x, name):
        return x + 1

    def attention(self, x):
        return x

    def norm(self, x, name):
        return x

    @staticmethod
    def silu(x):
        return x


class PyramidTests(unittest.TestCase):
    def test_routing_and_legacy_identity(self):
        for decoder, channels, size, half_value in (
            (QwenFixture(), 64, 32, 14),
            (IdeogramFixture(), 128, 32, 11),
        ):
            with self.subTest(decoder=type(decoder).__name__):
                z = mx.zeros((1, 2, 2, channels))
                image, (half, final) = decoder(z, return_pyramid=True)
                old_image, old_final = decoder(z, return_features=True)
                plain = decoder(z)
                self.assertEqual(image.shape[1:3], (size, size))
                self.assertEqual(half.shape[1:3], (size // 2, size // 2))
                self.assertEqual(final.shape[1:3], (size, size))
                self.assertTrue(mx.all(half == half_value).item())
                self.assertTrue(mx.array_equal(image, old_image).item())
                self.assertTrue(mx.array_equal(image, plain).item())
                self.assertTrue(mx.array_equal(final, old_final).item())
                with self.assertRaises(ValueError):
                    decoder(z, return_features=True, return_pyramid=True)


if __name__ == "__main__":
    unittest.main()
