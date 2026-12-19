"""One-pass latent residual with a direct phase skip and a coarse context path."""

import mlx.core as mx
import mlx.nn as nn


def space_to_depth(x, block):
    """Pack NHWC patches in (dy, dx, channel) order without reducing samples."""
    if x.ndim != 4 or type(block) is not int or block <= 0:
        raise ValueError("Expected NHWC and a positive integral block")
    b, h, w, c = x.shape
    if h % block or w % block:
        raise ValueError("Partial spatial block")
    return (
        x.reshape(b, h // block, block, w // block, block, c)
        .transpose(0, 1, 3, 2, 4, 5)
        .reshape(b, h // block, w // block, c * block * block)
    )


def depth_to_space(x, block):
    if x.ndim != 4 or type(block) is not int or block <= 0:
        raise ValueError("Expected NHWC and a positive integral block")
    b, h, w, c = x.shape
    if c % (block * block):
        raise ValueError("Partial channel group")
    c = c // (block * block)
    return (
        x.reshape(b, h, w, block, block, c)
        .transpose(0, 1, 3, 2, 4, 5)
        .reshape(b, h * block, w * block, c)
    )


class SpatialMix(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.context = nn.Conv2d(width, width, 3, padding=1, groups=width)
        self.mix = nn.Linear(width, width)

    def __call__(self, x):
        return x + self.mix(nn.silu(x + self.context(x)))


class FoldStudent(nn.Module):
    """Fold the source field through two paths and fuse it with the frozen proposal."""

    def __init__(self, codec, input_channels=12):
        super().__init__()
        if codec not in ("ideogram", "qwen"):
            raise ValueError("Unknown codec")
        if type(input_channels) is not int or input_channels not in (
            12,
            32,
            64,
            144 if codec == "qwen" else 128,
        ):
            raise ValueError("Unsupported decoder field width")
        self.input_channels = input_channels
        self.stride = 16 if codec == "qwen" else 8
        self.channels = 64 if codec == "qwen" else 32
        widths = [12, 48, 80, 128] + ([192] if codec == "qwen" else [])
        self.levels = [nn.Linear(a * 4, b) for a, b in zip(widths, widths[1:])]
        # The direct path sees all phases before its only learned compression.
        self.direct = nn.Linear(12 * self.stride**2, 160)
        self.join = nn.Linear(widths[-1] + 160 + self.channels + 2, 192)
        self.fine = SpatialMix(192)
        self.coarse = nn.Linear(4 * 192, 256)
        self.mix = SpatialMix(256)
        self.expand = nn.Linear(256, 4 * 192)
        self.refine = SpatialMix(192)
        self.out = nn.Linear(192, self.channels)
        self.out.weight = mx.zeros_like(self.out.weight)
        self.out.bias = mx.zeros_like(self.out.bias)
        # Preserve the v7 seed, all common tensors and the initial function.
        # Interleave zeros separately at every spatial phase of each input map.
        if input_channels != 12:
            for layer in (self.levels[0], self.direct):
                w = layer.weight
                phases = w.reshape(w.shape[0], -1, 12)
                zeros = mx.zeros(
                    (*phases.shape[:2], input_channels - 12), dtype=w.dtype
                )
                layer.weight = mx.concatenate([phases, zeros], axis=-1).reshape(
                    w.shape[0], -1
                )

    def __call__(self, field, proposal):
        if field.ndim != 4 or field.shape[-1] != self.input_channels:
            raise ValueError("Expected a projected NHWC field")
        b, h, w, _ = field.shape
        s = self.stride
        if (
            h % (2 * s)
            or w % (2 * s)
            or proposal.shape != (b, h // s, w // s, self.channels + 2)
        ):
            raise ValueError("Mismatched phase and proposal grids")
        f = field
        for layer in self.levels:
            f = nn.silu(layer(space_to_depth(f, 2)))
        raw = self.direct(space_to_depth(field, s))
        z = self.fine(self.join(mx.concatenate([raw, f, proposal], axis=-1)))
        down = self.mix(nn.silu(self.coarse(space_to_depth(z, 2))))
        restored = z + depth_to_space(self.expand(down), 2)
        return self.out(self.refine(restored))
