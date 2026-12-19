"""One latent residual predicted from fine, native and pooled VAE features."""

import argparse
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from qwen_image21_phase_fit import CHANNELS
from qwen_image21_phase_student import fit, load_student


def densify(x):
    """Place four learned subcells in row-major order inside each native cell."""
    b, h, w, c = x.shape
    return (
        x.reshape(b, h, w, 2, 2, c // 4)
        .transpose(0, 1, 3, 2, 4, 5)
        .reshape(b, 2 * h, 2 * w, c // 4)
    )


def fold(x):
    b, h, w, c = x.shape
    return (
        x.reshape(b, h // 2, 2, w // 2, 2, c)
        .transpose(0, 1, 3, 2, 4, 5)
        .reshape(b, h // 2, w // 2, 4 * c)
    )


class MultiStudent(nn.Module):
    """Fuse neighborhood context without changing the parent or its packed units."""

    def __init__(self, channels, width=96):
        super().__init__()
        self.lift = nn.Linear(5 * channels + 8, width)
        self.subcells = nn.Linear(width, width)
        self.fine = nn.Conv2d(width // 4, width // 4, 3, padding=1, groups=width // 4)
        self.native = nn.Conv2d(width, width, 3, padding=1, groups=width)
        self.coarse = nn.Conv2d(width, width, 3, padding=1, groups=width)
        self.join = nn.Linear(3 * width, width)
        self.phase = nn.Linear(8, width)
        self.mix = nn.Linear(width, width)
        self.out = nn.Linear(width, channels)
        self.out.weight = mx.zeros_like(self.out.weight)
        self.out.bias = mx.zeros_like(self.out.bias)

    def __call__(self, x):
        h = self.lift(x)
        b, y, w, c = h.shape
        f = densify(self.subcells(h))
        fine = fold(nn.silu(f + self.fine(f)))
        native = nn.silu(h + self.native(h))
        low = mx.mean(h.reshape(b, y // 2, 2, w // 2, 2, c), axis=(2, 4))
        low = nn.silu(low + self.coarse(low))
        coarse = mx.repeat(mx.repeat(low, 2, axis=1), 2, axis=2)
        joined = self.join(mx.concatenate([fine, native, coarse], axis=-1))
        modulation = 1 + mx.tanh(self.phase(x[:, :1, :1, -8:]))
        z = h + joined * modulation
        return self.out(z + self.mix(nn.silu(z)))


def load_multi(parent, dest, codec):
    return load_student(parent, dest, codec, network=MultiStudent)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("bank", "parent", "dest"):
        p.add_argument(name, type=Path)
    p.add_argument("codec", choices=CHANNELS)
    a = p.parse_args()
    fit(a.bank, a.parent, a.dest, a.codec, network=MultiStudent)
