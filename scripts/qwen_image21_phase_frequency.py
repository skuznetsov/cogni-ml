"""Local magnitude and phase supervision. Never part of Student inference."""

import mlx.core as mx
import numpy as np


def filters():
    """Four Fourier bins of a 12-sample Hann window on each axis.

    The duplicate, zero-weight endpoint centers both odd and even filters.
    The two quadratures have unit response to a sinusoid at the bin center.
    """
    u = np.arange(-6, 7)
    w = np.hanning(13)
    theta = (2 * np.pi / 12) * np.arange(2, 6)[:, None] * u
    pairs = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    return mx.array((pairs.reshape(8, 13) * (2 * w / w.sum())).astype("f"))


def bands(rgb):
    if rgb.ndim != 4 or rgb.shape[-1] != 3 or min(rgb.shape[1:3]) < 13:
        raise ValueError("Expected NHWC RGB with room for a full filter window")
    luma = rgb @ mx.array([[0.2126], [0.7152], [0.0722]])
    k = filters()
    x = mx.conv2d(luma[:, 6:-6], k[:, None, :, None])
    y = mx.conv2d(luma[:, :, 6:-6], k[:, :, None, None])
    z = mx.concatenate([x, y], axis=-1)
    return z.reshape(*z.shape[:3], 8, 2)


def errors(prediction, target):
    """Per-image magnitude and phase error, weighted by target band energy.

    The second numerator is 2ab(1-cos(delta)) for non-regularized moduli.
    The Cartesian form has a useful gradient even at a missing prediction.
    A common positive third coordinate keeps this stable around zero.
    """
    if prediction.shape != target.shape or target.shape[-2:] != (8, 2):
        raise ValueError("Expected matching quadrature pairs")
    energy = mx.sum(mx.square(target), axis=-1)
    a = mx.sqrt(mx.sum(mx.square(prediction), axis=-1) + 1e-6)
    b = mx.sqrt(energy + 1e-6)
    radial = mx.square(a - b)
    magnitude = mx.sqrt(radial + 1e-6) - 0.001
    phase = (mx.sum(mx.square(prediction - target), axis=-1) - radial) / (b + 0.01)
    dims = (1, 2, 3)
    denom = mx.maximum(mx.sum(energy, axis=dims), 1e-6)
    return mx.stack(
        [mx.sum(t * energy, axis=dims) / denom for t in (magnitude, phase)], axis=-1
    )
