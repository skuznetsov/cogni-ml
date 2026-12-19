"""Channelwise local magnitude and phase supervision for offline training."""

import mlx.core as mx

from qwen_image21_phase_frequency import errors, filters


def rgb_bands(image):
    """Return B, RGB, H-12, W-12, 8, 2 quadrature responses."""
    if image.ndim != 4 or image.shape[-1] != 3 or min(image.shape[1:3]) < 13:
        raise ValueError("Expected NHWC RGB with room for a full filter window")
    batch, height, width, _ = image.shape
    channels = image.transpose(0, 3, 1, 2).reshape(batch * 3, height, width, 1)
    k = filters()
    x = mx.conv2d(channels[:, 6:-6], k[:, None, :, None])
    y = mx.conv2d(channels[:, :, 6:-6], k[:, :, None, None])
    z = mx.concatenate([x, y], axis=-1)
    return z.reshape(batch, 3, height - 12, width - 12, 8, 2)


def rgb_errors(prediction, target):
    """Return B, 2 errors with equal weight per informative target channel.

    Channels with less than 1e-6 total target energy contribute no loss.
    """
    if (
        prediction.shape != target.shape
        or target.ndim != 6
        or target.shape[1] != 3
        or target.shape[-2:] != (8, 2)
    ):
        raise ValueError("Expected matching B, 3, H, W, 8, 2 quadrature pairs")
    batch = target.shape[0]
    flat_shape = (batch * 3, *target.shape[2:])
    per_channel = errors(
        prediction.reshape(flat_shape), target.reshape(flat_shape)
    ).reshape(batch, 3, 2)
    energy = mx.sum(mx.square(target), axis=(2, 3, 4, 5))
    informative = (energy >= 1e-6).astype(per_channel.dtype)
    return mx.sum(per_channel * informative[..., None], axis=1) / mx.maximum(
        mx.sum(informative, axis=1, keepdims=True), 1
    )
