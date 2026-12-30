"""Fit and apply an affine correction to Dory2 KV tensors on CPU.

Inputs and outputs use ``[N, 2, 8, 128]`` in K/V, head, channel order.
``head`` stores eight independent joint-KV maps with FP16 weight shape
``[8, 256, 256]`` and FP32 bias shape ``[8, 256]``: 1,056,768 bytes
total. ``dense`` stores one global map with FP16 weight shape
``[2048, 2048]`` and FP32 bias shape ``[2048]``: 8,396,800 bytes total.
The returned weight and bias are the only inference state.

Inputs are standardized and targets are centered and standardized during
fitting. All centering and scale factors are folded into the returned affine
parameters. A projection operator is precomputed once, then reused by each
``fit(y)`` call for all target slots.
"""
from __future__ import annotations

import math

import numpy as np

_KV_SHAPE = (2, 8, 128)
_HEAD_WIDTH = 256
_DENSE_WIDTH = 2048


def _float_array(name: str, value: object) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype.kind != "f":
        raise ValueError(f"{name} must have a floating-point dtype")
    return array


def _kv_array(name: str, value: object) -> np.ndarray:
    array = _float_array(name, value)
    if array.ndim != 4 or array.shape[1:] != _KV_SHAPE or array.shape[0] < 1:
        raise ValueError(f"{name} must have shape [N,2,8,128] with N > 0")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def _head_features(array: np.ndarray, head: int) -> np.ndarray:
    """Return one head's K then V features as float64 [N,256]."""
    return np.transpose(array[:, :, head:head + 1, :], (0, 2, 1, 3)).reshape(
        array.shape[0], _HEAD_WIDTH).astype(np.float64, copy=False)


def _dense_features(array: np.ndarray) -> np.ndarray:
    """Return the full tensor in its original C-order feature layout."""
    return array.reshape(array.shape[0], _DENSE_WIDTH).astype(np.float64, copy=False)


def _standardize(values: np.ndarray, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        mean = np.mean(values, axis=0, dtype=np.float64)
        centered = values - mean
        variance = np.mean(centered * centered, axis=0, dtype=np.float64)
        scale = np.sqrt(variance)
    if (not np.isfinite(mean).all() or not np.isfinite(centered).all()
            or not np.isfinite(scale).all()):
        raise ValueError(f"{name} centering or variance overflowed")
    # Constant columns carry no slope information. A unit scale keeps them
    # finite; their centered values remain zero and are handled by the bias.
    scale = np.where(scale > 0.0, scale, 1.0)
    standardized = centered / scale
    if not np.isfinite(standardized).all():
        raise ValueError(f"{name} standardization overflowed")
    return standardized, mean, scale


def _projection_operator(x: np.ndarray, ridge: float) -> np.ndarray:
    """Build the ridge map from centered standardized samples to coefficients.

    The stored operator has shape [features, samples]. This uses only a
    feature-space Gram matrix, never an N-by-N sample Gram matrix.
    """
    rows, width = x.shape
    if ridge == 0.0:
        # SVD-backed pseudoinverse also handles collinear and underdetermined x.
        return np.linalg.pinv(x)
    if rows < width:
        # Dual ridge is cheaper for short captures. This branch is bounded by
        # feature width, so it never forms the large production N-by-N Gram.
        gram = (x @ x.T) / rows
        gram.flat[::rows + 1] += ridge
        return np.linalg.solve(gram, x / rows).T
    gram = (x.T @ x) / rows
    gram.flat[::width + 1] += ridge
    operator = np.linalg.solve(gram, x.T)
    operator /= rows
    return operator


class PreparedAffine:
    """A standardized input with its reusable ridge projection operator."""

    def __init__(self, x: np.ndarray, mode: str, ridge: float):
        self.mode = mode
        self.ridge = ridge
        rows = x.shape[0]
        if mode == "head":
            self._x_mean = np.empty((8, _HEAD_WIDTH), dtype=np.float64)
            self._x_scale = np.empty((8, _HEAD_WIDTH), dtype=np.float64)
            self._operator = np.empty((8, _HEAD_WIDTH, rows), dtype=np.float64)
            for head in range(8):
                standardized, mean, scale = _standardize(_head_features(x, head), "x")
                self._x_mean[head] = mean
                self._x_scale[head] = scale
                self._operator[head] = _projection_operator(standardized, ridge)
        else:
            standardized, self._x_mean, self._x_scale = _standardize(_dense_features(x), "x")
            self._operator = _projection_operator(standardized, ridge)

    def fit(self, y: object) -> tuple[np.ndarray, np.ndarray]:
        """Fit a target tensor and return persistent FP16 weights and FP32 bias.

        The input-side factorization is not repeated on subsequent calls.
        Each solve maps all output columns for its independent head together.
        """
        target = _kv_array("y", y)
        rows = self._operator.shape[-1]
        if target.shape[0] != rows:
            raise ValueError("x and y must have the same sample count")

        if self.mode == "head":
            weights = np.empty((8, _HEAD_WIDTH, _HEAD_WIDTH), dtype=np.float16)
            biases = np.empty((8, _HEAD_WIDTH), dtype=np.float32)
            for head in range(8):
                standardized, y_mean, y_scale = _standardize(_head_features(target, head), "y")
                coefficients = self._operator[head] @ standardized
                coefficients *= y_scale[None, :]
                coefficients /= self._x_scale[head][:, None]
                bias = y_mean - self._x_mean[head] @ coefficients
                if not np.isfinite(coefficients).all() or not np.isfinite(bias).all():
                    raise ValueError(f"fitted parameters overflowed for head {head}")
                with np.errstate(over="ignore", invalid="ignore"):
                    packed = coefficients.T.astype(np.float16)
                    packed_bias = bias.astype(np.float32)
                if not np.isfinite(packed).all() or not np.isfinite(packed_bias).all():
                    raise ValueError(f"fitted parameters exceed persistent precision for head {head}")
                weights[head] = packed
                biases[head] = packed_bias
            return weights, biases

        standardized, y_mean, y_scale = _standardize(_dense_features(target), "y")
        coefficients = self._operator @ standardized
        coefficients *= y_scale[None, :]
        coefficients /= self._x_scale[:, None]
        bias = y_mean - self._x_mean @ coefficients
        if not np.isfinite(coefficients).all() or not np.isfinite(bias).all():
            raise ValueError("fitted parameters overflowed")
        with np.errstate(over="ignore", invalid="ignore"):
            weight = coefficients.T.astype(np.float16)
            bias = bias.astype(np.float32)
        if not np.isfinite(weight).all() or not np.isfinite(bias).all():
            raise ValueError("fitted parameters exceed persistent precision")
        return weight, bias


def prepare(x: object, mode: str, ridge: float) -> PreparedAffine:
    """Prepare standardized training input for ``head`` or ``dense`` ridge.

    ``ridge`` is non-negative and dimensionless: the standardized feature
    Gram matrix has unit diagonal before the ridge term is added.
    """
    if mode not in ("head", "dense"):
        raise ValueError("mode must be 'head' or 'dense'")
    if isinstance(ridge, (bool, np.bool_)) or not isinstance(
            ridge, (int, float, np.integer, np.floating)):
        raise ValueError("ridge must be a finite non-negative number")
    ridge_value = float(ridge)
    if not math.isfinite(ridge_value) or ridge_value < 0.0:
        raise ValueError("ridge must be a finite non-negative number")
    return PreparedAffine(_kv_array("x", x), mode, ridge_value)


def project(x: object, weight: object, bias: object) -> np.ndarray:
    """Apply persisted parameters and return float32 KV in input shape."""
    values = _kv_array("x", x)
    weights = _float_array("weight", weight)
    biases = _float_array("bias", bias)
    if weights.dtype != np.dtype(np.float16) or biases.dtype != np.dtype(np.float32):
        raise ValueError("weight must be FP16 and bias must be FP32")
    if not np.isfinite(weights).all() or not np.isfinite(biases).all():
        raise ValueError("weight and bias must contain only finite values")
    with np.errstate(over="ignore", invalid="ignore"):
        x32 = values.astype(np.float32)
    if not np.isfinite(x32).all():
        raise ValueError("x cannot be represented as finite float32 values")

    if weights.shape == (8, _HEAD_WIDTH, _HEAD_WIDTH) and biases.shape == (8, _HEAD_WIDTH):
        head_x = np.transpose(x32, (0, 2, 1, 3)).reshape(x32.shape[0], 8, _HEAD_WIDTH)
        with np.errstate(over="ignore", invalid="ignore"):
            head_y = np.einsum("nhi,hoi->nho", head_x, weights.astype(np.float32), optimize=True)
            head_y += biases[None, :, :]
        output = np.transpose(head_y.reshape(x32.shape[0], 8, 2, 128), (0, 2, 1, 3))
    elif weights.shape == (_DENSE_WIDTH, _DENSE_WIDTH) and biases.shape == (_DENSE_WIDTH,):
        with np.errstate(over="ignore", invalid="ignore"):
            output = (x32.reshape(x32.shape[0], _DENSE_WIDTH)
                      @ weights.astype(np.float32).T + biases).reshape(x32.shape)
    else:
        raise ValueError("weight and bias shapes must match a head or dense KV projection")
    if not np.isfinite(output).all():
        raise ValueError("projection output is not finite in float32")
    return output.astype(np.float32, copy=False)
