"""CPU reference for plain, non-imatrix GGML Q4_K and Q5_K quantization.

The caller supplies a compatible llama.cpp libggml-base library. Matrices
are row-major float32, with one or more complete 256-value blocks per row.
The resulting bytes use the little-endian GGML block layout.
"""
from __future__ import annotations

import ctypes as ct
import operator
import sys

import numpy as np

_Q4_K = 12
_Q5_K = 13
_BLOCK = 256
_FLOAT_LIMIT = 65504.0
_FloatPtr = ct.POINTER(ct.c_float)


def _shape(shape):
    try:
        rows, cols = (operator.index(n) for n in shape)
    except (TypeError, ValueError):
        raise ValueError("shape must contain two integer dimensions") from None
    if rows <= 0 or cols <= 0 or cols % _BLOCK:
        raise ValueError("shape must be positive with columns divisible by 256")
    return rows, cols


class _KSource:
    _type: int
    _block_bytes: int
    _name: str

    def __init__(self, library):
        if sys.byteorder != "little":
            raise RuntimeError(f"{self._name} source requires a little-endian host")
        self._lib = ct.CDLL(str(library))
        decode_name = f"dequantize_row_{self._name.lower().replace('_k', '_K')}"
        for name, args, result in (
            ("ggml_blck_size", [ct.c_int], ct.c_int64),
            ("ggml_type_size", [ct.c_int], ct.c_size_t),
            ("ggml_quantize_chunk", [ct.c_int, _FloatPtr, ct.c_void_p,
                                     ct.c_int64, ct.c_int64, ct.c_int64, _FloatPtr], ct.c_size_t),
            (decode_name, [ct.c_void_p, _FloatPtr, ct.c_int64], None),
        ):
            fn = getattr(self._lib, name)
            fn.argtypes = args
            fn.restype = result
        self._decode = getattr(self._lib, decode_name)
        if (self._lib.ggml_blck_size(self._type) != _BLOCK
                or self._lib.ggml_type_size(self._type) != self._block_bytes):
            raise RuntimeError(f"incompatible GGML {self._name} layout")

    def encode(self, matrix) -> bytes:
        x = np.asarray(matrix)
        if x.dtype != np.dtype(np.float32) or x.ndim != 2:
            raise ValueError("matrix must be a two-dimensional native float32 array")
        rows, cols = _shape(x.shape)
        low, high = float(x.min()), float(x.max())
        # The conservative limit also keeps internal FP16 headers representable.
        if not (np.isfinite(low) and np.isfinite(high)
                and -_FLOAT_LIMIT <= low <= high <= _FLOAT_LIMIT):
            raise ValueError("matrix values must be finite and within +/-65504")
        x = np.ascontiguousarray(x)
        size = rows * (cols // _BLOCK) * self._block_bytes
        output = (ct.c_ubyte * size)()
        written = self._lib.ggml_quantize_chunk(
            self._type, x.ctypes.data_as(_FloatPtr), output, 0, rows, cols, None)
        if written != size:
            raise RuntimeError(f"GGML wrote {written} bytes, expected {size}")
        return bytes(output)

    def decode(self, raw: bytes, shape) -> np.ndarray:
        rows, cols = _shape(shape)
        size = rows * (cols // _BLOCK) * self._block_bytes
        if not isinstance(raw, bytes) or len(raw) != size:
            raise ValueError(f"raw must contain exactly {size} bytes")
        result = np.empty((rows, cols), dtype=np.float32)
        self._decode(ct.cast(ct.c_char_p(raw), ct.c_void_p),
                     result.ctypes.data_as(_FloatPtr), rows * cols)
        return result


class Q4Source(_KSource):
    _type, _block_bytes, _name = _Q4_K, 144, "Q4_K"


class Q5Source(_KSource):
    _type, _block_bytes, _name = _Q5_K, 176, "Q5_K"
