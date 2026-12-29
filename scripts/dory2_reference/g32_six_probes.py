"""Generate opt-in diagnostic MSL variants from the captured G32 Six source.

The four compute probes preserve the Six entry, bindings, packed-row layout,
code-word loads, activation loads, and SIMD reduction. ``direct_ids`` bypasses
only ID restoration and uses ``id = group``. Its control decodes identity IDs
from transformed records. ``cheap_gaussian`` uses raw nibble values instead
of exact centroids, changing both the numerics and the instruction mix.
``load_floor`` checksums every header, record, and code byte while retaining
the entry and bindings. It skips activation reads and FFN math.
``aliased`` masks only the weight row pointer for a tiled 512-row replay.
"""

from __future__ import annotations

import hashlib


CAPTURE_SHA256 = "b01fb85109b02a96711c8e3c349908a1eedd8decd774c384df23c2e68190af8b"
COMPUTE_MODES = (
    "real_ids_real_gaussian",
    "direct_ids_real_gaussian",
    "real_ids_cheap_gaussian",
    "direct_ids_cheap_gaussian",
)
MODE_NAMES = COMPUTE_MODES + ("aliased", "load_floor")

_ID_RESTORE_BLOCK = """#if defined(DORY2_G32_TRANSITION) && !defined(DORY2_G32_SIX_FOLD)
    const uint high = dory2_g32_transition_high(group, ids.w, uint(row[244u]), uint(row[245u]));
#else
    const uint high = (ids.w >> (3u * wave)) & 7u;
#endif
    const uint id = (high << 4u) | (word >> 12u);"""
_DIRECT_ID_BLOCK = "    const uint id = group;"

_TABLE_DECODE_SIGNATURE = "static inline void dory2_g32_table_decode("
_TABLE_DECODE_CHEAP_BODY = """{
    lo0 = float4(as_type<uchar4>(q.x & 0x0f0f0f0fu));
    lo1 = float4(as_type<uchar4>(q.y & 0x0f0f0f0fu));
    hi0 = float4(as_type<uchar4>((q.x >> 4u) & 0x0f0f0f0fu));
    hi1 = float4(as_type<uchar4>((q.y >> 4u) & 0x0f0f0f0fu));
}"""

_ALIASED_ROW_ANCHOR = """#elif defined(DORY2_G32_STRIPE)
    device const uchar* row = weights + size_t(row_index) * 1840u;"""
_ALIASED_ROW_REPLACEMENT = """#elif defined(DORY2_G32_STRIPE)
    device const uchar* row = weights + size_t(row_index & 511u) * 1840u;"""
_SIX_KERNEL_ANCHOR = "#elif defined(DORY2_G32_SIX)\nkernel void dory2_g32_six_up("

_LOAD_FLOOR_BODY = """    const uint token = group.x;
    const uint row_index = group.y * 2u + uint(simd);
    device const uchar* row = weights + size_t(row_index) * 1840u;
    const uint lane_id = uint(lane);
    const uint slot = lane_id >> 1u;
    const uint part = lane_id & 1u;
    const uint4 record = reinterpret_cast<device const uint4*>(row + 48u)[slot];
    const uint header = reinterpret_cast<device const uint*>(row)[min(lane_id, 11u)];
    uint checksum = header ^ record.x ^ record.y ^ record.z ^ record.w;
    #pragma clang loop unroll(full)
    for (uint wave = 0u; wave < 6u; ++wave) {
        const uint group_index = wave * 16u + slot;
        const uint code_offset = 304u + 16u * group_index + 8u * part;
        const uint2 codes = *reinterpret_cast<device const uint2*>(row + code_offset);
        checksum = (checksum << 5u) | (checksum >> 27u);
        checksum ^= codes.x;
        checksum = checksum * 1664525u + codes.y + wave;
    }
    const uint total = simd_sum(checksum);
    if (lane == 0u) {
        output[size_t(token) * 12288u + row_index] = float(total);
    }
}"""


def _replace_once(source: str, before: str, after: str) -> str:
    if source.count(before) != 1:
        raise ValueError(f"Expected one source anchor for {before.splitlines()[0]}")
    return source.replace(before, after, 1)


def _body(source: str, signature: str, replacement: str) -> str:
    # Both functions in the pinned MSL have a unique signature and their
    # closing brace in column zero. Preserve the signature and final newline.
    if source.count(signature) != 1:
        raise ValueError(f"Expected one function for {signature}")
    start = source.index("{", source.index(signature) + len(signature))
    end = source.index("\n}", start) + 2
    return source[:start] + replacement + source[end:]


def generate_variants(source_text: str) -> dict[str, str]:
    """Produce only the matched probes reviewed for this exact shader."""
    if hashlib.sha256(source_text.encode()).hexdigest() != CAPTURE_SHA256:
        raise ValueError("Expected the captured default 64-thread Six Stripe MSL")
    direct = _replace_once(source_text, _ID_RESTORE_BLOCK, _DIRECT_ID_BLOCK)
    return {
        "real_ids_real_gaussian": source_text,
        "direct_ids_real_gaussian": direct,
        "real_ids_cheap_gaussian": _body(source_text, _TABLE_DECODE_SIGNATURE, _TABLE_DECODE_CHEAP_BODY),
        "direct_ids_cheap_gaussian": _body(direct, _TABLE_DECODE_SIGNATURE, _TABLE_DECODE_CHEAP_BODY),
        "aliased": _replace_once(source_text, _ALIASED_ROW_ANCHOR, _ALIASED_ROW_REPLACEMENT),
        "load_floor": _body(source_text, _SIX_KERNEL_ANCHOR, "{\n" + _LOAD_FLOOR_BODY),
    }
