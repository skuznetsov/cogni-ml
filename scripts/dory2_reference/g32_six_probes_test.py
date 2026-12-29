"""Focused source-generation checks for the captured default Six Stripe MSL."""

from pathlib import Path
import hashlib
import unittest

import g32_six_probes as probes


ROOT = Path(__file__).parent


def default_six_source() -> str:
    """Assemble the exact default source expression from g32_sources.cr."""
    read = lambda name: (ROOT / name).read_text(encoding="utf-8")
    prefix = (
        "#define DORY2_G32_SIX 1\n"
        "#define DORY2_G32_STRIPE 1\n"
        "#define DORY2_G32_MANTISSA 1\n"
        "#define DORY2_G32_STREAM 1\n"
    )
    return (
        prefix
        + read("g32_trial.metal")
        + "\n"
        + read("g32_table.metal")
        + "\n"
        + read("g32_u16.metal")
        + "\n#define DORY2_G32_WIDE 1\n"
        + read("g32_compact.metal")
        + "\n#define DORY2_G32_PAIRED 1\n"
        + read("g32_five.metal")
    )


def function_text(source: str, signature: str) -> str:
    if source.count(signature) != 1:
        raise AssertionError(f"expected unique function {signature!r}")
    start = source.index(signature)
    opening = source.index("{", start + len(signature))
    depth = 0
    for index in range(opening, len(source)):
        if source[index] == "{":
            depth += 1
        elif source[index] == "}":
            depth -= 1
            if depth == 0:
                return source[start : index + 1]
    raise AssertionError(f"unterminated function {signature!r}")


class SixProbeSourceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = default_six_source()
        cls.variants = probes.generate_variants(cls.source)

    def test_assembled_source_is_the_captured_default_and_has_expected_tail(self):
        self.assertEqual(hashlib.sha256(self.source.encode()).hexdigest(), probes.CAPTURE_SHA256)
        self.assertTrue(self.source.startswith(
            "#define DORY2_G32_SIX 1\n"
            "#define DORY2_G32_STRIPE 1\n"
            "#define DORY2_G32_MANTISSA 1\n"
            "#define DORY2_G32_STREAM 1\n"
        ))
        self.assertEqual(self.source.count("kernel void dory2_g32_six_up("), 2)
        self.assertIn(probes._SIX_KERNEL_ANCHOR, self.source)
        self.assertTrue(self.source.endswith("}\n"))

    def test_modes_keep_entry_bindings_code_loads_activation_visits_and_reduction(self):
        self.assertEqual(set(self.variants), set(probes.MODE_NAMES))
        # There are two preprocessor-arm spellings of the same entry; compare
        # the default Six arm's signature separately from its function body.
        signature_start = self.source.index(probes._SIX_KERNEL_ANCHOR)
        signature_open = self.source.index("{", signature_start)
        default_signature = self.source[signature_start : signature_open + 1]
        for mode in probes.COMPUTE_MODES + ("aliased", "load_floor"):
            variant = self.variants[mode]
            anchor_start = variant.index(probes._SIX_KERNEL_ANCHOR)
            anchor_open = variant.index("{", anchor_start)
            self.assertEqual(variant[anchor_start : anchor_open + 1], default_signature)
            self.assertIn("device const uchar* weights [[buffer(0)]],", variant)
            self.assertIn("device const float* input [[buffer(1)]],", variant)
            self.assertIn("device float* output [[buffer(2)]],", variant)

        source_five = function_text(self.source, "static inline float dory2_g32_five_lane(")
        source_gaussian = function_text(
            self.source,
            "static inline float dory2_g32_compact_gaussian(",
        )
        for mode in probes.COMPUTE_MODES:
            self.assertEqual(
                function_text(self.variants[mode], "static inline float dory2_g32_five_lane("),
                source_five,
            )
            self.assertEqual(
                function_text(self.variants[mode], "static inline float dory2_g32_compact_gaussian("),
                source_gaussian,
            )
        source_kernel = self.source[self.source.index(probes._SIX_KERNEL_ANCHOR) :]
        for mode in probes.COMPUTE_MODES:
            variant = self.variants[mode]
            self.assertEqual(variant[variant.index(probes._SIX_KERNEL_ANCHOR) :], source_kernel)
        self.assertIn("simd_sum(partial)", source_kernel)

    def test_direct_ids_preserve_descriptor_and_skip_id_restoration(self):
        direct = function_text(
            self.variants["direct_ids_real_gaussian"],
            "static inline uint2 dory2_g32_entry(",
        )
        stripe = direct.split("#ifdef DORY2_G32_STRIPE", 1)[1].split(
            "#elif defined(DORY2_G32_DENSE)", 1
        )[0]
        self.assertIn("const uint id = group;", stripe)
        self.assertNotIn("const uint high =", stripe)
        self.assertIn("return uint2(word & 4095u, id);", stripe)
        self.assertNotIn("const uint id = group;", self.variants["real_ids_real_gaussian"])

    def test_cheap_gaussian_only_replaces_centroid_decode(self):
        exact = function_text(self.source, "static inline void dory2_g32_table_decode(")
        cheap = function_text(
            self.variants["real_ids_cheap_gaussian"],
            "static inline void dory2_g32_table_decode(",
        )
        self.assertIn("dory2_g32_pair_bits[q.x & 255u]", exact)
        self.assertNotIn("dory2_g32_pair_bits", cheap)
        for decode in (
            "lo0 = float4(as_type<uchar4>(q.x & 0x0f0f0f0fu));",
            "lo1 = float4(as_type<uchar4>(q.y & 0x0f0f0f0fu));",
            "hi0 = float4(as_type<uchar4>((q.x >> 4u) & 0x0f0f0f0fu));",
            "hi1 = float4(as_type<uchar4>((q.y >> 4u) & 0x0f0f0f0fu));",
        ):
            self.assertIn(decode, cheap)
        self.assertEqual(
            function_text(self.variants["direct_ids_cheap_gaussian"],
                          "static inline uint2 dory2_g32_entry("),
            function_text(self.variants["direct_ids_real_gaussian"],
                          "static inline uint2 dory2_g32_entry("),
        )

    def test_aliased_masks_only_the_six_stripe_weight_row(self):
        aliased = self.variants["aliased"]
        self.assertEqual(aliased.count("row_index & 511u"), 1)
        self.assertIn(
            "device const uchar* row = weights + size_t(row_index & 511u) * 1840u;",
            aliased,
        )
        self.assertEqual(
            aliased.replace("row_index & 511u", "row_index", 1),
            self.source,
        )

    def test_load_floor_checksums_all_weight_regions_and_preserves_final_newline(self):
        floor = self.variants["load_floor"]
        kernel = function_text(
            floor[floor.index(probes._SIX_KERNEL_ANCHOR) :],
            "kernel void dory2_g32_six_up(",
        )
        for marker in (
            "row + 48u)[slot]",
            "row)[min(lane_id, 11u)]",
            "record.x ^ record.y ^ record.z ^ record.w",
            "304u + 16u * group_index + 8u * part",
            "*reinterpret_cast<device const uint2*>(row + code_offset)",
            "checksum ^= codes.x;",
            "checksum = checksum * 1664525u + codes.y + wave;",
            "simd_sum(checksum)",
            "output[size_t(token) * 12288u + row_index] = float(total);",
        ):
            self.assertIn(marker, kernel)
        self.assertNotIn("input +", kernel)
        self.assertTrue(floor.endswith("}\n"))
        self.assertEqual(floor.count("kernel void dory2_g32_six_up("), 2)

    def test_incompatible_sources_fail_closed(self):
        with self.assertRaises(ValueError):
            probes.generate_variants(self.source.replace("DORY2_G32_SIX 1", "DORY2_G32_SIX 0", 1))


if __name__ == "__main__":
    unittest.main()
