# Qwen Image Q5_K MM128 component replay

This M2 Max benchmark changes one part of the input-first gate/up projection
at a time. The [saved Q5_K fixtures](../q5k_vec4/README.md#running-the-replay)
use 4,096 image rows, K = 4,096 and 24,576 outputs. The shared driver loads
the GGUF weights and checks the input and reference hashes. Each threadgroup
has 256 threads and 24 KiB of shared memory. Weight decoding stays local.
The runner pins the production shader hash. The `c64_t16` arm compiles
the [resident worker specialization](../../../docs/qwen-image21-studio.md#q5_k-accumulator-geometry-on-cached-steps)
under its own pipeline name. The remaining alternatives are replay-only.

Set `PANEL` to the capture directory and `QWEN_IMAGE21_GGUF` to the matching
checkpoint. Run the panels serially from the repository root, using a
new directory per invocation.

```sh
make build/bridge.o
runner=benchmarks/image_studio/q5k_mm128/run.py
out=$(mktemp -d "$HOME/q5k-mm128-XXXXXX")
python3 -B "$runner" --panel components "$QWEN_IMAGE21_GGUF" "$out/components" \
  "$PANEL/scene-12/fixture" "$PANEL/type-07/fixture"
python3 -B "$runner" --panel schedule "$QWEN_IMAGE21_GGUF" "$out/timing" \
  "$PANEL/type-07/fixture" "$PANEL/scene-12/fixture"
python3 -B "$runner" --panel geometry "$QWEN_IMAGE21_GGUF" "$out/geometry" \
  "$PANEL/type-07/fixture" "$PANEL/scene-12/fixture"
python3 -B "$runner" --panel handoff --rounds 4 "$QWEN_IMAGE21_GGUF" "$out/handoff" \
  "$PANEL/type-07/fixture" "$PANEL/scene-12/fixture"
```

The original capture directory is `generation-quality/qwen-q5k-vec4-CgxEiw`.
Fixtures, generated shaders, binaries and logs stay outside Git.

## What each comparison measures

The first four named diagnostics intentionally change the output. They measure how
sensitive the full projection is to an intervention. They cannot give
additive latency shares. Occupancy, overlap, memory traffic and register
lifetimes can all change.

| Probe | Intervention |
|---|---|
| `mma_half`, `mma_extra` | Skip or repeat updates to alternating 8×8 fragments, yielding 8 or 24 MMA updates per K8 instead of 16. Every operand fragment still feeds retained outputs. |
| `raw_bytes` | Use a scaled difference of the same two byte streams. Drop metadata, bit extraction and affine decoding. Preserve panel writes and MMA. |
| `reuse_two` | Fill the first two weight panels, then reuse them for the remaining 126 K32 positions. Keep all activation loads, barriers and MMA. |
| `control` | Run the same stock pipeline in both slots to estimate local variation. |
| `no_first`, `no_middle`, `no_last`, `no_simd` | Remove individual or all SIMD-only scheduling barriers before weight loads, between loads or before the MMA. |
| `extra_tg` | Add one threadgroup barrier per K32 before filling the alternate buffer. This tests the marginal cost of more synchronization. |
| `interleave`, `bits` | Alternate lower and upper accumulators, or reconstruct the five-bit code before scaling. |
| `early_x`, `early_w`, `early_both` | Fill the alternate activation, weight or both panels before the current MMA loop. Keep the cursor updates and cross-group fences in place. |
| `by_weight`, `middle_only` | Visit independent accumulators by weight fragment, or retain only the middle SIMD barrier. |

## Accumulator geometry

The geometry panel keeps eight SIMD groups, the 64-channel × 128-token
threadgroup tile and both 64-token store waves. Each SIMD group holds
16 independent FP32 8×8 accumulators. It updates each one in the same
128 ascending K32 panels and four ascending K8 slices per panel.
The local Q5_K decoder, input staging, fences and final rounding stay
in their stock positions.

Names give channels × total tokens per SIMD group. For example, `c64_t16`
assigns all 64 channels and eight tokens in each wave to a group.
Group `s` handles rows `8*s..8*s+7` and `64+8*s..64+8*s+7`. The
`c16_t64` and `c8_t128` variants trade channels for tokens. The other
three arms retain the stock 32×32 shape. `token_first` changes the
group numbering, while `stripe_c` and `stripe_t` alternate ownership
of channel or token fragments across groups.

[geometry.py](geometry.py) enumerates the 64 scratch fragments in one
wave before compilation. It rejects gaps or overlapping writers. The
second wave uses the same scratch coordinates after the stock fence,
with a fixed offset of eight token fragments in the activation panel.
All arms must pass the full saved-output comparison. See the
[paired measurements](../../../docs/metal-kernel-audit-m2-max.md#qwen-image-q5_k-mm128-accumulator-geometry-on-december-17).

## Gate/up to SwiGLU

The optional handoff panel measures the two dispatches together. The stock
projection already writes `float(half(value))`. The candidate stores that
same half, then converts it back to FP32 at the SwiGLU load. This changes
the intermediate from 384 to 192 MiB. The consumer keeps the stock FP32
expression. Both pipeline pairs run in one serial encoder per sample.
For validation only, a separate command widens the candidate buffer back
to FP32. Each sample checks the complete projection against the saved file
and the 192 MiB activation against the warmed stock chain. Both intermediate
buffers are allocated in the probe, so the size difference is no measure
of process peak memory.

## Checks and interpretation

Every layer warms stock and each variant. The default two rounds give one
ABBA and one BAAB group per variant and layer. Use `--rounds 4` to repeat
both orders. The driver rotates variant order by layer and reverses it
on scene. A and B alternate within the same process. The elapsed GPU
timestamps cover one projection or the handoff pair. Common activation
conversion, validation and warm-ups are excluded.

The probe poisons all 384 MiB of output before every dispatch. Exact paths
must match the reference byte for byte. Each diagnostic must differ, stay
finite and nonzero, and match its own warm-up on every repeat. The two MMA
diagnostics also check every retained 8×8 fragment against stock and verify
the skipped or repeated region. Diagnostic outputs never count toward
stock parity.

Each case stores `measure.log` and `summary.json` with matched group times.
The top-level summary compares the two arithmetic means across balanced
groups. Positive deltas mean longer GPU times. Median paired changes and
A/A variation help distinguish drift from large effects. Check the
[measured results](../../../docs/metal-kernel-audit-m2-max.md#qwen-image-q5_k-mm128-component-replay-on-december-17)
before drawing conclusions about this shape.
