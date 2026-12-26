# Dory2 activation-aware weight fitting and compact Metal layouts

The offline exporter writes a separate Q4_K_M GGUF. The existing Crystal
and Metal paths can use it for prefill and decode. No runtime format,
kernel selection, or default checkpoint changes. The smaller table layouts
below are experiments with separate buffers and shaders. Their timing does
not apply to the exported GGUF.

## Fitting and replay

The experiment borrows activation sensitivity from
[AWQ](https://arxiv.org/abs/2306.00978) and the reconstruction objective
from [GPTQ](https://arxiv.org/abs/2210.17323). It uses a damped diagonal
of `XᵀX`. It omits AWQ channel rescaling and the full GPTQ Hessian update.

1. Collect BF16 inputs in an L=2 session, resetting between token files.
   The collector forces one input token at a time. Capture normalized inputs
   shared by GDP projections or FFN up, post-ReLU² inputs to FFN down, and
   the gated, normalized inputs to GDP output. Pool both visits to repeated
   physical layers. Record the final normalized input for the row count.
   Extra captures require both `trace_projection_inputs: true` and `trace: true`.
2. For each channel compute `E[j] = sum_t X[t,j]²`. Use
   `max(1e-8, d + (1-d) E[j] / mean(E))`, with uniform weights if all
   energies vanish. The default damping `d` is 0.5. Fit the original
   BF16 values with the pinned GGML weighted Q4_K encoder offline.
3. Decode both proposed and existing bytes, including rounded scales and
   minima. Replace a 256-weight block only when its weighted sum of squared
   errors strictly decreases in Float64. A tie preserves the existing block.
   Restrict writes to Q4_K matrices of FFN and GDP. Preserve Q6_K, full
   attention, embedding, head, metadata, and padding.
4. Evaluate every checkpoint on the same BF16 greedy prefixes. Replaying
   each model in turn limits residency to one set of weights and the saved
   reference logits. Report teacher top-1 agreement, mean KL from BF16 to
   the candidate in nats, and RMS logit difference. Stop at teacher EOS.
   These metrics measure fidelity to BF16. They do not measure corpus
   perplexity or task correctness.

Use the Metal bridge and the matching Dory2 BF16 and Q4_K_M checkpoints
described in [the main guide](dory2.md). Set `REF_BIN` to the absolute
`bin` directory of the external reference build at
`c7a2009584dce855eb7dece379010e89f1ceb521`. The offline encoder uses that
revision's GGML ABI. Each `.ids` file is a nonempty list of decimal Dory2
token IDs separated by commas or whitespace. Use separate evaluation data.

```sh
export RUN_SAFE_PASSTHROUGH_STDIO=1
LINK="$PWD/build/bridge.o -framework Metal -framework Foundation -lc++ -fuse-ld=/usr/bin/ld"
for tool in collect_activations compare_weights; do
  scripts/run_safe.sh "$(command -v crystal)" 300 8000 build --release --no-debug \
    "scripts/dory2_reference/$tool.cr" --link-flags "$LINK" -o "build/$tool"
done
scripts/run_safe.sh "$(command -v crystal)" 300 8000 build --release --no-debug \
  scripts/dory2_reference/quantize_activations.cr \
  --link-flags "$REF_BIN/libggml-base.dylib -Wl,-rpath,$REF_BIN" \
  -o build/quantize_activations
scripts/run_safe.sh build/collect_activations 360 19000 \
  "$DORY2_GGUF" train-a.ids train-b.ids > build/dory2-moments.json
scripts/run_safe.sh build/quantize_activations 1200 11500 \
  "$DORY2_GGUF" "$DORY2_Q4_GGUF" build/dory2-moments.json \
  build/dory2-fitted.gguf 0.5 > build/dory2-selected.csv
scripts/run_safe.sh build/compare_weights 260 19000 \
  "$DORY2_GGUF" heldout.ids 64 "$DORY2_Q4_GGUF" build/dory2-fitted.gguf
```

Model index 0 in this example is the control. The exporter checks dimensions,
visit counts and a gross source mismatch threshold of 25% relative weight
L2 per fitted matrix. The caller still needs to establish checkpoint and
calibration provenance. Publish to a fresh path on a filesystem supporting
hard links. The exporter writes a temporary sibling and links it into place
after the conversion succeeds. Existing files and dangling symlinks are
rejected. To roll back, select the original GGUF.

## Local M2 Max pilot

Starting from `ce1a15b3`, the BF16 collection used two sequences of 128 and
30 tokens. The 93 moment vectors had 158 or 316 observations each. Fitting
changed 7,307,491 of 7,749,120 blocks across 177 matrices. Both files have
774 tensors and 2,693,927,648 bytes. A separate decoder checked 18,720
sampled block decisions and the complete file outside the selected matrices.
An invalid repeated-layer count, an existing file and a dangling link
all failed before publication.

| File | SHA-256 |
| --- | --- |
| Q4_K_M control | `d7435ce3eae3b05b642572fb53615e27df3bd66426f65c29dedc7b3f1567dafb` |
| Fitted Q4_K_M | `be234981f0ecafe2848e6e401ff66464330bb249abe2af5b3e512dfc39181541` |

Each row below uses 64 common teacher prefixes. Code and story had also
been used for screening candidate rules on captured Q4_K_M inputs. The
Russian and math sequences were added after selecting the rule. None
contributed BF16 calibration moments. A separate disk-backed replay agreed
with the in-memory comparison within 1e-10 for KL and RMS. A short EOS case
stopped after two predictions and is excluded from the table.

| Prompt | Control matches | Fitted matches | Control KL | Fitted KL |
| --- | ---: | ---: | ---: | ---: |
| Code | 62 | 59 | 0.021234 | 0.014952 |
| Story | 55 | 55 | 0.069603 | 0.053824 |
| Russian | 57 | 59 | 0.042322 | 0.036151 |
| Math | 62 | 63 | 0.018128 | 0.011182 |
| Total matches and mean KL | 236/256 | 236/256 | 0.037822 | 0.029027 |

Mean KL fell 23.25%. Code lost three top-1 matches. Aggregate agreement
hides that regression. The pilot cannot establish unchanged quality.

### Free generation without drafting

Queued L=2 decode, context capacity 512, 160 timed steps after prompt
processing, including the drain. Each model had one warmup and three
measured windows per prompt. Order alternated, reversing the initial order
for story. Each run had to reproduce its own IDs and final FP32 logits.
The control also matched an earlier saved trace. Require three fresh idle
readings at or below 10% before launch. Select the fastest eligible window
separately per prompt and model. The [clock observer](../scripts/dory2_reference/gpu_clock.py)
uses active-time-weighted frequency. Require at least 1370 MHz, 70% sample
coverage and 70% active time. One fitted code window at 1341.39 MHz was
excluded.

| Prompt | Control tokens/s | MHz | GPU busy | Fitted tokens/s | MHz | GPU busy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Code | 85.165 | 1387.33 | 100% | 86.200 | 1398.00 | 100% |
| Story | 80.785 | 1376.64 | 97.9% | 82.627 | 1381.49 | 99.1% |

The models agreed for the first two predictions on code and seven on story
before diverging. Different generated inputs and clocks confound attribution.
The fitted checkpoint uses the original byte budget. At 86.200 tokens/s
the remaining gap to 90 is about 490 microseconds per token. No prefill
throughput was measured in this experiment.

## Compact formats tested

### Which calibration signals transfer?

Before the full export, a CPU screen used Q4_K_M captures from two
calibration prompts and two additional prompts, with 16 steps per prompt.
Compare `||X (W-Q)ᵀ||₂ / ||X Wᵀ||₂` against the existing checkpoint,
using BF16 weights and pooling visits. The 32- and 64-row screens used
disjoint stratified midpoints. On the 64-row split, the weighted encoder
with uniform weights improved both additional prompts on 69/177 Q4_K
matrices. Undamped channel energy improved 158, and damping 0.5 improved
163. Median error ratios for the damped variant were 0.882 and 0.896.
Replacing Q6_K with the same fitted Q4_K improved 0/30 matrices, with
ratios of 3.63 and 3.85.

A separate fixed-header experiment updated legal Q4_K codes by two
coordinate sweeps using the current projection residual. The objective
improved on calibration data in all 48 matrix/damping pairs. At damping
1.0, median errors on other inputs were 1.12 and 1.24 times the control.
The short calibration overfit. Retain the diagonal fit and test it against
the complete model.

### Where variable precision failed

| Layout | Byte budget | Strongest counterexample |
| --- | --- | --- |
| 3/4/5 bits per 32 values, eight 256-weight blocks per slab | 128 B scales, 16 B masks, 768 B base and 44 extra 4 B planes give 136 B per block | All three sampled FFN up matrices worsened on both prompts. |
| Five-bit base plus one refinement bit in 14 of 16 groups | 208 B per block versus 210 B for Q6_K | All 17 FFN down projections worsened on both prompts. GDP V improved on 10/13 and 11/13, saving under 1% of bytes. |
| Five of twelve contiguous stripes at Q3_K, seven at Q4_K after channel sorting | Estimated 126 MB less per token across 148 matrices including lookup and alignment | Zero matrices improved on both prompts. Median error ratios were 1.31 and 1.37. |

A stronger warning came from refining only 12 groups at 204 B. Median
diagonal-weighted error on FFN down fell to 0.590 times the control while
actual projection error rose to 1.231 and 1.569 times the control. The
diagonal omits correlations. It cannot certify a precision reduction.

### Fixed-stride Q4 with learned scale and minimum tables

Keep 128 bytes of packed nibbles per 256 weights. Each group of 32 selects
a pair of FP16 values from a table trained per physical matrix. Reconstruct
`scale * code - minimum`. Seed by quantiles of group range and center.
Alternate weighted code and selector search with least-squares pair updates
four times. Round the table to FP16 for assignment. Adapt the selector
offline. At inference every block has the same offsets, with no search,
variable-length streams, or branch on a lane's precision.

| Encoding | Bytes per 256 | Matrix table | Total bytes per 12288 × 3072 FFN up | Reduction |
| --- | ---: | ---: | ---: | ---: |
| Q4_K | 144 | 0 | 21,233,664 | 0% |
| 8-bit index | 136 | 1,024 | 20,055,040 | 5.55% |
| 10-bit index | 138 | 4,096 | 20,353,024 | 4.15% |

The physical order is a table of `half2` entries, eight index bytes per
block, an optional separate array of one 16-bit word per block carrying
two high bits per index, then the nibble stream. Pair corresponding
values from consecutive groups of 32 in each byte. A 32-lane SIMD group
uses four octets to read four blocks and produces two output rows. Both
shaders specialize FFN up to the exact dimensions above. Their per-lane
table reads add dependencies, so the byte count alone cannot predict time.

For the 8-bit table, train on 64 stratified BF16 rows and compare 32 disjoint
rows on both prompts. Of 125 Q4_K matrices, 56 improved on both prompts
versus 112 with fitted Q4_K. For FFN up alone the counts were 11/23 and
21/23. In layer 34 the sampled linear errors were just 0.783 and 0.811
times the original. On four story inputs, evaluating all 12,288 outputs
after ReLU² instead increased error from 7.86% to 9.15%.

We then checked the whole FFN through the down projection, before residual
addition. The target applied both BF16 matrices in FP64 to the same captured
Q4_K_M inputs. All four layers have native Q6_K down weights. Each case
uses 16 positions from one prompt at one logical visit. The 10-bit version
used 256 training rows, so table size and training sample size both changed.

| Physical layer | Logical visits | Cases | Fitted Q4_K wins | 8-bit index wins | 10-bit index wins |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | 1 | 2 | 2 | 0 | 0 |
| 6 | 6 | 2 | 2 | 2 | 2 |
| 17 | 17, 41 | 4 | 4 | 0 | 2 |
| 34 | 34, 58 | 4 | 4 | 0 | 3 |

Wins require lower relative L2 than the original Q4_K_M on that case.
Layer 17 with 10-bit indices improved on both prompts at visit 17 and
regressed on both at visit 41. On story, error changed from 7.50% to
7.23% on the first visit and from 6.89% to 7.30% on the second. A single
packed matrix serves both. The current sample supports further tests of
layer 6 only. It does not establish a safe matrix selection rule.

### Metal timing and decision

The microbenchmark cycles through four resident matrices and four input
vectors per matrix. It times command-buffer GPU execution for batched
single-row FFN up calls with fused ReLU², excluding encoding and packing.
Each arm has a warmup and three alternating windows. Apply the same clock
and activity filters as above. Check all output vectors against each
format's own CPU reconstruction with FP64 matrix products and FP32 output
storage. Maximum relative L2 was under 3e-7. This tests the decoder
separately from the error against BF16.

| Variant and calls/window | Best Q4_K µs, MHz, busy | Best table µs, MHz, busy |
| --- | --- | --- |
| 8-bit, 12,288 | 64.172, 1381.53, 100% | 63.665, 1370.63, 87.1% |
| 8-bit, 16,384, reversed order | 61.276, 1392.50, 100% | 59.153, 1393.23, 100% |
| 10-bit, 16,384 | 60.915, 1393.97, 100% | 64.199, 1392.21, 100% |

Only one 8-bit window qualified in the first series. In the longer series,
the 8-bit kernel used 3.46% less time. The 10-bit version used 5.39% more
time than its own control despite a smaller footprint. Even extrapolating
the 2.123 µs saving to all 33 FFN up visits would yield about 70 µs per
token, well short of the observed gap. This is illustrative arithmetic.
There is no end-to-end table-format speed result.

Keep both table formats experimental. A useful next test would retain
the 8-bit index, fit the table against post-activation FFN outputs, and
fall back per matrix when either visit worsens on separate validation
inputs. Confirm on fresh BF16 prefixes, task evaluations and both prefill
and decode before changing defaults. Recheck results after changes to
checkpoints, calibration texts, logical visits, packing, GPU or kernels.

## Checks

```sh
scripts/run_safe.sh "$(command -v crystal)" 240 7500 spec \
  spec/dory2_activation_quant_spec.cr spec/dory2_weight_calibration_spec.cr \
  spec/dory2_qbit_reconstruction_spec.cr spec/dory2_inspector_spec.cr
DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 240 19000 spec \
  spec/dory2_session_spec.cr -e "captures projection inputs" --link-flags "$LINK"
```

The local run passed 30 CPU examples and one opt-in BF16 Metal example.
The latter compared logits byte for byte, preserved existing trace keys
and values, checked all 134 added captures for width and finite values,
and verified invalidation after reset. Two builds of the exporter, one
with four workers and one with the default execution context, produced
identical CSV decisions and identical GGUF files.
