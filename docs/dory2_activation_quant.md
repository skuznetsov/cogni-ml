# Dory2 activation-aware weight fitting and compact Metal layouts

The offline exporter writes a separate Q4_K_M GGUF. The existing Crystal
and Metal paths can use it for prefill and decode. The compact LUT8 experiment
uses a separate opt-in bundle and Metal kernels. Its measurements apply
only when the bundle is enabled. The default checkpoint is unchanged.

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
Russian and math sequences were added after selecting the rule. The
50-token code prompt matches the start of the 128-token calibration
sequence, so that row is not independent of calibration. A separate
disk-backed replay agreed with the in-memory comparison within 1e-10
for KL and RMS. A short EOS case stopped after two predictions and is
excluded from the table.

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

Keep both table formats experimental. The next section tests the 8-bit
index with a full FFN objective. Recheck results after changes to
checkpoints, calibration texts, logical visits, packing, GPU or kernels.

## Per-matrix LUT8 selection at the FFN output

The optional `--lut8 FILE` path uses a separate bundle with the original
Q4_K_M GGUF. Omitting the flag restores the original path. The first bundle version
contains only selected FFN up matrices. The [paired version](#joint-lut8-up-and-native-down-fitting)
also supports native Q4_K and Q6_K down edits.
Selection happens offline for each physical matrix. Both visits to a
shared matrix use the same bytes. The current experiment targets L=2.

### What the fitter measures

The [collector](../scripts/dory2_reference/lut8_inputs.cr) runs BF16 with
a fresh state for each prompt and records the normalized inputs to all
33 logical FFNs. The prefix sets up the context. The last 32 positions
are processed individually. The [reader](../scripts/dory2_reference/lut8_matrices.cr)
uses the Crystal GGUF decoder to stream the BF16 and deployed up/down
matrix pairs for each of the 23 physical layers. Captures must match the
BF16 file digest and the ordered two-pass layout. The importer rejects
reused names, prefix duplicates and shared contiguous sequences of 32
IDs (shorter for a capture with fewer rows). It cannot detect paraphrases.

For each visit with inputs X the target is
`Y = ReLU(X U_bfᵀ)² D_bfᵀ` before the residual. For LUT8, use the candidate
up matrix and the actual decoded down matrix. Fit the mean over visits
of `||Y_candidate - Y||² / ||Y||²` plus 0.05 times the weighted squared
up-weight error. The [fitter](../scripts/dory2_reference/lut8_fit.py)
initializes group scales and minima with a diagonal Gauss–Newton
approximation. It accounts for the ReLU² derivative, the deployed down
column norm, and the per-visit target energy. It shrinks this metric
10% toward a per-neuron prior with damped input-channel energy.
The [offline helper](../scripts/dory2_reference/lut8_fit.cpp) enumerates
all 256 scale/minimum pairs per 32 weights. After weight reconstruction,
the fitter backpropagates the actual output residual through the deployed
down projection. It tries up to four table updates and one reassignment.
Accept a rounded FP16 table or a projected code update only if the
regularized training objective falls and no visit's output loss increases.

The [scorer](../scripts/dory2_reference/lut8_select.py) separately decodes
the bytes and computes each prompt/visit's relative L2 in FP64. Both the
selection and confirmation splits must cover all expected visits.
On **each** split, require no regression on any prompt or visit and at
least one strict improvement over native Q4_K_M. Missing or invalid cases
cannot pass. Neither split supplies gradients. Both participate in the
selection decision, so reserve different prompts for the end-to-end test.

### Storage and inference

Each matrix holds 256 FP16 scale/minimum pairs, one byte per group of
32 weights and two four-bit codes per byte. A code reconstructs as
`scale * code - minimum`. Adjacent 32-weight groups share low and high
nibbles. One matrix occupies 20,055,040 bytes versus 21,233,664 for Q4_K.
The [bundle reader](../src/ml/models/dory2/lut8_bundle.cr) checks the
version, SHA-256 of the mapped base GGUF, sorted unique physical layer
IDs, a digest covering the base hash, ID and payload per entry, finite
tables, positive scales and exact EOF. These checks detect corruption and
accidental mismatches. They do not authenticate the producer.

The [decode kernel](../src/ml/metal/kernels/dory2/lut8_up.metal) uses
two SIMD groups per threadgroup and fuses ReLU². Strict and verifier
calls keep that reduction for every row. Ordinary prefill at 64 or
more rows uses [64×64 FP32 tiles](../src/ml/metal/kernels/dory2/quant_prefill.metal)
with direct input reads for full tiles and staged reads for the tail.
All kernels consume the same packed buffer. The original GGUF remains
mapped and each selected matrix adds a shared Metal allocation. Smaller
logical reads do not imply lower total residency or lower DRAM traffic.

### Reproduction

Use the Metal bridge, checkpoint variables and `LINK` above. The offline
step needs Python 3, NumPy and clang++ with C++17 support. Each capture
and output directory must be new. Keep per-prompt files separate. Three
training prompts provide 96 rows per logical visit in the example.

```sh
export RUN_SAFE_PASSTHROUGH_STDIO=1
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for tool in lut8_inputs compare_weights; do
  scripts/run_safe.sh "$(command -v crystal)" 300 8000 build --release --no-debug \
    "scripts/dory2_reference/$tool.cr" --link-flags "$LINK" -o "build/$tool"
done
scripts/run_safe.sh "$(command -v crystal)" 300 8000 build --release --no-debug \
  scripts/dory2_reference/lut8_matrices.cr -o build/lut8_matrices
scripts/run_safe.sh build/lut8_inputs 300 19000 "$DORY2_GGUF" build/captures 32 \
  train{1,2,3}.ids select{1,2}.ids audit{1,2}.ids
scripts/run_safe.sh "$(command -v python3)" 1200 12800 -B \
  scripts/dory2_reference/lut8_pack.py --reader "$PWD/build/lut8_matrices" \
  --bf16 "$DORY2_GGUF" --base "$DORY2_Q4_GGUF" --jobs 3 \
  --train build/captures/train*.ffn --select build/captures/select*.ffn \
  --audit build/captures/audit*.ffn --output build/lut8-run
export DORY2_LUT8_PATH="$PWD/build/lut8-run/weights.lut8"
scripts/run_safe.sh build/compare_weights 240 19000 "$DORY2_GGUF" test1.ids 64 \
  "$DORY2_Q4_GGUF" --lut8 "$DORY2_LUT8_PATH"
scripts/run_safe.sh build/dory2 180 12000 --model "$DORY2_Q4_GGUF" \
  --lut8 "$DORY2_LUT8_PATH" --queued --loops 2 --ctx 512 --ids-file test2.ids --tokens 24
```

`selection.json` records the complete decisions. No `weights.lut8` file
is published if no layer passes. Build the CLI from `examples/dory2.cr`
as in the [main guide](dory2.md). The comparison prints native models first, then the first model with
each requested bundle in order.

### Two-pass Dory2 4B pilot on Apple M2 Max

The BF16 digest was
`9cbc59e3100d768affe4372fb0cc5cbc2ed28c3e19529171aadd254f344ccd17`.
The control was the original Q4_K_M file above. The bundle digest was
`4d8a27148173eb7cb86999f8776177c3349b04a1ec1c30243fcd95991de26b47`.
The seven input texts covered English and Russian prose, algorithms,
code and arithmetic. A separate three-prompt set tested the complete model.

Training relative L2 fell on 33/33 visits, from a mean of 6.789% after
initialization to 6.493% after output fitting. Against native Q4_K_M
the resulting LUT8 won 58/132 prompt/visit comparisons on the four
selection and confirmation texts. Only layers 3, 6 and 8 passed selection.
Layer 8 failed confirmation. Layer 34 won 7/8 cases. On one prompt
its relative error rose 1.11% on the first pass and fell 1.70% on
the second. None of the ten reused matrices passed both splits.
The final bundle contains layers 3 and 6. Across their eight cases,
mean FFN relative L2 fell from 6.169% to 5.547%. The two substitutions
avoid 2,357,248 logical weight bytes per generated token and add
40,110,080 bytes of Metal payload. The file is 40,110,196 bytes.

To test transfer to the full graph, compare each checkpoint against the
same 64 BF16 greedy prefixes per prompt. The first three prompts were
reserved for this comparison. The last four repeat the earlier replay
and reproduce its control metrics exactly.

| Prompt | Native matches | With LUT8 | Native KL | With LUT8 KL |
| --- | ---: | ---: | ---: | ---: |
| Bakery scheduling | 62 | 62 | 0.025820 | 0.024611 |
| Crystal tree iterator in Russian | 57 | 57 | 0.050973 | 0.049640 |
| Museum reconstruction | 59 | 58 | 0.037076 | 0.036796 |
| Code | 62 | 62 | 0.021234 | 0.021089 |
| Story | 55 | 55 | 0.069603 | 0.069295 |
| Russian | 57 | 59 | 0.042322 | 0.041569 |
| Math | 62 | 62 | 0.018128 | 0.018714 |
| All prefixes | 414/448 | 415/448 | 0.037880 | 0.037388 |

Mean KL fell 1.30% across the seven prompts. On the three fresh prompts
it fell 2.48% while top-1 agreement fell from 178/192 to 177/192. Math KL
rose 3.23%. Neither average similarity nor per-FFN acceptance guarantees
equivalent free-running answers. Keep the feature experimental.

A diagnostic replay with each substitution alone retained 59/64
museum matches with layer 3 and 58/64 with layer 6. On math, layer 3
alone gave KL 0.018911 and layer 6 alone gave 0.018225. Both exceeded
the control's 0.018128. These post-selection diagnostics did not change
the bundle. A new selection rule needs new independent evaluation texts.

### LUT8 free generation without drafting

The queued L=2 experiment repeated the code and story protocol above
with 160 timed steps and three alternating windows per model and prompt.
The control reproduced the saved token IDs and final FP32 logits.
Each model reproduced its warmup exactly. The two models shared 47
predictions on code and seven on story before diverging.

No window in either series qualified at the 1370 MHz cutoff.
Of 12 measured windows, ten had valid active frequencies between
834.99 and 1057.26 MHz with GPU activity between 77.3% and 100%.
Two lacked usable clock measurements. Keep all 12 out of speed
comparisons. GPU activity was at most 10% before each launch, but sustained
background CPU work coincided with reduced clocks. The 90 tokens/s
target remains unverified. Rerun at qualifying clocks before drawing
a performance conclusion. No LUT8 prefill throughput was measured.

### LUT8 checks

```sh
scripts/run_safe.sh "$(command -v python3)" 150 3500 -B -m unittest discover \
  -s scripts/dory2_reference -p 'lut8*_test.py'
scripts/run_safe.sh "$(command -v crystal)" 240 7500 spec \
  spec/dory2_lut8_bundle_spec.cr spec/dory2_activation_quant_spec.cr \
  spec/dory2_weight_calibration_spec.cr spec/dory2_qbit_reconstruction_spec.cr \
  spec/dory2_inspector_spec.cr
DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 240 18000 spec \
  spec/dory2_lut8_metal_spec.cr spec/dory2_quant_metal_spec.cr --link-flags "$LINK"
```

The run passed 15 Python tests and 32 Crystal CPU examples. A test
bundle with layers 6 and 17 passed the combined 14 Metal examples.
The LUT8 Metal test also passed on the selected layers 3 and 6. It
compares every output channel to a CPU decoder on three sparse vectors,
checks a full tile and a one-row tail with FP32 tolerance, and requires
bitwise agreement with single-row execution for strict and verifier rows.

## Joint LUT8 up and native down fitting

The opt-in `--joint` experiment fits one pair for each physical FFN. Its
target is the same BF16 pre-residual output as above. All visits to a
shared matrix contribute to a single proposal. Only training rows enter
the optimizer. The selection and audit splits both affect publication.

1. Start with the existing LUT8 up fit and the original Q4_K or Q6_K down.
   Check the raw down bytes against Crystal's decoded matrix element by
   element before editing. Keep block scales, minima and row strides fixed.
2. Let `H = ReLU(X Uᵀ)²` and `R = H Dᵀ - Y`. Scale each visit's rows in
   H and R by the inverse BF16 output norm and the inverse square root
   of the visit count. Stack visits and solve in sample space. The update
   direction is `Rᵀ (H Hᵀ + λI)⁻¹ H + 0.05 (D - D_bf)`, where λ is
   one quarter of the mean Gram diagonal, floored at 1e-30.
3. Subtract the direction at scales 1, 0.5 and 2. Test rounded native
   codes with their actual FP32 reconstruction. Keep the lowest mean
   squared relative FFN error. Refit the LUT8 half-precision scale and
   minimum table for up to two steps with the new down codes. Keep the
   pair only if training improves on at least one visit and regresses on none.
4. Compare every prompt and visit separately against native weights. A
   deployable up-only alternative is a second mandatory control. Require
   no regression and a strict win on each split against each applicable
   control. Otherwise retain up-only when it qualifies, or keep native.

### Shared corrections

`--joint --pool` uses a fixed step of 2, the winner on all 23 training
searches in this pilot. Each down matrix learns eight shared directions
of length 16 from 4,096 sampled groups. Normalize BF16 and proposal
residuals by the native step. Fit signed directions with the mean square
of each hidden activation as its weight. Every group compares no edit,
the best two individual code changes, and two shortlisted directions
rounded onto the native grid. The group objective is a diagonal proxy.
The complete training output and both held-out gates still apply.

The directory contains a decision manifest and, when any layer qualifies,
a `DORYLUT2` bundle. Its 44-byte header binds the base GGUF SHA-256 and
entry count. Each entry uses three little-endian UInt32 fields for the
physical ID, native block size and number of edits. A SHA-256 over the
base digest, those fields, the LUT8 up payload and the edits covers both
matrices together. Each edit stores a UInt32 byte offset and a replacement
byte. Offsets must increase strictly and address only code bits. A zero
stride and zero count indicate an up-only entry. The loader still accepts
`DORYLUT1`.

Metal copies a patched down matrix into a separate shared buffer at load
time, before optional sparse repacking. The original mapping stays
read-only. The normal dense, sparse and prefill kernels see native bytes.
The dictionary introduces no additional lookup during inference. A patched
Q6_K matrix adds 30,965,760 resident bytes and a Q4_K matrix adds 21,233,664,
before optional repacks. This variant cannot reduce down bytes per token.

### Reproduction

Use the same reader build, captures and thread limits as above. Use a
fresh output directory for each run. Omit `--pool` for direct projection.

```sh
scripts/run_safe.sh "$(command -v python3)" 2400 12800 -B \
  scripts/dory2_reference/lut8_pack.py --reader "$PWD/build/lut8_matrices" \
  --bf16 "$DORY2_GGUF" --base "$DORY2_Q4_GGUF" --jobs 3 --joint --pool \
  --train build/captures/train*.ffn --select build/captures/select*.ffn \
  --audit build/captures/audit*.ffn --output build/lut8-pool
scripts/run_safe.sh build/compare_weights 340 19000 "$DORY2_GGUF" test4.ids 64 \
  "$DORY2_Q4_GGUF" --lut8 build/lut8-run/weights.lut8 --lut8 build/lut8-pool/weights.lut8
```

The comparison evaluates native Q4_K_M first and then each bundle in
argument order at the same BF16 greedy prefixes, loading one model at a time.

### Two-pass pilot on M2 Max

With the same checkpoint hashes and splits as the up-only experiment,
all 23 regenerated up seeds matched their prior digests and scores.
The two searches reused those seeds. The 17 Q6_K and six Q4_K down
matrices account for 33 visits and 132 held-out prompt/visit cases.
Means give each case equal weight. The table shows proposed pairs
before rejection, including every physical FFN.

| Candidate | Training relative L2 | Held-out relative L2 | Wins vs native | Wins vs up-only |
| --- | ---: | ---: | ---: | ---: |
| Native Q4_K_M | — | 7.1705% | — | — |
| LUT8 up on every FFN | 6.4929% | 7.2408% | 58/132 | — |
| Joint, direct | 3.9117% | 7.3838% | 33/132 | 14/132 |
| Joint, shared directions | 3.8906% | 7.3776% | 37/132 | 13/132 |

Both proposals improved all 33 training visits. For the pooled variant
the Q6_K cases won 32/104 against native, and Q4_K won 5/28. Only layers
3 and 6 beat native on both splits. Neither beat its accepted up-only
alternative on every case. Both output bundles were byte-identical,
containing the two up-only entries and **zero down edits**. Their SHA-256
was `e97a934b957dff2fa8769cf25e6305cb5872b839f9443caf7755c9124ca2ae86`.

The dictionary won 21,108 of 54,263,808 groups (0.039%). The full direct
and pooled searches also differ in the sparse projection rule. To isolate
the dictionary, disable only its directions on layers 3, 6, 34 and 36,
retaining the same step and two-code alternative. The dictionary improved
10 cases, tied eight and worsened six. Mean relative L2 moved from 7.3169%
to 7.3120%. All eight layer 36 cases tied.

### Whole-model check

Use 64 BF16 prefixes per prompt. The diagnostic bundle forces the rejected
direct pairs at 3 and 6 (890,325 down byte edits). It is excluded from
publication. The selected bundle reproduced the old up-only top-1 counts,
mean KL and RMS exactly on every prompt.

| Prompt | Native matches | Selected | Diagnostic | Native KL | Selected KL | Diagnostic KL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train schedule | 62 | 62 | 62 | 0.024365 | 0.024212 | 0.024036 |
| Crystal run lengths | 52 | 54 | 54 | 0.071905 | 0.066950 | 0.066605 |
| Coastal library | 56 | 57 | 57 | 0.030248 | 0.032059 | 0.032074 |
| Three fresh prompts | 170/192 | 173/192 | 173/192 | 0.042173 | 0.041073 | 0.040905 |
| Six prompts including museum, math and code | 353/384 | 355/384 | 355/384 | 0.033826 | 0.033303 | 0.033199 |

The lower average KL of the diagnostic pair coexists with worse KL on
the library and math prompts than native. The observed disagreements
preclude a claim of unchanged quality. Keep the feature opt-in.

### Free generation

On the M2 Max, run the two-pass queued session with no drafting. Exclude
the first token from prefill and time 160 greedy steps. After warmup,
alternate the two variants for three rounds per prompt. Require three
fresh idle readings at or below 10% before launch. Use the best window
per variant and prompt at an active GPU clock of at least 1370 MHz,
with at least 70% clock coverage and 70% activity. Seven of twelve
windows qualified in each series. GPU activity was 100% on the winners.

| Series | Prompt | Native t/s @ MHz | Candidate t/s @ MHz |
| --- | --- | ---: | ---: |
| Selected up only, layers 3 and 6 | Code | 87.092 @ 1382.31 | 87.588 @ 1391.63 |
| Selected up only, layers 3 and 6 | Story | 84.747 @ 1398.00 | 86.344 @ 1398.00 |
| Rejected direct pairs, layers 3 and 6 | Code | 86.169 @ 1383.69 | 86.283 @ 1397.49 |
| Rejected direct pairs, layers 3 and 6 | Story | 82.914 @ 1395.78 | 82.879 @ 1385.06 |

The native control reproduced the archived 161 IDs and final FP32 logits.
The selected and native sequences shared 47 initial tokens on code and
seven on story. These are best observed free runs on different continuations.
They do not establish a joint speedup or reach 90 t/s.

### Separate residual index experiment

Snapping the dictionary back to integer codes discards small corrections.
A separate probe kept the fractional part by adding a vector in native
scale units after decoding each group of 16 down weights. One matrix
shares seven length-16 FP16 vectors. Selector zero means identity,
1 through 7 add a vector, 8 through 14 subtract one, and 15 is reserved.
Two selectors share a byte at a fixed offset. A 3072 by 12288 matrix
needs 1,179,648 index bytes and a 224-byte table, about 0.25005 extra
bits per weight. This format is outside DORYLUT2.

Fit the signed dictionary on training data alone, using activation energy
and 32,768 sampled groups of BF16 minus native weights in step units.
Use weighted k-means++ initialization and eight rounds. Check complete
pre-residual FFN outputs against BF16 after decoding the packed bytes.
With LUT8 up on layers 3, 6, 34 and 36, activation-weighted squared error fell by
65–81% but output error improved on only 12 of 24 cases versus up-only.
No layer cleared all controls.

Refitting with native up across all 23 matrices won 84 of 132 cases
against native. Mean relative L2 fell from 7.17046% to 7.11896%.
Only layers 24, 29 and 51 beat the deployable controls on every selection
and audit case (20 of 20). Freeze their packed bytes and evaluate six
additional disjoint prompts, each with 32 rows of real BF16 activations.
The repeated layers use the same payload on both visits.

| Down layer | Wins on fresh prompt/visit cases | Native relative L2 | Corrected relative L2 |
| --- | ---: | ---: | ---: |
| 24 Q6_K | 12/12 | 6.67676% | 6.64322% |
| 29 Q6_K | 12/12 | 6.72837% | 6.69777% |
| 51 Q4_K | 6/6 | 10.09909% | 9.02378% |

The three payloads would add 3,539,616 bytes and be read on five visits.
These local measurements do not test propagation through the whole model.
Neither free-generation series above uses these residuals.

### Standalone layer 51 Metal check

Use six real hidden inputs, one from each fresh prompt, and six copies
of the same 21,233,664-byte Q4_K matrix to reduce cache reuse. Compare
all 18,432 output elements with CPU references accumulated in FP64
and stored in FP32. The largest per-vector relative L2 was below
2.28e-7 across the native, direct and precomputed paths. Each timed
window sums GPU times for 18,432 matrix-vector products in batches of
384. Alternate three rounds after warmup and apply the clock and activity
filters above.

Direct correction evaluates signed vector dot products inside the
projection. The second kernel computes a 768 by 16 FP32 table once per
input and looks up two entries per 32 weights. Its timing includes
the preparation dispatch and buffer barriers. Each series has its
own native control.

| Series | Native µs @ MHz | Corrected µs @ MHz | Activity, native / corrected |
| --- | ---: | ---: | ---: |
| Direct | 71.954 @ 1379.52 | 123.594 @ 1376.24 | 96.3% / 95.2% |
| Precomputed | 69.917 @ 1371.02 | 115.290 @ 1372.39 | 99.4% / 97.3% |

Precomputation still cost an extra 45.37 µs per dense projection in
this comparison. This does not measure end-to-end token latency, sparse
kernels, or the two Q6_K layers. Keep these selectors experimental.

### Joint fitting checks

The test commands in the preceding LUT8 section passed 34 Python tests
and 34 Crystal CPU examples. The 14 combined Metal examples used a forced
pair fixture at reused layers 34 (Q6_K down) and 36 (Q4_K down).
The LUT8 Metal example also passed on the actual selected bundle.
Rerun the selection and measurements after a checkpoint, kernel, split
or fitting change.

## Replacing Q6_K down with Q4_K and shared corrections

Keep Q6_K in the deployed checkpoint. Neither fit qualified a single
replacement on this two-pass 4B model. The experiment below uses the
same BF16 and Q4_K_M digests as the preceding pilot. There are 17 physical
Q6_K down matrices and 26 logical visits, including nine matrices used
twice. All up projections stay native. No LUT8 bundle or drafting is active.

### Fit and controls

The [offline experiment](../scripts/dory2_reference/lut8_replace.py)
converts each BF16 down matrix directly to plain Q4_K through a local
[GGML CPU binding](../scripts/dory2_reference/lut8_q4_source.py).
There is no importance matrix. The independent NumPy decoder agreed
with GGML on the full matrices. On the layer 51 Q4_K control the encoder
reproduced all 21,233,664 bytes of the original checkpoint.

The [residual codec](../scripts/dory2_reference/lut8_res4.py) uses the
seven signed FP16 vectors above. A physical matrix owns one dictionary
and one selector per 16 weights. The vectors are multiplied by the Q4_K
group step. Fit them against the BF16 residual using three training
prompts and the energy of the native squared-ReLU output on all visits.
The original fit weights each channel by its mean squared activation.
The second fit mixes this energy equally with its across-channel mean.
Both use the same sample and initialization seed per matrix. Identity is
always available. A nonzero selector must improve the group's weighted
error after FP16 table rounding and FP32 reconstruction.

A dense matrix needs 30,965,760 bytes in Q6_K, 21,233,664 in Q4_K, and
22,413,536 with the extra 1,179,872 bytes of selectors and table. This
would save 27.62% of these 17 payloads, or 138.65 MiB overall. The
diagnostic keeps the original GGUF resident alongside the candidates.
Peak memory and actual device traffic can differ from payload size.

Score full pre-residual FFN outputs against BF16 on 32 captured positions
per prompt and visit. The reference includes BF16 up. Each candidate
uses the same native up. Two prompts form the selection split and two
more form the audit split. On each split require zero regressions and
at least one strict improvement against each control, Q6_K and plain
Q4_K. The six test prompts never participate in selection. The second fit was a
follow-up after seeing the first results. Its 17 tables and selectors
matched the hashes from a separate train/select/audit-only run.

| Split | Prompt/visit cases | Native Q6_K | Plain Q4_K | Original pool | Half-damped pool |
| --- | ---: | ---: | ---: | ---: | ---: |
| Selection | 52 | 6.4066% | 9.4337% | 9.5835% | 8.8881% |
| Audit | 52 | 6.8410% | 9.7392% | 9.4867% | 9.0202% |
| Test | 156 | 6.5903% | 9.5867% | 9.5469% | 8.9416% |

Each cell is the arithmetic mean of per-case relative L2. On test the
original and half-damped pools beat plain Q4_K on 112 and 156 cases
respectively. Neither beat Q6_K on any of the 260 cases. Even the
closest test case for the half-damped pool had 21.60% higher relative
L2 than Q6_K. A reduction in local quantization error alone does not
establish quality parity.

### Metal diagnostic

The [standalone comparator](../scripts/dory2_reference/res4_compare.cr)
forces all 17 replacements, bypassing selection. Its
[trial loader and dispatch](../scripts/dory2_reference/res4_trial.cr)
exist only in this executable. Each `DORYQ4R1` file contains eight magic
bytes, the base checkpoint SHA-256, little-endian physical ID (four
bytes), SHA-256 of the base digest, ID and payload concatenated, then
Q4_K bytes followed by the residual blob. The loader checks exact length,
binding, digest, finite scales and table, and selector range. A one-bit
payload change was rejected. The production loader does not consume
these files. The comparator checks per-layer dispatch counts, including
all 26 down projections per token on both candidate paths.

The [Metal kernel](../scripts/dory2_reference/res4_trial.metal) projects
the seven shared vectors once per group of 16 input values into a
768 by 16 FP32 table, including zero and negative entries. Each lane reads
two selectors and two projected values per 32 weights. The layer 24
microbenchmark used six real hidden inputs alternating visits 24 and 48
and six copies of the weights. Across all three kernels, the maximum
per-vector relative L2 against FP64 products stored in FP32 was below
2.96e-7. Each timed window covered 18,432 dense products including the
preparation and barrier costs where applicable. All nine windows qualified.

| Layer 24, dense GEMV | Best µs | Active MHz | GPU busy |
| --- | ---: | ---: | ---: |
| Q6_K | 100.803 | 1383.80 | 98.0% |
| Q4_K | 67.992 | 1396.92 | 99.4% |
| Q4_K with original pool | 113.871 | 1395.69 | 97.7% |

The original pool cost 45.88 µs over Q4_K. The dense Q4_K advantage
over Q6_K was only 32.81 µs. In the complete graph, the native path
retains sparse and fused kernels. Both experimental paths use dense
row-wise projection and a separate residual for the substituted layers.
These timings describe this implementation. A prefill speed comparison
would require a batched replacement kernel.

### Whole-model results

Replay 64 identical BF16 greedy prefixes on each of six prompts covering
schedule reasoning, Crystal code, a coastal library, a museum, math and
code continuation. On the M2 Max, the standalone comparator reproduced
all 18 original per-prompt scores exactly. A second run with the smoothed
table reproduced both controls. The BF16 top-1 count and mean
`KL(BF16 || candidate)` measure agreement on these prefixes only.

| Two-pass graph | BF16 top-1 matches | Mean KL |
| --- | ---: | ---: |
| Native Q4_K_M | 353/384 | 0.033826 |
| Force plain Q4_K | 347/384 | 0.038867 |
| Force original pool | 347/384 | 0.040450 |
| Force half-damped pool | 344/384 | 0.039116 |

The lower local error of the half-damped fit did not transfer to more
top-1 matches. Both corrected models also had higher KL than plain Q4_K.

### Free generation with forced down replacements

Use a two-pass queued session at context 512. After one warmup, rotate
three modes over three rounds, reversing the order on story. Time 160
greedy steps after the first prediction. Verify the native 161 IDs and
final FP32 logits byte-for-byte against the archived controls and check
repeatability within each mode. Before each launch wait for three fresh
GPU idle readings at or below 10%. Take the fastest eligible run for
each mode and prompt at 1370 MHz or above with at least 70% clock coverage
and 70% activity. Times include the entire decode graph. Different
continuations limit the comparison. For instance, the original pool and
native control shared the first 47 tokens on code and seven on story.

| Pool fit | Prompt | Native t/s @ MHz | Plain Q4_K t/s @ MHz | With pool t/s @ MHz |
| --- | --- | ---: | ---: | ---: |
| Original | Code | 84.258 @ 1397.88 | 83.382 @ 1380.13 | 78.348 @ 1398.00 |
| Original | Story | 83.700 @ 1389.40 | 83.806 @ 1393.68 | 78.110 @ 1384.10 |
| Half-damped, repeat | Code | 85.781 @ 1390.16 | No qualifying run | 79.992 @ 1384.79 |
| Half-damped, repeat | Story | 86.029 @ 1395.52 | 88.509 @ 1395.41 | 79.520 @ 1383.97 |

Fourteen of eighteen original windows qualified. GPU activity on the
winning windows was 99.7–100%. All 18 windows in the first half-damped
series had insufficient clock data or frequencies below 1370 MHz. After
two short clock checks, the repeat allowed 6.5 seconds of rest between
launches instead of 4.5. Three of nine code and four of nine story
windows qualified. All repeat winners recorded 100% GPU activity.
The only qualifying plain Q4_K story run in the repeat was fastest,
but missed the quality gate. Neither pool reached 90 t/s.

At the original code control's 11.868 ms per token, reaching 90 t/s
through these 26 visits alone would require saving 29.12 µs per visit
on average. Even if all visits saved the dense layer 24 difference
of 32.81 µs, only 3.69 µs per visit would remain for corrections. This
is a budget calculation. Actual native visits include sparse and fused
projections and can have much less headroom.

### Reproduce the fit and BF16 comparison

Use the existing `lut8_inputs` and `lut8_matrices` builds and the seven
training, selection and audit captures described above. Set
`GGML_BASE_LIBRARY` to a compatible local llama.cpp libggml-base with
`ggml_quantize_chunk` and `dequantize_row_q4_K`. This library is needed
only for offline conversion and its two integration tests. No new
dependency is linked into Dory inference.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
scripts/run_safe.sh build/lut8_inputs 300 19000 "$DORY2_GGUF" build/held 32 \
  test{1,2,3,4,5,6}.ids
scripts/run_safe.sh "$(command -v crystal)" 300 8500 build --release \
  scripts/dory2_reference/res4_compare.cr --link-flags "$LINK" -o build/res4_compare
scripts/run_safe.sh "$(command -v python3)" 1400 12500 -B \
  scripts/dory2_reference/lut8_replace.py --reader "$PWD/build/lut8_matrices" \
  --library "$GGML_BASE_LIBRARY" --bf16 "$DORY2_GGUF" --base "$DORY2_Q4_GGUF" \
  --train build/captures/train*.ffn --select build/captures/select*.ffn \
  --audit build/captures/audit*.ffn --test build/held/test*.ffn \
  --jobs 3 --output build/res4-original
scripts/run_safe.sh build/res4_compare 420 19600 64 build/res4-original \
  test{4,5,6,3}.ids math.ids newcode.ids
scripts/run_safe.sh "$(command -v python3)" 150 3500 -B \
  -m unittest discover -s scripts/dory2_reference -p 'lut8*_test.py'
```

Repeat the fitter with `--half-damped` and a fresh output directory for
the second comparison. The fitter writes diagnostic files even when
`selection.json` reports an empty list. Rerun the selection, graph
comparison and timings after changing the model, captures, codec or
kernel. The local checks passed 45 Python tests with the GGML library
and 34 Crystal CPU examples using the joint fitting test list above.

## Adaptive Q5_K with sensitive Q6_K blocks

Keep the original Q6_K down projections on this two-pass model. The
[offline selector](../scripts/dory2_reference/lut8_q56_trial.py) chose
**0 of 17** physical matrices. Two fits produced identical reports. The
17 Q5_K streams matched a separate conversion from the BF16 checkpoint.
All 260 Q6_K scores matched the control in the Q4_K experiment above.

### Sensitivity and layout

For each of the 3,072 output rows, rank its 48 blocks of 256 weights
using only the three training prompts (96 captured rows per visit).
GGML converts the BF16 down weights directly to Q5_K. Retain the original
Q6_K bytes for sensitive blocks. Use the same assignment on every visit
of a physical matrix. The [ranking code](../scripts/dory2_reference/lut8_q56.py)
computes native and BF16 squared-ReLU features separately. For each
visit, let `R` be the native FFN output minus the BF16 reference for this
row. Let `d` be the change in the native output from swapping just one
block, `dw` the corresponding weight delta, and `E` the native squared
feature energy summed over samples and averaged over that block's channels.
Rank by the worst visit's score, smallest first.

```text
(2 dot(R,d) + 1.25 dot(d,d) + 0.05 E dot(dw,dw)) / max(dot(reference,reference), 1e-30)
```

The last term penalizes changes to individually silent channels within
an active block. A wholly silent block has zero penalty on that visit.
The score is a heuristic for swapping one block. Interactions between
swaps are measured by replaying the full FFN with the packed weights.
For each physical matrix, take the largest tested Q5_K count that never
regresses on a prompt/visit and improves at least once on each of the
selection and audit splits. Otherwise retain Q6_K. The six held-out
prompts play no role in ranking or the decision.

| Q5_K blocks per row | Bytes per matrix | Saved | Selection L2 | Audit L2 | Test L2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native Q6_K | 30,965,760 | 0% | 6.4066% | 6.8410% | 6.5903% |
| 4 | 30,695,424 | 0.87% | 6.4429% | 6.8511% | 6.6191% |
| 12 | 29,859,840 | 3.57% | 6.5674% | 6.9559% | 6.7397% |
| 24 | 28,606,464 | 7.62% | 6.7670% | 7.1469% | 6.9415% |
| 24 random | 28,606,464 | 7.62% | 6.7893% | 7.2016% | 6.9690% |
| 36 | 27,353,088 | 11.67% | 6.9473% | 7.3195% | 7.1182% |
| 48 | 26,099,712 | 15.71% | 7.1590% | 7.5483% | 7.3299% |

These are arithmetic means of pre-residual FFN relative L2 against BF16
on 52, 52 and 156 cases respectively. For 24 blocks the adaptive choice
beat the equal-size seeded random control on 135/156 test cases. It
beat Q6_K on none. Even the four-block variant beat Q6_K on just 7/156.
On the nine shared matrices, first-visit and second-visit means for
four blocks were 6.9581% and 6.3765%, versus 6.9360% and 6.3589% for
native Q6_K (54 cases per visit). These samples do not establish a
general language-quality difference.

### Forced Metal comparisons

Each `DORYQ561` file has an 80-byte header with magic, base GGUF SHA-256,
little-endian 32-bit physical layer and Q5_K count, then SHA-256 of
those last three fields and the payload. Store all Q5_K rows (176 bytes
per block), then all Q6_K rows (210 bytes), then 48 original column
indices per row, one byte each. Within both streams the indices increase.
The table includes index overhead even at 48 blocks and excludes the file
header. These sizes describe the payload alone. Both the original GGUF
and the trial buffers remain resident in the diagnostic.

The [loader](../scripts/dory2_reference/q56_trial.cr) checks the binding,
exact size, digest, finite scales and each permutation before dispatch.
A duplicate column with a recomputed digest was rejected. The
[Metal kernel](../scripts/dory2_reference/q56_trial.metal) maps a SIMD
group to an output row and eight lanes to each block. Both loops advance
by four blocks, with no per-lane format branch. Layer 24 ran on six real
inputs spanning both visits. Across the five budgets and the all-Q6_K
indexed control, the worst relative L2 against independently decoded CPU
dot products was 2.80e-7 (18,432 outputs per configuration).

The [comparator](../scripts/dory2_reference/q56_compare.cr) deliberately
forces one budget across all 17 matrices at a time. It verifies each
layer's dispatch count and 26 visits per input token. The selected
configuration is the unmodified base. The diagnostic uses a dense GEMV
per row and a separate residual, while the base retains sparse and fused
paths. No production loader, weights or dispatch changed. A 64-row
control reproduced the earlier Q4_K and residual-pool comparison exactly.

The same six 64-position BF16 greedy continuations as in the Q4_K trial
gave the following agreement on shared prefixes. Each row uses the
same prefixes, including when the candidate would generate another ID.

| Two-pass graph | BF16 top-1 matches | Mean KL from BF16 |
| --- | ---: | ---: |
| Native Q4_K_M | 353/384 | 0.033826 |
| Force 4 Q5_K blocks | 352/384 | 0.034068 |
| Force 12 | 349/384 | 0.034769 |
| Force 24 | 351/384 | 0.035151 |
| Force 36 | 350/384 | 0.036203 |
| Force 48 | 350/384 | 0.036847 |

For free generation, compare the native, 4, 24 and 48-block configurations
with a warmup and three rotated 160-step greedy runs per prompt. The same
queued two-pass setup, idle check and frequency rule as above apply.
Each mode reproduced its 161 IDs and final FP32 logits across repetitions.
The native mode also matched the archived control. On code, the 4, 24 and
48-block modes shared 2, 19 and 2 initial IDs with native. On story, all
three shared six. Of 24 timed windows, 12 had insufficient telemetry and
12 recorded 688.37–1069.75 MHz. None met the 1370 MHz cutoff, so there
is no speed comparison for this experiment.

### Reproduce the mixed experiment

Use the same captures, matrix reader, model variables and library as in
the previous experiment. GGML must also expose `dequantize_row_q5_K`.
The fitter keeps several dense matrix copies in memory per worker.
Reduce `--jobs` on smaller machines. The output directory must be new.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
scripts/run_safe.sh "$(command -v python3)" 1550 15000 -B \
  scripts/dory2_reference/lut8_q56_trial.py --reader "$PWD/build/lut8_matrices" \
  --library "$GGML_BASE_LIBRARY" --bf16 "$DORY2_GGUF" --base "$DORY2_Q4_GGUF" \
  --train build/captures/train*.ffn --select build/captures/select*.ffn \
  --audit build/captures/audit*.ffn --test build/held/test*.ffn \
  --jobs 3 --output build/q56
scripts/run_safe.sh "$(command -v crystal)" 300 8500 build --release \
  scripts/dory2_reference/q56_compare.cr --link-flags "$LINK" -o build/q56_compare
scripts/run_safe.sh build/q56_compare 420 19600 64 build/q56 \
  test{4,5,6,3}.ids math.ids newcode.ids
scripts/run_safe.sh "$(command -v python3)" 150 3500 -B \
  -m unittest discover -s scripts/dory2_reference -p 'lut8*_test.py'
```

The CPU suites passed 56 Python tests with GGML and 34 Crystal examples
using the joint fitting spec list above. Refit and repeat the full-graph
checks after changing the model, calibration inputs, ranking or layout.
Remeasure timings on any change of hardware or kernel.

## Group-adaptive Q4_K and Gaussian QBit P4

This opt-in experiment covers **FFN up** in the two-pass Dory2 4B
Q4_K_M model. All 23 physical up matrices have 12,288 rows of 3,072
weights. Ten are visited twice. The original quantized down projections,
including Q6_K, remain in the computation. The runtime and the source
GGUF are unchanged.

### Inline groups

The [codec](../scripts/dory2_reference/lut8_g32.py) keeps the original
144-byte stride for 256 weights (4.5 bits per weight including metadata).
The first 16 bytes retain the two FP16 scales and eight GGML six-bit
scale/minimum pairs. The remaining 128 bytes still pair even and odd
groups in the low and high nibbles. There is no separate group index.

* With the sign of `d` clear, decode every group as native Q4_K, including
  scale codes 0–7. The fitter rejects a signed source `d` and nonfinite
  headers. A zero `d` or **any** source scale code below eight disqualifies
  the entire block from conversion.
* With the sign set, clear it before using `d`. Groups with `sc >= 8`
  still use `d * sc * q - dmin * mn`. Every other group uses
  `d * (64 * sc + mn) * centroid[q]` with a multiplier of 1–511.
  The positive Float32 centroids match
  [Qwen QBit P4](../src/ml/models/qwen35/qbit/gaussian_codec.cr).
  Codes 8–15 are their sign-reflected reverse. This is conditioning by
  a fitted scale, without a mean or an outlier side stream.

The private `.g32` payload must never be interpreted by a stock GGUF
decoder. The [trial loader](../scripts/dory2_reference/g32_trial.cr)
checks the base digest, target layout, payload sizes and digests, tags,
untouched groups and block scales before publishing any replacement.
The comparator also verifies the BF16 checkpoint digest. Digest checks
bind the artifacts used here and do not certify a quality threshold.
A trial keeps the original GGUF resident alongside replacement buffers.
The 23 payloads total 488,374,272 bytes, exactly the original weight
size. There is no intrinsic reduction in weight traffic.

### Fitting on both visits

The [fitter](../scripts/dory2_reference/lut8_g32_trial.py) averages
squared input activations over three training prompts and all visits of
each physical matrix. Each channel's weight is 0.5 plus half its energy
divided by the mean channel energy. A Gaussian group starts at weighted
RMS and retains the lowest weighted squared error among that candidate
and four least-squares refits, rounding each multiplier before scoring.
Only a strict improvement over the original Q4_K group can switch its
format. The fitter decodes the bytes again, checks every retained group
and rescores every changed group before evaluating the FFN.

Selection and audit each use two separate prompts. Both splits require
no increase on any prompt or visit and a strict improvement somewhere
in the split. A case compares 32 captured BF16 inputs for a prompt at
one logical visit. The score is relative L2 against the complete BF16
FFN output before the residual, including squared ReLU and down. Six
additional prompts measure transfer without changing the selection.
These prompts have appeared in prior experiments, so this is an
exploratory comparison on correlated inputs.

Of 27,131,904 groups, 2,996,916 (11.05%) switched across all candidates,
touching 60.42% of blocks. Layers 1 and 36 failed selection. The other
21 matrices cover 30 visits and switch 2,747,283 of 24,772,608 groups.
An independent GGUF reader refitted shared layer 27 in 128-row slices
and reproduced its bytes. The native scores matched the previous
whole-block experiment on all 330 cases to within 2.8e-17.

| Six test prompts | Native mean L2 | Hybrid mean L2 | Better / worse / tied |
| --- | ---: | ---: | ---: |
| Selected matrices | 7.306708% | 7.099943% | 176 / 4 / 0 |
| Shared selected matrices, first visit | 6.935973% | 6.732128% | 54 / 0 / 0 |
| Shared selected matrices, second visit | 6.358872% | 6.161021% | 53 / 1 / 0 |
| Selected policy, all 33 visits | 7.257410% | 7.069443% | 176 / 4 / 18 |
| Force all 23 matrices | 7.257410% | 7.062692% | 189 / 9 / 0 |

The four selected regressions are one second visit of layer 15 and three
cases on layer 47. The largest increase was 0.08319 percentage points.
The local error criterion cannot guarantee unchanged model predictions.

### Metal checks

The [shader](../scripts/dory2_reference/g32_trial.metal) uses one SIMD
group per output row and fuses squared ReLU. Eight lanes handle a block
and four blocks share each iteration. If all four are native, a packed
Q4_K dot product avoids centroid lookup. Otherwise the shader checks
the block sign and per-group scale. The loader checks the number of rows
dispatched to each installed matrix, including both visits where shared.

Six real inputs from layer 3, crossed with native, mixed, all-Gaussian
and synthetic boundary payloads, yielded 294,912 outputs on M2 Max.
The worst relative L2 against FP64 CPU products of decoded weights was
3.87e-7. The boundary fixtures include FP16 subnormals, untagged small
scale codes, and Gaussian multipliers 1 and 511. Deliberately clearing
the tags while keeping the mixed bytes increased the maximum relative
L2 to 2.76, correctly failing the 2e-5 tolerance.

A corruption check flipped one native nibble in a tagged block of the
last layer (51) and updated its payload digest. The loader rejected the
changed group and exposed no partial replacement. The standalone queued
generator reproduced all 161 mixed IDs from the timing driver.

### Full-graph comparison

The [comparator](../scripts/dory2_reference/g32_compare.cr) feeds each
mode the same BF16 continuations for 64 positions per prompt. Top-1 is
the count of predictions agreeing with BF16. KL is the mean divergence
from the full BF16 distribution to the candidate in nats. The first six
prompts reproduce a previous control (four local test inputs, math and
code). The extra story and prose inputs are outside the 13 FFN captures.
The matrix selection was fixed before this comparison.

| Mode | Top-1 / 384 | KL, six prompts | Top-1 / 512 | KL, eight prompts |
| --- | ---: | ---: | ---: | ---: |
| Native Q4_K_M | 353 | 0.0338260 | 461 | 0.0388489 |
| Native weights, new kernel on 21 | 353 | 0.0338275 | 461 | 0.0388495 |
| Selected hybrid on 21 | 356 | 0.0317191 | 464 | 0.0372949 |
| Native weights, new kernel on 23 | 353 | 0.0338271 | 461 | 0.0388491 |
| Forced hybrid on 23 | 354 | 0.0320587 | 463 | 0.0375283 |

All six original native control lines matched the archived results.
Across eight prompts the selected hybrid improved top-1 on three, tied
on two and regressed on three. Test 4 lost two matches, test 3 and
story one each. On the two extra prompts it tied at 108/128 while KL
rose from 0.0539175 to 0.0540223. The mean improvement over all eight
does not establish lossless quality or transfer to new workloads.
Keep native inference as the default.

### How often the kernel takes the uniform path

The packed weights determine how often the uniform Q4_K path can run.
Counting each shared visit, only 30,803 of 1,105,920 four-block SIMD
iterations per token (2.79%) were entirely native. In 2,677,167 of
4,423,680 group decisions (60.52%), lanes required both formats. These
counts describe the packed layout. They do not measure GPU occupancy
or elapsed time.

### Free generation

The [greedy tool](../scripts/dory2_reference/g32_generate.cr) uses
the queued two-pass session without drafting. A separate timing driver
rotated native, selected mixed and a second trial kernel through one
warmup and three measured runs each. The alternative processed one
256-weight block per SIMD iteration to give every lane the same format
decision. It also passed the four device fixtures (worst relative L2
2.22e-7). Only the first kernel is included in the repository.

On code, all modes reproduced their own 161 IDs and final FP32 logits
across repetitions. Native also matched the archived control. The two
hybrid kernels generated identical IDs on this prompt. They shared the
first 60 IDs with native. Timing covers 160 new steps after prefill.

| Best qualifying code run | Tokens/s | Active MHz | Busy | Clock coverage |
| --- | ---: | ---: | ---: | ---: |
| Native Q4_K_M | 75.087 | 1383.24 | 88.9% | 97.0% |
| Selected hybrid | 69.625 | 1395.98 | 99.6% | 89.9% |
| Uniform alternative | No qualifying run | — | — | — |

Each timed run required three fresh idle readings at or below 10%
GPU utilization before launch. Only two of nine measured windows met
the active-frequency floor of 1370 MHz, at least 70% busy time and
valid clock coverage of at least 70%. Only the best qualifying run per
mode is shown. The story series
did not start because the GPU did not provide three fresh readings at
or below 10% in five minutes. A single qualifying pair under variable
host load cannot establish a stable speed ratio. The experiment did
not demonstrate 90 tokens/s.

### Reproduce the group experiment

Rebuild the matrix reader with the new `--up-layout` option. Use the
same BF16 captures, model variables and bridge flags as above. The
output directory must be new. No external GGML encoder is required
for fitting these groups. Lower `--jobs` to reduce peak host memory.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
scripts/run_safe.sh "$(command -v crystal)" 300 8500 build --release \
  scripts/dory2_reference/lut8_matrices.cr -o build/lut8_matrices
scripts/run_safe.sh "$(command -v python3)" 1200 14500 -B \
  scripts/dory2_reference/lut8_g32_trial.py --reader "$PWD/build/lut8_matrices" \
  --bf16 "$DORY2_GGUF" --base "$DORY2_Q4_GGUF" \
  --train build/captures/train*.ffn --select build/captures/select*.ffn \
  --audit build/captures/audit*.ffn --test build/held/test*.ffn \
  --jobs 3 --output build/g32
for tool in g32_compare g32_generate; do
  scripts/run_safe.sh "$(command -v crystal)" 300 8500 build --release \
    "scripts/dory2_reference/$tool.cr" --link-flags "$LINK" -o "build/$tool"
done
scripts/run_safe.sh build/g32_compare 540 19600 64 build/g32 \
  test{4,5,6,3}.ids math.ids newcode.ids story.ids prose.ids
scripts/run_safe.sh build/g32_generate 180 9300 build/g32 mixed newcode.ids 161
scripts/run_safe.sh "$(command -v crystal)" 200 7500 spec \
  scripts/dory2_reference/g32_header_spec.cr --link-flags "$LINK"
scripts/run_safe.sh "$(command -v python3)" 150 3500 -B \
  -m unittest discover -s scripts/dory2_reference -p 'lut8*_test.py'
```

The greedy tool accepts `base`, `linear`, `mixed`, `split`, `linear_all`,
`mixed_all` or `split_all`. The suffix forces all 23 matrices. The final
argument includes the first prediction from prefill. Both standalone
tools use 512 context positions and two loops.
Refit after any checkpoint, activation, format or selection change.
Repeat the CPU, device and graph checks after changing the codec,
shader or driver. Repeat timings on the target hardware.

## SIMD regrouping of G32 weights

The `split` diagnostic uses the same 21 selected FFN up matrices and
the same 30 visits across two loops as `mixed`. It changes their memory
layout and accumulation order. GGUF, the on-disk `.g32` files, group
selection, FFN down and GDP stay unchanged. The loader validates each
payload against its digest and the original GGUF before the
[Crystal packer](../scripts/dory2_reference/g32_split.cr) writes directly
into a replacement Metal buffer. It publishes the views only when all
23 matrices pass. The shader trusts these in-memory IDs and counts.

Each row stably partitions the 96 groups of 32 weights into Q4_K followed
by Gaussian P4. An original group ID identifies both the activation columns
and the scale pair. No runtime activation permutation is required.

| Byte range | Contents |
| --- | --- |
| 0–47 | Twelve original pairs of FP16 scales, including tag bits |
| 48–143 | Original group IDs in stream order |
| 144–335 | Little-endian 16-bit descriptors, scale in bits 0–5 and minimum in bits 6–11 |
| 336–1871 | Sixteen bytes per group, pairing codes j and j+16 in the low and high nibbles |

The high nibbles of descriptors 0 and 1 hold the low and high four bits
of the linear count. The [kernel](../scripts/dory2_reference/g32_split.metal)
assigns one output row per SIMD group and two lanes per group of weights.
All lanes run one codec at a time. Each tail clamps speculative reads to
a valid group and masks excess contributions. The same dispatch computes
squared ReLU. Of 35,389,440 groups per generated token on the selected
visits, 3,904,988 use P4. Rounding each stream to sixteen groups leaves
13.95% of slots unused. This is a layout count, independent of GPU occupancy.

The row grows from 1,728 to 1,872 bytes (4.5 to 4.875 bits per weight).
The selected replacement buffers grow by 37,158,912 bytes. Across 30
visits this adds 53,084,160 logical bytes per token. Actual DRAM traffic
depends on caching, repeated reads and the device.

A separate CPU-only size probe replaced 96 IDs with a 96-bit Gaussian
mask in original group order. Stable partitioning recovers the IDs.
Packing two 12-bit descriptors per three bytes and aligning the codes to
16 bytes yielded 1,744-byte rows. All 23 matrices round-tripped exactly.
This would reduce the extra logical bytes per token from 53,084,160 to
5,898,240. The split kernel below uses direct IDs. The follow-up
[compact trial](#compact-g32-masks-on-metal) measures index recovery on Metal.

An independent inverse reconstructed all 23 input matrices byte for byte.
All 23 Crystal output digests matched the independent packer. On M2 Max,
six real activations and four layer-3 fixtures produced 294,912 outputs.
Maximum relative L2 against FP64 products was 2.56e-7 or less. An
additional 73,728 outputs with shuffled groups covered all 97 counts.
Ignoring original IDs raised the mixed error to 7.02 and failed the
2e-5 threshold. The loader rejected a changed native nibble in layer 51
even after its digest was updated. No partial replacement was visible.

The same eight BF16 continuations reproduced all 16 native and mixed
control lines above. Both hybrids scored 464/512 with identical per-prompt
match counts. Mean KL was 0.03729490 for mixed and 0.03729508 for split,
versus 0.03884886 for native at 461/512. Both hybrids still lost top-1
matches against native on three prompts. A direct comparison on the same
prefixes found identical top-1 predictions between mixed and split at
all 512 positions. Mean KL from mixed to split was 2.02e-9 and logit
RMS difference was 8.62e-5. This is limited evidence on eight prompts.

### Kernel and generation timings

A layer-3 probe rotated six buffers and six single-token inputs in
120-dispatch batches. The first series qualified only one window. With
nine seconds between windows, 11 of 12 qualified. Best GPU time per
dispatch was 141.565 µs at 1387.68 MHz for mixed, 161.091 µs at
1395.24 MHz for eight groups per iteration and 198.355 µs at 1395.83 MHz
for the four-accumulator variant. Sixteen groups won at 132.426 µs and
1377.93 MHz. Only that split variant ships in this diagnostic.

The queued generator used two loops, no drafting and a 512-position
context. Each series rotated the three modes through one warmup and
three timed runs each. Timing spans 160 additional steps after prefill.
Before each timed run three fresh GPU utilization samples had to be at
most 10%. The table uses the best run per mode and prompt at or above
1370 MHz active-time-weighted frequency, 70% busy time and 70% clock
coverage. Results on this M2 Max are sensitive to host load.

| Code, final series | Tokens/s | Active MHz | Busy | Coverage |
| --- | ---: | ---: | ---: | ---: |
| Native Q4_K_M | 83.859 | 1379.80 | 99.7% | 93.1% |
| Original mixed | 69.795 | 1371.30 | 100.0% | 91.0% |
| Split, sixteen groups | 71.812 | 1375.59 | 100.0% | 93.7% |

Only one run per mode qualified on code. The 2.9% lead over mixed needs
replication. Native remained faster, and no qualifying run reached
90 tokens/s. In a separate series with the order reversed on story,
none of nine runs qualified. Each mode repeated its own IDs and final
FP32 logits, and native reproduced both archived controls. Split and
mixed generated identical sequences of 161 IDs on both prompts. Their
common prefix with native was 60 IDs on code and eight on story.
The standalone split generator also reproduced the code sequence.
Keep the native default.

### Reproduce the split checks

Use the model paths, bridge flags, rebuilt tools and fitted directory
from the group experiment above. The first two commands need no model.

```sh
scripts/run_safe.sh "$(command -v crystal)" 180 7500 spec \
  scripts/dory2_reference/g32_split_spec.cr
DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 180 7500 spec \
  scripts/dory2_reference/g32_split_metal_spec.cr --link-flags "$LINK"
scripts/run_safe.sh build/g32_compare 540 19600 --split 64 build/g32 \
  test{4,5,6,3}.ids math.ids newcode.ids story.ids prose.ids
scripts/run_safe.sh build/g32_generate 180 9300 build/g32 split newcode.ids 161
```

Use `mixed` to replay the original hybrid and `base` for native inference.
Repeat numerical checks after any packer, shader or graph change and
rerun timing on the target hardware.

## Compact G32 masks on Metal

The opt-in `compact` mode uses the same 21 selected matrices and 30
logical visits as `split`. The loader checks every original G32 payload
against the manifest and the Q4_K_M checkpoint before exposing any views.
It reuses one split row as scratch. The on-disk weights, group choices
and production inference path are unchanged.

| Offset | Bytes | Contents of one FFN up row |
| ---: | ---: | --- |
| 0 | 48 | Twelve original scale pairs including block tags |
| 48 | 12 | Bit i marks Gaussian group i in original order, low bit first |
| 60 | 4 | Linear count followed by three zero bytes |
| 64 | 144 | Two little-endian 12-bit descriptors per three bytes, in stream order |
| 208 | 1536 | Sixteen bytes per group, linear stream then Gaussian stream |

Rows shrink from 1,872 to 1,744 bytes, saving 31.5 MiB in replacement
buffers and 45 MiB of logical weight reads per generated token. The
original inline row takes 1,728 bytes. Compact still adds 5.625 MiB per
token over inline. These counts do not measure DRAM bandwidth.

Each lane handles the same bit position in three 32-bit words. For
original group `i`, let `r` count earlier Gaussian groups using population
counts. A linear group writes its ID to slot `i - r`. A Gaussian group
writes to `linear_count + r`. Both sequences increase strictly and their
ranges are disjoint. Each SIMD group has its own 96-entry table in
threadgroup memory. A single SIMD barrier publishes it before the dot
products. Lanes 0 through 11 supply the original half-scale pairs as
FP32 via SIMD shuffle. Two lanes handle each group, preserving the
accumulation order and the masked tails of the split kernel.

Of 368,640 rows per token, 358,463 have stream lengths that are not
multiples of 16. Each such row executes seven iterations instead of six,
with 16 unused group slots across the two tails. This leaves 13.95% of
slots unused overall. In 351,968 rows (95.48%) the linear count lies
between 80 and 95 inclusive, giving five full linear iterations followed
by at most one more iteration of each codec. These counts do not
establish a recoverable time fraction.

### Compact kernel measurements

The independent CPU inverse restored all 23 original matrices. The
Crystal packer matched all 23 compact digests and the four independent
fixtures. For six layer-3 activations and 12,288 outputs per activation,
all five compact shader variants kept relative L2 below 2.56e-7 against
FP64 across native, mixed, Gaussian and boundary-value fixtures.
Replacing the recovered IDs with stream positions raised the mixed error
to 7.02. A further shuffled sweep with all 97 counts gave 1.33e-7.
The model-free Metal spec also checks bitwise agreement with split on
both signs of a random input and guards against writes past the test rows.

The same M2 Max rotated six buffers and six single-token inputs in
120-dispatch batches as above. Each series used one warmup and three
timed windows per variant, with nine seconds of rest between windows.
These are the best GPU command times per dispatch with active frequency
at least 1370 MHz, at least 70% busy time and at least 70% clock
coverage. Five of twelve windows qualified in the first series and all
twelve in the second.

| Layer 3 variant | First series, µs at MHz | Second series, µs at MHz |
| --- | ---: | ---: |
| Split with explicit IDs | 133.280 at 1372.20 | 132.016 at 1384.22 |
| Select the requested bit in registers | 148.293 at 1370.63 | — |
| Parallel rank and scatter | 133.212 at 1380.26 | — |
| Scatter, two-byte descriptor reads and scale shuffles | 118.196 at 1393.13 | 118.765 at 1381.51 |
| Also shuffle the Gaussian codebook | — | 136.599 at 1397.39 |
| Also unroll two linear iterations | — | 137.242 at 1390.80 |

The chosen kernel reduced dispatch time by 11.3% and 10.0% relative
to split. The plain scatter was close to split. These measurements do
not isolate the individual effects of descriptor reads and scale reuse.

### Compact generation and quality

The queued graph used two loops with no drafting, a 512-position
context and 160 timed steps after the first prediction from prefill.
Each mode had one warmup and three timed runs per series. The order
rotated and was reversed on story and the second code series. Each
timed run required three fresh GPU utilization readings at or below
10% after 12 seconds of rest on code and story, 14 seconds on the
reversed code series and 21 seconds on the last code series.
The same clock, coverage and busy thresholds apply as above. Entries
are the best qualifying tokens/s at active MHz. A dash means no run
qualified for that mode in that series.

| Series | Native Q4_K_M | Split | Compact | Qualified |
| --- | ---: | ---: | ---: | ---: |
| Code | 81.972 at 1378.86 | — | 71.447 at 1389.13 | 5/9 |
| Story | 66.660 at 1375.40 | — | 63.296 at 1374.85 | 2/9 |
| Code, reversed | — | — | — | 0/9 |
| Code, longer rest | — | 72.439 at 1393.14 | — | 1/9 |

On code the first series' winning compact run was 98.7% busy with
92.7% coverage. The native winner was 99.4% busy with 90.9% coverage.
The only qualifying split run came in the last series at 100% busy
with 94.4% coverage. No series had eligible runs for both split and
compact. The isolated kernel improvement therefore has no matched
end-to-end confirmation. Native was faster where both it and compact
qualified. No qualifying run reached 90 tokens/s. Keep native Q4_K_M
as the default.

The two layouts generated identical sequences of 161 IDs on both
prompts and matched the final FP32 logit bytes. All modes repeated
their own IDs and final logits. Native matched its archived controls.
Compact and native shared the first 60 IDs on code and eight on story.
The standalone compact generator reproduced the code sequence.

On eight BF16 continuations of 64 positions each, compact and split
matched on the predicted ID and the SHA-256 digest of every complete
FP32 logit row (67,108,864 logits). Both retained 464/512 BF16
top-1 predictions with mean KL 0.03729508. Native retained 461/512
with mean KL 0.03884886. Compact still lost two matches on test4 and
one each on test3 and story relative to native. Exact preservation
applies to this repack of split on the tested inputs. These scores do
not establish general equivalence to BF16.

The pair check rejected a deliberately unequal comparison of inline
and split logits at the first position. A modified native nibble in
layer 51 failed validation even with an updated manifest digest.
The loader exposed no partial trial views.

### Reproduce the compact checks

Rebuild the diagnostic tools using the model and bridge settings in the
group-adaptive trial above. The first two commands do not need weights.
The Metal spec requires Apple Silicon. The comparison stops if a predicted
ID or the SHA-256 digest of any FP32 logit row differs between the two
layouts. Use `compact_all` with the generator to try all 23 matrices.

```sh
scripts/run_safe.sh "$(command -v crystal)" 180 7500 spec \
  scripts/dory2_reference/g32_split_spec.cr scripts/dory2_reference/g32_compact_spec.cr
DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 180 7500 spec \
  scripts/dory2_reference/g32_split_metal_spec.cr --link-flags "$LINK"
scripts/run_safe.sh build/g32_compare 540 19600 --compact 64 build/g32 \
  test{4,5,6,3}.ids math.ids newcode.ids story.ids prose.ids
scripts/run_safe.sh build/g32_generate 180 9300 build/g32 compact newcode.ids 161
```

Recheck after changing the checkpoint, fitted selection, graph, shader,
compiler, device or timing instrumentation.

## Five full linear iterations on Metal

The opt-in `five` kernel uses the same 1,744-byte compact rows and the
same 21 selected FFN up matrices as `compact`. It handles the 351,968
rows per token with 80 through 95 linear groups in a dedicated path.
All other counts, including 96, run the original compact loop. The trial
does not change the quantizer, scales, fitted group choices or file format.

A 32-lane SIMD group handles 16 groups per iteration, with each lane
computing half a dot product. Five complete iterations cover groups
0 through 79. Let `r = linear_count - 80`. Both codec helpers evaluate
the same physical slot `80 + lane / 2` in the last 16 groups. Only the
first `r` slots contribute the linear result. A shuffle from lane
`(lane + 2*r) & 31` brings the Gaussian partial to its original lane
without moving its payload or descriptor. Only slots below `16 - r`
consume that result, so wraparound lanes never contribute. The even
offset preserves the half of the dot product. For `r = 0` there is
no linear tail addition. For `r = 15` only the first two lanes receive
a Gaussian partial. This preserves the order of FP32 additions before
the SIMD reduction. Both decoders execute in the tail, so counting
slots alone cannot predict the time saved.

### Five-iteration kernel measurements

On M2 Max the layer-3 test rotated six weight buffers and six captured
single-token inputs. Each variant had a warmup and three measured
windows of at least 1.05 seconds, in batches of 120 dispatches. Order
rotated and the second series reversed the rotation. Each window followed
6.5 seconds of rest and three fresh GPU load readings at or below 10%.
All 30 windows met the 1370 MHz active clock, 70% busy and 70% coverage
thresholds. Entries are the best GPU command time per dispatch in each
series. A dash denotes a variant absent from that series.

| Layer 3 variant | First series, µs at MHz | Second series, µs at MHz |
| --- | ---: | ---: |
| Compact control | 117.495 at 1395.03 | 117.517 at 1394.25 |
| Five unrolled iterations, separate tails | 133.324 at 1398.00 | — |
| Load one iteration ahead | 118.103 at 1396.20 | — |
| Shuffle the Gaussian payload and metadata | 130.250 at 1398.00 | — |
| Five loop iterations, separate tails | — | 125.980 at 1398.00 |
| Choose a decoder per slot, shuffle the result | — | 111.215 at 1394.88 |
| Common loop for all counts, specialize the tail | — | 114.317 at 1394.68 |
| Five loop iterations, shuffle the result (`five`) | 111.069 at 1394.77 | 111.080 at 1393.94 |

The chosen variant reduced dispatch time by 5.47% and 5.48% from
compact. Both winning pairs ran at 100% GPU busy. The second series
put the per-slot branch within 0.14 µs of the chosen variant. It would
duplicate the two dot products in source, with no observed speed benefit.

All seven alternatives matched the compact FP32 bytes across the
native, fitted mixed, all-Gaussian and boundary-value fixtures and a
separate shuffled sweep over all 97 linear counts. The worst relative
L2 against the FP64 references was below 2.56e-7. Removing the last
Gaussian term at count 95 triggered the bitwise check. The repository
Metal spec also compares split, compact and five at both input signs
and checks the unwritten output region.

A separate instrumented build wrote the 32 lane sums before the SIMD
reduction and activation. All 2,359,296 partials per fixture matched
bit for bit, including in the sweep over all counts. Shifting the
Gaussian source by one extra lane caused a mismatch, confirming that
the test detects misaligned lane pairs.

### Five-iteration generation and quality

For each prompt, the same queued two-pass graph ran one warmup and
three timed trials per mode. The context capacity was 512 positions.
Prefill supplied the first prediction, followed by 160 timed greedy
steps without drafting. The order rotated and was reversed on story.
Before each measured run, the GPU rested for 10 seconds on code and
13 seconds on story, followed by the same three idle readings. The
clock, coverage and busy thresholds above apply. Entries show the best
qualifying tokens/s at active MHz for each prompt.

| Series | Native Q4_K_M | Compact | Five | Qualified |
| --- | ---: | ---: | ---: | ---: |
| Code | 85.687 at 1395.40 | 74.881 at 1398.00 | 75.795 at 1398.00 | 8/9 |
| Story | 85.587 at 1397.93 | 73.675 at 1396.59 | 75.014 at 1389.48 | 4/9 |

On code all three winners were 100% busy with at least 92.8% clock
coverage. Five saved 0.161 ms per token against compact, a throughput
gain of 1.22%. Reaching 90 tokens/s would require saving another
2.082 ms per token on this run. On story the increase over compact
was 1.82%. Only one run per hybrid qualified there. All three story
winners were 100% busy with at least 88.0% coverage. Native remained
faster on both prompts and stays the default. The small gains over
compact describe these best runs. More trials are needed to estimate
their variability.

Both hybrids reproduced the same 161 IDs on each prompt and the same
final FP32 logit bytes across repeats. Native reproduced its archived
controls and shared a prefix of 60 IDs on code and eight on story
with the hybrids. Native and the hybrids follow different token paths.

For the eight 64-position BF16 continuations, compact and five matched
on all 512 predicted IDs and all 512 SHA-256 digests of complete FP32
logit rows (67,108,864 logits). Both retained 464/512 BF16 top-1
predictions with mean KL 0.03729508. Native retained 461/512 with
mean KL 0.03884886 and led on test4, test3 and story. The exact match
is between the two compact kernels on these inputs. The comparison
does not establish equivalence to BF16.

A separate replay evaluated every free-generation step with both kernels.
It checked all 322 IDs against the archived continuations and compared
all 322 FP32 logit rows byte for byte. The standalone generator reproduced
the 161 code IDs. With all 23 matrices enabled, the two kernels also
matched on 32 greedy predictions for prose.

### Reproduce the five-iteration checks

Rebuild the two diagnostic tools as in the group-adaptive trial. The
Metal spec above exercises `five` as well. To compare the two kernels
with the same selected matrices and fail on any difference in the
predicted ID or full FP32 logit row digest, run

```sh
scripts/run_safe.sh build/g32_compare 540 19600 --five 64 build/g32 \
  test{4,5,6,3}.ids math.ids newcode.ids story.ids prose.ids
scripts/run_safe.sh build/g32_generate 180 9300 build/g32 five newcode.ids 161
```

Use `five_all` to exercise all 23 FFN up matrices. Remeasure after
changes to the model, selection, graph, compiler, shader, device or
clock instrumentation.

## Paired Gaussian P4 centroids on Metal

The opt-in [table decoder](../scripts/dory2_reference/g32_table.metal)
uses each packed byte as an index into a 16 by 16 constant array.
The low nibble selects the first FP32 centroid and the high nibble
selects the second. Each lane makes eight paired lookups and assembles
the four vectors in the original dot-product order. The table occupies
2 KiB per compiled variant. No extra bytes are stored in a weight row.
The fitted groups, compact masks, 1,744-byte stride, two-pass selection
and native Q4_K path stay unchanged.

The [shared Metal sources](../scripts/dory2_reference/g32_sources.cr)
select this decoder at compile time in both the five-iteration path and
the general loop. Both paths keep the same scales, lane assignments,
shuffle and FP32 reduction. The table and five pipelines have distinct
entry points. Only the standalone tools register the new mode.

### Decoder comparison

Two layer-3 series used the six rotating weight buffers and activations
described above. The rest interval was 5.2 seconds before three GPU idle
readings at or below 10%. Each mode had one warmup and three measured
windows. The second series reversed the rotation. The same 1370 MHz,
70% busy and 70% clock coverage thresholds admitted 15/15 and 14/15
windows. The missing window had no usable clock reading. Entries are
the best qualifying GPU times per dispatch, in microseconds at MHz.

| Decoder or tail variant | First series | Second series |
| --- | ---: | ---: |
| Five, positive centroids and sign reflection | 111.328 at 1387.13 | 111.831 at 1387.38 |
| Sixteen signed FP32 centroids | 104.112 at 1394.59 | 104.026 at 1386.15 |
| Paired centroids, shared Five tail | 103.244 at 1392.19 | 103.726 at 1383.66 |
| Packed reflection and Boolean polynomial | 133.408 at 1388.30 | — |
| Byte planes and integer shifts | 136.454 at 1397.28 | — |
| Paired centroids, branch per tail slot | — | 103.286 at 1377.29 |
| Paired centroids, select vectors before the dot | — | 103.928 at 1383.66 |

The paired decoder with the existing tail reduced dispatch time by
7.26% and 7.25% against Five. The per-slot branch led by 0.44 µs in
one series. That small difference did not justify maintaining a second
implementation of the tail. Neither integer reconstruction beat Five.

A separate series recompiled the exact Crystal-embedded sources as
two libraries and used 6.5 seconds of rest. None of those six windows
reached 1370 MHz. The dispatch percentages above apply to the probes.
They do not measure an end-to-end speedup.

Across 30 FFN up visits per token, the selected matrices contain 88.97%
linear groups and 11.03% Gaussian groups. Saving roughly 8 µs on every
visit would save about 0.24 ms per token if layer 3 were representative.
This projection leaves the linear-group arithmetic and index recovery
as separate targets for measurement.

### Exactness checks

The signed-table, pair and two integer probes each matched the scalar
FP32 oracle on 468,992 packed inputs. The test covered every byte in
each of eight positions against five backgrounds, plus all adjacent
byte pairs, including the boundary between the two words. A deliberate
one-bit error in centroid 15 failed both this test and the check before
the SIMD reduction. It changed 25,566 lane sums on the mixed count sweep.

The two actual shader sources exported from Crystal were also compiled
as separate Metal libraries. Table matched all 7,503,872 centroid bit
patterns. Its FFN up output matched Five byte for byte on the native,
fitted mixed, all-Gaussian and edge fixtures and the shuffled 97-count
sweep. Worst relative L2 against the FP64 reference was below 2.56e-7.
An instrumented version wrote all 2,359,296 lane sums per fixture before
reduction and ReLU squared. Every sum matched Five, including on negative
values that the activation would hide.

### Full generation with paired centroids

The same queued two-pass graph used capacity 512, no drafting, one
prefill prediction and 160 measured greedy steps. Each mode ran once
for warmup and three times for measurement in rotating order. The
story series reversed the order. The GPU rested for 10 seconds per run
on code, 13 on story and 15 on the code repeat, followed by three new
idle readings at or below 10%. The clock, utilization and coverage
filters above also apply here.

The initial code series had three qualifying windows out of nine,
all from the controls. No story trial qualified. Other CPU work was
active on the host. The GPU often reached high utilization below
1370 MHz. These series give no matched generation speed comparison.

The code repeat admitted none of nine windows. The three 160-step
series therefore provide no qualifying Table speed. A separate test
used the same code prompt, 80 timed steps and 14 seconds of rest,
with the order reversed and only Five and Table enabled. Both modes
reproduced the same 81-ID prefix and final FP32 logits.

| Short code series | Best tokens/s | Active MHz | GPU busy | Coverage | Qualified |
| --- | ---: | ---: | ---: | ---: | ---: |
| Five | 73.265 | 1396.80 | 99.6% | 85.7% | 2/3 |
| Table | 60.930 | 1370.36 | 82.4% | 87.1% | 1/3 |

Table was 16.84% slower in this comparison. The single qualifying Table
run and the difference in GPU busy time limit attribution to the kernel.
The layer-3 gain has not translated into a demonstrated throughput gain.
Repeat on a quieter host before considering a default change.

Five and Table reproduced every archived Five ID and matched the final
FP32 logit row in each run. A separate one-step replay checked the
complete logit rows byte for byte at all 322 positions on code and story.
Native shared the first 60 IDs on code and eight on story before diverging.
A standalone Table run reproduced the 161 code IDs. With all 23 matrices
enabled, both kernels matched on 32 prose predictions.

On eight BF16 continuations of 64 positions each, Five and Table produced
identical predictions and SHA-256 digests of all 512 FP32 logit rows
(67,108,864 logits). Both retained 464/512 BF16 top-1 predictions with
mean KL 0.03729508. Native retained 461/512 with mean KL 0.03884886.
It led on test4, test3 and story. Bitwise agreement here is with Five
on these inputs. Equivalence to BF16 and the 90 tokens/s target remain
unproven. Native Q4_K_M stays the default.

### Reproduce the paired decoder checks

Rebuild the diagnostic tools and run the G32 Metal spec as above.
The spec checks every byte value in each input position and exercises
all layouts at all 97 stream boundaries. To compare Five and Table
on the selected matrices, run

```sh
scripts/run_safe.sh build/g32_compare 540 19600 --table 64 build/g32 \
  test{4,5,6,3}.ids math.ids newcode.ids story.ids prose.ids
scripts/run_safe.sh build/g32_generate 180 9300 build/g32 table newcode.ids 161
```

Use `table_all` to exercise all 23 matrices. Remeasure after changing
the model, selection, graph, kernel, compiler, hardware or clock observer.

## Linear Q4_K unpacking with 16-bit integers

Across the 30 selected FFN up visits per token, 88.9657% of the
32-weight groups use linear Q4_K. The opt-in `u16` kernel changes
how those codes reach the FP32 dot products. It keeps the paired
Gaussian decoder, 1,744-byte compact row, 21 selected matrices,
two-pass schedule and accumulation order from Table. The new mode
uses the same buffers and one dispatch per projection.

[The decoder](../scripts/dory2_reference/g32_u16.metal) extracts the
even and odd bytes of a 32-bit word into four unsigned 16-bit lanes
in order 0, 2, 1, 3. The low mask gives codes 0 through 15. The high
mask gives multiples of 16 through 240. All of these integers convert
exactly to FP32. Swizzling the middle lanes restores input order and
multiplication by 1/16 recovers the high codes exactly. This operation
precedes the dot products, so it never rescales an activation or a
partial sum. The U16 name refers to intermediate integers. Weights
remain packed at four bits per code.

### Isolated linear decode

The layer-3 probe rotated six weight buffers and six captured inputs.
Each mode had one warmup and three timed windows, each lasting at
least 1.05 seconds in batches of 120 projections. These are the best
GPU command times per projection with at least 1370 MHz active GPU
frequency, 70% busy time and 70% clock coverage. Each trial followed
a rest and three fresh GPU utilization readings at or below 10%.
In the first series all 21 windows qualified with 3.8 seconds of rest.

| First probe | µs | MHz | GPU busy |
| --- | ---: | ---: | ---: |
| Table control | 101.913 | 1385.50 | 97.3% |
| U16 unpack | 95.995 | 1384.47 | 99.8% |
| Reuse 192 input sums per token | 97.602 | 1386.55 | 98.6% |
| Scatter descriptors with group IDs | 100.119 | 1386.74 | 99.4% |
| Construct FP32 bits with an integer bias | 100.554 | 1384.68 | 98.2% |
| Vector shifts in 32-bit lanes | 104.289 | 1386.18 | 98.5% |
| Select group IDs in SIMD registers | 126.650 | 1389.94 | 99.1% |

U16 reduced time by 5.81% against Table in this series. The sums
probe included a separate GPU dispatch to compute two sums for each
of the 96 possible source groups. It reuses them for rows with 80–95
linear groups. Other rows keep the general loop. A second series
combined U16 with the prepass, descriptor scatter, precomputed scale
and bias, and an alternative that kept all nibble shifts until FP32
conversion. None of its 27 windows reached 1370 MHz. The machine was
also running CPU-intensive jobs. No speeds from that series enter the
comparisons.

A separate test compiled the exact Crystal-embedded Table and U16
sources as separate libraries. It also tested the U16 probe with the
sums prepass. This time 2/9 windows qualified with 9.5 seconds of rest.
U16 took 96.794 µs at 1376.73 MHz (90.8% busy, 78.5% coverage) against
103.453 µs at 1373.80 MHz for Table (98.1% busy, 79.0% coverage).
That is a 6.44% time reduction with only one eligible window per mode.
The combined probe had no eligible result. Only the single-dispatch
decoder is included in the standalone tools.

If the other selected visits saved the same time as layer 3, the
first and last comparisons would imply savings of 0.178 and 0.200 ms
per token, respectively. This estimate assumes linear scaling across
30 visits. It does not account for the rest of the graph.

### Free generation with U16

The queued two-pass tests disabled drafting and used capacity 512.
Each run timed 160 decode steps after the first prediction from
prefill. One warmup and three measured trials per mode rotated the
order on code and reversed the rotation on story. Rest intervals were
12.5 and 13.5 seconds, respectively. Each mode reproduced its archived
IDs and matched its final FP32 logits across repeats. Table and U16 also matched
each other. Native followed a different trajectory after the first
60 predictions on code and the first eight on story.

None of the 18 runs across the two prompts met the clock cutoff.
These initial series have no eligible speed comparison.

A separate code series timed 56 steps with the rotation reversed
and 15.5 seconds of rest. This length was chosen after the long run
so all three modes could be checked against the same 57-ID prefix.
All three reproduced that prefix. Seven of nine runs qualified.
The winning windows each had 100% GPU busy time.

| 56-step code series | Best tokens/s | MHz | Clock coverage | Eligible |
| --- | ---: | ---: | ---: | ---: |
| Native Q4_K_M | 82.406 | 1382.69 | 76.8% | 2/3 |
| Table | 75.716 | 1397.55 | 84.7% | 2/3 |
| U16 | 76.318 | 1389.41 | 71.1% | 3/3 |

In this short series U16 saved 0.104 ms per step over Table and
increased throughput by 0.795%. It trailed native by 7.39% and would
need to remove 1.992 ms per step to reach 90 tokens/s. The difference
between the hybrid modes is small relative to the limited sample size.

A repeat on 160 code steps with the same 15.5-second rests and
reversed rotation admitted two native runs and no hybrid runs. The
best native result was 85.369 tokens/s at 1396.72 MHz, 100% GPU busy
and 89.1% clock coverage. No comparison between the two hybrid modes
or against native is available at 160 steps. Native Q4_K_M remains
the default.

### U16 numerical checks

The Metal spec checks every packed byte value in all eight positions
against scalar Gaussian and linear values. It also compares five layouts
on all 97 possible stream boundaries with both signs of a test input
and checks the output guard. Separate instruments compare individual
FP32 lane sums before SIMD reduction and the squared ReLU. A one-bit
change in token 0, row 95, lane 17 triggered exactly one mismatch.
Each tested decoder matched Table on all 2,359,296 partials per fixture,
over four fixture types and a second set with a shuffled sweep of stream
boundaries. The worst relative L2 against reference products after
activation was below 2.56e-7.

For eight 64-position BF16 continuations, Table and U16 matched every
top-1 prediction and every FP32 row digest across 67,108,864 logits.
Both retained 464/512 BF16 predictions with mean KL 0.03729508. Native
Q4_K_M retained 461/512 with mean KL 0.03884886 and led on test4, test3
and story. This checks equivalence to Table on these inputs. Differences
from BF16 remain.

On code and story, stepwise replay reproduced the two archived sequences
and matched all bytes of 322 FP32 rows between Table and U16. Standalone
U16 also matched the 161 archived code IDs. With all 23 matrices enabled,
both variants produced the same 32 predictions on prose.

### Reproduce U16

Rebuild the G32 diagnostic tools and run the Metal spec as above.
Use the same local selection and prompt IDs for both layouts.

```sh
scripts/run_safe.sh build/g32_compare 540 19600 --u16 64 build/g32 \
  test{4,5,6,3}.ids math.ids newcode.ids story.ids prose.ids
scripts/run_safe.sh build/g32_generate 180 9300 build/g32 u16 newcode.ids 161
```

Use `u16_all` for all 23 matrices. The production runtime does not
import these diagnostic hooks. Repeat the measurements after changing
the model, selection, kernel, compiler, graph, hardware, concurrent
workload or clock observer.

## Paired scales and a single decoder per tail slot

The diagnostic `paired` mode specializes U16 on the 351,968 of 368,640
rows (95.48%) with 80–95 linear groups. This counts 30 FFN up visits
to 21 selected matrices across both passes. The existing U16 kernel
already handles five full linear waves in this range. Its last wave
evaluates both decoders before selecting and moving the results.

The new path converts the two normal scales in a header together via
`half2` after clearing the low half's tag. It preserves the sign of the
second half. Either zero or a subnormal in the pair selects the integer
decoder. A digest-checked scan found 114 subnormal values in 86 of
4,223,616 scale pairs on 26 of these rows, counting visits. For linear
counts 0–79 and 96, both header conversion and the inner loop keep the
previous general path.

In the last wave, each pair of lanes reads one physical group and uses
its position relative to the linear boundary to choose the decoder.
The scale shuffles execute before the branch. A final shuffle moves the
Gaussian contributions to their original accumulating lanes. The dot
products, accumulation order, 1,744-byte rows and 64-thread dispatch
stay unchanged. No new weights or scratch buffers are needed.

### Isolated FFN up measurements

On M2 Max, each trial rotated six copies of the layer 3 matrix and six
inputs. Timing used Metal GPU command durations in batches of 120
projections for at least 1.05 seconds per window. After warmup, three
trials per mode rotated order. Each timed window followed three fresh
GPU readings at or below 10%. The clock filter required at least
1370 MHz active-time-weighted frequency, 70% GPU busy and 70% coverage.
All 90 projection windows across four series qualified. The table
compares the best eligible times within each series.

| Series | U16 µs (MHz) | Candidate | µs (MHz) | GPU time saved |
| --- | ---: | --- | ---: | ---: |
| Loop scheduling | 95.643 (1387.58) | Six waves in one loop | 101.043 (1394.61) | −5.65% |
| Scale and tail | 95.730 (1390.05) | Paired scales only | 93.823 (1385.08) | 1.99% |
| Combinations | 96.094 (1386.22) | Paired scales and a branched tail | 93.092 (1387.18) | 3.12% |
| Crystal sources | 95.295 (1393.64) | `paired` with a shared dot | 91.727 (1395.47) | 3.74% |

Unrolling the five full waves added 20.31% to U16 time in the first
series. In the combinations series the two-bank lookup table with
paired scales took 93.302 µs at 1384.68 MHz. The separate input-sum
pass with paired scales took 93.793 µs at 1384.63 MHz, including its
dispatch. Neither justified extra storage or dispatches. The final
comparison used separate libraries exported from Crystal. Both best
runs had 100% GPU busy and clock coverage of 88.7% and 78.5% for U16
and paired respectively.

### Two-pass generation and numerical checks

The queued graph used two passes, capacity 512 and no drafting. For
each prompt, warmup preceded three rotating trials per mode with
160 timed decode steps following the prefill prediction. Story reversed
the order. All 18 trials met the same clock and load criteria as the
projection test. All six best runs recorded 1398 MHz and 100% GPU busy.

| Prompt | Native Q4_K_M tokens/s | U16 tokens/s | Paired tokens/s | Paired vs U16 | Saved per step |
| --- | ---: | ---: | ---: | ---: | ---: |
| Code | 86.659 | 80.089 | 80.588 | +0.62% | 0.077 ms |
| Story | 86.933 | 79.417 | 80.123 | +0.89% | 0.111 ms |

The two hybrid modes produced identical IDs and final FP32 rows.
Native and hybrid share the first 60 predictions on code and eight on
story before their sequences diverge. Native serves as a throughput
control on each prompt. Paired still needs 1.298 ms less per step on
code and 1.370 ms less on story to reach 90 tokens/s. The small gain
over U16 on these two prompts leaves native Q4_K_M as the default.

A separate 56-step code control kept all 57 predictions identical across
the three modes. Under heavier host load only one of nine trials qualified
(U16 at 1374.49 MHz). This series provides no timing comparison.

The Metal spec checks all 63,488 finite FP16 encodings in each scale
position with the low tag and the high sign treated separately. It also
compares six layouts against each other and FP64 reference products at
all 97 boundaries, with guard values outside the output. Separate probes
matched U16 on 2,359,296 FP32 lane partials per fixture, across two sets
of four fixtures including shuffled boundaries. Worst relative L2 after
activation was below 2.56e-7. Dropping the final Gaussian contribution
in a negative control caused 24,192 lane mismatches on mixed weights.

The committed lane test also compares the general two-stream loop and
the new path before reduction. Flipping one bit in lane 17 at count 95
in a scratch copy failed only this test. The final output test passed
with the fault present.

For eight 64-position BF16 continuations, U16 and paired agreed on all
512 predictions and the digests of all 67,108,864 FP32 logits. Both
retained 464/512 BF16 predictions with mean KL 0.03729508. Native
Q4_K_M retained 461/512 with mean KL 0.03884886 and led on test4,
test3 and story. The agreement between U16 and paired applies to the
tested inputs. Differences from BF16 remain.

Stepwise free replay matched every byte of 322 FP32 rows between
the hybrid modes and reproduced the archived IDs. Standalone paired
generation reproduced 161 code IDs. With all 23 matrices enabled, U16
and paired produced the same 32 predictions on prose.

Rebuild the diagnostic programs and run the Metal spec as for U16.
Use the fitted selection and the same token files for both modes.

```sh
scripts/run_safe.sh build/g32_compare 540 19600 --paired 64 build/g32 \
  test{4,5,6,3}.ids math.ids newcode.ids story.ids prose.ids
scripts/run_safe.sh build/g32_generate 180 9300 build/g32 paired newcode.ids 161
```

Use `paired_all` to exercise all 23 matrices. Remeasure after changing
the model, fitted selection, graph, kernel, hardware, compiler, clock
observer or competing workload.

## Direct group IDs for the paired G32 decoder

The opt-in `wide` trial tests the cost of rebuilding indices. It reads
the existing [Split layout](../scripts/dory2_reference/g32_split.cr)
with the [paired Metal decoder](../scripts/dory2_reference/g32_five.metal).
No model refit or sidecar conversion is needed. The native Q4_K_M
runtime and the compact `paired` trial retain their existing formats.

Each SIMD group reads one row. Bytes 0–47 store the half-scale pairs,
48–143 hold the original group IDs in stable stream order and 144–335
hold 96 aligned 16-bit descriptors. The high nibble of each of the
first two descriptors encodes half of the linear count. Masks keep
these bits out of the two six-bit fields. Quantized codes start at
byte 336. The shader reads the IDs directly in the five full waves,
the mixed tail and the general loop.
This removes population counts, three scattered ID writes per lane
and the SIMD barrier. Scale conversion, nibble order, Gaussian lookup,
FP32 accumulation order and squared ReLU match `paired`.

The row grows from 1,744 to 1,872 bytes. For 21 selected matrices
this costs 31.5 MiB of replacement storage. Over 30 visits, the
logical weight reads increase by 45 MiB per generated token. The
actual change in DRAM traffic depends on caching and scheduling.

### Projection timings on M2 Max

Each series rotated six copies of layer 3 and six real inputs in
batches of 120 single-token projections. The table gives the shortest
GPU time per projection among three trials after warmup, with active
MHz in parentheses. Each timed window spanned at least 1.05 seconds.
Timing required three preceding GPU samples at or below 10% load,
at least 1370 active MHz, 70% coverage and 70% GPU busy. Only compare
arms within a row. Other CPU workloads were active during these tests.

| Series | Paired µs (MHz) | Candidate | Candidate µs (MHz) | Time saved |
| --- | ---: | --- | ---: | ---: |
| Linear unpack | 92.372 (1380.87) | FP16 bias | 93.772 (1381.04) | −1.52% |
| Input reuse | 92.834 (1373.57) | GPU sum prepass | 91.629 (1386.01) | 1.30% |
| Metadata | 92.807 (1380.40) | Four-bit displacement | 90.170 (1384.13) | 2.84% |
| Combined | 92.935 (1383.18) | Direct IDs | 88.436 (1379.40) | 4.84% |
| Crystal sources | 92.809 (1381.76) | `wide` | 88.122 (1381.05) | 5.05% |

The 1,792-byte displacement prototype used the high four bits of the
first 80 descriptors for the original ID minus its stream index. It
stored the 16 tail IDs literally. Of 368,640 rows per token, 343,329
fit this route. At count 80, 8,639 rows needed displacement 16 and
used the compact fallback. Another 1,792-byte prototype stored five
ID bits and recovered the rest from two block ranks. It took 96.991 µs
at 1371.46 MHz. Direct IDs had no qualifying run in this first metadata
series. The combined series had no qualifying displacement-only run.
Adding the sum prepass to direct IDs took 91.699 µs at 1371.76 MHz.
Only direct IDs without the extra dispatch entered the graph trial.

In the final projection series, one paired and two wide runs qualified.
The winners recorded 94.5% and 95.5% GPU busy. Across four fixtures
and a second set with shuffled counts 0–96, each candidate matched
the paired FP32 lane partials bitwise before reduction, 2,359,296
partials per fixture. Maximum relative L2 against FP64 products after
activation was below 2.56e-7. Omitting the last Gaussian slot in a
control produced 139,440 mismatched partials on the fitted matrix.

### Direct IDs in queued generation

The two-pass graph ran without drafting at capacity 512. After prefill
and warmup, each mode ran three times. The table shows the fastest
eligible wall-clock decode rate with its active MHz.
The short code run kept all 57 IDs identical across all three modes,
including the prediction from prefill. Only five of nine trials passed
the frequency and coverage checks. Two trials qualified in the first
160-step code series, neither for wide. A repeat with a bounded CPU
idle check before the GPU guard had no eligible runs in any mode.
Only the GPU measurements determine eligibility. A dash indicates
that the series provides no measurement or comparison.

| Prompt and timed steps | Native Q4_K_M t/s (MHz) | Paired t/s (MHz) | Wide t/s (MHz) | Wide vs paired |
| --- | ---: | ---: | ---: | ---: |
| Code, 56 | 84.241 (1377.61) | 78.139 (1391.76) | 79.305 (1398.00) | +1.49% |
| Code, 160 | 84.809 (1395.58) | 78.510 (1394.36) | — | — |
| Story, 160 | 85.863 (1391.38) | 75.734 (1379.33) | 68.784 (1379.25) | −9.18% |
| Story, 160, two modes | — | 78.123 (1389.74) | 78.905 (1389.64) | +1.00% |

The code winners recorded 100% GPU busy. Seven of nine story trials
qualified. Native, paired and wide winners ran at 100%, 99.2% and
90.4% GPU busy respectively. The best wide run followed two CPU
samples at 0–1% idle. The result counts under the clock rule, but
the different utilization makes it hard to attribute the whole gap
to the shader.

A separate story repeat compared the hybrid modes alone. Four of six
trials qualified and both winners recorded 100% GPU busy. Direct IDs
saved 0.1270 ms per token. Each host check exhausted its 36 samples
without finding two consecutive seconds with 50% idle CPU. The order
was wide first in the first round and paired first in both qualifying
rounds. The opposite signs of the two story results leave the effect
under different system loads unresolved.

The 56-step result saves 0.1882 ms per token. A further 1.4984 ms
would have to come off the best wide time to reach 90 tokens/s in
that series. The paired control had only one qualifying trial, so
the difference needs replication. At 160 steps the two G32 modes
followed the same sequence on both prompts. Native shared the first
60 predictions on code and eight on story. Native is a throughput
control on different continuations at that length.

The 5.05% projection saving does not apply to the entire graph. For
scale, repeating the measured 4.687 µs difference on every selected
FFN up visit would save 0.141 ms per token. Other layers and cache
behavior can change that estimate. Keep `wide` opt-in and leave native
Q4_K_M as the default.

### Checking the direct layout

The opt-in Metal spec checks both layouts before reduction and after
activation, including output guards. Flipping the same low bit in both
wide results at count 95 and lane 17 left the within-layout comparison
unchanged. The cross-layout lane check failed as intended.

On eight teacher-forced BF16 continuations of 64 positions each,
`wide` and `paired` matched on every prediction and every FP32 row
digest, covering 67,108,864 logits. Both retained 464 of 512 BF16 top
choices with mean KL 0.0372950814. Native Q4_K_M retained 461 with
mean KL 0.0388488612. These aggregate results vary by prompt. The
hybrid retained fewer top choices on test4, test3 and story.

Replaying code and story one token at a time matched all 322 archived
predictions and every FP32 logit byte between the hybrid modes.
Standalone `wide` also reproduced the 161 code predictions. Enabling
all 23 matrices produced the same 32 predictions on prose as
`paired_all`. These checks cover this refit and these prompts.

Rebuild the diagnostic programs and Metal spec with the existing
bridge flags. Use the same fitted directory and prompt IDs for both
modes. Recheck after a change to the weights, selection, GPU, shader,
compiler, graph, observer or concurrent workload.

```sh
DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 180 7500 spec \
  scripts/dory2_reference/g32_split_metal_spec.cr --link-flags "$LINK"
scripts/run_safe.sh build/g32_compare 540 19600 --wide 64 build/g32 \
  test{4,5,6,3}.ids math.ids newcode.ids story.ids prose.ids
scripts/run_safe.sh build/g32_generate 180 9300 build/g32 wide newcode.ids 161
```

## Compact direct addressing for G32 FFN up

The diagnostic `direct` mode repacks the same validated sidecars as
`wide` with [a Crystal packer](../scripts/dory2_reference/g32_direct.cr).
The [Metal decoder](../scripts/dory2_reference/g32_direct.metal)
recovers the original input and scale indices in registers. Both paths
keep the stable linear and Gaussian streams. Neither needs a shared
index table, a scatter or a barrier.

| Row bytes | Contents |
| --- | --- |
| 0–47 | Twelve original half-scale pairs |
| 48–239 | 96 aligned descriptors, each with two six-bit fields and a spare high nibble |
| 240–255 | Tail IDs or prefix counts, tagged by bit 7 of the last byte |
| 256–1791 | Original Split codes in stream order |

For the first 80 linear groups, the original ID minus the stream
position counts preceding Gaussian groups. This difference never
decreases, so checking position 79 suffices. If there are at least
80 linear groups and the last difference fits four bits, the first
five waves add the descriptor nibble to the position. The last 16
IDs are literal. Descriptor nibbles 80 and 81 carry the count. At
count 96 the final wave is entirely linear.

Rows with fewer than 80 linear groups, or a displacement of 16 at
count 80, use all 96 nibbles for the low four ID bits. Bytes 240–244
count linear groups before original IDs 16, 32, 48, 64 and 80.
Subtracting each count from its boundary yields the Gaussian rank.
Counting boundaries reached by the current stream rank gives the
upper ID bits, including when a whole interval contains no member of
that stream. Byte 245 contains the total linear count.

Over 30 selected visits the five-wave path covers 343,449 of
368,640 rows (93.17%). This includes 120 all-linear rows. Another
8,639 rows hit displacement 16. The 1,792-byte stride saves 80 bytes
versus `wide` and costs 48 versus `paired`. The 21 selected replacement
buffers shrink by 19.6875 MiB versus `wide`. The corresponding logical
weight volume falls by 28.125 MiB per generated token. Actual DRAM
traffic depends on reuse and scheduling.

### Decoder selection and quality

For the same 1,792-byte format, a generic index helper inside the loop
took 112.394 µs at 1384.05 MHz on fitted layer 3. Moving the row choice
outside all five waves brought this to 90.033 µs at 1382.95 MHz.
The Wide control took 88.673 µs at 1380.61 MHz in that series.

The next series used Metal sources exported from Crystal. Each window
rotated six copies of the matrix and six inputs in batches of 120
projections for at least 1.05 seconds. The table shows the shortest
GPU time per projection from three measured runs after warmup.
All winners reported 100% GPU busy to one decimal place.

| Decoder | Row bytes | Time (µs) | Active MHz |
| --- | ---: | ---: | ---: |
| Paired | 1,744 | 92.348 | 1385.90 |
| Wide | 1,872 | 87.369 | 1384.31 |
| Direct | 1,792 | 90.681 | 1386.42 |
| Direct with one descriptor of lookahead | 1,792 | 91.872 | 1384.49 |
| Direct with three loads per lane and SIMD shuffles | 1,792 | 96.621 | 1387.41 |

Direct saved 1.81% of the projection time versus Paired and took 3.79%
longer than Wide. The additional load schedules stayed outside the graph.

In a separate repeat all 21 trials qualified. Wide took 87.190 µs
at 1384.02 MHz, Direct 90.789 at 1385.76 MHz and Paired 92.305
at 1384.91 MHz. Four layouts keeping all 96 literal IDs in a
1,824-byte row failed to beat Direct. Packing consecutive descriptor
pairs took 92.104 µs at 1384.06 MHz. Splitting off four high bits
took 93.566 at 1385.61 MHz. Storing IDs alongside nine descriptor
bits took 93.079 at 1385.98 MHz with a separate word per eight groups
and 100.804 at 1388.83 MHz with a separate word per lane pair.
The first two screening series had no qualifying clocks and were
excluded from the timing comparison.

A CPU inverse recovered the full Split row for all counts 0–96 across
three permutations, including explicit cases at offsets 15 and 16.
It also recovered all 282,624 fitted rows across 23 matrices byte
for byte. The Metal spec compares the general and specialized paths
before reduction and checks guarded squared ReLU outputs. A control adding
one to both Direct results for the same lane at count 95 failed the
cross-layout comparison as expected. On the large fixtures, all
2,359,296 FP32 lane partials per fixture matched Paired bit for bit.
Maximum relative L2 against FP64 products after activation was below
2.56e-7, including the shuffled count sweep.

Wide and Direct matched every prediction and FP32 row digest at
512 teacher-forced positions on eight prompts (67,108,864 logits).
Both retained 464 BF16 top choices with mean KL 0.0372950814.
Native Q4_K_M retained 461 with mean KL 0.0388488612. The refit
lost top choices against native on test4, test3 and story. Replaying
two free continuations matched all 322 archived IDs and every FP32
logit byte between Wide and Direct. The all-matrix smoke test also
matched 32 prose predictions for `wide_all` and `direct_all`.

### Greedy generation without drafting

The two-loop graph uses the same 21 matrices for both hybrid modes.
Each series rotates three modes after warmup and takes the fastest
eligible run out of three attempts per mode, excluding prompt ingestion.
Before each timed attempt three GPU readings must be at most 10%.
The frequency floor is 1370 active MHz with at least 70% coverage
and 70% GPU busy. The same filters apply to the projection tests.

| Prompt, decode steps | Native Q4_K_M (t/s) | Wide (t/s) | Direct (t/s) | Direct vs Wide |
| --- | ---: | ---: | ---: | ---: |
| Code, 56 | 86.823 | 80.974 | 80.609 | −0.45% |
| Story, 160 | 86.992 | 80.957 | 80.335 | −0.77% |
| Code, 160 | 88.014 | 82.054 | 81.491 | −0.69% |

All graph winners ran at 1398 MHz and 100% GPU busy on M2 Max.
Seven of nine short attempts qualified, including one native trial.
All 18 long attempts qualified. The 56-step run shared all 57
predictions across all modes. On the long runs Wide and Direct
remained identical throughout. Native diverged after 60 matching
predictions on code and eight on story. Its longer runs measure
throughput on different continuations.

On long code Direct needs to save a further 1.160 ms per token
to reach 90 tokens/s. For scale, the 3.312 µs gap to Wide in the
exported projection series would account for about 0.099 ms if
repeated at all 30 visits. That extrapolation uses one layer.
The actual graph difference was 0.084 ms on code and 0.096 ms on
story. Keep Direct opt-in for lower replacement memory. Native
Q4_K_M remains the default.

Use the same fitted directory and models as the Wide trial. Rebuild
both diagnostic programs with the Metal bridge flags. Recheck
equivalence and timing after changing the weights, selection, graph,
shader, device, compiler or observer.

```sh
scripts/run_safe.sh "$(command -v crystal)" 240 7900 spec \
  scripts/dory2_reference/g32_{split,compact,header}_spec.cr
DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 180 7500 spec \
  scripts/dory2_reference/g32_split_metal_spec.cr --link-flags "$LINK"
scripts/run_safe.sh build/g32_compare 540 19600 --direct 64 build/g32 \
  test{4,5,6,3}.ids math.ids newcode.ids story.ids prose.ids
scripts/run_safe.sh build/g32_generate 180 9300 build/g32 direct newcode.ids 161
```

## Six-wave G32 decoding on Metal

The opt-in `stream` trial uses the same Split packing as `wide` and the
same 21 selected FFN up matrices. The two Dory passes visit them 30
times per token. All counts now take six waves of 16 physical groups.
The previous specialized path handled rows with 80–95 linear groups.
Other mixed rows could issue seven waves, with duplicate reads to fill
both partial waves.

For `n` linear groups, the [Metal kernel](../scripts/dory2_reference/g32_five.metal)
consumes the largest multiple of 16 first. At 96 it returns immediately.
Otherwise the boundary wave reads each physical group once and moves
Gaussian contributions back by `r = n % 16` slots. For each subsequent
wave, slot `s` reads physical slot `(s + r) % 16`. This preserves the
two halves of every group and the order of FP32 additions. A lane
missing the last Gaussian contribution gets the original zero add.
The 1,872-byte row, paired FP32 centroid table, linear U16 decoder,
half-scale fallback, squared ReLU, graph dispatch count and fit stay
unchanged. `stream_all` also covers the two matrices outside the selection.

Across 368,640 rows per token, 16,530 previously needed a seventh
wave. Stream reduces the source-level wave count from 2,228,370 to
2,211,840 (−0.742%). The 264,480 redundant group slots include
218,490 Gaussian and 45,990 linear slots. These are counts from the
selected row histograms. Actual DRAM traffic depends on caching and
code generation.

### Accuracy and timing on M2 Max

The [Metal spec](../scripts/dory2_reference/g32_split_metal_spec.cr)
checks the pre-reduction partials for all 97 counts against the general
decoder and other layouts. It also checks guarded activated outputs.
A one-bit change to the first low Gaussian centroid altered 12,028 of
2,359,296 lane partials on the fitted layer-3 fixture. The all-linear
fixture remained exact.

At 512 teacher-forced positions on eight prompts, Stream and Wide matched
all top choices and FP32 row digests (67,108,864 logits). Both retained
464 BF16 top choices with mean KL 0.0372950814. Native Q4_K_M retained
461 with mean KL 0.0388488612. The aggregate difference is small and
prompt dependent. Native retained more top choices on test4, test3
and story.

Two greedy continuations reproduced all 322 archived Wide predictions.
Replaying them one step at a time matched every FP32 logit. The
all-matrix smoke test matched all 32 prose predictions. Injecting
the same error into both Stream lane results at count 95 and lane 17
failed the cross-layout test as intended. On eight large fixtures
including shuffled count boundaries, each of the 2,359,296 lane
partials per fixture matched Paired. The maximum relative L2 error
against FP64 products after activation was below 2.56e-7.

The projection benchmark rotates six copies of layer 3 and six
inputs, with 120 dispatches per command buffer. After warmup, report the
lowest eligible GPU time per dispatch from three attempts per case.
Eligibility requires at least 1370 active MHz, 70% clock coverage
and 70% GPU busy. Each attempt follows three fresh device utilization
samples of at most 10%.

| Wide control fixture | GPU time | Active MHz | GPU busy |
| --- | ---: | ---: | ---: |
| All linear | 89.547 µs | 1387.70 | 97.8% |
| Fitted mixture | 87.960 µs | 1383.30 | 97.7% |
| All Gaussian | 131.843 µs | 1388.96 | 92.8% |

Seven of nine control windows qualified. The fixtures use different
weights. The all-Gaussian stress case also takes a different control
path. Its cost cannot be extrapolated linearly to the fitted mixture.

The probes covered paired linear and Gaussian lookup banks, signed
centroids distributed by SIMD shuffle, early mixed-tail loads, linear
nibble transposition and several six-wave schedules. All passed the
large fixture checks. The first two screens had no eligible windows
out of 21 and 18 attempts. The exported Paired, Wide and Stream
series also had no qualifying windows out of nine. These data establish
correctness and a smaller decode count. They do not establish lower
latency.

The 56-step no-draft crossover reproduced the same 57 predictions
with native Q4_K_M, Wide and Stream. Seven measured windows finished
before the 390-second wall limit while waiting for idle GPU samples.
All seven were below 1370 MHz. There is no qualifying generation
result for Stream. Keep it opt-in and native Q4_K_M as the default.

Rebuild both diagnostic programs against the same Metal bridge and
reuse the fitted directory, BF16 teacher and Q4_K_M model. Recheck
equivalence after any changes to packing, selection or Metal arithmetic.

```sh
DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 180 8500 spec \
  scripts/dory2_reference/g32_split_metal_spec.cr --link-flags "$LINK"
scripts/run_safe.sh build/g32_compare 540 19600 --stream 64 build/g32 \
  test{4,5,6,3}.ids math.ids newcode.ids story.ids prose.ids
scripts/run_safe.sh build/g32_generate 180 9300 build/g32 stream newcode.ids 161
```

## Integer high-nibble extraction in G32 Stream

The opt-in `shift` FFN-up trial uses Stream's six waves, 1,872-byte
Split rows, 64 threads per group and FP32 reduction order. It changes
only the linear unpack in both full and mixed waves. In the original
U16 decoder, a high nibble `n` reaches FP32 as `16*n` and is multiplied
by 1/16. Shift extracts it with right shifts by 4 and 12 and a
`0x000f000f` mask. The existing `xzyw` swizzle restores byte order.
Both representations are exact for every code from 0 through 15.
The Gaussian centroid lookup and fitted weights are unchanged.

The frozen 21-matrix selection has 30 visits per two-pass token.
Of 35,389,440 visited groups, 31,484,452 are linear. Sixteen high
codes per linear group account for 503,751,232 scalar rescales in
the source expression. Shift trades these for packed integer shifts.
The compiler may fold or reschedule this arithmetic. This count
does not measure hardware instructions or latency.

The Metal tests exercise all 256 byte values in each of the eight
word-pair positions and every linear count from 0 to 96. Eight large
fixtures, including shuffled counts, matched Paired bit for bit on
2,359,296 FP32 partials per fixture before reduction. The worst
relative L2 error after squared ReLU against FP64 was below 2.56e-7.
Dropping the low bit of the first nibble in each linear word changed
2,357,687 partials on the all-linear fixture. The check rejected it.

On eight prompts with 64 teacher-forced positions each, Shift reproduced
Stream's predictions and all FP32 logit digests. Agreement with BF16
was 464/512 for both, versus 461/512 for native Q4_K_M. Mean KL from
BF16 was 0.0372950814 versus 0.0388488612. This sample favors G32 on
aggregate. Native matched more BF16 choices on test4, test3 and story.
Two one-step greedy replays (code and story) matched all 322 archived
predictions and all FP32 logits between Stream and Shift. The standalone
Shift generator reproduced 161 code predictions. The separate
`shift_all` and `stream_all` smoke test enabled all 23 matrices and
matched 32 prose predictions. Only the frozen selection has the
quality comparison above.

The M2 Max had sustained background activity during this repeat.
No launch window met the original three-sample 10% idle check in
five minutes. In a separate series we required three fresh readings
at or below 20%, with Renderer and Tiler matching Device above 10%
(exact for the initial repeat, within one point for later trials).
Every series held the Metal lease and rotated warmed arms for three
repetitions. The ranking rule was unchanged. Use only the best
window per arm with at least 1370 active MHz, 70% clock coverage and
70% GPU busy. No result from these trials is pooled with earlier runs.

* At 160 no-draft steps on code, Wide and Stream matched all 161
  predictions and final FP32 logits. The native control matched their
  first 60 IDs. All nine measured windows lacked reliable clock data.
* At 56 steps on the same prompt, native Q4_K_M, Stream and Shift
  matched all 57 predictions. Six measured windows were below the
  cutoff (highest 1309.28 MHz) and three lacked reliable clock data.
* The mixed projection screen covered Paired, Wide, Stream and six
  unpack variants. Of 27 windows, 26 fell below 1370 MHz and one
  lacked reliable clock data.
* A separate repeat using the embedded Paired, Wide, Stream and Shift
  kernels had eleven windows below 1370 MHz and one with insufficient
  telemetry. The maximum valid active clock was 1228.53 MHz. GPU busy
  ranged from 84.5% to 96.5% for valid windows.

None of the 18 generation or 39 projection windows qualified. This
experiment establishes output parity within the tested scope. It
leaves the throughput change and the 90 tokens/s target unresolved.
Native Q4_K_M remained the default after this first attempt.

Rebuild the same diagnostic binaries and reuse the fitted directory.

```sh
DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 180 8500 spec \
  scripts/dory2_reference/g32_split_metal_spec.cr --link-flags "$LINK"
scripts/run_safe.sh build/g32_compare 540 19600 --shift 64 build/g32 \
  test{4,5,6,3}.ids math.ids newcode.ids story.ids prose.ids
scripts/run_safe.sh build/g32_generate 180 9300 build/g32 shift newcode.ids 161
```

### GPU-idle repeat of Stream and Shift on M2 Max

The repeat used the G32 kernels from `1d1cb259` and the frozen
21-matrix selection. Only GPU utilization gated each launch. Three
fresh Device readings had to be at or below 10%.
Each arm had a warmup and three rotated attempts. The table shows
the fastest eligible window per arm, with thresholds of 1370 active
MHz, 70% clock coverage and 70% GPU busy. Frequency is weighted by
GPU active time within that window. The two-loop graph used greedy
decoding without drafting. Timing excludes prompt ingestion and
counts only decode steps after the first prediction.

| Code steps | Mode | Best tokens/s | Active MHz | GPU busy | Coverage | Eligible |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 56 | Native Q4_K_M | 82.784 | 1398.00 | 100% | 76.5% | 3/3 |
| 56 | Stream | 77.023 | 1396.00 | 100% | 85.3% | 3/3 |
| 56 | Shift | 76.556 | 1387.22 | 100% | 70.9% | 2/3 |
| 160 | Native Q4_K_M | 82.059 | 1380.56 | 99.8% | 90.3% | 2/3 |
| 160 | Stream | 70.194 | 1387.13 | 88.9% | 95.4% | 1/3 |
| 160 | Shift | 78.331 | 1383.18 | 100% | 91.1% | 1/3 |

On the shared 57 predictions, Shift trailed Stream by 0.61%.
On 160 code steps, Shift led by 11.59%, with just one eligible
attempt per hybrid. GPU busy time differed by 11.1 percentage
points. Stream's fastest raw attempt missed the frequency floor.
The longer result alone cannot establish a kernel speedup.

In the first round, each timed attempt followed 3.65 seconds of
rest and an idle check. No story window or isolated layer-3
projection qualified. The 160-step repeats reversed each prompt's
arm order and used 10.5 seconds of rest. Neither long repeat had a
qualifying window.
The short code repeat reversed the order with the original rest
interval. All nine windows fell below 1370 MHz. Across both rounds,
12 of 54 graph windows qualified, 37 missed the frequency floor
and five lacked usable telemetry. All 12 projection windows were
below the floor. The rankings above use only the first round.

Both G32 variants reproduced all archived predictions and matched
each other's final FP32 logits on every continuation. Native shared
the first 60 predictions on long code and eight on story. Its
long timings cover different continuations. The earlier 512-position
BF16 comparison applies to these same fitted weights and executables.
Neither hybrid reached 90 tokens/s. Keep both opt-in and reassess
after changes to the graph, kernels, selection, models or hardware.

## Exact binary16 unpack for G32 Stream

The opt-in `mantissa` trial shares the six-wave traversal, 1,872-byte
Split rows, 64-thread dispatch and fitted weights of Stream and Shift.
It changes [linear unpack](../scripts/dory2_reference/g32_u16.metal)
in the full waves and at the Gaussian boundary. The low nibble `n`
enters a binary16 lane as `0x6400 | n`, the encoding of `1024 + n`.
The high nibble is already shifted by four. Its encoding
`0x5400 | (n << 4)` represents `64 + n`. Subtracting the respective
bias in binary16 recovers every integer from 0 to 15 exactly.
The existing byte permutation, FP32 dot products, Gaussian table,
reduction order and squared ReLU stay intact.

### Numerical checks on M2 Max

The [Metal spec](../scripts/dory2_reference/g32_split_metal_spec.cr)
covers all 256 byte values at each of eight positions and all 97 linear
group counts. On eight layer-3 fixtures, Mantissa matched Paired on
18,874,368 FP32 lane partials before reduction. Flipping one bit in
the high-nibble bias mask changed 2,358,336 of 2,359,296 partials on
the all-linear fixture and failed the check.

On eight prompts with 64 teacher-forced positions each, Mantissa
matched Stream's top choices and FP32 logit digests. Both retained
464/512 BF16 top choices with mean KL 0.0372950814. Native Q4_K_M
retained 461/512 with mean KL 0.0388488612. Native retained more on
test4, test3 and story. The small aggregate advantage applies to
this sample and the frozen selection of 21 matrices. Two greedy
replays on code and story matched all 322 archived predictions and
all FP32 logits across Stream, Shift and Mantissa. With all 23 matrices
enabled, `stream_all` and `mantissa_all` matched 32 prose predictions.

### Projection and generation timings

Each launch required three fresh Device readings at or below 10%.
There was no CPU gate. We took the fastest of three rotated attempts
per arm and series after warmup, requiring at least 1370 active MHz,
70% clock coverage and 70% GPU busy. Projection timings measure
command-buffer GPU time per invocation. Greedy generation uses two
passes without drafting, excluding prefill and the first prediction.

The first screen alternated six copies of the fitted layer-3 weights
with six inputs. The probe named `linhalf` is the Mantissa decoder.
After preprocessing, the probed and embedded kernels had identical
tokens under the same entry name.

| Layer 3 | Best µs | Active MHz | GPU busy | Eligible |
| --- | ---: | ---: | ---: | ---: |
| Stream | 92.187 | 1381.78 | 92.0% | 2/3 |
| Shift | 89.937 | 1380.75 | 94.2% | 3/3 |
| Mantissa | 87.878 | 1378.74 | 81.2% | 3/3 |

Mantissa took 4.67% less GPU time than Stream and 2.29% less than
Shift in this screen. Busy time differed. A separate screen of
metadata and unpack alternatives had only two qualifying windows
out of 33 and no qualifying control. An embedded-source repeat on
layer 3 confirmed output parity but all 12 windows fell below 1370 MHz.

A second benchmark rotated the 21 selected matrices in the order of
all 30 FFN-up visits per token, with one captured input per visit
from the same teacher position. All 368,640 activated FP32 outputs
matched across the three decoders. A repeat swapped the Stream and
Mantissa slots. All 18 windows missed the clock floor. The benchmark
isolates the selected projections and omits the rest of the graph.

The short code test kept all 57 predictions identical across native
Q4_K_M and all three G32 decoders. The initial 12 windows fell below
1370 MHz. Reversing the arm order produced one eligible window per G32
decoder and none for native.

| 56 steps, reversed | Best tokens/s | Active MHz | GPU busy | Clock coverage |
| --- | ---: | ---: | ---: | ---: |
| Stream | 57.030 | 1387.67 | 94.4% | 84.4% |
| Shift | 77.516 | 1372.09 | 100% | 86.0% |
| Mantissa | 78.153 | 1381.86 | 100% | 72.1% |

The 0.82% throughput difference between Mantissa and Shift is close to
the 0.71% clock difference. Stream's single qualifying window had lower
GPU busy time. This series cannot isolate a decoder effect.

Restoring the original order gave only one qualifying window, Shift
at 56.100 tokens/s, 1380.84 MHz and 76.3% GPU busy. This repeat
provided no comparison between arms.

At 160 code steps all G32 modes agreed on 161 predictions and the
final FP32 logits. Native shared the first 60 predictions. All 12
windows were below the clock floor despite 99–100% GPU busy time.
Across the four generation series, four of 48 windows qualified.
The projection result has yet to show a repeatable generation gain.
No qualifying run reached 90 tokens/s. Keep Mantissa opt-in and
native Q4_K_M as the default. Repeat the measurements after changing
the kernel, graph, fitted weights or hardware.

Rebuild the diagnostic binaries with the new sources and reuse the
frozen trial directory.

```sh
DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 180 8500 spec \
  scripts/dory2_reference/g32_split_metal_spec.cr --link-flags "$LINK"
scripts/run_safe.sh build/g32_compare 540 19600 --mantissa 64 build/g32 \
  test{4,5,6,3}.ids math.ids newcode.ids story.ids prose.ids
scripts/run_safe.sh build/g32_generate 180 9300 build/g32 mantissa newcode.ids 161
```

## Dense G32 rows without stored group IDs

The opt-in `dense` trial uses the same selected G32 weights as Mantissa
and its six-wave decoder. It changes the layout once at installation.
The [packer](../scripts/dory2_reference/g32_dense.cr) stores twelve
tagged scale pairs, 96 native-order 12-bit descriptors and the same
1,536 bytes of weight codes in stable linear-then-Gaussian order.
The 1,728-byte row has the same length as native Q4_K, so the
[trial dispatcher](../scripts/dory2_reference/g32_trial.cr) checks
the installed mode before selecting the kernel. The original GGUF
and the on-disk fitted weights are unchanged.

Each lane gets the descriptors for native IDs `i`, `i+32` and
`i+64` from one word and one nibble. In the
[Metal scatter](../scripts/dory2_reference/g32_dense.metal), each
descriptor contributes a Gaussian flag only if its block is tagged
and its scale code is below eight. A single exclusive SIMD scan
counts the three sets of flags in separate byte fields. No field can
exceed 32. For an ID with `r` preceding Gaussian groups, its physical
slot is `id - r` for linear or `linear_count + r` for Gaussian.
Each SIMD group writes 96 descriptor/ID pairs into its own 384-byte
shared table and synchronizes once before reading it. Floating-point
decoding and lane addition order remain the same.

### Byte budget and correctness

| Selected FFN up weights | Mantissa | Dense |
| --- | ---: | ---: |
| Metadata bytes per row | 336 | 192 |
| Code bytes per row | 1,536 | 1,536 |
| Packed bytes per row | 1,872 | 1,728 |
| Resident bytes for 21 matrices | 483,065,856 | 445,906,944 |
| Packed bytes across 30 visits per token | 690,094,080 | 637,009,920 |

The layout saves 42.86% of metadata, 7.69% of the packed row and
35.4375 MiB of resident weights. The two passes together traverse
50.625 MiB less packed data per token. This counts each visited row
once. Physical DRAM traffic depends on caching, duplicate requests
and compiler scheduling. The new scan and shared-memory accesses
can offset the savings.

A separate check scanned all 35,389,440 groups across the 30 visits.
No 32-code group fit within eight consecutive code values, even with
a free choice of the starting value. This rules out lossless three-bit
range packing at that granularity for this selection.

An independent byte decoder recovered the full Split representation
of all 258,048 unique rows. CPU and Metal tests cover all 97 linear
counts. Across eight layer-3 fixtures, Dense matched Paired on
18,874,368 FP32 lane partials and 589,824 activated outputs. Clearing
a high descriptor bit in the test kernel broke 1,923,875 of 2,359,296
lane partials on the all-linear fixture, as expected.

On eight prompts of 64 teacher-forced positions, Dense and Mantissa
had identical FP32 logit digests. They retained 464/512 BF16 top
choices with mean KL 0.0372950814. Native Q4_K_M retained 461/512
with mean KL 0.0388488612 and won on top-1 agreement for test4, test3
and story. The aggregate advantage is specific to this sample. Code
and story replays matched all 322 archived greedy IDs and every FP32
logit across Dense, Mantissa and Stream. With all 23 matrices enabled,
`dense_all` and `mantissa_all` matched 32 prose predictions.

### Measurements on Apple M2 Max

Every launch and measured attempt followed three fresh GPU Device
samples at or below 10%, with no CPU gate. Each timed series used the
best of three rotated attempts per mode with unrounded active frequency
at least 1370 MHz, GPU busy at least 70% and clock coverage at least
70%. Projection times use GPU command-buffer intervals. Two-pass
greedy throughput excludes prefill and the first prediction and uses
no drafting.

On layer 3 with six inputs, Mantissa took 88.288 µs at 1378.74 MHz.
A 1,744-byte variant with the Compact mask took 95.146 µs at
1377.67 MHz. Two 1,792-byte variants with explicit Gaussian IDs took
99.950 µs at 1381.19 MHz and 100.002 µs at 1383.57 MHz. All 15 windows
in this initial screen qualified. Smaller rows alone did not reduce
projection time.

The next two screens included the Dense prototype. Of 36 windows, 35
missed the clock floor and one lacked valid telemetry. In a separate
rotation using the installed kernels and captured inputs for all 30
selected visits, Dense matched all 368,640 FP32 outputs. All nine
windows missed the frequency floor.

Two 56-step generation series in opposite orders produced the same 57
predictions across Dense, Mantissa, Stream and native Q4_K_M. Of 24
windows, 23 missed the frequency floor and one lacked valid telemetry.
At 160 steps the three G32 decoders agreed on all 161 predictions
and the final FP32 logits. Native shared the first 60 predictions.
Eleven of these 12 windows missed the clock floor and one lacked
valid telemetry. None of the 36 generation windows qualified. The
effect of Dense on throughput and the 90 tokens/s target remain
unverified.

Keep Dense opt-in. Native Q4_K_M remains the default. Remeasure after
a change to the fitted weights, GPU, Metal compiler or graph. Rebuild
the standalone binaries before using the frozen trial directory.

```sh
scripts/run_safe.sh "$(command -v crystal)" 240 7900 spec \
  scripts/dory2_reference/g32_{split,compact,header}_spec.cr
DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 180 8500 spec \
  scripts/dory2_reference/g32_split_metal_spec.cr --link-flags "$LINK"
scripts/run_safe.sh build/g32_compare 540 19600 --dense 64 build/g32 \
  test{4,5,6,3}.ids math.ids newcode.ids story.ids prose.ids
scripts/run_safe.sh build/g32_generate 180 9300 build/g32 dense newcode.ids 161
```

## Register routing for G32 Dense

The optional `routes` decoder uses the unchanged 1,728-byte Dense row
and the same FP32 arithmetic. The [Metal kernel](../scripts/dory2_reference/g32_routes.metal)
replaces the shared ID table and its explicit SIMD barrier with three
register entries per lane. Three ballots identify the Gaussian groups.
Lanes 0–11 count linear groups in each block and lanes 12–23 count
Gaussian groups. One exclusive scan gives their physical starting
positions. Each quartet packs four end positions into one word.

For each physical group, the kernel counts the ends at or before that
group. A guard bit per byte prevents borrows across the packed counts.
The resulting block index and local rank select a native ID from the
sorted set bits of two four-bit masks. The lane fetches the descriptor
and retains the pair for the six decoding waves. In an aligned wave,
all lanes request the same 32-entry plane, so a single scalar shuffle
suffices. The general two-stream loop can cross a plane boundary. It
shuffles all three entries before selecting a plane.

On M2 Max, Metal reports zero static threadgroup bytes for Routes and
768 for Dense. The maximum threadgroup size reported by the pipeline
drops from 1,024 to 896 threads. Both dispatch 64 threads. These limits
do not measure occupancy. The register algorithm adds integer operations
and shuffles to reconstruct the permutation.

### Checks on the frozen weights

A CPU reconstruction matched Wide on all 24,772,608 ID/descriptor pairs
across 21 selected matrices. The [Metal tests](../scripts/dory2_reference/g32_split_metal_spec.cr)
cover all 97 linear counts, all 256 block masks, untagged small scales
and mixed-plane requests. Forcing a scalar shuffle for mixed planes
failed the raw ID check. Clearing one bit of the index map broke
294,792 of 2,359,296 lane partials on an all-linear fixture.

Routes matched Paired on 18,874,368 FP32 lane partials and 589,824
activated outputs across eight fixtures. All 368,640 FFN up outputs
in the 30-call rotation matched Mantissa. Code and story replays
matched all 322 archived greedy predictions and every logit across
Routes, Dense and Mantissa. Enabling all 23 matrices with `routes_all`
and `dense_all` also gave identical IDs for 32 prose predictions.

On eight 64-position continuations, Routes and Dense matched all FP32
logit digests and retained 464/512 BF16 top choices (mean KL 0.0372950814).
Native Q4_K_M retained 461/512 (0.0388488612). Native won on top-1
agreement for test4, test3 and story. The aggregate result is specific
to these prompts and the frozen selection.

### Two-pass generation without drafting

Each launch and timed attempt required three fresh GPU utilization
samples at or below 10%. No CPU gate was used. Only the fastest of
three repeats per mode and series with unrounded active GPU frequency
at least 1370 MHz, telemetry coverage at least 70% and GPU busy time
at least 70% is reported. The timer excludes prefill and the first
prediction. The first 56-step series had no qualifying attempt.
Reversing the order gave seven qualifying windows. All four modes
produced the same 57 predictions.

| Mode | Best of 3, tokens/s | Active MHz | Eligible |
| --- | ---: | ---: | ---: |
| Native Q4_K_M | 83.674 | 1392.29 | 2 |
| Mantissa | 79.231 | 1385.74 | 2 |
| Dense | 77.158 | 1388.89 | 1 |
| Routes | 70.597 | 1383.16 | 2 |

All four best attempts were repeat 3 with 100% GPU busy time. Routes
trailed Dense by 8.50% on this series. Removing the barrier does not
justify replacing Dense on this workload.

The 160-step run had no qualifying attempts in the first order and
10 of 12 in reverse order. The three G32 modes shared all 161 IDs and
the final FP32 logits. Native shared the first 60 IDs, so only the G32
comparison holds the entire sequence fixed.

| Mode | Best of 3, tokens/s | Active MHz | Eligible |
| --- | ---: | ---: | ---: |
| Native Q4_K_M | 74.917 | 1381.40 | 2 |
| Mantissa | 70.079 | 1380.50 | 3 |
| Dense | 69.990 | 1373.10 | 2 |
| Routes | 63.998 | 1378.05 | 3 |

Routes trailed Dense by 8.56% here. Both series leave the 90 tokens/s
goal open.

### Cost of recovering the permutation

Two screens timed the 30 FFN up calls in graph order with
captured inputs. A register variant with a byte lookup and explicit
plane selection took 132.812 µs per projection at 1393.77 MHz, against
134.541 µs at 1394.00 MHz for Routes and 87.282 µs at 1376.47 MHz
for Mantissa. Replacing the nibble table and skipping the mask on
unused lanes recovered little of the gap.

The Fold prototype keeps the shared table and its barrier. Multiplying
the three packed counts by `0x01010100u` yields four bytes containing
zero, the first count, the first two counts combined and the total.
Adding the packed local prefixes gives all three Gaussian ranks.
No byte can exceed 96. An exhaustive check covered 35,937 count triples.
The screen including Fold yielded two qualifying windows out of 21.
Fold took 93.155 µs at 1374.45 MHz and Routes took 134.963 µs at
1383.30 MHz. Dense missed the clock floor in both screens.

On the 56-step graph Fold matched Dense and Mantissa on all 57 IDs and
the final FP32 logits. Only one native run qualified out of 12 attempts
across all four modes. There is no eligible Fold versus Dense throughput
comparison from this series. A final projection repeat with Mantissa,
Dense, Fold and Routes yielded zero qualifying windows out of 12.
Fold was tested in an isolated harness.

Keep Routes as a diagnostic control. Native Q4_K_M remains the default.
Recheck the timings after changes to the compiler, GPU, graph or weights.
Rebuild the reference binaries and use the same trial directory as above.

```sh
DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 180 8500 spec \
  scripts/dory2_reference/g32_split_metal_spec.cr --link-flags "$LINK"
scripts/run_safe.sh build/g32_compare 540 19600 --routes 64 build/g32 \
  test{4,5,6,3}.ids math.ids newcode.ids story.ids prose.ids
scripts/run_safe.sh build/g32_generate 180 9300 build/g32 routes newcode.ids 161
```

## Folded ranks for the G32 Dense table

The reference-only `fold` trial uses the 1,728-byte Dense row and
the same two 96-word tables per threadgroup. Each lane finds the three
Gaussian flags for native groups `lane + 32*i` and computes one exclusive
SIMD prefix scan across their packed bytes. The last lane supplies the
three totals. Fold multiplies them by `0x01010100u` to form the three
starting offsets and the total in one 32-bit word. The largest possible
sum in a byte is 96. Each lane then adds its local prefix and writes
three entries. Dense and Fold keep the same SIMD barrier, FP32 reduction,
two model passes and weight selection. The pipeline cache keys differ.

The raw-table Metal test compares the count and every ID and descriptor
against the host Split packer on 386 synthetic rows. It covers the 256
block masks with varied neighbours, all 97 linear counts, mixed tags and
untagged low codes. A one-bit descriptor fault in a separate Fold build
failed at row 0, entry 23. A host check exercised 35,937 count triples
and 1,832,787 packed prefixes. The 17 G32 CPU, 30 adjacent CPU and nine
Metal examples passed.

The frozen trial selected 21 of 23 matrices for 30 FFN up projections
per generated token. On code and story replays Fold, Dense and Mantissa
agreed on all 322 predictions and every FP32 logit. Selecting all 23
matrices also gave identical 32-token greedy continuations for Dense
and Fold on prose. The eight 64-position teacher runs produced identical
FP32 rows for Dense and Fold. Both matched 464 of 512 BF16 top choices
with mean KL 0.03729508, against 461 and 0.03884886 for native Q4_K_M.
These are aggregate results on this set. Native retained more choices
on three of the eight prompts.

### Matched Metal measurements

Each timed attempt followed three fresh GPU device readings at or below
10% and ran under the exclusive Metal lease. Only the fastest of three
attempts per arm with unrounded active frequency at least 1370 MHz,
coverage at least 70% and GPU busy time at least 70% counts. No CPU load
gate was used. Projection timings use command buffer GPU time with the
30 captured inputs in model order. Graph speeds use wall time for greedy
decoding without drafting, excluding prefill and the first prediction.

The first series used the prototype Fold shader. Preprocessing the
prototype and exported reference sources gave the same active code for
all three modes. Five of nine windows qualified.

| Projection | Best of 3, µs | Active MHz | GPU busy |
| --- | ---: | ---: | ---: |
| Mantissa | 89.022 | 1379.30 | 99.5% |
| Dense | 92.450 | 1378.70 | 85.5% |
| Fold | 92.639 | 1379.00 | 74.0% |

Dense and Fold both recorded their best time on repeat 3. The 0.205%
increase for Fold is too small to establish a speed difference in this
series. Both pipelines reported 768 bytes of static threadgroup storage,
32 lanes and a maximum of 1,024 threads per threadgroup.

The four-arm graph produced the same 57 predictions for all modes.
Four of twelve timed attempts qualified. Fold reached 54.734 tokens/s
at 1374.93 MHz, Mantissa 54.404 at 1378.25 MHz and native Q4_K_M
56.419 at 1375.62 MHz. Dense peaked at 1368.05 MHz. Reversing the
order produced nine valid windows below the clock floor and three
unusable windows. Neither series supports a Fold versus Dense graph
speedup.

Two more graph series isolated Dense and Fold on the same 56 steps,
alternating the order and then reversing it. All 12 attempts missed
the admission criteria. Keep Fold as an opt-in reference. The 90
tokens/s goal remains open and native Q4_K_M stays the default.

### Other ways to fill the table

A projection-only screen also tested an inclusive prefix scan, an
independent SIMD reduction for the counts, shared scale-header
shuffles, and a reversed Gaussian table with adjacent native groups
per lane. A fifth variant, Prime, cached the three cumulative counts
and an exception bit in four bytes per row after the matrix. It skips
the final-lane shuffle and most tag loads. A low scale alone is
ambiguous in 201 of 258,048 selected rows, with 1,308 untagged low
codes. The exception bit restores the block-tag check there. All
24,772,608 reconstructed IDs and all row counts matched Wide.

All nine decoders, including the Paired control, matched on both
fixture sets. Each of the eight fixtures checked 73,728 FP32 results
and 2,359,296 lane partials per decoder. The eight timed modes also
matched Mantissa on all 368,640 captured projection outputs. None of
the 24 timing windows qualified. The highest valid clock was
1268.79 MHz. Prime subsequently entered the reference runner below.
The other four variants remain projection experiments.

Rebuild the reference tools with the current Metal sources. Use the same
trial directory and input files as in the preceding experiments. Recheck
both parity and speed when the model, selection, graph, Metal compiler
or device changes.

```sh
DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 180 8500 spec \
  scripts/dory2_reference/g32_split_metal_spec.cr --link-flags "$LINK"
scripts/run_safe.sh build/g32_compare 540 19600 --fold 64 build/g32 \
  test{4,5,6,3}.ids math.ids newcode.ids story.ids prose.ids
scripts/run_safe.sh build/g32_generate 180 9300 build/g32 fold newcode.ids 161
```

## G32 Prime on the two-pass Metal graph

The reference runner accepts `prime` for the frozen selection and
`prime_all` for all 23 FFN up matrices. The former installs 21 matrices
and dispatches Prime 30 times per token across both passes. Other
projections retain their native weights. The production runtime does
not import the trial hooks.

### Cost and indexing

Fold obtains the three Gaussian counts from lane 31 of each SIMD group.
Prime computes cumulative counts at pack time. It keeps Dense's 1,728-byte
row stride and appends one little-endian word per row **after the entire
matrix**. The four bytes are an exception flag, the Gaussian count through
group 31, the count through group 63 and the total through group 95.
The kernel locates the words using twice the number of threadgroups in
the row dimension. A dispatch must cover the whole packed row range,
with two rows per threadgroup. The full graph uses 6,144 such groups.

The prefix scan still counts Gaussian groups preceding each lane within
each 32-group plane. Adding the upper three metadata bytes supplies the
plane offsets and the total. No field can exceed 96. Prime drops the
final-lane shuffle and keeps the SIMD barrier before reading the table.
For a row with an untagged scale below eight, each lane also inspects
the original block signs. Omitting those checks would misclassify
linear groups in 201 of 258,048 selected rows.

| Selected FFN up weights | Dense or Fold | Prime |
| --- | ---: | ---: |
| Resident bytes for 21 matrices | 445,906,944 | 446,939,136 |
| Packed bytes across 30 visits per token | 637,009,920 | 638,484,480 |
| Static threadgroup bytes | 768 | 768 |

The extra 1,008 KiB of resident data increases packed size by 0.2315%.
The table counts each visited row once. Cache behavior and repeated
reads determine actual device traffic.

### Parity checks

An independent CPU decoder checked all 27,131,904 groups of the 23
matrices against Split, including 204 exception rows. The selected
matrix bytes and appended words reproduced the projection prototype.
The Metal tests compared raw table entries on 386 rows, lane partials
and final outputs. Separate dispatches at widths 2, 6, 32 and 98 tested
the metadata base address and untouched output guards. Flipping a bit
of the middle descriptor in a separate Prime build caused a mismatch
at row 0, entry 21.

Prime, Dense and Fold matched the archived 161 greedy predictions on
each of code and story. Their full 131,072-element FP32 logit vectors
were byte-identical at all 322 positions. The all-matrix variants
also matched all 32 generated IDs on a prose prompt.

On the eight frozen prompts, Prime and Dense matched every predicted
ID and every FP32 row digest. Their per-prompt scores reproduced the
prior Fold run. The BF16 teacher supplied 64 positions per prompt.
The native model matched more top choices on three prompts, tied on
two and matched fewer on three.

Four additional prompts were written after freezing the selection. They
cover SQL timestamp gaps, a pendulum, a ferry timetable and a mystery
opening. Each contributed 64 further BF16 positions with the same chat
template and thinking disabled. Prime again matched Dense on every
prediction and full FP32 row digest.

| BF16 reference set | Q4_K_M top-1 | Prime top-1 | Q4_K_M mean KL | Prime mean KL |
| --- | ---: | ---: | ---: | ---: |
| Eight frozen prompts | 461/512 | 464/512 | 0.03884886 | 0.03729508 |
| Four fresh prompts | 236/256 | 238/256 | 0.02612514 | 0.02660023 |

Prime reduced mean KL by 4.00% on the frozen set. On the fresh set,
mean KL increased by 1.82%. Prime gained one top choice each on the
ferry and postcard prompts. SQL and the pendulum had unchanged top-1
counts and higher KL. This supports preservation of Dense's predictions
on these inputs. A general accuracy gain over Q4_K_M remains unproven.

### Full-graph timing protocol

Each series rotated mode order over three repeats after warmup, using
an exclusive Metal lease. Before launch and each measured attempt the
runner required three fresh device readings at or below 10% GPU load.
CPU load did not gate execution. Rank only the fastest repeat per mode
and series satisfying all three limits, with no rounding before admission.
The active clock must reach 1370 MHz, sample coverage 70% and GPU busy
time 70%. A second calculation from raw frequency-state residency
checked the clock, coverage and busy time.

The projection harness compared all 368,640 FP32 outputs to Mantissa.
The graph used greedy decoding without drafting on a code prompt, with
prefill and the first prediction outside the timer. It checked all 57
IDs, the final FP32 vector and per-matrix visits for each run. The second
three-way series reversed the order within each rotation. A third series
added Q4_K_M and increased the fixed pause to 8.2 seconds. The final
graph and projection repeats used reversed rotations with the same
8.2-second pause. Each graph repeat timed 56 decode steps.

| Series | Admitted attempts | Highest valid active MHz | Missing clock windows |
| --- | ---: | ---: | ---: |
| Projection prototype | 0/12 | 1229.50 | 0 |
| Exported projections | 0/12 | 1301.68 | 1 |
| Prime, Dense, Fold | 0/9 | 1286.85 | 1 |
| Reversed rotation | 0/9 | 1310.03 | 1 |
| G32 and Q4_K_M | 4/12 | 1384.70 | 0 |
| All four graph modes, reversed | 0/12 | 1341.20 | 1 |
| Exported projections, reversed | 0/12 | 1354.65 | 0 |

The first four-way graph series admitted one repeat per mode. All
four modes generated the same 57 IDs.

| Graph mode | Best of 3, tokens/s | Active MHz | GPU busy | Repeat |
| --- | ---: | ---: | ---: | ---: |
| Q4_K_M | 56.991 | 1372.02 | 77.4% | 2 |
| Dense | 56.303 | 1384.70 | 91.1% | 2 |
| Fold | 56.261 | 1372.76 | 73.2% | 3 |
| Prime | 51.839 | 1374.99 | 78.8% | 3 |

Prime trailed Dense by 7.93% and Fold by 7.86% in this series. The
1.5295 ms per-token gap to Dense would require an extra 50.98 µs per
selected projection if it came entirely from FFN up. The graph timer
also includes the rest of the model and host scheduling.

The reversed series produced no qualifying repeat. None of the 36
projection runs reached the admission threshold, so these measurements
cannot attribute the gap to the kernel. No qualifying graph run reached
90 tokens/s. Keep Prime opt-in and native Q4_K_M as the default.

Rebuild the reference tools after changing the Metal sources. Use the
same trial directory as for Dense. Recheck parity and repeat the timing
series after changes to the device, compiler, weights, selection or graph.

```sh
scripts/run_safe.sh "$(command -v crystal)" 240 7900 spec \
  scripts/dory2_reference/g32_{split,compact,header,prime}_spec.cr
DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 180 8500 spec \
  scripts/dory2_reference/g32_split_metal_spec.cr --link-flags "$LINK"
scripts/run_safe.sh build/g32_compare 540 19600 --prime 64 build/g32 \
  test{4,5,6,3}.ids math.ids newcode.ids story.ids prose.ids
scripts/run_safe.sh build/g32_generate 180 9300 build/g32 prime newcode.ids 161
scripts/run_safe.sh build/g32_generate 180 9300 build/g32 prime_all prose.ids 32
```

## G32 Stripe on the two-pass Metal graph

The reference runner accepts `stripe`, `stripe_all` and `g32_compare --stripe`.
Stripe repacks the same validated G32 payloads at load time. The default
selection replaces 21 physical FFN up matrices, visited 30 times across
the two loops. The all-matrix trial replaces all 23. The stored weights,
selection and default Q4_K_M inference path are unchanged.

### Addressing and footprint

Each row begins with the original 48-byte scale header. Six waves of
16 groups follow in the same stable partition used by Mantissa. A pair
of SIMD lanes owns one slot and processes its two halves. For slot
`s`, the aligned 16-byte record at `48 + 16s` supplies metadata for
groups `s + 16w` for waves 0 through 5. The first six little-endian
16-bit words contain a 12-bit descriptor and the low four bits of the
original group index. The last 32-bit word holds six 3-bit upper parts
and the linear count starting at bit 18. The 1,536 code bytes start
at offset 304. The two SIMD groups of a 64-thread block each read
their own row, with no shared ID table or barrier.

A Gaussian tail can start partway through a wave. Keeping each lane
on its physical slot lets it reuse the record for later waves. Shuffle
the completed term to its original lane before accumulating so that
the sequence of FP32 additions is preserved.

| Layout | Bytes per row | 21 selected matrices | 30 matrix visits per token |
| --- | ---: | ---: | ---: |
| Dense | 1,728 | 445,906,944 | 637,009,920 |
| Stripe | 1,840 | 474,808,320 | 678,297,600 |
| Mantissa | 1,872 | 483,065,856 | 690,094,080 |

Stripe saves 8,257,536 resident bytes and 11,796,480 logical bytes
per generated token relative to Mantissa. Its rows are still 6.48%
larger than Dense. The totals count weight extents only. Cache hits,
duplicate lane loads, partial reads and unrelated traffic can all change
external memory traffic.

### Compute occupancy and dispatch geometry

The projection probe rotated through the 30 selected matrix visits
using captured inputs. Each arm had to match all 368,640 Mantissa
outputs byte for byte. Compare only the fastest eligible repeat per
arm within a series under the Prime timing protocol above.

| SIMD groups per Dense block | Static shared bytes | Best µs per projection | Active MHz |
| ---: | ---: | ---: | ---: |
| 1 | 384 | 99.351 | 1387.29 |
| 2 | 768 | 92.535 | 1384.85 |
| 4 | 1,536 | 93.184 | 1378.98 |
| 8 | 3,072 | 93.316 | 1378.60 |

Fourteen of fifteen windows qualified in this series, including
Mantissa at 88.946 µs and 1379.39 MHz. Keep two SIMD groups per block.
The small difference between two and four groups does not establish
a reproducible advantage.

A separate Metal System Trace sampled device-wide counters across
four rings. After trimming 60 ms from each end, require at least 95%
coverage per ring, counting adjacent samples less than 250 µs apart.
Dense at two groups showed 28.90–29.25% Compute Occupancy and
57.14–57.87% ALU Utilization. Eight groups gave 28.86–29.49% and
57.16–58.44% respectively. One group lowered occupancy to 23.18–24.73%.
These counters describe the instrumented projection phases only.
The indexed Stripe and Mantissa phases fell below the coverage cutoff,
so the capture cannot establish their relative occupancy. The GPU
read bandwidth counter returned zeros throughout. No DRAM bandwidth
or weight-specific traffic claim follows from this trace.

A longer three-mode trace failed the coverage check for every mode.
A two-mode trace with a final drain captured Mantissa at 98.75%
minimum coverage, with 29.30–29.66% Compute Occupancy and 54.48–55.39%
ALU Utilization. Indexed Stripe reached only 85.71% minimum coverage.
The two repeats leave the occupancy comparison open.

### Metadata load experiments

The installed Stripe kernel reads a full aligned record. Two additional
projection probes keep only the high ID bits and linear count live,
loading one 16-bit descriptor on demand. StripeWord uses the original
record layout. StripePlanes makes the 16 words of a wave contiguous.
Both increased the pipeline's maximum allowed threads per block from
832 to 896. This is a compiler limit. The dispatch still uses 64 threads.

None of the 15 repeats with 5.3-second pauses qualified. Reversing the
rotation with 8.9-second pauses admitted 9 of 15.

| Projection | Best µs | Active MHz | GPU busy |
| --- | ---: | ---: | ---: |
| Stripe | 88.209 | 1379.15 | 98.3% |
| Mantissa | 88.250 | 1381.17 | 100.0% |
| StripePlanes | 88.826 | 1376.05 | 98.8% |
| Dense | 92.171 | 1382.72 | 89.2% |
| StripeWord | 92.606 | 1375.28 | 90.3% |

Stripe used 4.30% less command time than Dense and 0.046% less
than Mantissa. Treat the latter result as a tie. Keep both narrow-load
variants out of the graph. A separate pipelined Dense load experiment
lowered the thread limit to 576 and only one of 15 attempts qualified
across that series. The earlier direct-index prototype series admitted
zero of 12. Neither series supports a ranking.

### Payload and numerical checks

The projection probe used a separate packer. Its 474,808,320 bytes
matched the Crystal packer for every selected matrix. The CPU spec
decodes descriptors, indices and nibbles against the original native
blocks for every linear count from 0 to 96. The old Metal fixture had
forced some Gaussian groups to be linear while testing untagged low
codes. The fixture now uses blocks that were already linear and checks
the resulting counts before dispatch. The GPU scatter test covers
all boundaries and non-sequential entry requests.

On two sets of four projection fixtures, Stripe and both narrow-load
experiments matched Paired on 18,874,368 FP32 lane partials and 589,824
outputs per decoder. A deliberately damaged high index bit produced
2,358,336 mismatches in the first 2,359,296 partials. All 26 layout,
30 adjacent CPU and 10 Metal test examples passed.

The two-pass full graph matched Dense and Mantissa on every FP32 logit
of two 161-prediction greedy replays. The 23-matrix modes agreed on
32 prose IDs. With 21 matrices selected, Stripe and Mantissa also
matched on every prediction and full-logit fingerprint below.

| BF16 teacher positions | Q4_K_M top-1 | Stripe top-1 | Q4_K_M mean KL | Stripe mean KL |
| --- | ---: | ---: | ---: | ---: |
| Eight prompts | 461/512 | 464/512 | 0.03884886 | 0.03729508 |
| Four additional prompts | 236/256 | 238/256 | 0.02612514 | 0.02660023 |

The additional prompts were already used to check Prime. Both sets
reproduce the existing G32 scores. Relative to Q4_K_M, top-1 agreement
improved on both sets while mean KL fell 4.00% on the first and rose
1.82% on the second. This leaves a broader quality advantage unproven.

### Full-graph comparison on M2 Max

Use the clock, coverage and activity gates described for Prime above.
Each measured repeat processed 56 greedy decode steps without drafting.
All four modes returned the same 57 IDs, including the first prediction
from prefill. Each repeat also checked its final FP32 vector and the
per-matrix visit counts. Warmup and prefill were outside the timer.

The initial series admitted one of 12 attempts, Mantissa at 56.348
tokens/s and 1373.10 MHz. The reversed series with seven-second pauses
admitted zero of 12. The following series used 10.8-second pauses
with a fresh GPU idle check after each pause.

| Graph mode | Forward, tokens/s | Active MHz | GPU busy | Reversed, tokens/s | Active MHz | GPU busy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stripe | 75.737 | 1398.00 | 100.0% | 57.483 | 1372.16 | 79.5% |
| Dense | 57.824 | 1389.67 | 79.5% | 75.027 | 1389.57 | 98.9% |
| Mantissa | 73.611 | 1372.35 | 97.2% | — | — | — |
| Q4_K_M | 81.300 | 1393.55 | 100.0% | 59.701 | 1388.64 | 75.5% |

Nine of 12 forward attempts and eight of 12 reversed attempts passed.
No reversed Mantissa window qualified. Stripe led Mantissa by 2.89% in
the forward series, where it trailed Q4_K_M by 6.84%. Its ranking
against Dense changed sign on reversal. Busy fractions also varied
substantially within the accepted clock band. The nearly tied Stripe
and Mantissa projection times cannot explain the graph spread.

The best Stripe result in that series needs a reduction from 13.204 to below
11.111 ms per token to exceed 90 tokens/s. The confirmed saving over
Mantissa is storage. Keep Stripe opt-in and native Q4_K_M as the
default. The [command trace](#queued-metal-command-timing-for-g32) below
separates GPU command time from gaps in the same full-graph run.

Rebuild the opt-in tools after editing Metal sources. Use the same
frozen trial directory as for Dense. Repeat the checks on changes
to the compiler, device, graph, selection or weights.

```sh
scripts/run_safe.sh "$(command -v crystal)" 240 7900 spec \
  scripts/dory2_reference/g32_{split,compact,header,prime,stripe}_spec.cr
DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 180 8500 spec \
  scripts/dory2_reference/g32_split_metal_spec.cr --link-flags "$LINK"
scripts/run_safe.sh build/g32_compare 540 19600 --stripe 64 build/g32 \
  test{4,5,6,3}.ids math.ids newcode.ids story.ids prose.ids
scripts/run_safe.sh build/g32_generate 180 9300 build/g32 stripe newcode.ids 161
scripts/run_safe.sh build/g32_generate 180 9300 build/g32 stripe_all prose.ids 32
```

### Terminal FFN visit accounting

The 512-position reference tools use one default quantized append
followed by single-token steps. Only the last MLP can omit rows. On
a 128-token prompt followed by one step, Stripe and Mantissa both
executed 65 rows at layer 51. The old diagnostic expected 129 and
aborted. The checker now receives the prompt length and subtracts
only rows that the terminal MLP skips. This covers both a final
aligned tile and the intermediate command of a split prompt. Other
layers and queued decode steps retain their original counts.

The two modes matched on the original two-ID generation and on one
teacher row each for prompt lengths 127, 128, 129, 256, 257, 320,
384, 511 and 512. Removing one counted row at layer 51 or layer 3
still triggered an error. Both 161-prediction greedy replays retained
all FP32 logits. Run the boundary spec with the same link flags as
the Metal test. Recheck this accounting if the default chunking,
terminal cropping or context bound changes.

```sh
scripts/run_safe.sh "$(command -v crystal)" 180 8000 spec \
  scripts/dory2_reference/g32_visits_spec.cr --link-flags "$LINK"
```

## Queued Metal command timing for G32

The opt-in `profile_g32_commands` executable measures a complete call
to `QueuedSession#greedy` on the two-pass graph. It preserves the normal
one-command lookahead, submission order and completion waits. The
single-threaded capture is scoped to the timed call. Only the reference
executable loads the overrides. Production inference, model weights,
Metal kernels and the Q4_K_M default are unchanged.

Each measured run resets the session and appends the 50-token prompt before
the timer. The first prediction comes from prefill. The next 56 tokens
are timed, with no drafting. The driver verifies position and matrix
visit counts. All 57 IDs and the last 131,072 FP32 logits must match
the untraced warmup. Stripe, Dense and Mantissa share a reference.
Native Q4_K_M has its own. `plain` uses the Stripe session with capture
off. A stop token invalidates the run.

Each JSON row has raw monotonic bounds for the clock sampler and raw
uptime bounds for Metal's Mach timestamps. Compare durations across
these clocks, never absolute epochs. After the last wait the driver
checks the sum against the session counter, merges overlapping GPU
intervals and splits wall time into the leading interval, GPU union,
internal gaps and trailing interval. Apple defines
[GPUStartTime](https://developer.apple.com/documentation/metal/mtlcommandbuffer/gpustarttime)
as the start of GPU execution. The separate
[driver scheduling interval](https://developer.apple.com/documentation/metal/mtlcommandbuffer/kernelstarttime)
can overlap other work. Never add it to the wall-time breakdown.
Command coverage alone cannot establish shader occupancy or DRAM
bandwidth.

For a gap after a command, compare the next commit's host bounds to
the end of all preceding GPU work. If commit already returned, a
late host submission cannot explain the gap. If commit began later,
the time up to that call, capped by the gap, gives a lower bound on
submission delay. Leave straddling calls unclassified. A separate
eight-step control slept for 90 ms before the third submission. The
trace recovered 87.206 ms between the second GPU end and the start of
that commit, with 87.940 ms of internal gaps in all.

### M2 Max full-graph timing

Each series uses one unranked warmup per arm and three timed rotations
with 10.8 seconds of rest before each measured repeat. A fresh guard
requires three device-load readings at or below 10% before launch and
again before each measured trial. Retain the fastest full wall-time
window per arm and series at unrounded active frequency of at least
1370 MHz, telemetry coverage of at least 70% and GPU busy time of at
least 70%. A dash means that no window passed. A preliminary reverse
series mutated the initial arm list at zero rotation. The order check
rejected that entire series. The corrected driver reverses a copy.

The first three series kept four independent sets of weights and
sessions alive. The consecutive series put untraced Stripe immediately before
traced Stripe on the same session in each measured rotation, with the
usual rest and guard. The last two series each used a separate process
with one owner. Parentheses count all admitted attempts in each series.
The last three columns are in milliseconds.

| Series | Path | Tokens/s | Active MHz | Busy | Lead | GPU union | Gaps |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Forward (8/12) | Stripe | 57.122 | 1386.62 | 70.8% | 271.004 | 709.189 | 0.029 |
| Forward (8/12) | Dense | 55.290 | 1383.04 | 74.9% | 291.662 | 719.847 | 0.029 |
| Forward (8/12) | Mantissa | 56.632 | 1388.12 | 71.4% | 283.058 | 705.634 | 0.026 |
| Forward (8/12) | Q4_K_M | 59.801 | 1389.19 | 71.6% | 271.159 | 665.096 | 0.028 |
| Reverse (5/12) | Stripe | 56.816 | 1384.56 | 75.3% | 276.007 | 709.434 | 0.029 |
| Reverse (5/12) | Dense | — | — | — | — | — | — |
| Reverse (5/12) | Mantissa | 56.127 | 1373.17 | 78.0% | 280.809 | 716.768 | 0.032 |
| Reverse (5/12) | Q4_K_M | 59.039 | 1379.93 | 73.4% | 280.875 | 667.385 | 0.030 |
| Consecutive Stripe (8/15) | Stripe untraced | 51.496 | 1386.84 | 73.2% | n/a | n/a | n/a |
| Consecutive Stripe (8/15) | Stripe | 74.856 | 1397.64 | 99.2% | 43.477 | 704.492 | 0.026 |
| Consecutive Stripe (8/15) | Dense | 58.527 | 1386.59 | 78.3% | 238.962 | 716.469 | 0.027 |
| Consecutive Stripe (8/15) | Mantissa | 58.302 | 1390.20 | 78.8% | 264.474 | 695.896 | 0.026 |
| Consecutive Stripe (8/15) | Q4_K_M | 60.662 | 1382.64 | 77.5% | 249.534 | 670.762 | 2.644 |
| Stripe alone (6/6) | Stripe untraced | 77.829 | 1398.00 | 100.0% | n/a | n/a | n/a |
| Stripe alone (6/6) | Stripe | 78.036 | 1398.00 | 100.0% | 16.714 | 700.736 | 0.028 |
| Native alone (3/3) | Q4_K_M | 82.557 | 1398.00 | 100.0% | 16.885 | 661.188 | 0.026 |

In the forward and corrected reverse Stripe winners, all 55 successors
were committed before the preceding GPU work ended. In reverse, the
first commit returned 1.265 ms into the call. Another 274.742 ms passed
before GPU execution, close to 274.209 ms of first-command driver
scheduling. The trace localizes the delay without identifying its cause.
Other attempts did have late submissions, including two in one rejected
window with at least 68 ms of submission delay.

The consecutive Stripe winner started in 43.477 ms with all four
owners still loaded. The other two same-session repetitions had more
than 380 ms of lead time and failed the admission filters. Consequently,
neither the owner count nor immediate reuse determines the start delay.
This comparison cannot establish a kernel speedup.

With only Stripe loaded, the best trace spent 16.714 ms before the
first command, including 15.994 ms after commit returned. Scheduling
took 15.450 ms. The untraced control was within 0.3% in wall throughput.
The 700.736 ms GPU union alone costs 12.513 ms per token. Even with
zero overhead outside the commands, GPU time must fall by a further
1.402 ms per token (11.2%) to reach 90 tokens/s. Profile the commands
before deepening the queue. Control the set of loaded sessions in
future comparisons.

Both single-owner winners ran at 1398 MHz. Their leading intervals
were within 0.2 ms of each other. Stripe took 39.302 ms longer on the
wall clock, with 39.548 ms more GPU execution over 56 steps. This
difference is inside the commands, about 0.706 ms per token. These
separate series do not isolate any particular shader.

Across the five series, 30 of 48 measured calls passed the timing gates.
The 42 traced calls yielded 2,352 commands. All 715 transitions in the
traced winners had a successor committed ahead of time.

All timed calls matched the archived prediction IDs. The final FP32
vector agreed across G32 paths and the untraced control. Native matched
its separate archived vector. This tests the measurement path on one
prompt. The earlier teacher-quality limitations still apply.

### Repeating the command trace

Use the same frozen G32 trial directory and `DORY2_Q4_GGUF` as for
Stripe. Rebuild after changing driver, bridge or Metal sources.
The executable emits one JSON row per call, including warmup at
`rep = 0`. For a ranked measurement launch under the GPU guard,
set `DORY2_G32_GUARD` to a Python script that exits nonzero if three
fresh idle samples are unavailable, and collect `gpu_clock.observe()`
over the process. Apply `gpu_clock.summarize` with the monotonic
bounds converted to milliseconds and `include_utilization=True`.
Bare driver invocations supply timelines only.

```sh
scripts/run_safe.sh "$(command -v crystal)" 180 8000 spec \
  scripts/dory2_reference/g32_command_{capture,spans}_spec.cr --link-flags "$LINK"
scripts/run_safe.sh "$(command -v crystal)" 240 9000 build --release \
  scripts/dory2_reference/profile_g32_commands.cr --link-flags "$LINK" \
  -o build/profile_g32_commands
scripts/run_safe.sh build/profile_g32_commands 590 16384 \
  build/g32 newcode.ids 56 3 10800 stripe,dense,mantissa,base reverse
scripts/run_safe.sh build/profile_g32_commands 590 16384 \
  build/g32 newcode.ids 56 3 10800 stripe,plain forward
```

Repeat the controls when the hardware, graph, prompt, layout selection,
compiler, Metal driver or set of simultaneously loaded sessions changes.

## FFN and GDP inside queued Metal commands

[profile_g32_stages.cr](../scripts/dory2_reference/profile_g32_stages.cr)
measures full L=2 greedy decode with one resident model per process. The
[labels](../scripts/dory2_reference/g32_stage_labels.cr) follow logical
layers and operations, since the same Q4 projection kernel also runs
outside GDP. Each measured step retains its normal command buffer,
GPU argmax and one-successor queue. Only the diagnostic build splits the
encoder. It records both the pass counters and the parent command timeline.

Allocating a Metal counter buffer for every step failed at 56 steps.
The [capture](../scripts/dory2_reference/g32_stage_capture.cr) uses two
slots. Before recycling a slot it checks that the old command's existing
wait succeeded and resolves its samples into step-specific CPU storage.
The last slots are read after generation. This adds no command waits.
The clock scale comes from two [paired Metal timestamps](https://developer.apple.com/documentation/metal/converting-gpu-timestamps-into-cpu-time)
outside the measured interval. Reject missing samples, invalid layer
sequences, CPU clock disagreement and serial pass totals that exceed
their own GPU command duration beyond rounding tolerance.

### Matched stage timings on M2 Max

Each process ran one uninstrumented warmup and three repetitions after
a 10.8 s rest apiece. The idle guard required three fresh GPU utilization
samples at or below 10% before launch and each repetition. No CPU gate.
Rank the fastest complete greedy call with unrounded active GPU frequency
at least 1370 MHz, clock coverage at least 70% and GPU busy time at least
70%. Use that one window for every stage. The second series reversed all
six launches and repeated the routing checks with the final driver.

The machine reported 0–1% GPU load at the idle checks. Of 36 measured
calls across 12 separate processes, 34 passed the timing gates. The other
two had insufficient clock data. The 50-token code prompt and 56 timed
steps were identical in every call. Only the unsplit command traces below
measure throughput. Neither model used drafting.

| Series | Owner | Tokens/s | Active MHz | Wall ms/step | GPU ms/step |
| --- | --- | ---: | ---: | ---: | ---: |
| First | Q4_K_M | 84.668 | 1398 | 11.8108 | 11.5213 |
| First | Stripe | 79.787 | 1398 | 12.5334 | 12.2194 |
| Reverse | Q4_K_M | 82.562 | 1398 | 12.1121 | 11.7814 |
| Reverse | Stripe | 77.791 | 1398 | 12.8549 | 12.3988 |

In the fastest Stripe run, all 55 successors were committed before the
previous GPU command finished. Reaching 90 tokens/s requires saving
1.4223 ms per token on the wall clock. Even eliminating all time outside
the GPU commands leaves 1.1083 ms to save. Matching the native FFN up
cost alone would still leave work on the common path, particularly the
34 grouped GDP input projections.

The table gives **sampled milliseconds per generated token**. Grouped
mode merges contiguous dispatches for the same logical layer and stage
(291 passes). Fine mode samples each of 587 dispatches separately.
The last column includes embeddings, the head, attention, adapters,
normalization, loop transitions and standalone residual updates.

| Series | Sampling | Owner | FFN up | FFN down | GDP inputs | GDP core | GDP output | Other |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First | Grouped | Q4_K_M | 2.2261 | 2.5912 | 3.0246 | 0.5823 | 0.7816 | 3.0494 |
| First | Grouped | Stripe | 2.9479 | 2.5954 | 3.0236 | 0.5845 | 0.7802 | 3.0565 |
| First | Fine | Q4_K_M | 2.2192 | 2.6353 | 3.0163 | 0.6700 | 0.7782 | 3.3176 |
| First | Fine | Stripe | 2.9514 | 2.6364 | 3.0209 | 0.6744 | 0.7857 | 3.3472 |
| Reverse | Grouped | Q4_K_M | 2.2054 | 2.5854 | 2.9986 | 0.5797 | 0.7796 | 3.0453 |
| Reverse | Grouped | Stripe | 2.9418 | 2.5838 | 2.9872 | 0.5788 | 0.7753 | 3.0543 |
| Reverse | Fine | Q4_K_M | 2.2297 | 2.6354 | 3.0188 | 0.6746 | 0.7818 | 3.3251 |
| Reverse | Fine | Stripe | 2.9499 | 2.6342 | 3.0130 | 0.6749 | 0.7801 | 3.3358 |

All eight sampled winners ran at 1398 MHz. On the 30 FFN-up visits to
the 21 converted matrices, Stripe took **23.99–24.53 µs more per visit**
than Q4_K_M. The three visits to unchanged matrices differed by at most
0.51 µs per visit. In the reverse grouped run, the two recurrent passes
contributed 0.2210 and 0.2202 ms to the difference. Across both orders
and both granularities, FFN up cost an extra 0.720–0.737 ms per step.
FFN down differed by at most 0.005 ms and total GDP by at most 0.017 ms.

The first fine Stripe window spent 1.697 ms on 17 grouped GDP input
projections with a Q6_K V and 1.324 ms on the other 17. Each GDP core
ran convolution with fused Q/K normalization, the previous-bank delta
kernel and a parallel post step. Of 33 FFN-down visits, all 26 Q6_K
and five Q4_K visits used a mask then sparse compute. Twenty Q6_K
visits fused the residual and cost 1.7685 ms in the compute kernel alone.
Only two Q4_K visits used dense down. Check the actual plan again if
memory pressure changes the optional sparse cache.

Splitting the encoder increased GPU command time by 13.54–16.46% in
grouped mode and 33.35–40.03% in fine mode relative to the corresponding
unsplit winners. In the reverse fine run the sampled Stripe excess was
0.7226 ms per token, while the GPU command difference was just 0.0371 ms.
Pass totals omit boundary work and gaps. They locate the extra work in
the sampled decoder but cannot predict an exact unsplit speedup. Keep
the raw times and compare future optimizations in unsplit controls.

Each trajectory matched the 57 archived predictions (including the
prediction from prefill), with identical IDs across owners on this prompt.
Every variant retained its own warmup's final 131072 FP32 logits byte
for byte. This is a profiler parity check on one trajectory. The earlier
[Stripe teacher comparison](#payload-and-numerical-checks) still gives
702/768 versus 697/768 BF16 top choices, with 1.82% higher mean KL on
the four additional prompts. No model default changes.

### Repeating the stage profile

Use the same link flags, model, frozen selection, prompt and timing guard
as the [command trace](#repeating-the-command-trace). Run each invocation
separately under the GPU monitor. The driver alone has no frequency gate.

```sh
xcrun clang++ -std=c++17 -fobjc-arc -O2 -Wall -Wextra -c \
  scripts/dory2_reference/profile_graph.mm -o build/dory2_counters.o
scripts/run_safe.sh "$(command -v crystal)" 240 9000 build --release \
  scripts/dory2_reference/profile_g32_stages.cr \
  --link-flags "$LINK $PWD/build/dory2_counters.o" -o build/profile_g32_stages
scripts/run_safe.sh "$(command -v crystal)" 170 7800 spec \
  scripts/dory2_reference/{g32_command_capture,g32_command_spans,g32_stage_clock,g32_stage_labels,g32_visits,g32_stripe}_spec.cr \
  --link-flags "$LINK"
for arm in base stripe; do
  scripts/run_safe.sh build/profile_g32_commands 590 16384 \
    build/g32 newcode.ids 56 3 10800 "$arm" forward
  for scope in grouped fine; do
    scripts/run_safe.sh build/profile_g32_stages 590 16384 \
      build/g32 newcode.ids 56 3 10800 "$arm" "$scope"
  done
done
```

The JSON report contains raw per-command ticks, plan indices, both clock
anchors, stage totals, dispatch counts and calibrated milliseconds per
step. Each plan entry gives stage, logical layer, distinct pipeline names
in first-use order and dispatch count. Repeat timing and parity after
changing the prompt, layer selection, loaded owners, sparse cache,
graph, Metal driver, compiler or hardware.

## Isolated FFN up and GDP input experiments

[bench_projections.py](../scripts/dory2_reference/bench_projections.py)
can now run each projection in a separate process. In this mode only the
requested pipeline is compiled. Before ranking, the driver compares a
SHA-256 digest of every warmup FP32 output in layer and binding order.
Each process resets the outputs to NaNs before every window and compares
all subsequent words to its own finite, nonconstant warmup. A missing
write, truncated series, different digest or failing process invalidates
the comparison.

Stripe always uses this mode. The runner checks the frozen selection,
visits all 21 selected matrices in their 30 logical positions, and binds
a different captured input row for each visit. The capture directory
contains `routes.txt` with one `physical_id visit_index` pair per line in
logical order (zero-based) and `x.bin` with exactly 30 contiguous rows of
3072 FP32 values. The candidate is a complete Metal source exporting
`dory2_g32_stripe_up` with unchanged bindings and grid. GDP accepts a
replacement `gdp_q4_decode.metal` or a complete kernels directory.
The `q6` case uses Q6_K for V and Q4_K for the other five projections.

Use the model and link flags from the [command trace](#repeating-the-command-trace).
The Python driver obtains the idle samples and clocks. Direct invocation
of the Crystal executable skips those checks.

```sh
scripts/run_safe.sh "$(command -v crystal)" 240 9000 build --release \
  scripts/dory2_reference/profile_projections.cr --link-flags "$LINK" \
  -o build/dory2_projections
python3 -B scripts/dory2_reference/bench_projections.py \
  build/dory2_projections stripe "$UP_SOURCE" --stripe-data build/g32 "$CAPTURES"
for mode in q4 q6; do
  python3 -B scripts/dory2_reference/bench_projections.py --isolated \
    build/dory2_projections "$mode" "$GDP_SOURCE"
done
python3 -B -m unittest discover -s scripts/dory2_reference -p bench_projections_test.py
```

With 100 uncommitted Stripe buffers, a sample of the M2 Max process showed
a semaphore wait inside Metal command buffer allocation. The runner
pre-encodes 25 buffers of 480 visits instead, preserving 12,000 calls.
Native modes retain 32 buffers of 384 calls. Each uses one buffer for
warmup. Require three fresh GPU readings at or below 10% before each
launch and window. Rank the fastest of three runs per process with
active frequency at least 1370 MHz, at least 70% clock coverage and
70% GPU busy time. There is no CPU load gate.

### Matched kernel measurements

Separate short probes used the same geometries and FP32 references.
The following series used 4,080 calls for Stripe, 4,608 for all-Q4 GDP
and 3,840 for mixed GDP. Each row shows the best qualifying time per
projection at its own active frequency. Compare within a shape and call
count only.

| Projection | Change | µs | MHz | Eligible |
| --- | --- | ---: | ---: | ---: |
| Stripe | Control | 87.883 | 1386.66 | 2/3 |
| Stripe | Shift descriptor and high ID bits each wave | 87.965 | 1391.21 | 3/3 |
| Stripe | Consume both halfwords in sequence | 88.640 | 1390.49 | 3/3 |
| Stripe | Shuffle packed scale pairs with fallback | — | — | 0/3 |
| GDP Q4 | Control | 72.775 | 1383.42 | 1/3 |
| GDP Q4 | Paired 16-byte Q4 loads | 72.766 | 1384.32 | 1/3 |
| GDP mixed | Control | 91.297 | 1381.92 | 1/3 |
| GDP mixed | Paired 16-byte Q4 suffix loads | 92.452 | 1388.56 | 2/3 |
| GDP mixed | Packed alternating bytes of Q6 scales | 91.022 | 1398.00 | 3/3 |

The paired reads changed direction on mixed GDP. With 5,760 calls they
took 93.821 µs at 1397.59 MHz versus 94.652 µs at 1397.47 MHz for the
control. At 3,840 calls they took 1.155 µs longer. The 0.275 µs lead
from packing Q6 scales came at a 16.08 MHz higher frequency. Even if
that lead held for all 17 mixed projections, it would save under 5 µs
per step. The rolling decoder showed no isolated gain. The paired-wave
decoder also reduced the compiled threadgroup limit from 832 to 768,
with the same 64 dispatched threads. This does not measure occupancy.

### Full graph and confirmation runs

All five variants ran individually on the unsplit L=2 graph. Each
process used one warmup and three timed 160-step greedy decodes of the
same code prompt, without drafting. The table uses the fastest admitted
window across processes per implementation and its own clock and GPU
time. The 25 qualifying windows out of 33 passed all three gates.

| Implementation | Eligible | Tokens/s | MHz | GPU ms/step |
| --- | ---: | ---: | ---: | ---: |
| Q4_K_M | 3/3 | 83.162 | 1398.00 | 11.8547 |
| Stripe | 7/9 | 81.658 | 1398.00 | 12.1864 |
| Stripe with rolling IDs | 5/6 | 81.764 | 1397.13 | 12.1644 |
| Stripe with paired waves | 3/3 | 80.300 | 1398.00 | 12.3948 |
| Stripe with packed scales | 1/3 | 79.333 | 1391.79 | 12.5408 |
| Stripe with paired GDP Q4 reads | 3/6 | 81.258 | 1389.14 | 12.2278 |
| Stripe with vector GDP Q6 scales | 3/3 | 81.043 | 1398.00 | 12.2633 |

The three Stripe controls peaked at 78.912, 80.485 and 81.658 tokens/s.
Their first-command lead varied from 9.41 to 40.07 ms. Rolling IDs beat
the best control by 0.13% but lost on repetition at 1398 MHz, reaching
81.343 tokens/s against 81.658. The best experimental window needed
12.2304 ms per token. Reaching 90 tokens/s requires saving 1.1193 ms,
including at least 1.0533 ms inside the GPU commands even if all other
overhead vanished.

The final isolated runner also measured the control and rolling decoder
at 86.477 and 86.584 µs (1394.72 and 1394.59 MHz). Paired reads took
71.312 µs at 1393.81 MHz against 70.968 µs at 1389.39 MHz for all-Q4.
On mixed GDP they took 90.537 µs against 89.901 µs, both at 1398 MHz.
All 18 repetitions in these three comparisons qualified. The probes
used row 21 of the first audit capture for Stripe and one deterministic
input for GDP. They do not reproduce the full graph's cache state.

In a second mixed GDP comparison, vector Q6 scale loads took 90.782 µs
at 1398 MHz versus 89.730 µs at 1393.94 MHz for scalar loads. This
reversed their small lead from the shorter probe.
The packed scale shuffle for Stripe qualified at the longer duration
and took 95.471 µs at 1393.41 MHz versus 86.811 µs at 1394.71 MHz for
the control. Keep the existing Stripe and grouped GDP kernels. None
of these changes showed a repeatable end-to-end improvement.

Each of the five separately built variants matched the original Stripe
trajectory on both the code and story prompts, including the prediction
from prefill. Each comparison covered 322 IDs and 42,205,184 FP32 logits
bit for bit. A deliberately damaged decoder failed on the warmup before
timing. This checks fidelity to Stripe on those inputs. The prior
[BF16 comparison](#payload-and-numerical-checks) found 702/768 matching
top choices for G32 and 697/768 for Q4_K_M, with 1.82% higher mean KL
for G32 on the four additional prompts. No new BF16 evaluation was run.
Recheck after any source, device, prompt, weight or selection change.

## G32 Palette on FFN up

The opt-in `palette` trial repacks the same verified G32 files as
[Stripe](#payload-and-numerical-checks). It keeps the two-loop selection,
weight values, group order and FP32 arithmetic. Use `palette_all` for all
23 matrices. The default remains native Q4_K_M.

### Packaging and reads

Each matrix starts with two 256-entry banks of little-endian 32-bit
words. Its 12,288 rows each contain 48 bytes of scale pairs, 16 one-byte
keys, 16 packed 12-byte records and the original 1,536 bytes of codes.
Each record carries the six descriptors and low four bits of each group
ID for one pair of lanes. Bank zero supplies the remaining 18 ID bits
and the linear count for slot zero. The other slots share bank one and
get the count by SIMD broadcast. The largest banks observed on the
selected matrices used 138 and 124 entries. On a 257th distinct word
in either bank, the loader logs the layer, discards the partial buffer
and repacks only that matrix as Stripe.

| Stored G32 FFN up bytes | Stripe | Palette |
| --- | ---: | ---: |
| Row excluding shared tables | 1,840 | 1,792 |
| One matrix including tables | 22,609,920 | 22,022,144 |
| 21 resident matrices | 474,808,320 | 462,465,024 |
| Sum over 30 matrix visits per decode step | 678,297,600 | 660,664,320 |

The 2.60% reduction applies to the selected buffers. The last row counts
each complete matrix once per visit. Actual memory traffic depends on
coalescing and reuse. Across 368,640 visited rows, counting every distinct
table address once per row gives a mean of 1,828.62 bytes including the
row body. With one lookup per slot and no reuse between slots the count
rises to 1,856 bytes. Neither model measures transactions. In separate
Metal System Traces all four GPU Read Bandwidth rings returned only zeros
for both layouts. The Stripe trace also missed the 95% coverage threshold.
The traces cannot establish a reduction in DRAM reads.

### M2 Max measurements and checks

The isolated projection probe used separate processes, a captured
3,072-element input for each visit, and 12,000 calls per timed repeat.
The initial Stripe series reached 86.957 µs at 1393.03 MHz. The
Palette prototype took 88.668 µs at 1395.28 MHz. A 1,744-byte mask
layout took 164.112 µs at 1397.97 MHz. In a separate confirmation run
the final Palette source took 90.086 µs at 1389.54 MHz. A deliberately
damaged decoder failed the warmup FP32 comparison before timing as
intended.

Each full-graph process ran one mode, one warmup and three repeats of
160 greedy decode steps on the code prompt. The timer excludes prefill
and includes queued command completion. No drafting was used. Require
three fresh GPU readings at or below 10% before launch and each timed
repeat, active frequency of at least 1370 MHz, clock coverage of at
least 70% and GPU busy time of at least 70%. Rank by the fastest
qualifying repeat. CPU load does not gate the launch.

| Mode | Best tokens/s | Active MHz | GPU busy |
| --- | ---: | ---: | ---: |
| Q4_K_M | 86.985 | 1398.00 | 100.0% |
| Stripe | 81.813 | 1398.00 | 100.0% |
| Palette | 80.982 | 1398.00 | 100.0% |

The Stripe series immediately following Palette peaked at 81.019 tokens/s
at 1398 MHz. The final pair with 9.8-second pauses admitted one of
three repeats each, 79.699 tokens/s at 1384.80 MHz for Palette and
80.429 at 1393.70 MHz for Stripe. One earlier Stripe process was
excluded entirely because clock samples arrived together during a
measurement. No measured gain justifies changing the default.

For scale, a proportional 2.60% saving on 30 isolated 86.957 µs projections
would save about 0.068 ms per step. Stripe needs over 1.11 ms to exceed
90 tokens/s. This estimate assumes the isolated projection cost carries
over to the graph.

All 21 resident payloads matched an independent repacker. Palette
matched Stripe on 322 greedy predictions and 42,205,184 FP32 logits
across the code and story replays. A scratch build limited each bank
to 125 entries, forcing only layer 38 back to Stripe. The same replay
and all 21 buffer comparisons passed with this mixed layout. With all
23 matrices enabled, the 32 prose IDs matched.

During the BF16 teacher rerun, Stripe and Palette agreed with each
other on every prediction and full-logit digest. On the
[same twelve prompts](#payload-and-numerical-checks),
both retained 702/768 teacher top choices versus 697/768 for Q4_K_M.
Mean KL fell from 0.03460762 to 0.03373013 overall, but rose 1.82%
on the four additional prompts. These results support lossless
repacking on the tested cases. Broader quality superiority remains open.

Rebuild the diagnostic executables after editing the Crystal or Metal
sources. Repeat on any change to weights, selection, prompt, graph,
compiler or device. Use the [clock and GPU guard procedure](#repeating-the-command-trace)
for speed comparisons. The raw executable alone does not qualify clocks.

```sh
scripts/run_safe.sh "$(command -v crystal)" 175 7900 spec \
  scripts/dory2_reference/g32_{stripe,split,compact,prime,header,visits}_spec.cr \
  --link-flags "$LINK"
DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 180 8500 spec \
  scripts/dory2_reference/g32_split_metal_spec.cr --link-flags "$LINK"
scripts/run_safe.sh build/g32_compare 540 19600 --palette 64 build/g32 \
  test{4,5,6,3}.ids math.ids newcode.ids story.ids prose.ids \
  gaps.ids pendulum.ids ferry.ids postcard.ids
scripts/run_safe.sh build/g32_generate 180 9300 build/g32 palette_all prose.ids 32
# Raw timelines only. Apply the idle and clock checks above before ranking.
for mode in base stripe palette; do
  scripts/run_safe.sh build/profile_g32_commands 590 16384 \
    build/g32 newcode.ids 160 3 6200 "$mode" forward
done
```

## Six linear waves on Stripe weights

The diagnostic modes `six` and `six_all` keep Stripe's 1,840-byte row,
validated packing, group order, two lanes per group and FP32 arithmetic.
They use a separate pipeline for the six possible waves of 16 groups.
Each whole linear wave runs under a SIMD-uniform condition. The low four
bits of the slot make its bound explicit to the compiler. A constant
wave number then determines the descriptor word and both shifts for
the group ID. The mixed and Gaussian waves still use the Stripe tail.
All 96 groups must be consumed exactly once. The control paths and
native GGUF default are unchanged.

### What the compiler can eliminate

The Metal frontend retained the unroll hint. On the M2 Max toolchain
(metalfe-32023.922.4), applying the same explicit AIR passes to both
shaders exposed six specialized bodies. Each still has five loads, two
scalar shuffles and eight float4 dot products. Two variable right shifts
and two integer selects per lane in a full wave became zero. This is an
IR experiment. The installed disassembler could not decode g14s, so we
have no measured AGX instruction count. The offline kernel text grew
from 4,312 to 8,364 bytes.

The table counts visited AIR instructions per lane from the merge of
the scale pair through the all-linear exit check. It includes PHIs,
loop setup, skipped-wave guards and branches. It excludes the common
prologue and the mixed and Gaussian tail. Each row is counted once
per visit over 30 real FFN up inputs.

| Full linear waves | Visited rows | Stripe | Six |
| ---: | ---: | ---: | ---: |
| 0 | 0 | 10 | 36 |
| 1 | 0 | 130 | 130 |
| 2 | 2 | 239 | 225 |
| 3 | 59 | 348 | 320 |
| 4 | 16,491 | 457 | 415 |
| 5 | 351,968 | 566 | 510 |
| 6 | 120 | 675 | 605 |

The weighted mean for this region fell from 561.12 to 505.75
instructions per lane (9.87%). A different mix, especially rows with
fewer than 16 linear groups, can change that result. The measured
capture contains no such rows. The Metal tests cover counts 0 through
96 and compare lane sums before reduction as well as activated outputs.

~~~sh
"$TOOLBIN/metal" -std=metal3.1 -fmetal-math-mode=safe -O3 -S -emit-llvm \
  "$SHADER" -o "$IR"
"$TOOLBIN/air-opt" -S \
  -passes='function(loop-unroll,instcombine,simplifycfg,early-cse)' \
  "$IR" -o "$CLEAN_IR"
~~~

The 30 captured projections contained 29,227,280 groups of 32 weights in
complete linear waves. Summing the modeled operations across 32 lanes
and dividing by that group count gives 226.48 for Stripe and 204.13 for
Six. This normalization includes the guards and counts vector operations
as single AIR instructions. It does not describe the cost of a Gaussian
group.

### M2 Max results

Each process ran one variant with a warmup and three repeats. Before
launch and each timed repeat the GPU had to report at most 10% busy
three times in a row. Rank only windows with at least 70% clock coverage,
70% GPU busy time and 1370 MHz active frequency before rounding.
The tests used no CPU load gate. Two exploratory repacking processes
were excluded because the sampler delivered multiple records together
near a measurement.

For each isolated repeat, 12,000 FFN up calls cycled through the 30
visits. The probe checked 368,640 FP32 outputs against frozen Stripe
results after warmup and each repeat. Corrupting the decoder failed
the warmup. The best Stripe GPU time was 87.670 µs at 1387.41 MHz.
The final Six source took 83.648 µs at 1389.78 MHz, a 4.59% reduction.
An earlier unroll probe took 83.149 µs at 1386.12 MHz. Its offline
compute section matched Six byte for byte. The explicitly expanded
inline variant took 88.668 µs at 1384.31 MHz. The byte-lane decoder took
96.395 µs at 1392.54 MHz despite its smaller full-wave AIR body.

The two-pass graph ran 160 greedy decode steps after a 50-token code
prompt. The timer excludes prefill and includes command completion.
There was no drafting. The table gives the best wall throughput in each
qualifying series without per-dispatch timestamps. The last column
counts all attempts. All listed winners had 100% GPU busy time.

| Mode | First series, tokens/s (MHz) | Second series, tokens/s (MHz) | Eligible repeats |
| --- | ---: | ---: | ---: |
| Q4_K_M | 85.925 (1398.00) | 85.950 (1398.00) | 6/6 |
| Stripe | 80.718 (1398.00) | 80.903 (1398.00) | 6/6 |
| Six | 80.771 (1398.00) | 80.553 (1384.91) | 5/9 |

A separate Six process between the two listed series had no qualifying
repeat. All three frequencies were below 1370 MHz. The replacement
used 7.5-second pauses instead of 6.75 seconds.

Six did not win the full graph. Comparing the fastest qualifying
calls, Six spent 5.19 ms less in GPU commands over 160 steps but waited
8.30 ms longer before the first command began. All 159 successors in
each call were committed in advance. The wall difference was 3.22 ms
over the entire run. This is too small to infer a stable regression
or a throughput gain. Even removing the time outside Six's commands
leaves 12.2645 ms per step, 1.1534 ms over the 90 tokens/s budget.

Separate per-dispatch profiles selected Stripe at 1388.28 MHz and Six
at 1398.00 MHz. The first 78 steps each used 587 dispatches. From
position 128, nine split/merge attention pairs replaced nine short
kernels, giving 596 dispatches per step. The validator checked all
selected and unselected FFN routes and rejected swapped decoders.
The 30 selected calls averaged 92.165 µs per visit for Stripe and
89.358 µs for Six, a difference of 0.0842 ms per step. The three
untouched calls averaged 66.460 and 66.207 µs. Counter overhead and
the clock difference limit attribution. These profiles are excluded
from throughput rankings.

Six preserved all 21 resident buffers and matched Stripe on all
42,205,184 FP32 logits from 322 greedy predictions on code and story.
The all-layer variant matched 32 prose IDs. In a fresh comparison on
[the twelve BF16 teacher prompts](#payload-and-numerical-checks),
all 768 Stripe and Six prediction IDs and logit digests agreed.
Both matched 702/768 teacher choices versus 697/768 for Q4_K_M.
Mean KL was 0.03373013 versus 0.03460762, 2.54% lower overall but
1.82% higher on the four extra prompts. This supports an aggregate
advantage on this sample. Six stays opt-in.

Rebuild the diagnostic executables for any source change and repeat
parity and timing after changes to the device, compiler, selection,
weights or prompts. Use the [GPU and clock checks](#repeating-the-command-trace)
around each process. These commands alone emit unqualified timings.

~~~sh
scripts/run_safe.sh "$(command -v crystal)" 175 7900 spec \
  scripts/dory2_reference/g32_{stripe,split,compact,prime,header,visits,command_capture,command_spans,stage_clock,stage_labels}_spec.cr \
  --link-flags "$LINK"
DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 180 8500 spec \
  scripts/dory2_reference/g32_split_metal_spec.cr --link-flags "$LINK"
scripts/run_safe.sh build/g32_compare 540 19600 --six 64 build/g32 \
  test{4,5,6,3}.ids math.ids newcode.ids story.ids prose.ids \
  gaps.ids pendulum.ids ferry.ids postcard.ids
scripts/run_safe.sh build/g32_generate 180 9300 build/g32 six_all prose.ids 32
for mode in base stripe six; do
  scripts/run_safe.sh build/profile_g32_commands 590 16384 \
    build/g32 newcode.ids 160 3 6750 "$mode" forward
done
for mode in stripe six; do
  scripts/run_safe.sh build/profile_g32_stages 590 16384 \
    build/g32 newcode.ids 160 3 6750 "$mode" fine
done
~~~

## Joint G32 FFN up and GDP input experiment

The two projections belong to different logical layers. Each layer
consumes the hidden state after its predecessor's residual and a new
normalization. A common 3072-element input width does not give them a
shared activation. The experiment changes the two decoders independently
and runs all four combinations on the same two-pass graph.

* Build with `-Ddory2_g32_read_ahead` to issue the six fixed-offset
  code reads before resolving group IDs in `six` and `six_all`. Each lane
  reads six aligned `uint2` values. Across a SIMD group they cover
  bytes 304 through 1839 of a Stripe row. Only complete linear waves
  consume the early values. The existing tail can reread codes, including
  Gaussian codes. The front-end AIR placed the six loads in one basic
  block instead of six and retained 60 static FP32 vector dot calls.
  This establishes a scheduling change in AIR. It gives no measurement
  of device reads or register occupancy.
* Build with `-Ddory2_gdp_quad` to dispatch four SIMD groups per GDP input
  threadgroup for single-token and narrow decode. Each pair maps back
  to the original tile before selecting V, K, Q, Z, alpha or beta. The
  grid shrinks from 3680 to 1840 groups for all-Q4 input and from 2912
  to 1456 for Q6 V with a Q4 suffix. Both cover 14720 outputs per token.
  The grouped prefill GEMM and separate projection paths are unchanged.

Neither switch reduces the distinct weight bytes consumed per token.
The 30 selected FFN visits address 678,297,600 bytes at 1840 bytes
per row, 41,287,680 more than the same visits at 1728 bytes per row.
GDP input adds [432,414,720 all-Q4 and 556,498,944 mixed bytes](dory2.md#skipping-inactive-q4_k-ffn-down-weights-on-m2-max).
These counts include both passes. Cache hits and repeated loads can
change physical traffic in either direction.

Both switches default to off. The command and stage profilers emit
`g32_read_ahead` and `gdp_decode_threads` on every record. Build a separate
release executable for each arm, retaining neither, either or both
flags below. Use the same switches for the stage profiler, the quality
executables and the GPU specs. Use the [clock and idle checks](#repeating-the-command-trace)
for every process and repeat. The bare profiler command below does not
qualify timings on its own.

~~~sh
flags=(-Ddory2_g32_read_ahead -Ddory2_gdp_quad)
scripts/run_safe.sh "$(command -v crystal)" 240 9000 build --release \
  scripts/dory2_reference/profile_g32_commands.cr "${flags[@]}" \
  --link-flags "$LINK" -o build/joint
scripts/run_safe.sh build/joint 590 16384 build/g32 newcode.ids 160 3 6750 six forward
DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 300 12400 spec \
  "${flags[@]}" scripts/dory2_reference/g32_split_metal_spec.cr --link-flags "$LINK"
DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 300 12400 spec \
  "${flags[@]}" spec/dory2_quant_metal_spec.cr -e "matches all six GDP projections" \
  --link-flags "$LINK"
~~~

### Projection probes on M2 Max

The first two isolated FFN comparisons favored read-ahead. The fastest
eligible times in microseconds per call (active MHz in parentheses)
were 83.279 (1390.31) versus 81.807 (1395.19), then 82.425 (1386.96)
versus 82.167 (1386.94). A fresh pair emitted from the integrated
sources gave 83.028 (1386.76) versus 83.164 (1388.13). Each repeat
cycled 12000 calls through the 30 visits and checked output bits.
Giving rows with 80–95 linear groups a separate unrolled path took
120.052 µs at 1388.13 MHz. The reported pipeline thread limit dropped
from 896 to 448. Specializing only the tail took 84.372 µs at 1391.42 MHz.

Across eight physical layers per V type, the original GDP dispatch
took 73.137 µs at 1384.33 MHz for Q4 and 91.519 µs at 1397.48 MHz for
mixed V. Four SIMD groups took 72.221 µs at 1391.06 MHz and 91.019 µs
at 1398.00 MHz. Repeating in reverse order gave 72.890 µs at 1392.16 MHz
and 95.157 µs at 1398.00 MHz. The mixed result did not reproduce.
Moving the activation sums outside the timed region still cost
85.877 µs for FFN and 72.610/91.414 µs for GDP. Those probes exclude
the cost of producing the sums and were not integrated.

### Two-pass decode on M2 Max

Each cell is the fastest eligible wall rate from a separate process
with one warmup and three repeats. Each repeat used 50 prompt tokens
and 160 timed greedy steps without drafting. Prefill supplied the
first ID and was outside the timer. Three fresh GPU samples had to be
at most 10% busy before launch and before each measured repeat. Require
an unrounded active clock of at least 1370 MHz and at least 70% each
for clock coverage and GPU busy time during decode.

| Build | First, t/s (MHz) | Reversed, t/s (MHz) | Third, t/s (MHz) | Eligible |
| --- | ---: | ---: | ---: | ---: |
| G32 Six | 79.021 (1398.00) | 80.283 (1386.19) | 80.991 (1398.00) | 8/9 |
| Six + read-ahead | 79.871 (1398.00) | 81.040 (1381.73) | None | 5/9 |
| Six + four SIMD groups in GDP | 67.155 (1389.48) | 80.745 (1383.08) | 80.114 (1398.00) | 6/9 |
| Both changes | 78.900 (1383.89) | 79.568 (1385.78) | 80.962 (1398.00) | 9/9 |
| Native Q4_K_M | 86.091 (1397.76) | 85.568 (1383.56) | — | 6/6 |

The first round ran the four G32 builds in table order, the second
in reverse and the third in order 4, 1, 3, 2. Native ran separately
before and after the source changes with both switches off. The first
GDP winner spent 330.627 ms waiting for its first command to start.
The third read-ahead process had one slow clock and two invalid clock
windows. A separate retry qualified 2/3 at best 79.553 t/s (1380.43 MHz),
bringing read-ahead to 7/12 overall.

At 1398 MHz both changes together took 1976.237 ms versus 1975.538 ms
for Six over 160 steps. Read-ahead alone beat the Six peak by 0.061%.
Its 12.3395 ms per step exceeded the 90 t/s budget by 1.2284 ms.
Even its GPU spans alone took 12.2743 ms per step. Keep both switches
off by default. Recheck the four builds together after changes to the
device, toolchain, weights, routing or graph.

Separate per-dispatch profiles at 1373.48 and 1384.85 MHz showed
91.345 versus 90.047 µs per selected FFN visit and 3.0604 versus
2.9862 ms per step for GDP input. The three unchanged FFN visits also
fell from 69.204 to 67.423 µs per visit. An earlier unmodified Six
profile at 1398 MHz already gave 90.086 µs and 2.9542 ms respectively
for selected FFN and GDP input. The observed differences cannot be
reliably attributed to the two changes.

### Joint numerical checks

The two GPU commands ran separately, with and without both switches.
All ten G32 cases and the GDP case passed in each build. The G32
fixture covers all linear counts from 0 to 96, pre-reduction FP32
lanes, opposite input signs and output guards. GDP checks both V
formats, separate projection references, 1–8 decode rows and prefill
boundaries. A combined spec invocation with a line filter selected
zero tests and was discarded. The 47 CPU examples from the Six checks
above and eight projection benchmark tests passed.

The joint build reproduced the 21 resident Stripe buffers and all
42,205,184 FP32 logits over two 161-row greedy trajectories (code
and story) from the frozen reference. With all 23 matrices installed,
32 prose predictions matched too. Each of the 768 teacher rows
matched Stripe in ID and logit digest. The 36 per-prompt metric
reports for Q4_K_M, Stripe and Six matched the earlier build without
either switch. Relative to BF16, the joint build retained 702/768
top choices versus 697/768 for Q4_K_M. Mean KL fell from 0.03460762
to 0.03373013 overall (−2.54%) but rose by 1.82% on the four extra
prompts. This preserves the measured aggregate advantage on this set.
It does not establish an advantage on every input.

## Compact G32 and GDP input weights on M2 Max

This experiment separates a lossless layout change from a decision about
which FFN matrices to replace. All modes are opt-in. The default selector
and native GDP decoder remain unchanged.

* G32 `transition` keeps Six's order within each of the linear and Gaussian
  streams. A 1,784-byte row holds 48 scale bytes, 16 twelve-byte records,
  eight control bytes and 1,536 code bytes. Each 16-bit entry stores a
  12-bit descriptor and the low nibble of the original group ID. Five
  cumulative linear counts at IDs 16, 32, 48, 64 and 80 recover the upper
  bits by rank. Subtracting each count from its boundary gives the Gaussian
  cut. A sixth byte stores the total linear count. Four comparisons use
  packed byte arithmetic with a high sentinel bit to prevent borrowing.
  The original Stripe/Six row uses 1,840 bytes.
* `-Ddory2_gdp_compact` binds 1,720-byte Q4_K rows instead of 1,728 bytes
  in grouped GDP decode, including the small verifier path. At width 3,072
  the codes and scale descriptors use 1,536 and 144 bytes. Two four-bit
  exponent bases and twelve 26-bit pairs preserve each binary16 scale's
  ten fraction bits and a three-bit exponent delta. Negative signs,
  nonfinite scales, a minimum exponent above 15 or a span above seven
  reject the compact build at load time. All 218,752 Q4_K rows in the
  125 tensors passed, with maximum span six. The 13 Q6_K V tensors,
  standalone projections and prefill keep their native views.
* `lut8_g32_trial.py --min-ffn-gain 0.02` additionally requires at least
  2% lower FFN output relative L2 on **every** select and audit case
  for each visit. Replaying the archived scores selects physical layers
  3, 6, 8, 13, 15, 20, 22 and 34, covering 12 of 33 FFN visits instead
  of 30. The default threshold of zero reproduces the 21-matrix manifest.
  This policy changes the model's outputs. The eight new prompts were
  frozen after the selection and before their BF16 comparison.

### Byte accounting

Both profilers report `decode_payload` from the actual bound views.
Each unique matrix counts once for storage and once per logical use in
the step columns. FFN totals include native replacements. GDP totals
include Q6_K. These are byte extents, without an assumption about cache
hits, bus transactions or resident pages.

| L=2 decode views | Unique bytes | Bytes per step |
| --- | ---: | ---: |
| FFN up, Q4_K_M | 488,374,272 | 700,710,912 |
| FFN up, Six 21 | 517,275,648 | 741,998,592 |
| FFN up, Transition 21 | 502,824,960 | 721,354,752 |
| FFN up, Six 8 | 499,384,320 | 717,225,984 |
| FFN up, Transition 8 | 493,879,296 | 708,968,448 |
| GDP input, native | 679,919,616 | 988,913,664 |
| GDP input, compact | 678,169,600 | 986,163,200 |

With the original selection the two layouts together remove 16,200,704
unique decode bytes and 23,394,304 bytes per step. The G32 allocation
falls from 474,808,320 to 460,357,632 bytes. Reducing the selection to
eight takes this allocation to 180,879,360 for Six or 175,374,336 for
Transition. **The compact GDP build adds a 376,253,440-byte buffer**
while retaining the mapped GGUF for prefill. Its smaller grouped input
does not reduce total allocated memory or the file size.

An offline scan of all 4,062,720 GDP blocks and 3,096,576 selected G32
blocks found no contiguous five-bit or three-bit window with at most
seven exceptions per 256 symbols. A separate per-matrix Huffman estimate
using observed row lengths, 16-byte alignment, offsets and codebooks saved
13,292,488 GDP bytes and 1,707,148 G32 code bytes. Only three sample rows
per matrix were round-tripped with that codec. It has no Metal timing.

### Fidelity and selection

The CPU runs passed 54 Crystal examples and 20 Python tests. Each build
with and without compact GDP passed ten live G32 examples and one
grouped GDP example covering two V types, decode and prefill. An
independent packer checked the contents of every selected G32 buffer
and all 138 GDP inputs. Inverting the packed bytes also recovered all
24,772,608 high group IDs and 2,625,024 binary16 scale pairs. Under
both selections the joint build matched its own frozen Stripe reference
on every FP32 logit for a code and a story trajectory (2 × 161 × 131,072 = 42,205,184 values per selection).
The all-23 configuration also matched 32 prose predictions. Six and
Transition with the same 21 matrices matched on the 768 original
teacher rows, including full-row digests.

| BF16 teacher set | Native Q4_K_M top-1 / mean KL | G32 21 | G32 8 |
| --- | ---: | ---: | ---: |
| Previous 12 prompts, 768 rows | 697 / 0.03460762 | 702 / 0.03373013 | 700 / 0.03419694 |
| New 8 prompts, 512 rows | 471 / 0.03651953 | 476 / 0.03556473 | 471 / 0.03580650 |
| Combined 20 prompts, 1,280 rows | 1,168 / 0.03537238 | 1,178 / 0.03446397 | 1,171 / 0.03484077 |

The 21-matrix policy reduced mean KL by 2.57% overall and 2.61% on
the new prompts. With eight matrices the reductions were 1.50% and
1.95%, with a top-1 tie on the new prompts. Removing any one prompt
from the combined set kept the KL change negative for both policies
(21 matrices, −3.30% to −1.92%, eight matrices, −2.39% to −0.67%).
Only 13/20 and 12/20 prompts respectively improved in KL. On the four
earlier extra prompts the change was +1.82% and +1.95%. These measures
are teacher agreement on this corpus and do not establish task accuracy
or equivalence between the selections.

### Isolated generation

Use the [clock and idle checks](#repeating-the-command-trace) around each
individual process. Build the same command and stage profilers with and
without `-Ddory2_gdp_compact`, leaving read-ahead and quad GDP off. Use
one of `base`, `six` or `transition` per process. For example, with a
validated trial directory and the Metal bridge in `LINK`:

~~~sh
scripts/run_safe.sh "$(command -v crystal)" 240 9000 build --release \
  scripts/dory2_reference/profile_g32_commands.cr -Ddory2_gdp_compact \
  --link-flags "$LINK" -o build/dory-compact
scripts/run_safe.sh build/dory-compact 590 16384 build/g32 newcode.ids \
  160 3 6200 transition forward
scripts/run_safe.sh "$(command -v crystal)" 240 9000 build --release \
  scripts/dory2_reference/g32_compare.cr -Ddory2_gdp_compact \
  --link-flags "$LINK" -o build/dory-compare
scripts/run_safe.sh build/dory-compare 540 19600 --transition 64 build/g32 prompts/*.ids
~~~

The ranking uses one warmup, three timed repeats per process, L=2,
context 512, the 50-token code prompt and 160 queued greedy steps.
The first prediction and prefill are outside the interval. There is no
draft model. Launch and each repeat required three fresh GPU samples
at or below 10%, without a CPU gate. Keep only windows with unrounded
active-weighted frequency at least 1,370 MHz, at least 70% coverage
and at least 70% GPU busy. Validate token IDs and the final logit digest
against each selection's own reference. Per-dispatch profiles are for
attribution only.

On the prior release, Q4_K_M reached 86.422 t/s and Six reached
81.269 t/s. In a separate run using the same counter-enabled binary
for both policies, Six with 21 versus eight matrices reached 81.629
versus 84.081 t/s and, with the order reversed, 81.460 versus
84.148 t/s. These six peaks all ran at 1,398 MHz. The reduced selection
still required 11.8839 ms per step, 0.7728 ms above the 90 t/s budget. Its GPU
command spans covered 11.8217 ms, leaving only 0.0622 ms outside
those commands. Their duration alone exceeded the target by 0.7106 ms.
This is a measurement of that graph and run, not a hardware ceiling.

Before the final host guards and shader source consolidation, the two
opposite pilot orders gave these eligible peaks at 1,398 MHz:

| 21 matrices | First order, t/s | Reverse order, t/s |
| --- | ---: | ---: |
| Six, native GDP | 81.144 | 80.783 |
| Six, compact GDP | 80.562 | 79.788 |
| Transition, native GDP | 81.592 | 80.142 |
| Transition, compact GDP | 78.165 | 78.464 |

The small Transition-only gain reversed sign. Combining both compact
layouts lost to Six in both orders. With eight matrices the pilot reached
83.399 t/s at 1,394.16 MHz for Transition and 81.878 at 1,398 MHz for
both layouts. Its matching Six control had no eligible repeat.

Final release builds, including repeats after frequency exclusions, gave
the following best eligible wall rates. Counts pool only identical builds,
selections and modes. A missing clock or an insufficient clock stays out.

| G32 matrices | FFN up | GDP | Eligible | Best t/s | GPU MHz |
| ---: | --- | --- | ---: | ---: | ---: |
| 21 | Six | native | 1/6 | 79.884 | 1,387.84 |
| 21 | Six | compact | 2/6 | 78.525 | 1,386.85 |
| 21 | Transition | native | 4/6 | 78.765 | 1,386.76 |
| 21 | Transition | compact | 2/6 | 76.471 | 1,393.51 |
| 8 | Six | native | 2/6 | 84.056 | 1,392.26 |
| 8 | Six | compact | 1/3 | 81.198 | 1,388.77 |
| 8 | Transition | native | 2/3 | 82.554 | 1,385.43 |
| 8 | Transition | compact | 2/3 | 81.217 | 1,375.74 |
| 0 | Q4_K_M | native | 2/3 | 85.914 | 1,376.31 |

Separate timestamp profiles of Six/native and Transition/compact
qualified at 1,397.89 and 1,395.29 MHz. The 30 selected FFN visits rose
from 90.581 to 96.670 µs each (+0.1827 ms/step), with positive deltas
in both loops. GDP inputs rose from 3.0521 to 3.2776 ms/step. The 17
all-Q4_K groups added 0.1491 ms and the 17 mixed groups added 0.0764
ms. The Q6_K V projection in each mixed group stayed native. The
profiling commands impose extra overhead and the compact profile had
only one eligible repeat. These stage deltas describe that pair and
cannot be subtracted directly from the uninstrumented wall time.

Neither compact layout earns a default switch. The eight-matrix policy
is a separate speed/quality trade-off. Keep 21 for the stronger aggregate
BF16 agreement. Repeat the four arms on the same prompts and recheck the
full logit trajectories, selected IDs and bound sizes after changing the
weights, policy, compiler, GPU, routing or packing.

## Graph-wide Q4_K and Q6_K unpack experiments on M2 Max

Dory decode can select four independent compile-time switches. The
default, strict reference, prefill GEMMs, quantization policy and GGUF
bytes are unchanged. The flags do not enable drafting.

| Crystal flag | Affected work |
| --- | --- |
| `-Ddory2_fast_q4` | Decode the Q4_K scales and minima in two 32-bit words. Apply to grouped GDP, standalone projections, FFN up and adapters. |
| `-Ddory2_fast_q6` | Load the two low streams and high bits as packed halfwords and center four vectors of four signed codes before accumulation. Apply to mixed GDP, dense FFN down, attention V and the output head. |
| `-Ddory2_fast_sparse4` | Expand the two pairs explicitly in the sparse Q4_K down dot product. |
| `-Ddory2_signed_sparse6` | Flip the four sign bits at pack time, sign-extend the fields at decode and preserve the top scale byte. Use the matching in-memory packer and reader together. |

The original Q4 idea moved the nibble masks across the bitcast.
Compiling six kernels offline for applegpu_g14s produced byte-identical
machine code in every case. Exclude that pilot from the speed comparison.
The replacement pairs two scale halfwords, extracts their low six bits
per byte, then combines the high bits with a third halfword duplicated
12 bits apart. Masking clears the overlap at bits 12 through 15.
The FP32 accumulation and compensation order stay intact. All Q6_K
loads must support odd blocks at the 210-byte stride. A distinct
`dory2_mv_q6_k_packed` name isolates the experimental kernel from the
shared pipeline cache. The strict path retains its original source.

Offline Metal 4.0, safe math, metalfe-32023.922.4, g14s. The inner
Mach-O text shrank from 5,624 to 5,470 bytes for Q4 FFN up, 2,976 to
2,898 for all-Q4 GDP, and 1,456 to 1,274 for the Q6 head. The two
sparse Q6 compute kernels grew by 40 bytes each. These sizes establish
a code change only. They cannot predict executed instructions or speed.

The CPU checks exercised all 2^24 Q4 scale/minimum byte triples in
each lane, one million mixed pairs, all 2^24 sparse Q6 code words,
and odd-stride Q6 windows. A wrong shift and a swapped nibble failed
the equivalence checks. All 54 CPU specs passed. The 13 Metal specs
passed separately for default, all four flags, and all four with compact
GDP. These include every code in each sparse six-bit field, scale and
tail guards, and the strict and experimental output pipelines.

For timing, run a single release build and weight policy per process,
one warmup and three repeats. Time 160 greedy decode steps after the
50-token code prompt and first prediction. Use both passes, native
GDP, no speculative execution. Check three fresh GPU load samples at
or below 10% before launch and each timed repeat. Require at least
70% clock coverage, 70% active residency and 1,370 MHz weighted by
active time before rounding. Reject co-delivered samples around a
measurement. After frequent clock exclusions the pause outside the
timer increased from 2.8 to 8.2 seconds. The table pools qualifying
maxima for identical binaries, prompts and selections across pauses.
The GPU column uses the union of command intervals per step. It does
not measure memory bandwidth or SIMD occupancy. Exactly 39 of 108 timed
repeats qualified across 36 isolated processes. The best result in
every row is unchanged when restricted to the 8.2-second pause.
Three archived reference processes and two diagnostic profiles were
excluded from this ranking.

| Policy | Unpack | Eligible | Best t/s | GPU MHz | Delta | GPU ms/step | Outside GPU ms/step |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Six 8 | Default | 3/15 | 84.167 | 1385.90 | +0.00% | 11.7637 | 0.1174 |
| Six 8 | Q4 | 1/15 | 83.878 | 1391.03 | -0.34% | 11.8035 | 0.1185 |
| Six 8 | Q6 | 5/12 | 83.883 | 1380.70 | -0.34% | 11.7584 | 0.1630 |
| Six 8 | Signed sparse Q6 | 4/9 | 82.882 | 1398.00 | -1.53% | 11.9490 | 0.1163 |
| Six 8 | Unrolled sparse Q4 | 6/12 | 84.678 | 1396.15 | +0.61% | 11.6883 | 0.1211 |
| Six 8 | All four | 3/9 | 83.385 | 1398.00 | -0.93% | 11.8764 | 0.1162 |
| Six 8 | Q4 + Q6 | 3/6 | 83.736 | 1398.00 | -0.51% | 11.8054 | 0.1369 |
| Six 21 | Default | 2/6 | 80.212 | 1396.80 | +0.00% | 12.3030 | 0.1640 |
| Six 21 | Q4 | 2/6 | 81.285 | 1395.63 | +1.34% | 12.1900 | 0.1124 |
| Six 21 | Q6 | 1/6 | 80.279 | 1383.07 | +0.08% | 12.3183 | 0.1382 |
| Six 21 | All four | 2/3 | 80.172 | 1387.48 | -0.05% | 12.3123 | 0.1609 |
| Six 21 | Q4 + Q6 | 2/3 | 80.450 | 1381.75 | +0.30% | 12.2878 | 0.1422 |
| Q4_K_M | Default | 2/3 | 85.093 | 1384.85 | +0.00% | 11.5898 | 0.1621 |
| Q4_K_M | All four | 3/3 | 85.689 | 1374.66 | +0.70% | 11.5463 | 0.1238 |

Six 8 and Six 21 use the frozen sets of 8 and 21 G32 FFN up matrices.
Remaining Q4 and Q6 matrices retain their original quantized bytes.
Deltas are relative to the fastest qualifying default for the same
selection. The highest Six 8 sparse Q4 rates were 84.436 and 84.678
in two separate processes. A later default reached 84.167, well above
its earlier 81.790. This materially narrows the apparent gain.
On Six 21, Q4 alone won by 1.34% at nearly the same frequency as the
control. Adding the Q6 and sparse switches did not improve that peak.

At 84.678 t/s each step takes 11.8094 ms, including 11.6883 ms inside
GPU commands. Reaching 90 t/s requires saving 0.6983 ms, more than all
time outside those commands. Keep these variants opt-in. The small
peak differences, clock exclusions and uneven sample counts do not
establish a stable speedup across policies. No configuration reached
90 t/s, including the native Q4_K_M control family.

Separate timestamped captures verified 76 logical layers. Each profile
had 78 short-attention steps with 587 dispatches and 82 split-attention
steps with 596. The new Q6 pipeline served attention V at logical indices
19 and 43 and the output head. In this graph all 26 Q6 down visits used
the sparse path. Changing only the dense Q6 helper cannot speed them up.

On Six 8 the fastest eligible instrumented windows ran at 1,375.26
and 1,384.61 MHz respectively. Compare their sampled milliseconds per
step only as a guide to which kernels to examine.

| Dispatch group | Default | All four |
| --- | ---: | ---: |
| GDP input, 17 Q4 and 17 mixed | 2.9961 | 2.9431 |
| Q4 FFN up, 21 calls | 1.4121 | 1.3800 |
| G32 FFN up, 12 calls, unchanged | 1.0843 | 1.0712 |
| Q6 output head | 0.9294 | 0.9044 |
| Q6 sparse FFN down, including masks | 2.1050 | 2.2266 |
| Q4 sparse FFN down, including masks | 0.3528 | 0.3482 |

The unchanged G32 bucket moved too. One profile pair cannot separate
all clock, scheduling and instrumentation effects. Keep these profiles
out of the wall-rate ranking.

Compare each weight policy to its own archived trajectory before
comparing the policies to BF16. For code and story, each build checked
two sets of 161 rows of 131,072 finite FP32 logits, including the first
prediction, and the greedy token IDs. All rows matched bit for bit for
Six 8 with each of the four individual switches, the dense pair and all
four together. Six 21 matched with Q4 alone, Q6 alone, the pair and all
four. The SHA-256 of each resident 22,609,920-byte G32 buffer matched
its source. Every timed repeat also checked token IDs and the final
logit digest. The performance comparison changes only unpacking within
a policy. The G32 weight selection is what can improve BF16 agreement.

Replay the BF16 teacher for up to 64 positions per prompt, including
any early stop. The build with all switches reproduced the archived
per-prompt top-1 counts, mean KL and RMS for all 20 earlier prompts
and all three policies. Eight additional English and Russian prompts
were fixed and tokenized before their first comparison. Report the
number of BF16 top-1 matches and the position-weighted mean KL with
BF16 as the reference. Lower KL is better.

| Prompts | Q4_K_M | Six 8 | Six 21 |
| --- | ---: | ---: | ---: |
| Previous 20 | 1168/1280 · 0.0353724 | 1171/1280 · 0.0348408 | 1178/1280 · 0.0344640 |
| New 8 | 450/485 · 0.0402442 | 449/485 · 0.0385967 | 445/485 · 0.0383405 |
| All 28 | 1618/1765 · 0.0367111 | 1620/1765 · 0.0358728 | 1623/1765 · 0.0355292 |

The museum translation stopped at row 37. All policies used exactly
the same 485 new positions. On these eight prompts, Six 21 reduced
mean KL by 4.73% and Six 8 by 4.09%, but top-1 agreement fell by five
and one positions respectively. On the earlier four-prompt group
(gaps, pendulum, ferry and postcard), both G32 selections had higher
mean KL than Q4_K_M. Across all 28, Six 21 reduced mean KL by 3.22% and
improved top-1 agreement by five positions. Six 8 reduced mean KL by
2.28% and gained two positions. These are comparisons of BF16 agreement on
this finite suite. They do not establish better task accuracy or a
uniform improvement on new prompts.

Recheck the packed representation and strict pipeline selection with
the local GGUF paths and Metal bridge configured as above. Repeat
without the four flags for the control and add `-Ddory2_gdp_compact`
to check the compact GDP reader.

```sh
DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 380 15400 spec \
  -Ddory2_fast_q4 -Ddory2_fast_q6 -Ddory2_fast_sparse4 -Ddory2_signed_sparse6 \
  spec/dory2_quant_metal_spec.cr --link-flags "$LINK"
```

Rerun timings after changes to the GPU, compiler, weight selection,
decode graph or prompt. Recheck logits and teacher agreement after
any change to the packed representation, model or arithmetic.

## Sparse Q6_K FFN down on both passes

The sparse path is a lossless repack of the Q6_K down tensors already
present in Q4_K_M. It changes no quantizer or activation thresholds. Two
independent compile-time switches affect single-token projection and
gated residual projection. With both omitted, the existing path remains
the default. Strict projection, GGUF storage and prefill are unchanged.

* `-Ddory2_compact_sparse6` keeps 192 bytes of six-bit codes, 16 signed
  scales and the original half d per 256 weights. For each logical
  group the 32 output rows use 64 low bytes and 32 high bytes. A
  separate scale plane stores a single signed byte for four adjacent
  slots. The legacy layout embeds a copy in every 32-bit word.
* `-Ddory2_shared_sparse_d` copies the 1,536 raw half bit patterns per
  tile to 3 KiB of threadgroup memory before any mask-dependent work.
  The extra barrier is unconditional. Each of the 32 SIMD groups
  processes one parity of 48 blocks, so at most 16 groups use each d.
  Empty masks still pay for the copy. The final 32-by-32 transpose
  and FP32 accumulation order stay intact.

| Packed Q6_K cache | Default or shared | Compact or both |
| --- | ---: | ---: |
| Bytes per block | 258 | 210 |
| Bytes per 32-row tile | 396,288 | 322,560 |
| Bytes per matrix including exception masks | 38,044,416 | 30,966,528 |
| All 17 physical matrices | 646,755,072 | 526,430,976 |

This saves 114.75 MiB of additional Metal buffers. Both representations
keep the 768-byte nonfinite mask tail per matrix. The loader can cap
the optional cache under memory pressure. Check the bound byte total,
17 matrices and 26 logical visits in `decode_payload` before comparing.

### Weight reads and cache lines

On the archived 16-token two-pass Q4_K_M activation trace
(`92a3b32d…83240bbf`, 416 Q6_K calls), an independent scan found
407,296 active float4 groups and 231,313 active reduction windows.
The 288 calls from the repeated stack reproduced the earlier 356,390
and 191,065 counts. Nonzero inputs were in range and the captured
model had finite d values. This trace is a traffic model, separate
from the timed G32 generations.

| Logical weight bytes requested per token | Default | Compact | Shared d | Both |
| --- | ---: | ---: | ---: | ---: |
| Codes and signed scales | 312,803,328 | 312,803,328 | 312,803,328 | 312,803,328 |
| Half d | 88,824,192 | 88,824,192 | 7,667,712 | 7,667,712 |
| Total | 401,627,520 | 401,627,520 | 320,471,040 | 320,471,040 |

Count 3,072 output rows per call. Each active float4 reads four bytes
in both formats. The default requests two d bytes per active window.
Staging requests 48 half values per row per call, including any
unused blocks. This reduces logical device reads by 20.21% on this
trace. It adds threadgroup traffic and synchronization. Cache hits
can already satisfy repeated d reads. No DRAM counter was measured.
The compact code and scale planes touched 278,933,952 distinct bytes
per token counting each address once per call, before line rounding.

Two independent mask traversals agreed after accounting for the separate
code and scale planes. The compact scale addresses start 294,912 bytes
into the tile. Treating both plane origins as zero incorrectly merges
unrelated lines. Rounding the touched addresses to hypothetical aligned
fetch units illustrates why a smaller buffer can still be slower.

| Assumed unit | Default MB/step | Compact MB/step |
| --- | ---: | ---: |
| 32 bytes | 320.44 | 286.57 |
| 64 bytes | 320.44 | 343.82 |
| 128 bytes | 320.47 | 445.38 |

Count a unit once per call. These figures include d and exclude masks
and activations. They assume neither a particular hardware line size
nor a cache lifetime across calls. With 32-byte units, staging alone
changes this estimate from 320.44 to 320.47 MB despite reducing the
logical requests. The direct path already touches almost every d.

### Verification and throughput

The compact size assertion first failed on the old 38,044,416-byte
view. Against the new packer, the checks cover an interior odd block
including all 256 codes, signed and unsigned fields, tile boundaries,
exception masks, canaries and gated residuals. All 54 CPU specs passed.
The 13 Metal specs passed separately on the default, compact, shared,
combined and combined-with-signed-codes builds. A CPU enumeration
also checked all 98,304 words of a full tile in both code conventions.

With the safe Metal 4.0 offline compiler for applegpu_g14s, the default
mask and both projection bodies matched the previous revision byte for
byte. Moving the scale insertion changed the one-time packer. Plain
projection code occupied 1,448 bytes by default, 1,848 compact, 1,574
shared and 1,972 combined. These sizes do not measure execution cost.

Use one isolated release process per build and G32 selection, one
warmup, then three 160-step greedy continuations of the 50-token code
prompt. Rest 8.2 seconds outside timing. Use L=2, native GDP and no
drafting. Require three fresh device-utilization samples at or below
10% before launch and each repeat. Rank only the best wall rate with
at least 70% coverage, 70% busy residency and active-time-weighted
frequency at or above 1,370 MHz before rounding. Reject co-delivered
clock samples near measurements. Check token IDs and the final FP32
digest against the frozen reference for each selection. Keep in-command
timestamp captures separate from the ranking.

All 36 uninstrumented repeats qualified, and all winning windows ran
at 1,398 MHz. The four main Six 8 variants ran in opposite orders in
two rounds. The two additional Six 8 trials used a scratch-only XOR
permutation of the transpose column, preserving the reduction order.
All 15 process telemetry spans including the three diagnostic profiles
were disjoint.

| G32 selection | Q6_K down | Eligible | Best t/s | Delta | GPU ms/step |
| --- | --- | ---: | ---: | ---: | ---: |
| Six 8 | Default | 6/6 | 83.905 | — | 11.8072 |
| Six 8 | Compact | 6/6 | 82.981 | −1.10% | 11.9252 |
| Six 8 | Shared d | 6/6 | 84.678 | +0.92% | 11.6963 |
| Six 8 | Both | 6/6 | 82.690 | −1.45% | 11.9855 |
| Six 8 | XOR only | 3/3 | 84.169 | +0.31% | 11.7447 |
| Six 8 | XOR and shared d | 3/3 | 83.421 | −0.58% | 11.8672 |
| Six 21 | Default | 3/3 | 79.381 | — | 12.4624 |
| Six 21 | Shared d | 3/3 | 79.177 | −0.26% | 12.4857 |

Shared d lost the first Six 8 comparison 83.720 to 83.905 and won
the reverse comparison 84.678 to 83.710. Its best rate matches the
earlier sparse Q4 experiment to three decimal places. On Six 21 the
lead reversed. Background renderer activity rose before the Six 21
runs, so interpret those as a separate comparison. At 11.8095 ms
per step the fastest Six 8 run still needs a reduction of more than
0.698 ms to exceed 90 t/s. Keep the original defaults.

### In-command profiles

In separate instrumented captures at 1,398 MHz, all 76 logical layers
and both attention plans were present. Each step ran 26 mask dispatches
and 26 sparse Q6_K projections. Values below are sampled milliseconds
per generated token in the fastest qualified profile of each build.

| Sparse Q6_K work | Default | Shared d | Compact |
| --- | ---: | ---: | ---: |
| Masks | 0.1186 | 0.1194 | 0.1176 |
| 18 projections in the repeated stack | 1.6021 | 1.6118 | 1.7797 |
| 8 projections outside it | 0.3498 | 0.3674 | 0.3998 |
| Total | 2.0705 | 2.0986 | 2.2970 |

Staging added 0.0281 ms in this profile. The compact decoder added
0.2265 ms. The shared variant's best uninstrumented wall rate does
not establish faster Q6_K kernels. In particular the extra barrier
and copy are paid even by the sparsest early layers. A future
candidate should reduce the number of load instructions on active
groups while retaining alignment. Recheck both projections and the
complete graph if the layout, sparsity, device or compiler changes.

### Numerical fidelity

For each of compact, shared and combined, both Six 8 and Six 21
reproduced the archived greedy token IDs and every finite FP32 logit
on the code and story prompts. Each build and selection compared
2 × 161 × 131,072 = 42,205,184 values. The two scratch permutations
also matched on Six 8. The comparison checked the resident G32 bytes
and the selected layers. The sparse repack preserves the chosen
weights. Any improvement over Q4_K_M comes from the G32 selection.

The shared-d release build also repeated all 28 teacher-forced prompts
against BF16. Each of the 84 prompt and policy combinations reproduced
its archived row count, top-1 agreement, mean KL and RMS exactly.
The table weights every evaluated position equally.

| Weights | Top-1 matches | Mean KL | KL vs Q4_K_M | Last 8 top-1 | Last 8 mean KL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q4_K_M | 1,618/1,765 | 0.036711088 | — | 450/485 | 0.040244165 |
| G32 Six 8 | 1,620/1,765 | 0.035872847 | −2.28% | 449/485 | 0.038596693 |
| G32 Six 21 | 1,623/1,765 | 0.035529186 | −3.22% | 445/485 | 0.038340481 |

The last eight prompts were held out of the original selection. Both
G32 policies reduced mean KL there, but they lost one and five top-1
matches respectively. These results support lower average divergence
on this set. They do not establish uniformly better predictions or
higher task accuracy on new prompts.

## Sparse Q6_K active group loads without another barrier

The sparse decoder reads up to four groups per active window. In the
saved 16-step activation trace, 416 Q6_K visits covered 319,488 windows.
Of the 231,313 nonempty windows, 105,406 had one active group, 82,637
had two, 36,464 had three and 6,806 had all four. Issuing all four
loads in every nonempty window would raise the logical group count
from 407,296 to 925,252. These counts describe the access pattern.
They cannot measure physical DRAM reads.

Build with `-Ddory2_first_sparse6` to select the first active group
directly. For each original reduction lane, two bit planes encode its
index for all 24 windows. The loop visits only set bits of the union.
Slot zero loads the first group unconditionally. Each other slot loads
its own group only if that group and an earlier one are both present.
The first product moves across leading zeros only. Later terms retain
their FP32 accumulation slots. An exceptional input or a required
scale still forces all four groups. There is no change to the packed
bytes, scratch allocation, dispatch grid or existing transpose barrier.

The new path removes one source-level group predicate per nonempty
window, at the cost of mask construction and indirect indexing.
On the offline g14s target, the plain and residual compute bodies grew
from 1,448 and 1,518 bytes to 1,480 and 1,550 bytes. The default builds
retained identical machine code for both projections, the packer and
the mask kernel. Code size alone cannot predict runtime.

A separate prototype moved **all** active products into consecutive
slots. The group indices were correct even under mixed masks. The
second row of the code prompt still differed in the full FP32
comparison. The new 16-mask test also caught a mismatch on layer 1
in the plain projection. This candidate was excluded from timing.
Restoring each product to its physical slot passed the full FP32
comparison. Matching group order alone is insufficient.

### Full-graph measurement

Each M2 Max release process used the same 50-token code prompt,
two passes, one warmup and three 160-step greedy decodes without
drafting. Each launch and timed repeat required three fresh GPU
readings at or below 10%. Rank the fastest wall rate with an
active-time-weighted GPU clock of at least 1,370 MHz, at least 70%
activity and at least 70% sample coverage. Reject co-delivered
samples near a measurement. Collect per-dispatch timestamps in
separate processes.

The Six 8 comparisons below include both launch orders.
Every preflight sample was 0%. Each entry is the best eligible run
in that process, with GPU time taken from the command intervals.
The last pair followed the other load-schedule experiments.

| Order | Active group loads | Eligible | Best t/s | GPU MHz | GPU ms/step |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | First active | 3/3 | 85.151 | 1,398.00 | 11.6043 |
| 2 | Default | 3/3 | 83.737 | 1,398.00 | 11.8141 |
| 3 | Default | 3/3 | 83.695 | 1,398.00 | 11.8191 |
| 4 | First active | 2/3 | 85.075 | 1,394.48 | 11.6189 |
| 5 | Default | 2/3 | 84.580 | 1,397.12 | 11.7175 |
| 6 | First active | 2/3 | 85.841 | 1,398.00 | 11.5345 |

The best wall rates improved by 1.69%, 1.65% and 1.49% respectively.
Across all completed Six 8 series, 12 of 21 control runs and seven
of nine first-group runs qualified. The last pair set both records.
The fastest wall rate rose from 84.580 to **85.841 t/s** (+1.49%),
saving 0.1736 ms per generated token.

In separate instrumented processes the fastest qualified windows ran at
1,398 MHz. One of three control profiles and all three candidate
profiles qualified. The same 26 masks and 26 projections ran per
generated token.

| Sampled time in ms/token | Default | First active |
| --- | ---: | ---: |
| Masks | 0.1050 | 0.1063 |
| 18 projections in the repeated stack | 1.6265 | 1.5225 |
| 8 projections outside the stack | 0.3530 | 0.3279 |
| Total | 2.0846 | 1.9567 |

All 17 physical matrices spent less time in the combined mask and
projection dispatches. The projection time fell by 6.52%, or
6.13% including masks.
In the first comparison the best wall time fell by 0.1982 ms per
step. The instrumented runs show a 0.1278 ms reduction in sparse
Q6_K. These are separate captures, so the entire wall gain cannot
be attributed to this stage.

On Six 21, first-active reached 81.640 t/s at 1,398.00 MHz
(1/3 eligible), compared with 80.687 at 1,383.41 MHz (2/3) for
the default. This is a single comparison with different clocks.

### Other load schedules

Reading the next nonempty block ahead of the current block reached
80.173 t/s at 1,395.14 MHz. Gathering the active words of the current
block before decoding them reached 80.279 at 1,392.97 MHz. Enumerating
the active groups and writing every product back into its original
slot reached 83.214 at 1,382.36 MHz. These are separate Six 8 series
with 0% preflight utilization. None beat the default.

A second prototype paired adjacent rows so a lane could share its
activation and indexing work across two dot products. It used aligned
`uint2` and `half2` loads on the existing layout, a union of both
tiles' required masks and 48 workgroups instead of 96. The transpose
used `float2`, doubling threadgroup scratch from 4 to 8 KiB while
retaining one barrier. Both the pair and its combination with the
first-group selector passed all 13 Metal examples and the full
42,205,184-logit Six 8 comparison.

The single eligible paired-row profile ran at 1,382.68 MHz. Masks
and projections took 1.9773 ms per step, including 1.5505 ms in the
repeated stack's projections and 0.3209 ms outside it. This improves
on the control. The clock difference between the two experimental
profiles is too large to resolve their small timing difference.

The best eligible paired-row pass was 85.607 t/s at 1,385.45 MHz.
Its repeat reached 84.688 at 1,376.02 MHz. Three of twelve passes
qualified in total. The combination reached 85.462 at 1,390.78 MHz
with two of six eligible. Neither beat the first-group selector.
Leave both out of the runtime. Only the selector has the complete
Six 21 and teacher-forced checks.

Keep the first-group selector opt-in. At 11.6495 ms per step its
best Six 8 run still needs to save about 0.5384 ms to exceed
90 t/s. Recovering the entire gap from the profiled Q6_K projections
alone would require a further 29.1% reduction in their time, assuming
one-for-one transfer. Recheck bitwise equivalence and the full graph
when the device, compiler, quantization or activation distribution
changes.

### Numerical checks and scope

The Metal spec distributes all 16 group masks across each of the 24
windows for both reduction parities. It compares the plain projection
and gated residual against the strict path. The 13 examples passed
with default flags, first-active alone and first-active combined with
signed compact weights. The CPU checks passed 54 examples. Run the
first-active Metal check with the local model paths and bridge flags
configured.

```sh
DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 380 15400 spec \
  -Ddory2_first_sparse6 spec/dory2_quant_metal_spec.cr --link-flags "$LINK"
```

First-active matched every generated ID and all 84,410,368 FP32
logits bit for bit against the frozen references for Six 8 and
Six 21 on the code and story prompts. Each comparison checked
the resident G32 selections before decoding.

The first-active build repeated the 28-prompt BF16 comparison above.
All 84 per-prompt and policy rows matched the earlier top-1 counts,
KL and RMS. Across 1,765 positions, Six 8 retained 1,620 BF16 top-1
predictions and reduced mean KL by 2.28% relative to Q4_K_M
(1,618 matches). Six 21 retained 1,623 and reduced mean KL by 3.22%.
On the last eight prompts both policies lowered mean KL but lost one
and five top-1 matches respectively. The G32 weight selection accounts
for the measured quality advantage. The load schedule preserved it
on these inputs. This does not imply higher accuracy on every task.

## Reusing input fragments in GDP and FFN up on M2 Max

In the earlier Six 8 profile with first-active sparse Q6_K, GDP input
took 2.9611 ms and FFN up took 2.4645 ms per token. Of the 33 FFN up
visits, 21 used Q4_K (1.3958 ms) and 12 used G32 (1.0687 ms).
Reaching 90 t/s from the earlier 85.841 t/s would require saving
0.538 ms per step, about 9.9% of these two stages if all other
costs stayed constant. The Q4_K changes cover only part of that time.

The fixed-width Q4_K kernel now takes the number of independent
output rows per SIMD group as a template parameter. Four rows share
one input fragment and its four sums for the minimum correction.
This halves the number of times those sums are formed for these
rows. The FP32 expression, lane reduction, weight layout and number
of dispatches are unchanged. More live accumulators and fewer
independent groups could offset the savings.

| Build flag | Affected path | 64-thread groups per token, default → trial |
| --- | --- | ---: |
| `-Ddory2_q4_up4` | 3072 → 12288 single-token Q4_K with ReLU² | 3072 → 1536 |
| `-Ddory2_q4_gdp4` | All-Q4_K grouped GDP input | 3680 → 1840 |
| `-Ddory2_q4_gdp4` | Mixed GDP input with Q6_K V | 2912 → 2224 |

The mixed kernel assigns the same 1,536 six-row tiles to V, then
688 eight-row tiles to K, Q, Z, alpha and beta. The 128-thread path
packs two tiles per group. The GDP flag also covers small verifier
batches. The FFN flag leaves the G32 sidecar and prefill GEMM alone.
Omit both flags to retain the two-row schedule.

### Measurement

Each process used the same Six 8 selection, `-Ddory2_first_sparse6`,
a 50-token code prompt, two passes and 160 greedy steps without
drafting. Each had a warmup and three timed repeats separated by at
least 8.2 seconds. Each launch and repeat required three fresh GPU
utilization readings at or below 10%. A wall time qualified with
at least 1,370 MHz weighted by active residency, 70% sample coverage
and 70% GPU activity. The replay rejected invalid or delayed sample
windows and checked generated IDs and the final FP32 logit digest.
In-command counter profiles were measured separately.

All four integrated binaries matched the frozen Six 8 logits for
the two prompts. Offline g14s compilation also produced identical
machine code for the default and original schedules and for each
flag combination and its corresponding prototype. The unrelated
Q4_K matvec entry point was unchanged in all four compilations.

The first complete set ran GDP alone, control, FFN up alone
and both in separate processes. The following table uses the best
qualifying repeat for each binary across all integrated series.
GPU time is the union of the command intervals in that same repeat.

| Four-row paths | Eligible | Tokens/s | Active MHz | GPU ms/token | Outside GPU ms/token |
| --- | ---: | ---: | ---: | ---: | ---: |
| Neither | 5/6 | 83.845 | 1389.33 | 11.7523 | 0.1745 |
| FFN up | 4/9 | 83.845 | 1398.00 | 11.7769 | 0.1499 |
| GDP input | 5/6 | 83.693 | 1396.70 | 11.8203 | 0.1281 |
| Both | 5/9 | 81.754 | 1396.22 | 12.0608 | 0.1710 |

In the first set the control reached 82.523 t/s at 1392.36 MHz.
FFN up alone reached 83.592 at 1393.40 MHz and GDP alone reached
83.539 at 1393.32 MHz. Only 0.0214 and 0.0042 ms of their respective
0.1549 and 0.1473 ms per-token leads came from GPU command intervals.

Reversing the three individual launches put the control ahead of GDP.
All three FFN up repeats missed the clock threshold in that order.
A further FFN up series tied the control to three decimals at a higher
clock. Its GPU time was still 0.0246 ms longer per token. The joint
schedule lost 2.49% in wall throughput. Leave both switches disabled
by default. Reaching 90 t/s from this control would require another
0.816 ms per step.

### In-command timings

The fastest qualified counter runs both reached 1398 MHz. Five of
nine control repeats and two of three combined repeats qualified.
Each generated step still dispatched 21 Q4_K FFN up projections,
12 G32 up projections and 17 of each GDP input type.

| Sampled ms per token | Control | Four rows | Change |
| --- | ---: | ---: | ---: |
| Q4_K FFN up | 1.3749 | 1.4492 | +0.0744 |
| G32 FFN up, unchanged | 1.0678 | 1.0636 | −0.0043 |
| All-Q4_K GDP input | 1.2808 | 1.3588 | +0.0780 |
| Mixed GDP input | 1.6396 | 1.6779 | +0.0383 |

The targeted dispatches cost about 0.191 ms more per token at the
same clock. Against the earlier 1385.03 MHz control the increase
was 0.123 ms. Deltas use the unrounded timestamps. Counters change
command boundaries, so use the unsplit graph for ranking. The layouts
still bind 445,906,944 bytes of Q4_K FFN up and 594,100,224 bytes
of Q4_K GDP per step. These are logical matrix extents across visits.
They do not measure physical DRAM traffic or occupancy.

### Other schedules

The prototype builds used the same Six 8 weights and timing rules.
They were compiled separately from the integrated switches. Use the
control in each table for comparisons within that family. Every
prototype reproduced all 42,205,184 Six 8 logits on the two prompts.

| Prototype | Eligible | Tokens/s | Active MHz |
| --- | ---: | ---: | ---: |
| Original two-row control | 6/12 | 84.244 | 1398.00 |
| Four Q4_K rows per SIMD in FFN up | 2/6 | 83.235 | 1385.83 |
| Four Q4_K rows per SIMD in GDP input | 2/6 | 80.889 | 1396.41 |
| One Q4_K row per SIMD in both paths | 1/3 | 80.982 | 1394.69 |
| Three Q4_K rows per SIMD in FFN up | 3/6 | 83.373 | 1398.00 |
| Sequential Q4_K half-blocks in both paths | 6/9 | 84.082 | 1398.00 |
| Two packed scale loads for Q6_K V | 6/9 | 84.642 | 1398.00 |
| Paired G32 linear loads and SIMD shuffles | 3/6 | 82.747 | 1398.00 |

The fastest prototype replaced four scalar scale reads with two
packed four-byte reads and selected the same four signed values.
This changed only the mixed GDP kernel in the offline compilation.
All 4,100 scale checks passed, including negative values and all
four legal scale offsets. The best wall speed beat the prototype
control by 0.47% at 1398 MHz. Their command intervals covered 11.6881 and
11.7357 ms per token, respectively. The separate confirmation series
ran half-blocks, control and packed scales at 1398 MHz. Their best
speeds were 84.082, 84.244 and 84.054 t/s, respectively.

The fastest qualified profiles at 1398 MHz put mixed GDP at 1.6396
versus 1.6265 ms per token. The unchanged all-Q4_K GDP kernel also
fell from 1.2808 to 1.2706 ms. The reductions were 0.798% and
0.794%, respectively. The change in mixed GDP closely tracked that
of the unchanged projection, and the wall lead did not repeat.
Keep these prototypes out of the runtime. The best prototype still
needs about 0.703 ms less per token for 90 t/s and falls short of
the earlier 85.841 t/s.

### Numerical scope

The combined build reproduced the code and story reference IDs and
all 84,410,368 FP32 logits for the two G32 selections (Six 8 and
Six 21). These checks covered 161 positions per prompt, including
the first prediction, with 131,072 logits per position. Each run
also compared the resident G32 buffers against the selected weights.

A fresh BF16 teacher run reproduced all 84 archived prompt and
policy summaries exactly, including RMS. All three policies used the
same two-pass teacher tokens.

| Policy | Top-1 matches / 1,765 | Mean KL | Change vs Q4_K_M |
| --- | ---: | ---: | ---: |
| Q4_K_M | 1,618 | 0.036711088 | — |
| Six 8 | 1,620 | 0.035872847 | −2.28% |
| Six 21 | 1,623 | 0.035529186 | −3.22% |

On the last eight prompts, Six 8 and Six 21 lowered mean KL by
4.09% and 4.73% but retained 449 and 445 of 485 top-1 predictions
against 450 for Q4_K_M. The measured advantage comes from G32
selection and varies by prompt. Changing the Q4_K schedule preserved
it on this comparison.

### Checks and rollback

In the integrated build the grid assertions inspect the dispatched
pipeline and number of groups. The tests also compare against strict
projections and check output guards. All 13 Metal examples passed
in each of three builds, with default settings, with both new flags
plus first-active, and with both new flags plus quad, compact GDP
and fast Q4/Q6. The CPU suite passed 55 examples including the
scratch G32 pair-load mapping test. A separate enumeration of both
GDP formats at 64 and 128 threads covered every row once and rejected
a deliberately stale four-row stride.

Use the paths and sampling procedure in
[Repeating the command trace](#repeating-the-command-trace).
Build separate executables for each flag combination. For example,
the following builds both switches together and runs the numerical
spec. The final driver invocation alone produces an unranked trace.

```sh
flags=(-Ddory2_first_sparse6 -Ddory2_q4_up4 -Ddory2_q4_gdp4)
DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 400 15400 spec \
  "${flags[@]}" spec/dory2_quant_metal_spec.cr --link-flags "$LINK"
scripts/run_safe.sh "$(command -v crystal)" 300 8200 build --release \
  "${flags[@]}" scripts/dory2_reference/profile_g32_commands.cr \
  --link-flags "$LINK" -o build/dory2_input_up
scripts/run_safe.sh build/dory2_input_up 590 16384 \
  "$SIX8_DIR" newcode.ids 160 3 8200 six forward
```

Recheck the full graph and per-position numerical comparisons after
changing the model, selected matrices, compiler, device or Metal driver.

## Lossless Six metadata and Q6_K GDP V compaction on M2 Max

The two switches below keep the same quantized weights and the same
two-pass graph as the Six control. Both default to off.

* `-Ddory2_six_slim` uses the existing 1,744-byte Compact layout in
  the Six schedule. The 1,840-byte Stripe row stores a 256-byte
  register record area. A 12-byte Gaussian mask, a count with padding
  and 144 bytes of paired 12-bit descriptors replace that area. The
  48-byte scale table and 1,536 bytes of codes retain their contents. Each SIMD group reconstructs all 96
  group IDs in threadgroup memory before the six waves. Transition
  and ordinary Stripe still use their own layouts.
* `-Ddory2_gdp_slim` packs only the Q6_K V inputs of grouped GDP
  decode. Each 256-weight block drops the first signed scale equal
  to −128 and stores its index in four bits. The 2,514-byte row
  contains 2,304 code bytes, 180 retained scales, 24 bytes for the
  original half multipliers and six index bytes. This keeps the code
  and multiplier planes two-byte aligned. The kernel inserts the
  missing scale and translates the other indices before the unchanged
  dot product. Any block without −128 keeps **the whole matrix** on
  the native 2,520-byte stride and shader. The original mapping
  remains available to prefill and standalone projections. This switch
  is independent of the existing Q4_K GDP compact option.

### Decode weights and memory use

The two-pass Six 8 policy visits eight selected FFN matrices 12 times
and uses 21 other native FFN up projections. GDP visits 13 distinct
Q6_K V matrices 17 times. All 1,437,696 V blocks contained −128,
including 20,578 with more than one such scale. The graph profilers
record the lengths of the weight views used for decode. The unique
columns count each physical tensor once. The per-step columns count
each logical visit.

| Stage | Unique bytes, original | Unique bytes, slim | Bytes/step, original | Bytes/step, slim |
| --- | ---: | ---: | ---: | ---: |
| FFN up | 499,384,320 | 489,947,136 | 717,225,984 | 703,070,208 |
| GDP input | 679,919,616 | 679,200,768 | 988,913,664 | 987,973,632 |

Together the two stages bind 15,095,808 fewer bytes per step (0.885%).
FFN up saves 9 MiB of Metal buffer storage. GDP allocates an additional
301,197,312-byte decode buffer while retaining the GGUF mapping, so
the combined build adds 278.24 MiB in buffer allocations. The file
size is unchanged. The archived Metal System Trace counter still
reported zero read bandwidth on all four rings with over 99.97%
coverage. These byte counts establish the physical sizes of the
selected representations. They cannot determine DRAM transactions,
cache hits or process RSS.

An enumeration of the source offsets in `g32_five.metal`,
`g32_compact.metal` and `gdp_q4_decode.metal` gives two different
predictions. Counting each address once per row, Six drops from
1,840 to 1,741 bytes (three padding bytes are unused), and V drops
from 2,520 to 2,514 bytes. Counting the width of each source load
for each lane separately, Six rises from 2,176 to 2,464 bytes and V
from 3,456 to 3,600. Every lane reads the same Six mask and count.
For V, sixteen lanes each read an index byte per block while only
four skip a scale. Per step, the number of distinct source bytes
drops by 15,538,176, while the sum across lanes grows by 65,028,096
bytes. The enumeration covers all 97 possible counts of linear
groups and every omitted-scale index. Compiler optimizations, coalescing
and caches can change the number of requests reaching memory.

### Isolated full-graph timings

Each build includes `-Ddory2_first_sparse6`. Run the four builds in
table order and again in reverse, in separate processes with one
warmup and three timed repetitions each. The 50-token code prompt
precedes 160 queued greedy steps without drafting. Require three fresh
GPU utilization samples at or below 10% before launch and each timed
repetition. Rank the fastest wall rate with active-residency-weighted
frequency at least 1370 MHz, coverage and activity each at least 70%,
and valid sample delivery. The GPU column is the command interval
union for that same winning repetition.

| Slim build | Eligible | Tokens/s | Active MHz | GPU ms/token | Outside GPU ms/token |
| --- | ---: | ---: | ---: | ---: | ---: |
| Neither | 6/6 | 84.288 | 1398.00 | 11.6390 | 0.2251 |
| FFN up | 6/6 | 84.456 | 1398.00 | 11.7208 | 0.1198 |
| GDP input | 6/6 | 83.724 | 1398.00 | 11.8125 | 0.1315 |
| Both | 6/6 | 83.380 | 1398.00 | 11.8351 | 0.1582 |

FFN up alone led the control by 0.20% on the wall clock. Its GPU
commands took 0.0818 ms longer per token. In reverse order it reached
81.916 t/s at 1395.04 MHz against the control's 83.148 at 1393.44 MHz.
GDP input lost 0.67% and the joint build lost 1.08% on the best
qualifying runs. Keep both switches off by default. The control needs
to save 0.753 ms per token to reach 90 t/s.

The in-command profiler yielded one eligible control window out of
three and two joint windows out of fifteen. The best windows ran at
1394.69 and 1383.07 MHz, respectively. The 12 G32 up dispatches
took 1.0800 and 1.2188 ms per step. The 17 grouped GDP inputs with
a Q6_K V projection took 1.7000 and 1.8451 ms. The unchanged Q4_K
up dispatches took 1.4231 and 1.4249 ms, and the unchanged all-Q4_K
GDP inputs took 1.3252 and 1.3293 ms. The changes concentrate in
the two new decoders. Instrumentation splits Metal passes, and the
small number of eligible profiles limits attribution. Only the
unsplit series enters the speed comparison.

Offline compilation of the actual Metal source strings for
`applegpu_g14s` reproduced the original six entry point bodies with
both switches off. Only Six changed among these bodies with both
enabled. Its text grew from 8,364 to 9,338 bytes. The new V decoder
contains 6,610 bytes versus 5,794 for the native one. Static code
size does not measure instructions executed per token.

### Separate test of BF16-derived Q4_K V weights

A scratch probe repacked V directly from BF16 with
`quantize_row_q4_K_ref` and used the changed views for prefill and
both decode passes. On four selection and audit prompts (256 positions),
reducing all 13 Q6_K V matrices to Q4_K raised mean KL against BF16
by 5.41% relative to Q4_K_M. Reducing just the four repeated matrices
raised it by 3.25%. The early single-visit set (0, 2, 4, 9) lowered
it by 3.29%, so that set advanced to a separate 28-prompt check.

The early set cut 29,196,288 bytes per step and added 63,700,992
bytes of separate Q4_K buffers. It reached 85.828 t/s at 1398 MHz
(4/6 qualifying) versus 85.072 at 1398 MHz (3/3) for its separate
pilot control. Both produced the same 161 code IDs. The first story
difference was at token seven. No FP32 logit row was identical to
Six 8 on either prompt.

Combining the early V replacement with slim Six removed 43,352,064
bound bytes per step relative to Six 8. It reproduced all 42,205,184
FP32 logits of the early variant on code and story. Only one of
twelve repetitions qualified, at 81.372 t/s and 1376.40 MHz.
That single sample gives little evidence about the size of the
slowdown relative to the early variant.

On 1,765 positions the early set retained 1,624 BF16 top-1 IDs
at mean KL 0.036102895. Its KL was 1.66% lower than Q4_K_M
overall but 0.10% higher on the first 20 prompts and 5.74% lower
on the last eight. It also had higher overall KL than unchanged
Six 8. Keep the changed weights outside the runtime.

### Numerical checks and rollback

The default and slim CPU suites each passed 68 examples. The Metal
projection suite passed 13 examples per build with both switches off,
both on with first-active, and with Q6_K compaction plus compact Q4_K,
quad GDP, four-row Q4_K and fast Q4/Q6. Both Six layouts passed ten
Metal examples each, including pre-reduction comparisons for 0–96
linear groups. A separate checker rebuilt the expected masks and
descriptors from the archived Stripe rows and rejected eight corruptions.
For every compressed V block it compared the codes, multiplier, omitted
index and retained scales against the mapped GGUF.

In a private GGUF fixture, removing the only −128 scale from one
block of layer 0 switched just that matrix back to native Q6_K.
The other 12 matrices still used the slim layout. The Metal
projection check passed with the fallback and on the original model.

All four integrated builds reproduced the reference IDs and every
FP32 logit for the Six 8 code and story trajectories. The joint build
also matched Six 21. Together the two selections cover 84,410,368
logits (two prompts × 161 positions × 131,072 logits per selection).

The joint build reproduced all 84 archived prompt and policy
summaries, including RMS. On 28 prompts and 1,765 BF16 teacher
positions, Q4_K_M retained 1,618 top-1 IDs at mean KL 0.036711088.
Six 8 retained 1,620 at 0.035872847 (−2.28%) and Six 21 retained
1,623 at 0.035529186 (−3.22%). The advantage comes from the G32
selection. On the last eight prompts both selections lowered KL but
retained only 449 and 445 of 485 IDs versus 450 for Q4_K_M.

To reproduce, follow [Repeating the command trace](#repeating-the-command-trace)
with the Six 8 manifest. Build separate binaries, varying the two
slim switches independently. With the model paths and bridge flags
set, this example runs the joint CPU and Metal checks and emits an
unranked command trace. Run the Metal checks on an idle GPU.

```sh
scripts/run_safe.sh "$(command -v crystal)" 240 8200 spec \
  -Ddory2_gdp_slim -Ddory2_six_slim \
  scripts/dory2_reference/g32_{six_slim,stage_labels,split,compact,command_spans,stage_clock}_spec.cr \
  spec/dory2_{activation_quant,weight_calibration,gdp_compact,gdp_slim,inspector,qbit_reconstruction}_spec.cr \
  --link-flags "$LINK"
flags=(-Ddory2_first_sparse6 -Ddory2_gdp_slim -Ddory2_six_slim)
for suite in spec/dory2_quant_metal_spec.cr scripts/dory2_reference/g32_split_metal_spec.cr
do
  DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 400 15400 spec \
    "${flags[@]}" "$suite" --link-flags "$LINK" || exit 1
done
scripts/run_safe.sh "$(command -v crystal)" 300 8200 build --release \
  "${flags[@]}" scripts/dory2_reference/profile_g32_commands.cr \
  --link-flags "$LINK" -o build/dory2_slim
scripts/run_safe.sh build/dory2_slim 590 16384 \
  "$SIX8_DIR" newcode.ids 160 3 8200 six forward
```

Omit the slim flags to restore the original bindings. Rerun both
the numerical comparisons and the isolated series after changes to
the model, selection, kernel, compiler, driver or device.

## Activation-aware Q4_K for GDP V on M2 Max

The opt-in experiment keeps Six 8 and changes selected Q6_K V
projections. It uses the existing grouped Q4_K Metal kernels for prefill
and both decode passes. No correction buffer, extra projection, or
drafting runs at inference time. The original GGUF stays mapped.
Each replacement allocates another 15,925,248 bytes in the research
loader and reduces the bound weight extent by 7,299,072 bytes per
logical visit. These counts describe bindings, not measured DRAM reads.

### Fitting and local checks

Start with ordinary Q4_K from the original BF16 tensor. The offline
fitter changes only the 4-bit codes. It preserves both half values
and all packed scale and minimum descriptors in each 144-byte block.
For activation rows X, teacher weights W, decoded candidate Q, and a
chosen anchor A, the objective is

```text
||X (W - Q)^T||_F^2 + ridge * sum_ij ||X[:,j]||_2^2 (Q[i,j] - A[i,j])^2
```

At each coordinate the fitter tests adjacent representable codes.
A move must reduce both the raw calibration error and the regularized
objective. Within a 32-weight group it updates gradients with the
full 32 by 32 Gram block. After each group it updates the projection
residual for the entire row. This retains correlations across groups
without storing a full Hessian.

The BF16 Metal session captured the last 48 normalized GDP inputs per
prompt after evaluating the prefix. Eight prompts supplied the fit,
with 384 rows for each single-visit matrix and 768 for each repeated
one. The same physical tensor serves both visits. Six other prompts
checked relative L2 error on BF16 inputs, separately for each of 17
logical visits. The table averages those prompt and visit errors equally.
Four of the six also served for full-graph policy selection.

| GDP V weights | Calibration | Six other prompts | Better than plain Q4_K out of 102 |
| --- | ---: | ---: | ---: |
| Original Q6_K | 0.013607 | 0.013686 | 102 |
| Ordinary Q4_K | 0.053981 | 0.054322 | — |
| Q4_K anchor, ridge 0.02, two sweeps | 0.013944 | 0.064452 | 7 |
| Q4_K anchor, ridge 4, one sweep | 0.033911 | 0.047495 | 98 |
| BF16 anchor, ridge 12, one sweep | 0.030371 | 0.045112 | 102 |

The weak penalty overfit the calibration rows. The last policy reduced
the error on the six other prompts by 16.96% relative to ordinary Q4_K.
It still had 3.30 times the local error of the original Q6_K.
Repeating this fit reproduced all 13 ordinary and 13 compensated
payloads, both manifests and every per-prompt score byte for byte.

### Selecting the matrices

On four prompts and 256 BF16 teacher positions, lower KL was the
selection criterion. All replacement policies below used Six 8.
The early set advanced to the held-out comparison before evaluating
any candidate on that set.

| Policy | Physical IDs | Visits | BF16 top-1 | Mean KL |
| --- | --- | ---: | ---: | ---: |
| Native Q4_K_M | — | 0 | 232 | 0.038020194 |
| Six 8, unchanged V | — | 0 | 228 | 0.036422436 |
| Ordinary Q4_K, early | 0, 2, 4, 9 | 4 | 230 | 0.036769991 |
| BF16 anchor, early | 0, 2, 4, 9 | 4 | 230 | 0.036219603 |
| BF16 anchor, repeated | 14, 25, 30, 35 | 8 | 229 | 0.038100357 |
| BF16 anchor, late | 41, 44, 46, 48, 50 | 5 | 225 | 0.037185090 |
| BF16 anchor, single visits | Early and late | 9 | 228 | 0.036988555 |
| BF16 anchor, all | All three sets | 17 | 228 | 0.038570332 |

The compensated early set beat both ordinary Q4_K and unchanged Six 8
on screening KL. Replacing all 13 reduced bound bytes by 124,084,224
per step but raised KL by 1.45% relative to native Q4_K_M. This case
advanced as a speed diagnostic only.

### Teacher agreement on 36 prompts

These prompts were separate from the calibration and selection sets.
Twenty-eight were used in prior Dory experiments. Eight more were
frozen before testing the candidates. At each of up to 64 positions
per prompt, each policy received the same BF16 continuation. Top-1
counts matches to the BF16 greedy token. KL is the mean forward KL
from BF16 over all scored positions, weighted by position count.

| Policy | Prior 28, top-1 / 1765 | KL | New 8, top-1 / 486 | KL | Total top-1 / 2251 | KL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native Q4_K_M | 1618 | 0.036711088 | 451 | 0.031126978 | 2069 | 0.035505456 |
| Six 8, unchanged V | 1620 | 0.035872847 | 454 | 0.031221149 | 2074 | 0.034868527 |
| Ordinary Q4_K, early | 1624 | 0.036102895 | 455 | 0.030569572 | 2079 | 0.034908228 |
| Compensated, early | 1621 | 0.036221737 | 455 | 0.030781530 | 2076 | 0.035047174 |
| Compensated, all (exploratory) | 1622 | 0.037665791 | 456 | 0.032216516 | 2078 | 0.036489271 |

Relative to Q4_K_M the compensated policy retained seven more IDs
and lowered KL by 1.29%. It lowered KL on 19 of 36 prompts. Dropping
one prompt at a time preserved both aggregate gains, with 4 to 8
additional IDs and 0.53% to 2.01% lower KL. On the eight new prompts
alone, removing the station prompt reversed the KL advantage. These
are agreement measures on a fixed sample, not general accuracy claims.

Unchanged Six 8 retained two fewer IDs but had 0.51% lower KL than
the compensated policy. The latter only improved KL on 11 of 36
prompts versus Six 8.

The direct control matters most. At identical size and selection,
compensation lowered local relative L2 by 14.65% on the 24 early
prompt and visit pairs, from 0.042932 to 0.036645. Yet its KL on the
full model rose by 0.40% and it lost three matches versus ordinary
Q4_K. Dropping one prompt at a time still left KL higher and top-1
lower. The local fit and four-prompt screen both failed to predict
that result. Keep the fitter opt-in. A subsequent calibration objective
should be tested against the output of the GDP block and final logits
on a new sample before adopting it.

The exploratory 13-matrix check followed the timing result. Its
nine extra matches versus Q4_K_M came with 2.77% higher KL overall
and 3.50% higher KL on the eight new prompts. It failed the joint
quality criterion of higher top-1 retention and lower KL.

### Isolated generation

All timing runs used the same release binary with the first-pass
sparse Q6_K path and one overlay policy per process. The two-pass
greedy queue generated the first code token during prefill and then
timed 160 decode steps without drafting. Each process had an untimed
warmup, three measured runs and at least 8.2 s between them. Launch
and every measured run required three fresh GPU readings at or
below 10% utilization. Require at least 70% telemetry coverage,
70% GPU busy time and 1370 MHz active frequency before rounding.
Rank by the fastest eligible wall time, including queue gaps.

| Six 8 V policy | GDP input bytes/step | Eligible | Best t/s | Active MHz | GPU ms/step |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unchanged | 988,913,664 | 1/9 | 84.017 | 1395.92 | 11.7468 |
| Ordinary Q4_K, early | 959,717,376 | 6/9 | 84.634 | 1391.25 | 11.7002 |
| Compensated, early | 959,717,376 | 4/9 | 83.937 | 1378.89 | 11.7971 |
| Compensated, all | 864,829,440 | 4/9 | 87.286 | 1398.00 | 11.2789 |

GPU time is the union of command intervals for the best wall run.
An earlier fitted series had co-delivered frequency samples during
its third run. The entire series was discarded and repeated. An
initial control from a different build is also excluded. Because
only one control run qualified and clocks differed, small differences
between the early policies and the control are inconclusive. Both
early variants use the same kernels and binding sizes. The fastest
diagnostic saved 124,084,224 bound bytes per step and reached a
second series best of 87.269 t/s at 1395.14 MHz. No variant reached
90 t/s.

The two early policies produced the same 161 code IDs as unchanged
Six 8. Their story continuations differed at token seven. Replacing
all 13 changed the code continuation at token 48, so the diagnostic
also changes the workload. The generation CLI reproduced the fitted
code IDs. A separate replay of the compensated early set matched all
42,205,184 FP32 logits on the two trajectories bit for bit.

The CPU checks passed 74 Crystal examples and nine Python tests.
Independent decoding with GGML matched the fitted payloads across
368,050,176 weights, with 10,289,152 codes changed from ordinary
Q4_K and every header preserved. The Metal test compared 1,677,312
outputs bit for bit across grouped and standalone projections.

### Reproduction and rollback

Use the Six 8 selection, model variables and bridge flags from
[Repeating the command trace](#repeating-the-command-trace).
Set `GGML` to the compatible local libggml-base library. The library
is used for offline encoding only. Set `P` to the prompt directory,
`OUT` to a new working directory, and `SIX8_DIR` to the Six 8 trial.
The following commands use zsh or bash on Apple Silicon. A prompt
must contain at least 50 tokens for this capture. The Python tools
use NumPy. Use a compatible GGML build that exports the reference
Q4_K row quantizer.

```sh
set -e
s=scripts/dory2_reference
mkdir "$OUT"
clang++ -std=c++17 -O3 -DACCELERATE_NEW_LAPACK "$s/gdp_v_fit.cpp" \
  -framework Accelerate -o "$OUT/fit"
for tool in gdp_v_matrices gdp_v_inputs compare_gdp_v g32_generate profile_g32_commands
do
  scripts/run_safe.sh "$(command -v crystal)" 300 8800 build --release \
    -Ddory2_first_sparse6 "$s/$tool.cr" --link-flags "$LINK" -o "$OUT/$tool"
done
train=(train{1,2,3,4,5,6,7,8}.ids)
eval_ids=({select1,select2,audit1,audit2,test1,test2}.ids)
scripts/run_safe.sh "$OUT/gdp_v_matrices" 300 8800 \
  "$DORY2_GGUF" "$DORY2_Q4_GGUF" "$OUT/matrices"
scripts/run_safe.sh "$OUT/gdp_v_inputs" 1200 15500 \
  "$DORY2_GGUF" "$DORY2_Q4_GGUF" "$OUT/inputs" 48 \
  "$P/"train{1,2,3,4,5,6,7,8}.ids "$P/"{select1,select2,audit1,audit2,test1,test2}.ids
scripts/run_safe.sh "$(command -v python3)" 1200 9000 -B "$s/gdp_v_pack.py" fit \
  --fitter "$OUT/fit" --library "$GGML" --inputs "$OUT/inputs" \
  --matrices "$OUT/matrices" --output "$OUT/v" --anchor bf16 --ridge 12 --passes 1 \
  --train "${train[@]}" --evaluate "${eval_ids[@]}"
for policy in plain fit
do
  python3 -B "$s/gdp_v_pack.py" subset "$OUT/v/$policy" "$OUT/$policy-early" 0 2 4 9
done
scripts/run_safe.sh "$OUT/compare_gdp_v" 600 17100 \
  "$OUT/plain-early" "$OUT/fit-early" 64 "$SIX8_DIR" "$P/"{select1,select2,audit1,audit2}.ids
scripts/run_safe.sh "$OUT/g32_generate" 300 16384 \
  "$SIX8_DIR" six "$P/newcode.ids" 161 "$OUT/fit-early"
```

Run the CPU tests and the optional Metal check with the fitted directory.
The latter checks the uploaded bytes, untouched bindings, and grouped
versus standalone V for one decode row and 13 prefill rows on all 13
matrices. Run each GPU command separately on an idle device.

```sh
python3 -B -m unittest discover -s "$s" -p 'gdp_v_*_test.py'
scripts/run_safe.sh "$(command -v crystal)" 240 8200 spec \
  "$s/gdp_v_trial_spec.cr" --link-flags "$LINK"
DORY2_GPU_TESTS=1 DORY2_GDP_V_DIR="$OUT/v/fit" \
  scripts/run_safe.sh "$(command -v crystal)" 300 16384 spec \
  -Ddory2_first_sparse6 "$s/gdp_v_trial_metal_spec.cr" --link-flags "$LINK"
scripts/run_safe.sh "$OUT/profile_g32_commands" 590 16384 \
  "$SIX8_DIR" "$P/newcode.ids" 160 3 8200 six forward "$OUT/fit-early"
```

Run the comparison with the 36 separate prompt files to measure
teacher agreement. The joint comparison holds the teacher logits
for each supplied prompt in memory. Small batches use less memory.
The last command alone produces an unranked trace. Collect synchronized
GPU telemetry and apply the clock and utilization filters before ranking.
Omit the final overlay directory in the generator or profiler to restore
unchanged Six 8. The loader rejects compact Q4_K GDP builds. Refit and
repeat the comparisons after changing the model, calibration corpus,
selection, loader or kernels. Repeat timing after a device, compiler or
driver change.

## Fitting Q4_K V against both GDP block outputs

The previous fit reduced V projection error while losing teacher agreement
to ordinary Q4_K on the same four matrices. This experiment changes the
offline objective. It keeps Six 8, the Q4_K layout and the existing Metal
kernels. Only the codes in selected V rows can change. The fitted directory
uses the same optional overlay as the preceding experiment.

### What the fitter minimizes

`gdp_block_inputs.cr` uses a diagnostic hook on BF16 prefill. It captures
each complete normalized input sequence from position zero and the
`ssm_out` result before scratch reuse. The target is the GDP contribution
to the residual, multiplied by `1 + gate` where modulation is present.
The incoming hidden stream is common to the two sides and is excluded
from the normalization. The FP32 gate multiplication is reconstructed
from the captured tensors, before adding the residual. This is a local
objective with frozen BF16 inputs. Errors arriving from earlier quantized
layers only enter the subsequent full-graph comparison.

`gdp_block_replay.cr` starts with fresh convolution and recurrence state
for each prompt and logical visit. It runs the native input projections,
GDP core and output projection on Metal. A short suffix would discard
the prefix state, so the capture takes complete prompts of 1 to 256
tokens. The BF16 replay must reproduce every captured target bit for bit.
For quantized replays all non-V weights come from the same Q4_K_M model.

One choice controls 384 recurrent channels in each of three 3072-row
steps of a physical V matrix. This keeps each normalization group intact.
Each selected row includes all 1728 bytes of codes and quantization
parameters. The fitter requires identical Q4_K headers across alternatives.
The four repeated matrices share their choices across both visits
(14/38, 25/49, 30/54 and 35/59). All 13 matrices cover 17 logical visits.

Let `B` be the measured output with ordinary Q4_K V, `T` the BF16 target,
`Y` the recurrent output before `ssm_out`, `W` the quantized output
projection decoded to FP32 and `D` the effective gate. For group `g`,
candidate `k` and choices `c`, the fitter uses

```text
delta[g,k] = ((Y[k][:,g] - Y[0][:,g]) @ W[:,g].T) * D
loss(c) = mean_prompt,visit ||B + sum_g delta[g,c[g]] - T||² / ||T||²
```

The loss weights each prompt and logical visit equally within a physical
matrix. The FP64 Gram matrix retains interactions between groups after
the dense projection. The solver enumerates all assignments in batches
of 8192 with zero penalty here. This search is exhaustive for the
quadratic model. Metal reduction order can change a close comparison.
`--replay` recomputes the chosen bytes, checks each pre-projection
group bit for bit, bounds relative L2 reconstruction error at 0.00002
and rejects any matrix whose measured training loss exceeds the best
uniform candidate beyond 1e-12.

### Local experiment

The same eight prompts as in the previous experiment supplied the
V candidates. Eight different prompts (578 tokens) supplied the block
objective. Another eight (565 tokens) supplied 136 evaluation pairs.
Four of those eight also served for subset selection. Repeated capture
and a release rebuild reproduced the inputs and targets byte for byte.
All 272 BF16 replay outputs matched. The scores below are measured
relative squared errors of the gated GDP contribution on the evaluation
pairs. The repeated columns use 32 pairs each.

| V policy | All visits | Repeated, pass 1 | Repeated, pass 2 |
| --- | ---: | ---: | ---: |
| Original Q6_K | 0.004679074 | 0.003399511 | 0.003614190 |
| Ordinary Q4_K | 0.006165292 | 0.004602163 | 0.004919491 |
| BF16 anchor, ridge 12 | 0.005688129 | 0.004182784 | 0.004407729 |
| Four-way block fit | 0.005687499 | 0.004182784 | 0.004407729 |
| Five-way block fit | 0.005688398 | 0.004174879 | 0.004405082 |

The primary bank contained ordinary Q4_K, BF16 ridge 12, Q4_K ridge 4
and Q4_K ridge 0.02 from the preceding study. The solver evaluated
65,536 combinations per matrix. Of 104 groups, 102 kept BF16 ridge 12.
Group 6 of layer 0 used Q4_K ridge 4 and group 3 of layer 41 used ordinary
Q4_K (zero-based). None of the repeated groups changed. Measured error
fell 7.75% versus ordinary Q4_K and only 0.011% versus uniform ridge 12.

Before measuring either fitted policy on the full graph panel, a second
bank replaced the unused weak penalty with BF16 ridge 4 and added BF16
ridge 36. The 390,625 assignments per matrix yielded 60 groups at ridge
12, 39 at ridge 4 and five at ridge 36. The calibration mean fell 0.307%
versus uniform ridge 12. On separate inputs, 19 of 32 repeated groups
changed policy, reducing the two pass means by 0.189% and 0.060%.
The late-layer mean rose 0.132% and the overall mean rose 0.005%.
The largest relative L2 discrepancy between predicted and measured
mixed outputs was below 2.1e-6 over both searches. All selected groups
matched their source before the dense projection, bit for bit.

### Full-graph comparison

All 13 matrices were the primary test. The four-way early subset
(0, 2, 4, 9) advanced separately with the lowest KL of four subsets
on the four screening prompts. Its KL was 0.036185322 against 0.038020194
for Q4_K_M, with 230 versus 232 top-1 matches. The other subsets were
the repeated layers, the late layers and all single-visit layers.
The five-way fit was tested on all 13 without a new subset search.

The graph panel adds eight new prompts to the previous 36. It uses
the same BF16 continuations, up to 64 scored positions per prompt,
with position-weighted forward KL. Previous controls reuse checked
scores from the same release binaries and teacher references. The
new eight are shown separately because the other prompts have been
used to evaluate earlier experiments.

| Policy | Top-1 / 2755 | KL on 44 | Top-1 / 504 | KL on new 8 |
| --- | ---: | ---: | ---: | ---: |
| Native Q4_K_M | 2536 | 0.033900092 | 467 | 0.026730104 |
| Six 8, unchanged V | 2539 | 0.033494382 | 465 | 0.027357083 |
| Ordinary, early | 2545 | 0.033551852 | 466 | 0.027493909 |
| Ridge 12, early | 2542 | 0.033659694 | 466 | 0.027462832 |
| Four-way, early | 2542 | 0.033625686 | 466 | 0.027439446 |
| Ordinary, all | 2540 | 0.035426367 | 467 | 0.028300764 |
| Ridge 12, all | 2545 | 0.034970636 | 467 | 0.028188003 |
| Four-way, all | 2542 | 0.034949255 | 466 | 0.028151466 |
| Five-way, all | 2548 | 0.034883328 | 470 | 0.028360267 |

The four-way early subset retained six more teacher IDs than Q4_K_M
and reduced KL by 0.81% overall. Dropping any one prompt preserved
both signs. On the new eight alone it lost one ID and raised KL by
2.65%. The ordinary early control retained three more IDs and achieved
lower KL than the four-way early subset. Removing any single prompt
from the 44 preserved this disadvantage. The four-way all-layer fit
improved both aggregate measures versus ordinary all-layer Q4_K but
raised KL 3.10% versus Q4_K_M.

The five-way fit had the most top-1 matches, including three more
than Q4_K_M on the new prompts. Against ordinary all-layer Q4_K
it gained eight matches and reduced KL by 1.53% overall. Against
uniform ridge 12 it gained three matches and reduced KL by 0.25%,
but removing one prompt could reverse the KL gain. Against Q4_K_M
its KL rose 2.90% overall and 6.10% on the new eight. Both increases
survived removing any one prompt from the respective panels.
The joint requirement of lower KL and higher top-1 agreement rules
out both all-layer fits. Keep the early subset experimental too,
given the ordinary control and the reversal on new prompts.

### Separate two-pass generation runs

Each process used the same release binary, the first-pass sparse
Q6_K path and one policy. One warmup preceded three measurements
of 160 greedy steps after prefill, without drafting. Each launch and
timed window required three fresh GPU utilization samples at or below
10%. CPU utilization was unrestricted. Only the fastest eligible wall
run per policy is shown. Eligibility required at least 1370 active MHz
before rounding, 70% clock coverage and 70% GPU busy time. GPU ms/step
is the union of command intervals from that same run.

| Six 8 V policy | Eligible | Best t/s | Active MHz | GPU ms/step |
| --- | ---: | ---: | ---: | ---: |
| Unchanged | 3/6 | 84.968 | 1397.14 | 11.6136 |
| Ordinary, early | 2/6 | 83.319 | 1384.40 | 11.7541 |
| Four-way, early | 3/6 | 85.312 | 1390.86 | 11.5830 |
| Ordinary, all | 1/9 | 84.987 | 1397.67 | 11.5167 |
| Ridge 12, all | 3/6 | 85.470 | 1387.34 | 11.4341 |
| Four-way, all | 2/6 | 87.045 | 1393.56 | 11.3282 |
| Five-way, all | 3/6 | 85.911 | 1393.89 | 11.3819 |

One additional Six 8 control series was discarded because frequency
samples arrived together near a measured interval. Only one of nine
ordinary all-layer runs qualified. Three of those nine lacked valid
clock data. Every run in the second four-way all-layer series fell
below 1370 MHz, so its best result comes from the first series.

The fastest eligible run took 11.4883 ms per token. Metal commands
covered 11.3282 ms of that interval. Even eliminating all other time
would leave 0.2171 ms of GPU work above the 11.1111 ms budget for
90 t/s. No policy reached the speed target.

The 161 code IDs matched unchanged Six 8 for both early policies,
ordinary all-layer Q4_K and the five-way fit. The four-way all-layer
fit and ridge 12 agreed with each other and diverged from Six 8 at
token 48. Different continuations can change the amount of sparse
work. Small differences in the best times also depend on run count
and frequency. The mixtures reuse the same kernels and weight extent
as ordinary Q4_K at the same selection. Early overlays save 29,196,288
bound bytes per step and full overlays save 124,084,224. These figures
do not measure physical memory traffic.

Separate code and story replays reproduced all 42,205,184 FP32 logits
per mixed policy bit for bit. This checks repeatability within a policy.
The graph scores above measure changes between policies. The release
CLI reproduced the four-way all-layer code IDs. The CPU checks passed
20 Python tests and 74 Crystal examples. The grouped Metal projection
test passed on the four-way all-layer overlay. A boundary check matched
all 17 BF16 outputs on each of a 256-token and a one-token prompt,
in that order, with a session reset between them.

### Reproducing the block fit

Continue from the preceding V experiment with the BF16 ridge-12 fit
in `$OUT/v`. Use new output directories for each invocation. Keep `P`
outside the capture directories. Prompt arguments to the two fitters
are basenames. The capture takes paths. Run Metal jobs one at a time
after the idle check described above.

```sh
for tool in gdp_block_inputs gdp_block_replay
do
  scripts/run_safe.sh "$(command -v crystal)" 300 8800 build --release \
    -Ddory2_first_sparse6 "$s/$tool.cr" --link-flags "$LINK" -o "$OUT/$tool"
done
cal=(block{1,2,3,4,5,6,7,8}.ids)
ev=({select1,select2,audit1,audit2,test1,test2,winds,stamps}.ids)
scripts/run_safe.sh "$OUT/gdp_block_inputs" 900 16000 \
  "$DORY2_GGUF" "$DORY2_Q4_GGUF" "$OUT/capture" \
  "$P/"block{1,2,3,4,5,6,7,8}.ids \
  "$P/"{select1,select2,audit1,audit2,test1,test2,winds,stamps}.ids
make_v_candidate() {
  scripts/run_safe.sh "$(command -v python3)" 1200 9000 -B "$s/gdp_v_pack.py" fit \
    --fitter "$OUT/fit" --library "$GGML" --inputs "$OUT/inputs" \
    --matrices "$OUT/matrices" --output "$OUT/$1" --anchor "$2" \
    --ridge "$3" --passes "$4" --train "${train[@]}" --evaluate "${eval_ids[@]}"
}
make_v_candidate damped plain 4 1
make_v_candidate weak plain 0.02 2
make_v_candidate r4 bf16 4 1
make_v_candidate r36 bf16 36 1
replay_gdp_block() {
  local model="$1" output="$2"
  shift 2
  scripts/run_safe.sh "$OUT/gdp_block_replay" 900 16000 \
    "$model" "$OUT/capture" "$OUT/$output" "$@"
}
replay_gdp_block "$DORY2_GGUF" teacher
replay_gdp_block "$DORY2_Q4_GGUF" q6
replay_gdp_block "$DORY2_Q4_GGUF" ordinary "$OUT/v/plain"
replay_gdp_block "$DORY2_Q4_GGUF" anchor "$OUT/v/fit"
for name in damped weak r4 r36
do
  replay_gdp_block "$DORY2_Q4_GGUF" "trial-$name" "$OUT/$name/fit"
done
fit_gdp_block() {
  scripts/run_safe.sh "$(command -v python3)" 1200 7800 -B "$s/gdp_block_fit.py" \
    --inputs "$OUT/capture" --teacher "$OUT/teacher" --q6 "$OUT/q6" \
    --train "${cal[@]}" --evaluate "${ev[@]}" \
    --candidate "$OUT/ordinary" "$OUT/v/plain" \
    --candidate "$OUT/anchor" "$OUT/v/fit" \
    --candidate "$OUT/trial-damped" "$OUT/damped/fit" "$@"
}
for name in four five
do
  bank=(--candidate "$OUT/trial-weak" "$OUT/weak/fit")
  if [ "$name" = five ]; then
    bank=(--candidate "$OUT/trial-r4" "$OUT/r4/fit" \
          --candidate "$OUT/trial-r36" "$OUT/r36/fit")
  fi
  fit_gdp_block "${bank[@]}" --output "$OUT/$name"
  replay_gdp_block "$DORY2_Q4_GGUF" "mixed-$name" "$OUT/$name/fit"
  fit_gdp_block "${bank[@]}" --replay "$OUT/$name/fit" "$OUT/mixed-$name" \
    --output "$OUT/check-$name"
done
python3 -B "$s/gdp_v_pack.py" subset "$OUT/four/fit" "$OUT/block-early" 0 2 4 9
scripts/run_safe.sh "$OUT/compare_gdp_v" 600 17100 \
  "$OUT/v/plain" "$OUT/four/fit" 64 "$SIX8_DIR" "$P/"{select1,select2,audit1,audit2}.ids
python3 -B -m unittest discover -s "$s" -p 'gdp_*_test.py'
```

Use the comparison tool on disjoint prompts with the matching ordinary
and fitted sets. For timing, supply each overlay separately to the
single-policy profiler above. Omitting the overlay restores the original
V tensors. Refitting and a new full-graph comparison are necessary if
the inputs, candidate bank, GDP grouping, gate, model or kernels change.

## Adaptive GDP V precision across both Dory passes

The offline selector chooses one format per physical matrix and uses
the existing grouped Metal kernels. The stock Q4_K_M file has 23
physical GDP V matrices. Ten are already Q4_K. The other 13 account
for 17 of the 34 logical GDP visits. Layers 14, 25, 30 and 35 appear
twice. The selector changes both visits together. Layer 19 uses
ordinary attention and is excluded even though its V tensor is Q6_K.

### Search and independent quality check

The reference is greedy BF16 with two passes, separate caches and up to
64 scored positions per prompt, stopping at teacher EOS. Each candidate
sees the same BF16 continuation. Top-1 counts exact teacher token matches
and forward KL averages over positions, with the complete vocabulary at
each position. Native refers to the original Q4_K_M weights. Six 8 uses
the existing eight G32 FFN up matrices and keeps every original GDP V.
Both quantized controls use the same sparse Q6_K FFN down path.

1. Run native, Six 8 and 26 single-matrix substitutions on four probe
   prompts (256 positions). Each substitution starts from Six 8 and
   uses either ordinary Q4_K or the four-way GDP block fit above.
2. Estimate joint changes by adding the per-matrix deltas from Six 8.
   Use several ranking criteria with a beam of at most 64 states
   per layer to produce eight distinct joint candidates. Include sparse,
   medium, repeated-layer and single-bank alternatives. The additive
   estimate only proposes candidates. It cannot establish a quality gain.
3. Rerun both controls and all eight candidates on a separate set of eight
   prompts (486 positions). Keep lower KL and at least as many top-1
   matches as native. Among survivors, prefer the largest reduction in
   weight bytes over logical visits. Break ties by more matches, lower KL
   and policy ID.
4. Freeze the winner before evaluating a new panel. Require strictly
   better KL and top-1 agreement there. A failed audit returns the native
   quality choice without searching the audit set. A passing audit still
   needs a separate speed comparison. Production defaults stay unchanged.

Three candidates passed the joint selection check. Two converted three
visits each and matched 456 and 455 teacher tokens. The selector prioritized
savings after the quality check. It picked the mixture with eight visits
converted and 454 matches. It used ordinary Q4_K at layer 2 and fitted
Q4_K at 0, 4, 9, 14 and 25.
Layers 30, 35, 41, 44, 46, 48 and 50 kept Q6_K. This replaces six physical
tensors and eight logical visits, decreasing the bound weight extent by
43,794,432 bytes across unique matrices and 58,392,576 bytes per step.
The total GDP input extent fell from 988,913,664 to 930,521,088 bytes
per step (5.90%). The original mapping remains open. These counts do
not measure DRAM transactions or process memory savings.

| Panel | Positions | Native matches / KL | Six 8 matches / KL | Adaptive matches / KL |
| --- | ---: | ---: | ---: | ---: |
| Joint selection, 8 prompts | 486 | 451 / 0.031126978 | 454 / 0.031221149 | 454 / 0.030663886 |
| New audit, 12 prompts | 725 | 672 / 0.037563166 | 672 / 0.035670925 | 671 / 0.036520423 |
| Historical check, 36 prompts | 2269 | 2085 / 0.034494069 | 2085 / 0.033981289 | 2087 / 0.034895958 |
| Combined checks, 48 prompts | 2994 | 2757 / 0.035237254 | 2757 / 0.034390436 | 2758 / 0.035289324 |

The new audit is decisive. The mixture lost one match and reduced KL by
2.78% against native. Only five of twelve prompts had lower KL. Omitting
one prompt at a time changed the KL difference from −4.55% to +2.39%.
On the combined checks the mixture gained one match but increased KL by
0.15%. Compared with Six 8, the mixture raised combined KL by 2.61%.
That increase survived every single-prompt omission (+2.30% to +2.83%).
The historical panel had been used for earlier experiments. The selection
and probe prompts are excluded from both check panels. These panels
measure agreement with the BF16 teacher. Broader task accuracy remains
untested.

### Isolated Metal generation

The Apple M2 Max ran each configuration in a separate process using
the same release binary and code prompt. Each process ran one warmup
and three timed windows of 160 greedy decode steps after prefill, with
8.2 seconds of rest between windows and no drafting. Three fresh GPU
utilization samples at or below 10% were required before each launch
and measured window. The first two rounds ran in opposite order. One
of six adaptive windows qualified, so a third round tested all three
configurations again.

The table uses the fastest eligible wall time for each configuration.
Eligibility requires an unrounded active-residency mean of at least
1370 MHz, at least 70% clock coverage and at least 70% busy time.
GPU time is the union of command intervals in that same window.

| Configuration | Eligible | Best t/s | Active MHz | GPU ms/step | Wall ms/step |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native Q4_K_M | 7/9 | 88.601 | 1398.00 | 11.1659 | 11.2866 |
| Six 8 | 7/9 | 85.818 | 1398.00 | 11.5337 | 11.6525 |
| Six 8 + adaptive GDP V | 4/9 | 86.161 | 1398.00 | 11.4556 | 11.6062 |

All preflight readings were 0%. Every excluded window fell below the
frequency floor. The adaptive peak differed by +0.40% from Six 8 and by
-2.75% from native. The adaptive and Six 8 arms produced the same 161
IDs. Native first differed at zero-based index 60, so it may have
exercised different sparse work. Best-of-series results on this one
prompt cannot establish a general speedup.

No arm reached 90 t/s. Metal commands alone occupied
0.3445 ms/step more than the 11.1111 ms budget on the best adaptive
run. The selected weights remain experimental because they also missed
the independent quality check.

Two separate code and story replays of the adaptive weights reproduced
all 42,205,184 FP32 logits bit for bit. This checks repeatability within
the selected policy. A grouped Metal projection test matched the
standalone Q4_K path on all six replacements for one and 13 input rows.
The CPU suites passed 39 Python tests and 74 Crystal examples.

The full study used staged drivers. The probe used the preceding replay
tools. The visit-counting scorer reproduced all four prompt scores for
the ordinary layer 14 probe and checked all 34 GDP visits during joint
selection and both evaluation panels. The two controls reproduced the
previous per-prompt results for all 48 earlier prompts. A separate
one-row run of the combined CLI below completed 41 isolated launches.
It checks orchestration only.

### Running the offline search

Continue from the two complete 4B banks above. Set `P` to the directory
containing token ID files, export `DORY2_GGUF` and `DORY2_Q4_GGUF`, and
use fresh output directories. Each `.bfrows` file contains a SHA-256
digest of the canonical prompt token array, then the selected Int32
token and 131,072 Float32 logits per row.
Rebuild the references for a different teacher, tokenizer, inference
configuration or row limit. The following commands use Bash arrays.

```sh
s=scripts/dory2_reference
scripts/run_safe.sh "$(command -v crystal)" 300 8800 build --release \
  -Ddory2_first_sparse6 -Dv_trial "$s/gdp_v_screen.cr" \
  --link-flags "$LINK" -o "$OUT/gdp_v_screen"
probe=("$P/"{select1,select2,audit1,audit2}.ids)
choice=("$P/"{ledger,roundtrip,station,acoustics,orchard,fable,perday,quilt}.ids)
audit=("$P/"{prism,lockers,steward,brass,ogive,wire,torch,knots,queueing,shards,fields,bushes}.ids)
# Start the teacher on an idle GPU. The sweep guards each subsequent launch.
scripts/run_safe.sh "$OUT/gdp_v_screen" 1200 16384 bf16 "$OUT/refs" 64 \
  "${probe[@]}" "${choice[@]}" "${audit[@]}"
python3 -B "$s/gdp_v_sweep.py" --screen "$OUT/gdp_v_screen" \
  --refs "$OUT/refs" --six "$SIX8_DIR" --plain "$OUT/v/plain" \
  --fit "$OUT/four/fit" --output "$OUT/search" \
  --probe "${probe[@]}" --choice "${choice[@]}" --audit "${audit[@]}"
python3 -B -m unittest discover -s "$s" -p 'gdp_*_test.py'
```

`selection.json` records the choice before the audit. Read `audit.json`
for the quality verdict. A selected overlay is already in
`joint/<policy-id>`. To reconstruct an experimental overlay separately
from the original banks, use both `--policy` and `--policy-probe`.
Check the bank manifests against `banks.json` and compare the result
with the original measured manifest before reuse. A change in banks,
weights, kernel selection or loop layout requires a new search.

```sh
python3 -B "$s/gdp_v_mix.py" --bank plain="$OUT/v/plain" \
  --bank fit="$OUT/four/fit" --policy "$OUT/search/selection.json" \
  --policy-probe "$OUT/search/input.json" --output "$OUT/reconstructed"
```

The command requires an overlay selection. Omit the overlay to restore
the original GDP V tensors. Omit Six 8 as well to restore native Q4_K_M.

## Six FFN up with a shared final wave on M2 Max

The frozen Six 8 selection visits physical layers 3, 6, 8, 13, 15, 20,
22 and 34. The second pass repeats 15, 20, 22 and 34. Counting those
visits, 142,087 of 147,456 output rows have 80–95 linear groups. Only
100 have 96. The minimum is 36, so executing five linear waves
unconditionally would also consume Gaussian groups on some rows.

The experimental decoder caps the complete linear prefix at 80 groups.
It leaves the final 16 groups of a fully linear row to the existing
paired tail. With 16 linear slots every lane contributes its own last
linear term and returns before the Gaussian shuffle. Smaller counts
keep their original per-lane contribution order, including padding.
The six physical waves, Stripe weights, paired scales and FP32 reductions
are unchanged. Each threadgroup still has 64 threads. The change
adds no scratch, dispatch or barrier. At the first missing complete wave a uniform branch exits
the prefix. The original Six path remains the default. Build the
diagnostic graph with `-Ddory2_first_sparse6 -Ddory2_g32_final_wave`
and choose `six` with the same frozen trial to enable this variant.
Omit the second flag to roll back. Six Slim and Transition bypass the
new path. The offline g14s kernel text shrank from 8,364 to 7,452
bytes. The default kernel text retained its original SHA-256 digest.
These compiler results do not measure throughput.

### Replaying the twelve logical visits

Use the model variables and bridge flags from the isolated projection
probe. Set `OUT` to a writable directory and `SIX8_DIR` to the frozen
trial. Set `CAPTURES12` to the directory with the following two files.
The new `six` mode accepts the frozen eight-matrix trial and a capture
directory in the same format as Stripe. Supply one 3072-element FP32
row per visit in `x.bin`. For the existing 30-visit capture, take rows
0, 1, 2, 4, 5, 7, 8, 13, 14, 16, 17 and 22, in that order. Renumber the
second column of `routes.txt` from 0 to 11. The isolated replay uses
fixed inputs. Each command runs 40 complete cycles. Each measured
window contains 25 commands. The profiler compares digests
covering all 147,456 output words across separate processes and rejects
a missing visit, a non-finite result or a mismatched digest.

```sh
s=scripts/dory2_reference
export SIX_SOURCE="$OUT/six_final.metal"
scripts/run_safe.sh "$(command -v crystal)" 180 8000 eval -Ddory2_g32_final_wave \
  'require "./scripts/dory2_reference/g32_sources"
   File.write(ENV["SIX_SOURCE"], Dory2Reference::G32::Sources::SIX)'
DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 300 11000 spec \
  -Ddory2_g32_final_wave "$s/g32_split_metal_spec.cr" --link-flags "$LINK"
scripts/run_safe.sh "$(command -v crystal)" 300 9000 build --release \
  -Ddory2_first_sparse6 "$s/profile_projections.cr" --link-flags "$LINK" \
  -o build/dory2_projections
python3 -B "$s/bench_projections.py" build/dory2_projections six \
  "$SIX_SOURCE" --stripe-data "$SIX8_DIR" "$CAPTURES12"
python3 -B -m unittest discover -s "$s" -p bench_projections_test.py
```

For full graph measurements follow the command trace protocol above.
Build `profile_g32_commands.cr` with `-Ddory2_first_sparse6` for
the two controls. Add `-Ddory2_g32_final_wave` for the integrated
candidate. Run each in a separate process with the frozen trial path
and `newcode.ids 160 3 8200 six forward` after it. Use `base` in place
of `six` for the native control. Recheck parity and timing if weights,
prompt, compiler, driver, loop layout or hardware change.

### Free generation and decoder equivalence

The M2 Max comparison used the same local Q4_K_M model, sparse Q6_K
dispatch, 50-token code prompt and two passes throughout. Six replaced
only the eight selected FFN up matrices. GDP stayed unchanged. Each process ran
one variant with a warmup and three windows of 160 greedy decode steps,
without drafting. The full graph rested for 8.2 seconds between windows.
Before launch and each measurement, three fresh device readings had to
be at most 10% busy. There was no CPU idle requirement. Only windows
with at least 70% telemetry coverage, 70% GPU activity and an average
clock of at least 1370 MHz weighted by active residency qualified.
The ranking uses each build’s fastest qualifying wall time, including
queue delays. GPU time is the union of command intervals for that run.
Native and Six first differed at generated index 60 (zero based), so
they can trigger different sparse work. All Six variants followed the
same trajectory.

The final build passed 10 Metal tests including per-lane FP32 equality
before reduction and all 97 possible linear counts. The eight resident
matrix digests matched the original Six build. Across a code continuation and
a story, all 42,205,184 FP32 logits matched bit for bit
(2 × 161 × 131,072). The isolated projection check also matched all
147,456 FP32 output words. These checks test equivalence to Six. The
BF16 comparison below evaluates the frozen weight selection separately.

| Full graph | Eligible | Best t/s | Active MHz | GPU ms/step |
| --- | ---: | ---: | ---: | ---: |
| Native Q4_K_M | 6/6 | 86.043 | 1398.00 | 11.3888 |
| Original Six 8 | 9/12 | 85.487 | 1398.00 | 11.5104 |
| Capped prefix | 1/3 | 81.064 | 1386.76 | 11.7535 |
| Capped prefix and early exit, prototype | 1/3 | 78.303 | 1377.73 | 11.8403 |
| Activation sums in adapter | 2/3 | 82.212 | 1386.78 | 11.9229 |
| Shared last wave, integrated build | 6/9 | 84.963 | 1398.00 | 11.5420 |

| Isolated projection | Eligible | Best µs/call | Active MHz |
| --- | ---: | ---: | ---: |
| Original Six 8 | 2/6 | 81.741 | 1392.58 |
| Fixed metadata offsets for 80–95 | 3/6 | 82.395 | 1392.97 |
| FP32 mantissa unpack | 3/6 | 86.243 | 1388.30 |
| Shared last wave | 3/6 | 82.364 | 1390.08 |

The baseline and integrated builds ran in both orders. Their last
two rounds had six eligible windows each. On both rounds the original
Six peak was higher. The final build lost 0.61% on the best wall rates
overall. It remains opt-in. The early prototype and final build had
identical offline g14s kernel text. Their binaries and host delays
differed, so their peaks are reported separately. The adapter experiment
precomputed sums of four activations. It preserved both logit traces
but did not justify the extra scratch and producer work.

The original Six peak took 11.6976 ms per token. Reaching 90 t/s would
require saving 0.5865 ms per token. Its Metal commands alone took
11.5104 ms. Removing all host gaps would still miss the target.
If only the twelve Six calls change and their isolated cost transfers
directly to the graph, each call must save 48.88 µs, leaving about
32.86 µs from the measured 81.74 µs. This is a planning estimate.
The isolated loop reuses captured activations, weights and outputs.
It cannot establish actual DRAM traffic or the in-graph cost of each
call. Measure the other 21 FFN up visits and GDP alongside Six before
attributing the remaining gap to this decoder.

### Quality against BF16

Six 8 and native Q4_K_M were scored on the same BF16 continuations,
each capped at 64 predictions or EOS. The 16 new prompts had no exact
text or token-sequence overlap with the previous 80 prompts. On 907
positions, native matched 870 BF16 top choices and Six matched 867.
Mean KL from BF16 was 0.02444781 for native and 0.02365089 for Six.
Six lowered KL on 10 of 16 prompts. The paired 95% prompt bootstrap
intervals span zero for both the top-choice difference (−1.039 to
+0.338 percentage points) and relative KL (−9.76% to +2.61%). This
panel cannot establish a general quality advantage over Q4_K_M.

## Q4_K wave loads for FFN up and grouped GDP input

The frozen Six 8 selection uses G32 on 12 of 33 FFN up visits at L=2.
The remaining 21 visits use 15 physical Q4_K matrices. Across 34 grouped
GDP input calls, 187 of 204 tensor visits use Q4_K (125 physical matrices).
The other 17 visits use the original Q6_K V weights. The two Q4_K paths
together account for 1,040,007,168 bytes of tensor views per token. They
are a larger target than the 271,319,040 bytes of G32 up views alone.

### Layout and routing

In the native 144-byte Q4_K block, a lane reads two 8-byte code slices
64 bytes apart. With `-Ddory2_wave_up` or `-Ddory2_wave_gdp`, the CPU
copies those slices into one 16-byte record. A 3,072-weight row has
three 512-byte code waves in SIMD lane order followed by the original
twelve 16-byte headers. The 1,728-byte stride and every bit survive.
The Metal decoder loads a uint4 and preserves the two original dot
products, FP32 accumulation order and reduction. The additional
`-Ddory2_wave_broadcast` switch loads one header word in each of lanes
0–15 and reconstructs all four words with SIMD shuffles in every lane.

The owner materializes each view once, from the active matrix, on first
use. The warmup must cover every measured route. A profile query alone
cannot populate the cache. Single-row fused Q4_K FFN up uses the new
view. Grouped Q4_K GDP uses it for decode and the small verifier. Strict
projections, general multirow GEMM, G32, Q6_K and standalone projections
keep their own layouts. The compact 1,720-byte GDP layout conflicts with
wave GDP and fails at compile time. The authenticated GDP V overlay test
exercises six replacements separately from the timed model.

The extra shared buffers occupy 318,504,960 bytes for FFN up and
378,003,456 bytes for GDP, or 696,508,416 bytes together. These are
logical buffer sizes before allocator rounding. The original views
remain available for prefill. There is no reduction in model file size
or distinct Q4_K bytes per token. Cold packing is outside the timed loop.

### What the access model predicts

For each load expression, count the aligned lines intersected by the
32 lanes, then sum over expressions, rows and visits. With the actual
GGUF offsets and aligned copies, the Q4_K totals change as follows.

| Source layout | Summed 64 B lines | Summed 128 B lines | Lane bytes per token |
| --- | ---: | ---: | ---: |
| Native | 32,500,224 | 25,277,952 | 1,848,901,632 |
| Wave | 16,250,112 | 9,930,624 | 1,848,901,632 |
| Wave with header shuffles | 16,250,112 | 9,930,624 | 1,040,007,168 |

The last column counts repeated requests for the same header. These
estimates describe source-level addresses. The compiler, coalescing and
cache reuse determine physical traffic. No DRAM counter was sampled.
In offline g14s code, the joint FFN up function grew from 5,624 to
5,684 bytes, then to 6,538 with shuffles. All four unflagged kernel
text hashes matched the parent. Code size alone cannot predict latency.

### Full graph and attribution

All timing builds used `-Ddory2_first_sparse6` on the M2 Max. Each
process ran one variant, one warmup and three timed greedy decodes of
160 steps after a 50-token prompt. Drafting was off. Three fresh GPU
samples at or below 10% preceded each launch and timed pass. Rank the
best wall rate with active-residency-weighted frequency at least
1,370 MHz, telemetry coverage at least 70% and GPU activity at least
70%. The GPU column is the union of command intervals on that same run.
The native Q4_K_M trajectory diverges from Six, so compare variants
within each trajectory. Earlier binaries are separate observations.

| Graph | Eligible | Best t/s | Active MHz | GPU ms/step |
| --- | ---: | ---: | ---: | ---: |
| Earlier Six 8 | 3/3 | 84.649 | 1398.00 | 11.5991 |
| Rebuilt Six 8 | 8/9 | 83.593 | 1398.00 | 11.7205 |
| Six 8, wave FFN up only | 3/3 | 83.393 | 1398.00 | 11.6950 |
| Six 8, wave GDP only | 3/3 | 83.398 | 1398.00 | 11.6787 |
| Six 8, both wave paths | 7/9 | 83.975 | 1398.00 | 11.5539 |
| Six 8, both with header shuffles | 3/3 | 76.876 | 1394.23 | 12.5006 |
| Earlier Q4_K_M | 3/3 | 87.114 | 1398.00 | 11.2163 |
| Rebuilt Q4_K_M | 3/3 | 84.303 | 1398.00 | 11.6532 |
| Q4_K_M, both wave paths | 2/3 | 84.831 | 1398.00 | 11.4020 |

The first control then joint pair peaked at 83.182 and 83.975 t/s.
Reversing launch order yielded 83.482 for joint and 83.593 for control.
The final control then joint pair reached 81.540 and 82.396 t/s.
Across all three pairs, the difference between the two best rates was
+0.46% for joint. The order changed between rounds. The native
Q4_K_M pair showed +0.63% with wave loads. That single pair did not
exceed the earlier native peak.

Separate runs sampled individual dispatches inside the queued graph.
Both fastest eligible profiles were at 1,398 MHz. The stage plan has
587 dispatches for 78 steps and 596 for the remaining 82 after the
attention transition. The instrumentation alters scheduling, so these
times are for attribution only.

| Dispatches per token | Rebuilt control, ms | Joint wave, ms |
| --- | ---: | ---: |
| 21 Q4_K FFN up | 1.38224 | 1.38037 |
| 12 G32 Six FFN up, unchanged | 1.06857 | 1.07405 |
| 17 all-Q4_K GDP input | 1.27917 | 1.29480 |
| 17 mixed GDP input with Q6_K V | 1.64224 | 1.64942 |

The measured Q4_K FFN up difference was 1.87 microseconds per token.
Even the unchanged G32 dispatches varied by more than that. The combined
GDP input time increased from 2.9214 to 2.9442 ms. These profiles give
no evidence of a material speedup in either targeted path.

### Equivalence and quality

The inverse mapping and bounds tests cover all 1,728 byte positions,
unaligned input, adjacent slices, overlap, canaries and read-only buffers.
On Metal each Six variant matched all eight resident matrix digests
and 42,205,184 FP32 logits against frozen Six across a code continuation
and a story (2 × 161 × 131,072). The prefill and grouped projection
tests cover partial tiles, the verifier, mixed Q6_K V and Q4_K V.
With G32 disabled, the same joint path materialized all 23 FFN up
matrices and 125 grouped GDP matrices (866,377,728 extra bytes).
Both native traces matched their own rebuilt control bit for bit,
including the 42,205,184 FP32 logits.

A separate run of the joint build against the same 16 BF16 continuations
as the preceding experiment reproduced every Six per-prompt score.
On 907 predictions, top-choice agreement was 867 for Six and 870 for
Q4_K_M. Mean KL was 0.02365089 versus 0.02444781. The paired prompt
intervals above still include zero. Rechecking a frozen panel establishes
consistency only. A general accuracy advantage remains unproven.

Keep the switches experimental. The best joint Six run still needed
0.797 ms less wall time per token to reach 90 t/s. Even with all host
gaps removed, its command time alone exceeded 11.111 ms. The small,
order-sensitive difference cannot justify the extra resident buffers.
Recheck these results after a change in selected matrices, kernel
geometry, device, timing instrumentation or prompt trajectory.

## Six Fold and lossless GDP V packing on M2 Max

The opt-in `-Ddory2_six_fold` changes the diagnostic `six` route. It
reuses the 1,784-byte Transition row and the Six accumulation order.
The original Six route still uses Stripe. Six Fold and Six Slim select
different layouts and fail compilation when requested together. The
older Dense Fold kernel has a separate selector.

### Reconstructing 96 group IDs

A row contains 48 bytes of scales, sixteen 12-byte records, eight
control bytes and 1,536 bytes of codes. Each 16-bit entry holds the
descriptor and four low ID bits. The linear and Gaussian streams each
retain ascending ID order. Five counts of linear IDs below successive
multiples of 16 give the cut positions in both streams. For example,
the Gaussian cut at 32 equals 32 minus the linear cut at 32.

In `g32_compact.metal`, lane L computes the high ID bits for stream
positions L, L+32 and L+64. A packed subtraction with per-byte sentinel
bits compares four cuts without borrowing between bytes. One scalar
comparison handles the fifth. Two SIMD shuffles interleave the results
from lanes slot and slot+16 before the six waves in `g32_five.metal`.
The per-wave lookup uses the same bit extraction as Stripe. The kernel
adds no threadgroup barrier and preserves FP32 product and reduction
order.

| Selected decode views, L=2 | Stripe | Six Fold | Bytes saved |
| --- | ---: | ---: | ---: |
| Eight G32 matrices | 180,879,360 | 175,374,336 | 5,505,024 |
| Twelve G32 visits per token | 271,319,040 | 263,061,504 | 8,257,536 |
| All FFN up visits per token | 717,225,984 | 708,968,448 | 8,257,536 |
| All GDP input visits per token | 988,913,664 | 988,913,664 | 0 |

The reduction is 3.04% for G32 and 0.484% across FFN up and GDP input.
These counts describe selected buffer extents. Actual DRAM traffic and
process memory depend on caching and the other live buffers.

### Limits of the tested GDP and FFN encodings

The 13 physical Q6_K V matrices contain 368,050,176 signed codes. Of
these, 111,314,459 (30.24%) fall outside [-16, 15]. A lossless 5-bit
low plane with one byte per exception position costs an average of
255.43 bytes per 256 weights, including 18 bytes of scales, before
counts or offsets. Over 17 visits the payload grows from 394,813,440
to 479,497,264 bytes per token. Even allowing a freely positioned
32-value interval, only 726 of 23,003,136 groups of 16 codes fit.
The GDP route stays unchanged.

A second CPU scan weighted 161 physical matrices by 237 visits. For
1,511,915,520 bytes of code symbols per token, per-tensor histograms
conditioned on group type and position within 32 weights give ideal
zero-order savings of 52.65 MB, or 39.93 MB with Huffman codes.
Both omit indices, codebooks, padding and decoder cost. At an assumed
400 GB/s, the ideal byte difference corresponds to 0.132 ms. This
estimate applies only to the tested symbol model. The two passes see
different activations, so counting repeated views as avoidable reads
would require a separate scheduling and residency experiment.

### Isolated full graph and attribution

All builds used `-Ddory2_first_sparse6`. Each process ran one warmup and three
timed greedy decodes of 160 steps from the same 50-token code prompt.
Both passes ran without drafting. Each launch and timed pass required
three fresh GPU samples at or below 10%. Rank by best wall rate with
active-residency-weighted frequency at least 1,370 MHz before rounding,
at least 70% telemetry coverage and at least 70% GPU activity. The GPU
column comes from the command interval union of the same repetition.
The earlier Six binary and the preliminary Fold build are separate
controls. Q4_K_M follows its own token trajectory.

| Full graph | Eligible | Best t/s | Active MHz | GPU ms/step |
| --- | ---: | ---: | ---: | ---: |
| Earlier Six 8 | 6/6 | 84.187 | 1398.00 | 11.6415 |
| Per-entry Transition | 4/6 | 83.282 | 1398.00 | 11.7831 |
| Six Fold prototype | 6/6 | 83.233 | 1398.00 | 11.7699 |
| Rebuilt Six 8, Stripe | 6/6 | 83.419 | 1398.00 | 11.7558 |
| Six Fold | 6/6 | 83.510 | 1398.00 | 11.7723 |
| Six Fold with read-ahead | 6/6 | 83.301 | 1398.00 | 11.8312 |
| Q4_K_M | 4/6 | 86.067 | 1398.00 | 11.3926 |

Running Fold before Stripe yielded peaks of 83.510 and 83.327 t/s.
In reverse order, Stripe reached 83.419 and Fold reached 81.915 t/s.
All four peaks were at 1,398 MHz. The difference between the best
Fold and rebuilt Stripe rates is +0.11%. On those repetitions the
initial command delays were 32.18 and 36.89 ms over 160 steps, while
GPU command time per step increased by 0.0165 ms with Fold. The
order-sensitive wall result gives no basis for changing the default.
The fastest Fold repetition still needs 0.864 ms less wall time per
token to reach 90 t/s. Its GPU commands alone exceed the 11.111 ms
budget by 0.661 ms per token.

In separate instrumented runs at 1,398 MHz, the 12 G32 calls per token
took 1.13726 ms for the per-entry Transition decoder, 1.10433 ms for
Six Fold and 1.06625 ms for rebuilt Stripe. The compact decoder saved
32.93 microseconds against Transition and cost 38.08 microseconds
against Stripe. Unchanged GDP input calls took 2.9152 ms for Six Fold
and 2.9179 ms for rebuilt Stripe. Individual dispatch timestamps alter
scheduling. Use these profiles for attribution only.

### Equivalence and reproducibility

Two CPU reconstructions agreed on the packed digests for layers 3, 6,
8, 13, 15, 20, 22 and 34. All eight Metal views matched. Tests cover
all 97 possible linear counts, shuffled masks, raw descriptors and IDs,
lane products, reductions and output guards. On the code and story
traces, Six Fold matched the frozen Six tokens and all 42,205,184 FP32
logits bit for bit (2 × 161 × 131,072).

Replaying the same 16 BF16 prompts reproduced every Six score. On 907
predictions, Six had 867 top-choice matches versus 870 for Q4_K_M.
Mean KL was 0.02365089 versus 0.02444781. The paired prompt bootstrap
95% intervals include zero for both the top-choice difference
(−1.039 to +0.338 percentage points) and the relative KL change
(−9.756% to +2.606%). This checks preservation on the frozen panel.
An accuracy advantage over Q4_K_M remains unproven.

With the Metal bridge linked as in the preceding experiments, run the
following checks from the repository root on an idle GPU.

```sh
s=scripts/dory2_reference
flags=(-Ddory2_first_sparse6 -Ddory2_six_fold)
scripts/run_safe.sh "$(command -v crystal)" 270 11000 spec "${flags[@]}" \
  "$s"/g32_{six_fold,six_slim,transition,stripe,split,compact,visits,stage_labels,command_spans,stage_clock}_spec.cr \
  --link-flags "$LINK"
DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 300 11000 spec \
  --release "${flags[@]}" "$s/g32_split_metal_spec.cr" --link-flags "$LINK"
```

The CPU suite passed 46 examples each for default, Slim, Fold, Fold
with read-ahead and Fold with final wave. The release Metal suite
passed all ten examples each for rebuilt Stripe, Fold and Fold with
read-ahead. Repeat the comparisons after any change to the selector,
packed layout, SIMD width, device, prompt or timing procedure.

## GDP input and sparse Q6_K down on the same decode graph

The M2 Max experiment started at `63d573a2` with first-active Q6_K,
the frozen eight G32 Six views in Stripe layout and two full passes.
The rebuilt control needed 11.7204 ms per generated token at its peak.
Crossing 90 t/s requires saving over 0.609 ms, about 12.6% of the
4.834 ms attributed to the two targets if everything else stays fixed.
The timestamps below come from separate profiling runs.

### Schedules and falsifiers

* `-Ddory2_gdp_tile` transposes 16 streams of logical GDP tiles after
  mapping 64 or 128 threads to the two-SIMD schedule. The mixed kernel
  retains six-row Q6_K V tiles followed by Q4_K tiles. This tests whether
  spacing neighboring workgroups farther apart improves weight access.
* `-Ddory2_gdp_vecx` loads aligned float4 input fragments for the
  grouped Q4_K and Q6_K kernels. The host already requires a 16-byte
  aligned start and a 3,072-float stride. The sums for the Q4_K minimum
  correction still consume elements in their original order.
* `-Ddory2_serial_sparse6` assigns columns s and s+16 to the same SIMD
  group. Each walks its own mask with the original physical product
  slots. The same 32 × 32 partial tile is transposed across one barrier.
  Both the capability check and the encoder use 512 threads for Q6_K
  under this flag. Q4_K retains 1,024 threads. No weight bytes change.

An earlier prototype paired the same lanes and walked their union to
reuse the half scale d. In the saved 16-token Q4_K_M activation trace
(416 sparse visits), 231,313 active lane windows became 138,686 union
windows. Of those, 46,059 needed just one side. Nominal requests for d
fell from 88,824,192 to 53,255,424 bytes per token. With the unchanged
312,803,328 bytes of packed codes and scales the saving was 8.86%.
This is a logical count on a different token history. Cache and DRAM
traffic were not measured. The paired union made the residual kernel
slower by about 1 ms per token. Its source stays in the experiment
archive. The branch keeps one common block decoder for the independent
schedules. All three new switches are off by default.

### Isolated peak rates

Each process ran one variant with one warmup and three timed 160-step
greedy generations from the same 50-token code prompt, without drafting.
Require three fresh GPU readings at or below 10% for each launch and
timed pass. Rank only by the fastest wall rate with unrounded active
GPU frequency at least 1,370 MHz, activity and coverage each at least
70%, and valid sample delivery. GPU time is the union of command
intervals from that same repeat. Each single change and each pair ran twice
in opposite orders. Native Q4_K_M follows its own greedy history.

| Arm | Eligible | Tokens/s | Active MHz | GPU ms/token | Remaining wall ms/token |
| --- | ---: | ---: | ---: | ---: | ---: |
| previous | 3/3 | 83.887 | 1398.00 | 11.6818 | 0.2389 |
| native | 3/3 | 85.029 | 1397.52 | 11.4034 | 0.3572 |
| control | 5/6 | 85.321 | 1396.79 | 11.5929 | 0.1275 |
| gdp | 3/6 | 84.601 | 1396.78 | 11.7011 | 0.1191 |
| down | 2/6 | 77.528 | 1398.00 | 12.7639 | 0.1346 |
| joint | 2/6 | 76.467 | 1391.77 | 12.9223 | 0.1553 |
| vec | 3/6 | 85.127 | 1398.00 | 11.6246 | 0.1225 |
| serial | 6/6 | 83.868 | 1398.00 | 11.8044 | 0.1191 |
| both | 6/6 | 83.214 | 1398.00 | 11.8760 | 0.1412 |
| final | 3/3 | 83.067 | 1398.00 | 11.9056 | 0.1329 |

Here `previous` is the saved Six executable, `control` its rebuild,
`gdp` the transpose, `down` the rejected union and `joint` their
combination. The second experiment tests `vec`, `serial` and `both`.
The last row repeats the second combination after removing the union
prototype and sharing the lane decoder. The control process peaks
were 83.229 and 85.321 t/s. The small difference between vector loads
and control does not establish a ranking beyond this run.

### Attribution in separate Metal commands

Each row uses the fastest qualified instrumented repeat for that build.
All columns after the clock are milliseconds per generated token.
There were 17 all-Q4 and 17 mixed GDP calls, 26 mask dispatches,
six plain Q6_K projections and 20 residual Q6_K projections per token.
The table excludes other FFN down projections.

| Arm | Active MHz | GDP Q4 | GDP mixed | Sparse Q6 mask | Plain down | Gated down | Total targeted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| previous | 1398.00 | 1.28176 | 1.65392 | 0.10515 | 0.22276 | 1.62207 | 4.88567 |
| control | 1398.00 | 1.26531 | 1.62191 | 0.11733 | 0.22135 | 1.60762 | 4.83351 |
| gdp | 1398.00 | 1.28168 | 1.68853 | 0.10496 | 0.22167 | 1.61426 | 4.91111 |
| down | 1398.00 | 1.26687 | 1.62167 | 0.11856 | 0.33256 | 2.60419 | 5.94385 |
| joint | 1398.00 | 1.28031 | 1.68635 | 0.10451 | 0.33352 | 2.61081 | 6.01550 |
| vec | 1398.00 | 1.26833 | 1.63010 | 0.10975 | 0.22190 | 1.61177 | 4.84184 |
| serial | 1398.00 | 1.26622 | 1.62668 | 0.11535 | 0.23330 | 1.83882 | 5.08038 |
| both | 1398.00 | 1.27453 | 1.64300 | 0.10492 | 0.23411 | 1.84739 | 5.10394 |

The independent schedule recovers most of the time lost to the union,
but gated down still takes longer than the control. Vector loads changed
total GDP input time from 2.8872 to 2.8984 ms. On the control peak,
159 of 159 following commands were committed before the previous GPU
interval ended. Removing all uncovered wall time would still leave
11.5929 ms of GPU work. None of the candidates warrants a default change.

### Numerical checks and replay

The two 161-row traces (code and story) matched all 42,205,184 FP32
logits bitwise against the frozen Six reference for each timed Six
build, including the cleaned combination. Checks also covered the
eight view digests, generated IDs and final logit digest. Both combined
prototypes and the final build reproduced the Six scores on both
BF16 panels. The new prompts were fixed before scoring, with no
identical or full-prefix overlap after removing the chat wrapper
against 96 earlier prompts or one another.

| BF16 comparison | Six top-1 | Q4_K_M top-1 | Six KL | Q4_K_M KL | Relative KL change, prompt bootstrap 95% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Earlier 16 prompts | 867/907 | 870/907 | 0.02365089 | 0.02444781 | −3.26% [−9.76%, +2.61%] |
| New 16 prompts | 886/945 | 886/945 | 0.02518972 | 0.02561593 | −1.66% [−6.33%, +2.75%] |

Both KL intervals include zero. These tests support preservation on
the checked inputs. They do not establish higher accuracy than Q4_K_M.

The final sources passed 35 CPU examples and 13 release Metal examples
in each of four builds (plain, first-active, vector plus serial with
first-active, and a mixed 128-thread GDP build with packed signed Q6_K
and shared scales). The offline g14s compute bodies of the four sparse
entry points matched the measured independent schedule byte for byte
in five switch combinations. Recheck on a change of compiler, GPU,
model, view selection, layout or timing harness.

Run from the repository root with the Metal bridge linked as above.
Omit the two new flags to reproduce the first-active control.

```sh
s=scripts/dory2_reference
flags=(-Ddory2_first_sparse6 -Ddory2_gdp_vecx -Ddory2_serial_sparse6)
scripts/run_safe.sh "$(command -v crystal)" 240 9000 spec "${flags[@]}" \
  spec/dory2_{sparse_tile,gdp_tile,q4_wave,gdp_compact,gdp_slim}_spec.cr \
  "$s"/g32_{command_spans,stage_clock,stage_labels,six_fold,six_slim}_spec.cr
DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 300 11000 spec \
  --release "${flags[@]}" spec/dory2_quant_metal_spec.cr --link-flags "$LINK"
```

## GDP V slabs and sparse Q6_K stripes at full SIMD width

The previous two-lane schedule reduced the number of independent SIMD
groups. This experiment keeps 32 groups of 32 lanes per sparse tile
and tests whether moving the weight words closer together across
groups helps. Both new switches default to off. Neither changes the
GGUF, the set of active contributions, accumulation order or the
barrier count.

- `-Ddory2_gdp_plane` prepares the 13 physical Q6_K V matrices for
  grouped decode. Each has 9,216 rows of 2,304 code bytes followed by
  a separate slab with 216 metadata bytes per row. Each of six waves
  reads three aligned 128-byte spans, eight signed scale vectors and
  two native half scales. The 17 mixed GDP calls visit 394,813,440
  bytes of V per token. The separate view adds 301,916,160 resident
  bytes and leaves native views available for prefill. Slim and plane
  are mutually exclusive.
- `-Ddory2_plane_sparse6` interleaves the code groups of four adjacent
  SIMD groups by window and contribution. It retains the 646,755,072
  bytes of packed sparse views, the existing half-scale offsets and the
  original reduction. In the measured word layout the stride between
  successive contribution groups is 512 bytes.

The first prototype interleaved all 32 groups and kept the GDP metadata
after each row. This gave sparse groups a 4,096-byte stride and made
the GDP code spans drift out of alignment at each 2,520-byte row.
The second experiment separates those two costs.

A replay of 416 sparse visits in an earlier 16-token Q4_K_M trace
illustrates the tradeoff. Assuming finite half scales, the three layouts
all request 312,803,328 logical code and scale bytes per token. Counting
4 KiB regions for simultaneous loop ordinals across groups favors
interleaving. The median distance between successive reads within a
single group rises from 256 bytes to 8,192 for the full plane and
1,024 for four-way stripes. The union of regions over a tile changes
by less than 0.1%. These are address calculations under different
scheduling assumptions. They do not measure DRAM traffic or cache hits.

### Isolated greedy generation on M2 Max

Each process ran one warmup and three timed 160-step generations on
the 50-token code prompt with both Dory passes, no drafting and
`-Ddory2_first_sparse6`. Each launch and timed pass required three
fresh GPU readings at or below 10%. The peak is the fastest wall
rate with valid telemetry, unrounded active frequency at least
1,370 MHz, coverage at least 70% and activity at least 70%. GPU time
is the union of command intervals from the same repeat.

`previous` uses the earlier Six executable with eight G32 views.
`native` runs its Q4_K_M path on its own greedy history. The first
experiment uses `control`, `gdp` (row), `down` (32-way) and `joint`.
Its timed repeats had an 8.2 s minimum rest. The second experiment
uses `second` (rebuilt control), `slab` (GDP only), `stripe` (four-way
FFN only) and `pair` (both), with a 2.8 s minimum rest. Compare each
change with its own control.

| Arm | Eligible | Tokens/s | Active MHz | GPU ms/token | Remaining wall ms/token |
| --- | ---: | ---: | ---: | ---: | ---: |
| previous | 3/3 | 84.541 | 1398.00 | 11.6897 | 0.1389 |
| native | 3/3 | 87.241 | 1398.00 | 11.3325 | 0.1300 |
| control | 4/6 | 85.689 | 1397.43 | 11.5416 | 0.1285 |
| gdp | 4/9 | 83.611 | 1382.02 | 11.6961 | 0.2641 |
| down | 2/9 | 83.575 | 1377.93 | 11.7442 | 0.2212 |
| joint | 5/6 | 84.760 | 1398.00 | 11.6192 | 0.1789 |
| second | 5/9 | 84.701 | 1389.11 | 11.7329 | 0.0734 |
| slab | 5/9 | 84.971 | 1394.19 | 11.6333 | 0.1354 |
| stripe | 5/9 | 85.221 | 1394.71 | 11.6610 | 0.0732 |
| pair | 5/9 | 85.180 | 1398.00 | 11.6271 | 0.1127 |

The revised pair peaked 0.57% above its matching control. Four-way
stripes alone peaked 0.61% above it, without the 288 MiB GDP copy.
This order reversed in the confirmation series. Its control reached
84.522 t/s at 1,384.76 MHz, the pair 82.992 at 1,384.34 MHz and
stripes 82.825 at 1,385.07 MHz. The small peak differences do not
justify a default change.

The highest Six rate in either series was the first control at
85.689 t/s. That repeat needed 11.6701 ms per token. All 159 following
commands were committed before the preceding GPU interval ended.
Reaching 90 t/s requires saving 0.5590 ms per token. Even eliminating
all time outside the GPU intervals would leave 0.4304 ms to save.

### In-command attribution

The separate timestamp runs check all 76 layer visits and both attention
plans. Each row uses one qualified instrumented peak. Times in ms/token
cover 17 Q4 and 17 mixed GDP input projections, 26 sparse Q6_K masks,
six plain and 20 residual projections. Instrumentation changes execution
time, so only the preceding full-graph table ranks the candidates.

| Arm | Active MHz | GDP Q4 | GDP mixed | Sparse Q6 mask | Plain down | Gated down | Total targeted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| previous | 1398.00 | 1.26884 | 1.62973 | 0.11359 | 0.22170 | 1.61081 | 4.84468 |
| control | 1398.00 | 1.26736 | 1.62720 | 0.11390 | 0.22160 | 1.60952 | 4.83958 |
| gdp | 1398.00 | 1.26798 | 1.62701 | 0.11301 | 0.22112 | 1.60845 | 4.83756 |
| down | 1398.00 | 1.27354 | 1.63618 | 0.10810 | 0.23013 | 1.66148 | 4.90944 |
| joint | 1398.00 | 1.26572 | 1.62485 | 0.11778 | 0.22956 | 1.65577 | 4.89368 |
| second | 1398.00 | 1.27593 | 1.64051 | 0.10575 | 0.22225 | 1.61672 | 4.86117 |
| slab | 1389.34 | 1.26982 | 1.61144 | 0.11500 | 0.22505 | 1.61610 | 4.83740 |
| stripe | 1398.00 | 1.26511 | 1.62371 | 0.11677 | 0.21876 | 1.59846 | 4.82282 |
| pair | 1398.00 | 1.26449 | 1.60544 | 0.11301 | 0.21864 | 1.59858 | 4.80016 |

The full 32-way plane slowed the two sparse compute kernels by
0.06049 ms per token in isolation and 0.05421 ms in the first pair.
None of the nine shared down matrices improved on both loop visits.
The per-row GDP prototype changed mixed GDP time by just 0.00019 ms.

At 1,398 MHz the revised pair took 4.80016 ms across the five
categories versus 4.86117 ms for its control. The 17 mixed GDP
calls saved 0.03507 ms. Plain and residual down together saved
0.02176 ms. All four shared Q6_K V matrices and all nine shared
sparse Q6_K down matrices took less time in both loop visits.
The unchanged mixed GDP path also moved by 0.01679 ms in the
stripe-only run. The attribution suggests a small local benefit and
does not isolate it from run-to-run variation.

### Preservation and quality limits

Each measured Six build matched the frozen reference bitwise on
42,205,184 FP32 logits across two 161-row traces (code and story).
The tests also check all eight packed G32 digests, generated token IDs
and final logit hashes. Native Q4_K_M has its own reference.

Both combinations and the four-way stripes alone reproduced the
original Six scores on both frozen 16-prompt BF16 panels.
Across 1,852 teacher-forced positions,
Six matched 1,753 top-1 tokens and Q4_K_M matched 1,756. Mean KL to
BF16 was 0.02443609 and 0.02504385 respectively. The relative change
was −2.43% with a prompt bootstrap 95% interval of [−6.70%, +1.59%].
The corresponding top-1 difference was −0.162 percentage points
[−0.597, +0.268]. Both intervals include zero. These hand-written
prompts support parity with Six on the checked records. They do not
establish better accuracy than Q4_K_M.

On the final sources, each of seven builds passed 40 CPU examples and
13 release Metal examples. They include both single changes, their
combination, plain and first-active controls, the compact signed path
with shared scales, and the slim GDP plus serial sparse path. The tests
compare every four-weight word in one tile and invert all 13 GPU-bound
V views. A separate test replaced six packed V matrices with Q4_K
overrides. The unsupported slim plus plane build failed at compile time.

An offline g14s compilation matched 16 compute code sections byte
for byte against `685f51d1` with both layout flags off. This checks
four sparse entry points in three configurations and two GDP kernels
in two configurations.

Run from the repository root with the Metal bridge linked as above.
Omit either or both layout switches for the single changes or control.

```sh
s=scripts/dory2_reference
flags=(-Ddory2_first_sparse6 -Ddory2_gdp_plane -Ddory2_plane_sparse6)
scripts/run_safe.sh "$(command -v crystal)" 240 9000 spec "${flags[@]}" \
  spec/dory2_{sparse_layout,gdp_plane,sparse_tile,gdp_tile,q4_wave,gdp_compact,gdp_slim}_spec.cr \
  "$s"/g32_{command_spans,stage_clock,stage_labels,six_fold,six_slim}_spec.cr
DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 300 11000 spec \
  --release "${flags[@]}" spec/dory2_quant_metal_spec.cr --link-flags "$LINK"
```

Repeat after changing the source, compiler, device, model, selected
views, trace, timing policy or prompt set.

## Sparse Q6_K cooperative code and scale reads

The experiment tests whether a 210-byte Q6_K view can match the
258-byte expanded view during free generation. Both new readers are
opt-in. Leave both switches off to retain the existing paths.

* `-Ddory2_gather_sparse6` selects Compact with four-way stripes.
  Each active SIMD group reads 24 code words and eight scale words.
  Three shuffles per lane reconstruct the low 16 bits, high eight bits
  and signed scale. Compact reads these fields separately.
* `-Ddory2_bundle_sparse6` also uses cooperative loads. It stores four
  96-byte code packets sharing one 32-byte scale vector in a 416-byte
  frame. Paired frames preserve both block parities. The physical
  scale index determines the frame, which replaces the stripe address.
  The half multipliers and required-window flags keep their offsets.

A first build exposed a false positive in output-only validation.
Both new readers had an 832-thread limit on the M2 Max. The requested
1,024-thread kernels were unavailable and the optional sparse path
could fall back to dense. The full-size readers now declare the
1,024-thread requirement. The Metal spec checks both pipeline limits
and SIMD width before packing. The final runs also checked the resident
bytes for all 17 matrices and the instrumented dispatches for 26 visits.
No timings from the fallback are included.

### Storage and requested bytes

Gather and Bundle use 526,430,976 bytes including required-window flags,
the same as Compact. This saves 114.75 MiB (18.60%) against the
646,755,072-byte expanded views. The original GGUF remains resident.

A separate 16-token Q4_K_M trace yielded 407,296 active groups across
416 visits for one output tile. Across 96 tiles, all layouts requested
312,803,328 code and scale bytes per token plus 88,824,192 bytes for
half multipliers under the finite-weight device-load model. Each
active group still needs 128 bytes. Unioning addresses within each visit
and adding the visits reduces the estimated unique bytes per token
from 320,443,392 to 286,574,016. An active group touches 1.000 aligned
128-byte region on average with expanded stripes, 2.505 with Compact
or Gather and 2.316 with Bundle. These counts describe addresses on
that trace. They cannot establish the DRAM traffic on the timed G32 runs.

Within a visit, 104,994 of the 230,893 active signed scale vectors
served only one slot, and 6,962 served all four. Loading each active
vector once would remove at most 33,869,376 logical bytes per token
(8.43% of sparse Q6_K requests). The corresponding bound for half
multipliers is 81,184,128 bytes (20.21%). Both bounds ignore cache
hits, the cost of redistributing data and synchronization. The earlier
shared-d experiment above already showed that the larger byte count
does not reliably translate into a speedup.

### Full graph on M2 Max

All runs used first-active sparse Q6_K, a 50-token prompt, two passes,
greedy generation and no drafting. Native uses the original Q4_K_M
with its own token history. The other runs use eight fixed G32 Six
views. Previous uses the earlier Six executable from the preceding
experiment. Control rebuilds that path. Stripe interleaves the expanded
words in groups of four. The 512 variants use 16 SIMD groups, each
processing two logical streams sequentially, with the same reduction.

Each process ran one variant, one warmup and three timed 160-token
repeats with at least 2.8 seconds of rest. Each launch and repeat
required three fresh GPU samples at or below 10% utilization. The table
reports the fastest eligible wall interval per variant. The active
clock threshold was 1,370 MHz before rounding, with at least 70%
telemetry coverage and GPU activity. The primary comparisons ran in
both orders. Previous used one series. All nine initial 512-thread
repeats fell below the clock floor and are included in the denominator.
The 512-thread diagnostics were run again in isolation.

| Arm | Eligible | Tokens/s | Active MHz | GPU ms/token | Remaining wall ms/token |
| --- | ---: | ---: | ---: | ---: | ---: |
| previous | 3/3 | 85.175 | 1398.00 | 11.6348 | 0.1056 |
| native | 6/6 | 88.082 | 1398.00 | 11.2673 | 0.0858 |
| control | 5/6 | 85.011 | 1398.00 | 11.6736 | 0.0895 |
| stripe | 6/6 | 86.500 | 1398.00 | 11.4857 | 0.0749 |
| compact | 5/6 | 83.930 | 1382.36 | 11.8472 | 0.0675 |
| gather | 6/6 | 71.553 | 1398.00 | 13.8981 | 0.0776 |
| bundle | 6/6 | 71.678 | 1398.00 | 13.8856 | 0.0657 |
| compact512 | 2/6 | 82.216 | 1381.39 | 12.1060 | 0.0570 |
| gather512 | 2/6 | 69.236 | 1398.00 | 14.3668 | 0.0765 |
| bundle512 | 2/6 | 69.107 | 1391.56 | 14.3754 | 0.0949 |

The two Stripe peaks were 86.500 t/s at 1,398.00 MHz and
86.311 at 1,389.81 MHz. The corresponding control peaks were
85.011 at 1,398.00 MHz and 84.737 at 1,383.68 MHz. Gather and
Bundle each remained below 72 t/s in both orders at 1,398 MHz.
Stripe was the fastest Six configuration. Its 11.5606 ms per token
leaves about 0.450 ms to save for 90 t/s. The fastest native
Q4_K_M run was still ahead. Retain both cooperative readers as
experiments and keep the default unchanged.

### Command timings

A separate profile used the fastest eligible instrumented repeat of
each variant. Times are milliseconds per token. The sum includes 17
Q4 and 17 mixed GDP input projections, 26 masks, six plain and 20
gated sparse Q6_K projections. Only the wall intervals above rank
generation speed.

| Arm | Active MHz | GDP Q4 | GDP mixed | Sparse Q6 mask | Plain down | Gated down | Total targeted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| previous | 1398.00 | 1.28413 | 1.65073 | 0.10603 | 0.22241 | 1.62020 | 4.88348 |
| control | 1398.00 | 1.28495 | 1.64880 | 0.10691 | 0.22265 | 1.62069 | 4.88400 |
| stripe | 1376.97 | 1.29758 | 1.66965 | 0.10643 | 0.22290 | 1.63234 | 4.92890 |
| compact | 1372.92 | 1.29463 | 1.66412 | 0.10630 | 0.26537 | 1.84594 | 5.17636 |
| gather | 1381.14 | 1.30160 | 1.67103 | 0.10544 | 0.66206 | 4.25827 | 7.99841 |
| bundle | 1398.00 | 1.26817 | 1.62689 | 0.11625 | 0.67281 | 4.24167 | 7.92579 |
| compact512 | 1398.00 | 1.27129 | 1.62737 | 0.11526 | 0.27262 | 2.04647 | 5.33300 |
| gather512 | 1398.00 | 1.27975 | 1.64358 | 0.10448 | 0.49704 | 4.14671 | 7.67156 |
| bundle512 | 1379.44 | 1.28615 | 1.65412 | 0.10542 | 0.49488 | 4.18041 | 7.72097 |

At 1,024 threads the two sparse compute kernels together cost
2.11131 ms for Compact, 4.92033 ms for Gather and 4.91449 ms
for Bundle. Neither cooperative reader improved any of the nine
repeated down matrices on both visits relative to Compact.
A replay picked a layout for each physical matrix using positions
1–80 and scored positions 81–160. Among Stripe, Compact, Gather
and Bundle, Stripe won all 17 choices. Choosing in hindsight on
the second half saved nothing over uniform Stripe either. This uses
the same prompt and independent profiles, with no actual mixed run.

At 512 threads, Gather and Bundle took 4.64375 and 4.67529 ms for
the same two kernels. Compact took 2.31909 ms. The gap persisted
even for Gather and Compact at the same 1,398 MHz. Changing the
schedule recovered part of the cooperative readers' kernel cost, but
all three 512-thread builds lost to their full-size counterparts in
the uninstrumented runs. This experiment does not isolate register
spills, shuffle latency or memory transactions.

### Numerical checks and rollback

All eleven final configurations passed 41 CPU examples and 13 release
Metal examples each. The CPU inverse checks every code, signed scale,
half multiplier and required-window bit in one tile, including
exceptional inputs and both sign encodings. The Metal tests exercise
the real packer, ordinary projections and gated residuals.

Each measured Six executable matched the frozen reference bitwise on
42,205,184 FP32 logits across two 161-row sequences. All eight G32
view hashes, generated IDs and final logits were checked. The 512
diagnostics used these two traces without another BF16 panel run.

The two 1,024-thread cooperative readers reproduced the frozen Six
scores on both 16-prompt BF16 panels. Over 1,852 teacher-forced
positions Six matched 1,753 top-1 tokens and native Q4_K_M matched
1,756. Mean KL to BF16 was 0.02443609 and 0.02504385 respectively.
The prompt bootstrap 95% intervals were [−6.70%, +1.59%] for the
relative KL change of −2.43% and [−0.597, +0.268] percentage
points for the top-1 difference of −0.162 points. Both include zero.
These records support preservation of Six on the tested inputs.
They do not establish higher accuracy than Q4_K_M.

For the Apple g14s target, offline compilation with Metal 32023.922
matched all twelve compute code sections for default, first-active
and first-active striped builds against `bb195baa`. The optional
first-active striped Compact packer and two down sections changed
in that comparison. The Compact baseline above uses the rebuilt code.

Run from the repository root with the Metal bridge linked as above.
Replace the Bundle flag with Gather for its sibling. Add
`-Ddory2_serial_sparse6` for the 512-thread schedule.

```sh
s=scripts/dory2_reference
flags=(-Ddory2_first_sparse6 -Ddory2_bundle_sparse6)
scripts/run_safe.sh "$(command -v crystal)" 240 9000 spec "${flags[@]}" \
  spec/dory2_{sparse_layout,gdp_plane,sparse_tile,gdp_tile,q4_wave,gdp_compact,gdp_slim}_spec.cr \
  "$s"/g32_{command_spans,stage_clock,stage_labels,six_fold,six_slim}_spec.cr
DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 300 11000 spec \
  --release "${flags[@]}" spec/dory2_quant_metal_spec.cr --link-flags "$LINK"
```

Recheck after changing the source, compiler, device, model, selected
views, prompt set, mask trace or timing policy.

## Scheduling native Q4_K row pairs in FFN up and GDP input

The two-row decoder already shares one activation fragment and four
minima sums. Its inner row loop originally fetched the header and both
code slices for one row at a time. The experiment moves both rows'
loads ahead of that shared input work, leaving the three-wave loop,
packed dot products, FP32 operations and SIMD reduction in one common
body. It adds no buffer, repack, dispatch or barrier. The switch only
changes source scheduling. It makes no promise about hardware issue order.

* `-Ddory2_pair_up` targets the single-token 3,072-wide Q4_K ReLU²
  specialization. Six 8 still uses 12 G32 visits. The other 21 visits
  account for 445,906,944 bytes of Q4_K views per generated token.
* `-Ddory2_pair_gdp` targets the 34 grouped input dispatches. Seventeen
  are all Q4_K. The other 17 retain Q6_K for V and use this change for
  the five Q4_K projections. This covers 594,100,224 bytes of Q4_K
  views per token. The grouped kernel also serves narrow batches.
* The two switches compose. The Crystal build rejects a four-row or
  wave layout on the same projection and compact GDP with paired GDP.
  A wave layout on the other projection remains legal.

The total Q4_K extent remains 1,040,007,168 bytes per step. That counts
logical tensor visits, including repeated layers. We did not measure
physical memory transactions. Sparse Q6_K down, the G32 views and
general prefill GEMM keep their existing paths.

### Code generation and correctness

Offline `applegpu_g14s` compilation with safe math matched all four
checked compute text sections against `8152af0b` with pairing off.
The ordinary Q4_K decode section stayed at 8,200 bytes with all switches.
Only the selected entry points changed. Enabling both switches produced
the same targeted code as enabling each separately. A first version
explicitly unrolled the three waves. Removing that directive in isolation
reduced code size, so the measured version keeps the loop and shares
the original arithmetic. Code size alone cannot rank the kernels.

| Compute text in bytes | Control | Initial unrolled pair | Initial pair loop | Measured pair |
| --- | ---: | ---: | ---: | ---: |
| FFN up Q4_K | 5,624 | 10,232 | 5,590 | 5,590 |
| GDP all Q4_K | 2,976 | 8,004 | 2,966 | 2,966 |
| GDP with Q6_K V | 5,794 | 10,560 | 5,784 | 5,784 |

The plain build, Stripe control and three paired builds each passed
41 CPU and 14 release Metal examples. Synthetic native rows vary scale
headers and codes across adjacent outputs. The test compares all 12,288
FFN outputs and six separate GDP reference projections at 1, 3 and 8
tokens, including guards. Real-model checks cover the mixed V route.
Each measured Six build matched the frozen two-pass reference on two
161-row continuations, all 42,205,184 FP32 logits bit for bit. The
checks also verified the eight G32 hashes and 646,755,072 bytes of
striped sparse Q6_K residency.

### Isolated two-pass decode on M2 Max

Each process used one arm, a 50-token prompt, a warmup and three
160-step greedy generations with 2.8 seconds of rest between intervals.
No drafting. Launch and each repeat required three fresh GPU utilization
samples at or below 10%. The score is the fastest wall interval at an
unrounded active clock of at least 1,370 MHz, with at least 70% telemetry
coverage and GPU activity. Wall and GPU command times refer to the same
repeat. The native Q4_K_M reference has its own token history.

After the first Stripe series failed the clock gate on all three repeats,
a third complete sweep gave each main arm nine attempts. Every arm had
eligible repeats in at least two independent processes. The earlier
Stripe binary was an additional source and parity control. Its single
series reached 80.301 t/s at 1,397.02 MHz with 0.6291 ms outside GPU
commands per token. The table uses the rebuilt, matched Stripe control.

| Arm | Eligible | Peak t/s | Active MHz | Wall ms/token | GPU ms/token |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q4_K_M | 8/9 | 87.430 | 1,398.00 | 11.4377 | 11.3442 |
| Six Stripe | 5/9 | 85.259 | 1,398.00 | 11.7289 | 11.6529 |
| Pair up | 8/9 | 85.792 | 1,394.40 | 11.6561 | 11.5768 |
| Pair GDP | 8/9 | 86.256 | 1,396.74 | 11.5934 | 11.5163 |
| Pair both | 9/9 | 85.728 | 1,374.73 | 11.6648 | 11.5848 |

GDP pairing had the best Six peak, 1.17% above Stripe. The reverse
series favored up among the three candidates. In the third sweep, at
1,398 MHz for all five winners, GDP reached 85.577 t/s, both 85.424,
Stripe 85.259 and up 85.101. The fastest Six run needs to save another
0.4823 ms per step to reach 90 t/s. Its GPU commands alone exceed the
11.1111 ms budget by 0.4052 ms. All 159 subsequent commands were
already committed before the previous command ended.

### Where the time went

Separate pass timestamps on the same 160 positions gave the following
milliseconds per token. Each rebuilt arm's fastest eligible instrumented
repeat ran at 1,398 MHz. The mixed dispatch includes Q6_K V. Its timer
cannot isolate the Q4_K suffix.

| Pairing | Up Q4_K | Up Six | GDP all Q4_K | GDP mixed | Up and GDP input |
| --- | ---: | ---: | ---: | ---: | ---: |
| Off | 1.36144 | 1.06030 | 1.26373 | 1.62054 | 5.30601 |
| Up | 1.35668 | 1.06061 | 1.26623 | 1.62467 | 5.30819 |
| GDP | 1.36448 | 1.05846 | 1.26849 | 1.62081 | 5.31224 |
| Both | 1.35665 | 1.06102 | 1.27134 | 1.62544 | 5.31445 |

Comparing each switch twice, with the other switch off and on, gives
a small local reduction of 0.00477 and 0.00782 ms for Q4_K up. GDP input
took 0.00504 and 0.00588 ms longer. The unchanged G32 pipeline moved
by up to 0.00256 ms. These are differences between separate instrumented
peaks. The totals include clock and run variability.

Counting both visits of each repeated physical layer together, 9 of 15
native FFN matrices got faster in both comparisons. Only 2 of 23 GDP
groups did so, neither of them all-Q4_K. Choosing only the 8 GDP groups
that improved with paired up disabled cost an extra 0.00294 ms when
tested with paired up enabled. The analogous 10-matrix up subset saved
0.00564 ms, less than enabling all 15 in that comparison. This arithmetic
check uses the same prompt. It gives no reason to add per-layer routing.

### BF16 comparison

All three paired builds reproduced the Six score records on both frozen
16-prompt panels. The 1,852 pooled positions are a descriptive check.
Mean KL to the BF16 teacher was 0.02443609 for Six and 0.02504385 for
native Q4_K_M. The relative change was −2.427%, with a prompt bootstrap
95% interval of [−6.702%, +1.592%]. Top-1 agreement was 1,753 versus
1,756, a change of −0.162 percentage points [−0.597, +0.268]. Both
intervals cross zero. The paired paths preserve the measured Six outputs.
These panels do not establish superiority over Q4_K_M.

Keep both switches opt-in. The small local up improvement and the GDP
peak do not establish a repeatable improvement across the graph. The
combined schedule also showed no additive gain. Neither target was met.

### Reproduction and rollback

With the model paths and Metal bridge set as above, run the combined
case from the repository root. Remove either pairing flag to isolate its
counterpart or remove both for the Stripe control.

```sh
s=scripts/dory2_reference
flags=(-Ddory2_first_sparse6 -Ddory2_plane_sparse6 -Ddory2_pair_up -Ddory2_pair_gdp)
scripts/run_safe.sh "$(command -v crystal)" 240 9000 spec "${flags[@]}" \
  spec/dory2_{sparse_layout,gdp_plane,sparse_tile,gdp_tile,q4_wave,gdp_compact,gdp_slim}_spec.cr \
  "$s"/g32_{command_spans,stage_clock,stage_labels,six_fold,six_slim}_spec.cr
DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 300 11000 spec \
  --release "${flags[@]}" spec/dory2_quant_metal_spec.cr --link-flags "$LINK"
```

Repeat the numerical and timing comparisons after changes to the
shader, compiler, graph, device, model, Six selection, prompts or clock
policy.

## One SIMD group per FFN up or GDP input threadgroup

The previous row-pair schedule changed load order but gave no consistent
gain in the combined graph. This experiment holds the two-row dot products
and their reduction order fixed. The question is whether scheduling each
SIMD group separately saves time in both the target commands and greedy
two-pass generation.

`-Ddory2_solo_up` splits the fixed single-token 3072 × 12288 native
Q4_K ReLU² dispatch. `-Ddory2_solo_gdp` splits the six grouped GDP
projections, including the mixed Q6_K V prefix and the existing small-row
decode path. Both switches default to off. The latter is mutually exclusive
with `-Ddory2_gdp_quad`. Ordinary Q4_K projections, G32 Six, FFN down and
prefill GEMM retain their original geometry.

Each 32-thread group recovers its logical tile with `y >> 1` and its
SIMD index with `y & 1` before any GDP tile transpose. The 21 native up
calls and 34 GDP calls in the measured step use 353,152 threadgroups with
both switches enabled, up from 176,576. Both schedules execute 353,152
SIMD groups over these calls. Weight bytes, row ownership and barriers
are unchanged. These counts alone cannot predict hardware occupancy.

A CPU enumeration checked row ownership in 52 cases and detected an
intentionally dropped parity bit. Offline safe-math compilation for
`applegpu_g14s` matched the four control compute sections from `8cf59bf4`
byte for byte. The up-only build changed only the ReLU² entry. GDP-only
changed the two grouped entries. The joint build reproduced those changes.

The plain build, Stripe and each of the three trials passed 41 CPU
and 14 release Metal examples. Two further builds passed the same
Metal suite. One combined both solo switches with four Q4_K rows per
SIMD group and the GDP transpose. The other combined solo up with
128-thread GDP and both paired-load switches. A conflicting solo and
quad GDP build failed as intended. The tests check the dispatch geometry,
all output rows, guard regions and the ordinary non-ReLU fallback.

On two 161-position continuations, each measured Six build matched all
42,205,184 FP32 logits bit for bit. All eight G32 payload hashes and the
646,755,072-byte sparse Q6_K allocation also matched.

### Two-pass greedy generation on M2 Max

Each process ran one configuration with a 50-token code prompt, a warmup
and three 160-step continuations separated by at least 2.8 seconds.
Drafting stayed off. Launch and each repeat required three fresh GPU
utilization samples at or below 10%. No CPU idle threshold was used.
Rank only the fastest wall interval per configuration with unrounded
active frequency ≥1,370 MHz, at least 70% telemetry coverage and at least
70% GPU activity. Reject ambiguous sample delivery. The GPU command time
comes from the same winning repeat. Q4_K_M generated its own token history.

The denominator includes all repeats from processes with unambiguous
sample delivery. Low clocks and insufficient coverage count as failures.
Two additional solo up processes had co-delivered samples near a
measurement. All six repeats were discarded. Each main arm qualified
in at least two independent processes.

The previous Stripe executable reached 84.059 t/s at 1,398 MHz in a
separate check. The comparison uses the rebuilt Stripe control.

| Schedule | Eligible | Peak t/s | Active MHz | GPU ms/token | Outside commands ms/token |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q4_K_M | 8/12 | 88.550 | 1,396.98 | 11.2206 | 0.0724 |
| Six Stripe | 8/18 | 85.424 | 1,398.00 | 11.6167 | 0.0896 |
| Solo up | 6/15 | 86.297 | 1,389.10 | 11.5166 | 0.0713 |
| Solo GDP | 8/15 | 85.620 | 1,398.00 | 11.5881 | 0.0914 |
| Solo both | 8/15 | 85.401 | 1,398.00 | 11.6310 | 0.0785 |

Solo up had the highest Six peak, 1.02% above Stripe. The last sweep
ran the four Six schedules in reverse order. Their best eligible rates
were 82.425 t/s for both switches, 80.947 for GDP, 81.642 for up and
80.100 for Stripe. That sweep had longer gaps outside the GPU commands.
The winning schedule changed. The peaks alone cannot establish a
repeatable gain from splitting up.

In the best solo up repeat the GPU covered 99.385% of wall time.
All 159 following command buffers were committed before their predecessors
finished. Reaching 90 t/s would require saving 0.4767 ms per token,
including at least 0.4055 ms inside GPU commands even if all remaining
wall time could be removed.

### Time inside the targeted dispatches

A separate instrumented series recorded Metal pass timestamps on the same
160 steps. Each row uses the fastest eligible instrumented repeat, in
milliseconds per token. The 17 mixed GDP calls include both the Q6_K V
prefix and the remaining Q4_K projections. The 12 Six calls are an
unchanged control.

| Schedule | Active MHz | GDP Q4_K | GDP mixed | Up Q4_K | Up Six | GDP input + up |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stripe | 1,398.00 | 1.26576 | 1.62662 | 1.36560 | 1.05788 | 5.31587 |
| Solo up | 1,398.00 | 1.26974 | 1.62208 | 1.36730 | 1.06114 | 5.32026 |
| Solo GDP | 1,397.92 | 1.29271 | 1.65190 | 1.37994 | 1.06619 | 5.39075 |
| Solo both | 1,398.00 | 1.27591 | 1.62907 | 1.36756 | 1.06257 | 5.33511 |

Splitting GDP cost 0.05223 ms with solo up disabled and 0.01317 ms
with it enabled. None of 23 physical GDP groups improved in both
comparisons. Splitting up cost 0.00170 ms with solo GDP disabled and
saved 0.01239 ms with it enabled. The unchanged Six pipeline varied
by up to 0.00831 ms between matched arms. Grouping repeat visits by
physical matrix, only 5 of 15 native up matrices improved in both
comparisons. Choosing those five from the first comparison saved
0.00414 ms in the second, less than splitting all 15 there. These
comparisons use independent peaks on one prompt and give no support
for adding per-layer routing.

### Scope of the hardware measurements

GPU activity from powermetrics and the union of GPU command intervals
measure different properties. Neither gives SIMD occupancy. The first
Metal System Trace captures failed the environment check and were
discarded. Launching the interpreter directly through Instruments exited
with code 54 before either workload produced a marker. A separate native
launcher returned the same error on the control. There is no qualified
hardware occupancy or bandwidth comparison for this experiment.

### Fidelity to the frozen reference

Each of the three split schedules reproduced the Six score records on
two disjoint panels of 16 prompts. Across 1,852 teacher-forced positions,
Six matched 1,753 BF16 top-1 IDs. Q4_K_M matched 1,756. The change
was −0.162 percentage points, with a 95% prompt bootstrap interval of
[−0.597, +0.268]. Mean KL to BF16 was 0.02443609 versus 0.02504385,
a relative change of −2.427% [−6.702%, +1.592%]. Both intervals include
zero. Matching Six on these inputs does not establish higher accuracy
than Q4_K_M.

Keep both switches off by default. The combined schedule did not beat
the Stripe peak, and the targeted pass times do not corroborate a
consistent solo up speedup. Neither the 90 t/s goal nor higher fidelity
than native Q4_K_M was established.

### Reproduction and rollback

Use the model paths and Metal bridge above. From the repository root,
run the joint case or omit either solo flag to isolate the other. Omit
both solo flags for the Stripe control.

```sh
s=scripts/dory2_reference
flags=(-Ddory2_first_sparse6 -Ddory2_plane_sparse6 -Ddory2_solo_up -Ddory2_solo_gdp)
scripts/run_safe.sh "$(command -v crystal)" 240 9000 spec "${flags[@]}" \
  spec/dory2_{sparse_layout,gdp_plane,sparse_tile,gdp_tile,q4_wave,gdp_compact,gdp_slim}_spec.cr \
  "$s"/g32_{command_spans,stage_clock,stage_labels,six_fold,six_slim}_spec.cr
DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 300 11000 spec \
  --release "${flags[@]}" spec/dory2_quant_metal_spec.cr --link-flags "$LINK"
```

Repeat the comparisons after changes to the shader, compiler, graph,
device, weight files, G32 selection, prompt set or frequency policy.

## Native Q4_K nibble conversion and activation lifetime

The native two-row decoder already loads one activation fragment per
lane and uses its four minimum-correction sums twice. The experiment
changes the lifetime of that fragment and the integer conversion in the
dot product. It adds no shuffle, barrier, weight repacking or dispatch.

* `-Ddory2_byte_q4` extracts the four unsigned nibbles of a halfword
  from two bytes. The four ordered FP32 sums use values from 0 through
  15. Scale the sums by 1, 256, 16 and 4096 before the original final
  expression. Moving a power of two through arithmetic is exact for
  normal-range intermediates. Underflow and overflow are outside that
  argument.
* `-Ddory2_reuse_q4` processes two activations from each of four
  quarters and applies all eight values to both output rows before
  advancing to the next pair. It trades two arrays of 16 activation
  values for four live vector accumulators and the paired code words.
  The source schedule alone does not establish a register saving.
* Both switches compose. They apply to native two-row 3072-wide Q4_K
  ReLU² up and grouped GDP input, including the five Q4_K projections
  beside Q6_K V. Wave layouts, compact GDP, four-row tiles and ordinary
  non-ReLU GEMV bypass the experiment. G32, FFN down, Q6_K V arithmetic
  and prefill GEMM retain their existing paths.

For one SIMD group, 32 lanes × 3 waves × 4 steps × 8 values cover
all 3,072 inputs exactly once. A separate address check reproduced
all 6,144 (row, nibble) pairs and rejected three index mutations.
Each activation already has one lane owner for both rows. Shuffling
these values between lanes cannot reduce the logical input count.

The affected Q4_K views still account for 1,040,007,168 bytes per
generated token with Six 8. These are logical tensor visits. This
experiment does not measure DRAM transactions or SIMD occupancy.

### Code generation and numerical checks

The first byte decoder shifted individual nibbles back into their
original bit positions. The offline Metal compiler emitted identical
compute sections for the combined and reuse-only cases. Moving the
scale correction after the four additions produced four distinct
versions of each targeted entry point. With both switches off, all
four compute sections matched `f6211824` under safe math on
`applegpu_g14s`. Code size in bytes is diagnostic only.

| Entry point | Control | Byte | Reuse | Both |
| --- | ---: | ---: | ---: | ---: |
| Ordinary Q4_K | 8200 | 8200 | 8200 | 8200 |
| ReLU² up | 5624 | 6018 | 5614 | 6006 |
| GDP Q4_K | 2976 | 3364 | 2968 | 3354 |
| GDP with Q6_K V | 5794 | 6182 | 5786 | 6172 |

Replacing both fallback code loads with compile-time zeros on the
streaming path left all four compute sections identical in reuse and
joint builds. This checks the compiler output for the tested target.
It cannot rule out a different schedule on another compiler.

The CPU arithmetic check covered all 65,536 packed words and 5,000
seeded two-row cases. A separate unflagged scalar Metal library supplied
the reference for synthetic Q4_K projections. The tests exercise both
signs of the FFN input, cancellation, asymmetric codes, output guards
and 1, 3 and 8 GDP tokens. Two deliberately damaged builds each failed
the row comparison. One discarded bit 3 of low nibbles. The other
reused the first row's high-half codes for the second row.

Five builds passed the 41 CPU examples each. Seven release builds
passed all 14 Metal examples each, including the unflagged build and
two combinations with previous scheduling and tile options.

Each measured Six build matched every one of the 42,205,184 FP32 logits
and the generated IDs from two frozen 161-position continuations. The
same eight G32 payload hashes and 646,755,072 bytes of sparse Q6_K
residency were checked before generation.

### Full two-pass greedy decode

On M2 Max, each process used a 50-token code prompt, a warmup and
three separate 160-step continuations with at least 2.8 seconds between
runs. Drafting stayed off. The new builds used the same G32 Six 8
Stripe weights. Native Q4_K_M used its own token history. All shared
the first-active and plane sparse Q6_K options.

Each launch and repeat required three fresh device readings at or below
10% utilization. There was no CPU idle gate. Rank the best wall time
at an unrounded active frequency of at least 1,370 MHz with at least 70%
telemetry coverage and 70% GPU activity. The GPU column uses the same
repeat. Reject co-delivered telemetry near a measurement. Retain slow
clocks and missing coverage in the denominator of accepted processes.

| Arm | Eligible | Tokens/s | Active MHz | GPU ms/token | Remaining wall ms/token |
| --- | ---: | ---: | ---: | ---: | ---: |
| previous | 3/3 | 84.298 | 1398.00 | 11.7663 | 0.0963 |
| native | 4/9 | 86.865 | 1373.34 | 11.3442 | 0.1679 |
| control | 5/12 | 84.964 | 1382.42 | 11.6644 | 0.1052 |
| byte | 5/9 | 80.017 | 1395.44 | 12.4091 | 0.0883 |
| reuse | 5/12 | 84.872 | 1398.00 | 11.7012 | 0.0812 |
| joint | 6/9 | 80.012 | 1398.00 | 12.4085 | 0.0896 |

The previous Stripe executable and the rebuilt control have both new
switches off. The native row runs the previous executable without the
eight Six replacements. One additional native process was excluded
because clock samples arrived together. Of the 54 retained timing
windows, 28 qualified, 22 ran below the frequency floor and four lacked
usable telemetry. Every ranked configuration except the historical
binary had a qualifying repeat in at least two separate processes.

Restricting the comparison to 1,398 MHz gave 84.918 t/s for control,
84.872 for reuse and 80.012 for both. Byte alone had no full-graph
repeat at precisely that clock. There is no measured gain from changing
the activation lifetime in this comparison. The best main Stripe
control needs to save another 0.659 ms/token to reach 90 t/s.

### Where time changed

In separate instrumented processes, use the fastest qualifying repeat
of each build. The columns show ms/token over both passes. There were
17 Q4_K GDP calls, 17 mixed GDP calls with Q6_K V, 21 ordinary Q4_K
up calls and 12 unchanged G32 Six up calls per token. Timing individual
Metal passes adds overhead. These subtotals cannot be added directly
to the full-graph wall times.

| Arm | Active MHz | GDP Q4 | GDP mixed | Up Q4 | Up Six | GDP + up |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| previous | 1398.00 | 1.31686 | 1.68978 | 1.41695 | 1.08262 | 5.50621 |
| control | 1398.00 | 1.28442 | 1.64399 | 1.38532 | 1.07090 | 5.38463 |
| byte | 1398.00 | 1.57324 | 1.74910 | 1.65308 | 1.06733 | 6.04276 |
| reuse | 1398.00 | 1.28118 | 1.64961 | 1.37609 | 1.06785 | 5.37472 |
| joint | 1398.00 | 1.59365 | 1.78650 | 1.65972 | 1.07235 | 6.11222 |

Across the 38 affected physical matrices, adding byte conversion cost
0.662 ms/token with reuse off and 0.733 ms/token with reuse on. No
matrix got faster in both comparisons. Streaming eight values saved
0.00685 ms/token with byte conversion off and cost 0.06444 with it on.
Only three matrices got faster in both comparisons, all in FFN up.
The 18 matrices selected by a positive reuse delta on the original
decoder lost a combined 0.02519 ms/token with byte conversion enabled.
These results do not support a per-layer routing rule.

### Additional activation schedules

Two additional source snapshots were tested separately. Each passed
the 14 release Metal examples and the same 42,205,184-logit comparison.
Neither ran the BF16 panels. Compare each against its own rerun of
the identical control binary. The counts include all three repeats
of each process with unambiguous clock delivery.

* The half-fragment version reused 16 values across two rows before
  loading the remaining 16. It retained the original packed dot product.
  Its best pass reached 84.524 t/s at 1,398 MHz (2/9 eligible) against
  85.343 at 1,397.04 MHz (2/6) for its control.
* The paired version fed the earlier two-row loader's code words
  directly into the eight-value loop. It used the previous pair flags
  on both up and GDP with a separate shader snapshot.
  The best eligible repeat reached 85.960 t/s (6/6 eligible) versus
  83.996 for its control (3/3), both at 1,398 MHz. The wall-time
  difference of 43.53 ms over 160 steps included 25.73 ms in GPU
  command intervals. Time outside those intervals contributed the rest.

### Integrated pair and activation reuse

With `-Ddory2_reuse_q4`, the decoder now consumes prefetched code
words when `-Ddory2_pair_up` or `-Ddory2_pair_gdp` selects that
projection. No change to the default flags or the weight format is
needed. The final shader generated identical compute sections to the
paired prototype when both pair switches were enabled. The four main
builds also retained their exact compute sections. Enabling only one
pair switch changed just the selected pipelines.

The integrated build passed 41 CPU and 14 Metal examples, plus both
full greedy logit comparisons. The first four launches ran the control,
the integrated build twice and the control again in separate processes.
Four consecutive control series failed the clock or telemetry gate.
After the stage and fidelity checks, one more control and integrated
pair ran under the same conditions. All 43 graph and instrumented
attempts across these experiments had disjoint measurement intervals.

| Final comparison | Eligible | Tokens/s | Active MHz | GPU ms/token | Wall ms/token |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stripe control | 5/18 | 85.368 | 1398.00 | 11.62146 | 11.71403 |
| Paired reuse | 7/9 | 84.828 | 1382.28 | 11.63628 | 11.78853 |

The prototype's lead did not repeat. At exactly 1,398 MHz there was
one eligible repeat per build, 85.368 and 81.914 t/s respectively.
In the best eligible wall runs, all 159 subsequent command buffers
were submitted ahead of time. The wait for the first GPU interval
was 14.57 ms for Stripe and 24.14 ms for paired reuse. Even eliminating
all time outside the paired build's GPU intervals would leave a gap
of 0.525 ms/token to the 90 t/s target.

In the instrumented series the three affected dispatch types together
took 4.30027 ms/token at 1,397.39 MHz versus 4.30535 at 1,381.93 MHz
for the control. Pure Q4_K GDP cost 0.00224 ms more. Mixed GDP saved
0.00305 ms and Q4_K up saved 0.00426 ms. The net saving of 0.00508 ms
was smaller than the 0.00617 ms shift in the unchanged Six up kernel.
These profiles have different clocks and give no convincing evidence
that the new code speeds up the targeted operations.

### Fidelity to BF16 and decision

The three main trials and the integrated pair build reproduced every
Six score record on two disjoint frozen panels of 16 prompts each.
Six matched 1,753 of 1,852 BF16 top-1 IDs (94.654%) and native Q4_K_M
matched 1,756 (94.816%).
The difference was −0.162 percentage points with a 95% prompt bootstrap
interval of [−0.597, +0.268]. Mean KL to the teacher was 0.02443609
versus 0.02504385, a relative change of −2.427% [−6.702%, +1.592%].
Both intervals include zero. The exact greedy checks protect behavior
on their two continuations. They cannot establish a general advantage
over Q4_K_M.

Keep both switches off by default. Neither the 90 t/s target nor a
quality advantage over native Q4_K_M was demonstrated.

### Reproduction and rollback

Use the model paths and Metal bridge above. Omit either of the two Q4
flags to isolate the other. Omit both for the Stripe control.
For the integrated pair case, replace `-Ddory2_byte_q4` with
`-Ddory2_pair_up -Ddory2_pair_gdp` and keep `-Ddory2_reuse_q4`.

```sh
s=scripts/dory2_reference
flags=(-Ddory2_first_sparse6 -Ddory2_plane_sparse6 -Ddory2_byte_q4 -Ddory2_reuse_q4)
scripts/run_safe.sh "$(command -v crystal)" 240 9000 spec "${flags[@]}" \
  spec/dory2_{sparse_layout,gdp_plane,sparse_tile,gdp_tile,q4_wave,gdp_compact,gdp_slim}_spec.cr \
  "$s"/g32_{command_spans,stage_clock,stage_labels,six_fold,six_slim}_spec.cr
DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 300 11000 spec \
  --release "${flags[@]}" spec/dory2_quant_metal_spec.cr --link-flags "$LINK"
```

Repeat the comparisons if the decoder, compiler, device, graph, weights,
Six selection, prompt set or clock policy changes.

## Native Q4_K dot conversion and one-row SIMD scheduling

This experiment keeps the native Q4_K payload, the G32 Six 8 Stripe
selection, sparse Q6_K down, the two Dory passes and greedy sampling
fixed. The controls and candidates use 64 threads per threadgroup.
The switches are independent and opt-in.

* `-Ddory2_dot_q4` converts each masked 16-bit word to half and widens
  it to float before multiplying. There are just 16 possible values
  for each of the four masks. Even the largest, `0xf000` (61,440), is
  exactly representable. Inputs, dot accumulation, scale and minimum
  corrections, SIMD sums and ReLU² stay in FP32. This path applies to
  native FFN up and the Q4_K portions of both grouped GDP inputs.
  It bypasses the packed wave and compact layouts. The byte and
  streaming-dot options are mutually exclusive with this conversion.
* `-Ddory2_q4_up1` and `-Ddory2_q4_gdp1` independently assign one
  output row to each SIMD group. Two rows remain the default and four are
  still available. The one-row schedule doubles the number of SIMD
  groups for those Q4_K rows and gives up reuse of activations across
  a pair. The mixed GDP kernel still processes its Q6_K V prefix
  three rows per SIMD group. The host applies the FFN row setting
  only to the fixed, single-token 3072 × 12288 ReLU² shape.
  The scheduler rejects conflicting row counts and paired loads
  with a non-paired tile for that projection.

### Numerical counterexample and checks

An initial implementation scaled input fragments by powers of two
before the dot and moved the compensations out of the final expression.
The second position of the code continuation failed full-logit parity.
In a CPU model, permitting contraction changed FP32 outputs even when
the component dots matched after rescaling. This is a plausible cause
of the failure. The GPU comparison alone cannot identify the failing
instruction. The scaled variant was discarded before timing.

For the replacement, all 65,536 possible input words passed each
mask's half round-trip. The fragment model matched the packed reference
across three million normal-range cases in each of three contraction
modes. The offline g14s safe-math build reproduced the original four
compute sections with all switches off. At two rows per SIMD group
the half path changed FFN up from 5,624 to 5,622 bytes and left the
length of both GDP sections unchanged. One row alone reduced FFN up
to 4,524 and pure Q4_K GDP from 2,976 to 1,906 bytes. Code size
does not measure occupancy, memory traffic or runtime.

Every timed Stripe build matched the frozen token IDs and all
42,205,184 FP32 logits across two 161-position continuations. The
native Q4_K_M comparison uses its own history. The releases checked
all eight Stripe payload hashes and the 646,755,072-byte sparse
Q6_K residency. These are decode experiments. Prefill is unchanged.

### Isolated full-graph generation

Each M2 Max process used a 50-token code prompt, a warmup and three
160-step continuations without drafting. The driver required three
fresh readings of at most 10% GPU utilization before launch and each
repeat, with at least 2.8 seconds between runs and no CPU idle gate.
Only the fastest eligible wall time per arm is ranked. Each window
requires an unrounded active frequency of at least 1,370 MHz,
at least 70% clock coverage and at least 70% GPU activity. The GPU
column is from the same repeat. Co-delivered clock samples near a
measurement invalidate the entire process.

| Arm | Eligible | Tokens/s | Active MHz | GPU ms/token | Remaining wall ms/token |
| --- | ---: | ---: | ---: | ---: | ---: |
| previous | 4/9 | 85.063 | 1397.73 | 11.6330 | 0.1230 |
| native | 5/6 | 87.822 | 1398.00 | 11.3117 | 0.0750 |
| control | 5/12 | 86.054 | 1392.13 | 11.5549 | 0.0657 |
| dot | 6/12 | 85.293 | 1382.08 | 11.5902 | 0.1341 |
| row | 4/9 | 82.964 | 1386.34 | 11.9814 | 0.0720 |
| joint | 5/6 | 82.548 | 1384.74 | 12.0070 | 0.1071 |

Here, `previous` is the prior Stripe control executable and `native`
is the same binary without the eight Six replacements. The four
current builds use identical sources. `control` has both changes
off, `dot` only changes the conversion, `row` selects one row in
both projections and `joint` enables both. The first qualifying
historical process had a 346 ms lead before the first GPU command.
It remains in the data. A separate historical repeat and a final
dot/control pair were collected after the fidelity checks.

The final pair produced 85.130 t/s for dot at 1,398.00 MHz and
84.978 t/s for control at 1,392.30 MHz. The ordering reversed
relative to the best-of-series results. There is no repeatable
end-to-end gain from the conversion. The fastest Stripe control
needs a further 0.51 ms/token to reach 90 t/s. Keep the original
dot and two rows per SIMD group as defaults.

### Where time changed

The following counter runs used separate processes. Each row reports
the fastest qualifying instrumented repeat for that arm, in ms/token.
GDP mixed includes its Q6_K V prefix. The final column also includes
the unchanged Six dispatches as a check on measurement variation.
These runs have instrumentation overhead and do not enter the
wall-clock ranking.

| Arm | Active MHz | GDP Q4 | GDP mixed | Up Q4 | Up Six | GDP + up |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| control | 1398.00 | 1.26833 | 1.62558 | 1.36637 | 1.06213 | 5.32241 |
| dot | 1398.00 | 1.26777 | 1.62131 | 1.36310 | 1.06098 | 5.31316 |
| row | 1398.00 | 1.44257 | 1.70670 | 1.54129 | 1.07203 | 5.76258 |
| joint | 1378.24 | 1.45612 | 1.72557 | 1.55083 | 1.08359 | 5.81612 |

Across 21 native FFN up, 17 pure Q4_K GDP and 17 mixed GDP visits,
both schedules produce 601,856 Q4_K output rows. The one-row version
increases Q4_K SIMD groups from 300,928 to 601,856. Q6_K V stays
at 52,224 SIMD groups. In total the kernels launch 327,040 threadgroups
instead of 176,576. Logical Q4_K activation requests double from
3,697,803,264 to 7,395,606,528 bytes per token before caching.
Neither physical DRAM reads nor SIMD occupancy were measured here.

At 1,398 MHz, one row made all 38 targeted physical projections
slower, grouping all visits to a layer. Native FFN up cost an extra
0.175 ms/token, pure GDP an extra 0.174 and mixed GDP an extra 0.081.
The half conversion alone saved 0.0081 ms/token across the same
projections. On the one-row schedule the conversion cost 0.0420 ms
more, with a lower clock on the combined run. Only two of 38
projections improved in both comparisons. The 24 that looked faster
on the two-row schedule collectively lost 0.0293 ms on the one-row
schedule. This comparison supplies no reliable per-layer selection
rule.

### Fidelity and reproduction

The three candidates reproduced every recorded Six score on two
disjoint 16-prompt BF16 panels. Across 1,852 positions, Six matched
1,753 teacher top-1 IDs (94.654%) and native Q4_K_M matched 1,756
(94.816%). The difference was −0.162 percentage points with a 95%
prompt bootstrap interval of [−0.597, +0.268]. Mean KL to BF16 was
0.02443609 for Six and 0.02504385 for native, a relative change of
−2.427% [−6.702%, +1.592%]. Both intervals include zero. The
bitwise checks protect the evaluated continuations. The panels
do not establish higher accuracy than Q4_K_M.

The schedule and other CPU checks passed 44 examples per build for
plain, control, dot, row and joint. The Metal suite passed 14 examples
in each of those builds and two asymmetric solo/tiled configurations.
It exercises individual packed components, adjacent rows, grouped
outputs, odd batches, guard regions and fallback dimensions. In
separate shader copies, clearing the high bit of the lowest nibble
and suppressing SIMD group 1 on one-row tiles each caused a mismatch
against the independent native GEMV.

Use the bridge and model paths above. Drop the dot flag or the two
one-row flags for the individual trials. Omit all three for control.
The independent row flags also permit asymmetric FFN/GDP schedules.

```sh
s=scripts/dory2_reference
flags=(-Ddory2_first_sparse6 -Ddory2_plane_sparse6 -Ddory2_dot_q4 -Ddory2_q4_up1 -Ddory2_q4_gdp1)
scripts/run_safe.sh "$(command -v crystal)" 240 9000 spec "${flags[@]}" \
  spec/dory2_{sparse_layout,gdp_plane,q4_schedule,sparse_tile,gdp_tile,q4_wave,gdp_compact,gdp_slim}_spec.cr \
  "$s"/g32_{command_spans,stage_clock,stage_labels,six_fold,six_slim}_spec.cr
DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 300 11000 spec \
  --release "${flags[@]}" spec/dory2_quant_metal_spec.cr --link-flags "$LINK"
```

Re-run on a change to the GPU, compiler, dispatch geometry, decoder,
model or Six payload, prompt panel, graph or clock policy.

## Interleaving Q4_K weights for a pair of output rows

The fixed decoder already reads one activation fragment and computes
its minimum-correction sums once for two rows. A single row gave up
this reuse. Four rows put more live values in each lane. This probe
keeps two rows and changes which weight bytes travel together.

The independent switches are `-Ddory2_zip_up` and `-Ddory2_zip_gdp`.
Each pair of 3,072-wide rows still occupies 3,456 bytes. A pair has
three 1,152-byte waves of four Q4_K blocks per row. In each wave,
lane `l` reads a `uint4` at `16*l` and another at `512 + 16*l`.
The two 8-byte halves of each load belong to the two output rows.
The corresponding native block headers start at byte 1,024, in row
order. All code bits, scales and minima survive. Both loads precede
the activation loop. The FP32 arithmetic, SIMD reductions, 64-thread
dispatch and barrier count stay fixed. The older Wave layout gives
one lane both fragments from a single row per load instead.

The weights owner materializes a shared copy of each active Q4_K view
on first use. The 15 FFN up matrices add 318,504,960 bytes. The 125 GDP
matrices add 378,003,456 bytes. Joint residency grows by 696,508,416
bytes before allocator rounding. Packing happens during warmup.
Original views remain available to prefill. The two switches select
only single-token fused FFN up and grouped GDP decode, including
small grouped verifier batches. Ordinary Q4_K projections, the mixed
GDP Q6_K V rows, G32 Six 8 and sparse Q6_K down keep their own paths.

### What changes in memory

Sum the aligned lines touched by each SIMD load expression over
21 FFN up and 187 GDP Q4_K matrix visits. All 140 native views in the
captured GGUF start at offset 96 modulo 128. Assume the packed buffers
start at zero modulo 128. Count a repeated line once per expression
in the first two columns, once per row pair in the last column.

| Q4_K layout | Summed 64 B lines | Summed 128 B lines | Distinct 128 B lines per pair, summed |
| --- | ---: | ---: | ---: |
| Native | 32,500,224 | 25,277,952 | 8,425,984 |
| Wave both | 16,250,112 | 9,930,624 | 8,125,056 |
| Zip both | 16,250,112 | 9,027,840 | 8,125,056 |

The summed 128 B count falls 9.09% from Wave to Zip. Both request
1,848,901,632 lane bytes per step including repeated headers. Shifting
the packed base by 16 bytes erases the line-count advantage. These
are address calculations. Cache hits and physical DRAM transfers were
not measured. At 601,856 Q4_K rows per step, all timed configurations
use 300,928 Q4_K SIMD groups.

The offline Apple g14s safe-math build kept all four control compute
sections identical to `3d05a908`. Zip changed the FFN up section
from 5,624 to 5,574 bytes, pure GDP from 2,976 to 2,954 and mixed GDP
from 5,794 to 5,770. The ordinary projection stayed identical. The
first mixed Zip/Wave compile exposed a declaration in an unbraced
fallback. Moving that declaration before the Zip branch restored
both cross-layout builds. Their selected sections match the individual
builds. Section size alone does not predict kernel latency.

### Isolated full-graph generation

Each M2 Max process ran one variant, one warmup and three timed
160-step greedy continuations without drafting. Each launch and timed
pass required three fresh GPU samples at or below 10%. There was no
CPU-idle requirement. Rank the best wall rate at an unrounded active
frequency of at least 1,370 MHz with at least 70% telemetry coverage
and 70% activity. GPU time is the union of the command intervals in
the same winning repeat. The stock Q4_K_M reference follows its own
greedy trajectory. Only the Six 8 runs share the fixed continuation.

| Layout | Eligible | Best t/s | Active MHz | GPU ms/token | Other wall ms/token |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous Six executable | 3/3 | 78.478 | 1382.70 | 12.0609 | 0.6815 |
| Stock Q4_K_M | 5/6 | 87.732 | 1381.48 | 11.3270 | 0.0714 |
| Six control | 4/9 | 85.200 | 1388.48 | 11.6705 | 0.0667 |
| Zip up | 4/12 | 84.854 | 1389.45 | 11.6802 | 0.1047 |
| Zip GDP | 3/9 | 84.582 | 1389.36 | 11.6849 | 0.1379 |
| Zip both | 4/6 | 84.826 | 1375.43 | 11.5829 | 0.2059 |
| Wave both | 3/9 | 84.401 | 1384.00 | 11.6817 | 0.1664 |

Each current layout and stock Q4_K_M had qualifying repeats in at
least two processes. The previous binary in Six mode had one process
and is included only for context. The table excludes one entire Wave
process with co-delivered frequency samples. After the BF16 checks,
another Wave process and a Zip up process both had zero qualifying
repeats. Their six attempts remain in the denominators. The optional
extra sweep stopped in cooldown before the next process. The primary
comparison was complete before these additional attempts.

The best Zip up result trailed the Six control by 0.41%. Joint Zip
saved 0.0876 ms in the GPU intervals of the two winning repeats, but
the remaining wall time grew by 0.1392 ms. The two fastest Zip layouts
are separated by just 0.028 t/s. These peaks give no reliable layout
advantage. The Six control needs to save 0.6260 ms/token to reach
90 t/s. Its GPU intervals alone exceed the 11.1111 ms budget by
0.5594 ms/token. Leave both flags off by default. Removing the flags
also avoids retaining the second set of weights.

### Separate in-command profiles

All five fastest eligible instrumented repeats ran at 1,398.00 MHz.
The columns give milliseconds per generated token. Mixed GDP includes
Q6_K V and the remaining Q4_K projections. The subtotal includes the
unchanged G32 pipeline. These instrumented runs are separate from the
wall-rate ranking.

| Layout | GDP Q4 | GDP mixed | Up Q4 | Up Six | GDP input + FFN up |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control | 1.26664 | 1.62809 | 1.36918 | 1.05985 | 5.32376 |
| Zip up | 1.28179 | 1.64538 | 1.38015 | 1.06852 | 5.37585 |
| Zip GDP | 1.27471 | 1.62433 | 1.36722 | 1.05932 | 5.32558 |
| Zip both | 1.27551 | 1.62600 | 1.36764 | 1.06063 | 5.32977 |
| Wave both | 1.27893 | 1.63693 | 1.36543 | 1.06199 | 5.34329 |

Compare each switch with the other off and again with the other on.
Zip up cost 0.0110 and 0.0004 ms on its own Q4_K kernels. None of the
15 physical FFN up matrices improved both times. Zip GDP saved 0.0038
and 0.0194 ms on mixed GDP, with 11 of 13 physical blocks improving in
both comparisons. None of the ten all-Q4_K GDP blocks improved twice.
The unchanged G32 stages also moved by up to 0.0087 ms. The measured
mixed-block savings are small compared with the gap to 90 t/s, and
the same-prompt comparisons cannot establish a per-layer policy.

### Correctness and reproduction

For each timed Six 8 build, two 161-position continuations matched
all 42,205,184 FP32 logits bit for bit against the frozen reference.
The eight G32 Stripe payloads and sparse Q6_K allocation were checked
as well. Each new layout and Wave reproduced the Six scores on two
disjoint, fixed 16-prompt BF16 panels. Across the 1,852 positions,
Six matched 1,753 teacher top-1 IDs (94.654%) and stock Q4_K_M matched
1,756 (94.816%). The difference was −0.162 percentage points with a
95% prompt bootstrap interval of [−0.597, +0.268]. Mean KL to BF16
was 0.02443609 versus 0.02504385, a change of −2.427% [−6.702%,
+1.592%]. Neither interval excludes zero. This preserves the measured
Six behavior without establishing higher accuracy than Q4_K_M.

The CPU suite ran 49 examples per configuration on plain, control,
Zip up, Zip GDP, joint and Wave. The host rejected 15 incompatible
flag combinations. The Metal suite ran 14 examples each on those six
builds and two asymmetric combinations of Zip and Wave. Separate
single-fault builds swapped just the low code halves or just the two
sets of headers. The scalar GEMV oracle detected both errors. A
separate GDP V overlay test checked the selected buffers against
standalone projections at one and thirteen tokens.

Use the model paths and bridge above. Drop either Zip flag for the
isolated tests. Drop both for the native-layout Six control. Replace
both with the two Wave flags for the layout comparison.

```sh
s=scripts/dory2_reference
flags=(-Ddory2_first_sparse6 -Ddory2_plane_sparse6 -Ddory2_zip_up -Ddory2_zip_gdp)
scripts/run_safe.sh "$(command -v crystal)" 240 9000 spec "${flags[@]}" \
  spec/dory2_{sparse_layout,gdp_plane,q4_schedule,sparse_tile,gdp_tile,q4_wave,q4_zip,gdp_compact,gdp_slim}_spec.cr \
  "$s"/g32_{command_spans,stage_clock,stage_labels,six_fold,six_slim}_spec.cr
DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 300 11000 spec \
  --release "${flags[@]}" spec/dory2_quant_metal_spec.cr --link-flags "$LINK"
```

Re-run on a change to the GPU, compiler, dispatch geometry, decoder,
model or Six payload, prompt panel, graph or clock policy.

## G32 Six with 1,792-byte rows

This opt-in experiment on top of `ab8aaa50` changes the in-memory FFN up
layout for `six` and `six_all`. It leaves the GGUF, the G32 selection,
the quantizers and the default Six Stripe path unchanged. The measured
subset uses layers 3, 6, 8, 13, 15, 20, 22 and 34. The last four are
visited twice. All 12 G32 calls issue six waves per row. The other 21
FFN up calls and all GDP weights are unchanged.

**Layout.** Stripe repeats the count and six high ID fields in a
32-bit word for each of 16 slots. Six Mask keeps 48 header bytes,
16 control bytes, 192 descriptor bytes and the same 1,536 code bytes.
This puts the codes at offset 256. A slot serves a pair of lanes.
On rows with 81–96 linear groups, the first 80 stream ranks are linear.
For each of them, native ID minus rank counts the preceding Gaussian
groups and is at most 15. Store that offset in the high nibble of the
16-bit descriptor. The final wave always uses the native low nibble
and three high bits from its control byte. The other bits store the
Gaussian count. This also covers a sixth all-linear wave.

With 0–80 linear groups, bit 7 of the first control byte marks a
seven-bit linear count. Five cumulative counts at native boundaries
16 through 80 supply the high ID bits through the same SIMD shuffles
as Six Fold. The low nibbles remain native. The two routes are uniform
within a SIMD group and preserve the order of FP32 operations. Of
147,456 row visits, 138,269 (93.77%) take the offset route. The 3,918
visits with exactly 80 linear groups use the cold route because an
offset of 16 is possible. Direct has the same stride and a different
format, so dispatch checks the mode as well as the byte count.

| Packed extent | Six Stripe | Six Mask | Reduction |
| --- | ---: | ---: | ---: |
| Bytes per row | 1,840 | 1,792 | 48 |
| G32 resident bytes, eight matrices | 180,879,360 | 176,160,768 | 4,718,592 |
| G32 bytes across 12 visits per step | 271,319,040 | 264,241,152 | 7,077,888 |
| All FFN up bytes per step | 717,225,984 | 710,148,096 | 7,077,888 |

These are physical buffer extents and visit-weighted payloads. They
exclude cache reuse, overfetch and duplicate loads. Assuming an aligned
base and 128-byte lines, the six code waves touch 17.25 versus 12
lines per row when counted separately. Across contiguous rows the
unique footprint including metadata falls from 14.375 to 14 lines
per row. Neither calculation measures DRAM transactions.

**Decode.** On an M2 Max, run the 50-token code prompt with 160 greedy
decode transitions, one warmup and three measured repeats per process.
Use separate processes per variant, 2,800 ms rest, and three fresh GPU
load samples at most 10% before launch and each repeat. Rank only the
fastest wall repeat with at least 70% clock coverage, 70% GPU activity
and an unrounded active-residency frequency of at least 1,370 MHz.
There is no drafting. Profile the 12 G32 calls in a separate instrumented
run, taking their sum on the fastest eligible instrumented repeat.
The native Q4_K_M path follows its own greedy trajectory.

| Build | Eligible / total | Best tokens/s | MHz | G32 ms/step | Profile MHz |
| --- | ---: | ---: | ---: | ---: | ---: |
| Six Stripe | 6/15 | 85.454 | 1386.62 | 1.06356 | 1397.90 |
| Upfront expansion | 2/6 | 79.400 | 1383.80 | 1.51188 | 1398.00 |
| Direct offset prototype | 3/9 | 85.161 | 1395.36 | 1.11550 | 1396.34 |
| Direct offset rebuild | 2/6 | 84.285 | 1385.79 | 1.11926 | 1386.73 |
| Two descriptor planes | 0/12 | — | — | — | — |
| Native Q4_K_M | 1/12 | 83.312 | 1385.92 | — | — |

The two-plane probe placed the first four descriptor words for each
slot in a 128-byte array and the last two in a separate 64-byte array.
A dash means no eligible repeat or no G32 calls. Only the direct-offset
implementation is retained behind the opt-in flag. Its best prototype
repeat trailed Stripe by 0.34%. There is no demonstrated speedup or
reason to change the default.

A first decoder reconstructed all native IDs before entering the Six
loop. Applying the slot during lookup instead reduced the G32 sum
from 1.51188 to 1.11550 ms on the two prototype builds. The reference
still took just 1.06356 ms. The rebuilt direct-offset decoder measured
1.11926 ms. Its offline g14s compute section was identical to the
prototype (9,190 bytes), versus 9,592 for upfront expansion and
8,364 for Stripe. Both legacy Six and Fold compute sections matched
the parent byte for byte. Section length does not measure instruction
count or occupancy.

At the best Stripe wall time of 11.70227 ms, reaching 90 tokens/s
requires saving 0.59116 ms per token. If only the measured G32 time
changed, that would require a 55.58% reduction. At fixed cost per
byte, cutting the G32 footprint by 2.61% would save about 0.028 ms.
This sensitivity estimate combines separate runs and excludes changes
in caching or overlap. It is not a speed limit.

**Correctness.** An independent conversion from frozen Stripe bytes
matched the eight resident SHA-256 digests. On the code and story
prompts all 42,205,184 FP32 logits (two times 161 rows of 131,072)
and greedy IDs matched the frozen Six reference bit for bit per
candidate. Device tests cover all linear counts, raw IDs, descriptors,
per-lane contributions and final outputs. A one-bit shift of the slot
field in an isolated build failed the raw-ID test and two arithmetic
checks. With Six Mask enabled, a separate Direct session retained
different bytes in all eight buffers of identical size and reproduced
both full logit traces. Host tests also reject Fold and Slim conflicts,
overlap, read-only targets and invalid extents.

Both fixed 16-prompt panels reproduced the original Six score records.
Against BF16, Six retained 1,753 of 1,852 top choices (94.654%),
versus 1,756 (94.816%) for Q4_K_M. Mean KL was 0.02443609 versus
0.02504385. The paired 95% prompt bootstrap intervals were
[−0.597, +0.268] percentage points for top-1 and [−6.702%, +1.592%]
for relative KL. Both include zero. The packing preserved the measured
Six outputs. Higher accuracy than Q4_K_M remains unproven.

Use the bridge and model paths above. Omit `-Ddory2_six_mask` for
the Stripe control. Retest after changing the GPU, compiler, graph,
selection, model, prompts or clock policy.

```sh
s=scripts/dory2_reference
flags=(-Ddory2_first_sparse6 -Ddory2_plane_sparse6 -Ddory2_six_mask)
scripts/run_safe.sh "$(command -v crystal)" 120 5000 spec "${flags[@]}" \
  "$s"/g32_{six_mask,six_slim,six_fold,stripe,transition}_spec.cr
DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 300 11000 spec \
  --release "${flags[@]}" "$s/g32_split_metal_spec.cr" --link-flags "$LINK"
```

## Joint native GDP headers and sparse FFN down addressing

The starting point is `6ed53681` with two Dory passes, eight G32 Six
Stripe matrices and first-active Q6_K with four-way stripes. On an M2
Max the initial fastest eligible control took 11.7102 ms per token.
Reaching 90 t/s from there would require saving more than 0.599 ms.
The first instrumented control attributed 2.9288 ms to GDP input and
2.4305 ms to FFN down. Instrumentation affects execution, so the sum
only estimates the scale of the change needed.

### Address and load schedules

* `-Ddory2_plane_base_sparse6` requires `-Ddory2_plane_sparse6` with
  expanded words. Compute the stripe pointer once per SIMD group and
  lane. Add 512 words per selected window, then 128 words per group.
  All 98,304 word positions per tile match the packer. The original
  masks, exceptional-value path, accumulation slots, barrier and
  646,755,072 bytes of packed storage are unchanged.
* `-Ddory2_gdp_q4_header_bcast` targets native two-row 3,072-wide
  grouped Q4_K. Each octet needs the same four header words per row.
  The leader experiment reads one aligned vector in the first lane and
  broadcasts four words. The distributed experiment instead lets each
  of the eight lanes load one word across both rows, then reconstructs
  both headers with shuffles. Neither changes the mixed kernel's Q6_K V
  arithmetic, GEMV fallback, native codes, or weight representation.

The 17 all-Q4 and 17 mixed GDP input calls visit 343,808 Q4_K rows per
token. Both experiments reduce nominal per-lane header requests from
528,089,088 to 66,011,136 bytes. The 528,089,088 code bytes and the
988,913,664-byte total input projection payload including Q6_K are
unchanged. Repeated reads may already coalesce or hit in cache.
These numbers do not measure DRAM transfers.

Under offline g14s compilation with safe math, the sparse plain and
residual compute sections shrink from 1,480 and 1,550 bytes to 1,432
and 1,502. The Q4 and mixed GDP sections grow from 2,976 and 5,794
bytes to 3,766 and 6,582 for the leader and 4,102 and 6,920 for the
distributed reader. Both combined builds reproduce the component
hashes. Rebuilding with the new switches off preserves all eight
control compute sections, including mask, pack, FFN up and generic
GEMV. Offline code size does not establish throughput.

### Full-graph measurement

Each isolated process runs the same 50-token code prompt, one warmup
and three 160-step greedy generations without drafting. Each process launch
and timed repeat requires three fresh GPU utilization samples at or
below 10%.
The first three series used 2.8 s between repeats. A fourth series
used 12 s for Six, GDP leader, FFN window base and their combination
to test clock recovery. The preflight gate stayed the same.
The final confirmation returned to 2.8 s. Use the fastest wall time
with valid power telemetry, at least 70% sample coverage, at least
70% GPU activity and unrounded active-residency frequency at least
1,370 MHz. Choose the fastest eligible instrumented repeat separately
for the stage totals. Native Q4_K_M follows its own greedy trajectory.

| Schedule | Wall eligible | Best t/s | MHz | GPU ms/token | Profile eligible | GDP input ms | FFN down ms | Profile MHz |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Six Stripe | 6/15 | 85.396 | 1398.00 | 11.5781 | 3/3 | 2.9288 | 2.4305 | 1398.00 |
| GDP leader | 3/12 | 80.736 | 1398.00 | 12.1834 | 3/6 | 3.4346 | 2.4281 | 1398.00 |
| FFN window base | 4/12 | 84.811 | 1398.00 | 11.6024 | 4/9 | 2.9521 | 2.4301 | 1398.00 |
| Leader + window base | 3/15 | 81.288 | 1398.00 | 12.2055 | 3/6 | 3.4382 | 2.4189 | 1398.00 |
| GDP distributed | 3/6 | 82.182 | 1398.00 | 12.1035 | 3/6 | 3.3028 | 2.4321 | 1398.00 |
| Distributed + window base | 6/9 | 82.773 | 1398.00 | 12.0167 | 3/6 | 3.2943 | 2.4266 | 1398.00 |
| Native Q4_K_M | 3/6 | 87.560 | 1398.00 | 11.3335 | — | — | — | — |

The control profile has 34 GDP input dispatches (17 Q4, 17 mixed)
and 64 FFN down dispatches per step. The Q6_K addressing change
covers six plain and 20 residual projections. Their masks remain
separate. All experimental profiles matched this dispatch plan.
Native was timed separately without stage profiling.

In the combined builds at 1,398 MHz, GDP input took 0.5094 ms longer
with one reader and 0.3655 ms longer with distributed loads. FFN
down saved just 0.0116 and 0.0039 ms in the corresponding profiles.
Most of the distributed reader's regression came from the 17 uniform
Q4_K calls (1.28086 to 1.55903 ms). The 17 mixed calls increased
from 1.64793 to 1.73526 ms. Fewer per-lane header reads did not
improve GDP latency. These measurements cannot isolate the cost of
shuffles, register pressure or caching.

The last sequence ran leader plus window base, Six, then distributed
plus window base. All nine repeats qualified. Their respective best
rates were 81.288, 85.246 and 82.027 t/s at 1,398 MHz. Across all
series the best distributed combination was 3.07% slower than Six.

Keep the distributed reader and window base as opt-in experiments.
The leader is archived separately. Neither combined schedule shows
a full-graph speedup over Six or reaches 90 t/s. Do not enable these
switches by default. Test the 17 uniform calls first when evaluating
native vector loads without extra cross-lane exchanges.

### Equivalence and quality

Seven build configurations each passed 50 host examples, including the
exhaustive expanded-word check. Ten incompatible flag combinations
failed compilation with their expected diagnostics. Each of the six
Metal builds passed 14 tests covering adjacent Q4_K rows, all six GDP
projections, mixed and uniform weights, sparse Q6_K down with and
without residuals, exceptional scales and scratch guards. Selecting
the adjacent octet for the shuffle and a 96-word group stride instead
of 128 in the leader prototype failed three tests, at synthetic GDP
output 8, real GDP offset 9,224 and sparse down output 8.

The rebuilt Six control and each of the five experimental builds
matched 42,205,184 FP32 logits bit for bit and all greedy IDs against
frozen Six on code and story (161 rows per prompt).
The scored panels are separate. They reuse stored BF16 teachers and
Q4_K_M scores and do not select weights or tune a schedule.

Against BF16 on 32 prompts, both combined variants matched Six
on every prompt's metrics. They retained 1,753 of 1,852 top
choices (94.654%) versus 1,756 for Q4_K_M (94.816%). Mean KL was
0.02443609 versus 0.02504385, a 2.427% reduction. The paired 95%
prompt bootstrap intervals for the top-1 difference and relative KL
change are [−0.597, +0.268] percentage points and [−6.702%, +1.592%].
Both include zero. These results preserve measured Six behavior and
leave superiority over Q4_K_M unproven.

Use the bridge and model paths above. Drop either of the last two
flags for individual measurements and both for the original schedule.
Recheck after compiler, GPU, model, selection, graph, prompt or clock
policy changes.

```sh
s=scripts/dory2_reference
flags=(-Ddory2_first_sparse6 -Ddory2_plane_sparse6
       -Ddory2_gdp_q4_header_bcast -Ddory2_plane_base_sparse6)
scripts/run_safe.sh "$(command -v crystal)" 240 9000 spec "${flags[@]}" \
  spec/dory2_{sparse_layout,gdp_plane,q4_schedule,sparse_tile,gdp_tile,q4_wave,q4_zip,gdp_compact,gdp_slim}_spec.cr \
  "$s"/g32_{command_spans,stage_clock,stage_labels,six_fold,six_slim}_spec.cr
DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 300 10000 spec \
  --release "${flags[@]}" spec/dory2_quant_metal_spec.cr --link-flags "$LINK"
```

## Uniform Q4_K GDP input on M2 Max

The previous header shuffles increased time most on the 17 all-Q4_K
visits. Starting from `c762c198`, isolate those visits from the 17
mixed ones with Q6_K V. All three prototypes use the existing aligned
`uint4` header and two `uint2` code loads, with the same FP32 dot
expression, activation reuse and reduction order. The six projections
have 14,720 rows. Each row contains twelve 144-byte blocks. The 17
visits account for 432,414,720 logical bytes per generated token out
of 988,913,664 for GDP input. None of these changes repacks weights,
reduces that payload, adds SIMD shuffles or changes an encoder.

* **Direct ranges** selects a matrix with six tile boundaries and
  computes the local tile directly.
* **Tile base** shifts both pointers by the local four-row tile and
  passes group zero to the existing helper, retaining the SIMD index.
* **Pair base** shifts both pointers by the local two-row SIMD pair
  and passes zero for both group and SIMD index. All calls use the
  logical tile after any threadgroup or tile-order remapping.

A first attempt inside the shared dot helper changed the mixed
compute section's hash despite the same 5,794-byte length and a
compile-time guard. It was excluded before timing. Moving the
specialization into the caller kept that hash fixed. With safe math
and offline `applegpu_g14s` compilation, only the all-Q4_K entry
changed among eight checked compute sections. Its size went from
2,976 bytes to 3,130 for direct ranges, 3,006 for tile base and 2,934
for pair base. Disabling the new flag reproduced all eight control
sections. This check covers the offline compiler and these variants.
It does not establish the runtime instruction schedule.

### Isolated free generation

Each process ran the same 50-token prompt, one warmup and three
160-step greedy decodes without drafting, with a 2.8 s rest before
each measured repeat. Launch and repeat guards required three fresh
GPU usage samples at or below 10%. The clock filter uses unrounded
active residency at or above 1,370 MHz with valid telemetry, at least
70% coverage and at least 70% activity. Compare the fastest qualified
wall repeat for each build. The two GDP times come from the fastest
eligible instrumented repeat for that build, selected separately.
Each stage sums 17 calls per step. Q4_K_M follows its own greedy trace.

| Build | Eligible wall | Best tok/s | MHz | Eligible profiles | All-Q4_K ms | Mixed ms | Profile MHz |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Six control | 6/9 | 85.415 | 1372.75 | 5/6 | 1.277575 | 1.633431 | 1398.00 |
| Direct ranges | 6/6 | 85.430 | 1398.00 | 2/3 | 1.320996 | 1.685188 | 1397.90 |
| Tile base | 3/12 | 84.871 | 1398.00 | 3/6 | 1.285356 | 1.639372 | 1398.00 |
| Pair base | 5/15 | 85.571 | 1383.58 | 5/9 | 1.278265 | 1.629955 | 1398.00 |
| Native Q4_K_M | 2/6 | 88.704 | 1396.59 | — | — | — | — |

Pair base gained 0.182% at the wall peak. It spent 11.61279 ms
per step on the GPU, while another Six run at 1,398 MHz spent
11.59701 ms and delivered 85.408 tok/s. At matched profile clocks
the all-Q4_K stage took 0.054% longer. Even the unchanged mixed
stage varied by 0.213% in the other direction. The data do not
establish a kernel speedup. Keep the pair-base experiment opt-in
with `-Ddory2_gdp_q4_uniform`. The other two variants remain
measurement controls outside the runtime.

From Six at 11.707484 ms per token, reaching 90 tok/s requires
saving 0.596372 ms. If only these 17 calls change and the profile
transfers to normal decoding, their time must fall by 46.68% to
0.681203 ms. The equivalent payload rate would rise from 338.47
to 634.78 GB/s. These rates count logical weight bytes and do not
measure DRAM traffic. The same Six profile placed 17 mixed GDP
visits at 1.633431 ms and 20 sparse Q6_K FFN down residual calls
at 1.603870 ms. They offer a larger combined budget to investigate.

### Equivalence and reproduction

The default and pair-base host builds passed 50 examples each.
Seven incompatible configurations were rejected at compile time.
All four Metal builds passed 14 examples each. The synthetic adjacent
rows and the real all-Q4_K GDP matrix both failed at the first data
element after the eight-float guard when an isolated test shader
swapped neighboring row pairs. The layout check also enumerated every
output row for 32, 64 and 128 threads, with and without tile
transposition. Timings here use 64 threads without transposition.

The rebuilt control and all three candidates matched the frozen Six
reference bit for bit on 42,205,184 FP32 logits per build, including
every greedy ID, across code and story (161 rows each). The eight
resident Six matrices matched their recorded digests. Sparse Q6_K
storage stayed at 646,755,072 bytes.

All three candidates matched the recorded Six scores on each of
two 16-prompt panels. The BF16 teachers and native Q4_K_M scores
were reused. Top-1 agreement with BF16 was 1,753/1,852 (94.654%)
for Six and 1,756/1,852 (94.816%) for Q4_K_M. Mean KL was
0.02443609 and 0.02504385 respectively. The paired prompt bootstrap
95% intervals include zero for both the top-1 difference (−0.162
percentage points, [−0.597, +0.268]) and the relative KL change
(−2.427%, [−6.702%, +1.592%]). This preserves measured Six behavior
without establishing higher quality than Q4_K_M.

Use the bridge and model paths above. Omit `-Ddory2_gdp_q4_uniform`
to restore the control. Recheck the compiler output, parity, panel
scores and timings after changing the toolchain, GPU, graph, weights,
prompt selection or clock policy.

```sh
s=scripts/dory2_reference
flags=(-Ddory2_first_sparse6 -Ddory2_plane_sparse6
       -Ddory2_gdp_q4_uniform)
scripts/run_safe.sh "$(command -v crystal)" 240 9000 spec "${flags[@]}" \
  spec/dory2_{sparse_layout,gdp_plane,q4_schedule,sparse_tile,gdp_tile,q4_wave,q4_zip,gdp_compact,gdp_slim}_spec.cr \
  "$s"/g32_{command_spans,stage_clock,stage_labels,six_fold,six_slim}_spec.cr
DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 300 10000 spec \
  --release "${flags[@]}" spec/dory2_quant_metal_spec.cr --link-flags "$LINK"
```

## Mixed Q6_K GDP input and sparse residual FFN down on M2 Max

Starting from `06b1702b`, target the 17 mixed GDP input visits and
20 sparse Q6_K residual visits per generated token. Four physical V
matrices and nine residual matrices run on both passes. Keep the same
eight G32 Six Stripe views, two complete passes, first-active expanded
Q6_K stripes and 64-thread GDP dispatch. Both switches default to off.

* `-Ddory2_gdp_mixed_fast` stages the code words, four signed scales
  and half multiplier for three native Q6_K V rows before the shared
  unpack and FP32 dot. It keeps two-byte alignment on odd 210-byte
  blocks and rejects the slim and plane V layouts. There is one owner
  for each of the 9,216 outputs and one product per input coordinate.
  V visits 394,813,440 bytes per step. Counting each lane's requests
  before coalescing gives 541,458,432 bytes. Both counts are unchanged.
  Neither is a hardware DRAM counter. More live values may offset
  any latency hidden by earlier loads.
* `-Ddory2_residual_fast6` pads only the residual transpose to 33
  floats per column. It adds 128 bytes of threadgroup storage while
  retaining 32 SIMD groups, one barrier, the same reduction lanes
  and the same residual gate. It requires `-Ddory2_first_sparse6`
  and `-Ddory2_plane_sparse6` with expanded four-way stripes. The
  six ungated Q6_K visits retain a pitch of 32.

A template parameter for the pitch changed the ungated kernel's
offline hash even though its length stayed constant. Passing the
pitch as a literal to the inline helper isolated the change. With
safe math on offline `applegpu_g14s`, the mixed section went from
5,794 to 5,786 bytes and the residual section from 1,550 to 1,534.
The other six checked sections matched the parent. Both changed
sections matched their individual variants in the combined build.
Disabling both switches on the final source reproduced all eight
parent hashes. These checks establish offline code scope only.

### Free generation and separate command profiles

Each process used a fixed 50-token prompt, one warmup and three
160-step greedy decodes without drafting. Every measured repeat
had a 2.8 s rest. Launch and repeat guards required three fresh
GPU utilization samples at or below 10%. Use the best eligible
repeat with unrounded active frequency at least 1,370 MHz, valid
telemetry, at least 70% clock coverage and at least 70% activity.
Select the fastest eligible instrumented run separately. Its two
columns below sum all visits to the corresponding kernel per token.
Native Q4_K_M follows its own greedy history.

| Build | Wall eligible | Best tok/s | MHz | Profile eligible | Mixed ms | Residual ms | Profile MHz |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Six | 6/9 | 85.126 | 1398.00 | 3/9 | 1.637314 | 1.604671 | 1398.00 |
| GDP staged | 3/12 | 84.653 | 1398.00 | 3/6 | 1.632417 | 1.601844 | 1398.00 |
| FFN pitch 33 | 8/9 | 85.117 | 1398.00 | 3/9 | 1.628331 | 1.602172 | 1398.00 |
| Both | 5/15 | 85.018 | 1398.00 | 3/6 | 1.631262 | 1.602368 | 1398.00 |
| Native Q4_K_M | 4/9 | 88.056 | 1398.00 | — | — | — | — |

The counts cover complete attempts. One additional staged GDP
process failed the host's dual-clock check before recording its
second measured repeat. Exclude that entire process. A profile at
1,369.69 MHz also missed the cutoff.

The two target kernels together took 3.241984 ms in the control and
3.233631 ms with both changes. That 8.35 µs difference is no larger
than the 8.37 µs shift in the unchanged Q4_K GDP kernel. In the
FFN-only build, the unchanged mixed GDP kernel was faster than
in either build that actually staged V. Likewise, residual FFN was
slightly faster with GDP alone than with padding alone. Only three
of four repeated mixed matrices and five of nine repeated residual
matrices were faster on both visits in the combined build. These
profiles do not isolate a speedup attributable to either change.

On the fastest wall runs at 1,398 MHz, combined GPU commands occupied
11.60261 ms per step versus 11.63516 ms for Six. Time before the
first command rose from 17.741 to 25.348 ms per 160 steps, more
than the 5.21 ms saved inside commands. Keep that time in the
throughput comparison. Neither switch is enabled by default.

Six took 11.747342 ms per step. Reaching 90 tok/s would require
saving 0.636231 ms per step. If all other work stayed fixed, that
would be about 19.6% of the two kernels' combined instrumented
time. This is a sizing estimate because instrumentation changes
the graph. The current schedule and scratch changes leave the
weight bytes and product counts intact.

### Correctness and replay

The plain and combined host suites passed 51 examples each and ten
incompatible builds were rejected. Each of the four main builds and
a combined build with signed sparse words and fast Q6_K unpack passed
14 device examples. Rotating each three-row V output and swapping
adjacent transpose columns in an isolated negative control caused
the expected mismatches in GDP block 0 and gated FFN block 15.

Each of the four main builds matched all 42,205,184 FP32 logits and
the greedy IDs from frozen Six traces on code and prose. All eight
resident G32 weight hashes matched. These are parity checks against
Six, separate from comparison with BF16.

On two BF16 teacher panels of 16 prompts each, all three candidates
reproduced the saved Six scores for all 1,852 positions. The native
and Six baseline scores and BF16 rows were reused. Six had lower KL
on 18 of 32 prompts. Mean KL was 0.02443609 for Six and 0.02504385
for native Q4_K_M, a relative difference of −2.427% (paired prompt
bootstrap 95% interval [−6.702%, +1.592%]). Top-1 agreement with
BF16 was 1,753/1,852 versus 1,756/1,852, a difference of −0.162
percentage points [−0.597, +0.268]. Neither interval excludes zero.
These data support parity with Six on this sample. They do not
establish higher quality than Q4_K_M.

Reuse the bridge, model paths and two test commands from the previous
section with the following flags. Remove the two flags on the second
line for the control. Recheck after any change to the toolchain, GPU,
graph, model, prompt set or frequency policy.

```sh
flags=(-Ddory2_first_sparse6 -Ddory2_plane_sparse6
       -Ddory2_gdp_mixed_fast -Ddory2_residual_fast6)
```

## Sharing Q6_K metadata and aligning sparse FFN reads on M2 Max

The two opt-in readers preserve the quantized codes, signed scales,
half multipliers and FP32 reduction order. The generator runs both
Dory passes and uses no draft tokens.

* SIMD Slim reads a pair of adjacent Q6_K V blocks in each of three
  GDP output rows. Fifteen lanes each read one aligned halfword of
  scales. One lane broadcasts the two omitted indices and two lanes
  supply the half multipliers. Four converged shuffles recover scales,
  including the omitted -128 entries. A matrix without the required
  -128 in every block retains the native path.
* Planar4 stores four neighboring 32-row output tiles in one slab.
  Each SIMD group reads 32 low halfwords, 32 high bytes and 32
  signed scales directly. The four tiles share the activation mask
  when all multipliers are finite. Each tile retains its own required
  windows for nonfinite multipliers. The first-active traversal and
  residual reduction stay intact.

### What actually shrinks

For one V block pair the native implementation requests 192 metadata
bytes across lanes. Earlier Slim requests 216. SIMD Slim requests 35
(30 scales, four multiplier bytes, one index byte). Including the
unchanged codes, the totals over the 17 mixed visits are
541,458,432, 564,019,200 and 393,873,408 bytes per token. The
distinct V payload falls only from 394,813,440 to 393,873,408 bytes.
These are source loads before compiler optimizations or coalescing.
All 256 possible omission-index pairs were checked.

The 17 sparse FFN caches shrink from 646,755,072 to 526,430,976
bytes, including required masks. The 13 packed GDP V buffers add
301,197,312 bytes while the original mapping remains available.
Combined, these allocations **increase by 180,873,216 bytes**
relative to Six. The GGUF is unchanged.

The first Packet trial placed four 96-byte code packets from one
tile in a row. Each additional 32-byte scale vector served four
groups. On the actual Six masks the smaller format lost its
advantage when counting aligned 64-byte and 128-byte regions.
Packet4 and Planar4 use the fact that neighboring output tiles see
the same activation mask. They place the four 96-byte code packets
for a group side by side. Their four scale vectors are adjacent in a
separate plane. Each slab of 128 output rows covers three whole
128-byte regions of codes and one of scales per active group. Four
groups can reuse those scales.

| Sparse down layout | 32 B | 64 B | 128 B |
| --- | ---: | ---: | ---: |
| Six expanded | 363.383 | 363.383 | 363.398 |
| Prior Compact | 321.162 | 378.936 | 483.302 |
| Initial Packet | 321.162 | 378.958 | 483.009 |
| Packet4 and Planar4 | 321.162 | 321.162 | 321.177 |

Values are decimal MB per generated token. For each visit, take the
union of the aligned regions touched by code, scale and multiplier
loads across all 96 tiles. Sum over the visits, then divide by 160.
This counts neither the mask buffers nor cache hits across visits.
The sum of per-lane sparse requests stays 449.279 MB per token. The
Metal counter inventory exposed only timestamps on this device. The
trace contains 4,160 visits and 4,631,913 active groups per tile.
All multipliers were finite. These counts depend on the prompt,
weights and greedy trajectory.

The combined distinct address footprint for these two subsets falls
by 43.161 MB per token, 42.221 MB from FFN and 0.940 MB from V. The
result depends on the scope of reuse. Counting the same aligned
region again for each threadgroup that accesses it raises the
Planar4 estimate to 456.806 MB at 64 bytes and 728.110 MB at 128
bytes. Under linear interpolation, breaking even with the expanded
layout requires 68.87% and 89.62% of the possible reuse
respectively. Neither model measures DRAM transfers, cache hit rate
or line size.

### Separate full-graph runs

Across 37 separate processes, each series included one warmup and
three 160-step greedy repeats. A GPU
lock serialized launches, with three utilization samples no higher
than 10% before each run. Select the fastest valid repeat at an
active-residency-weighted frequency of at least 1,370 MHz, with at
least 70% sample coverage and 70% GPU activity. No CPU idle gate
applied. The table counts eligible repeats over recorded repeats.
The last columns come from separately selected, instrumented runs.
They sum the 17 mixed GDP calls and the 20 residual FFN calls per
step. Another six ordinary Q6_K FFN calls also use the sparse
reader. The native Q4_K_M comparison has its own token history.

| Build | Wall eligible | Best tok/s | MHz | Profile eligible | Mixed ms | Residual ms | Profile MHz |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Six | 3/12 | 84.940 | 1394.40 | 2/3 | 1.642438 | 1.607488 | 1397.91 |
| SIMD Slim | 4/6 | 74.807 | 1392.81 | 3/3 | 3.056033 | 1.599835 | 1398.00 |
| FFN Packet | 2/3 | 70.377 | 1393.45 | 3/3 | 1.632266 | 4.364320 | 1398.00 |
| Prior Slim + Compact | 1/3 | 77.526 | 1394.18 | 2/3 | 1.808331 | 1.819364 | 1393.05 |
| SIMD Slim + Packet | 2/6 | 63.289 | 1382.09 | 2/3 | 3.075656 | 4.355875 | 1398.00 |
| FFN Packet4 | 2/3 | 70.015 | 1398.00 | 2/3 | 1.671964 | 4.482448 | 1393.56 |
| SIMD Slim + Packet4 | 2/3 | 63.368 | 1398.00 | 3/3 | 3.073193 | 4.465238 | 1398.00 |
| Prior FFN Compact | 2/15 | 83.064 | 1385.05 | 3/6 | 1.643870 | 1.830674 | 1384.57 |
| FFN Planar4 | 2/9 | 83.134 | 1379.90 | 3/3 | 1.656864 | 1.789823 | 1387.69 |
| SIMD Slim + Planar4 | 3/9 | 73.687 | 1380.53 | 3/9 | 3.110327 | 1.801150 | 1384.41 |
| Native Q4_K_M | 2/3 | 87.796 | 1397.79 | — | — | — | — |

Planar4 recovered most of the loss from the shuffle readers. Keeping
the four-tile arrangement and splitting low and high codes cut the
compiled g14s residual section from 3,714 to 1,904 bytes. Six uses
1,550 bytes. In the best separate profiles, Planar4 took 2.23% less
residual time than the prior Compact reader but 11.34% more than
Six. All 20 residual visits were slower than Six, including both
visits to each of the nine shared matrices.

Planar4 and prior Compact were nearly tied in the full graph. Their
peak wall rates differed by 0.070 tok/s (0.08%) at different clocks.
That difference does not establish an end-to-end gain.

SIMD Slim reduced the sum of requested metadata bytes but grew the
mixed section from 5,794 to 9,018 bytes. All 17 mixed visits slowed
down. Together they cost 86.07% more time than Six in the GDP-only
build. Compiled section sizes do not establish dynamic instruction
counts. The Q4_K reader, native V fallback, FFN up and mask sections
matched the parent byte for byte.

Six needs another 0.662 ms per token to reach 90 tok/s. Suppose each
sparse visit became faster in proportion to its drop in distinct
bytes, with all inter-tile reuse realized and no cost for unpacking
changes. Give V the entire time of the mixed kernel as well. Using
the per-visit Six profile, this would save only 0.208 ms per token,
about 31% of the gap. This is a sensitivity estimate. It is neither
a timing measurement nor an upper bound.

Keep both switches off by default. These readers preserve the
numeric results on the test set, but neither beats the expanded Six
control.

### Correctness and reproduction

Seven host configurations passed 52 examples each. The host oracle
covers all bytes of four deliberately different tiles in signed and
unsigned forms, including nonfinite multiplier bit patterns,
exception masks and canaries. Twelve incompatible flag combinations
failed the intended build guards. The default build, ten Six builds
and three signed/fast compatibility builds each passed 14 Metal
examples. Negative tests changed only the readers. A wrong GDP scale
halfword and a corrupted FFN word triggered the expected errors in
the first trial. In the final build, a wrong scale halfword and a
read from the next subtile triggered independent mismatches in
blocks 0 and 1.

Each Six build matched the greedy IDs and all 42,205,184 FP32 logits
on two saved Six traces (code and prose). All eight selected G32
buffers matched their reference digests. Four independent mask
captures on the code prompt matched across both passes and all 160
steps. Their full logits matched as well.

On two BF16 teacher panels with 16 prompts each, the seven new
variants exactly reproduced the saved Six score records. BF16 rows
and the Six and native scores were reused. Across 1,852 positions
Six had mean KL 0.02443609 against 0.02504385 for Q4_K_M, lower on
18 of 32 prompts. The relative KL change was −2.427% (paired prompt
bootstrap 95% interval [−6.702%, +1.592%]). Top-1 agreement with
BF16 was 1,753/1,852 against 1,756/1,852, a change of −0.162
percentage points [−0.597, +0.268]. Neither interval excludes zero.
This preserves measured Six behavior. Superiority over Q4_K_M
remains unproven.

Use the bridge and model paths above. The first two flags select the
Six control layout. Add the GDP pair, the FFN pair or both. The
packet flag now selects Planar4. Earlier shuffle readers are only in
the experiment snapshots. Recheck shader sections, both passes,
teacher scores and timings after changing the compiler, hardware,
model, decoding graph, prompts or clock gate.

```sh
s=scripts/dory2_reference
flags=(-Ddory2_first_sparse6 -Ddory2_plane_sparse6
       -Ddory2_gdp_slim -Ddory2_gdp_slim_simd
       -Ddory2_compact_sparse6 -Ddory2_packet_sparse6)
scripts/run_safe.sh "$(command -v crystal)" 240 9000 spec "${flags[@]}" \
  spec/dory2_{sparse_layout,gdp_plane,q4_schedule,sparse_tile,gdp_tile,q4_wave,q4_zip,gdp_compact,gdp_slim}_spec.cr \
  "$s"/g32_{command_spans,stage_clock,stage_labels,six_fold,six_slim}_spec.cr
DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 300 10000 spec \
  --release "${flags[@]}" spec/dory2_quant_metal_spec.cr --link-flags "$LINK"
```

## Packed dot products across Dory decode

This experiment changes the arithmetic that consumes packed weights on
both passes. It keeps the resident bytes, scale and minimum corrections,
Gaussian levels, activation precision, row schedules and sparse masks.
Three switches allow separate measurements and a combined build.

* `-Ddory2_packed_q4` masks two words into low and high nibbles.
  Four FP32 streams keep their original order. The odd streams recover
  their factor of 256 once per sum. This power-of-two rescaling assumes
  normal-range intermediate values. Sparse Q4_K uses two ordered masked
  halfwords. No activation is quantized.
* `-Ddory2_packed_q6` centers four six-bit codes with one packed add
  and XOR. Each byte stays in [96, 159] before the sign flip, so no
  carry can enter its neighbor. Mixed GDP and the ordinary and head
  projections use this path. Expanded sparse FFN down inserts four
  codes into half mantissas at 1,024 and subtracts 1,056 exactly.
  Products and accumulation remain FP32. The flag requires first-active
  four-way unsigned planes. Distinct Metal function names keep the
  strict Q6_K oracle out of the decode pipeline cache entries.
* `-Ddory2_packed_g32` converts the linear nibbles directly into vectors
  in Six FFN up, including the linear portion of the final mixed wave.
  It preserves the grouping of FP32 dot products and leaves Gaussian
  groups and the 1,840-byte row unchanged. This flag applies only to
  the reference Six implementation.

The combined build changes 12 compute pipelines covering 297 dispatches
per greedy step in this graph. FFN up accounts for 21 Q4_K and 12 Six
calls. Other calls include the 34 GDP inputs, 72 ordinary Q4_K
projections, 124 adapter projections, 31 sparse down projections and
three Q6_K projections including the head. There is no draft.

The captured offline g14s compute sections match the parent revision
`e1ef362e` byte for byte in all 16 audited pipelines with the new
switches off. The four pack and mask pipelines also match in the
combined build. Some pipelines grew while others shrank. Sizes
below describe the compiler output in bytes. They do not predict the
direction of a latency change.

| Pipeline | Six control | All three |
| --- | ---: | ---: |
| Q4_K FFN up | 5,624 | 5,658 |
| G32 Six FFN up | 8,364 | 8,252 |
| Pure Q4_K GDP input | 2,976 | 2,990 |
| Mixed Q6_K GDP input | 5,794 | 5,448 |
| Q6_K sparse residual | 1,550 | 1,548 |
| Q6_K ordinary projection | 1,402 | 1,146 |
| Q6_K head | 1,456 | 1,204 |

### Device measurements

On M2 Max each process ran a warmup and three separate 160-step greedy
repeats on the same 50-token code prompt. A launch and each repeat
required three GPU idle readings at or below 10%. Only the fastest
eligible repeat per build counts. The raw active-time-weighted clock
had to reach 1,370 MHz with at least 70% telemetry coverage and 70%
GPU activity. Wall time includes command submission and gaps. Native
Q4_K_M generated its own token sequence. Stage profiles were separate
processes with Metal timestamps and their own qualifying repeats.

| Build | Best tok/s | GPU MHz | GPU active | Best profile MHz | FFN up ms | FFN down ms | GDP input ms | 297 calls ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Six control | 85.162 | 1393.60 | 100.0% | 1397.64 | 2.4227 | 2.4281 | 2.8929 | 10.7119 |
| Packed Q4_K | 82.093 | 1396.44 | 100.0% | 1398.00 | 2.5570 | 2.4432 | 3.0816 | 11.2826 |
| Packed Q6_K | 85.831 | 1391.50 | 100.0% | 1398.00 | 2.4280 | 2.3948 | 2.9035 | 10.6819 |
| Packed G32 | 84.869 | 1377.48 | 100.0% | 1389.33 | 2.5231 | 2.4318 | 2.9219 | 10.8731 |
| All three | 82.158 | 1387.21 | 100.0% | 1398.00 | 2.6252 | 2.3985 | 3.0677 | 11.2622 |
| Native Q4_K_M | 87.610 | 1378.83 | 100.0% | — | — | — | — | — |

Packed Q6_K led Six by 0.79% when comparing best wall repeats. In the
forward series the best rates were 85.831 versus 84.901 tok/s at
1,391.50 and 1,391.37 MHz. Reversing the launch order narrowed the
gap to 85.229 versus 85.162 tok/s at 1,380.33 and 1,393.60 MHz.
Five of nine Q6_K repeats and two of nine Six repeats qualified.
These maxima support a small lead on this run. They do not establish
a stable improvement across workloads.

The Q6_K profile reduced sparse down and residual time together from
1.8176 to 1.7855 ms per token. The head moved from 0.8967 to 0.8950 ms
despite the smaller compute section. The combined build lost time on
FFN up and GDP input. Keep all three switches opt-in.

The best Q6_K wall repeat took 11.6508 ms per token. Metal command
intervals covered 99.385% of the wall time, with 0.093 ms of gaps
across all 160 steps. These intervals measure queue coverage. SIMD occupancy remains unknown.
Reaching 90 tok/s requires saving another 0.5397 ms per token. Even
removing every uncovered interval from that repeat would fall short.

### Arithmetic and output checks

The three host configurations passed 59 examples each. Five device
builds passed 14 quantization examples each. Both G32 builds passed
the three-example suite including a direct, finite, bitwise comparison
with the original Six decoder on 4,096 inputs. Eighteen incompatible
flag combinations failed the intended build guards. Corrupting the
low byte of the Q6_K centering constant in a separate build caused
a full-logit mismatch on the first code row.

The four candidates, control and parent each matched the greedy IDs
and 42,205,184 FP32 logits against frozen Six on code and prose.
All eight resident G32 weight digests matched.

Each candidate also reproduced the per-prompt Six scores on both
frozen BF16 panels. These 32 prompts cover 1,852 scored positions.
Six had lower mean KL than Q4_K_M (0.02443609 versus 0.02504385)
and won 18 of 32 prompts on KL. The relative change was −2.427%
with a 95% paired prompt bootstrap interval of [−6.702%, +1.592%].
Top-1 agreement with BF16 was 1,753 versus 1,756 positions, a
difference of −0.162 percentage points [−0.597, +0.268]. Both
intervals include zero. The packed paths preserved the tested Six
outputs. Superiority over Q4_K_M remains unproven.

Use the bridge and model paths above. Drop the last three flags to
restore the Six control. Add back one switch at a time to isolate it.
Check the raw outputs, teacher scores and clocks again after any change
to the model, GPU, compiler, graph, prompt, or decoding policy.

```sh
s=scripts/dory2_reference
flags=(-Ddory2_first_sparse6 -Ddory2_plane_sparse6
       -Ddory2_packed_q4 -Ddory2_packed_q6 -Ddory2_packed_g32)
scripts/run_safe.sh "$(command -v crystal)" 240 9000 spec "${flags[@]}" \
  --link-flags "$LINK" spec/dory2_packed_{q4,q6}_spec.cr \
  spec/dory2_{sparse_layout,gdp_plane,q4_schedule,sparse_tile,gdp_tile,q4_wave,q4_zip,gdp_compact,gdp_slim}_spec.cr \
  "$s"/g32_{command_spans,stage_clock,stage_labels,six_fold,six_slim}_spec.cr
for test in spec/dory2_quant_metal_spec.cr "$s"/g32_packed_dot_spec.cr
do
  DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 300 10000 spec \
    --release "${flags[@]}" "$test" --link-flags "$LINK"
done
```

## Short Q4_K rows and Six Lag for FFN up and GDP input

The experiment asks whether a smaller exact row speeds up greedy
decode on M2 Max. It keeps the eight previously selected G32 matrices,
the Q6_K V projections and the packed Q6_K dot from the preceding
experiment. All three layouts are opt-in. None changes the GGUF.

### What fits in a shorter row

The 15 remaining Q4_K FFN up matrices and 125 Q4_K GDP input
matrices have 403,072 unique rows. Across 4,836,864 blocks the native
six-bit scale and minimum vectors each contain a 63, except for
12 blocks where both vectors are zero. No block could fit any of the
nine contiguous eight-code windows with 20 exceptions or fewer.
The scan found no duplicate 128-byte code blocks within a tensor.
This rules out the tested sparse exception scheme on these tensors.

* `-Ddory2_short_up` and `-Ddory2_short_gdp` independently select
  1,712-byte rows instead of 1,728. The 1,536 code bytes are unchanged.
  Each eight-value descriptor omits its first 63 and stores the position
  and seven six-bit values. Index 7 with first retained value 63 signals
  an all-zero vector. Twenty-four such records take 135 bytes.
  Two four-bit base exponents plus 24 records with a three-bit delta and
  ten-bit mantissa take 40 bytes. One byte pads the row. The packer
  rejects unsupported metadata before writing. Each Metal lane extracts
  only the pairs it needs, preserving the FP32 dot order.
* `-Ddory2_six_lag` replaces a 1,840-byte Stripe row with 1,784 bytes.
  In 94,790 of 98,304 rows, the first 80 groups in stream order
  are linear. Their original index minus their stream position fits
  in a nibble except for lag 16. With exactly 80 linear groups, a stored zero denotes 16
  precisely when the stream position plus 16 exceeds the last Gaussian
  index. Comparing the unadjusted position would misdecode 12,176
  groups. The last 16 IDs use direct high bits. Other rows use five
  cumulative rank cuts. The control record occupies eight bytes.

| Decode scope | Unique bytes, control | Unique bytes, joint | Bytes per token, control | Bytes per token, joint |
| --- | ---: | ---: | ---: | ---: |
| FFN up including G32 | 499,384,320 | 490,930,176 | 717,225,984 | 704,839,680 |
| GDP input including Q6_K | 679,919,616 | 676,419,584 | 988,913,664 | 983,412,736 |
| Combined | 1,179,303,936 | 1,167,349,760 | 1,706,139,648 | 1,688,252,416 |

The two passes together visit 21 native Q4_K and 12 G32 FFN up
matrices and 343,808 Q4_K GDP rows per token. Counting those visits saves
4,128,768, 8,257,536 and 5,500,928 bytes respectively. The combined
17,887,232 bytes are 1.048% of these two stages' weight payload.
The unique active views shrink by 11,954,176 bytes. Both original
GGUF mappings and compact decode views remain available for their
respective paths. The lazy Q4_K cache alone adds 690,059,264 bytes of
Metal buffers. These counts do not measure device-wide DRAM reads,
cache hits or process memory savings.

### Isolated decode and command timings

Each M2 Max run used both passes and 160 greedy decode steps without
drafting, followed the same warm-up protocol and recorded three repeats.
Three consecutive GPU utilization samples at or below 10% were required
before the process and before each repeat. There was no CPU load gate.
The table selects the fastest eligible repeat over the series for each
build. Two clock calculations had to agree on unrounded active-time
weighted frequency ≥1370 MHz, with coverage and GPU activity both ≥70%.
Separate instrumented processes measured 297 matrix dispatches per step.
The profile columns come from the fastest eligible profile and do not
sum to wall time. GPU active time does not measure SIMD utilization.

| Build | Best tok/s | GPU MHz | GPU active | Best profile MHz | FFN up ms | FFN down ms | GDP input ms | 297 calls ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Six + packed Q6 | 83.879 | 1395.35 | 100.0% | 1395.99 | 2.5358 | 2.4595 | 3.0411 | 11.0960 |
| Short FFN up | 79.910 | 1374.23 | 100.0% | 1398.00 | 3.0296 | 2.4585 | 3.0524 | 11.6039 |
| Short GDP input | 78.663 | 1379.52 | 100.0% | 1398.00 | 2.5257 | 2.4552 | 3.6664 | 11.6928 |
| Six Lag | 82.511 | 1398.00 | 100.0% | 1375.33 | 2.8511 | 2.4727 | 3.0504 | 11.4388 |
| All three | 72.967 | 1398.00 | 100.0% | 1398.00 | 3.3933 | 2.4487 | 3.6911 | 12.5876 |
| Native Q4_K_M | 85.696 | 1398.00 | 100.0% | — | — | — | — | — |

The previous Six binary peaked at 85.568 tok/s at 1398.00 MHz.
It and the rebuilt control have identical offline g14s compute code
for the measured kernels. A final consecutive series gave 83.557 at
1397.68 MHz for the previous binary, 83.879 at 1395.35 MHz for the
rebuild and 82.511 at 1398.00 MHz for Lag. The different control
peaks limit conclusions about small differences. No new candidate
beat either control peak. Native Q4_K_M used its own greedy history.

The joint layout lost 13.01% throughput against the rebuilt control.
That control needs to remove about 0.811 ms per step (6.80% of
11.922 ms) to exceed 90 tok/s. The union of its command intervals
already accounts for 11.732 ms per step. Even removing all time
outside those intervals would leave the graph over budget.

In the isolated command profiles, short Q4_K FFN up increased from
1.442 to 1.937 ms per step across 21 calls. The 17 pure GDP calls went
from 1.333 to 1.780 ms and the 17 mixed calls from 1.708 to 1.886 ms
with short GDP. In the joint profile at 1398 MHz the 12 Six calls
took 1.386 ms, versus 1.094 ms in the control. The offline g14s code
section grew from 5,624 to 6,922 bytes for Q4_K FFN up, 2,976 to
4,286 for pure GDP, 5,436 to 6,744 for mixed GDP and 8,364 to
10,534 for Six. Static sizes and timings are consistent with costly
extraction. They do not establish instruction counts or DRAM saturation.
The results reject these layouts as a default speed optimization. A
future format needs a cheaper way to extract descriptors or a larger
reduction in the code bytes themselves.

### Correctness and limits

Plain, control and joint builds each passed 67 CPU examples. Five builds
each passed 14 Metal examples. The joint GDP V overlay test also passed.
The compile guards rejected 21 incompatible option sets. Independent
NumPy encoders matched all 140 compact Q4_K and eight Lag buffers.
A Metal field check covered 4,836,864 Q4_K blocks including all 24 zero
vectors and 9,437,184 G32 groups. Each candidate matched the frozen
Six greedy IDs and all 42,205,184 FP32 logits bit for bit on code and
prose. As a negative control, the checker replaced the 148 native views
with zeroed buffers after row one, without modifying the GGUF. The
control diverged at row two. The joint run still matched both sequences.

All four candidates matched the per-prompt Six score records against
BF16 on the two earlier panels. On 16 additional prompts frozen before
scoring, the joint run matched Six and agreed with BF16 on 917 of 966
top-1 choices, versus 914 for native Q4_K_M. Mean KL was 0.02762800
versus 0.02771415. Across all 48 prompts, both methods agreed with BF16
on 2,670 of 2,818 choices. Six and joint had lower KL on 27 prompts,
with aggregate KL 0.02553027 versus 0.02595922. The relative change
was −1.652%, with a 95% paired prompt bootstrap interval of
[−4.675%, +1.092%]. The advantage over Q4_K_M remains uncertain.

Use the same bridge and GGUF paths as above. Drop the last three flags
for the rebuilt control. Add back one at a time for isolated runs.
The overlay test requires the six-layer trial directory in
`DORY2_GDP_V_DIR`. Repeat the storage, parity, quality and timing
checks after a change of weights, graph, hardware, compiler, prompt
or decode policy.

```sh
s=scripts/dory2_reference
flags=(-Ddory2_first_sparse6 -Ddory2_plane_sparse6 -Ddory2_packed_q6
       -Ddory2_short_up -Ddory2_short_gdp -Ddory2_six_lag)
scripts/run_safe.sh "$(command -v crystal)" 240 9000 spec "${flags[@]}" \
  --link-flags "$LINK" spec/dory2_packed_*_spec.cr \
  spec/dory2_{sparse_layout,gdp_plane,q4_schedule,sparse_tile,gdp_tile,q4_wave,q4_zip,gdp_compact,gdp_slim,q4_short}_spec.cr \
  "$s"/g32_{command_spans,stage_clock,stage_labels,six_fold,six_slim,six_lag}_spec.cr
for test in spec/dory2_quant_metal_spec.cr "$s"/gdp_v_trial_metal_spec.cr
do
  DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 300 10000 spec \
    --release "${flags[@]}" "$test" --link-flags "$LINK"
done
```

## Direct weight addressing for Q4_K and G32 Six

This experiment changes how a SIMD lane finds the weights for a width-3072
projection. It keeps the quantized values, activation order, two Dory passes,
sparse down schedule, Q6_K V matrices and eight G32 selections of the Six
control. The GGUF stays intact. The variants run only when requested at build
time. The Q4_K decode cache is populated lazily, kept separate from the original
views for prefill and released with the other weight windows.

### Row layouts and addressing

All byte offsets are relative to the start of one output row. Each Q4_K row
contains 12 native blocks. A wave handles four blocks. For lane `l` in wave
`w`, the block is `b = 4*w + l/8` and `iq = (l/4) & 1` using integer division.
Bytes 0 through 1,535 hold the same codes in both versions. An aligned
`uint4` at `512*w + 16*l` contains the two eight-byte pieces of that lane's
dot product. The original half bits of d and dmin start at `1536 + 4*b`.

| Build switch | Bytes per row | What the lane reads after the codes and d/dmin |
| --- | ---: | --- |
| `-Ddory2_direct_up` or `-Ddory2_direct_gdp` | 1,776 | A `uint2` at `1584 + 16*b + 8*iq` contains eight scale and minimum bytes expanded from six-bit values. |
| Add `-Ddory2_fixed_q4` | 1,728 | At `1584 + 12*b + 6*iq` two 24-bit words each hold four six-bit values. The last word uses aligned 16-bit loads at 1,724 and 1,726. |
| `-Ddory2_six_direct` | 1,840 | G32 keeps its 48-byte header and codes at byte 304. Six 20-bit entries and the linear count fit in each of 16 aligned records. |

For G32 stream group `g` the record starts at `48 + 16*(g & 15)`, with
the entry at bit `20*(g/16)`. The low 12 bits hold the descriptor and
the next seven hold the original activation group ID. The high byte of
the record holds the row's linear count. When the Gaussian tail starts
partway through a wave the shader selects the record for the rotated slot.
No prefix scan is required. The G32 switch affects the Six reference path.

The two Q4_K families contain 184,320 FFN up rows and 218,752 GDP input
rows across 15 and 125 tensors, respectively. Their combined extra decode
cache is 715,855,872 bytes for Direct or 696,508,416 for Fixed. Original
GGUF views are still needed. Relative to the native Q4_K rows, Direct adds
19,347,456 bytes to the selected layout. Counting both passes gives 258,048
and 343,808 row visits per generated token, or 28,889,088 additional bytes.
Fixed leaves the row payload unchanged. The eight G32 Direct matrices
occupy 180,879,360 bytes, equal to Stripe. These sizes describe the layouts.
Cache hits, overlapping reads and actual DRAM traffic were not measured.

### Machine code and full-graph test

The offline g14s check compared the machine code of each isolated change
against the same-source control. The combined build reproduced the four
individual changes with the remaining audited pipelines unchanged.

| Compute function | Control bytes | Direct bytes | Fixed bytes |
| --- | ---: | ---: | ---: |
| Q4_K FFN up | 5,624 | 5,526 | 5,768 |
| GDP input with Q4_K V | 2,976 | 2,902 | 3,130 |
| GDP input with Q6_K V | 5,436 | 5,362 | 5,590 |
| G32 Six FFN up | 8,364 | 8,292 | 8,364 |

The Direct column includes Six Direct. Fixed used Stripe. Binary length
alone cannot determine executed instruction count or latency.

Each measured process generated 160 greedy tokens per repeat without
drafting after one warmup. Each series had three timed repeats separated
by 2,800 ms. The two sweeps ran in opposite order. Every launch required
three GPU utilization samples at or below 10%. CPU load was unrestricted.
We selected the fastest wall repeat with unrounded GPU frequency at least
1,370 MHz, clock coverage of at least 70% and GPU activity of at least 70%.
Timestamped profiles were separate runs, selected by the same rule. Stage
times in each row come from one repeat. The 297 calls are the audited dot
kernels, a subset of all commands. The native Q4_K_M control has a different
greedy trajectory and the stock Q6_K dot. The rebuilt Six control isolates
the layout effect.

| Build | Best tok/s | GPU MHz | GPU active | Best profile MHz | FFN up ms | FFN down ms | GDP input ms | 297 calls ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Six + packed Q6 | 84.881 | 1397.53 | 99.8% | 1391.39 | 2.4471 | 2.4032 | 2.9200 | 10.7461 |
| Direct FFN up | 84.487 | 1394.64 | 100.0% | 1398.00 | 2.4949 | 2.3904 | 2.9242 | 10.7700 |
| Direct GDP input | 84.061 | 1395.56 | 100.0% | 1398.00 | 2.4689 | 2.4110 | 3.0309 | 10.9149 |
| Both Direct Q4 | 83.341 | 1374.36 | 100.0% | 1398.00 | 2.4944 | 2.3949 | 2.9870 | 10.8513 |
| Both Fixed Q4 | 82.948 | 1397.89 | 99.9% | 1398.00 | 2.5239 | 2.3946 | 2.9887 | 10.8944 |
| Six Direct | 84.945 | 1398.00 | 100.0% | 1398.00 | 2.4668 | 2.3923 | 2.9244 | 10.7569 |
| Direct Q4 + Six Direct | 83.450 | 1398.00 | 100.0% | 1398.00 | 2.5176 | 2.3940 | 2.9896 | 10.8860 |
| Native Q4_K_M | 87.109 | 1398.00 | 100.0% | — | — | — | — | — |

The best new build was Six Direct at 84.945 tok/s, 0.063 tok/s ahead of
the rebuilt control. In the first sweep the two reached 84.945 and
84.454 tok/s. In the reverse sweep they reached 84.700 and 84.881 tok/s.
The 12 Six FFN up dispatches took 1.0853 ms with direct records and
1.0694 ms with Stripe in the respective best profiles. On the combined
build those dispatches took 1.0867 ms. The small wall difference changed
sign and the isolated kernel did not improve. Keep Stripe as the default.

The prior Six binary reached 86.056 tok/s at 1,398 MHz and had identical
offline fingerprints to the rebuilt control for the audited pipelines.
The run-to-run spread matters even at high clocks. Of 57 wall repeats,
46 met the gate. The other 11 were below 1,370 MHz, including the full
second Fixed series. A third Fixed series yielded two qualified repeats.
No variant reached 90 tok/s. The prior Six best needs another 0.509 ms
per token to reach that rate. This is about 9.5% of its profiled FFN up
and GDP input time if everything else is held constant.

In the first GDP-only profile, unchanged FFN up calls also ran slower.
We repeated the GDP-only and rebuilt control profiles. All 30 profile
repeats passed the clock filter. The best complete GDP-only profile moved
from 3.0991 to 3.0309 ms for GDP input, still above the best control at
2.9200 ms. The first control profile remained its best overall.

With both Q4_K projections selected, Direct spent 5.481 ms per token
on FFN up plus GDP input. Fixed spent 5.513 ms and the rebuilt control
spent 5.367 ms. Pre-expanding descriptors reduced binary length but
increased the payload. Packing to the original size also slowed the two
stages. These variants do not isolate instruction cost from transaction
shape. Keep native Q4_K as the default. A useful follow-up should first
demonstrate a reduction in the profiled Q4_K FFN up and pure GDP input
calls on the original dot order, then repeat the full graph comparison.

### Coverage and accuracy

Five CPU builds each passed 78 examples and 25 conflicting flag sets
were rejected. Seven Metal builds each passed 14 quantization examples,
and the joint GDP V overlay passed. The GPU test fixture previously
selected Stripe metadata for a Six Direct shader. An offline Metal
compile caught the absent Stripe accessor. The fixture now packs and
decodes direct records in its own right and through the Six selector.
The control and joint builds each passed all ten G32 Metal tests,
including the per-lane FP32 check before reduction and the FP64 product
check at every linear count from zero through 96.

Independent NumPy packers reproduced the resident digests of all
140 selected Q4_K tensors and eight G32 tensors in the joint build,
and of all 140 Q4_K tensors in Fixed. Standalone Metal probes read
the same helpers as the graph. Both Q4_K variants reproduced the original
code bytes, d/dmin bits and scale/minimum pairs across 4,836,864 blocks
including 24 zero vectors. The G32 probe recovered all 9,437,184 group
IDs and descriptors and their linear counts.

Every layout matched Six bitwise on 42,205,184 FP32 logits and greedy
IDs across one code prompt and one story prompt. Replacing the 148
borrowed native Q4_K views with zero buffers after the first row changed
the control token at row two. Joint and Fixed still matched every
reference row on both prompts. This check would detect a silent fallback
to native weights on those paths.

The six new builds were scored on the same two 16-prompt panels used
earlier, with the joint and Fixed builds also scored on the third panel.
The per-prompt score records matched Six exactly. These 48 prompts are
reused evidence. They add no new independent examples. Across the three
panels both Six and native Q4_K_M agreed with BF16 on 2,670 of 2,818
top-1 decisions. Six had lower KL on 27 of 48 prompts and a mean KL of
0.02553027 versus 0.02595922. The relative change was −1.652% with a
paired prompt bootstrap 95% interval of [−4.675%, +1.092%]. The lower
observed KL does not establish higher accuracy than Q4_K_M.

### Reproduction

Use the bridge, Metal model paths, and six-layer `DORY2_GDP_V_DIR` overlay
described above. The first three flags select the control. Run one projection
flag at a time to isolate the effect. For Fixed, keep both direct Q4_K flags
and replace `-Ddory2_six_direct` with `-Ddory2_fixed_q4`. The Six Direct
run uses the control flags plus `-Ddory2_six_direct` only.

```sh
s=scripts/dory2_reference
flags=(-Ddory2_first_sparse6 -Ddory2_plane_sparse6 -Ddory2_packed_q6
       -Ddory2_direct_up -Ddory2_direct_gdp -Ddory2_six_direct)
scripts/run_safe.sh "$(command -v crystal)" 240 9000 spec "${flags[@]}" \
  --link-flags "$LINK" spec/dory2_packed_*_spec.cr \
  spec/dory2_{sparse_layout,gdp_plane,q4_schedule,sparse_tile,gdp_tile,q4_wave,q4_zip,gdp_compact,gdp_slim,q4_short,q4_fixed,q4_direct}_spec.cr \
  "$s"/g32_{command_spans,stage_clock,stage_labels,six_fold,six_slim,six_lag,six_direct}_spec.cr
for test in spec/dory2_quant_metal_spec.cr "$s"/{g32_split,gdp_v_trial}_metal_spec.cr
do
  DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 300 10000 spec \
    --release "${flags[@]}" "$test" --link-flags "$LINK"
done
```

The measurement applies to this M2 Max, build, model, G32 selection,
prompts and greedy policy. Repeat the device, quality and timing checks
before transferring the conclusion to a different configuration.

## SIMD scheduling for FFN up and mixed GDP input

### Layout and controls

The preceding direct-addressing experiment changed how weights were stored.
This experiment keeps the native Q4_K rows, 1,840-byte G32 Six Stripe rows,
Q6_K V and the existing sparse down layout. We changed which SIMD groups
share a threadgroup and which tile each group visits. A faster wall run alone
cannot establish that a new schedule accelerates its projection. We also
time the projection on identical inputs.

| Projection | Calls per token | SIMD groups per call | Control threadgroups | Alternative threadgroups |
| --- | ---: | ---: | ---: | --- |
| Native Q4_K FFN up | 21 | 6,144 | 3,072 | 2,048 at 96 threads or 1,536 at 128 |
| Six Stripe FFN up | 12 | 12,288 | 6,144 | 4,096 at 96 threads |
| GDP with Q6_K V | 17 | 5,824 | 2,912 | 2,912 interleaved or 1,456 paired |
| All-Q4_K GDP | 17 | 7,360 | 3,680 | Unchanged |

Each SIMD group owns two native up rows or one Six row. The new up grids
cover all 12,288 rows with no tail, reduction change or additional barrier.
The mixed GDP grid has 1,536 six-row V tiles and 1,376 four-row Q4_K tiles
in K, Q, Z, alpha and beta order. Alternating V and Q4_K tiles leaves a
contiguous tail of 160 V tiles. The paired grid maps four SIMD groups
to two logical tiles, including 80 V/V pairs at the end. Each pair keeps its
original lane indices. The all-Q4_K kernel still uses two SIMD groups.

The joint build selects both 96-thread up kernels and the 64-thread GDP
interleave. The rebuilt control matched the retained Six + packed Q6 binary
on all 16 offline g14s compute sections. In each new build only the intended
sections changed. Offline code size and GPU active time do not measure
SIMD occupancy. Changing the grid preserves the total number of SIMD
groups and logical weight bytes.

### Full graph

Each wall process generated 160 greedy tokens per repeat with both Dory
passes, no drafting and no timestamp samples inside commands. A separate
instrumented process per build measured the stages. Each process used
one warmup and three timed repeats. The fastest complete qualifying repeat
wins within each category. The stage columns come from the same profile
for a given row. A profile does not supply wall throughput.

We serialized the GPU processes and required three fresh device utilization
readings at or below 10% before each launch and timed repeat. CPU utilization
was unrestricted. Active-time-weighted GPU frequency must be at least
1,370 MHz before rounding, with at least 70% timing coverage and 70%
active time. Native Q4_K_M follows its own greedy trajectory. The other
builds share the same Six token IDs and final FP32 logit digest.

| Build | Best tok/s | GPU MHz | GPU active | Best profile MHz | FFN up ms | FFN down ms | GDP input ms | 297 calls ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Retained Six + packed Q6 | 85.402 | 1398.00 | 100.0% | 1398.00 | 2.4498 | 2.4023 | 2.9372 | 10.7699 |
| Rebuilt Six + packed Q6 | 85.603 | 1398.00 | 100.0% | 1398.00 | 2.4256 | 2.3910 | 2.8945 | 10.6643 |
| Native up / 96 | 85.954 | 1397.89 | 99.8% | 1398.00 | 2.4426 | 2.3874 | 2.9129 | 10.6990 |
| Mixed GDP / 64 | 85.547 | 1398.00 | 100.0% | 1398.00 | 2.4645 | 2.4082 | 2.9903 | 10.8765 |
| Native up / 128 | 85.852 | 1386.80 | 100.0% | 1398.00 | 2.4317 | 2.3906 | 2.9012 | 10.6835 |
| Mixed GDP / 128 | 85.387 | 1398.00 | 100.0% | 1398.00 | 2.4684 | 2.4137 | 3.0057 | 10.9128 |
| Six up / 96 | 86.358 | 1388.37 | 100.0% | 1397.84 | 2.4464 | 2.3921 | 2.9259 | 10.7381 |
| Both up / 96 plus mixed GDP / 64 | 85.003 | 1370.94 | 100.0% | 1398.00 | 2.4431 | 2.3921 | 2.9400 | 10.7512 |
| Native Q4_K_M | 87.905 | 1398.00 | 100.0% | — | — | — | — | — |

Of 78 wall repeats, 70 qualified. Seven ran below the frequency floor
and one had no usable clock reading. Of 24 profiles, 23 qualified. The
remaining profile ran below the floor. The maximum utilization in the
preflight samples for these runs was 8%. The last column sums 297 timed
matrix and adapter calls per token. Some of those calls also contribute
to the three stage columns. The sum excludes other dispatches and host time.

Six at 96 threads had the fastest candidate wall result, 0.882% above
the rebuilt control. At 1,398 MHz the best Six at 96 threads was 85.741
tok/s versus 85.603 for the control. Its own 12 calls took 1.0651 ms in
the best complete profile versus 1.0604 ms in the control. For native up,
the 21 calls took 1.3798 ms at 96 threads and 1.3716 ms at 128 versus
1.3652 ms in the control. Mixed GDP took 1.6950 ms interleaved and
1.7072 ms paired versus 1.6278 ms contiguous. The wall advantage does
not establish a faster projection. All alternatives remain opt-in.

The best candidate took 11.5797 ms per token. Reaching 90 tok/s would
require saving another 0.4686 ms. In the control, dividing logical weight
bytes per step by the corresponding kernel times gives 255.9 GB/s for Six,
326.6 for native up, 341.4 for all-Q4_K GDP and 341.9 for mixed GDP.
These ratios include decode cost and say nothing directly about physical
DRAM traffic. Processing the same Six bytes at the native up rate would
save about 0.230 ms in that profile. Even that hypothetical gain would
cover only part of the gap. The next discriminating test should separate
Six index and decode work from weight loads at fixed launch geometry.

### Isolated projections

We replayed each captured Metal library in a separate process, once in
forward order and once in reverse. Each process used one warmup and three
timed repeats, subject to the same idle and clock gates. A native repeat
ran 12,288 calls over eight weight sets with a fixed synthetic input.
A Six repeat ran 12,000 calls over 12 layer visits with captured inputs.
The two sweeps used identical weights and activations within each family.
Times are GPU microseconds per call. The clock is for the winning repeat.

| Projection | Threads | First sweep | Reverse sweep | Best GPU MHz |
| --- | ---: | ---: | ---: | ---: |
| Q4_K up | 64 | 60.1814 | 60.6480 | 1391.90 |
| Q4_K up | 96 | 60.9459 | 60.8557 | 1394.61 |
| Q4_K up | 128 | 60.4880 | 60.2800 | 1392.72 |
| Six up | 64 | 81.8548 | 83.5389 | 1388.36 |
| Six up | 96 | 81.9164 | 82.6117 | 1390.43 |
| Mixed GDP, contiguous | 64 | 90.5443 | 90.8473 | 1398.00 |
| Mixed GDP, interleaved | 64 | 93.7302 | 92.7819 | 1398.00 |
| Mixed GDP, paired | 128 | 92.5481 | 93.1517 | 1398.00 |

The 128-thread Q4_K and 96-thread Six schedules won the reverse sweep
but lost the first. The fastest qualifying call in each family still used
the original geometry. Both ways of interleaving V lost in both sweeps.
All projection output digests matched within a family. As negative controls,
we skipped tile zero in separate copies of the 96-thread Q4_K, paired GDP
and 96-thread Six shaders. Each run failed at the first unwritten float.

### Correctness and BF16 comparison

Eight build configurations passed 85 host examples each. The plain and
joint builds also passed nine focused examples each, seven shared with
the host suite. The combined reproduction command below passed all 87
examples. Thirty incompatible flag combinations failed compilation as
expected. Seven Metal builds passed 14 quantized projection examples
each. The control and joint builds passed ten G32 examples each with
a 102-row fixture covering every stream boundary. Joint and paired GDP
also passed the six-layer V overlay test.

The retained binary, rebuilt control and six variants each matched the
Six reference bit for bit on 42,205,184 FP32 logits and all greedy token
IDs across a code and a story prompt. These comparisons used eight Six
matrices and 646,755,072 bytes of resident sparse Q6_K weights. They
check preservation of the existing quantized model.

For the separate comparison with BF16 we added 16 prompts to 48 retained
ones. On the 915 new teacher-forced positions, Six and Q4_K_M both
matched BF16 top-1 on 849. The joint, paired GDP and 128-thread native up
builds reproduced all Six per-prompt scores on this panel. The 64 distinct
prompt token sequences yielded 3,733 positions. Both models matched 3,519
top-1 decisions. Six had lower KL on 39 prompts, with mean KL 0.02585461
versus 0.02625625 for Q4_K_M. The relative change was −1.530% with a
paired prompt bootstrap 95% interval of [−4.096%, +0.896%] from 20,000
draws. The interval includes zero. The observed lower KL does not establish
higher accuracy than Q4_K_M.

### Reproduction

Use the bridge and model paths above. The control flags are
`-Ddory2_first_sparse6 -Ddory2_plane_sparse6 -Ddory2_packed_q6`.
Add one of `-Ddory2_up_trio`, `-Ddory2_up_quad`, `-Ddory2_six_trio`,
`-Ddory2_gdp_weave` or `-Ddory2_gdp_weave_pair` to isolate a variant.
The following flags select the joint experiment. Run one GPU test at a
time on an idle device. Set `DORY2_GDP_V_DIR` to the six-layer selection
for the GDP overlay spec only.

```sh
s=scripts/dory2_reference
flags=(-Ddory2_first_sparse6 -Ddory2_plane_sparse6 -Ddory2_packed_q6
       -Ddory2_up_trio -Ddory2_six_trio -Ddory2_gdp_weave)
scripts/run_safe.sh "$(command -v crystal)" 240 9000 spec --link-flags "$LINK" \
  "${flags[@]}" spec/dory2_packed_*_spec.cr \
  spec/dory2_{sparse_layout,gdp_plane,q4_schedule,up_trio,gdp_weave,sparse_tile,gdp_tile,q4_wave,q4_zip,gdp_compact,gdp_slim,q4_short,q4_fixed,q4_direct}_spec.cr \
  "$s"/g32_{command_spans,stage_clock,stage_labels,six_fold,six_slim,six_lag,six_direct,six_trio}_spec.cr
for test in spec/dory2_quant_metal_spec.cr "$s"/{g32_split,gdp_v_trial}_metal_spec.cr
do
  DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 300 10000 spec \
    --release "${flags[@]}" "$test" --link-flags "$LINK"
done
```

For timing, build `profile_g32_commands.cr` and `profile_g32_stages.cr`
with the same flags. Link the stage profiler with the counter object
from `profile_graph.mm` as above. Use the same Six subset and fixed prompt
for every schedule. For replay, `profile_projections.cr` reads the launch
width from each captured shader prefix independently. The results apply to
this M2 Max, Metal compiler, model, selection and greedy trajectory.
Repeat timing and parity checks when any of those change.

## Separating weight reuse, group indices and Gaussian decode in Six

The default Six Stripe FFN up visits eight matrices twelve times per
two-pass token. The 147,456 output rows contain 14,155,776 groups of 32
weights. Gaussian groups account for 1,545,133 (10.92%), yet 143,436 rows
(97.27%) have a wave containing both codecs. A 1,840-byte row holds 48
bytes of scales, 256 bytes of descriptors, indices and counts, and 1,536
bytes of codes. The visits reference 271,319,040 logical weight bytes per
token. Cache hits and physical DRAM transfers were not counted.

### Matched projection probes

Each process runs one 64-thread kernel on the same twelve captured inputs.
A measured window covers 25 commands of 480 projections each. We divide
summed GPU time by 12,000. Each process compares all 147,456 FP32 words
against its finite warmup after every window. The diagnostic entry point
uses private repacked buffers and a separate output marker. The unchanged
probe must reproduce the embedded Six control. The other pairs below must
match each other where specified. A 256-row mask in place of the 512-row
mask gave finite values but failed the paired digest check.

All 54 measured diagnostic windows qualified on the M2 Max. The table
gives the fastest of three windows per direction and the clock of the
faster result. Each launch and measured window required three fresh GPU
readings at or below 10% busy. We required at least 1,370 MHz before
rounding, 70% clock coverage and 70% GPU activity, with no CPU gate.

| Probe | Forward µs | Reverse µs | Best MHz |
| --- | ---: | ---: | ---: |
| Original Six | 81.9319 | 81.8058 | 1393.43 |
| Identity IDs in records | 81.5514 | 81.3676 | 1393.64 |
| Direct group index | 81.3650 | 81.0683 | 1394.64 |
| Raw nibbles, original IDs | 80.9920 | 81.0411 | 1392.81 |
| Raw nibbles, identity IDs | 80.9919 | 80.8303 | 1394.00 |
| Raw nibbles, direct index | 78.8583 | 78.7728 | 1394.26 |
| First 512 rows tiled across all addresses | 81.9128 | 81.9294 | 1390.33 |
| Same rows addressed modulo 512 | 75.0189 | 75.1026 | 1393.76 |
| All weight regions, checksum only | 59.7143 | 59.3409 | 1398.00 |

* The direct shader ignores the split seven-bit index. Its paired control
  decodes identity indices from rewritten records. They have identical
  outputs and differ by 0.2993 µs at their best. Both change the original
  mapping of activations and scales. With raw nibbles the same contrast
  is 2.0575 µs. Replacing Gaussian centroids alone saves 0.8138 µs with
  the original IDs and changes the model. These effects interact.
* The two 512-row probes have identical outputs. Reusing the same addresses
  reduces the distinct weight footprint from 180,879,360 to 7,536,640 bytes
  and saves 6.8939 µs per call. This synthetic reuse cannot preserve the
  original rows. The difference includes the changed addressing.
* The checksum matched an independent CPU implementation. It skips activation
  reads and projection math. Its 22.4648 µs difference from Six scales to
  0.270 ms for twelve calls. This comparison supplies a reference point,
  with no guarantee that inference can reach it.

### Exact SIMD experiment and decision

An isolated build distributed the 16 FP32 centroids across SIMD lanes.
All lanes executed 16 shuffles before the mixed wave selected linear or
Gaussian values. This preserves the original dot products and reduction
order. Offline g14s compute text grew from 8,364 to 10,556 bytes. The
strict replay took 115.1954 µs at 1394.91 MHz versus 82.1700 µs at
1395.54 MHz for Six. Six had 3 of 15 eligible windows and the shuffle
build had 6 of 12. No reverse pair qualified together. Both directions
of the unchanged diagnostic above also beat the shuffle build.

| Full graph, 160 greedy steps | Eligible | Best tok/s | GPU MHz |
| --- | ---: | ---: | ---: |
| Native Q4_K_M | 6/6 | 87.571 | 1397.89 |
| Six with packed Q6 | 11/12 | 86.001 | 1398.00 |
| Six with SIMD centroids | 5/9 | 82.439 | 1393.13 |

Each process used both passes without drafting. The native Q4_K_M
reference used its own greedy trajectory and the retained binary without
packed Q6. Only the two Six builds isolate the decoder change. The fastest
Six control in the shuffle comparison alone reached 85.035 tok/s at
1381.59 MHz. Both Six builds matched the
frozen Six token IDs and all 42,205,184 FP32 logits on the code and story
prompts. The BF16 comparison above remains unchanged. The shuffle build
lost on both replay and generation, so the inference code is unchanged.
At 86.001 tok/s reaching 90 requires saving 0.517 ms per token. The next
test should include the other 21 FFN up and 34 GDP input calls.

### Reproduction

Use the same bridge, model, eight-matrix trial and twelve-visit capture
as in the replay above. The probe generator pins the default MSL digest.
Review the transformations again if the source or layout changes. Repeat
the measurements if the device, compiler, model or input sequence changes.

```sh
s=scripts/dory2_reference
scripts/run_safe.sh "$(command -v crystal)" 300 9000 build --release \
  -Ddory2_first_sparse6 -Ddory2_plane_sparse6 -Ddory2_packed_q6 \
  "$s/profile_projections.cr" --link-flags "$LINK" -o "$OUT/projections"
crystal eval 'require "./scripts/dory2_reference/g32_sources"
  print Dory2Reference::G32::Sources::SIX' > "$OUT/six.metal"
python3 -B "$s/bench_g32_six_probes.py" "$OUT/projections" \
  "$OUT/six.metal" "$SIX8_DIR" "$CAPTURES12"
(cd "$s" && python3 -B -m unittest bench_g32_six_probes_test \
  g32_six_probes_test bench_projections_test)
scripts/run_safe.sh "$(command -v crystal)" 240 9000 spec "$s/g32_six_probe_data_spec.cr"
```

## Lossless Q4_K columns for 21 FFN up and 34 GDP input calls

The paired Column layout is opt-in. It reduced the Q4_K payload by
4,814,848 bytes per two-pass token (0.463%). Both separate builds and
both combined layouts lost to the matched Six control on M2 Max. Keep
the native Q4_K readers for these calls.

### Representation and accounting

For each 3,072-wide row, move the 1,536 code bytes into three waves of
32 aligned 16-byte lane loads. A pair has two code rows followed by two
184-byte metadata rows, giving a 3,440-byte stride aligned to 16 bytes.
The metadata stores the 12 low-byte pairs, four high words shared across
three waves and the original 144 bytes of GGUF scale/min descriptors.
For each block store the raw half bits of `d` and the integer difference
`dmin_bits - d_bits + 4096` in 13 bits each. Each lane loads one high word
before the loop and only its three descriptor halves inside the loop.
The native dot product and reduction order are unchanged.

The 4,836,864 blocks in this checkpoint have `d_bits` in 0–5,406 and
biased differences in 1,932–8,120. The packer rejects negative or
nonfinite halves, out-of-range fields and invalid buffers before writing.
These bounds must be checked again for every new matrix.

| Q4_K scope | Matrices | Rows visited/token | Native bytes/token | Column bytes/token |
| --- | ---: | ---: | ---: | ---: |
| FFN up, 21 calls | 15 | 258,048 | 445,906,944 | 443,842,560 |
| GDP input, 34 calls | 125 | 343,808 | 594,100,224 | 591,349,760 |
| Combined | 140 | 601,856 | 1,040,007,168 | 1,035,192,320 |

These counts include repeated visits, with each row counted once per
visit. The 17 mixed GDP calls also read 394,813,440 bytes of unchanged
Q6_K V weights. Twelve G32 Six up calls add 271,319,040 unchanged bytes.
Summing the requested sizes over all lanes including duplicate header
reads gives 3,072 bytes per Q4_K row for native and 2,432 for Column.
The distinct row payload falls from 1,728 to 1,720 bytes. Neither measure
gives physical DRAM traffic. The original GGUF remains available for
prefill, so the combined lazy decode cache adds 693,283,840 bytes.

### Matched generation and command profiles

Each process ran one variant, both passes, 160 greedy steps without
drafting, one warmup and three measured repeats. The launch and each
repeat required three fresh GPU samples at or below 10% busy. The fastest
eligible repeat across processes had to reach 1,370 MHz before rounding,
70% clock coverage and 70% activity. There was no CPU gate. The native
Q4_K_M throughput reference follows its own greedy trajectory without
packed Q6. The other rows share the Six selection and packed Q6.

| Full graph | Eligible | Best tok/s | GPU MHz | 55 calls, ms |
| --- | ---: | ---: | ---: | ---: |
| Native Q4_K_M | 5/6 | 87.659 | 1395.70 | — |
| Six control | 5/6 | 85.747 | 1398.00 | 4.2985 |
| Column up only | 4/9 | 84.883 | 1398.00 | 4.3306 |
| Column GDP only | 4/6 | 84.157 | 1398.00 | 4.4024 |
| Column combined | 7/9 | 83.227 | 1385.45 | 4.3885 |
| Banded combined, isolated experiment | 5/6 | 84.042 | 1389.45 | 4.3856 |

The last column comes from a separate, instrumented process per variant.
All five winning profiles ran at 1,398 MHz. Up alone rose from 1.3787 to
1.4137 ms for 21 calls. GDP alone rose from 2.9198 to 3.0136 ms for 34
calls. The banded experiment fetched all three waves of metadata in
advance at the same size. It recovered some throughput but still lost.
Of 16 offline g14s compute sections, only the requested up and/or GDP
kernels changed. In the combined build, up grew from 5,624 to 5,766
bytes, pure GDP from 2,976 to 3,152 and mixed GDP from 5,436 to 5,614.
Code size alone cannot explain the timing.

Six needs 0.5511 ms per token to reach 90 tok/s in this comparison.
Even scaling the entire 4.2985 ms for these calls in proportion to the
Q4_K byte reduction gives only 0.0199 ms. This simple estimate ignores
cache behavior and the added unpack work. Further header-only changes
have little leverage under that assumption. The code stream itself uses
924,450,816 bytes per token, with empirical single-nibble entropy of
3.861 bits for up and 3.858 for GDP. The census found no constant groups
of 32 codes. Reducing that stream substantially needs a different model
of the codes, a change in reuse, or another quality-checked representation.

### Correctness and reproduction

The three Column builds and the isolated banded build each matched the
frozen Six IDs and all 42,205,184 FP32 logits on two prompts. Independent
array-based packing matched every resident Q4_K matrix. Replacing 148
native Q4_K views with zero buffers after row index 1 broke the control
on index 2. The combined Column run still matched every logit. Separate
up and GDP builds also passed the 14 Metal examples each, as did the
combined build and its additional GDP V overlay test.

We reran Q4_K_M and combined Column against the same hashed BF16 teacher
rows on 64 prompts. Each matched 3,519 of 3,733 top-1 choices. Column
reproduced the Six scores on all prompts, with mean KL 0.02585461 versus
0.02625625 for Q4_K_M. The relative change was −1.530% with a paired
prompt bootstrap 95% interval of [−4.096%, +0.896%] over 20,000 draws.
These data do not establish better quality than Q4_K_M.

Use the model, bridge, selection and profiling commands above. Remove
one direct flag for a single family. Remove the Column and both direct
flags for the Six control. Run each GPU process separately on an idle
device. Repeat the checks after changes to the model, selection, compiler,
hardware, layout or trajectory.

```sh
flags=(-Ddory2_first_sparse6 -Ddory2_plane_sparse6 -Ddory2_packed_q6
       -Ddory2_column_q4 -Ddory2_direct_up -Ddory2_direct_gdp)
scripts/run_safe.sh "$(command -v crystal)" 180 4096 spec spec/dory2_q4_column_spec.cr
DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 300 10000 spec \
  --release "${flags[@]}" spec/dory2_quant_metal_spec.cr --link-flags "$LINK"
```

## Lossless Q4_K codes and the Q6_K vocabulary projection on M2 Max

The two experiments are independently selectable. Both leave the default
path unchanged. The Six selection, sparse down masks, original GGUF for
prefill and full 131,072-way greedy decision remain in place.

### Three prefix planes and a variable tail

The 15 remaining native FFN up matrices and 125 Q4_K GDP input matrices
account for 21 and 34 dispatches per token across both passes. Each
3,072-wide row has three waves of four native blocks. A 32-bit directory
entry per wave gives its byte offset from the start of the matrix and a
raw flag. Each wave keeps four 16-byte headers, then stores either 512
bytes of lane-ordered codes or 384 bytes of bit planes and a word-padded
suffix. Two guard words at the end of each matrix cover unaligned reads
even when the final lane needs zero bits.

For each nibble the first plane records the side of the central pair
7 and 8. Its distance from that pair determines two more planes, with
classes 0, 1, 2–3 and 4–7. The last two classes append one or two bits
per code. A wave with over 992 suffix bits uses the raw form. A SIMD
prefix sum locates each lane's suffix, then a 256-byte table and bit
spreads restore the native packed operands. The subsequent dot product
and reduction are unchanged. The host byte table is used only at setup.

| Per token | Original code bytes | Encoded code bytes | Original incl. headers | Packed incl. headers, directory and guards |
| --- | ---: | ---: | ---: | ---: |
| FFN up | 396,361,728 | 388,481,976 | 445,906,944 | 441,123,936 |
| GDP Q4_K | 528,089,088 | 516,934,988 | 594,100,224 | 587,073,316 |
| Both | 924,450,816 | 905,416,964 | 1,040,007,168 | 1,028,197,252 |

This saves 19,033,852 code bytes and 11,809,916 bytes overall (1.136%
of the affected Q4_K payload). These are logical sizes weighted by
visits. Cache-line transfers and DRAM bytes were not measured. Keeping
the original GGUF means that the lazy decode cache adds 688,729,292
resident bytes. Of 1,209,216 physical waves, 31,589 use raw codes.
A separate NumPy encoder matched every source and packed tensor digest.

For perspective, a separate histogram of the raw codes in each of the
140 tensors gives a visit-weighted empirical entropy of 3.858954 bits
per weight for individual nibbles and 3.858932 for pairs packed into
one byte. An ideal zero-order byte model would save 32.60 MB per step
before directories, padding, codebooks and decoding. At 400 GB/s this
represents 0.082 ms of streaming time. This estimate applies only to
independent symbols with a distribution per matrix. It says nothing
about possible gains from conditioning on other blocks or activations.

### Full Q6_K output

One invocation consumes 330,301,440 weight bytes. In 1,572,864 blocks
the scan found no zero superblock multipliers, no zero scales and no
duplicate block or row fingerprints. Only 2.775% of centered codes were
zero. The two specializations reuse four aligned float4 activation loads
across two or four rows per SIMD group, keeping two SIMD groups per
threadgroup. The shapes, row stride and alignment are checked on the
host. Strict evaluation, truncated drafting and multiple rows of input
retain the existing kernels. A separate scratch control changed only
the threadgroup width of the original one-row helper to four SIMD groups.

### Matched measurements

Each process ran one variant with one warmup and three measured repeats
of 160 greedy steps without drafting. Launch and each measured repeat
required three fresh GPU readings at or below 10% busy. Selection took
the fastest repeat at or above 1,370 MHz before rounding, with at least
70% active time and 70% clock coverage. No CPU idle gate was used.
The native Q4_K_M throughput reference uses its own greedy trajectory
without packed Q6. The other arms use identical IDs and the same Six
weights and packed Q6. Profiles use separate command-instrumented runs.

| Single change to Six | Best tok/s | MHz | Eligible repeats | Profile MHz | Up 21 ms | GDP 34 ms | Head ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Control | 85.583 | 1396.01 | 8/9 | 1398.00 | 1.374 | 2.911 | 0.897 |
| Prefix FFN up | 72.727 | 1395.00 | 3/9 | 1398.00 | 3.474 | 2.904 | 0.892 |
| Prefix GDP input | 69.006 | 1398.00 | 3/6 | 1390.44 | 1.384 | 5.770 | 0.908 |
| Both prefix families | 58.628 | 1392.35 | 2/6 | 1398.00 | 3.689 | 5.749 | 0.895 |
| Head 2 rows × 2 SIMD groups | 85.257 | 1398.00 | 5/6 | 1396.86 | 1.382 | 2.928 | 0.914 |
| Head 4 × 2 | 86.333 | 1398.00 | 6/6 | 1398.00 | 1.382 | 2.936 | 0.934 |
| Head 1 × 4, scratch only | 85.552 | 1398.00 | 5/6 | 1398.00 | 1.377 | 2.924 | 0.903 |
| Native Q4_K_M reference | 88.093 | 1398.00 | 6/6 | — | — | — | — |

The 55 affected dispatches grew from 4.284 to 9.438 ms together.
The prefix path adds a dependent directory read, a SIMD scan and bit
deposits. In the joint build, offline g14s compute sections increased
from 5,624 to 10,490 bytes for up, 2,976 to 7,884 for Q4 GDP and
5,436 to 10,352 for mixed GDP. The other 13 tracked pipelines matched.
Code size alone cannot tell how much time each added operation costs.
Replacing the CPU nibble loop with a byte lookup improved setup on a
seeded 1,024-row fixture from 289.36 to 100.07 ms per ten packs
(median of five rounds). This does not help steady-state decode.

The 4 × 2 head had the best Six wall repeat, but its second series
peaked at 85.478 tok/s. In the instrumented graph the original head
was fastest. To separate these effects, a standalone replay used the
real output weights and one fixed synthetic input. Two sweeps tested the
variants in opposite order. The reverse control windows were all below
1,370 MHz, so the control was repeated after a 24-second cooldown.
Each process warmed up for 72 dispatches
and ran three isolated windows of 24 pre-encoded command buffers
with 72 dispatches each. The table selects the lowest
sum of GPU command durations per call among qualified windows. Wall
time uses that same repeat. All four produced the same digest over
131,072 finite FP32 values after resetting the output to NaNs.

| Standalone head | Eligible repeats | MHz | GPU ms/call | Wall ms/call |
| --- | ---: | ---: | ---: | ---: |
| Control | 6/9 | 1390.40 | 0.892943 | 0.906368 |
| 2 × 2 | 5/6 | 1394.76 | 0.900616 | 0.988965 |
| 4 × 2 | 5/6 | 1392.31 | 0.917358 | 0.935140 |
| 1 × 4 | 5/6 | 1390.75 | 0.892864 | 0.983959 |

The cooldown control and the 1 × 4 replay differ by 0.000079 ms at
nearly identical clocks. The 1 × 4 variant also failed to beat the
control on either full-graph series (85.552 and 85.205 tok/s). Neither
multi-row implementation reduced the isolated GPU time. The wall
maximum of 86.333 tok/s does not establish an output-head speedup.

Under a one-read streaming assumption at 400 GB/s the head alone costs
0.826 ms. Even the full difference from the profiled 0.897 ms would
fall well short of the 0.573 ms needed to reach 90 tok/s from the
matched control. Caching and concurrent traffic can change this estimate.
Keep both experiments disabled by default. In the matched profile,
62 adapter-down calls, 62 adapter-up calls and 63 modulated RMS
normalizations totaled 1.167 ms. This is a larger candidate for fusion,
subject to a new full-graph measurement and strict parity checks.

### Verification and scope

Each projection variant, the scratch control and the final combination
with the four-row head reproduced every FP32 logit of the matched
Six reference on two 161-row trajectories (42,205,184 values per arm).
Zeroing 148 borrowed native Q4 views after setup caused the uncompressed
control to diverge at row index 2. The joint prefix run still matched
every logit. The original mapped weights stayed read-only.

The host tests passed 87 examples in both the default and combined
configurations. Six invalid flag sets failed compilation as intended.
The standalone Metal inverse covered all 256 byte values, an empty final
suffix, the 992-bit limit and the 993-bit raw transition. The GDP V
overlay passed. An initial spec expected the packed full-vocabulary
pipeline for the truncated draft. The existing draft uses the plain Q6
pipeline when packed Q6 is enabled. After correcting that expectation,
the 14 Metal projection examples passed in each of the joint, two-row,
four-row and final combined builds. The tests check the untouched draft
suffix and compare every output against the strict projection.

The joint prefix and four-row head runs reproduced the Six scores on
64 prompts from four BF16 panels. Both Six and Q4_K_M matched 3,519 of
3,733 teacher top-1 choices. Mean KL to BF16 was 0.02585461 for Six
and 0.02625625 for Q4_K_M. Six had lower KL on 39 of the 64 prompts.
The paired prompt bootstrap over 20,000
draws gave a relative change of −1.530% with a 95% interval of
[−4.096%, +0.896%]. Superiority over Q4_K_M remains uncertain.

Use the same model, bridge, selection and profiling instructions above.
For a head-only run omit the three Q4 flags. Select at most one of
`-Ddory2_q6_head` and `-Ddory2_q6_head4`. For a prefix-only run omit
the head flag and select either or both direct projections. For the
Six control keep only the first three flags. Run GPU checks serially
on an idle device. Recheck the results if the model, selection, compiler,
hardware, kernels or trajectory changes.

```sh
flags=(-Ddory2_first_sparse6 -Ddory2_plane_sparse6 -Ddory2_packed_q6
       -Ddory2_prefix_q4 -Ddory2_direct_up -Ddory2_direct_gdp -Ddory2_q6_head4)
scripts/run_safe.sh "$(command -v crystal)" 180 4096 spec spec/dory2_q4_prefix_spec.cr
DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 300 10000 spec \
  --release "${flags[@]}" spec/dory2_q4_prefix_metal_spec.cr \
  spec/dory2_quant_metal_spec.cr --link-flags "$LINK"
```

## Single-token RMS and loop adapters on Metal

The two-pass G32 Six graph based on `8c397ed5` issued a separate
modulated RMS and a gated Q4_K adapter down projection at 62 logical
layers. The rank-256 adapter up adds to the normalized hidden row.
These experiments preserve the weights, both passes, the full output
head and greedy decoding. Both options remain off by default.

* `-Ddory2_rms_adapter` computes the same 12 FP32 terms per thread and
  the same two-stage RMS reduction as the 256-thread decode kernel.
  Each of 32 threadgroups recomputes that norm and holds a private
  3,072-float modulated row in threadgroup memory. Its eight SIMD groups
  each produce one down output, including the gate. Only group zero
  publishes the row for adapter up in the next dispatch. The aligned
  16-byte load uses the checked Q4_K base and 144-byte block stride.
  The header specialization is explicit at this call site. Existing
  vector FFN and scalar/word adapter paths keep their original choices.
  Adding exactly one of `-Ddory2_rms_adapter2` or
  `-Ddory2_rms_adapter4` trades parallelism for more outputs per SIMD.
* `-Ddory2_residual_norm` consumes 34 pending gated residuals inside
  the next RMS kernel. The producer must leave its delta intact until
  the next layer in the same command. Logical layers 37, 61 and 75
  keep their separate updates. An FFN that writes hidden itself leaves
  nothing pending. A single threadgroup updates hidden before reduction.
  The first version differed by one FP32 rounding step at hidden index
  15 and failed on the first decode row. Explicit `fma` matches the
  separate residual on this device. The two modes are mutually exclusive
  because a multi-group RMS cannot update its input in place while other
  groups still read it.

Trace, strict, verifier, multi-row and BF16 paths keep their original
sequence. The residual option also disables deferral for output-free
chunks and at command boundaries. Neither mode changes the KV format.

### Matched M2 Max measurements

Each process warmed up separately and generated 160 tokens three times
from the same 50-token prompt. Each launch and timed repeat required
three idle samples at or below 10% GPU utilization. Selection used the
fastest eligible wall repeat, at least 1,370 active-time-weighted MHz
before rounding, at least 70% clock coverage and at least 70% active GPU.
The separate counter captures validate every ordered dispatch, including
the short to split attention transition after 78 steps. Profile times
cover modulated RMS, adapters and gated standalone or fused residuals.
Counter overhead is excluded from the throughput comparison.

| Graph | Best tok/s | MHz | Eligible runs | Dispatches short / split | Profile MHz | RMS, adapters and residuals (ms/token) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| G32 Six control | 85.171 | 1,376.19 | 4/6 | 587 / 596 | 1,398.00 | 1.2700 |
| G32 Six RMS + adapter down | 85.805 | 1,398.00 | 4/9 | 525 / 534 | 1,391.73 | 1.2422 |
| G32 Six residual + RMS | 85.318 | 1,398.00 | 4/6 | 553 / 562 | 1,379.81 | 1.3327 |
| Native Q4_K_M | 87.062 | 1,398.00 | 6/6 | — | — | — |

RMS + adapter down removed 62 dispatches per token. The best rate
was 0.75% above Six at a higher clock. In the next eligible series
RMS + adapter down reached 84.936 tok/s at 1,396.51 MHz and Six
reached 85.018 tok/s at 1,386.84 MHz. The lead did not repeat.
The selected kernel times fell by 27.8 microseconds per token in
separate profiles. The fastest fusion still needed 0.543 ms less
wall time per token to reach 90 tok/s. The native reference follows
its own frozen greedy trajectory.

A separate preliminary two-row adapter up kernel reached 83.656 tok/s
at 1,384.76 MHz. The initial RMS/down one-, two- and four-row kernels
reached 85.667, 79.804 and 79.784 tok/s at 1,397.90, 1,385.96 and
1,388.72 MHz. An exploratory global adapter header change reached
86.121 tok/s at 1,381.69 MHz. The final implementation limits this new
load to the fused kernel. Only the matched source set appears above
alongside the retained native reference.

### Correctness and reproduction

The final control and both fusions matched every FP32 logit and token
of the frozen Six reference on two prompts (161 rows each, 42,205,184
logits per build). Tests also observe the selected pipeline, intermediate
buffers, guard regions, offsets, alias checks and unfused fallbacks.
Each build passed 14 quantized Metal examples. Both fusions passed the
strict chunk and continuation test. The two additional row widths passed
their own fused intermediate checks. Host controls passed 22 examples
and three invalid flag combinations failed compilation.

On four BF16 panels the aligned adapter and the earlier residual build
reproduced the Six scores on all 64 prompts. Both Six and native
Q4_K_M matched 3,519 of 3,733 teacher top-1 choices. Mean KL to
BF16 was 0.02585461 for Six versus 0.02625625 for Q4_K_M, with lower
KL on 39 of 64 prompts. The paired prompt bootstrap (20,000 draws) gave
−1.530% with a 95% interval of [−4.096%, +0.896%]. The sample does
not establish superior accuracy.

With the same GGUF, Metal bridge and selection described above, run
these on an idle GPU. Replace the final flag with
`-Ddory2_residual_norm` for the alternative. Build the two profiling
drivers separately with the same flags. Recheck all measurements after
a change to the hardware, compiler, graph, model or trajectory.

```sh
flags=(-Ddory2_first_sparse6 -Ddory2_plane_sparse6 -Ddory2_packed_q6
       -Ddory2_rms_adapter)
DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 300 10000 spec \
  --release "${flags[@]}" spec/dory2_adapter_fusion_metal_spec.cr --link-flags "$LINK"
DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 300 10000 spec \
  --release "${flags[@]}" spec/dory2_quant_metal_spec.cr --link-flags "$LINK"
DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 300 19000 spec \
  --release "${flags[@]}" spec/dory2_session_spec.cr -e "replays strict Q4_K_M chunks" \
  --link-flags "$LINK"
```

## Producer residuals and a split vocabulary projection on Metal

These opt-in experiments use the two-pass G32 Six body from `5b017431`.
They leave the normal GGUF path unchanged. Producer fusion eliminates
temporary rows. Changing the output head trades weight precision for
fewer bytes per token.

* `-Ddory2_producer_residual` adds the Q4_K result directly into hidden
  after the original SIMD reduction. Eight unmodulated projections add
  the result. Another 37 use the standalone residual's FP32 FMA with
  the factor `1 + gate`. The 45 updates cover 34 GDP outputs, nine
  attention outputs and two dense FFN downs. The latter are physical
  tensors 49 and 51 at logical layers 73 and 75.
* `-Ddory2_producer_sparse` requires the packed Q6_K layout. It preserves
  mask generation and the reduction and folds six unmodulated FFN
  additions into the sparse store. The separate gated paths remain.
  Both options leave multi-row, strict, verifier, trace and BF16
  projections on the existing paths. GDP calibration explicitly asks
  for the materialized projection.
* `-Ddory2_head_q4_trial` is confined to the Six research drivers.
  `head_q4_pack.py` packs the original BF16 output matrix into GGML
  Q4_K. Optional `--importance gamma2` uses squared output norm scales
  as a static column weight, without calibration prompts. The loader
  checks both checkpoint digests in the manifest against the selection
  and hashes the whole sidecar. It retains only its suffix on Metal.
  `DORY2_HEAD_Q6_ROWS` selects the native Q6_K prefix in multiples of
  four from 0 through 131068. A second projection writes the remaining
  vocabulary scores at the correct offset. All 131072 rows compete in
  greedy selection. The native mapping remains resident. Payload
  accounting estimates bytes addressed per token. Physical DRAM
  traffic and total allocation savings were not measured.

### Free generation and dispatch counts

Each arm ran in its own process on an M2 Max with a 50-token code prompt,
one warmup and three 160-step repeats per series, without drafting.
Preflight required three GPU utilization samples at or below 10 percent
before launch and each measured repeat. CPU load was unrestricted.
The table gives the fastest eligible repeat per arm, requiring at least
1370 MHz active frequency, 70 percent clock coverage and 70 percent
GPU activity.
Counter profiles were separate runs.

| Arm | Best tok/s | Active MHz | Head bytes/step |
| --- | ---: | ---: | ---: |
| Native Q4_K_M | 87.546 | 1398.00 | 330301440 |
| Frozen Six control | 86.481 | 1398.00 | 330301440 |
| Same-source Six control | 85.685 | 1398.00 | 330301440 |
| Q4_K producer | 85.715 | 1398.00 | 330301440 |
| Sparse Q6_K producer | 85.625 | 1394.57 | 330301440 |
| Both producers | 85.979 | 1395.25 | 330301440 |
| Both plus RMS adapter | 86.121 | 1398.00 | 330301440 |
| Six with plain Q4_K head | 88.200 | 1398.00 | 226492416 |
| Six with 65536 Q6_K rows and weighted Q4_K suffix | 87.480 | 1398.00 | 278396928 |

The original two command plans had 587 and 596 dispatches. Both
producers reduced them to 536 and 545. Combining with the earlier RMS
adapter reduced them to 474 and 483. All 51 standalone additions and
gated updates disappeared. The gains relative to the same-source control
were smaller than the spread between control builds. No lossless option
beat the frozen control. None reached 90 tok/s.

### Numerical checks

Both producer specializations separately and together, including the
combined RMS variant, matched all 42,205,184 frozen Six FP32 logit values
on two prompts across 161 rows each. The joint variant matched Six on
all 64 teacher prompts. Across 3733 BF16 positions the native and Six
paths both matched 3519 top-1 decisions. Mean KL fell from 0.02625625
to 0.02585461, a 1.530 percent point estimate with a prompt bootstrap
95 percent interval of [−4.096, +0.896] percent for the signed change.

On the 907-position screen, native KL was 0.02444781. The plain Q4_K
head raised it to 0.02805746 and squared norm weighting reduced it to
0.02651549. The plain head changed the greedy code trajectory at index
2. The mixed head kept the full code trajectory and first differed at
index 23 on the story. Each changed head was checked against its own
frozen logits for timing. Self-replay only establishes repeatability.

The mixed head scored 3518/3733 top-1 with KL 0.02637275. Against
Q4_K_M the KL change was +0.444 percent with a 95 percent prompt
bootstrap interval of [−2.078, +2.904] percent. The first 16 prompts
suggested a 1.678 percent KL reduction, but the remaining 48 gave a
1.064 percent increase. On these 48 prompts the mixed head retained
2652/2826 decisions versus 2649/2826 for native. There is no reliable
quality advantage for either replacement head. Keep the native Q6_K
output and leave both fusions opt-in.

The producer tests check the actual pipelines, guard regions, alias
rejection and exact FP32 results against standalone kernels. Strict
Q4_K_M session replay passed. All 69 BF16 diagnostic files matched
across the reference and fused builds. Head tests check every output
row against the native Q6_K prefix or another Q4_K decoder, including
the four-row suffix boundary. Invalid payload hashes and an empty
suffix fail installation.

### Focused reproduction

Use the existing bridge link flags, the BF16 and Q4_K_M model paths,
an installed GGML library and the frozen Six selection. Export
`DORY2_GGML_LIBRARY`, `DORY2_SIX_DIR` and `DORY2_HEAD_Q4`. Use a fresh
directory for each sidecar. Run Metal checks sequentially on an idle GPU.

```sh
s=scripts/dory2_reference
flags=(-Ddory2_first_sparse6 -Ddory2_plane_sparse6 -Ddory2_packed_q6)
producers=(-Ddory2_producer_residual -Ddory2_producer_sparse)
DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 300 19000 spec \
  --release "${flags[@]}" "${producers[@]}" \
  spec/dory2_producer_residual_metal_spec.cr --link-flags "$LINK"
python3 -B "$s/head_q4_pack_test.py"
python3 -B "$s/head_q4_pack.py" pack --bf16 "$DORY2_GGUF" \
  --native "$DORY2_Q4_GGUF" --library "$DORY2_GGML_LIBRARY" \
  --importance gamma2 --out-dir "$DORY2_HEAD_Q4"
DORY2_GPU_TESTS=1 DORY2_HEAD_Q6_ROWS=65536 \
  scripts/run_safe.sh "$(command -v crystal)" 300 19000 spec \
  --release "${flags[@]}" -Ddory2_head_q4_trial \
  "$s/head_q4_trial_metal_spec.cr" --link-flags "$LINK"
```

## Sensitivity-selected vocabulary rows on M2 Max

The opt-in indexed head keeps the frozen eight-matrix Six body, the
original GGUF Q6_K rows and the gamma-squared BF16-derived Q4_K sidecar
from the split-head experiment. It changes which token IDs receive
Q6_K at a fixed row budget. The order is frozen before generation.
The normal runtime and the strict and batched projection paths retain
the original head.

### Calibration and counterexamples

Use disjoint teacher-forced captures with the native Six head and the
all-Q4_K head. Both see the same BF16 continuation even after a greedy
disagreement. With logits `z6` and `z4`, let `p6 = softmax(z6)` and
`d = z4 - z6`. The score of a row is the sum over calibration positions
of `p6 * (expm1(d) - d)`. For a set of rows assigned to Q4_K, the
log-normalizer change is `log1p(sum(p6 * expm1(d)))` over that set.
Subtracting `sum(p6 * d)` and applying `log1p(x) <= x` gives the sum of
row scores as an upper bound on KL from Six to the hybrid. This bound
applies to the captured inputs. BF16 KL is a separate measurement.

Sixteen new prompts supplied 978 positions. In two prompt-disjoint
folds of 489 positions each, unconstrained selection by signed BF16 KL
marginals at 65536 Q6_K rows raised cross-fitted BF16 KL from 0.029864
to 0.031201. Unrestricted selection by the Six bound gave 0.030331.
The two folds' Q6_K sets had Jaccard similarity 0.449 for that bound.
We limited the experiment to 2048 strict improvements over the fixed
prefix, evicting the lowest-scoring prefix rows for the highest-scoring
suffix rows, with ascending token ID for ties. At 65536 and 32768 rows
this still raised cross-fitted KL from 0.029864 to 0.029992 and from
0.030406 to 0.030508. Both budgets were frozen before the four
evaluation panels.

For 32768 rows, the exact summed Six-to-hybrid KL was 0.116360 against
a bound of 0.116410, down from a fixed-prefix bound of 2.525097.
The promoted rows contained the BF16 top token on 111/978 calibration
positions and 58/3733 evaluation positions. This coverage diagnostic
does not measure agreement or account for changes in competing logits.

### Projection and verification

The loader checks the selection, GGUF, Q4_K tensor and order hashes.
It requires a bijection of 131072 IDs with two strictly increasing
segments and a Q6_K count divisible by four in [4, 131068]. It packs
the selected rows once. Two Metal dispatches read contiguous weights
and write directly to logical IDs without a separate gather. The ID
array adds 524288 bytes to the indexed layout. The weight byte counts
below exclude IDs. The base GGUF remains mapped alongside the overlay.
The byte counts describe logical payloads. Physical DRAM traffic and
resident memory savings were not measured.

Both budgets matched an independent reconstruction from the two full
heads on all 128188416 FP32 logits per budget across 978 positions.
The greedy IDs matched Six on those positions. Both kept all 161
greedy predictions on the code prompt and first diverged from Six
at zero-based prediction 23 on the story. The two-prompt replay
compares each hybrid with its own snapshot. The ordinary Six build
matched the frozen Six logits on all 42205184 values. On-device tests
covered sliced output and ID buffers, sentinel values and alias
rejection. Six malformed mappings failed before scoring.

### Free generation and held-out quality

Each variant ran in two separate processes with one warmup and three
160-step repeats per process on the same 50-token code prompt, with
drafting disabled. Each launch and timed repeat required three idle
GPU samples at or below 10 percent. The table uses the fastest repeat
with active frequency at least 1370 MHz, clock coverage at least
70 percent and GPU activity at least 70 percent. Two of 36 repeats
were below the frequency threshold. Quality uses the same 64 BF16
teacher prompts and 3733 positions for every row. The Six quality
reference comes from the frozen evaluation logs.

| Head and body | Weight bytes/step | Best tok/s | Active MHz | BF16 top-1 matches | Mean BF16 KL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q4_K_M with native Q6_K output | 330301440 | 88.108 | 1390.56 | 3519 | 0.02625625 |
| Six with native Q6_K output | 330301440 | 85.931 | 1381.29 | 3519 | 0.02585461 |
| Six with first 65536 Q6_K | 278396928 | 87.074 | 1397.81 | 3518 | 0.02637275 |
| Six with selected 65536 Q6_K | 278396928 | 86.863 | 1385.08 | 3518 | 0.02626252 |
| Six with first 32768 Q6_K | 252444672 | 86.817 | 1389.26 | 3520 | 0.02640832 |
| Six with selected 32768 Q6_K | 252444672 | 87.649 | 1395.66 | 3520 | 0.02625395 |

At equal weight budgets, selection lowered mean BF16 KL by 0.418%
at 65536 rows and 0.585% at 32768 rows. The paired 20000-draw
prompt-bootstrap 95% intervals for the signed changes were
[−0.886%, −0.022%] and [−1.113%, −0.072%]. Top-1 counts did not change
relative to the fixed prefixes. The intervals are exploratory and
unadjusted for comparisons across budgets. These panels have been
used in earlier experiments.

Relative to Q4_K_M the selected 32768-row head changed mean KL by
−0.009% [−2.484%, +2.384%]. It won on 27 of 64 prompts and increased
logit RMS error from 0.433651 to 0.467703. The selected 65536-row
head changed KL by +0.024% [−2.386%, +2.375%]. Neither establishes a
quality advantage. The 32768-row selected and fixed heads reversed
speed order between series (87.649 vs 86.361, then 86.223 vs 86.817).
The fastest selected run still needed 0.298 ms less per token to
reach 90 tok/s. Keep the default unchanged. Recalibrate for any
change in body, weights or quantizer and retest on new prompts
before considering promotion.

### Focused reproduction

Use the model, link flags, gamma-squared sidecar and frozen Six
selection from the preceding experiment. Set `work` to a fresh
directory containing calibration prompts in `prompts/*.ids`. Set
`eval_root` to the root of the four existing evaluation panels. Keep
`DORY2_HEAD_Q4`, `DORY2_SIX_DIR` and the GGUF paths exported.
Run GPU jobs one at a time on an idle device.

```sh
s=scripts/dory2_reference
flags=(-Ddory2_first_sparse6 -Ddory2_plane_sparse6 -Ddory2_packed_q6)
capture=(-Ddory2_head_calibration -Dv_trial)
python3 -B "$s/head_sensitivity_test.py"
scripts/run_safe.sh "$(command -v crystal)" 300 9000 build --release \
  "${flags[@]}" "${capture[@]}" "$s/gdp_v_screen.cr" \
  --link-flags "$LINK" -o "$work/screen6"
scripts/run_safe.sh "$(command -v crystal)" 300 9000 build --release \
  "${flags[@]}" "${capture[@]}" -Ddory2_head_q4_trial \
  "$s/gdp_v_screen.cr" --link-flags "$LINK" -o "$work/screen4"
unset DORY2_HEAD_CALIBRATION
scripts/run_safe.sh "$work/screen6" 1200 16384 bf16 \
  "$work/teacher" 64 "$work"/prompts/*.ids
DORY2_HEAD_CALIBRATION="$work/q6" scripts/run_safe.sh "$work/screen6" \
  1200 16384 six "$work/teacher" 64 "$DORY2_SIX_DIR" "$work"/prompts/*.ids
DORY2_HEAD_CALIBRATION="$work/q4" DORY2_HEAD_Q6_ROWS=0 \
  scripts/run_safe.sh "$work/screen4" 1200 16384 six \
  "$work/teacher" 64 "$DORY2_SIX_DIR" "$work"/prompts/*.ids
for k in 65536 32768; do
  export DORY2_HEAD_ORDER="$work/order-$k" DORY2_HEAD_Q6_ROWS="$k"
  python3 -B "$s/head_sensitivity.py" --teacher-dir "$work/teacher" \
    --q6-dir "$work/q6" --q4-dir "$work/q4" --selection "$DORY2_SIX_DIR/selection.json" \
    --heldout-dir "$eval_root/quality/refs" --heldout-dir "$eval_root/fresh/refs" \
    --heldout-dir "$eval_root/heldout/refs" --heldout-dir "$eval_root/unseen/refs" \
    --q4-head "$DORY2_HEAD_Q4/output.q4k" --base-gguf "$DORY2_Q4_GGUF" \
    --output-dir "$DORY2_HEAD_ORDER" --prefix "$k" --max-swaps 2048
  DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 300 19000 spec \
    --release "${flags[@]}" -Ddory2_head_q4_trial -Ddory2_adaptive_head \
    "$s/head_indexed_spec.cr" --link-flags "$LINK"
done
```

## Expanding calibration at 16384 Q6_K output rows on M2 Max

This experiment asks whether a wider range of calibration prompts can
compensate for halving the indexed head's Q6_K budget. Both selections
start with IDs 0 through 16383 and allow 2048 strict exchanges. The
original uses 16 prompts (978 positions). The expanded selection adds
48 prompts (3025 positions) spanning additional languages, specialized
vocabulary, mathematics and code. The swap rule, Six body and gamma-squared
Q4_K weights are fixed. Order selection uses only the two calibration
heads. BF16 drives the shared continuations and measures error.

The new `--extra-calibration` argument accepts an additional set of
teacher, Q6_K and Q4_K capture directories. Repeat it for more sets.
The scorer checks the three filename sets within each panel, rejects
duplicate names and prompt digests across calibration panels and
checks every calibration digest against every evaluation panel. A
global filename sort fixes accumulation order. Single-panel selection
on the original captures reproduced all three output files from
`a6c2a04cfd6f` byte for byte. The final importer reproduced the exact
token IDs used for the 64 calibration and 16 new evaluation prompts.
All 144 tokenized prompts including the older 64 evaluation inputs
were distinct.

### What changed in the selected rows

Both selectors used all 2048 exchanges. An independent streaming
calculation checked every triplet hash, exchange, positive improvement
and order byte. The sets of admitted rows shared 713 IDs and the
evictions shared 1095 IDs. Of the rows evicted, 671 and 538 respectively
had IDs below 4096. No evicted score was zero. On the 4003 calibration
positions the expanded mapping assigned Q6_K to the BF16 greedy token
3958 times, up from 3457 with the original mapping. Across the 4757
evaluation positions that count moved from 4063 to 4046. On the 1024
new positions it moved from 872 to 881. This counts precision assignments
for one ID per position. KL also measures changes to competing logits.

On the 4003 calibration positions the summed Six-to-hybrid KL for the
expanded order was 0.964665 against the bound of 0.969806. The fixed
prefix bound was 17.854420. Reconstructing both mappings from the same
Q6_K and Q4_K captures gave the following mean KL to BF16. Only the
original selection had no exposure to the additional 48 prompts.

| Calibration inputs | Fixed prefix | Original selection | Expanded selection |
| --- | ---: | ---: | ---: |
| Seed, 978 positions | 0.03045380 | 0.02989096 | 0.03001753 |
| Additional, 3025 positions | 0.03247732 | 0.03239847 | 0.03126577 |
| All, 4003 positions | 0.03198294 | 0.03178585 | 0.03096081 |

For each order a separate Metal run on the 978 seed positions matched
the reconstruction bit for bit on all 128188416 FP32 values. All four
split heads passed their on-device projection test and reproduced their
own 42205184 free-generation logits across two prompts. The native-head
Six build also matched its frozen reference. The 161 code tokens matched
Six for every split head. On the story, the original 16384-row order and
the earlier 32768-row order first diverged at zero-based index 23. The
fixed 16384-row prefix and the expanded order diverged at index 18.

### Free generation and held-out quality

Reducing the Q6_K share from 25% to 12.5% removes 12976128 bytes from
the logical weight payload per output projection. Each indexed head
has a separate 524288-byte ID table. The counts below exclude that
table and do not measure physical memory traffic.

We used the preceding 50-token code prompt, two passes, no draft, one
warmup and three 160-step repeats per process. Each variant ran once in
each of two sweeps with the variant order reversed. Each launch and
timed repeat required three GPU readings at or below 10%. We report
the fastest wall-clock repeat with active frequency at least 1370 MHz
and at least 70% each for GPU activity and clock coverage.
The reverse Q4_K_M series and its first two replacement series had
no qualifying repeat. All nine measurements were below 1370 MHz.
A final Q4_K_M series after 40 seconds of GPU rest also missed the
clock threshold on all three repeats. This leaves 27 eligible timings
out of 45 overall and 3 of 15 for Q4_K_M, all from the first sweep.
The comparison against stock has only one qualifying series.

| Model and output head | Weight bytes | Best tok/s | Active MHz | Top-1 / 4757 | Mean KL | Logit RMS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q4_K_M | 330301440 | 87.159 | 1398.00 | 4471 | 0.02626214 | 0.435589 |
| Six, native Q6_K | 330301440 | 85.171 | 1388.64 | 4473 | 0.02590475 | 0.433394 |
| Six, selected 25% | 252444672 | 87.868 | 1398.00 | 4474 | 0.02627391 | 0.470703 |
| Six, fixed 12.5% | 239468544 | 87.118 | 1398.00 | 4465 | 0.02691459 | 0.476754 |
| Six, 12.5% from 16 prompts | 239468544 | 87.245 | 1385.52 | 4471 | 0.02667001 | 0.476544 |
| Six, 12.5% from 64 prompts | 239468544 | 87.939 | 1379.17 | 4467 | 0.02674998 | 0.476557 |

The quality columns compare all logits against BF16 on the same
teacher-forced prefixes. Top-1 counts positions with the same greedy
ID. The 64 previous evaluation prompts contributed 3733 positions.
We reused their checked Q4_K_M, native-head Six and 25% references
and ran all three 12.5% heads on those prompts. All six variants ran
on 16 new English explanatory prompts (1024 positions). Neither
evaluation set contributed to row selection.

Resampling whole prompts in pairs across variants (20000 draws) gave
the following relative changes in position-weighted mean KL for the
expanded selection. Intervals are exploratory 95% percentiles without
multiple-comparison correction. Negative changes favor the expanded
selection.

| Comparison | Earlier 64 | New 16 | All 80 [interval] | Lower on |
| --- | ---: | ---: | ---: | ---: |
| Fixed 12.5% | −0.085% | −2.491% | −0.612% [−1.168%, −0.060%] | 46/80 |
| Original 12.5% | +0.708% | −1.166% | +0.300% [−0.289%, +0.910%] | 40/80 |
| Selected 25% | +1.956% | +1.289% | +1.812% [+1.082%, +2.608%] | 24/80 |
| Q4_K_M | +1.947% | +1.532% | +1.858% [−0.489%, +4.177%] | 29/80 |

The gain over a fixed prefix is concentrated in the new panel. On
those 16 prompts the expanded and stock models each matched 952 of
1024 BF16 choices, yet the expanded model had lower KL on just five
prompts. The larger calibration set did improve the fit on its own
inputs. It did not establish a transferable improvement over the
original selection or an advantage over Q4_K_M.

The best expanded run beat the best 25% run by 0.071 tok/s. Their
order reversed in the second sweep (86.243 vs 86.968 tok/s). Saving
12.375 MiB per projection did not establish a repeatable speedup.
At 11.371521 ms per token the fastest expanded run still needs to
save 0.260409 ms to reach 90 tok/s. The union of measured GPU
intervals covers 11.288460 ms per token (99.27% of elapsed time).
Even removing all uncovered time while holding those intervals fixed
would give 88.59 tok/s. These timings do not measure execution unit
occupancy. At least 0.177 ms of GPU time must also be saved
under that assumption.

Keep the current defaults. A separate experiment could fit the Q4_K
payload using the observed second moments of `result_norm` in
`collect_activations.cr`. Hold the row order and body fixed to isolate
that change from the choice of Q6_K rows.

### Reproducing the additional calibration panel

Use the preceding build commands for `screen6` and `screen4`, the
corresponding exported GGUF paths, `LINK`, `DORY2_SIX_DIR` and
`DORY2_HEAD_Q4`. Set `run` to a fresh directory and `eval_root` to
the same four frozen evaluation panels. The following Bash commands
rebuild both calibration panels and the new BF16 evaluation panel.
The seed captures can also be reused after checking the prompt, model,
body and head hashes. Run one GPU command at a time on an idle device.

```sh
s=scripts/dory2_reference
unset DORY2_HEAD_ORDER DORY2_HEAD_Q6_ROWS DORY2_HEAD_CALIBRATION
scripts/run_safe.sh "$(command -v crystal)" 240 4800 build \
  "$s/head_prompts.cr" -o "$run/head_prompts" --link-flags "$LINK"
for panel in seed extra novel; do
  d="$run/$panel"
  mkdir "$d"
  scripts/run_safe.sh "$run/head_prompts" 90 4500 \
    "$s/head_prompts/$panel.json" "$d/prompts"
  scripts/run_safe.sh "$work/screen6" 1200 22000 bf16 \
    "$d/teacher" 64 "$d"/prompts/*.ids
  if [[ $panel == novel ]]; then continue; fi
  DORY2_HEAD_CALIBRATION="$d/q6" scripts/run_safe.sh "$work/screen6" \
    1200 16384 six "$d/teacher" 64 "$DORY2_SIX_DIR" "$d"/prompts/*.ids
  DORY2_HEAD_CALIBRATION="$d/q4" DORY2_HEAD_Q6_ROWS=0 \
    scripts/run_safe.sh "$work/screen4" 1200 16384 six \
    "$d/teacher" 64 "$DORY2_SIX_DIR" "$d"/prompts/*.ids
done
held=(--heldout-dir "$run/novel/teacher")
for panel in quality fresh heldout unseen; do
  held+=(--heldout-dir "$eval_root/$panel/refs")
done
extra=()
for arm in original expanded; do
  if [[ $arm == expanded ]]; then
    extra=(--extra-calibration "$run/extra/teacher" "$run/extra/q6" "$run/extra/q4")
  fi
  python3 -B "$s/head_sensitivity.py" --teacher-dir "$run/seed/teacher" \
    --q6-dir "$run/seed/q6" --q4-dir "$run/seed/q4" "${extra[@]}" "${held[@]}" \
    --selection "$DORY2_SIX_DIR/selection.json" --q4-head "$DORY2_HEAD_Q4/output.q4k" \
    --base-gguf "$DORY2_Q4_GGUF" --prefix 16384 --max-swaps 2048 \
    --output-dir "$run/$arm"
done
```

Use `DORY2_HEAD_Q6_ROWS=16384` and `DORY2_HEAD_ORDER="$run/$arm"`
with the indexed binary. Unset the calibration output variable for
evaluation and timing. The fixed control uses the non-indexed split
head with the same budget. Refit the orders whenever the quantizer,
checkpoint, Six body or calibration inputs change.

## Calibrating the Q4_K output head with measured result_norm inputs

The output projection sees a highly nonuniform input. The static
`output_norm.weight²` control only captures the scale learned by the
normalization layer. Use `head_moments.cr` to collect the vectors that
actually reach `output.weight`. The hook is confined to the collector.
It copies the same FP32 view as `result_norm` in `metal/session.cr` into
a shared buffer immediately before projection. Generation uses the
existing Metal kernels without tracing or a draft.

The 16 original and 48 additional calibration prompts from the previous
experiment supplied 4,003 BF16 teacher positions. Each first row follows
the batched prompt. Each subsequent row consumes the previous BF16
greedy token. The collector requires the expected prompt hash, teacher
extent, position, one projection visit per row, token, EOS boundary and
bitwise agreement of all 524,681,216 FP32 logits. It records prompt and
teacher digests, a per-prompt hash of the vectors, and the source GGUF
digest. An independent CPU reduction of the 49,188,864 captured bytes
reproduced all 3,072 Float64 energies. No calibration token sequence
matched any of the 80 evaluation prompts. All five evaluation panels
were already used in the preceding experiment.

For channel `j`, let `E[j] = sum_t result_norm[t,j]²`. Pack the BF16
weights directly with libggml's Q4_K quantizer and the Float32 importance
vector `max(1e-8, d + (1 - d) * E[j] / mean(E))`. The mean is across
channels. The two settings use the measured distribution (`d=0`) and
a half-weight uniform prior (`d=0.5`). Both retain the original Q4_K
row stride of 1,728 bytes. The manifest records the moments and vector
hashes, count, damping and source model. The existing `none` and
`gamma2` modes retain their behavior.

Channels 1913 and 741 account for 30.74% of the captured energy. The top
32 account for 49.60%. Pearson correlation between the energy and
`output_norm.weight²` is 0.192. These statistics describe this calibration
set. They do not measure downstream quality.

| Head | Mean squared weight error | Diagonal logit MSE estimate | First-position logit MSE |
| --- | ---: | ---: | ---: |
| Native Q6_K | 1.0291e-7 | 0.002754 | 0.003418 |
| Q4_K, gamma² | 1.6366e-6 | 0.042593 | 0.037367 |
| Q4_K, d=0 | 1.7117e-6 | 0.023086 | 0.022558 |
| Q4_K, d=0.5 | 1.6415e-6 | 0.024184 | 0.023950 |

The diagonal estimate weights squared reconstruction errors by the
measured per-channel second moments, ignoring cross terms. The last
column evaluates `(W_candidate - W_BF16) x` on the first vector of each
of the 64 calibration prompts, averaged over the full vocabulary.
Measured importance at zero damping increased ordinary weight error,
yet reduced this logit error by 39.6% relative to gamma².

A CPU check on those 64 first rows tested adding FP16 weight residuals
on the most energetic input columns. Each ranking excluded that prompt.
The Q4_K fit itself still used all 64. With zero damping, mean head-only
KL went from 0.003711 to 0.003915 for 32 columns (29/64 lower), and to
0.003467 for 64 columns. Original Q6_K gave 0.000437. This calibration
diagnostic gives little support for shipping a separate correction kernel.

### Full graph comparison

All five new runs keep the same eight G32 Six matrices and both Dory
passes. The all-Q4_K gamma² run isolates the effect of measuring the
input. For the two hybrid controls `head_fixed_order.py` verifies and
copies the preceding gamma² permutations byte for byte, changing only
the Q4_K payload digest in each order manifest. The paired comparison
therefore holds each protected vocabulary set fixed. These are controls
for the old orders. A new row sensitivity fit would be a separate test.

A full Q4_K head requests 226,492,416 weight bytes per decode step,
99 MiB less than the original 330,301,440. The 16,384- and 32,768-row
Q6_K variants request 239,468,544 and 252,444,672 weight bytes plus
524,288 bytes of row IDs each. These are logical payloads. The hybrid
test harness retains both source matrices in memory.

Compare on 4,757 teacher-forced positions, pooling by position and
resampling paired prompts 20,000 times. KL is measured from BF16 to
the candidate. Lower KL and RMS are better. Top-1 counts measure
agreement with the BF16 greedy token. The stock, original Six, lean
and wide quality records are verified copies of the previous controls.
All other quality scores are new. The intervals are descriptive and
unadjusted for testing several variants.

| Head and body | Top-1 matches / 4,757 | KL (nats) | RMS | KL change vs stock, 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Stock Q4_K_M | 4,471 | 0.02626214 | 0.435589 | reference |
| Six, original Q6_K | 4,473 | 0.02590475 | 0.433394 | -1.36% [-3.54, +0.77] |
| Q4_K, gamma² | 4,423 | 0.02985264 | 0.482314 | +13.67% [+10.11, +17.35] |
| Q4_K, d=0 | 4,445 | 0.02826051 | 0.453831 | +7.61% [+4.22, +10.83] |
| Q4_K, d=0.5 | 4,446 | 0.02814002 | 0.455545 | +7.15% [+4.14, +10.17] |
| 25% Q6_K, gamma² | 4,474 | 0.02627391 | 0.470703 | +0.04% [-2.06, +2.11] |
| 25% Q6_K, d=0 | 4,474 | 0.02626750 | 0.448529 | +0.02% [-2.35, +2.30] |
| 12.5% Q6_K, gamma² | 4,467 | 0.02674998 | 0.476557 | +1.86% [-0.49, +4.18] |
| 12.5% Q6_K, d=0 | 4,472 | 0.02647813 | 0.451118 | +0.82% [-1.72, +3.24] |

Against the all-Q4_K gamma² control the measured and damped heads
reduced KL by 5.33% [3.37, 7.35] and 5.74% [4.14, 7.37] respectively.
The difference between the two empirical fits was small. For damping
relative to zero damping the KL change was −0.43% [−1.56, +0.76].
Both all-Q4_K heads still lost to stock on KL and top-1.

Keeping 32,768 Q6_K rows brought top-1 to 4,474 matches, three more
than stock (difference +0.063 percentage points [−0.250, +0.371]).
KL was 0.0204% higher and RMS was 2.97% higher. Against the same row
set using gamma², agreement was unchanged and RMS fell by 4.71%,
but the KL change was just −0.0244% [−0.77, +0.71].

With 16,384 Q6_K rows, changing only the importance vector recovered
five more top-1 matches than gamma². KL fell by 1.02% [0.08, 2.10]
and RMS fell by 5.34%. Against stock the resulting KL was 0.82%
higher, with one more top-1 match. Neither hybrid established higher
quality than stock. The old Q6_K sets were fitted against gamma².
Refitting them against the new payload on calibration data is a separate
hypothesis and needs a fresh evaluation set.

### Free generation and timing

Each candidate reproduced its own 161 full vocabulary rows bit for bit
on code and story in a separate Metal replay (42,205,184 FP32 logits
per head). This tests determinism and routing. Across different heads
the trajectories changed. The first differing zero-based code/story
positions versus Six with the original Q6_K head were 33/18 for gamma²,
60/18 for measured Q4_K and 122/18 for damped Q4_K. The 25% and 12.5%
hybrids matched all 161 code tokens and first differed on story at 66
and 18 respectively.

Use one process per arm on M2 Max, one warmup and three timed 160-step
greedy continuations of the same code prompt per series. Require three
GPU utilization readings at or below 10% before launch and before each
timed repeat, with no CPU utilization gate. Reconstruct active MHz
from powermetrics residency. Admit only valid windows with at least
1,370 MHz, 70% telemetry coverage and 70% GPU utilization. Report the
fastest eligible wall-clock repeat for each arm, excluding the prompt.
The timings include both passes and no drafting. These are best observed
runs on one prompt, with arm-specific token streams.

| Free code generation | Eligible / timed | Peak tokens/s | Active MHz | GPU busy | Telemetry coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock Q4_K_M | 1 / 9 | 86.470 | 1385.80 | 100.00% | 94.73% |
| Q4_K, gamma² | 3 / 12 | 87.176 | 1386.44 | 100.00% | 95.73% |
| Q4_K, d=0 | 3 / 12 | 85.568 | 1383.90 | 100.00% | 88.53% |
| Q4_K, d=0.5 | 2 / 12 | 87.406 | 1398.00 | 100.00% | 90.28% |
| 25% Q6_K, d=0 | 3 / 6 | 86.669 | 1395.10 | 100.00% | 95.43% |
| 12.5% Q6_K, d=0 | 1 / 6 | 84.187 | 1386.98 | 97.43% | 91.96% |

Run two sweeps in opposite order within each group, then up to two
additional series for arms without a qualifying repeat. Repeat the
gamma² control once more because GPU command intervals covered only
85.55% of its sole qualifying wall-clock window. Keep that observation
in the pool. The extra series raised its measured peak from 73.903 to
87.176 tokens/s. The stock control has only one qualifying repeat.

The damped head peaked at 87.406 tokens/s, 0.231 ahead of gamma² at
11.56 MHz higher active frequency. Both use identical matrix dimensions,
packing density and Metal code. The different clocks, trajectories and
small eligible samples preclude attributing that gap to the new weights.
At the fastest point the GPU command intervals covered 99.07% of the
11.441 ms/token wall time. Eliminating every gap with unchanged command
durations would yield 88.23 tokens/s. Even then the graph would need to
save another 0.224 ms of GPU time per token to reach 90.

Keep the measured importance and fixed-order comparisons opt-in.
None cleared both the speed and quality targets. The next experiment
should fit the native Q4_K FFN and GDP projections using their own
activation traces, then compare the original Q6_K head with the
empirical alternatives on each fixed body and on fresh prompts.

The validation run passed 30 Python tests, 30 Crystal CPU examples and
five Metal head checks. The collector rejected duplicate prompts,
mismatched teacher files, truncated rows and invalid token IDs before
loading the model. The audit found no overlaps among 60 recorded driver
processes or among 76 warmup and timed intervals.

### Reproducing the calibration

Run from the repository root with the BF16 and Q4_K_M GGUF paths,
the local libggml library, Metal bridge link flags, Six selection
directory and fresh output directory set as in the preceding experiments.
`seed` and `extra` point to the two calibration sets. Each contains
`prompts/*.ids` and the corresponding `teacher/*.ids.bfrows` produced
by the BF16 screen. The following commands use Bash.

```bash
set -euo pipefail
s=scripts/dory2_reference
scripts/run_safe.sh "$(command -v crystal)" 300 9000 build --release \
  "$s/head_moments.cr" --link-flags "$LINK" -o "$run/head_moments"
pairs=()
for panel in "$seed" "$extra"; do
  for ids in "$panel"/prompts/*.ids; do
    pairs+=("$ids" "$panel/teacher/$(basename "$ids").bfrows")
  done
done
scripts/run_safe.sh "$run/head_moments" 1200 22000 \
  "$DORY2_GGUF" "$run/empirical" "${pairs[@]}"
for d in 0 5; do
  python3 -B "$s/head_q4_pack.py" pack --bf16 "$DORY2_GGUF" \
    --native "$DORY2_Q4_GGUF" --library "$DORY2_GGML_LIBRARY" \
    --importance result_norm --moments "$run/empirical/moments.json" \
    --damping "0.$d" --out-dir "$run/d$d"
done
for order in lean wide; do
  python3 -B "$s/head_fixed_order.py" --original "$prior/$order" \
    --replacement "$run/d0" --selection "$DORY2_SIX_DIR/selection.json" \
    --destination "$run/$order"
done
python3 -B "$s/head_q4_pack_test.py"
python3 -B "$s/head_fixed_order_test.py"
python3 -B "$s/head_sensitivity_test.py"
```

For the all-Q4_K test use the existing split-head build with
`DORY2_HEAD_Q4="$run/d0"` or `"$run/d5"`, `DORY2_HEAD_Q6_ROWS=0` and
no order. For each indexed control use `"$run/d0"` and the rebound
order directory with the matching Q6_K count. Unset
`DORY2_HEAD_CALIBRATION` during scoring and timing. Recollect the
moments if the BF16 model, prompt policy, input trace or execution
path changes. Repeat the evaluation and timing when the payload,
row order, body, hardware or runtime changes.

## Refit the native Q4_K FFN and GDP tensors from two-pass activations

The standalone `body_moments.cr` collector replays 64 BF16 calibration
prompts and their greedy continuations. For the first prediction it
samples the last prompt row, then one row per teacher-forced step. It
checks each token and all 131,072 FP32 logits against the supplied
teacher, rejects rows after EOS and checks the number of visits per
physical layer. The hooks copy live inputs before scratch reuse. They
are compiled only into the collector.

Count the common GDP input once for Q/K/V, gate, alpha and beta. Capture
the input of the GDP output projection separately. Likewise, capture FFN
up and the actual input of FFN down separately. Each of the 4,003 rows
has 134 logical inputs across 92 physical input families. Of these, 42
have two visits. The median relative L2 difference between their
channel-energy vectors was 0.310, using the first visit as denominator.
Keep both vectors and pool the squared activations for the single set of
weights shared by both visits. The output-normalization inputs reproduced
the preceding head experiment byte for byte.

The activation quantizer accepts both the old flat map and the new
capture. With a capture it checks the BF16 file digest, prompt identities
and row totals, visit counts, widths and pooled energies. The fitting
rule is unchanged. Start from BF16, use the GGML Q4_K encoder with
importance `0.5 + 0.5 * energy / mean(energy)`, then keep the incumbent
144-byte block unless the candidate strictly reduces weighted squared
weight error. This diagonal approximation omits channel correlations
and downstream error amplification.

The 2,693,927,648-byte GGUF retained its layout and size. Of 7,749,120
blocks, 7,299,338 changed across 23 FFN up, six FFN down and 148 GDP
matrices. The other 1,578,054,368 bytes matched stock, including the Q6_K
tensors, attention, embeddings and original vocabulary head. The two
drivers (Crystal and a separate NumPy audit implementation) used the
same libggml-base 1.3.0 encoder and produced identical files, SHA-256
`8167e07d3315270e1a747fdf4448ecb6273462887624fc4943298388a5af67ed`.
A separate decoder sampled 25,740 blocks across every matrix. Weighted
error decreased for 24,146 and never increased in the sample. Pin the
encoder as well as the source GGUFs. A legacy calibration reproduced
its original file with the historical library but produced a different
file with 1.3.0.

### Controls and quality checks

Use two passes, per-loop state and no drafting. The stock reference
uses the native Q4_K_M file. The packed control uses that same file
with `-Ddory2_first_sparse6 -Ddory2_plane_sparse6 -Ddory2_packed_q6`.
There is no G32 replacement. The refitted file uses the same packed
path. A separate experimental arm adds the measured Q4_K head with
damping 0.5 from the preceding experiment. This last arm attaches a
sidecar after verifying the body, parent and original head identities.
The published body file still contains the original Q6_K head.

Compare logits on identical BF16 greedy prefixes. The earlier 80 prompts
were used in previous experiments. Report the 24 new prompts separately.
The packed control and the stock path produced identical logged scores
on the 24 new and 16 most recent prior prompts. Bootstrap 20,000 paired
samples of whole prompts, retaining all the rows in each sampled prompt.
KL is measured from the BF16 distribution to the candidate. Top-1 counts
agreement with the BF16 winner. Neither metric labels an answer correct.

The sequential ablation on 1,357 new positions gave the following
incremental changes. Each row starts from the preceding configuration.

| Change | Matrices added | KL change (95% interval) | BF16 top-1 matches |
| --- | ---: | ---: | ---: |
| Stock | 0 | baseline | 1,278 |
| Refit FFN up | 23 | -12.71% [-20.90, -3.15] | 1,282 |
| Add FFN down | 6 | -1.47% [-3.60, +1.14] | 1,278 |
| Add GDP | 148 | -16.02% [-27.08, -7.21] | 1,290 |

The full refit reduced KL by 27.77% [17.10, 40.30] and logit RMS error
by 13.69% on the new prompts. It lowered KL on 20 of 24 prompts.
The top-1 change was +0.884 percentage points [-0.160, +1.965].
Of 50 changed winners, 29 recovered a BF16 winner, 17 lost one and four
switched between two non-teacher tokens. The FFN down increment on its
own lost four matches. The ordering matters for interpreting this test.

To test whether FFN down should be skipped, restore its six original
tensors while keeping the 171 refitted FFN up and GDP matrices.
This comparison was selected after inspecting the first ablation.

| Dropping the FFN down refit | Change in matches | KL change (95% interval) |
| --- | ---: | ---: |
| 24 new prompts | +0 | +1.87% [-0.83, +3.95] |
| 16 prior prompts | -2 | +0.22% [-2.06, +2.42] |

| Evaluation set | BF16 matches / rows | Mean KL | Logit RMS error | KL change vs stock (95% interval) |
| --- | ---: | ---: | ---: | ---: |
| New, stock | 1,278 / 1,357 | 0.02943005 | 0.458682 | baseline |
| New, refit | 1,290 / 1,357 | 0.02125772 | 0.395907 | -27.77% [-40.30, -17.10] |
| New, refit with Q4_K head | 1,290 / 1,357 | 0.02371661 | 0.420481 | -19.41% [-33.52, -7.94] |
| Prior, stock | 4,471 / 4,757 | 0.02626214 | 0.435589 | baseline |
| Prior, refit | 4,496 / 4,757 | 0.02066045 | 0.378528 | -21.33% [-26.58, -15.86] |
| Prior, refit with Q4_K head | 4,486 / 4,757 | 0.02295577 | 0.403875 | -12.59% [-18.49, -6.58] |
| Combined, stock | 5,749 / 6,114 | 0.02696525 | 0.440819 | baseline |
| Combined, refit | 5,786 / 6,114 | 0.02079302 | 0.382453 | -22.89% [-27.76, -17.98] |
| Combined, refit with Q4_K head | 5,776 / 6,114 | 0.02312464 | 0.407619 | -14.24% [-19.75, -8.83] |

### Direction of prediction changes

[Bouguerra et al.](https://openreview.net/pdf?id=cxWrTgqwLx) distinguish
changes that fix an incorrect prediction from changes that spoil a
correct prediction. Their Table 12 uses real next-token labels and
confidence features in the language modeling experiment. The supervised
repair in Sections 3 and 7 requires labeled calibration for each pair.
Greedy BF16 continuations alone cannot supply those labels.

On the new positions, the negative top-two logit gap had AUROC 0.957
for predicting disagreement with BF16 after the body refit. The rank at
which the final top-two margin last changed sign had AUROC 0.626.
This second diagnostic uses seven ranks of an uncentered BF16 basis and
only two vocabulary rows. It differs from the paper's centered quantized
basis and full classifier. Switching to the runner-up at the 5% smallest
gaps recovered 33 BF16 matches and lost 33. We did not change decoding.

A separate diagnostic uses 128 automatically labeled questions in four
families with balanced A-D labels. It ranks the four single-token answers
at the first step and records whether the unrestricted winner is a letter.
The logic subset repeats each state with two phrasings. These synthetic
questions do not establish open-ended generation quality.

| Weights | A-D correct | Unrestricted correct letter | BF16 wrong to right | BF16 right to wrong |
| --- | ---: | ---: | ---: | ---: |
| BF16 | 79 | 79 | 0 | 0 |
| Stock with packed kernels | 76 | 74 | 4 | 7 |
| Refit | 75 | 72 | 4 | 8 |
| Refit except FFN down | 76 | 73 | 4 | 7 |
| Refit with Q4_K head | 76 | 73 | 4 | 7 |

Comparing the stock and refitted bodies directly, five restricted
winners changed. One correct answer became incorrect and four incorrect
answers changed to other incorrect answers. For example, removing every
`p` from `pepper` leaves `eer`. Stock preferred this answer to `epper`
by 1.171 logits. The refitted model preferred `epper` by 0.069 logits.
The unrestricted winner changed as well. This is a counterexample to
pointwise preservation, with too few changes for a general ranking.

For a second, offline rank diagnostic, center each quantized model's
128 final features and use its own principal directions. On these same
questions a linear head permits reconstructing the centered A-D score
matrix at rank K as `U_K U_K^T (Z - mean(Z))`, then restoring the mean.
Here U contains the left singular vectors of the centered feature matrix
and Z holds the four measured logits. Track the earliest rank at which
the final winner stays on top. This is a transductive diagnostic.
The few labeled corrections and regressions cannot validate a learned
gate or establish transfer to free generation.

As a countercheck, renormalize each model's logits over A-D only.
Mean KL from the restricted BF16 distribution was 0.067886 for stock.
It increased by 36.27% for FFN up alone, 38.92% for both FFN projections,
20.46% for up plus GDP, 21.76% for the full body and 10.16% with the
experimental head. Relative to stock, the full refit increased B minus A
on 31 of 32 arithmetic prompts by an average of 0.665 logits across all
32. This direction was already present for FFN up alone. This post hoc
slice warrants a separate test with permuted answer choices. It cannot
establish a general bias toward B.

### Free generation and timing

Capture and replay the full vocabulary logits of each packed arm on
the code and story prompts. Each replay matched its own 161 rows of
131,072 FP32 logits byte for byte. Weights can change the generated
prefix, so these comparisons establish repeatability within an arm.

Use separate serialized processes on M2 Max. Require three consecutive
GPU utilization readings at or below 10% before each launch and repeat.
Use one warmup and three measured 160-step greedy runs on the code
prompt per series. Time both passes after prefill. Exclude early EOS,
incorrect token streams, mismatched final logits and unreliable clock
samples. Each eligible window requires at least 1,370 active MHz, 70%
GPU busy and 70% telemetry coverage. Show the fastest eligible wall
time per arm. Do not extrapolate lower-frequency runs.

| Free generation | Eligible / measured | Best tokens/s | Active MHz | GPU busy | Coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock | 2 / 12 | 86.937 | 1393.77 | 100.00% | 89.91% |
| Stock with packed kernels | 3 / 12 | 87.310 | 1398.00 | 100.00% | 95.98% |
| Refit | 5 / 12 | 86.579 | 1386.43 | 100.00% | 95.13% |
| Refit with Q4_K head | 2 / 12 | 89.521 | 1385.38 | 100.00% | 86.90% |

The first stock series was excluded after competing GPU activity resumed.
None of its three windows qualified independently. All four arms retained
12 measured runs each before the clock and utilization filters. These
maxima are separate observations with few eligible runs. They cannot
establish a repeatable wall-time speedup from refitting the body.

The native refit keeps the original weight traffic at fixed access
patterns. The separate Q4_K head reduces logical weight bytes per step
from 330,301,440 to 226,492,416, a saving of 103,809,024 bytes. No physical
DRAM counter was collected. The fastest combined window fell 0.479
tokens/s short of 90. Its 160 steps took 1,787.287 ms, with 1,776.833 ms
inside the union of reported GPU command intervals. Interval coverage
cannot establish arithmetic occupancy or bandwidth utilization.

Retain stock weights by default. The refit improves agreement with the
BF16 distribution on the shared prefixes. The labeled counterexample and
restricted KL regression leave answer quality open. Test the FFN up
contribution on independently labeled, option-permuted prompts before
selecting a refit or a head for deployment.

### Reproducing the native body fit

Use the preceding section's BF16 teacher pairs, fresh output paths and
Metal bridge link flags. Point `DORY2_GGML_LIBRARY` at the offline
encoder. Run the capture on an idle GPU. The quantizer runs on CPU.

```bash
set -euo pipefail
s=scripts/dory2_reference
scripts/run_safe.sh "$(command -v crystal)" 360 10000 build --release --no-debug \
  "$s/body_moments.cr" --link-flags "$LINK" -o "$run/body_moments"
scripts/run_safe.sh "$(command -v crystal)" 360 10000 build --release --no-debug \
  -Dpreview_mt "$s/quantize_activations.cr" \
  --link-flags "$DORY2_GGML_LIBRARY -Wl,-rpath,$(dirname "$DORY2_GGML_LIBRARY")" \
  -o "$run/quantize_activations"
scripts/run_safe.sh "$run/body_moments" 1200 22000 \
  "$DORY2_GGUF" "$run/body" "${pairs[@]}"
CRYSTAL_WORKERS=4 scripts/run_safe.sh "$run/quantize_activations" 1500 15000 \
  "$DORY2_GGUF" "$DORY2_Q4_GGUF" "$run/body/moments.json" \
  "$run/body-fitted.gguf" 0.5
```

Use the new file explicitly as `DORY2_Q4_GGUF` for the body trial. Use
the original file for rollback. Recollect after checkpoint, prompt,
loop, template or capture changes. Repeat scoring and timing after any
change to weights, encoder, Metal kernels or hardware.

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
