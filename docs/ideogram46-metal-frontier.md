# Ideogram 4.6 Dev on Metal

The native route consumes the original FP8 E4M3FN and bitsandbytes NF4 transformer bytes. A Metal threadgroup decodes its weight panel, applies the checkpoint scale and BF16 rounding, and feeds the decoded values to an F32-accumulating SIMD matrix multiply. There is no device-wide expanded weight tensor. NF4 uses the checkpoint's 16-value codebook, its original high-nibble-first order, and one F32 scale per 64 logical weights. Bias is added before the activation rounds to BF16.

## Source pins

| Component | Revision |
| --- | --- |
| [Ideogram upstream](https://github.com/ideogram-oss/ideogram4.6/tree/8d4685de27e2ba222dee8c757842c923f4cbb67d) | `8d4685de27e2ba222dee8c757842c923f4cbb67d` |
| [Ideogram Dev BF16](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) | `3293483fef40536b15b2edbb9696ecb870432493` |
| [Ideogram Dev FP8](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-fp8) | `ba43c51b4e8d93cf5f191205be0aa7b4a4dd4e72` |
| [Ideogram Dev NF4](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-nf4) | `9de727a4a8b9a99fc1af7cabea5eeef5e132f1bf` |
| [Qwen-Image-2.1 components](https://huggingface.co/Qwen/Qwen-Image-2.1) | `790c92633540aa0cb11d9abf19eb46d861714758` |
| [Qwen-Image-2.1 Q4_K_M GGUF](https://huggingface.co/realrebelai/Qwen-Image-2.1_GGUFs) | `8d393b750593a72ee040fe7d40611f479ccee679`, SHA-256 `51998ad7c068ce7d68e233237537900ffe874ab4d5c72e20758f5f18ceb15b8a` |

## Projection and block checks

At 1057 tokens on Apple M2 Max, both official block-zero QKV projections matched the BF16-dequantized FP32 dot-product oracle over all outputs. The BF16 output route had maximum normalized error 0.00312 against the unrounded FP32 output. Timings are three warmed serial command pairs with host submission and wait.

| Official QKV | Weight and quantization bytes | Packed median | Pre-expanded BF16 median |
| --- | ---: | ---: | ---: |
| FP8 | 63,756,288 | 22.85 ms | 16.67 ms |
| NF4 | 35,831,872 | 22.77 ms | 16.70 ms |

Both pre-expanded controls use 127,401,984 weight bytes. The packed route reduces residency on this shape. BF16 split QKV was independently compared to the first real reference activation `[1,1065,4608]`. Every output was finite and within two BF16 ULP.

The full blocks use matching BF16 rounding points for AdaLN, Q/K RMSNorm, three-axis RoPE, residuals, and SwiGLU. The fixture uses 33 text tokens and a 32×32 image grid at the official image position offset. Both attention routes match the respective official checkpoint's first block with relative RMS error under 0.000015. Warmed medians include three alternating-order pairs of full block invocations on M2 Max.

| Official block | Original attention | Tiled attention | Maximum difference versus reference |
| --- | ---: | ---: | ---: |
| FP8 | 171.14 ms | 105.37 ms | 0.00390625 |
| NF4 | 170.09 ms | 105.79 ms | 0.001953125 |

The whole model exposed a residual gate of 54.25 at layer 3. On M2 Max,
Metal's fast `tanh` turned that finite value into NaN across the channel.
The residual kernel clamps its argument to ±8 before taking the hyperbolic
tangent. The correctly rounded BF16 result is already exactly ±1 at those
bounds. The regression tests both signs and the observed threshold-crossing
gate.

## Native packed denoising

The Crystal CLI runs all 34 blocks and the resolution-adjusted 12-step
schedule in Metal. The timestep and DiT activations round at the model's BF16
boundaries. The Euler state stays in F32 on device through all steps, with one
readback of the final image latent. Both official packed snapshots can be
used directly.

| 512×512 photo, same initial F32 latent and BF16 text | Resident checkpoint bytes | 12-step denoising wall |
| --- | ---: | ---: |
| FP8, tiled | 9,289,741,056 | 44.32 s |
| NF4, tiled | 5,682,822,464 | 44.50 s |
| FP8, original attention | 9,289,741,056 | 71.52 s |

The byte counts describe the buffers populated from the transformer
checkpoint, including quantization data and dense BF16 parameters. Timings
are single guarded passes on Apple M2 Max, excluding checkpoint load and
decode. Tiling cuts the matched FP8 run by 38.0%. NF4 reduces resident
transformer checkpoint bytes by 38.8%. The tiled FP8 and NF4 timings differ
by 0.18 seconds in this pair.

```sh
crystal build --release \
  --link-flags="-fuse-ld=/usr/bin/ld $PWD/build/bridge.o -framework Metal -framework Foundation -lc++" \
  scripts/ideogram46_generate_latents.cr -o build/ideogram46-generate-latents
RUN_SAFE_PASSTHROUGH_STDIO=1 scripts/run_safe.sh build/ideogram46-generate-latents 1200 28000 \
  "$IDEOGRAM_PACKED" "$INPUT_SAFETENSORS" "$LATENTS" 512 512 --tiled-attention
```

The default uses original Metal attention. Pass `--tiled-attention` to
enable the measured fast route with the same checkpoint and input. The reference probe can prepare a matched input,
independently denoise from the FP8 snapshot, and decode the resulting
`latent.f32` with the upstream VAE. For the first prompt, the final tiled
FP8 latent has 8.27% relative RMS error and 0.99659 cosine similarity
versus the PyTorch MPS FP8 oracle. Original and tiled Metal attention
have 7.13% relative RMS difference on the final latent. With the same
upstream decoder in every arm, tiled FP8 yields 34.59 dB PSNR and 0.94
mean absolute RGB8 difference versus the oracle, and 35.35 dB and 0.85
levels versus original attention. With original attention, the final
latent differs by 4.35% relative RMS and the decoded image reaches
43.62 dB and 0.40 levels versus the same oracle. Both paths exceed
the provisional 1.5% latent parity target. The closer oracle agreement
keeps original attention as the default.

```sh
RUN_SAFE_PASSTHROUGH_STDIO=1 scripts/run_safe.sh "$IDEOGRAM_PYTHON" 420 34000 \
  scripts/ideogram46_native_probe.py --weights "$IDEOGRAM_FP8" \
  denoise-reference --input "$INPUT_SAFETENSORS" --output "$LATENTS/reference.f32"
RUN_SAFE_PASSTHROUGH_STDIO=1 scripts/run_safe.sh "$IDEOGRAM_PYTHON" 420 16000 \
  scripts/ideogram46_native_probe.py --weights "$IDEOGRAM_BF16" \
  decode --latent "$LATENTS/latent.f32" --latent "$LATENTS/reference.f32"
```

### Exact query tiling

For the original attention arithmetic with shared K/V tiles, set
`IDEOGRAM46_ATTENTION_QUERY_TILE=1` and keep `IDEOGRAM46_ATTENTION=original`
in the native generation shell. For direct CLI use, omit `--tiled-attention`.
On M2 Max the opt-in route covers sequences of 1,024–1,536 tokens. Four
query SIMDgroups share each eight-key K/V tile and retain the original
dot-product reduction and online softmax order. Clear the flag to roll back.

In the 512×512 NF4 poster control, the same release binary took 79.77 s
with original attention and 55.91 s with query tiling for all 12 steps.
The poster, object grid, materials photo, and rainy street in the same
fixed-seed suite reproduced the original Studio latent and PNG bytes.
Re-run the paired latent and PNG comparisons after changing the compiler,
device, checkpoint, or sequence geometry.

### Contiguous NF4 fragments on M2 Max

Set `IDEOGRAM46_NF4_CONTIGUOUS_FRAGMENTS=1` for NF4 projections with 1024–1536
tokens and output dimensions divisible by 32. The kernel uses Inkling's
8×8 operand layout (`59c50315`, `70e5a5c2`) inside the existing 12 KiB
threadgroup panel. It decodes NF4 weights to the same BF16-rounded values,
with the same K32 accumulation order. FP8 and shapes outside the tested
range use the original routes. Clear the flag to restore the original NF4
staging.

On the real NF4 `w1` weights with BF16-rounded synthetic activations,
projection GPU time fell 3.9% with F32 output and 4.0% with BF16 output.
All 14,057,472 elements matched in each output mode. A K64 alternative was
exact but raised GPU time by about 59% at 1144 tokens, so K32 remains.
Native masked-reference denoise with 1,340 total tokens selected both new
kernels and matched the saved final latent. Short NF4 and FP8 fallback
projection specs passed with Metal API and shader validation enabled.

Both arms of each fixed-seed 512px generation and the saved originals
produced identical final latents and PNG files. Native denoise wall time
fell on three of the four prompts, with a median paired reduction of 1.7%.
Two 12-step runs alternated both kernels within one loaded process on the
saved poster input. The new route was faster in all six four-step groups
and cut median warm step wall time by 2.5%. Both mixed runs reproduced
the saved latent. Image preparation and decoding varied across fresh
processes. Keep the route opt-in and repeat the comparisons after
compiler, device, checkpoint, or shape changes.

On the contiguous K32 route, a later real-weight screen kept the
accumulation order and varied SIMD ownership, output-alignment checks,
and reuse of each NF4 scale across two K32 panels. Every candidate matched
the reference output bits. The token-first SIMD layout raised GPU time by
7.0–8.2% on F32 `w1`, `w2`, and attention output projections. With BF16
QKV output at 1024, 1065, and 1144 tokens, the strongest SIMD layout saved
0.5–1.4%. Specializing the aligned F32 path saved 0.6–1.1%. Reusing scales
saved at most 1.6% across those six cases. Retain the existing K32 route.

The scratch `denoise-pass6/validation/ideogram-grouped` and
`ideogram-scale` reports hold eight warmed ABBA/BAAB rounds per candidate
and baseline-duplicate controls. The initial single-round result was
invalidated by A/A drift. Revisit these layouts only with a changed
geometry or an independently measured reduction in warm command time.

### K32 profiling and the 128-token NF4 tile (2026-12-12)

Tests on Apple M2 Max used checkpoint weights for `w1`, `w2` and QKV,
BF16-valued synthetic activations in F32 storage, and 1144 tokens. The
unchanged K32 shader sustained 6.20–6.35 TFLOP/s of useful matrix work.
Each change was measured in eight warmed ABBA/BAAB groups, with a separate
baseline-duplicate control that stayed within 0.21%.

| Diagnostic change | GPU command time across three projections |
| --- | ---: |
| Half the MMA instructions, using both staged operands across the remaining panels | −20.4% to −17.4% |
| Repeat each MMA with its existing operands | +45.3% to +47.2% |
| Replace the NF4 table lookup with a cheap mapping from the same packed codes | −1.1% to +0.2% |
| Omit the BF16 rounding on the decoded weight | −3.9% to −2.5% |
| Reuse a 256-element K window for global loads of weights, activations, or both | −2.5% to +0.3% |

These perturbations measure sensitivity of the whole dispatch. The
arithmetic and locality probes change values and can affect scheduling,
register allocation and cache traffic together. MMA has the strongest
measured influence. The results do not assign additive percentages to
GPU units or isolate threadgroup memory latency. The device exposes
only the timestamp counter through Metal's public sampling API. The
exact BF16 operand staging with F32 accumulation took 23.8% more GPU time
on `w1`. Smaller K panels and different SIMD tiles also lost time in the
screen.

Set `IDEOGRAM46_NF4_WIDE=1` with
`IDEOGRAM46_NF4_CONTIGUOUS_FRAGMENTS=1` on Apple M2 Max to use eight SIMD
groups for a 128-token by 32-channel tile. Each SIMD group keeps its
32-token by 16-channel accumulators and the original K8 operation order
within each K32 panel. Packed weights are decoded to the same
BF16-rounded values in threadgroup memory, where the panel serves twice
as many token rows. The wide tile uses 20 KiB of threadgroup memory.

The route applies at 1089–1152 tokens to 4608→12288 F32 projections and
4608→13824 BF16 projections. The 12288→4608 `w2` ran 3.0% slower with
the wide tile in the standalone screen and uses the existing tile.
Clear the new flag to restore the 64-token geometry. With the final
shader source, nine real-weight checks on `w1`, `w3` and QKV at
1089, 1145 and 1152 tokens matched every output bit, with 3.0–4.5%
lower GPU time and at most 0.26% control drift. The scratch
`nf4-k32-profile/probe` directory retains individual times and source
hashes.

The loaded native poster denoiser alternated the two routes over three
12-step trajectories. Five warm ABBA/BAAB groups showed a 3.04% median
reduction in GPU step time, with a 2.99–4.79% range and 0.74% A/A drift.
The route trace confirmed the expected QKV and feed-forward dispatches,
and all three final latents matched the pinned baseline. Four separate
native 512px replays matched the pinned and previous tuned PNG, final
latent, and conditioning bytes. Their wall times ranged from 71.00 to
90.40 seconds, with large timing shifts in the text encoder between
fresh processes. The controlled denoiser comparison used one loaded
process. Both focused projection and attention preprocessing specs
passed with Metal API and shader validation. The scratch
`nf4-k32-profile` reports contain both timing series and the byte
comparisons. Refresh after changes to the compiler, hardware,
checkpoint, schedule or geometry.

### Exact MMA elision in the NF4 token tail (2026-12-12)

The wide tile issues two 8×8 MMA calls per K8 step for each eight-token
panel in each active SIMD group. Each stored element depends on the
original sequence of K8 accumulations. The Metal 3.1
`simdgroup_matrix` header rejects K16 operands. Skipping the first K8
step of each K32 panel reduced command time by 11.6–12.3% and changed
output bits in all twelve checks. Those checks covered the three wide
projection shapes and the four pinned generation token counts with
the same checkpoint weights and BF16-valued activation fixture.

Fully discarded token panels can skip both calls without changing any
stored accumulator. The wide path already skips inactive 32-token
SIMD cohorts. With full output-channel tiles, its effective token rows
for MMA are rounded up to a multiple of 32. Removing the remaining
unused eight-token panels rounds that count up to a multiple of eight.
This removes 0.69%, 2.08%, 0.69% and 0% of the calls for `type`,
`layout`, `materials` and `scene`, respectively. These percentages
apply to the tested projections. They are derived from the launch
geometry and the source loop bounds.

A per-panel SIMD-uniform guard preserved every tested output bit and
took 20.9–22.5% more GPU time. A dynamically bounded panel loop and a
separate unrolled branch for a complete SIMD cohort both took over
3.5 times the wide tile's GPU time. Eight alternating ABBA/BAAB groups
per check kept the duplicate shader within 0.63%. A separate scratch
route dispatches the original kernel over the complete 32-token
cohorts. It then runs a static one-, two- or three-panel kernel for
the remaining rows in the same command buffer. The token count that
already needs all four panels continues to use a single dispatch.

The separate tail matched all 13 projection checks. All ten checks
that issued the extra dispatch took 1.5–4.2% more warm GPU time.
These include a one-token entry into the two-panel specialization.
The three single-dispatch controls used the existing wide pipeline
and measured within the baseline-duplicate drift. An independent
`cmp` across four native 512px, 12-step replays matched every PNG,
final latent and conditioning byte against both the pinned outputs
and the original wide run. The single-dispatch `scene` also moved
from 68.63 to 57.71 seconds in fresh-process denoising, illustrating
the timing spread between full runs. The paired projection timing
supports retaining the existing wide dispatch.

The scan of the pinned NF4 checkpoint counted 94,003,200 aligned
8-output by K8 weight panels across all 34 layers of `w1`, `w3` and
QKV. Zero scales and all-zero panels both numbered zero. The scanner
distinguished a fully zero panel from an isolated zero row and
verified that BF16 rounding could not add zeros at the observed scale
minima. A future zero-weight elision on stored outputs would also need
to guard floating-point cases such as an activation NaN multiplied
by zero. The scratch `nf4-mma-exact` directory retains the shaders,
paired timing series, checkpoint counts and byte comparisons. Revisit
after a change to the checkpoint, tile utilization, compiler or MMA
primitive.

### SIMD group assignment in the 128-token NF4 tile (2026-12-12)

The M2 Max wide kernel gives four adjacent SIMD groups the four 32-row
token blocks for one 16-channel half of the tile. The previous layout
interleaved the two channel halves. The new assignment is a permutation
of the same eight 32×16 blocks, including in a partial tile. Fragment
loads, the staging layout, the number of MMA calls, and each output
accumulator's ascending K8 sequence are identical.

A screen at 1122 tokens compared the original 128×32 tile with alternate
group orders and tile shapes. The 128×32 candidates with sixteen SIMD
groups took 18–23% longer and the generic 192×32 variant took 8.6–8.9%
longer on the two screened projections. Eight paired ABBA/BAAB groups
per check then confirmed that assigning the adjacent groups to the same
channel half saved 2.33–3.16% of GPU command time (median 2.71%) across
all 18 checks, winning 143 of 144 individual groups. The baseline
duplicate's per-check median stayed within 0.59%. Every output byte
matched for checkpoint `w1`, `w3` (F32), and QKV (BF16) at 1089, 1122,
1139, 1144, 1145, and 1152 tokens. The inputs were BF16-valued synthetic
activations. The reported metric is GPU command time.

The specialized 192×32 tile keeps 32×16 blocks per SIMD group
and uses 384 threads and 28 KiB of threadgroup memory. Direct paired
tests at 1122 and 1145 tokens matched every byte and took 7.39–11.38%
more GPU time than the reordered 128-token tile. Four independent MMA
issue schedules were also bit-exact. Reversing the output-half issue order
and preloading four activation fragments had mixed timing. Staggering
the first activation load saved a median 0.32% against 0.40% maximum
per-check A/A drift. Interleaving two K8 steps per token panel took
14.26–16.73% longer than the original wide tile. The production choice
is the reordered 128-token tile with the existing issue sequence.

Four separate 512×512 native replays used the production wide shader
and the original 12-step schedule. PNG, final latent, and conditioning
files matched both the pinned outputs and the original wide route with
`cmp`. Wall times ranged from 72.15 to 83.75 seconds. Separate processes
had variable text and denoiser times. The scratch `nf4-mma-simd` reports
retain stages, individual Metal samples, source hashes, and PNG digests.

A loaded native poster denoiser alternated assignments over three
12-step trajectories. The trace confirmed both projection output types
and all three latents matched the pinned output. Across five warm pairs
of two steps per arm, the median GPU step time fell 0.48%, with paired
changes from -2.94% to +2.62%. The A/A group differed by 0.18%. This
denoise estimate applies to the measured poster and is less stable
than the isolated projection speedup.

### K16 double-buffered staging in the 128-token NF4 tile (2026-12-12)

The scratch shader alternates two K16 weight and activation panels while
retaining the production 128×32 output tile, eight SIMD groups, and the
ascending K8 sequence in each output accumulator. The measured static
threadgroup storage is 20 KiB for both shaders. The candidate stages the
next panel after the current SIMD group finishes its MMA and reuses an
NF4 scale across four K16 panels. The final barrier protects the MMA
readers before the input scratch is reused for output.

On M2 Max, eight ABBA/BAAB groups per case compared the candidate with
the K32 shader at `aaaecf0c`. The six cases used real checkpoint
`w1` and `w3` with F32 output and QKV with BF16 output, each at
1122 and 1145 tokens. Every output matched bitwise. Candidate median GPU
command time increased 10.03–11.08% across cases (median 10.71%). K16
lost all 48 paired groups, and the largest absolute per-case duplicate
baseline median was 1.42%. Keep K32 for this corridor. The screen tests
the combined change to staging and scale reuse and leaves the
contributions of scheduling and operand delivery unresolved.

The `nf4-k16-screen` artifact contains the two shaders, source hashes,
individual command times, and `summary.json`. Refresh after a compiler,
device, projection geometry, or staging change.

## Native prompt preparation

The Crystal text encoder uses the BF16 snapshot's Qwen3-VL text weights
with Apple Accelerate. It streams one layer at a time and retains the 13
hidden-state taps in the order expected by the denoiser. It accepts text
prompts and uses a deterministic PCG32-based Gaussian sampler. Supply a
reference input as the last argument to use its exact initial noise for
matched comparisons.

```sh
crystal build --release scripts/ideogram46_prepare_native_input.cr \
  -o build/ideogram46-prepare-native-input
VECLIB_MAXIMUM_THREADS=2 RUN_SAFE_PASSTHROUGH_STDIO=1 scripts/run_safe.sh \
  build/ideogram46-prepare-native-input 420 12000 \
  "$IDEOGRAM_BF16" "$NATIVE_INPUT_DIR" 512 512 1729 "$PROMPT"
```

Pass `$NATIVE_INPUT_DIR/input.safetensors` to the Metal denoiser. The first
pilot prompt's 41 token IDs exactly match the pinned official tokenizer;
the 13 packed feature taps together have 0.245% relative RMS difference
from official full conditioning. With identical initial noise and packed
FP8 denoising, the two text encoders give 5.90% final latent relative RMS
difference and 37.48 dB PSNR under the same reference decoder. The 46-token
poster prompt took 29.75 seconds for native encoding with two Accelerate
threads; its packed features have 0.263% relative RMS difference.

## Native PNG decoding

The 512×512 text-to-image route uses Metal for the official BF16 Flux2-style
decoder and writes an RGB PNG in Crystal. It accepts the `latent.f32` from
either packed denoiser. Pass the optional fourth argument to export the raw
NHWC FP32 RGB result for comparisons.

```sh
crystal build --release \
  --link-flags="-fuse-ld=/usr/bin/ld $PWD/build/bridge.o -framework Metal -framework Foundation -lc++" \
  scripts/ideogram46_decode_latent.cr -o build/ideogram46_decode_latent
RUN_SAFE_PASSTHROUGH_STDIO=1 scripts/run_safe.sh build/ideogram46_decode_latent 480 16000 \
  "$IDEOGRAM_BF16" "$LATENTS/latent.f32" "$LATENTS/image.png"
```

The native path currently validates one image at 512×512. Use the BF16
snapshot for the tokenizer, text encoder and VAE, and point the denoiser at
the FP8 or NF4 snapshot. The three stages run offline with those snapshots
present. The reference runner uses the upstream Python implementation for
comparison.

The shared attention kernel assigns one query to a threadgroup. The host
now launches one full group per query and reserves one reduction slot per
thread. The GPU regression checks every element of two 257-query batches
with an 8-element head. On the saved photo latent, the corrected native
decoder produced all 786,432 finite RGB values and a valid RGB PNG.
Against the upstream decoder on the identical latent, raw RGB relative RMS
error fell from 10.15% to 0.193%, and RGB8 PSNR rose from 29.86 to 60.44 dB.
Mean absolute RGB8 difference was 0.059 levels. The corrected guarded run
reported 37.45 seconds, including VAE load and file writes.

With native conditioning, identical PCG32 noise and tiled attention, the
FP8 and NF4 poster PNGs both render `NIGHT TRAIN` and `NEW YORK`. FP8 produces
a white background and NF4 produces a checkerboard pattern in the RGB
pixels. Both runs use the same native decoder and its BF16 weights. NF4
also completes with the default attention, taking 72.97 seconds to denoise
this poster and preserving both strings and the checkerboard background.

## Native masked reference editing

The single-reference route uses the packed denoiser with a 512×512
reference context and its 12-step schedule. The BF16 Flux2 encoder
produces posterior moments. The reference sequence uses normalized
posterior means packed in 4×4 latent patches. The transformer orders
its sequence as text, reference and output tokens, then advances only
the output latent. The original 512×512 prompt-to-image path keeps its
chat template, sequence layout and fixed schedule.

The output compositor uses the same grayscale coverage contract as
Qwen-Image 2.1 and writes a full-canvas RGBA PNG. The selected 512×512
window must cover every nonzero mask pixel. The adversarial check uses an
offset crop to distinguish crop coordinates from canvas coordinates and
compares every channel of every zero-coverage pixel.

The 640×512 wardrobe fixture used an explicit `64,0,512,512` window.
The native reference encoder's `[256,512]` output had cosine similarity
0.999985 and RMSE 0.00546 against the pinned BF16 MPS implementation.
Native NF4 with tiled attention completed all 12 steps and changed
47,975 pixels under the soft mask. All 1,116,308 original RGBA bytes at
zero coverage were identical. This run exercised a single reference and
512×512 context. Larger reference windows and additional references
require separate implementation and qualification.

## BF16 image baseline

Run the pinned upstream code in a Python environment with Torch 2.15.0 and Transformers 5.27.1, using a local copy of the gated BF16 snapshot. The reference wrapper builds the original Float64 schedule on CPU for compatibility with MPS.

```sh
PYTHONDONTWRITEBYTECODE=1 "$IDEOGRAM_PYTHON" spec/ideogram46_reference_spec.py
RUN_SAFE_PASSTHROUGH_STDIO=1 scripts/run_safe.sh "$IDEOGRAM_PYTHON" 1800 46000 \
  scripts/ideogram46_reference.py --weights "$IDEOGRAM_BF16" --output-dir "$REFERENCE" \
  --width 512 --height 512 --seed 1729 --capture-qkv --compare-compact-text \
  --prompt 'A red enamel teapot on the left and one cobalt-blue cup on the right, cream tabletop, soft side light, studio product photograph, no lettering.' \
  --prompt 'A minimal Art Deco travel poster with the exact large headline "NIGHT TRAIN" and the exact smaller text "NEW YORK", black and gold, crisp lettering, no other text.'
```

The 12-step MPS BF16 run took 46.70 and 45.19 seconds for denoising. The teapot and cup appeared in the requested positions. The poster rendered both exact strings with black and gold type on a cream card. Compact text conditioning reduced median isolated encoding from 2.649 to 0.201 seconds on the first prompt, with max/mean absolute feature changes 18.0/0.0289. The reference defaults to full conditioning.

## Image comparison pilot

Both models generated at 512×512 and seed 1729, with each runtime's own Gaussian sampler. Ideogram used the official BF16 weights, upstream full text conditioning and the 12-step schedule on MPS. Qwen used the pinned Q4_K_M GGUF, CPU BF16 text conditioning, 40 native Metal denoising steps, and the official VAE on CPU in F32.

| Prompt | Ideogram 4.6 Dev BF16 | Qwen-Image 2.1 Q4_K_M |
| --- | --- | --- |
| Teapot and cup | Red pot left, one blue cup right, no lettering. More visible enamel texture and softer lighting. | Same placement and colors with no lettering. More sharply defined silhouettes and reflections. |
| Art Deco poster | Both requested strings are exact. Minimal type on a cream card with a checkerboard surround. | Both strings are exact. Geometric gold ornaments, a thin gold frame and strongly stylized type. |

The original Qwen attention took 328.62 seconds to denoise the photo in
40 steps. The instrumented tiled repeat took 278.75 seconds with the same
conditioning and seed. The original run and both tiled runs produced
byte-identical final latents. Use `QWEN_IMAGE21_ATTENTION_TILE=1` and
`QWEN_IMAGE21_ATTENTION_BF16_STAGES=0` for this optional route. The tiled
poster denoised in 269.17 seconds. The
[Qwen attention measurements](qwen-image21-gguf-frontier.md#512px-product-photo-ab-2026-12-11)
give matched per-step wall times for three alternating-order pairs.

## Reproduce the native checks

```sh
make build/bridge.o
crystal spec spec/ideogram46_flow_match_spec.cr
crystal build --release \
  --link-flags="-fuse-ld=/usr/bin/ld $PWD/build/bridge.o -framework Metal -framework Foundation -lc++" \
  spec/ideogram46_quantized_projection_spec.cr -o build/ideogram46_quantized_projection_spec

"$IDEOGRAM_PYTHON" spec/support/ideogram46_quantized_projection_reference.py \
  --format fp8 --projection qkv --tokens 1057 --shard "$FP8_QKV_SHARD" --output "$FP8_PROBE"
IDEOGRAM46_QUANTIZED_PROBE="$FP8_PROBE" IDEOGRAM46_QUANTIZED_SHARD="$FP8_QKV_SHARD" \
  RUN_SAFE_PASSTHROUGH_STDIO=1 scripts/run_safe.sh build/ideogram46_quantized_projection_spec 180 4096
```

For NF4 use `--format nf4` and an environment with bitsandbytes 0.51.0. For full-block parity generate `spec/support/ideogram46_block_reference.py` outputs using the same snapshot named by `IDEOGRAM46_BLOCK_MODEL` and pass the generated directory as `IDEOGRAM46_BLOCK_PROBE` to the linked `spec/ideogram46_text_to_image_block_spec.cr` binary. Set `IDEOGRAM46_BENCHMARK_BLOCK=1` for three alternating-order block timing pairs.

Re-run the model-backed guards after a checkpoint, kernel, reference library, compiler, or device change.

## Native denoise checkpoint continuation (2026-12-13)

The native Studio replay on M2 Max compared four 512×512 prompts with
fixed seeds in uninterrupted and split 12-step runs. All four resumed
PNGs, final latent arrays and conditioning bundles matched byte for byte.
The replay logged original steps 1–6 and 7–12 and checked that Undo and
Redo retrieved the exact saved PNGs.

- Preview interface: set `COGNI_IMAGE_DENOISE_STOP_AFTER=6`. The VAE
  reads `latents/latent.f32`, a clean estimate formed from the sixth model
  velocity on a separate buffer. `latents/checkpoint.f32` stores the exact
  post-Euler state after original schedule index 5; `checkpoint.json` binds its
  shape, next schedule index, schedule fingerprint, prepared-conditioning hash
  and payload checksum.
- Resume interface: pass the absolute private saved latents directory
  as `COGNI_IMAGE_DENOISE_RESUME_FROM` and use `--prepared-conditioning` with
  the original conditioning. Resume accepts only the step-six, 12-step
  checkpoint with matching geometry, schedule and conditioning. It executes
  original schedule indices 6–11 and logs
  `denoise_resume_completed_steps=6` after checkpoint admission.
- Rejected: simultaneous stop and resume flags, other preview counts, changed
  conditioning or geometry, malformed or non-private checkpoint files, and
  state with a changed length, checksum or non-finite values.
- Recheck after changes to weights, kernels, conditioning or schedule. Run
  both arms from a fixed initial latent, compare the resumed final
  `latent.f32` and PNG byte for byte, and confirm that the logs cover
  steps 1–6 then 7–12.
