# Qwen-Image 2.1 GGUF Frontier

The native frontier includes prompt-to-PNG, edits conditioned on the source
and up to two ordered donor references, and output-masked editing. Optimization
candidates require real-prompt parity and paired latency checks.

## Context windows and Image Studio

A context window passes a crop of the source to the native vision encoder,
VAE and denoiser. The compositor writes back to the original pixel grid.
An explicit window must contain every nonzero mask sample, including soft
edges. Auto aligns the minimum crop dimensions to the model grid and
adds surrounding context where the source permits. Full keeps the
existing full-frame behavior.

The loopback Studio keeps immutable PNG revisions. Undo and Redo move
the active revision pointer. Model choice applies to the next job in the
same document. A job can only install an edit over the revision it used.
The Studio advertises each configured model's generation and editing
capabilities independently.

The Studio's Q4 wardrobe edit used a `16,96,480,416` context on a
512×512 Ideogram NF4 draft. It changed 93,535 pixels inside the soft
mask and preserved all 672,132 RGBA bytes at zero coverage. The browser's
Undo and Redo downloads matched the uploaded and edited PNG files
byte for byte. The browser preserved the mask samples through the
conditioning bundle. See [Image Studio](qwen-image21-studio.md) for
the launch and replay checks. Legacy native CLI arguments stay valid.

## Native ordered-reference edit contract (2026-12-14)

The edit CLI accepts up to two repeated `--edit-reference-image DONOR_512.png`
flags. The source image comes first, followed by donors in flag order, in both
the Qwen3-VL image sequence and VAE latent blocks. No-donor and one-donor
commands retain their existing paths and bundle meanings. A third donor is
rejected before native stages start.

Conditioning bundle versions 1, 2, and 3 remain readable with their existing
text-to-image, source-only edit, and source-plus-one-donor layouts. Version 4
stores three ordered condition references followed by the target shape and
their concatenated normalized latent blocks. The native text encoder limit is
1,024 retained rows. Each 512×512 condition image contributes 256 vision
slots, so a 512×512 source and two 512×512 donors contribute 768 slots before
prompt and template rows. The script checks total image slots before loading
text weights, and the encoder validates the complete prompt row count.

The CPU contract suite covers the 768-slot prompt, distinct image grids and
their MRoPE positions, ordered v4 latent blocks, legacy v1–v3 bundle reads,
zero/one/two-donor CLI forwarding, and third-donor rejection. See the
[ordered-donor Studio replay](../LANDMARKS.md#studio-masked-edits-with-two-ordered-donors-2026-12-14)
for model-backed evidence at 512×512.

## Native single-reference editing

The first editing path takes an aligned 8-bit RGB or RGBA PNG and an
instruction, then produces an RGBA PNG at the same dimensions. Qualify
it on the existing 512×512 studio teapot image on Apple Silicon. The
native Qwen3-VL path composites alpha over white for vision conditioning,
while the native VAE encoder receives all four original channels. Use
the VAE posterior mode and the checkpoint's latent normalization. The
denoiser consumes reference latents first and updates only target
latents. Reject unsupported input geometry before loading the models.

The v2 conditioning bundle adds a reference shape and a separate reference
tensor. The consumer checks that the image placeholders match the reference
grid. Existing v1 text-to-image bundles keep their format and entry point.
The editing wrapper can be removed independently to roll back the new route.
VAE convolution divides large output grids into commands over disjoint
row ranges. The partition keeps per-pixel accumulation order and bounds
command duration after the macOS GPU interactivity failures.

Check preprocessing, multimodal encoder output and normalized reference
latents against the pinned Diffusers and Transformers reference. Qualify
the normal native wrapper with a 40-step run and a PATH containing no
Python executable. Measure the target cup color and compare the teapot,
background, and lit and shadowed regions on the original pixel grid.
Report visible drift and measured differences in the direct VAE decode.

### Build and run

Build the native denoiser and decoder as described below, then build the
multimodal conditioning executable with the same Metal bridge.

```bash
metal_flags="-fuse-ld=/usr/bin/ld $PWD/build/bridge.o -framework Metal -framework Foundation -lc++"
crystal build --release --link-flags="$metal_flags" \
  scripts/qwen_image21_prepare_native_edit.cr -o build/qwen_image21_prepare_native_edit
```

```bash
QWEN_IMAGE21_ATTENTION_TILE=1 QWEN_IMAGE21_ATTENTION_BF16_STAGES=0 \
QWEN_IMAGE21_TIMING=1 \
scripts/qwen_image21_generate_native.sh --edit "$MODEL_DIR" "$GGUF" \
  "$INPUT_PNG" "$OUTPUT_DIR" 1729 \
  'Change only the cobalt-blue cup on the right to emerald green. Preserve the red teapot, the cup shape and position, table, background, lighting, reflections and shadows.' \
  40
```

Pass a new output directory whose parent already exists. The result is
`image.png` alongside the v2 conditioning bundle and final target
latents. The input must be non-interlaced RGB or RGBA, with sides
divisible by 32 and at least 65,536 pixels. The vision placeholders and
instruction together must fit in the 1,024-row conditioning limit.

### Teapot recolor pilot

Use the PNG from the studio teapot text-to-image qualification as the
reference (`6cbae0ca8723170d9ae4c27eefad69274b7a284884106dfdcc05026b858dc47c`).
The paired runs use the Q4 GGUF, M2 Max, 512×512, 40 Euler steps and
identical native PCG32 target noise. The diagnostic control substitutes
the pinned Transformers multimodal features and Diffusers VAE reference
latents. It uses the same native denoiser and decoder as the native edit.
Compare direct PNG decodes on fixed source-derived cup, teapot and
background pixel regions. For cup hue, use the saturated pixels in the
interior region. For lighting, compare linear-sRGB luminance on the
backdrop and table regions.

The retained 307 encoder rows contain 256 image placeholders. The
attention and image masks agree with the reference, as does the initial
noise across both runs. The normalized reference latents differ by
7.04e-6 RMS. Encoder hidden states differ by 27.59% relative RMS across
all rows and by 3.49% on the non-image rows. The denoiser fills the
image placeholder positions with the encoded reference latents. The
multimodal encoder is qualified for this visual pilot only.

The launcher exited zero in 503.05 s with only `dirname` and `mkdir`
on PATH. The denoiser built the reference prefix cache once and hit it
39 times. The direct RGBA PNG has SHA-256
`23738e0f21c8be399b8aefec7f14431c96bd7219a2c4ea82e34ef180d665268f`.
The cup changed from cobalt to dark emerald. The cup and teapot
retained their recognizable silhouettes and placement. The smooth
background became mottled, highlights and surface texture changed
on the teapot, and mean linear background luminance fell by 0.040.
Average absolute 8-bit RGB change was 13.7/255 in the teapot region
and 9.4/255 in the background region. The native PNG and the control
differed by 0.023/255 over the full RGB frame.
These preservation measurements apply to the direct decode on this
one image and seed.

The bounded decoder reproduces the earlier unpartitioned decoder PNG
byte-for-byte on the first native edit's saved latents. The Metal
partition guard compares both the regular convolution and fused ReLU
with a short final row range. The focused CPU suite passes 95 examples
with the real GGUF loader check enabled. The studio text-to-image
conditioning manifest and payload match the pre-edit artifacts exactly.

### Masked edit contract

The native launcher accepts `--edit --mask MASK.png` with a non-interlaced
8-bit grayscale PNG at the source dimensions. Zero coverage copies all four
original RGBA bytes. Full coverage selects the decoded edit. Intermediate
coverage blends each channel with nearest-integer rounding. The prepare stage
validates the mask before model loading and snapshots the exact source pixels
and coverage alongside the conditioning bundle for the final decoder.

The masked mode uses the same executables as the unmasked edit.

```sh
scripts/qwen_image21_generate_native.sh --edit --mask "$MASK_PNG" \
  "$MODEL_DIR" "$GGUF" "$INPUT_PNG" "$OUTPUT_DIR" 1729 "$INSTRUCTION" 40
```

The mask constrains the PNG produced by the edit. The denoiser still sees the
full original reference and instruction. The pilot uses the frozen source cup
contour with the hole in the handle excluded and a soft edge entirely inside
the contour.

On the 512×512 studio frame, the native Q4 run with seed 1729 and 40 Euler
steps completed in 473.5 s with only `dirname` and `mkdir` on `PATH`. The
median hue in the fixed cup region shifted from 234.8° to 156.1°. The model
also changed the glaze texture and highlights within the cup.

An independent comparison found zero differences in the 976,348 decoded
RGBA bytes across 244,087 zero-coverage pixels. The unrestricted edit
changed 722,379 bytes across 243,992 pixels in the same region. An injected
one-bit alpha change in the handle hole produced exactly one detected
byte difference. The conditioning and 40-step latent payloads matched the
unrestricted run byte-for-byte. The masked PNG matched Pillow's compositor
over the original, the unrestricted decode, and the same mask across the
entire frame. The focused CPU suite passed 98 examples. The legacy unmasked
64×64 VAE decode reproduced both the PNG and raw RGBA floats byte-for-byte.

The pilot inputs and output have these SHA-256 fingerprints.

| Artifact | SHA-256 |
| --- | --- |
| Source PNG | `6cbae0ca8723170d9ae4c27eefad69274b7a284884106dfdcc05026b858dc47c` |
| Coverage PNG | `f7543e0bc561c22d7bb93dece30f6ebc479502942fbb0eb13a3eb88e12a17a3d` |
| Masked RGBA PNG | `4a32f8b1a30b06a8a8559704e372206729a36057791d1de3c48f3ff48feec79e` |

## Native text-to-image pipeline (2026-12-11)

The native route uses the local official processor and BF16 text weights,
the existing Metal GGUF DiT, and the official RGBA VAE weights. The three
executables exchange the existing conditioning and latent bundles. The
independent reference uses the pinned Transformers and Diffusers code.
See the [Qwen-Image-2.1 model](https://github.com/QwenLM/Qwen-Image-2.1)
and the [Diffusers pipeline](https://huggingface.co/docs/diffusers/main/api/pipelines/qwenimage21).

The qualification targets single-image text-to-image on Apple Silicon at
512×512. The reference text comparison requires the same processor token
IDs, retained row order, position handling and active masks. Compare the
pre-final-RMSNorm embeddings on the two fixed pilot prompts. Allow up to
3.5% relative RMS on these prompts given the earlier 2.2–2.3% native BF16
observations. Compare the RGBA VAE separately on identical real latents
and on a small synthetic latent with an alpha signal. Require finite F32
pixels, matching image shape and alpha channel, and at least 45 dB RGBA8
PSNR on each input. Run the native prompt-to-PNG command for all 40
steps and inspect prompt adherence. Image editing and vision conditioning
are outside this qualification.

The text stage reuses the native Qwen BPE and Qwen3-VL decoder blocks,
with BF16 module boundaries and Accelerate SGEMM on CPU. The VAE shares
Cogni-ML's Metal convolution, nearest upsampling and attention operations
with the Ideogram decoder, along with the PNG writer. Its decoder graph,
latent statistics, single-frame residual upsampling and RGBA layout are
specific to Qwen.

Use the hybrid commands in the local package section for reference runs
and rollback. Repeat the component checks when the text processor, model
weights, bundle geometry, VAE kernels or runtime changes.

### Build and run

Use the local package's `model/` directory (including `processor/`,
`text_encoder/` and `vae/`) and a compatible DiT GGUF. Build from the
checkout root on Apple Silicon:

```bash
make build/bridge.o
crystal build --release --link-flags='-fuse-ld=/usr/bin/ld' \
  scripts/qwen_image21_prepare_native_conditioning.cr \
  -o build/qwen_image21_prepare_native_conditioning
metal_flags="-fuse-ld=/usr/bin/ld $PWD/build/bridge.o -framework Metal -framework Foundation -lc++"
crystal build --release --link-flags="$metal_flags" \
  scripts/qwen_image21_generate_latents.cr -o build/qwen_image21_generate_latents
crystal build --release --link-flags="$metal_flags" \
  scripts/qwen_image21_decode_latent.cr -o build/qwen_image21_decode_latent
```

```bash
scripts/qwen_image21_generate_native.sh "$MODEL_DIR" "$GGUF" "$OUTPUT_DIR" \
  512 512 1729 "A red enamel teapot next to a cobalt-blue cup." 40
```

Pass a new output directory whose parent already exists. The result is
`image.png` with the conditioning and latent bundles alongside it. The
three executables run sequentially, releasing each stage's weights before
loading the next stage. Set `QWEN_IMAGE21_BIN_DIR` to use prebuilt binaries
from another directory.

The native initializer uses PCG32 and Box–Muller. For an experiment that
changes only the text encoder, pass an existing reference conditioning
manifest as the optional seventh argument to
`qwen_image21_prepare_native_conditioning` to copy its exact initial
latents. Set `QWEN_IMAGE21_TEXT_TRACE=1` to compare full prompt token IDs
and retained rows against AutoProcessor.

### Component results on Apple M2 Max

The official conditioning and VAE reference used the local
`790c92633540aa0cb11d9abf19eb46d861714758` model snapshot with PyTorch
2.6.0, Transformers 5.17.0 and Diffusers
`8b3c707ebd3ec4881f4190cf42931da07eaf3b65`. Both conditioning comparisons
matched the full processor IDs, dropped 14 system tokens, and matched
the text and image masks and the copied initial noise exactly.

| Text case | Input IDs | Retained rows | Relative embedding RMS error | Native encoder |
|---|---:|---:|---:|---:|
| Studio teapot and cup | 55 | 41 | 2.539% | 11.73 s |
| Art Deco train poster | 60 | 46 | 2.296% | 10.67 s |

The VAE comparisons used identical input latents and checked the raw
Float32 decode sample after the reference's `[-1,1]` clamp. PNG
verification checked all four channels and reproduced conversion from the
raw sample with ties-to-even rounding.

| VAE case | RGBA8 PSNR | Relative Float32 RMS error | Native decode |
|---|---:|---:|---:|
| 64×64 synthetic latent with alpha 0–255 | 85.50 dB | 0.0006595% | 0.97 s |
| 512×512 studio photo latent | 91.44 dB | 0.0000723% | 62.89 s |

### Full native run on Apple M2 Max

```bash
QWEN_IMAGE21_ATTENTION_TILE=1 QWEN_IMAGE21_ATTENTION_BF16_STAGES=0 \
QWEN_IMAGE21_TIMING=1 \
scripts/qwen_image21_generate_native.sh "$MODEL_DIR" "$GGUF" "$OUTPUT_DIR" \
  512 512 1729 \
  'A red enamel teapot on the left and one cobalt-blue cup on the right, cream tabletop, soft side light, studio product photograph, no lettering.' \
  40
```

With the packaged Q4 GGUF and Euler scheduler, the command exited zero
in 352.00 s with only `dirname` and `mkdir` on its `PATH`. The native
encoder took 10.67 s, Metal denoising 276.02 s, and Metal VAE decoding
64.13 s. The verified 512×512 PNG contains a red teapot on the left and a
blue cup on the right, with alpha values from 250 to 255. The final
`32×32×64` Float32 latent contained only finite values and its manifest
linked to the new native conditioning bundle. The PNG SHA-256 was
`6cbae0ca8723170d9ae4c27eefad69274b7a284884106dfdcc05026b858dc47c`.
An independent PyTorch Float32 CPU decode of that same final latent
reached 92.77 dB RGBA8 PSNR against the native PNG, with a maximum alpha
error of one 8-bit value. The reference command completed in about 9 s
including weight loading, measured separately by the resource guard.

The model-backed Metal regression suite passed 103 examples. The CPU
suite ran 72 examples successfully and skipped three optional
`llama-tokenize` examples because the external binary was unavailable.
The timings describe one end-to-end run with tiled DiT attention enabled.

## DiT blocks 4-7: CPU prerequisites checked, runtime remains open (2026-09-30)

Current frontier: the next selected weights and three separate block-3
continuation inputs are checked. Measured model composition still covers only
blocks 0-3 of 32. This supersedes the older next-action ordering below; it
does not promote a resident graph, blocks 4-7 runtime or the full image stack.
No model, ML import, build, GPU command, dependency change, weight change or
guard change was made in this CPU slice. Repository HEAD before this note was
`e3dafb6d1890bc744815b41f0db2d389bb31d77c`; `git diff --exit-code
71e5f9dc1c9dc8075845a45c07ee8698b872d3af HEAD -- src scripts/run_safe.sh`
returned zero. The frozen producer/consumer identities below remain unchanged.

Scratch root: `/private/tmp/qwen21-continuation4-7-IF7SAQfL`.

- `root-selected-headers-4-7-r1.json`, SHA
  `eec8ab3c18549ad702fafac94ced06be770965c184f867fb7740de5bac54abcf`:
  pinned two-shard headers/sizes checked, 36 selected descriptors, zero payload
  bytes read in header-only mode.
- `root-selected-weights-4-7-r1.json`, SHA
  `2d25face3d5515c3257c0ec500edc7e69f96be20fc1ca5e0f7f5722a4e2ee7a1`:
  all 36 selected block-4..7 BF16 tensors streamed, 1,744,832,512 raw bytes,
  finite values and exact integer-word F32 widening, raw/widened SHA-256s,
  unchanged before/after donor fingerprints. This is local selected-payload
  identity, not whole-shard rehashing or Hugging Face authenticity.
- `root-checked-handoff-4-7-r2.json`, SHA
  `89894fcf58723ef8c4fafa990113a0a124725d290159e3fef7d80e215b9a55aa`:
  checked against the qualified report SHA
  `261d7423adf4b8191d47558d0bd3454aefc1c4d6a6a0ebae30669ae8262fa9ae`,
  its capture/primary-manifest pins and actual input/output payloads. Complete
  0-3 parent links, geometry, source/arm/dtype, workers and official mappings
  are retained. Proposed next range is [4,7], parent index 3, full shape
  [1,1164,4096]. The handoff retains the old 0-3 selected receipt; the new 4-7
  receipt is separate and is not implicitly qualified by that old receipt.

Exact continuation inputs, each from its own block-3 full output:

| Arm | Input dtype / bytes | SHA-256 |
| --- | --- | --- |
| Native | F32LE / 19070976 | `2adea6b438e299abddea616a64c7b778324e8f57006cf7592584115f1dc34f7d` |
| Official A | F32LE / 19070976 | `80d1be35080ebeda2e4d77a53354d07838e95f28b6696e56b707fd29ea257141` |
| Official C | BF16LE / 9535488 | `ba23b81bfc871ea0cfda13cd983d68f2b2e40926115502c09faf461923bc444d` |

C's input is raw `block-03/full.bf16le`, never the widened F32 observation.
The validator checks C initial hidden and runtime modulation against F32 by
round-to-nearest-even and checks every C full/target raw output through block
3 against its exact F32-word widening. It authenticates the frozen official
modulation mapping but does not itself derive that mapping from capture.
Root separately streamed all 1164 captured modulation rows, checked each
prefix/target group is bit-identical and reconstructed [target,prefix] bytes
exactly for both A and C. `root-modulation-reconstruction-r1.json` SHA is
`406f2f8175b8450416e1f35e45385877d6680e400e3d45544afc2930a9d0ae26`.
Its seeded non-shared-row control rejects. This extra check is one-frame
evidence, not a general validator claim. Per-arm config hashes are retained,
not cross-compared across different serialization contexts.

Reviewed sources/tests in the scratch root, SHA-256:

- `prepare_continuation.py`:
  `361bec0818e95a5388c40151fdf107687ccadf0a9e0ca422da82184f5e97ef25`;
  `test_prepare_continuation.py`:
  `4de716130517d2a8bf2709c33487346c10f0096e2940ac4263d07b2a687d4c48`.
- `pin_selected_weights_4_7.py`:
  `2c4ac56c9e316c03e8ae8f4d21cf8eff6e6405c7b3b46d9cfebd307814728e1d`;
  `test_pin_selected_weights_4_7.py`:
  `8dc3a1798f11a3247f794d75e52071076d99de36b47a94daae1fddeca3238623`.
- Independent root controls `root_widening_controls.py`:
  `952f0dcf9ed91c21f57d420e73435ee2964d94846c225e5fb6dfc0fdcf604fdd`;
  `root_continuation_word_controls.py`:
  `e9dd85ff5203819a7629bd853719ed29f500c7eba8203bdaededb041959c40d8`;
  `root_reconstruct_modulation.py`:
  `2a0cee690c784d9411792be3d5c2623ba067a9d167e7629e49bac5039e14f9f6`.

Observed DoD: from the scratch root, root ran `python -m unittest
test_prepare_continuation root_continuation_word_controls
test_pin_selected_weights_4_7 root_widening_controls` under the unchanged
`run_safe.sh` 60s/1024-MiB process-tree RSS / 50%-free guard; 29 tests passed,
exit0. Independent word oracles cover all 65536 BF16 words, finite-word
adjacencies, and five rounding-boundary remainders for every finite BF16
prefix whose rounded result is finite. Hash-coherent wrong RNE and both
nonzero-low-word/wrong-high-word widenings reject. Root also executed
`pin_selected_weights_4_7.py --header-only --out root-selected-headers-4-7-r1.json`,
`pin_selected_weights_4_7.py --out root-selected-weights-4-7-r1.json`, the real
`prepare_continuation.py` CLI with all frozen report/capture/three parent paths
and `--output root-checked-handoff-4-7-r2.json`, and
`root_reconstruct_modulation.py --out root-modulation-reconstruction-r1.json`;
all exited zero under the same CPU guard. Actual wrong external report pin
exited 2 before producing output; `test ! -e` returned zero. Root's separate
`jq -e`, `shasum` and `cmp` checks passed for pins, shapes/dtypes, parent3->4,
36 selected weights, byte total and unchanged r1/r2 handoff bytes. Source pins
and invocations are recorded here because reports do not embed tool hashes.

Review found and corrected an unaligned finite-value scan that could reject
legal adjacent words. The independent exhaustive oracle passes the corrected
scan. Synthetic fixture failures from the macOS `/var` alias were corrected
by canonicalizing test paths, not weakening production output guards.
Scoped adversary verdict: ROBUST for checked local bytes/lineage/conversions;
same-lineage review is not independent model replication.

Next: fresh range-specific native/official runtime consumers of this handoff
and 4-7 receipt, with current hashes rechecked before consumption and raw C
BF16 CPU-to-MPS word-preservation checked before block 4. Existing consumers
remain fixed to 0-3; no continuation execution is admitted by this receipt.
Use a new bounded runtime plan and unchanged model/build resource guards;
do not multiply the old four-block budget into a 32-block batch. Full-stack
accuracy/performance remains IN_PROGRESS, including quantized photo/face,
Qwen3-VL, VAE, trajectories and video. Refresh after source/input/donor/runtime
drift or temporary artifact loss; these CPU results do not qualify capacity,
perceptual quality, VAE-manifold membership or speed.

## Matched DiT blocks 0-3: qualified composed replay (2026-09-30)

Current frontier: four of 32 composed blocks are measured on one frozen
native eval-0 input. The overall Qwen3-VL -> DiT -> VAE accuracy/performance
goal remains IN_PROGRESS; app `/goal` was observed active. This supersedes
the historical blocked-goal and next-composed-block notes below, without
changing their frozen producers or promoting the full image pipeline.

The frame producer is `0a3d7be5d7a962afd1400c0bc8cbb67a144921a7`;
native consumer is `71e5f9dc1c9dc8075845a45c07ee8698b872d3af`.
Shape is [1,1164,4096], with 140 text-prefix and 1024 image rows. This is
not an upstream official transformer input. Each arm feeds its own block
output into the next block while preserving common modulation, positions,
mask, configuration and all 36 selected original donor parameter values.

- Native: production `QwenImage21MetalBlock.forward_layers`, original BF16
  donor parameters widened exactly to F32, six F32 projection routes.
  Four process-isolated workers hand off exact full F32LE outputs. This
  tests composition, not a resident graph or its capacity/performance.
- Official A: original F32 hidden/modulation, the same BF16 donor values
  widened to F32, F32 computation and state.
- Official C: hidden and mapped modulation rounded once to BF16 with
  round-to-nearest-even; BF16 weights, computation and state. Live GPU
  BF16 output, not its CPU sidecar reconstruction, feeds the next block.
  Saved F32 outputs are exact widenings of the raw BF16 words.

The qualified comparator gives image-row relative L2 ratios below, each
using the same-block official A image norm as denominator, not percentages:

| Block | Native F32 minus A | Official C BF16 minus A |
| --- | ---: | ---: |
| 0 | 2.5465473352029524e-6 | 0.0032036593750874504 |
| 1 | 1.5213539329682545e-6 | 0.0035216835540134127 |
| 2 | 1.2714707964360976e-6 | 0.00402834470141152 |
| 3 | 1.2021961180638396e-6 | 0.0046889597872184895 |

At block 3 these are approximately 0.000120220% and 0.468896%.
Native image nearest-rank p99 absolute difference rises from
4.3315812945365906e-6 to 1.4543533325195312e-5, while max absolute
difference falls from 0.001739501953125 to 0.0010986328125. Changed F32
words rise from 3963701 to 4085206 of 4194304. Falling relative L2 is
therefore not a claim that every error measure decreases or that errors
cannot accumulate. C minus A combines initial input rounding and the
computation/state dtype intervention; it is not a single-kernel causal share.

These are width-4096 internal DiT hidden activations, not the 64-channel
VAE-input latents. Original-weight F32 diagnostic replay does not validate
the default quantized photo path. Neither official dtype is perceptual
ground truth. Remaining 28 blocks, input/output projections, complete
denoising trajectories, Qwen3-VL conditioning, VAE detail fidelity, face/
collar/shadow ROIs, other prompts/seeds/resolutions and video remain open.
No speed, quiet-host, cross-backend bitwise parity or VAE-manifold claim
is admitted by this experiment.

Evidence locations and pins:

- Native primary/repeat:
  `/private/tmp/qwen21-native-chain-jIAblw/isolated-r2/root-isolated-{primary,repeat}-r2`;
  both chain manifests SHA
  `4215b1a6bd467fa78b206c9f64c55352f1fca703a2ceb75ec16a906e5c3b8578`.
  Worker source `2c041bcaf2075cbeff8451cbf1a0ad50f32a1ad95e9071279fc7216c60f97fdc`;
  binary `c1d8646320c4e4381322b25a04992f55902b1d10d22347f60345b99a62ed8c45`.
  The separately root-pinned parent `isolated_chain.py` SHA is
  `b5290e171acaf052ddbdcae32d2ee72a1942b415b05da2b3d09bcc67ece06bd1`;
  it is not a worker-recorded source pin.
- Official runs: `/private/tmp/qwen21-official-chain-LPgsaR/v2/runs`,
  `root-A-{primary,repeat}-r2` manifests
  `fec0994957e7598b0adf2c6c3728b0af108c5e218298c75734087e396f9f3563`,
  `root-C-{primary,repeat}-r2` manifests
  `aac5ec6859391f99d0d7b5a079a78c51a4c5776a0fe92a24670f2887c7855ec6`.
  Probe source `88e9a75001ec16b0913a6e9ade08071aed0a4a8cd01aafe98952ffb3e5f18c57`;
  mapping `6f72cd01e8f33143d461696f1634ae6fe776d0b761ed9949666d80eb4057af4f`.
- Frame: `/private/tmp/qwen21-dit-block0-factorial-FRyOlS6A/capture-r1/capture.json`,
  SHA `036e7991ce4beeea352d910e5f4624d6178d181ef16618f0d3bbd327bb1921f5`.
  Selected-weight receipt `/private/tmp/qwen21-chain-root-audit-TTnpJY/selected-weights.json`,
  SHA `85792e000a1bb153d3f8e2b3a305bdb1f6146c647dcc0eff9f352ad8497c951f`.
  Root refreshed all 36 selected raw/widened payload identities into
  `/private/tmp/qwen21-chain-metrics-r2-xuziG1qt/selected-weights-refresh-r2.json`;
  receipt bytes remain identical. This is not whole-shard/Hub authentication.
- Pinned Diffusers revision `8b3c707ebd3ec4881f4190cf42931da07eaf3b65`,
  transformer source SHA
  `0eb0555e21ca93195e1fe9389113cafbf0e8822f6454c3001cebb3d21521ebd7`.
  Runtime remains Python 3.12.2/Torch 2.6.0/NumPy 1.26.4, the offline
  dependency overlay and M2 Max; no packages were changed.
- Comparator `/private/tmp/qwen21-chain-compare-v4-lRfH0h/v4/compare_chain.py`,
  SHA `f970ec9640b241fd8db434812d5daa6b95ab596df4a7c501f4b4d40dbda32253`;
  18-test source `1ff76134b33dc5ec4d6440874bf1bf3308997843c292d4fe66ee39d6044d9802`;
  guarded test runner `f96af0dff215043e440882b16946023a1e9e284be1f929a9f64d03eefc455066`.
- Root independent arithmetic source
  `/private/tmp/qwen21-chain-root-audit-TTnpJY/measure_pair.py`,
  SHA `c74997e9a369e63a22f76c3b3f8746955d8abb89750eb97fa57e9fb6e7b0ca00`.
  Its eight `native/C-vs-A-block-0N.json` reports are externally pinned by
  `qualify_and_record_chain_v4.py` in the same audit directory, SHA
  `24d0979a7c419af8873b276fbef7c027b89ad9af983f7c4351b52068eb260fff`.
- Qualified report:
  `/private/tmp/qwen21-chain-metrics-r2-xuziG1qt/root-qualified-chain-comparison-v4.json`,
  SHA `261d7423adf4b8191d47558d0bd3454aefc1c4d6a6a0ebae30669ae8262fa9ae`.
  It records frame, selected-weight, six manifest and consumed source pins.

Executed DoD: all six model commands exited zero under unchanged
180s/3072-MiB process-tree RSS and 50%-free guards. All three primary/repeat
whole-directory `diff -qr` checks returned zero. Native wrong-input-shape
and official wrong-source-pin controls rejected before weights/GPU/output;
native loader/input/parent tests and 12 official stdlib tests passed.
Root executed the 18 comparator tests, the independent arithmetic controls,
eight actual metric reports, and the v4 wrapper's seeded-field/tolerance/
nonfinite self-test. The actual `qualify_and_record_chain_v4.py --out ...`
command exited zero with 192 metric-field comparisons under 60s/1024-MiB
CPU guards, an additional 50%-physical-available preflight, unchanged
relative tolerance 1e-12 and zero absolute tolerance. Maximum independent
relative gap was 3.1397107136399427e-13; max/p99/word counts are exact.
Preflight memory failures were retained and not bypassed. Timings printed
by the resource wrapper are not latency benchmarks.

The preserved v2 comparator rejected the real two-shard audit receipt because
all selected block-0..3 payloads happen to be in shard 1. v3 correctly checks
the entire receipt fingerprint/audit shard set and selected-source subset;
header/size/fingerprint and selected-payload checks remain enforced. Its
actual provenance pass was then rejected by root's arithmetic crosscheck:
F64 dense-dot reductions differed from the independent chunked-dot/`fsum`
calculation by up to 3.00204e-12 relatively. Root's elementwise-square audit
isolated measurement reduction roundoff on the same bytes. v4 uses one
global `math.fsum` over elementwise F64 squares and records that contract;
an ill-scaled chunk-boundary regression qualifies it. No tolerance, model
output, kernel or donor value was changed to obtain the v4 pass. Earlier
failed candidates and the resident RSS-stop artifacts remain untouched.

Scoped adversary verdict: ROBUST for these local frozen-frame byte,
composition, finite-value, provenance and numerical comparisons. Root's
independently constructed arithmetic and fresh selected-donor audit support
the comparator; Luna review is correlated, not independent model replication.
The synthetic suite rejects altered repeats, wrong block/dtype/parent/source
identity, malformed inputs, corrupt widening and path/symlink escapes.
This is not live internal-tensor instrumentation or an end-to-end fidelity seal.

Next falsifier: the earlier resident runner stopped at sampled tree RSS
3820384 KiB against the unchanged 3072-MiB cap, after a block-0 marker.
Source inspection found existing fallback-upload cleanup and a marker before
GC; a leak/root cause is not established. A new scratch-only candidate may
release uploads after synchronized forward and collect before the marker,
then compare resident blocks 0..3 exactly against the isolated artifacts under
the same guard. Preparation is not a passing resident run or production fix.
Later-block chunk continuation remains guard-only: it needs actual ordered
indices, exact prior full-output/manifest lineage, common frame/source/dtype
identity and newly audited selected weights. A 32-block batch must have an
explicit bounded execution plan; separate commands cannot silently extend
the operation's time/memory authority. After the composed chain, validate
projections and trajectory latents, then shared-VAE fixed-ROI image endpoints.

No production source, weights, quantization policy or images changed here.
Local documentation commits do not rebind frozen producer/consumer identities.
Refresh on source/build/runtime/device/donor/frame/layout/schedule drift or
temporary artifact loss; if required bytes disappear, historical hashes alone
cannot refresh this certificate. Push and outgoing neighbor messages remain
outside the current authority. The full accuracy/performance/video goal stays
active and incomplete.

## Official block-0 input-rounding discriminator (2026-09-30)

The missing third arm has executed twice in separate processes. This
supersedes the next-input-rounding probe in the historical sections below.
It preserves the frozen native eval-0/block-0 frame, all nine official donor
weight values, mapped target-then-prefix modulation, segmented attention,
RoPE and runtime. Capture producer remains `0a3d7be5`; checkout `7d24ab41`
is documentation context only, not a new frame producer or native rebuild.

The three official arms now distinguish:

- A: original F32 hidden/modulation, original BF16 weights widened to F32,
  F32 computation.
- B: CPU hidden and already mapped modulation rounded F32 to BF16 once,
  widened exactly back to F32 before MPS transfer; the same widened weights
  and F32 computation as A.
- C: the same once-rounded BF16 input values, with the BF16 computation and
  activation path; output widened exactly to F32 for comparison.

Root's independent F64 audit gives the following relative L2 contrasts.
Each denominator belongs to that contrast, not a shared scalar error budget:

| Contrast | Denominator | All rows | Text prefix | Image target |
| --- | --- | ---: | ---: | ---: |
| B minus A: input values | A norm | 0.001226324195274378 | 0.001377275529237315 | 0.0008911621733418225 |
| C minus B: compute/activation dtype path | B norm | 0.0027351766052022036 | 0.002223534538652308 | 0.003472243559069559 |
| C minus A: combined | A norm | 0.0028851582335018048 | 0.0026926193207342194 | 0.0032036593750870224 |

The image contrasts are approximately 0.0891162, 0.3472244 and 0.3203659
percent respectively. Their absolute L2 differences are 11.680862933094842,
45.544106776766974 and 41.991802574369416. The combined image difference is
smaller than the compute-path contrast: input and compute-path differences
partly cancel in vector space. Do not add norms, assign scalar causal shares,
or describe C minus B as a single-kernel error. For this frozen block only,
the dtype-path intervention produces the larger image-output contrast than
input rounding alone. Neither arm is an image-quality ground truth.

The input round-trip changes hidden relative L2 by 0.001581482705324395 and
mapped modulation by 0.0015341094454665567. B's canonical BF16 inputs match
C's saved inputs exactly; independent integer round-to-nearest-even and
BF16-word-to-F32 widening reproduce every serialized input word. Both B
run trees, including manifests and full/target outputs, repeat exactly.

Evidence root: `/private/tmp/qwen21-official-block0-inputbf16-f32-cjemkH`.
Adapter SHA `63e230f76cbcad3654f1279305b8a32c8c86a32fe1fa41d09b7dbdb281ee80ce`;
unchanged mapping source
`6f72cd01e8f33143d461696f1634ae6fe776d0b761ed9949666d80eb4057af4f`;
13-test source `b47eb9b0ec76e6439cfe8056a145d5fc9f961e1f77cb5bed7bfea782d47e1c39`.
Both B manifests SHA
`12340fb84c54e9908c25065fff163586fdee18fa60a20fd5da761ffc18a3009f`;
both input mappings
`e6f8b69a0abbedaf99af1a0a69b61272e14d234fb42a3fc2024f2bf7dc300c7c`.
Full F32 output `16e56290e3a50e8bc581bef59864c94d8adfca07e76002fdee19b17bb8a62cc2`;
target `94429d74fa3f460204598cc7b491467fa2031bdfc8a0db33de2c0cd9142e7f96`.
The A/C manifest and input-mapping pins remain those in the official replay
section below; all nine raw/widened weight identities are unchanged.

Comparator root `/private/tmp/qwen21-official-input-rounding-compare-Rbvtb4`:
source `a99f598537f0d757d1804d33a4e26517aa27364e6f674e2075f0fc69a8f0972e`;
tests `30be2a47b65d8e7af9a871bb14e9b9bf203965fc8c48d2aed7de33cb2309d136`;
`root-comparison-r1.json`
`23f39051ed590f8408547057bc72011e6418d54d4addb0ae1ceab18f5dfc0e00`.
Root audit source `root_audit_input_rounding.py`
`4d4588cd91e33577ed8afc8061b1d9bc47b019cd047f63b45317ba0b52316834`;
`root-audit-r1.json`
`329e5872db25dca2497c274234c8aebd81774974305842938c48db3ffd708c49`.
Tiny real-Torch conversion/transfer qualifier source
`941b345d43a2ef778ca208408974dbe7877fbf4992bd78080ed23093f545780b`;
its report `816db285af0e15eff2416dd597a7a1940b120543b2c2c9559d646facb1fd9f1a`.

Executed DoD: the adapter's 13 stdlib tests passed; real Torch 2.6.0
F32/BF16 rounding and F32 MPS transfer passed 12 known-value cases, including
signed zero, subnormals and halfway ties. Header-only `--preflight` passed;
a wrong external baseline hash rejected with exit 2 before output creation
or model imports. Two fresh `run_official_block0.py` commands with external
source/frame/donor/Diffusers/baseline pins passed under unchanged
180s/3072-MiB tree-RSS and 50-percent-free guards. Root's nine-test comparator
suite, actual pinned `compare_input_rounding.py` invocation, and separate
`root_audit_input_rounding.py` invocation passed under 60s/1024-MiB guards.
`diff -qr root-run-r1 root-run-r2` returned zero. Runtime remains Miniconda
Python 3.12.2/Torch 2.6.0/NumPy 1.26.4 with the offline photo dependency
overlay and pinned Diffusers source. No packages changed. An existing
bitsandbytes optimizer warning appeared on both successful runs; this
experiment does not use its optimizer/quantization path. Launch free memory
was 73/74 percent; these are accuracy controls, not latency/peak-RSS claims.

Adversary verdict: ROBUST for this frozen block's serialized input, nine
weight identities, finite outputs, slices, exact repeats and measured
contrasts. Root independently rehashed the nine selected donor payloads and
their widening, and recomputed metrics with 97-row F64 dot products plus
`math.fsum`, without Torch or comparator imports. The synthetic suite rejects
a self-consistently rehashed changed repeat, wrong dtype policy, changed frame
identity, corrupted widening and symlink/path escapes. This is not independent
model replication, live forward-tensor instrumentation, whole-shard or Hub
authentication, or proof about later blocks, denoising trajectories and faces.

Next falsifier: matched later/composed blocks with value/dtype semantics
preserved, followed by shared-VAE trajectory and fixed middle-face/collar/
jamb-shadow ROI checks. No production code, weights, quantization policy or
generated image was changed. Text conditioning perturbations remain a separate
future hypothesis; this experiment changes internal DiT states, not Qwen3-VL
embeddings. Refresh on source/runtime/device/weight/frame/layout/schedule or
artifact drift; frozen artifacts are not rebound by documentation commits.
The overall capability is incomplete. App `/goal` was observed as `blocked`;
this bounded evidence update does not resume or complete it. Local commits
remain authorized, push and outgoing neighbor messages do not.

## Matched all-weight native/official F32 block-0 replay (2026-09-30)

The previously open matched endpoint has now executed: the production public
native block, with all nine original BF16 donor parameters widened exactly to
F32, is compared with the pinned official F32 block on the same original F32
hidden/modulation frame. Capture producer is
`0a3d7be5d7a962afd1400c0bc8cbb67a144921a7`; native consumer is clean
`4103c3e55e2da293eb79cd3fd0c3458e6f6db20d`. This is evaluation zero,
block zero, 140 prefix plus 1024 image rows, width 4096, on Apple M2 Max.
It is not a replay of an upstream official transformer input frame.

Native primary and separate repeat have bit-identical full and image-target
outputs and the same recorded 12-pipeline sequence, including six
`simd_mv_f32_f32` projections. The native forward is
`QwenImage21MetalBlock.forward_layers`, not a reimplementation of its
equations. The pipeline wrapper only records calls to the existing encoder.
These are repeated traced runs; no untraced/no-op control was added here.
Both runs verify the five consumed frame values, exact selected donor
raw/widened hashes and gate-layer-then-proj concatenation.

Root's independent no-Torch byte/arithmetic audit recomputes the selected
nine donor payload hashes and widening, gate-up bytes, full-to-target slices,
repeat equality and F64 metrics. With official F32 output L2 as denominator:

| Rows | Relative L2 | Max absolute difference | Changed F32 words |
| --- | ---: | ---: | ---: |
| All | 1.5850071278480055e-6 | 0.004638671875 | 4512878 / 4767744 |
| Text | 5.588183969831574e-7 | 0.004638671875 | 549177 / 573440 |
| Image | 2.5465473352029342e-6 | 0.001739501953125 | 3963701 / 4194304 |

Image relative L2 is approximately 0.000254655 percent; image nearest-rank
p99 absolute difference is 4.3315812945365906e-6. The small norm does not
establish bitwise native/official parity, spatial-detail parity or bounded
error accumulation. In particular, it cannot close the human-observed
middle-face, collar and jamb-shadow differences in the full photo pair.
The photo pair shares conditioning and CPU F32 VAE, so its controlled
endpoint difference is upstream of that decoder; VAE manifold failure is
not established.

Evidence root: `/private/tmp/qwen21-dit-block0-f32-stream-uZKGsb`.
Driver SHA `d561aae8f3a2b649b14ec36b6fcf5a95433dbe1e0e6c5568b6c0c1b65ac356cc`;
binary `984dd30e2431b7ed8f0af6baeb72a805b815d2fbd7ea4b39f8497d1fa58c28a2`;
bridge `fe88275acf5d46acc6406eec4d74198b341c15f87656e9c2df0b0bec044e79c1`.
Primary/repeat arm manifest SHAs are
`47c23ddefaf5b635b3c8314cdceed4bdf24a784691ff8f7e871226135ca0ef28` /
`494aa72764127375045ea1f3a54e76c97c450cba2ee27cdf7b9b28b34f1c6891`.
Full output SHA is
`3a3f09c84b0fe300b0e9f0dd77ac1124d1945de4af850f2c083dd5c266f6ff66`;
target output `e1a37cdc4f48a01262856fc05d2489f864359a493ef4e2695ad84d423b228b61`.
Capture and official manifests retain the pins in the following sections.

Comparator root `/private/tmp/qwen21-allweight-block0-compare-fix-TVdPfq`:
source SHA `ad9384471534861aa4a3e5065aea7428f43e0f284d81a37c42b3ff47b2ba11f4`;
tests `6461684243e7bdf45ea409ba039e261816ee1dd9a37094f4e53430e8be20416a`.
`root-comparison-r1.json` SHA is
`de476554718a3a8fb78d5c1c2ded962cb6c60230cef7903fbc5242df2fddd79a`.
Independent audit source at
`/private/tmp/qwen21-dit-block0-f32-replay-aHDpCO7g/root_audit_allweight.py`
SHA `bd2680040ce3838a29b692989e469b75b3e60e0687851f2f1b8f575a5a1ed7b5`;
`root-audit-r1.json` SHA
`dca6c6797e03d57e99c19f9802196887e3ed8ac146b5eb7b73d91a0fd0aa9250`.
Audit scope is local bytes/arithmetic, not independent model replication,
fresh whole-shard hashing, Hub authentication or trusted storage.

Executed DoD: root built the scratch driver with Crystal 1.21 and the Apple
linker; guarded loader self-test and metadata preflight passed, and a wrong
external capture SHA rejected before donor/Metal work. Primary and repeat
commands ran the scratch binary under unchanged 300s/3072-MiB tree-RSS
guards and 50 percent free-memory floor, both exit zero. Comparator command
`compare_allweight_f32.py` with external frame/official/native/source/build
pins and audit command `root_audit_allweight.py` with external primary,
repeat and report pins both exited zero under 60s/1024-MiB guards. Root ran
`test_compare_allweight_f32.py`: 11 tests passed, including rejection of
self-consistently altered repeat bytes and a misplaced official input file.
Comparison/audit use Miniconda Python 3.12.2 and NumPy 1.26.4, no Torch.
Fresh free memory was 76 percent; these are not peak-RSS or latency results.

The first loader attempt in the preserved `...f32-replay-aHDpCO7g` root
was stopped by the 3072-MiB guard (sampled tree RSS 3215920 KiB), with no
output. Its exact stop stage is unknown. The new loader streams bounded
BF16/F32 chunks into final matrix storage without duplicate large Float32
arrays; the cap was not raised. Abort receipt SHA is
`706f619a3ffa13160205d3dce3f4710637f14a39ecb12e367aa835d17213aaed`.
The initial comparator rejected the real nested official-input layout
before writing a report; a fresh scratch correction and negative fixture
fixed the reader, not the model or output data. Original artifacts remain.

Scoped adversary verdict: ROBUST for the stated frozen-input, all-weight F32
endpoint metrics and repeat/byte controls; VULNERABLE for global DiT parity
or photo-quality closure, which is not claimed. Next falsifier: separate
once-rounded inputs from operator rounding, then matched later/composed
blocks and trajectory/shared-VAE ROI checks. No production code, weights or
image output changed. Overall goal remains IN_PROGRESS. Refresh on source,
runtime, device, weights, frame, layout, schedule or artifact changes. This
docs-only successor does not rebind the frozen consumer or authorize reruns.

## Official frozen photo block-0 replay controls (2026-09-30)

The direct official block adapter has now executed twice, superseding the
earlier continuation that said it had not run a model. Both fresh processes
replay the immutable eval-0 native frame from source `0a3d7be5`, not an
upstream official transformer frame. The consumer checkout is docs-only
successor `38ba4769`; numerical source pins still match. Exact position,
image-ID, key-mask and shared-modulation checks admit 140 prefix text tokens
and 1024 target tokens. All nine block-0 parameters, including output/MLP
projections and Q/K norm weights, come from the pinned BF16 donor.

Two modes remain deliberately distinct: `official-bf16-values-f32-compute`
uses original F32 hidden/modulation and BF16 weight values widened exactly to
F32, with F32 operators; `official-bf16-operators-bf16-once` rounds those
inputs once to BF16 and uses BF16 parameters/operators. Neither mode is a
matched native comparison yet. The latter is not a pure operator-precision
intervention because its input values also differ.

Evidence root: `/private/tmp/qwen21-official-block0-adapter-iFCjtk`.
Adapter SHA `cbff82680061acb62adeaf742f0ebe36bc45fde922697230cb6d95ffaf4af06d`;
mapping source `6f72cd01e8f33143d461696f1634ae6fe776d0b761ed9949666d80eb4057af4f`;
test source `4c04baa98ed0b1c581dced0f0f74562cb32507f918e0eb3422602094f6fd521f`.
`root-run-r1` and `root-run-r2` share manifest SHA
`dba7920d45b91ecdb31c14065e9d31ca13ba3d598d2850c109cd684716b6e42c`
and input-mapping SHA
`caf07ef627c65bb7c2415ea1fca64e9d3d42892b11d2c77a6ce3080d3a6babc6`.
Their complete saved trees are byte-identical (`diff -qr` exit zero).
F32 full output SHA is
`9a30d402a940eec48ec5070d8930d30611ef6d04c3cdeacf2ecc21bcd1eb5a84`;
BF16 full output SHA is
`c223a20b660dbb6524fcaa9e46e8fd388040af3bf740bc81464ffa6ecfc9eeaa`.

Root's separate no-Torch audit reads selected donor payloads directly,
reproduces all nine BF16 raw and widened-F32 hashes by integer bit shifts,
checks finite outputs, exact full-base/target slices and BF16 widening, and
checks canonical input rounding by independent integer round-to-nearest-even.
Audit source SHA
`81bd5593c1f920d6cbcd70d3cb2c7c9af64f63c0e0eae04464fb3d5c3f93732d`;
`root-audit-r1.json` SHA
`6fb485a91710d786dc4de3aa0084f2ed4ac56fa07726541240df1a05c729e468`.
This is artifact arithmetic, not an independent model implementation or Hub
revision authentication. Whole-shard identity still uses the prior receipt;
the whole 9.97-GB shard was not rehashed in these replay runs.
These local byte checks assume no adversarial concurrent filesystem mutation;
they do not establish a trusted execution or immutable-storage boundary.

Executed DoD: `/usr/bin/python3` passed five stdlib tests and header-only
preflight; a wrong external mapping pin stopped with exit 2 before output
creation. The corrected constructor selects parameter dtype on meta before
materialization. Tiny real Torch F32/BF16 Linear forwards passed on CPU and
MPS. Both actual block runs and the no-Torch audit exited zero under guards;
block runs used 180s/3-GiB tree-RSS caps and a 50% free-memory floor (77% at
launch). No guard fired. Runtime is the prior Miniconda Python 3.12.2,
Torch 2.6.0, NumPy 1.26.4 and pinned Diffusers `8b3c707`. An initial tiny
qualification mistakenly imported user-site Torch 2.1.2 and stopped before
Qwen payload loading; no packages were changed. A nonfatal CPU-only
bitsandbytes optimizer warning also appeared in both actual runs; no such
optimizer or quantization path is used in this block. These are not latency
or quiet-host measurements.

The combined official input/operator precision contrast has block-output
relative L2 `0.0028851582335076864` all, `0.0026926193207341275` text and
`0.0032036593750892433` image, with the F32 output norm as denominator.
Image max absolute difference is `1.71728515625`. This is evidence that the
precision regime matters locally, not native-kernel, Q8-weight or VAE fault
attribution; it must not be generalized to image quality or later blocks.

Scoped adversary verdict: ROBUST for frozen-frame replay byte/provenance and
repeat checks; VULNERABLE for an implementation-parity or image-quality claim,
which is not made. Next falsifier remains the native F32 public block with
the same original frame and all nine exact widened donor weight values.
If that agrees, separate once-rounded inputs from per-operator rounding
before testing a same-seed trajectory and the shared-VAE photo crops.
Production behavior is unchanged. Overall goal remains IN_PROGRESS.
Refresh on source/runtime/device/weights/frame/layout/schedule changes or
missing scratch artifacts. This docs-only entry does not rebind frozen runs.

## Photo block-0 full-block QKV factorial (2026-09-30)

The successor probe measures the actual public
`QwenImage21MetalBlock.forward_layers` through one complete block, not just
three projections. It reconstructs evaluation zero of the same 512x512,
seed-7, 40-step photo fixture at clean source
`0a3d7be5d7a962afd1400c0bc8cbb67a144921a7`. Only the two documentation
files changed since the preceding projection source. The frozen frame contains
hidden state, modulation, positions, image IDs, key-valid mask and
`target_start=140`; 1164 rows have width 4096. Norm1 X and original Q8 Q/K/V
reproduce the preceding frozen projection bytes exactly. This is not the
unrecorded historical photo executable.

Seven separately executed arms are `q8-untapped`, `q8`, `q8-noop`,
`q8-repeat`, `q8-dequant-f32`, `q8-dequant-f32-repeat`, and
`official-bf16-f32`. A/B differ only in Q/K/V dispatch on identical
Q8-decoded values. B/C differ only in those three weight-value arrays, with
the same observed F32 route. Fourteen non-QKV tensor identities, all remaining
operators, input frame and configuration are fixed. The cache wrapper, output
head and scheduler update are outside this replay.

Relative L2 distances, with the named reference-arm norm as denominator:

| Stage | A/B all, L2(B) | A/B image, L2(B) | B/C all, L2(C) | B/C image, L2(C) |
| --- | ---: | ---: | ---: | ---: |
| Q raw | 5.57686117e-8 | 5.56757672e-8 | 0.00179041063 | 0.00179111243 |
| K raw | 5.80048666e-8 | 5.79063511e-8 | 0.00168473276 | 0.00167868413 |
| V raw | 7.37779253e-8 | 7.36787079e-8 | 0.00292274453 | 0.00291939585 |
| Attention context | 3.63036928e-7 | 3.82392225e-7 | 0.00456849356 | 0.00519814651 |
| Residual state | 3.91165656e-8 | 5.64508339e-8 | 0.000198826252 | 0.000289324474 |
| Block output | 4.41296844e-8 | 5.70821459e-8 | 0.000155231239 | 0.000227356738 |

Norm1 and both gates are exact across contrasts. All 13 taps are finite;
text/image/all metrics are retained. Different stage denominators preclude
inferring global amplification or descent from this table. For this input and
block, the dispatch-route change produces much smaller output drift than the
tested value-source change, but neither contrast is bitwise parity. B/C is
not quantization-only attribution: prior recipe compatibility covers block-0
V, not Q/K. C is BF16 values widened to F32, not official BF16 arithmetic;
non-QKV weights remain Q8. Aggregate error does not certify face/collar/edge
quality or rule out later-step sensitivity, other weights, kernels or rounding.

Executed exact-byte controls passed: tapped versus untapped public output;
fresh same-raw/type/tag Q8 constructors versus original Q8 at every tap/output;
Q8 repeat; F32 repeat; public output versus separately copied final tap; norm1
X and Q8/B/C raw QKV versus prior sidecars. Actual ordered pipelines were
recorded: B/C share every non-copy route, and other arms preserve non-QKV
routes. QKV uses `qi21_q8_0_register_reuse_matmul` or `simd_mv_f32_f32`;
attention remains `qi21_block_causal_attention`.

Root observed successful subprocess exits, froze each new manifest hash
outside the runner, rechecked required earlier hashes before each successor
and all six immediately before C, then independently checked C's consumed
`control_reference` against those pins. This assumes no adversarial filesystem
mutation between check and read; self-declared hashes alone do not authenticate
execution. Source/binary/bridge/capture pins are externally supplied. Selected
tensor hashes are current checks, while full-file donor/Q8 identities reuse
earlier authentication receipts. The comparator opens no donor weight payload.

Evidence root: `/private/tmp/qwen21-dit-block0-factorial-FRyOlS6A`.
Driver SHA `ec9814e60a1e5755e04bdbfda972afef4c9c4716c154b73b2190fac9df5981bc`;
binary `1cbeb25a303b39432afbc7182eabd94153c9e7d22c6f9d662734af8179ba1eee`;
bridge `fe88275acf5d46acc6406eec4d74198b341c15f87656e9c2df0b0bec044e79c1`.
Capture `capture-r1/capture.json` SHA
`036e7991ce4beeea352d910e5f4624d6178d181ef16618f0d3bbd327bb1921f5`;
comparison `block-comparison-r1.json` SHA
`6e9ad896ecd66128cacfe999b98ecac3cc52c351185e99b9a705ed06496413d3`;
root audit `root-audit-r1.json` SHA
`0196f0ec997a99fd97807b8dcdcfe7d60ed0a79ce391e2f06ea688a06c7bbf53`.
Comparator/test source SHAs:
`61706d2ed13420e2c221a91899449d78d7c4ec39cd0c86bddac7170042af3092` /
`54d036c01b2c10ca5745221682012f11753ab0dd7b8dd038d9a300559301ae88`.
Root audit source SHA
`d8dc8e1742755251f1e733cc4275f4afd358534dba967899fadc6f87af688726`.
Separate 97-row dot-product/F64 reductions with `math.fsum` reproduce all 78
stage/subgroup metric sets within `2e-11` relative / `1e-15` absolute tolerance
and exact integer counts. Root also hashes all arm sidecars and checks every
no-op/repeat/public-output control and external manifest pin. This is independent
artifact arithmetic, not independent model replication. Temporary artifacts
are an evidence index, not durable raw storage.

Executed DoD: guarded `test_compare_block_frozen.py -v` passed 13 tests,
including seven-arm integration and consistently rehashed changed-repeat
rejection; Crystal 1.21.0 compiled the driver with the Apple linker;
`block_probe-r3 --preflight`, `--capture-input`, all seven `--run-arm` modes,
`compare_block_frozen.py` and `audit_block_report.py` exited zero. Model probes
used 300s/3-GiB tree-RSS caps and a 50% free-memory floor, with launch guards
reporting 71..76% free memory; CPU comparison/audit used 120s/1-GiB caps. No
guard fired. A neighbor's heavy Crystal build became visible after the F32
repeat; C was deferred until that process stopped. Earlier overlap is not
excluded, and there is no quiet-host, peak-RSS or performance certification.
Pre-final-build compiler/linker/fixture failures are not model evidence.

Adversary verdict: ROBUST for this single frozen block comparison, VULNERABLE
to broader generalization. Source-author review is correlated; root supplies
separate artifact arithmetic, not a second model implementation.

Next discriminator: a direct pinned official block versus native controls on
the same full frame and **all** block weight values, first F32, then separately
qualified BF16-round-once input/operator semantics. An all-BF16 official block
versus this QKV-only C is not clean implementation attribution. A quantization-
only claim additionally needs Q8 derived directly from the exact pinned donor.
Only after matched endpoints should a same-seed trajectory and same-VAE image
intervention test the middle face, collar and jamb-shadow observation. Production
behavior is unchanged; replacement weights are not promoted. Refresh on
source/compiler/runtime/device/weight/input/layout/schedule drift or missing
artifacts. This docs-only successor does not rebind the frozen runner's HEAD.
Overall goal remains IN_PROGRESS.

## Photo block-0 QKV weight/dispatch discriminator (2026-09-30)

The shared-conditioning/shared-CPU-F32-VAE three-face photo pair has subtle
middle-face, near-person collar and jamb-shadow differences. The near/far
faces are visually alike, not certified pixel-identical. This does not establish
a face-size-dependent VAE defect. A new selective native reconstruction now
separates QKV dispatch from weight values at evaluation zero, block zero;
it does not reproduce the unrecorded historical `native-r2` executable.

The numerical source is clean commit
`92fca21217e5c8424b75739ecf570962d71a4c80`. The real outer transformer and
block norm/modulation produce frozen native F32 input `[1,1164,4096]`:
140 text rows followed by 1024 image rows, with SHA-256
`7eddf20f0b0ccdce938938f9a99b62e0de9a679a098606036c8a5bea37339cc1`.
The 40-step schedule is retained, but the runner stops before block attention,
MLP or the first scheduler update. Its selective loader retains canonical
GGUF names, shapes, raw bytes and route tags. `resident_input: false` explicitly
skips the redundant speculative outer-input path; this is not an unchanged
full-generator execution trace.

Three separately frozen arms consume exactly that input:

- A: original Q8 weights and the observed M2 Max
  `qi21_q8_0_register_reuse_matmul` pipeline.
- B: exactly the same Q8 values, decoded to F32, using `simd_mv_f32_f32`.
- C: pinned BF16 Q/K/V weights, exactly widened to F32, using that same F32
  pipeline. C is not official BF16 inference or an official input context.

All-row relative L2 distances are:

| Projection | A versus B, denominator L2(B) | B versus C, denominator L2(C) |
| --- | ---: | ---: |
| Q | 5.57686117e-8 | 0.00179041063 |
| K | 5.80048666e-8 | 0.00168473276 |
| V | 7.37779253e-8 | 0.00292274453 |

Thus the local weight-value contrast is much larger than the Q8/F32 dispatch
contrast. B-versus-C is 0.16847..0.29227% overall; text and image groups retain
the same ordering. No verified conversion-source revision ties this Q8 GGUF
to the BF16 snapshot, so this is **not quantization-only attribution**.
The experiment does not test BF16 input/output rounding, normalization,
attention, a full block, later denoising steps, face/collar/shadow quality,
or a VAE error. Neither common-route agreement nor aggregate relative L2 is
an image-quality certificate.

Executed controls passed: capture QKV equals fresh A, A repeat, B repeat,
and deterministic B row permutation followed by output inverse permutation,
all exact bytes. Root separately authenticated finite input/capture sidecars
and all A/repeat raw bytes. A bounded independent stream verified the complete
9,968,332,504-byte BF16 shard against SHA-256
`9e6bc2d641e67bf277895ea8777141044a38f3edb7101bc469b2961dd7c36b4b`,
unchanged device/inode/size/mtime/ctime, header bounds, and raw/widened QKV
hashes. C's header and all six raw/widened hashes agree with that verifier.
This authenticates the local bytes against the prior pin, not a Hub revision
or the unknown Q8 conversion source.

Evidence root: `/private/tmp/qwen21-dit-qkv-factorial-XSQDbN`.
Driver SHA `02b17bba0686918898199321e92c39ef24e50e49d9b6f0b605c0ca994bd47934`;
binary `a233332b0e8411fd5ce4658811fb5ba902a4118891751b0029fd17bdf01ae1ef`;
bridge `48bb1469e2a473d30a94ab102df91268d549a4dd3710b076a0e59d137691005a`.
Frozen comparison `comparison-r1.json` SHA
`dd2aa4a11a3d554f144ee422c0060d85eb212f6c257ac8d03d3f4ceaff6ee181`;
independent NumPy-F64 report `root_frozen_metrics_audit_r1.json` SHA
`7465a0ea015479723284273802e3f795c7c0fc856f5e23038f6268350fa66718`.
Its independently implemented reductions reproduce all 18 projection/group
contrasts within `1e-10` relative / `1e-15` absolute tolerance; analytical
and zero-denominator/nonfinite rejection controls pass. The root donor
identity report SHA is
`207e9266e00f91cf7fe21ea2174e48c61942a05c18068ff83bccad257a8ec008`.
These temporary artifacts are an evidence index, not durable raw storage.

Executed DoD: `qkv_probe --preflight`, `--capture-input` and all six
`--run-arm` modes passed; `python3 -m unittest -v test_compare_frozen.py`
passed 10 tests; `compare_frozen.py --self-test` and `--compare` passed;
`root_verify_bf16_donor.py` and `root_audit_frozen_metrics.py` exited zero.
Capture handle 49881 and arms 83425/44953/32265/78454/42923/98243 were terminal
exit zero, with fresh 76% free memory, scoped 300s/3-GiB guards and 50% floor.
Donor 11317 and independent CPU audit 35143 were terminal exit zero under
120s/1-GiB guards; CPU comparison 35076 used 180s/1-GiB. No guard fired;
neither peak RSS nor model latency was measured. Compiler-only API/type failures occurred
before this final frozen build and supply no numerical evidence. The static
scratch plan's original NOT-RUN banner is stale; use these executed results.

Adversary verdict: ROBUST for the pinned local dispatch/weight-value contrast
only. The source-author review is correlated, not independent replication;
root's separate raw-byte/hash and NumPy arithmetic checks supply the additional
verification. No broader arithmetic or image claim is admitted.

Next discriminator: same-input full-block A/B/C, with a native no-op control,
the same F32 route for B/C, and matched official endpoints before any trajectory
or decoded-image claim. Do not deploy replacement weights from this QKV result.
Refresh after numerical source, compiler/device/runtime, weights, input/layout,
schedule or scratch evidence changes/disappears. Any new execution needs fresh
source/build binding and resource admission; this docs-only successor does not
silently rebind the old driver's pinned HEAD. Production behavior is unchanged;
rollback is to the existing native route. Overall goal remains IN_PROGRESS.

## Local package frontier (2026-09-23)

Current frontier: one local directory and one text-to-image entry point may
compose the admitted CPU Qwen3-VL conditioning, native Metal GGUF DiT, and CPU
VAE decode. This is a packaging/launch boundary, not a new model backend.

- **Admitted target:** a versioned manifest names only package-local component
  paths, identifies the official model revision and the mixed-quant DiT GGUF,
  and declares the runtime as `hybrid`. A single command validates that package
  before starting any stage, then runs the existing three stage contracts in
  order and writes one PNG. Inputs include an explicit prompt, dimensions,
  seed, step count, and output path. The command does not download weights.
- **Rejected:** describing this route as a native Qwen3-VL or native VAE
  implementation; silently accepting an old Qwen-Image model, external path
  traversal in a static manifest, an absent component, an unknown model
  revision, or a partial output as a successful image. Image editing and
  guidance are still rejected.
- **Guard-only next track:** a text-only Qwen3-VL port may replace the reference
  encoder only after a fixture pins exact input token IDs, masks, drop index,
  and pre-final-norm hidden states from the official pipeline, followed by
  layer/output parity against that fixture. Native VAE follows separately.
- **Falsifiers:** a malformed or escaping manifest, mismatched model identity,
  missing files, wrong GGUF, failed stage, interrupted run, or an output file
  that is not a decoded PNG. A successful launcher test does not imply a speed
  or image-quality improvement. Real-weight smoke tests must disclose the
  source revision, GGUF policy, prompt, shape, and sampling settings.

The package evidence decays if the manifest schema, stage CLIs, official model
revision, GGUF contents, or upstream processor/encoder semantics change.
Rollback is to run the three already admitted stage commands directly. A
package manifest and launcher should remain outside the repository's weight
tree; no large weights are committed.
This is a local-use bundle, not permission to redistribute the model; the
[upstream Qwen Research License](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE)
sets separate non-commercial and redistribution conditions.

The package launcher is `scripts/qwen_image21_package.py`. Initialize it with
an already-downloaded official component snapshot, the pinned mixed-quant DiT
GGUF, and a separately compiled macOS arm64 Metal denoiser. It hard-links the
large files, checks available source-revision metadata and the GGUF SHA-256,
records file hashes, and atomically publishes a new directory. The package
still needs an external
Python environment and the denoiser's Homebrew dynamic libraries; it is not a
standalone application or a single-weights-file format. The tested Python
environment used Torch 2.6.0, Transformers 5.17.0, and Diffusers 0.41.0.dev0
from commit `8b3c707ebd3ec4881f4190cf42931da07eaf3b65`.

```sh
python scripts/qwen_image21_package.py init \
  --package-dir /path/to/new-qwen-image21-package \
  --model-dir /path/to/Qwen-Image-2.1-components \
  --gguf /path/to/Qwen-Image-2.1-Q4.gguf \
  --denoiser /path/to/compiled-qwen-image21-denoiser \
  --revision 790c92633540aa0cb11d9abf19eb46d861714758
python /path/to/new-qwen-image21-package/bin/qwen_image21_package.py generate \
  --package-dir /path/to/new-qwen-image21-package \
  --prompt 'red cube' --width 256 --height 256 --seed 7 --steps 40 \
  --output /path/to/new-red-cube.png
```

Generation rehashes all packaged model files and the GGUF before starting a
stage, so this integrity guard adds cold-start I/O. The manifest is editable:
these hashes detect drift relative to that manifest, not coordinated tampering
with both artifacts and manifest. The package directory must be trusted and
must not be concurrently mutated by an adversary. The launcher retains the
validated canonical root and checks its device/inode before each subprocess;
this rejects the tested root-symlink swap, but does not eliminate races during
file opening. The `generate` command sets Hugging Face, Transformers,
Datasets, and Diffusers offline flags for all
three stages and refuses to overwrite an existing PNG. Package smoke tests
are limited to the exact prompt and settings reported below; neither this
wrapper nor the hard-link layout improves model quality or runtime latency.

The real-package `red cube` run on 2026-09-23 used the official component
revision above and the pinned 5,959,127,264-byte GGUF with tensor policy
`BF16:8,F32:65,Q8_0:96,Q6_K:64,Q5_K:32`. CPU BF16 conditioning, 40 native
Metal DiT steps on M2 Max, and CPU FP32 VAE decode produced a 256x256 RGBA PNG
with SHA-256 `396ee177a3689ca7d9a035ab4d26ecd58a065215017df56ee64fb1d7084fd841`,
byte-identical to the earlier direct three-command path for prompt `red cube`
and seed 7. The package CLI requires Metal access: on this host the process
sandbox hid the device, while the same local command outside that sandbox
completed. This is one smoke case, not general prompt or quality validation.

For the next native text-encoder transition,
`scripts/qwen_image21_text_reference.py` captures the official pipeline's raw
processor input IDs and masks, the 14-token prefix drop, all 37 hidden states,
and the pre-final-RMSNorm embeddings. The pinned `red cube` CPU BF16 fixture
has 24 raw tokens, 10 retained tokens, and embeddings of shape `[1, 10, 4096]`.
Its payload SHA-256 is
`3edcd7bf7964237d649a43c35cd82f6d6bd7b15835fddec2b1fe42f3a89b1e07`.
After BF16-to-F32 conversion, all 40,960 embedding scalars exactly matched
the earlier conditioning bundle for the same prompt and model revision. The
fixture remains outside the repository; no weights or generated tensors are
committed. This establishes a parity target, not a native Qwen3-VL inference
implementation.

## In-process multi-seed conditioning frontier (2026-09-26)

Status: **implemented and parity-checked for two seeds; not a general
speed or image-quality promotion**. The current text-to-image
conditioner loads the official CPU Qwen3-VL pipeline and encodes the same
prompt on every separate invocation, even when only the seed changes. The
pinned pipeline encodes `prompt, image=None, device` before it prepares latents
from image dimensions and a seeded CPU generator. Existing 768px and 1024px
bundles for the same prompt have byte-identical text embeddings and masks;
their latent shapes differ. This supports a narrow in-process reuse probe,
not a persistent cache or an end-to-end speed claim.

- **Admitted default:** the existing single-request CLI, payload schema v1,
  seeded initial-noise semantics, and package `generate` path remain unchanged.
- **Guard-only opt-in:** one text-to-image prompt and one image size may request
  several distinct seeds in one conditioner process. Load the official pipeline
  and encode the prompt once; create a fresh CPU generator and standard v1
  bundle for each seed in a new `seed-<n>` subdirectory. Validate all seeds and
  output collisions before loading weights. Batch bundle files use exclusive
  leaf creation and best-effort rollback of owned files on failure; this is
  not a security boundary against a hostile same-UID process with access to
  output paths.
- **Rejected in this slice:** disk-persistent embedding cache, image-edit
  conditioning reuse, mixed prompts or image sizes, multi-output package
  publication, and any claim that AB2 or batch conditioning reduces DiT work.
- **Falsifiers:** duplicate/invalid seeds and pre-existing outputs must fail
  before model load without clobbering data; a counting test must see one model
  load, one encode, and one independent `prepare_latents` call per seed; each
  bundle must retain the v1 shape, seed, and checksums. Refresh real pinned
  batch-versus-single byte parity when the model or runtime changes. Measure
  full conditioning time per image before claiming a wall-time win.

Rollback is the existing single-request conditioner. This evidence decays if
the official prompt encoder, latent-preparation semantics, model revision, or
processor/runtime changes. Prompt-embedding equality is not image-quality
evidence, and text reuse cannot stabilize portraits across different sigma
grids.

The opt-in `--seeds 7 11` path passed 11 batch-specific CPU tests plus the
unchanged conditioner, conditioning A/B, and package tests (49 Python tests
total) in the pinned environment. With model revision
`790c92633540aa0cb11d9abf19eb46d861714758`, Diffusers commit
`8b3c707ebd3ec4881f4190cf42931da07eaf3b65`, and CPU/BF16 Qwen3-VL,
the 512px portrait batch wrote both bundles in 21.23 s
on its first run and 13.43 s on a subsequent warm run. A single seed-7 run
between them took 14.19 s; the separately prepared seed-11 input took
22.69 s. Both batch seeds' manifests and payloads were byte-identical to
their single-request counterparts (payload SHA-256s
`9fca4e6ebc57d573b28612def1482a4931e4108e05ccb345479ed6f900c4bc58`
and `8f78b243a902b5565175ef0b5313aadf9e6b2a9681188c2fa92badb61c259a2a`).
After adding exclusive leaf-file creation, a repeat batch run took 23.43 s
and both seeds' manifest and payload bytes still matched their earlier
single-request outputs. This is a small sequential observation
with cache/host-order effects, not a throughput distribution. It shows the
conditioning process can amortize model load and prompt encoding across
seeds without changing those two outputs; it does not accelerate a DiT call,
VAE decode, or the current single-output package `generate` command.

## Native text-only Qwen3-VL frontier (2026-09-23)

Status: **native encoder not admitted**. The pinned CPU BF16 bundle above is
the oracle for the next backend, not evidence that the backend exists. The
local official `text_encoder/config.json` describes 36 decoder layers with
4096 hidden units, 32 query heads, 8 KV heads, 128 head dimensions, 12288
SwiGLU intermediate units, and interleaved multimodal RoPE. Text-only prompt
conditioning must retain the official processor's token IDs and left-padding
semantics, then return the attended hidden state **before** the model's final
RMSNorm and after the pipeline's 14-token prefix drop. The vision tower and
LM head are outside this slice.

- **Admitted already:** the pinned reference capture and hybrid Python encoder
  remain the package's production path. No native encoder result may enter the
  package yet.
- **Guard-only implementation sequence:** validate the fixture and sharded
  safetensors metadata; establish exact embedding lookup parity; establish
  per-layer parity for a real prompt with explicit precision tolerances; then
  validate all 36 layers and the final pre-norm, post-drop embedding handoff.
  Only after that may the package select a native text path. Reuse generic
  matmul/norm/Metal infrastructure where its numerical contract matches; the
  Qwen3.5 layer topology itself is not an assumed drop-in implementation.
  The existing `qi21_bf16_batch_matmul` Metal kernel is a candidate projection
  primitive, but it emits F32 and uses a different reduction order. Qwen3-VL
  still needs validated BF16 module boundaries, text RoPE, GQA, masks, and
  residual arithmetic around that primitive.
- **Rejected:** claiming a full native Qwen3-VL encoder from a loader-only or
  single-layer smoke; using a quantized encoder as the sole parity reference;
  enabling QBit or fusion on this path before the BF16 reference discrepancy
  has been measured; invoking the vision branch for text-only prompts.
- **Falsifiers:** invalid fixture hashes/offsets, incorrect safetensors shard
  mapping or tensor shapes, any embedding lookup mismatch, divergent first
  layer, or final embeddings that fail the declared accuracy gate. A small
  clean prompt alone does not cover padding, multimodal IDs, or longer
  sequences; those become separate gates before broad native admission.
- **Rollback:** leave `scripts/qwen_image21_prepare_conditioning.py` as the
  default conditioning route. Any native experiment must be opt-in until the
  package's exact prompt-to-PNG regression and parity gates pass.

The scaffold DoD is synthetic corruption and shape guards for the reader and
weight loader, plus an independently calculated tiny BF16 decoder-block case.
The first **model-backed admission gate** is an actual pinned-fixture read and
an exact BF16-bit embedding lookup check against the official safetensors
shard. That gate is now observed at the current loader source: all 24 raw token
rows (98,304 BF16 scalars) matched `hidden_state_000` byte-for-byte. It does
not promote the full text encoder. Layer parity must report both maximum
absolute error and a
scale-aware error over the whole `[1, raw_tokens, 4096]` state, not just a
matching sample or a visually plausible PNG. Evidence decays when model
revision, Transformers implementation, processor template, fixture format, or
weight conversion changes.

Implementation plan for this CAUTION slice (rollback: keep the hybrid encoder
default and remove only the new opt-in native modules if falsified):

1. `src/ml/models/qwen3vl/reference.cr` plus its focused spec: reject
   corrupted or inconsistent fixture metadata/payload before exposing any
   token or hidden-state values. Real-fixture read is gated by
   `QWEN3VL_TEXT_REFERENCE_DIR`.
2. `src/ml/models/qwen3vl/weights.cr` plus its focused spec: validate the
   pinned text tensor inventory and shard bounds before reading selected rows;
   compare all 24 input embedding rows bit-for-bit with `hidden_state_000`.
   The real-weight run is gated by `QWEN3VL_TEXT_ENCODER_DIR`.
3. `src/ml/models/qwen3vl/block.cr` plus its focused spec: establish a
   synthetic first-block arithmetic check, then, after the model-backed gate,
   compare `hidden_state_001` against the pinned reference. Do not report
   text-encoder completion from a single block or synthetic-only tests.

The original focused scaffold DoD command passed 19 examples, including a
positive embedding read from a complete sparse synthetic shard:

```sh
crystal spec spec/qwen3vl_text_reference_spec.cr spec/qwen3vl_text_weights_spec.cr \
  spec/qwen3vl_text_block_spec.cr --link-flags '-fuse-ld=/usr/bin/ld'
```

With both real-artifact environment paths set at the current source state,
that focused command now passes 27 examples, including exact 24-row embedding
parity and a real layer-0 norm-vector read. The separate strict first-layer
parity spec remains red by design while backend arithmetic is investigated.

The model-backed embedding run sets both environment paths above and reports
the fixture-recorded revision, compared scalar count, and mismatch count. The
strongest pre-mortem is a wrong shard/layout mapping that passes shape checks
but silently changes embeddings; the all-token BF16-bit comparison is its
guard. The checkpoint and fixture are currently restored under
`/private/tmp/qwen3vl-artifact-UO3bIW`; this scratch location is not durable.
The local safetensors do not prove their own Hub revision: the restored shard
hashes were checked separately against the pinned Hub objects, while the
runtime loader validates tensor inventory and bounds rather than hashing all
17.5 GB on every read. A changed local shard invalidates the numerical
measurements until its identity is checked again.

The current implementation contains a guarded schema reader, an exact-shape
398-tensor BF16 inventory and bounded embedding-row loader, and a synthetic
CPU evaluator for one text decoder block. These are scaffolding, not a native
prompt-conditioning path. The synthetic block fixture checks Qwen3-VL-style
GQA, RoPE, masking, RMSNorm, and SwiGLU against a tiny independent PyTorch BF16
case; it does not establish parity for the official checkpoint. The current
model-backed loader reads the 11 decoder-block tensors as validated BF16 and
decodes them to F32 for a CPU probe. In a two-token causal layer-0 comparison
against the pinned full-prompt `red cube` reference, the experimental block
currently differs at 2,479 of 8,192 BF16 scalars: 93 in token 0 and 2,386
in token 1. The maximum absolute error is 0.0625 and relative RMS error is
0.00304. This is a **failed exact-bit gate**, not evidence of accepted layer
parity. An official CPU rerun resolved the checkpoint's attention backend to
`sdpa`: both the full 24-token run and the two-token prefix reproduced the
fixture's first two layer-0 output rows exactly. Forcing `eager` changed 2,388
of 8,192 values, all in token 1. The native eager-style block differs from
official eager at only 100 values (93 in token 0, seven in token 1; maximum
absolute error 0.001953125 and relative RMS error 0.000170). Thus backend
arithmetic, not sequence truncation or tensor loading, explains most of the
observed discrepancy. After all 36 layers, the official SDPA rerun also
reproduced all 40,960 post-drop, pre-final-RMSNorm prompt embedding values
exactly. Forcing eager on the same official model changed 38,113 values, with
relative RMS error 0.0812 against the SDPA fixture. This is a consequential
numeric backend distinction, not just bit-level noise at layer 0. The
experimental `SdpaF32` attention mode keeps score, softmax, and value-reduction
intermediates in F32 before materializing its BF16 output. It passes a tiny
PyTorch 2.6 CPU SDPA oracle while leaving the eager default unchanged. With
the real checkpoint, it reduces the first-two-token layer-0 discrepancy to
121/8,192 BF16 values (93 in token 0 and 28 in token 1), maximum absolute
error 0.001953125, relative RMS error 0.000211. **Exact-bit parity remains
red.** The next gate is to locate those residual boundary differences before
full-layer and final-conditioning parity. No native conditioning path is
enabled.

The exact-bit spec is an arithmetic discriminator, not by itself the future
release threshold for a Metal implementation. A justified tolerance must be
set against full retained-token embeddings, masks, same-seed generated images,
and quality regressions; lowering this spec to an arbitrary layer-0 threshold
would not establish that result.

A two-token BF16 boundary trace further narrows that gap. The block input and
input RMSNorm are exact; `q_proj` differs at 2 values, while `k_proj` and
`v_proj` remain exact. The attention output projection differs at 4 values,
but the post-attention RMSNorm is exact again. MLP `gate_proj` and `up_proj`
each differ at 7 values, `down_proj` at 232, and the final residual at 121.
This localizes the remaining discrepancy to low-level arithmetic around dense
projections and their composition; it does not prove a particular BLAS reduction
order or establish whole-encoder parity.

The one-ULP projection differences are consistent with F32 accumulation-order
sensitivity, but the exact PyTorch/BLAS reduction tree is not established. A
candidate 32-lane reduction is not yet a native correctness contract.

The backend discriminator is reproducible with the local, pinned BF16 artifacts
and CPU PyTorch 2.6.0 / Transformers 4.57.3:

```sh
python scripts/qwen3vl_text_layer_trace.py \
  --model-dir /path/to/text_encoder \
  --fixture-dir /path/to/reference \
  --output /private/tmp/qwen3vl-text-layer-trace.json \
  --dump-layer0-bf16
```

This diagnostic runs the full prompt and a two-token prefix through both the
checkpoint default attention backend and eager. Its JSON records the selected
backend, fixture hashes, layer-0 metrics, and the post-drop pre-final-norm
conditioning comparison; the optional BF16 sidecars allow byte-level checks
against the native block. It is an expensive CPU reference probe, not a native
inference path or a quality benchmark.

The bounded native layer sweep separates each block's own arithmetic error
from accumulated input drift. With the pinned fixture and `SdpaF32`, the first
two tokens give the following results. Layers 0–3 were independently repeated;
layer 35 comes from one bounded 36-layer run:

| Decoder layer | Isolated BF16 mismatches | Composed BF16 mismatches | Composed relative RMS error |
| --- | ---: | ---: | ---: |
| 0 | 121/8,192 | 121/8,192 | 0.000211 |
| 1 | 3/8,192 | 1,325/8,192 | 0.000560 |
| 2 | 549/8,192 | 2,921/8,192 | 0.001004 |
| 3 | 207/8,192 | 3,890/8,192 | 0.001284 |
| 35 | 1,278/8,192 | 7,879/8,192 | 0.035759 |

The composed result is the relevant warning for a future full encoder;
isolated near-parity does not certify the stack. These are two-token,
single-prompt diagnostics, not a prompt-conditioning or image-quality gate.
Both probed tokens belong to the 14-token template prefix that the pipeline
later drops. Their states can affect later tokens through causal attention,
but the measured rows are not themselves the returned conditioning. A full
raw-prompt run must compare the ten retained rows before any native handoff.
The 36-layer probe took 11 minutes 13 seconds on this CPU host while streaming
one F32-expanded block at a time; that is a diagnostic cost, not an inference
performance measurement.

```sh
crystal run scripts/qwen3vl_text_layer_sweep.cr \
  --link-flags '-fuse-ld=/usr/bin/ld' -- \
  --layers=2 --text-encoder-dir=/path/to/text_encoder \
  --reference-dir=/path/to/reference
```

The default sweep still uses only the first two tokens. Use `--layers=36` to
reproduce that prefix diagnostic; add `--full-prompt --composed-only` for all
24 raw tokens without redundant isolated-block passes.
For a single full-prompt layer-0 boundary trace, add
`--layers=1 --full-prompt --composed-only --layer0-trace-dir=/path/to/new-dir`.
The new directory contains 16 BF16 stage files and a shape- and SHA-indexed
`trace.json`; an existing directory is never overwritten.
Compare that directory with one official full-prompt CPU pass:

```sh
python3 -B scripts/qwen3vl_text_layer_trace.py \
  --model-dir /path/to/text_encoder \
  --fixture-dir /path/to/reference \
  --full24-only --native-trace-dir /path/to/new-dir \
  --output /private/tmp/qwen3vl-full24-native-comparison.json
```

The comparison requires the pinned prompt, fixture SHA, model revision, stage
shapes, and stage hashes; it reports the first divergent BF16 boundary and
separates raw prefix rows from retained rows.

## Full-prompt native conditioning discriminator (2026-09-24)

With the pinned `red cube` CPU/BF16 reference, the 24-token native `SdpaF32`
layer-0 run differs at 19,098/98,304 BF16 values across all raw rows. The
ten retained rows (raw rows 14–23) differ at 10,827/40,960 values, with
relative RMS error 0.001554. The first two raw rows still have the same
93 and 28 mismatches as the separate two-token probe, guarding the causal
prefix comparison.

The official full-prompt layer-0 pass matches the pinned fixture at
0/98,304 BF16 values, including its input. The native input is also exact.
The first native divergence is `layers.0.input_layernorm`: 39/98,304
BF16 values, all in raw row 22 (one of the retained rows), with maximum
absolute error 0.000244. `q_proj` then differs at 912/98,304 values
(23 in dropped prefix rows and 889 in retained rows). Of the 912 `q_proj`
differences, 866 are in row 22; 46 remain on rows whose RMSNorm input to
that projection is BF16-exact, so RMSNorm drift alone cannot explain the
projection mismatch. The post-attention `o_proj` differs at 6,352/98,304.
These stage counts separate the earliest RMSNorm difference from later
projection and attention differences; by themselves, they do not establish
a specific arithmetic root cause or an acceptable image-level tolerance.

An independent replay of `q_proj` on the 23 rows with BF16-exact normalized
inputs attributes those 46 differences to reduction order: PyTorch 2.6 CPU
`nn.Linear` reproduces the mismatch count and its per-row distribution, while
serial F32 dot products reproduce the native `q_proj` sidecar bit-for-bit.
The BF16 checkpoint payload, `[out, in]` shape, and loader indexing agree, so
changing the weight orientation would attack the wrong cause. This conclusion
is limited to those 23 input-exact rows; row 22 has an upstream norm difference.

The opt-in equal-input operator replay makes the operator-local comparison
repeatable with the pinned 24-row native trace. It feeds each official
PyTorch operator its **native** BF16 input sidecar, then compares the result
with the native output sidecar. The stage comparison instead compares the two
already composed paths, so it includes upstream differences:

| Layer-0 boundary | Composed official-vs-native BF16 differences | Equal-native-input operator differences |
| --- | ---: | ---: |
| `q_proj` | 912/98,304 | 47/98,304 |
| Causal attention (`attended`) | 2,287/98,304 | 61/98,304 |
| `o_proj` | 6,352/98,304 | 47/98,304 |

The equal-input `q_proj` count includes one difference on raw row 22; the
other 46 are on the 23 rows whose normalized inputs were already BF16-exact
in the composed comparison. Attention uses 32 Q heads, 8 KV heads repeated
four times, the PyTorch 2.6 CPU SDPA MATH backend, and a causal/no-explicit-mask
call. The probe rejects a non-all-visible input mask, because this fixture's
24 raw tokens are all attended. Every native stage is shape-checked and its
SHA-256 is checked against the native trace manifest, which names the pinned
fixture payload SHA. This detects accidental sidecar drift, not coordinated
edits to a sidecar and its manifest. The probe also does not authenticate the
local checkpoint's weight files; it assumes the trusted official snapshot.

```sh
python3 -B scripts/qwen3vl_text_layer_trace.py \
  --model-dir /path/to/text_encoder \
  --fixture-dir /path/to/reference \
  --full24-only --native-trace-dir /path/to/native-layer0-full24 \
  --equal-input-ops --output /private/tmp/qwen3vl-equal-input-ops.json
```

This isolates three local arithmetic differences on one CPU/BF16 fixture; it
does not prove exactness of the other operators, bound 36-layer amplification,
or establish image-quality tolerance. A smaller operator-local mismatch count
is not itself a reason to change the native reduction tree.

A bounded row-22 replay with the pinned layer-0 norm weight narrows that
first difference further: PyTorch's F32 `pow(2).mean()` produces variance
`0.0005493450444`, while the current scalar, sequential F32 accumulation
produces `0.0005493425415`. Holding the BF16 casts and reciprocal-square-root
path fixed, the latter reproduces all 39 native mismatches; replacing only
the variance with the Torch value removes all 39. An F64-accurate mean also
matches the official BF16 RMSNorm output on all 24 rows in this one fixture.
This is a concrete reduction-order falsifier, not a general guarantee for
other prompts or a fix for the 46 `q_proj` differences on RMSNorm-exact rows.

The composed 36-layer, 24-token run differs from the official
pre-final-RMSNorm retained embeddings at 37,364/40,960 BF16 values across all ten
retained rows (maximum absolute error 28, relative RMS error 0.03114). Its
fixture guard confirms that the official `hidden_state_036` retained rows
equal the official pre-final-RMSNorm embeddings at 0/40,960 BF16 mismatches.
The composed CPU diagnostic took 247.76 s wall time on this host; it is not
a Metal inference benchmark. The difference is too large to promote native
conditioning or infer image-quality parity.

Two bounded RMSNorm reduction experiments tested whether removing the first
39 BF16 differences helps the composed output. Both made the full-prompt
layer-0 input RMSNorm BF16-exact (0/98,304) and reduced layer-0 output
differences to 17,456/98,304, but neither improved the ten final retained
rows. All values below compare against the same pinned CPU/BF16 fixture:

| Variance reduction | Layer-0 output BF16 differences | Final retained BF16 differences | Final retained relative RMS |
| --- | ---: | ---: | ---: |
| Serial F32 (current source) | 19,098/98,304 | 37,364/40,960 | 0.031138 |
| F64 sum, rounded to F32 | 17,456/98,304 | 37,454/40,960 | 0.031968 |
| Adjacent-pair F32 tree | 17,456/98,304 | 37,474/40,960 | 0.032575 |

The F64 method also disagrees with a 16-value PyTorch CPU BF16 RMSNorm
counterexample; a separate 16-value counterexample distinguishes serial F32
from the pairwise method. The pairwise tree is a useful local oracle match,
not proof of PyTorch's general reduction order. Both alternatives were
rejected and the source kept its serial F32 reduction: local layer-0 parity
does not compose into a better final embedding proxy here. The final metrics
are not image-quality measurements, and one prompt cannot settle broader
tolerances. The next promotion gate is a same-seed image A/B when full DiT/VAE
artifacts are available. Until then, PyTorch GEMM reduction order in `q_proj`
remains a bounded diagnostic question, not a promoted native change.

The optional `--retained-bf16-out=/path/to/native.bf16le` exports only this
full-prompt, 36-layer result, plus a checksummed JSON sidecar. It is an
experimental discriminator, not a production model artifact. A separate
tool clones a pinned CPU/BF16 conditioning bundle and replaces only its
retained embeddings with those native BF16 values expanded to F32:

```sh
python3 -B scripts/qwen_image21_conditioning_ab.py \
  --baseline-bundle /path/to/red-cube-cpu-bf16-bundle \
  --native-manifest /path/to/native.bf16le.json \
  --output-dir /path/to/new-native-ab-bundle
```

The A/B preparation requires the baseline's ten retained embedding rows to
match the pinned official text fixture's BF16 SHA-256; the 2026-09-24 local
baseline had 0/40,960 BF16 differences from that fixture. The new bundle's
embeddings are exactly the native sidecar expanded
to F32; text masks, image masks, and seed-7 initial latents are byte-identical
to the baseline. Payload hashes and the unchanged manifest fields were
checked separately; both real bundles passed the native conditioning loader's
optional A/B spec. These checks establish an isolated conditioning input
comparison, **not** a generated-image comparison by themselves. At that
stage, the full DiT GGUF and VAE were not available locally; the same-seed
image A/B below resolves that particular gap. An explicit multi-prompt
quality/tolerance gate still remains before replacing the hybrid CPU
text-encoder route.

The fixture's whole-payload SHA, its retained-embedding tensor SHA, and each
conditioning bundle's payload SHA identify different byte streams; the A/B
manifest records them separately.

### Same-seed native-conditioning image A/B (2026-09-24)

The previously blocked image-level discriminator ran at source revision
`c883965d24e908e9e31189d95a6a0d9830883df6` on an Apple M2 Max. The
unchanged pinned `red cube` 256x256/seed-7 conditioning bundles passed the
optional Crystal A/B spec (4 examples, 0 failures). Their prompt, model
revision, masks, image shape, and initial latents match; only the retained
text-embedding tensor differs. The baseline/native conditioning payload SHA-256
values are `56bfb2e98e22d193242a66a1bf2ea905482aecbc6e1ee6ad877775d66238bade`
and `602b6fb2daa2c01cf0feb582632346b0c1071682b6402532f4b7b4fd73c49202`.

Both bundles ran for 40 steps through the same freshly built native Metal
denoiser, with the pinned community Q4 DiT GGUF (5,959,127,264 bytes, SHA-256
`51998ad7c068ce7d68e233237537900ffe874ab4d5c72e20758f5f18ceb15b8a`).
Both final latents were decoded by the same CPU/FP32 official Qwen-Image 2.1
VAE (`790c92633540aa0cb11d9abf19eb46d861714758`; safetensors SHA-256
`a07a1b7c4ee2966a1b3bdc37de9b4f983d56937e46619f709a80b6e490675417`).
The baseline PNG reproduced the earlier pinned PNG **byte-for-byte** (SHA-256
`396ee177a3689ca7d9a035ab4d26ecd58a065215017df56ee64fb1d7084fd841`).
The native-conditioning PNG SHA-256 is
`3916250a9a1d72129812e0a97e70fe48a2ab15972430431e24be4af819b60ed7`.

The native conditioning changes all 16,384 final F32 latent values relative
to baseline, with relative RMS difference `0.003412` and maximum absolute
difference `0.0909724`. The decoded RGBA images differ in 43,097/262,144
channel values across 32,888/65,536 pixels, but their mean absolute channel
difference is only `0.1793` levels on a 0–255 scale (RMSE `0.5272` levels,
maximum `28` levels); alpha differs at 131 pixels, by at most one level.
Visual inspection found the same
red-cube composition and no obvious defect. The 62.75 s versus 51.90 s
denoising times were sequential cold/warm observations, **not** a throughput
A/B or evidence that native text encoding is faster.

The source and temporary artifacts for this check are
`/private/tmp/qwen21-ab-{baseline,native}-red-cube-20260924*`,
`/private/tmp/qwen21-ab-{baseline,native}-latents-20260924`, and
`/private/tmp/qwen21-ab-{baseline,native}-20260924.png`. The native bundle
uses a `-v3` suffix. Re-run the optional A/B spec with both manifest paths,
then run `scripts/qwen_image21_generate_latents.cr` on each bundle with the
same GGUF and 40 steps, and decode each output with
`scripts/qwen_image21_vae_decode.py --device cpu --dtype float32`. The native
runner needs Metal access; the ordinary sandbox hid the device, while the
permitted Metal run saw the M2 Max. These `/private/tmp` paths are ephemeral.

The first-run latent manifests did **not** contain the consumed conditioning
payload SHA-256, so those saved output artifacts alone could not independently
prove their input binding. An additive provenance slice now retains the digest
of the exact payload bytes validated by the native conditioning reader and
writes `conditioning_payload_sha256` to each latent manifest. Its focused spec
passed 5/5 examples, including the optional real A/B bundles; the existing
corrupted-payload case still rejects a checksum mismatch. Fresh 40-step
Metal runs wrote the expected baseline/native digests above into distinct
manifests under `/private/tmp/qwen21-ab-{baseline,native}-latents-bound-20260924`.
Their latent payload SHA-256 values, respectively
`d835709261d2d36870ebd564cfb55d3d4db8a1173f1f8e8d511684c8eb7fa844`
and `9fd301aa3d74d17fb996b9a639420653d0abd24f23fd34f63e4781dfbdcc8d08`,
match the first-run payloads byte-for-byte. The CPU/FP32 VAE accepted both
extended manifests and reproduced both PNG hashes above. This closes the
conditioning-payload provenance gap for these outputs; a source/executable
attestation is outside this slice, so a manifest is not proof of the runner
binary's identity or honesty. The package validator accepts the additive
field but does not yet enforce it against its input bundle; this A/B checked
the two hashes directly. These `/private/tmp` artifacts are ephemeral.

**Decision:** this one simple prompt passes a narrow same-seed image smoke
comparison, but it does not establish perceptual parity or acceptable native
conditioning across prompts, typography, composition, resolutions, or seeds.
Keep the hybrid CPU text-encoder route as the default. The next discriminator
is a small, fixed multi-prompt/multi-seed image set with explicit visual
failure criteria, followed by a performance comparison only if that quality
gate passes. Refresh this evidence after checkpoint, GGUF, VAE, Diffusers,
Metal source/driver, or conditioning-schema changes, or if the temporary
artifacts disappear.

### Multi-prompt native-conditioning diagnostic frontier (2026-09-24)

Current frontier: extend the opt-in red-cube discriminator to two fixed prompts
(an elven forest castle and a futuristic station with a `NOVA` sign), without
changing the packaged hybrid CPU-encoder default. At each prompt, the official
CPU/BF16 bundle is the baseline; the diagnostic native path may consume its
official processor/embedding input and replace only the retained 36-layer text
output. This is **not** an independent native tokenizer or full encoder.

- **Admitted diagnostic behavior:** derive raw and retained token counts from a
  checksummed official text reference rather than a red-cube constant; require
  exact prompt, pinned model revision, prefix-drop, mask, retained shape, and
  official BF16 embedding agreement with the baseline. Clone the baseline
  bundle while preserving masks and initial latents byte-for-byte. Keep native
  use explicit and outside the package's default generation command.
- **Rejected:** silently treating a new reference as the pinned red-cube
  fixture, relaxing source checks to accept arbitrary mismatched tokenization,
  promoting native conditioning for production, or claiming image-quality or
  speed parity from two prompts and one seed.
- **Falsifiers:** a prompt/reference/sidecar mismatch; truncation or an
  unexpected processor template; a retained-row or BF16 baseline mismatch;
  changed masks/initial noise; non-finite native values; or a failed native
  Metal/VAE run. Compare composition and `NOVA` legibility visually, not by
  pixel MAE alone. A missing or unreadable sign is a task-level failure even
  if the PNGs are numerically close.
- **Rollback and decay:** the pinned red-cube diagnostic and official hybrid
  path remain available. Evidence expires on checkpoint, processor/Diffusers,
  GGUF, VAE, runner, or conditioning-schema changes. Two fixed prompts are a
  useful discriminator, not a complete prompt or seed distribution.

For this discriminator the prompts are fixed verbatim:

1. `A majestic elven castle built among ancient trees in a dense forest at dawn, white stone towers with graceful arches, narrow bridges between trees, glowing windows, a winding river in the foreground, mist and shafts of golden sunlight, intricate fantasy concept art, wide view.`
2. `A futuristic coastal city at blue hour, a silver maglev train crossing an elevated bridge toward a glass station, turquoise neon lights, flying vehicles above, wet reflective pavement, and a large clearly readable sign saying NOVA above the station entrance, cinematic science fiction concept art, wide view.`

The hybrid baseline for each is 512x512, seed 7, 40 native-Metal DiT steps,
official CPU/BF16 Qwen3-VL conditioning, and official CPU/FP32 VAE decode.
The pinned model revision is `790c92633540aa0cb11d9abf19eb46d861714758`,
the Q4 DiT GGUF SHA-256 is
`51998ad7c068ce7d68e233237537900ffe874ab4d5c72e20758f5f18ceb15b8a`,
and the VAE safetensors SHA-256 is
`a07a1b7c4ee2966a1b3bdc37de9b4f983d56937e46619f709a80b6e490675417`.
The castle and `NOVA` baseline conditioning payloads have SHA-256
`be4c1701aba493f00d65d1b1a0c53ae31d765bdc3380e22165bce10c72fa3716`
and `b2000c6c53a835c78deb9080694913e293edbc15cb20961a02d9f232a99bd00b`;
their decoded PNGs have SHA-256
`2111d0e555553648dfc14ff3b444fd9af0afa7cd3887443a049be421757bdd46`
and `501ae2554be36ee4c8ae33abbc293f224ddf51db83e544228c233b1fef9ef645`.
The initial latent tensor bytes are identical across these two baseline
bundles (SHA-256
`d03158064c86fd691927cf93258b00fac2fc8d09e14a578d0f28b4fe8358932c`).
An independent offline call to the pinned local `Qwen3VLProcessor` reproduced
each reference's complete `input_ids` and `attention_mask` byte-for-byte
(77 raw/63 retained castle tokens; 79 raw/65 retained `NOVA` tokens); its
`tokenizer.json` SHA-256 was
`aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4`.
These artifacts live under `/private/tmp/qwen21-ab-baseline-{elven-castle,nova-city}-20260924*`
and are ephemeral; the baseline images are not official end-to-end Diffusers
outputs. For arbitrary future prompt references, internally consistent hashes
alone do not prove that token IDs encode the declared prompt; the capture
process or an independent tokenizer check remains a trust boundary.

The official text-reference payload SHA-256 values for castle and `NOVA` are
`695dfc0644b0caf0626dc51c9c50f959739a157267a84e44c2232457b83eadd6`
and `4daeaa36088ff65ff8df964b489d04606cb78ab295278c0735ef20dbf246fc56`;
their manifest SHA-256 values are
`c66830e454b970673d556b05a2c02f7eadbf43cc0bce1b1b7b6eebf71b523fde`
and `4664b370f2aed97cb2591f88ee8f39dc5228577c1ef8b4991744299b48dd51a5`.
The opt-in native 36-layer `Accelerate` text runs produced BF16 retained
sidecars with SHA-256
`a40d894b1332611bf456540d14d684fef034958fdbc5efc866a13829821b2b3c`
and `8c2ef509e7864975139ecfc9aa488220e1754011509db3171e1269dea7565395`.
Relative RMS differences from the corresponding official retained BF16
embeddings are `0.0231506763` and `0.0218952444`; these are fidelity probes,
not image-quality scores. Each sidecar binds the exact reference payload and
manifest hashes. The A/B bridge accepted both, producing conditioning payload
SHA-256 values
`e075da7b38e511cb5ed35f3d0cfa3571169092800cc79bf932000591fda1698c`
and `00fd51037985b8b358749335a2a2baf0a0662c506f8c251d9e00c390853b1d0b`.
Independent byte-range checks found only `encoder_hidden_states` changed;
the masks and initial latents are identical to each prompt's baseline.

The earlier scalar castle run was interrupted after layer 0 with no output
sidecar; that partial log is not a full-stack or backend-speed result. One
real 77-token Accelerate layer had the same aggregate official-reference
error counts as a prior scalar layer, but exact backend output parity was not
established. The two completed Accelerate sweeps overlapped other work, so
their wall times must not be used as an uncontrolled performance comparison.

Both native-conditioning bundles completed the same 40-step Metal DiT and
offline CPU/FP32 VAE path as their respective hybrid baselines. The native
castle latent manifest and payload SHA-256 values are
`7a8a1cc229425c781df284dd4652a6ea4eae0216a67de573aa780a2e9d47c917`
and `1947d25fabc05b3e2b36e1e7a6a74f79ce13c87be56fd6972e80b8f08d451b30`;
the native `NOVA` values are
`e6e9bed0510aeba535339abe7a64d8decb4271619c65afab380f16eac04fe3f0`
and `2ec384d8740aea6fb4eae6ff66a9c874238b06adfad92f7d19a8eea2e342fbff`.
Each latent manifest binds the exact prompt, revision, seed 7, 512x512 image,
40 steps, and its corresponding conditioning payload SHA-256 above. The
decoded native PNG SHA-256 values are
`c3841d143241bb177ebc4aa2549a734668c36c56907068ce2d01bf0f189f274d`
and `1837d818ae2ee94d15b0c0354b161e426771988dc197301ae716eaf6ca62ad34`;
both are 512x512 RGBA under
`/private/tmp/qwen21-ab-native-{elven-castle,nova-city}-20260924.png`.
Independent byte checks and PNG inspection found that the castle retained
its towers, bridges, river, forest light, and camera composition, while the
futuristic scene retained its maglev train, glass station, flying vehicles,
wet pavement, and legible `NOVA` sign. RGB mean absolute error versus each
hybrid baseline PNG was 0.191/255 for the castle and 0.606/255 for `NOVA`;
latent relative RMS was 0.00356 and 0.01210, respectively. These image and
latent differences are descriptive probes, not quality metrics. Two prompts
at one seed support a narrow native-text compatibility finding, not general
prompt fidelity, typography reliability, performance parity, or promotion of
the native path as the default. A next falsifier would vary seeds, prompt
length and typography while preserving this same one-tensor A/B control.
The temporary images and manifests can disappear independently of this source
revision, in addition to the model/processor/runner decay triggers above.

### Photorealistic portrait A/B diagnostic (2026-09-24)

The same opt-in, one-tensor native-conditioning comparison was repeated on two
fictional adult portraits. This did not change the packaged hybrid default.
The prompts were fixed verbatim:

1. `Photorealistic editorial head-and-shoulders portrait of a fictional adult woman with medium-brown skin, short natural curls and faint freckles, sitting by a window in a quiet apartment, looking directly at the camera with a relaxed expression. Soft overcast daylight, natural skin pores and fine lines, realistic eyes and individual hair strands, shallow depth of field, 85mm portrait lens, neutral color, no heavy retouching, no illustration, no text or watermark.`
2. `Photorealistic environmental head-and-shoulders portrait of a fictional elderly man with silver hair and a weathered face, wearing a dark wool coat on a city street after rain at blue hour, looking slightly away from the camera. Warm storefront light on one side of his face, cool evening light and softly blurred wet reflections behind him, natural wrinkles and skin texture, realistic eyes and hair, 50mm portrait lens, no heavy retouching, no illustration, no text or watermark.`

Both used the pinned model revision, Q4 GGUF DiT, and VAE identified above,
512x512 output, seed 7, 40 Metal denoising steps, and offline CPU/FP32 VAE
decode. The official CPU/BF16 Qwen3-VL text output was the baseline. The
native arm64 36-layer Accelerate sweep replaced only
`encoder_hidden_states`; independent byte checks confirmed that both masks and
the initial latents remained identical within each pair. The initial noise was
also identical across prompts (SHA-256
`d03158064c86fd691927cf93258b00fac2fc8d09e14a578d0f28b4fe8358932c`).
An independent offline call to the pinned local processor reproduced each
official reference's complete token IDs and attention mask byte-for-byte:
119 raw/105 retained tokens for daylight, 121 raw/107 retained for rainy.
The native sweep was built from the current source with Apple's linker after
Crystal's default `ld64.lld` rejected this SDK's `arm64e.x1` `.tbd` entries;
the sweep binary SHA-256 was
`74cdb9db89657db64fb4757f344b6622fbaefcb2d0c5113c893dcdfb6f39ab73`.
The immutable Metal latent runner SHA-256 was
`39aa3ca65937b101033bd7bbce8fc2efe17649abd523b06e66824779110438f7`.

| Portrait | Official reference payload | Native BF16 sidecar | Baseline / native conditioning payloads |
| --- | --- | --- | --- |
| Daylight | `1f73114e45ccce4acc742794f1dcfa09d6e7e8508339e4951f3ff100461d68fd` | `7cb7ed8ce1e9ee541a98c8c14d6551f4a14ec5f505f1b0a2006b3d03fec65d80` | `9fca4e6ebc57d573b28612def1482a4931e4108e05ccb345479ed6f900c4bc58` / `83afba7717b44de8c6cbd1556a94e9431a7e331cd0d2bfbd002ae232564cf252` |
| Rainy | `aaa1f52035cf5990affab9216a7edf1b35b17a21c5a466202d570e779c6f6e49` | `2217ee0c89b1b2570b94608c211e9ce747d52a2e8972d9e7a564aad5e80afc1a` | `36afb59f8f2f087da2681bdb32f9dc493d24c7c2ecfd35ef5944db6fc827007f` / `febb6ecce97cb9739f60ec2fc9b468ef9a93c076f35b99e98f122e87da3af49e` |

All four Metal runs and CPU/FP32 VAE decodes exited successfully. Their
latent manifests bound the exact prompt, revision, seed, dimensions, 40 steps,
and corresponding conditioning payload SHA-256. The baseline/native decoded
512x512 PNG SHA-256 pairs were:

- Daylight: `8fc566c291bf575587928dfad9b7b8a605d3c77b031da23c008dfb5cb75534e0` / `8388263efbefdb0e5a0a5787fa7f42e89784d9e480dcc64cac65b11fedc3ec3d`.
- Rainy: `1912246788a8e866cb3c1578c6d99baf7b2ce2f738a2349395d5386e0e91b4c4` / `42a7c5b1e4d5817d27666391c27b7c9f9cf3f0ff35dd09bd185e1a2449db43ba`.

The baseline portraits are visibly photographic and on prompt: the daylight
frame has a direct gaze, curls, and soft window light; the rainy frame has a
silver-haired subject, warm storefront light, cool street light, and wet
reflections. Both native frames preserve face structure, eyes, hair,
composition, and lighting at normal 512px display scale. The baseline images
already smooth away some requested freckles, pores, and fine skin lines; this
cannot be attributed to the native path. The native/baseline RGB mean absolute
differences were 0.398/255 (daylight) and 0.238/255 (rainy); latent relative
RMS differences were 0.00963 and 0.00648. These are descriptive A/B distances,
not perceptual-quality or speed scores. Native retained BF16 text outputs were
not exact matches to the official reference (relative RMS 0.02071 and 0.02049;
most BF16 elements differ), so the result does not establish encoder parity.
The two concurrent GPU runs in each stage also preclude a controlled speed
comparison.

This verifies only two prompt/seed-7 image comparisons, not broad portrait
fidelity, skin-texture quality, exact embedding equivalence, or readiness to
promote native conditioning to the default. A next falsifier should vary
seeds, resolution, face angle, and fine-texture demands while keeping the
one-tensor A/B control. The PNGs and manifests currently live under
`/private/tmp/qwen21-portrait-daylight-20260924-p1` and
`/private/tmp/qwen21-portrait-rainy-20260924` and are ephemeral. Checkpoint,
processor/Diffusers, GGUF, VAE, or runner changes also invalidate this
evidence until the experiment is repeated.

### Long Russian scene and Cyrillic sign A/B (2026-09-26)

A longer compositional text-only probe used this exact Russian prompt as test
data:

> Фотореалистичная сцена ранним утром в маленьком книжном магазине Санкт-Петербурга. Пожилая продавщица в синем фартуке передаёт пакет с апельсинами молодому курьеру в жёлтой куртке, который придерживает стеклянную дверь. Рыжий кот спит на стопке газет перед прилавком; за окном видны трамвайные рельсы и два велосипедиста. Над прилавком деревянная вывеска с единственной чёткой надписью кириллицей: «ЧИТАЛЬНЯ № 7», без других букв. Тёплый янтарный свет внутри контрастирует с холодным синим снегом снаружи; средний план, естественные лица, широкая композиция.

The pinned official processor produced 244 raw tokens and 230 retained text
rows after the 14-token prefix drop, within the native probe's 256-raw-token
guard.

The official CPU/BF16 text reference payload SHA-256 was
`c5487a29449bd7335fd781e02c8372496873ba264749fa1f32a1b8735d5258d6`.
The native 36-layer Accelerate retained-BF16 sidecar SHA-256 was
`827a5bcf65abc67589448f883899d429cf0d816acb79ab203f41e9209c95b0ba`;
its relative RMS error against the official retained embeddings was
`0.01884813`, not exact parity. The guarded A/B bridge replaced only the
float32 `encoder_hidden_states`; an independent byte comparison confirmed
that both masks and all seed-7 initial latents were identical. Official and
native conditioning payload SHA-256s were respectively
`007ad14a01440a9f786ae874e78cb4aef3a3729d2768fec1a503363bf66114ab`
and `5dc709f954210e2283268ce6c7ceace4efd6e6cef58cc74e20f9369891fc9705`.

Both arms completed 512x512, seed-7, Euler-10 Metal DiT runs with model
revision `790c92633540aa0cb11d9abf19eb46d861714758`, Q4 GGUF SHA-256
`51998ad7c068ce7d68e233237537900ffe874ab4d5c72e20758f5f18ceb15b8a`,
and the same CPU/FP32 VAE decode. Their DiT times were 87.615 s
(official) and 85.924 s (native), sequential single runs that do not
establish a speed difference. Decoded official/native PNG SHA-256s were
`9c113cf0da630c7f576eeef47032afaa4873b879404ec6f42ed87594f14c015f`
and `f96a7fa5cf3627e00e3f6753a5789331040cbbbbe2ebc846b4804a407c5212d0`.
Visual inspection found nearly the same composition, subjects, doorway,
books, cat, and warm/cold lighting. The final latent cosine similarity was
`0.998954`; RGB mean absolute channel difference was `1.60/255`. These are
descriptive deltas, not quality scores. The sign is broadly recognizable, but
individual glyphs and `№ 7` are not dependable as exact typography in either
arm. This supports narrow scene-level native-text compatibility on one long
prompt, not exact encoder parity,
typography fidelity, or general prompt/seed quality. The scratch images and
manifests may disappear; processor, checkpoint, GGUF, VAE, and runner changes
invalidate the comparison.

Project-owner inspection of enlarged 10-step crops found a narrower exception:
the native rendering's adjacent `ЬН` avoids an extra glyph-like stroke visible
in the official rendering. Other letters remain imperfect, and the supplied
bookseller face crop shows small defects. This local observation does not make
the whole sign or face more reliable across seeds.

The same two conditioning bundles were then reused for independent 512x512,
seed-7, Euler-20 and Euler-40 Metal DiT runs, all decoded with the same local
CPU/FP32 VAE. The 20- and 40-step sigma schedules differ; these are not
checkpoints along one trajectory. The runner SHA-256 was
`7a39e4c304ac0697c44dbbb7f361c57c1b638aa14144ca5ad430c598cb27c7b7`;
the VAE weights SHA-256 was
`a07a1b7c4ee2966a1b3bdc37de9b4f983d56937e46619f709a80b6e490675417`.
The Q4-labeled GGUF and conditioning hashes are pinned above. Both masks and
the initial target latents remained byte-identical across the arms; only
`encoder_hidden_states` differed. The final four runner executions and four
CPU VAE decodes exited successfully after an initial sandboxed Metal attempt
and a system-Python decode attempt failed before producing outputs:

| Steps | Text conditioning | Metal DiT denoise | CPU VAE decode | PNG SHA-256 |
| --- | --- | ---: | ---: | --- |
| 20 | Official Qwen3VL (precomputed) | 328.289 s | 21.31 s | `bfb47bcf29deb82418c9508a4e7a28e195336d101176fe223f2763ddd4fa5b2a` |
| 20 | Native Qwen3VL (precomputed) | 368.979 s | 17.97 s | `08404cf8df78672895433beb8abe3de7527fc546b5fb09f8a309481aa9ad5d64` |
| 40 | Official Qwen3VL (precomputed) | 637.755 s | 17.62 s | `d87d5933dd0e32584ea5e3ec2d704277438fb0ea6cea6c2acab80496fab85d66` |
| 40 | Native Qwen3VL (precomputed) | 788.051 s | 18.42 s | `24c8b67228544368c5a4e16575832fee54ccc6da868a6fe29f5052ebace4f5cd` |

Within each step-count pair, the composition is very close and both signs
look approximately like `ЧИТАЛЬНЯ № 7`; inspection at the full 512px scale
found no defensible `ЬН` or bookseller-face winner. In this seed the 40-step
scene has a larger sign that appears more legible, but also a substantially
different arrangement of the people than the 20-step scene. It cannot be
described as a simple cleanup of the 20-step image. The owner's 10-step
face-crop concern is not disproven by the small faces in these full-frame
comparisons. These are single-seed visual observations, not a general
typography or portrait-quality result. The timing rows are sequential single
runs with precomputed conditioning, not a speed
comparison of the two encoders. There were no same-arm repeat runs or GPU
clock/thermal measurements, so the unequal DiT times cannot be attributed to
the embedding source either. Exact per-arm commands, environment, and
ephemeral PNGs live under
`/private/tmp/qwen21-russian-steps-ab-20260926-r1`; refresh the comparison
after processor, checkpoint, GGUF, VAE, runner, or Metal-route changes.

### Where the Russian A/B latents diverge (2026-09-26)

An opt-in `QWEN_IMAGE21_STEP_LATENT_DIR` now records a copy of the
post-update target latents after each solver step as `step-000.bin` through
`step-039.bin` (`32x32x64`, tokens-HWC, normalized float32 little-endian).
The directory must be new, and the observer receives a copied array so it
cannot modify the live trajectory. The focused flow-matching spec passed
16/16 examples, including an observer-mutation check. A matched two-step
official-conditioning smoke produced exactly the same final latent SHA-256
with and without snapshots:
`807537b77bb0731e9e71f8d73dc6e5035fbe12c187f0ed55bf616c7b2afd24b4`.

Both independent 40-step runs reused the conditioning, GGUF, seed, mask,
initial target latents, solver, and Metal path from the preceding A/B. Only
the Qwen3VL `encoder_hidden_states` differed. The instrumented runner SHA-256
was `98bc33d563a8b5ca26a57be1437ee43345357f6ea8658f11336ab3092a0e58d5`.
Each arm emitted 40 finite 262,144-byte snapshots; its final snapshot matched
its saved bundle byte-for-byte and reproduced the pre-instrumentation final
SHA-256 (`d3c20f...` official, `a94192...` native; full hashes in the run
logs). The runs were sequential, not concurrent. A sandboxed Metal attempt
failed before running; the bounded device-enabled runs succeeded.

At the first DiT evaluation, the starting image latent is identical in both
arms, so the step-0 difference is a direct response to the different text
conditioning. Later differences include both ongoing conditioning and
feedback from the already diverged latent. The table uses
`||native - official||_2 / ||official||_2` at the same post-update step;
the two approximate spatial ROIs are a `5x4`-token face crop (rows 9:14,
columns 20:24) and a `5x14`-token sign crop (rows 0:5, columns 18:32).

| Euler step, zero-based | Whole latent | Selected face ROI | Selected sign ROI |
| ---: | ---: | ---: | ---: |
| 0 | 0.0207% | 0.0197% | 0.0123% |
| 5 | 0.1475% | 0.1391% | 0.0719% |
| 10 | 0.5769% | 0.4791% | 0.1961% |
| 15 | 2.2918% | 1.9256% | 0.3899% |
| 20 | 4.5160% | 3.9610% | 0.7134% |
| 25 | 6.9656% | 6.5157% | 1.1037% |
| 30 | 9.0935% | 9.3082% | 1.5282% |
| 35 | 10.5552% | 11.6381% | 2.0472% |
| 39 | 11.1655% | 13.0016% | 2.5439% |

The whole-latent relative difference increased at every measured step; there
was no single late discontinuity. The selected tight face crop stayed above
the whole-latent difference from step 29 onward, but this is ROI-sensitive:
shifting that crop by one latent token yielded final differences from 9.67%
to 13.30%, and a broader `7x6`-token crop ended at 11.05%. These ROIs are
not a precise inverse mapping of VAE pixels to latent tokens, and neither
relative L2 nor a face crop is a perceptual-quality score. Official/native
final latent norms were 280.286/279.935; their ratio stayed within about 0.13%
of one across the trajectory. That argues against a gross amplitude
explosion, not against an off-manifold displacement.

The absolute cross-arm distance grows from `0.05153` after step 0 to `31.295`
after step 39 (607-fold), but the final difference is nearly orthogonal to
the initial difference (cosine `0.0169`). It is therefore not a scalar
amplification of the first-step error. Each of the 39 subsequent cross-arm
Euler-update differences has a positive dot product with the preceding
cross-arm difference (median cosine `0.888`), but these saved trajectories
cannot separate propagation of an existing state difference from a new
conditioning effect on every step. At the final step, the top 10% of latent
tokens account for 70.7% of squared cross-arm error (effective support
about 101 of 1,024 tokens). A post-hoc selected `4x4`-token hotspot at
rows 20:24, columns 4:8 accounts for 27.2% of final squared error (39.1%
at step 15); this is latent-space concentration, not a pixel-accurate face
or sign map. A crossed-pair DiT intervention below tests three saved
transitions while holding latent state or conditioning fixed.

A per-step spatial audit of all 80 finite snapshots verified both final
snapshot/bundle pairs byte-for-byte. The top 10% of tokens carried 29.12%
of squared cross-arm error at step 0, 66.00% at step 10, 80.48% at step 15,
and 70.74% at step 39. The selected rows 20:24, columns 4:8 carried 4.22%,
30.45%, 39.10%, and 27.16% at those same steps. Its absolute squared error
first reached 10% of its own final value at step 20 and 50% at step 32;
relative share and absolute magnitude answer different questions. The
approximate `5x4` face and `5x14` sign token ROIs from the table above
accounted for only 2.55% and 0.32% of final global squared error,
respectively. Their visual salience therefore cannot be inferred from the
whole-latent error ranking. The top-16 error-token sets at steps 0 and 39
overlap in only one token
(Jaccard 0.032), whereas adjacent top-decile sets have median Jaccard
0.962. Together with the first/final signed-difference cosine 0.0169, this
rejects a fixed error vector or fixed earliest hotspot across the entire
trajectory, while allowing stable localization later. These are token-space
statistics, not evidence that the selected region maps to the observed face
defect or that it has a direct perceptual-quality score. The read-only
analyzer and report are under `/private/tmp/qwen21_spatial_drift_audit.py`
and `/private/tmp/qwen21_spatial_drift_audit.md`; rerun the analyzer on the
same 80 saved tensors after any input-identity or layout change.

Equal-input four-corner native DiT probes at transition indices 10, 20,
and 39 evaluated each arm's saved pre-step state against both encoder
payloads, holding the other argument fixed in each contrast. Fresh layer
stacks built a separate prefix cache for every forward. At all three
indices, both diagonal predictions reconstructed their saved post-step
latents exactly (`65,536/65,536` Float32 values each); the predicted
paired update difference agreed with observed snapshots to max absolute
error `2.38e-7` (Float64 comparison after Float32 Euler rounding). Without
these controls, the crossed contrasts would be invalid.

For `v_ij = DiT(x_i, c_j, t)` with `i,j` official or native, define the
symmetric conditioning contrast
`C = ((v_ON-v_OO) + (v_NN-v_NO))/2` and state contrast
`S = ((v_NO-v_OO) + (v_NN-v_ON))/2`. The identity
`C+S = v_NN-v_OO` held exactly at each sample. The nonadditive interaction
is `I = v_NN-v_NO-v_ON+v_OO`; it is not a third additive part of the paired
diagonal difference. All norms below include each transition's own Euler
`|dt|`, and projections are signed along its pre-step native-minus-official
drift direction.

| Transition | Pre- to post-step drift L2 | `||dt*C||_2` | `||dt*S||_2` | `||dt*I||_2` | State/conditioning | `dt*C` projection |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 0.83737 to 1.23178 | 0.01711 | 0.47478 | 0.02061 | 27.75x | -0.001484 |
| 20 | 7.71887 to 8.58743 | 0.01585 | 0.92897 | 0.02653 | 58.62x | +0.000133 |
| 39 | 30.56281 to 31.29533 | 0.00400 | 0.94170 | 0.00505 | 235.22x | +0.000020 |

At these local transitions, feedback from the already different image
state dominates the *contemporaneous* conditioning contrast by norm. The
paired update difference is still only about 56%, 12%, and 3% of the
pre-existing drift at indices 10, 20, and 39. Conditioning's signed
projection changes sign and is not a consistently positive drift driver;
its interaction with state exceeds its symmetric main effect at each
sample. The original state difference was itself initiated by different
conditioning. These observations do not exonerate Qwen3VL, establish a
DiT implementation bug, show a VAE-manifold departure, or score visual
quality.
The opt-in scratch harness and full run log are under
`/private/tmp/qwen21-crossed-dit-20260927/`; their SHA-256 values are
`397b9658042308533c285d58bfd1d0e013d027f09e40791781c7ad62838562a9`
and `613ea6ca1d071172616bdbf6d0c7c9b4ba764996dc1014ba71ff1c35b85e43d4`.
Re-evaluate after source, GGUF, conditioning, scheduler, Metal route, or
saved-state changes; other timesteps, seeds, and prompts remain open.

A separate scheduler-parity audit found a DiT-time input mismatch relative
to the pinned official BF16 pipeline. All 40 raw scheduler timesteps,
sigmas, and Euler `dt` values are bit-identical between the reference and
native schedules. The official pipeline first casts raw `t` to the BF16
latent dtype, then divides by 1000 in BF16; the native schedule divides
raw `t` by 1000 in Float32. Consequently the DiT time value differs at
39/40 indices. At index 20, both start from raw `623.0131226`, but the
official DiT receives `0.625` and native receives `0.62301314`; the
largest absolute discrepancy is `0.002673745` at index 21. This is a
real implementation-parity gap, but it was not the *differing input*
between the two saved conditioning arms: both used the same native time
path. It may still affect how their conditioning difference propagates.
A bounded same-state, same-conditioning native DiT
intervention at index 20 then changed only `t=0.62301314` to the official
BF16-effective `t=0.625`. Its Euler-scaled output difference had L2
`0.02615` on the official-conditioning arm's saved state and `0.03846`
on the native-conditioning arm's saved state, versus the four-corner
conditioning contrast `0.01585` and state contrast `0.92897` at that step.
Both original-time diagonal Euler reconstructions were bit-exact. This
demonstrates a nonzero local DiT sensitivity, not the direction of image
quality or the accumulated effect of changing the time path for all 40
steps. The scratch harness and log are under
`/private/tmp/qwen21-timestep-counterfactual-20260927/`. Refresh after
Diffusers pipeline, latent dtype, native scheduler, GGUF, or Metal changes.

An independent same-value index-20 DiT oracle then used the pinned official
BF16/MPS checkpoint and native mixed-quant GGUF/Metal path. The saved
post-step-19 official-conditioning state was rounded once to BF16 and
supplied numerically identically to both models; all 230 conditioning rows
were already BF16-exact. Both received the same masks, shapes, and
`t=0.625`. With output shapes `1x1024x64`, the corrected native-minus-BF16
velocity difference had relative L2 `0.014126`, cosine `0.999902`, RMS
`0.019704`, and max absolute value `0.168639`; the index-20 Euler-scaled
L2 difference was `0.121686`. This is a *single-forward combined*
implementation/mixed-quant/precision/provenance contrast, not an isolated
quantization error, 40-step error bound, or perceptual score. It supports
close local vector-field agreement at this tested input while leaving
trajectory-level amplification and localized face quality open.

The first oracle readout was invalid: a direct MPS BF16 sliced-view to CPU
Float32 conversion mishandled the 230-row storage offset, shifting the
corrected output by exactly 115 Float32 rows and corrupting the tail.
The corrected readout transferred the full BF16 tensor to CPU before
slicing and widening; an independent zero-offset BF16 clone agreed for
all `65,536` output values, each BF16-exact. The original direct-view
transfer differed at `65,472/65,536` entries, so its apparent relative
L2 `1.3613` must not be used as DiT evidence. The pinned scratch oracle
scripts, guarded input/output reports, and comparison are under
`/private/tmp/qwen21-matched-oracle-20260927/`; re-run after checkpoint,
GGUF, Diffusers, Torch/MPS, masks, conditioning, or native kernel changes.

A separate CPU/float32 VAE probe re-decoded both saved endpoints to exactly
their existing PNG pixels. Decoding latent interpolants at alpha 0, 0.25,
0.5, 0.75, and 1 changed the selected face smoothly, without an observed
decoder cliff. This probes local VAE sensitivity only: the interpolants are
not valid diffusion trajectories and need not lie on the training manifold.
The reference and native decoder endpoints still differ in the face pixels
(12.36/255 mean absolute channel difference in the selected 60x69 pixel
crop, versus 4.37/255 over the full frame).

### Selectable BF16-effective DiT time (2026-09-27)

The pinned Diffusers BF16 pipeline casts the raw scheduler timestep to the
latent dtype *before* dividing by 1000. The native FlowMatch path now exposes
`QWEN_IMAGE21_TIMESTEP_PRECISION=bfloat16` to reproduce that scalar input:
round raw `t` to BF16 (round-to-nearest-even), divide by 1000, round the
quotient to BF16, then widen to Float32 for the native DiT. `float32` remains
the default because the native latent state is Float32; this option does not
make the state, weights, or full DiT computation BF16. The latent manifest
records `model_timestep_precision`. The existing per-step log's `timestep`
field continues to report the *raw scheduler timestep*, not the selected
model-time scalar.

The focused flow-match suite passed 20/20 cases, including all 40 pinned
BF16 model-time words for 1024 target tokens, raw Float32 timestep bits at
indices 20 and 21, ties-to-even, mode parsing, and callback forwarding:
`crystal spec spec/qwen_image21_flow_match_spec.cr --link-flags
'-fuse-ld=ld'`. An invalid CLI mode failed before model loading. A fresh
runner (SHA-256
`3163b2875fa31851201a16af803ad1e332247c63bf61a8e260523fcf47b26a26`)
was built from this source with the absolute `build/bridge.o` path and the
system linker. Its no-flag, two-step Float32 control reproduced the prior
final latent SHA-256 exactly:
`807537b77bb0731e9e71f8d73dc6e5035fbe12c187f0ed55bf616c7b2afd24b4`.
The BF16 two-step smoke also completed and wrote a distinct final hash
`947093960823750ee5bf0e73fc02ca3f38e38659ab655cc9eee866e7ee36e905`.

For the full comparison, both saved Float32-time 40-step trajectories were
replayed with the new BF16-time option, using the same pinned Q4 GGUF
(`51998ad7c068ce7d68e233237537900ffe874ab4d5c72e20758f5f18ceb15b8a`),
precomputed official/native Qwen3VL conditioning payloads, seed 7, 512x512
geometry, and Euler solver. Here “official” names **only the Qwen3VL text
conditioning**; all four trajectories use the native GGUF/Metal DiT. Each
new arm produced 40 finite 262,144-byte post-Euler snapshots and a final
snapshot byte-identical to its bundle. The first BF16-vs-Float32 difference
occurs at step 1 in both arms; step 0 is bit-identical within each arm.
Measured denoise times were 627.613 s (official text) and 613.462 s (native
text), sequential observations, not a performance comparison.

The table reports relative L2 percentages of *matched post-update latent*
differences. “Time effect” compares BF16 vs Float32 time with text fixed;
“text effect” compares native vs official text with time mode fixed.

| Step | Time effect, official text | Time effect, native text | Text effect, Float32 time | Text effect, BF16 time |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.000% | 0.000% | 0.0207% | 0.0207% |
| 10 | 0.313% | 0.285% | 0.577% | 0.306% |
| 20 | 1.803% | 1.031% | 4.516% | 3.624% |
| 30 | 4.471% | 2.178% | 9.093% | 7.580% |
| 39 | 6.077% | 3.094% | 11.165% | 9.329% |

The BF16-time final latent SHA-256 values were
`979fb31de351594140a21bbbd0c2c8b25fbf599c873bf6c0f0033f150e8a357b`
(official text) and
`1489585ba0897346e04b0729a604a1218435fb9b21f7e5b17a8a47aaf8bbf2ea`
(native text). In the same previously selected 60x69-pixel face ROI, the
cross-text RGB MAE decreased from 12.36/255 with Float32 time to 3.64/255
with BF16 time; full-frame cross-text MAE decreased from 4.37/255 to
3.31/255. The BF16-vs-Float32 pixel MAE was 11.74/255 in that face ROI for
official text but only 1.06/255 for native text. These are descriptive
same-seed differences, not ground-truth image-quality scores. Visual
inspection found the composition and broad sign preserved but some clothing
and face shading changed; no defensible improvement in eye or glyph fidelity
was established. The VAE was held fixed and decoded both outputs successfully,
so these changes originate before VAE; neither an off-manifold latent nor a
VAE defect is demonstrated.

The replay inputs, compiled runner, four endpoint bundles, two new PNGs,
per-step snapshots, and comparison script are under
`/private/tmp/qwen21-bf16-time-russian-20260927.nKrSo3/` and may expire.
The comparison script checks manifest identity, finite snapshots, final
snapshot/bundle equality, and first divergence; its spatial ROIs are only
approximate latent regions, not VAE-exact pixel maps. A full official BF16
DiT trajectory on the same conditioning and initial latents was subsequently
captured below. Native Float32 latent states, the Float64 intermediate trig
in native timestep embedding, mixed GGUF quantization, and the Qwen3VL
projection mismatches remain separate candidate sources. Recheck after
source, compiler, GGUF, conditioning, VAE, Torch/Diffusers, device/OS, or
Metal-route changes.

### Matched official BF16 DiT latent trajectory (2026-09-27)

The pinned Hugging Face BF16/MPS DiT was run for all 40 steps with the
pipeline-default KV cache, the exact official-Qwen3VL conditioning payload
SHA-256 `007ad14a01440a9f786ae874e78cb4aef3a3729d2768fec1a503363bf66114ab`,
and the same BF16-exact initial target latent SHA-256
`d03158064c86fd691927cf93258b00fac2fc8d09e14a578d0f28b4fe8358932c`
consumed by the native runs. The source
checkpoint revision was `790c92633540aa0cb11d9abf19eb46d861714758`;
the compared native GGUF SHA-256 was
`51998ad7c068ce7d68e233237537900ffe874ab4d5c72e20758f5f18ceb15b8a`.
Each of the 40 official BF16 post-step states was widened to Float32 for
comparison.
The initial latent was byte-identical; independently, the same-input native
step-0 velocity and Float32 Euler update reconstructed the saved native
step-0 state bit-for-bit (65,536 values). An initial apparent noise mismatch
was an audit error: a *final* native latent bundle had been mistaken for x0.

| Completed steps | 1 | 10 | 20 | 40 |
| ---: | ---: | ---: | ---: | ---: |
| Native BF16-time post-state relative L2 to official BF16 state | 0.1805% | 2.3936% | 9.5513% | 22.7345% |

The denominator is the official state norm. This is a progressively growing
trajectory difference, not a measured VAE failure or a perceptual quality
score. At step 40, the older matched-input Float32-time native trace was
23.6411% from the official state, versus 22.7345% for native BF16 time;
the improvement in this numerical proxy does not establish better faces or
text. Both traces used the *official* text payload. The separate native-text
trace has a different conditioning SHA and was not used for this comparison.

Independent teacher-forced DiT forwards held the BF16-exact latent, text,
mask, shapes, and effective timestep fixed. Native mixed-Q4 GGUF/Metal versus
official BF16/MPS target-velocity relative L2 was 2.7252% at index 0,
1.3638% at index 20, and 4.6690% at index 39 (official velocity norm as
denominator). These include quantization, kernel, arithmetic, and provenance
differences; they do not isolate any one operation. The saved official MPS
post-states at indices 0, 1, 19, 20, and 39 were reconstructed bit-for-bit
(65,536 values each) with Float32 `dt` times BF16 velocity, a BF16-rounded
product, Float32 addition, and a BF16-rounded state. Pinned Torch CPU scalar
promotion instead pre-rounds `dt` to BF16 and misses 270 post-step values
already at index 0. The MPS trace checked its manual formula against the
scheduler at every step; it did not save the intermediate product, so exact
product behavior is inferred from the post-state rather than observed
separately. With the same teacher velocity but the native Float32 solver,
the first post-state was still 0.1671% away from official; the actual native
post-state was 0.1805% away. These counterfactual distances are not additive
causal shares.

At index 20, the native and official input states had already separated by
9.5513%. Holding the *native* DiT fixed while switching only its input from
the official state to the native state changed its velocity by 20.5430%
(denominator: native velocity at the official state). This is much larger
than the 1.3638% same-state native-versus-official velocity contrast, so
feedback through the evolving state dominates the realized local discrepancy
at this point. The state difference itself arose from earlier DiT and solver
differences; this is not an exoneration of DiT or proof that the state dtype
alone is the cause. A fixed CPU/Float32 VAE decoded the endpoints; its prior
local interpolation probe showed no decoder cliff, but did not prove that
the trajectories occupy the same learned manifold.

The official scratch source is under
`/private/tmp/qwen21-official-trajectory-20260927/`; its 40 snapshots,
manifest, and decoded image are under `official40-cache-default/`;
the native equal-input forwards and split report are under
`/private/tmp/qwen21-native-matched-forward-20260927/`. These are ephemeral
local artifacts. Refresh the comparison after source model, GGUF,
conditioning, scheduler, cache semantics, Torch/MPS, Metal kernel, or VAE
changes. The next controlled intervention is an opt-in BF16 latent-state
update, retaining the current Float32 path as rollback. Its matched 40-step
and decoded-image comparison follows below.

### Opt-in BF16 latent-state update and 40-step A/B (2026-09-27)

`QWEN_IMAGE21_LATENT_STATE_PRECISION=bfloat16` now selects BF16-exact Euler
states independently of `QWEN_IMAGE21_TIMESTEP_PRECISION`. It rounds the
initial state, each DiT target velocity, each Float32-`dt` product, and each
updated state to BF16 with round-to-nearest-even; stored snapshots remain
Float32 containers of BF16-exact values. This follows the observed official
MPS post-state arithmetic, not the pinned Torch CPU scalar-promotion path.
The default remains `float32` with its previous operation ordering; BF16
state with Adams-Bashforth 2 is rejected rather than implying unverified
official semantics. The output manifest records `latent_state_precision`.
The mode does not change GGUF weights or Metal transformer arithmetic.

The focused flow-match suite passed 29/29, including an official MPS
coordinate that distinguishes Float32 from BF16-pre-rounded `dt`, a 16-word
official first-step slice, finite/overflow guards, callback states, and
default-path parity. An opt-in two-step Metal smoke emitted finite BF16-exact
states and a final snapshot equal to its bundle. A no-flag two-step Metal
smoke on the final runner reproduced the prior Float32 bundle SHA-256
`807537b77bb0731e9e71f8d73dc6e5035fbe12c187f0ed55bf616c7b2afd24b4`.
The matched 40-step run
used the same source revision, GGUF, official-Qwen3VL payload, seed 7,
initial state, Euler schedule, BF16-effective model times, and fixed
CPU/Float32 VAE as the BF16-time-only control above. All 40 BF16-state
snapshots were finite and BF16-exact, and the final snapshot matched the
bundle. Its final bundle SHA-256 was
`4fb1a867d0772f93190f4e7e7aa4a6925d9465f4ea7cdbf086a388953e17fdb1`.

| Completed steps | 1 | 10 | 20 | 40 |
| ---: | ---: | ---: | ---: | ---: |
| BF16-time, Float32-state relative L2 to official | 0.1805% | 2.3936% | 9.5513% | 22.7345% |
| BF16-time, BF16-state relative L2 to official | 0.1569% | 2.3570% | 9.1774% | 21.2774% |

An independent read-only recomputation of all 40 paired post-Euler snapshots
found strictly increasing relative L2 **and** absolute RMSE at every completed
step. The BF16-state trace first exceeded 1% at step 7, 5% at step 15, 10%
at step 21, and 20% at step 35. The largest single relative-L2 increase was
0.8608 percentage points into step 23; the largest absolute-RMSE increase was
0.01142 into step 39. There is no isolated failed denoising step in this
trace: a nonzero first-step discrepancy grows under repeated DiT/Euler
feedback. This monotonicity does not assign a causal share to quantization,
Metal arithmetic, or the solver. All 40 official step files matched their
per-step hashes, and all 40 native BF16-state files matched the run log and
were finite and BF16-exact. The existing scratch comparison script cited
below checks source/payload/solver manifests, all steps, and endpoint hashes;
the all-step recomputation uses the same files and Float64 metric arithmetic.

The BF16-state trace was closer to the official *latent* state at all 40
steps, but the final 21.28% residual is large. A separate native forward at
index 20, holding the DiT implementation and text fixed but supplying the
new native step-19 state, reduced native velocity distance to the official
teacher velocity from 20.5982% to 19.0101%. For comparison, the same-input
native-vs-official DiT difference was 1.3638%. Thus matching the scheduler
state arithmetic reduces a feedback-amplified discrepancy; it does not
identify the first divergent internal DiT operation or isolate quantization.

The same decoder produced a 512x512 PNG for each endpoint. Whole-frame RGB
RMSE to the official image moved from 21.63 to 20.57/255, while a fixed
80x105 face rectangle moved from 26.65 to 26.79/255. The latter is slightly
*worse*, and these pixel distances are alignment-sensitive proxies, not
perceptual quality or evidence that the eye defects are fixed. Visually the
new and old native images remain similar and both differ from the official
vendor's clothing and face. The safe conclusion is better numerical
trajectory agreement, with face quality unresolved. Next discriminate the
first internal DiT boundary on identical x0/text/time: compare official and
native image/text projections before block 0, then block-0 output; only if
the pre-block tensor agrees should mixed-Q4 block weights and Metal kernels
be isolated with equal activation inputs.

The opt-in run, 40 snapshots, numeric comparison script, new-state index-20
forward, and decoded image are under
`/private/tmp/qwen21-bf16-state-20260927.b6UNJF/` and may expire. Refresh
after model/GGUF, conditioning, schedule, Torch/MPS, Metal, or VAE changes.

### Equal-input DiT internal drift at index 0 (2026-09-27)

The pinned official BF16/MPS and native mixed-GGUF/Metal DiTs were captured
on the same Qwen3VL conditioning payload (`007ad14a...66114ab`), initial
latent (`d0315806...8358932c`), and effective model time 1.0. The official
one-forward velocity reproduced its earlier BF16 SHA-256
`f35c27adee76539f7dbe2771213c3122402618d553fadf915cf31e99a7300401`;
the native 32-block resident route reproduced its earlier Float32 target
velocity SHA-256
`3d3d1112987eef9e1ebdbd36aeb6c2da955295d349f8096089f7792a3e707791`.
Full official BF16 tensors were made contiguous and transferred to CPU
*before* widening or slicing; native Float32 captures came from the actual
resident path. Both capture manifests checked tensor shapes, finite values,
file hashes, and the input identity.

Before block 0, the text prefix was 0.1831% and the image target 0.1657%
from official (relative L2). Rounding the native image projection to BF16
made 4,194,139/4,194,304 target values exact, with 0.000788% relative L2;
the text prefix still differed by 0.1208%, with only 429,348/942,080
BF16-rounded values exact. After block 0, relative L2 was 0.3622% for text
and 0.4398% for target. These are *equal-input internal* observations, not
evidence of a VAE failure or proof of a single bad block kernel.

The text projection was split further. Native text normalization, rounded
to BF16, matched the official output in all 942,080 values. The first
linear projection was the first measured text divergence: baseline
BF16-rounded output differed by 0.159681% and matched 630,210 values.
An isolated scratch intervention rounding *only* the normalized input
before that matmul reduced the projection difference to 0.004931% and
matched 941,807 values. Its full target-velocity difference to official
decreased only from 2.725202% to 2.702657%. This establishes a real
text-projection precision boundary but not the dominant full-DiT error.

An additional scratch control rounded all text projection stage boundaries
to BF16. Its final text projection difference after BF16 rounding fell
from baseline 0.120819% to 0.055212%, but its full target velocity was
2.725973% from official, slightly worse than baseline. At the GELU boundary
it still differed by 0.115575% (677,910/942,080 BF16 values exact), despite
the preceding linear output differing by only 0.004931%. A standalone Torch
2.6.0/MPS `GELU(approximate="tanh")` on the captured official BF16 input
reproduced the hooked official GELU output exactly; the same Torch CPU BF16
operator matched only 678,640/942,080 values (0.115504% relative L2).
Thus this runtime's GELU arithmetic is another specific text-stage parity
boundary. Neither text-only intervention established better image quality.

The checked GGUF payloads for `img_in`, `txt_in.text_norm`, both text linears,
both time linears, `modulation`, and `norm_out` equal the pinned official
checkpoint values bit-for-bit (the text norm is an exact BF16-to-Float32
widening). This rules out static conversion error for those weights, **not**
mixed quantization elsewhere: block-0 Q/K are Q8_0 and V is Q6_K. A
CPU-only dequantization audit against pinned official BF16 tensors measured
weight relative L2 of 0.57575% (Q), 0.57448% (K), and 1.83678% (V), with
direct `[out, in]` orientation. This is static weight error, not a measured
contribution to the generated image; it cannot explain a pre-QKV gap. The
first-block attention input already differs by 0.3777% for target tokens,
and the tanh gate by 0.2562%. A pinned Torch 2.6.0/MPS capture of the
official Fourier time features, cast to BF16 at the source module's consumer
boundary, matched an independent CPU reproduction in all 512 values (raw
BF16 SHA-256 `661d6707...0cb85`). These features differ from native
Float64-trig/F32 features rounded to BF16 in 5/512 values (0.02446%
relative L2). A scratch-only, full 32-block Metal forward replacing *only*
the native time features with those official MPS BF16 values (widened to the
resident Float32 input) passed a SHA guard immediately before
`timestep_linear_1`; its text-path tensor hashes stayed identical to
baseline. The official-relative target gate difference barely changed from
0.2561683% to 0.2561196%; the block-0 modulated attention input changed
from 0.3777360% to 0.3779579% (worse). Target velocity changed from
2.7252019% to 2.7201716% relative L2, with the intervention output SHA-256
`3c2276b92707d101a501e10eb2371800450739f771a1cb4a30d915323be1e066`.
Thus the five Fourier-value mismatches contribute a small amount to the
full output distance but do not explain the gate or first-block drift.

A separate paired Torch 2.6/MPS BF16 versus native Metal replay of the
timechain, using the exact official Fourier BF16 input and byte-identical
BF16 weights for both time linears, modulation, and `norm_out`, isolated the
next boundary. The native first time linear, rounded to BF16, matched the
official output in all 8,192 values. Without an intervening BF16 rounding,
the native SiLU output matched only 6,124/8,192 official BF16 values. Feeding
the *rounded* first-linear output to the same native Metal SiLU instead
matched all 8,192. The next native linear from that rounded SiLU output
matched 8,183/8,192 official BF16 values, leaving a small separate matmul
arithmetic difference. With BF16 rounding at each remaining timechain stage,
the second SiLU still differed at 9/8,192 values, modulation at 6/32,768,
and `norm_out` scale at 1/8,192. The selected block-0 gate differed at
1,254/5,136,384 BF16 values: only two modulation coefficients differed,
repeated over 1,024 target and 230 prefix tokens. The official standalone
modulation gate reproduced the full-forward, pre-`tanh` block-0 gate exactly,
avoiding a mistaken
pre-/post-`tanh` comparison. This establishes the first timechain divergence
under equal BF16 features as a missing intermediate BF16 boundary, not an
incorrect Fourier formula, wrong weight payload, or intrinsically different
SiLU formula. It does **not** establish that this boundary dominates
full-DiT velocity or visual quality. A guarded full-forward A/B used exact
official time features and only an RNE cast between the first time linear
and SiLU, comparing the consumed gate and velocity against the existing
official-feature native baseline. This guarded
32-block A/B used identical x0, conditioning, model, and official time-feature
hashes; image and text projections remained byte-identical. Although the
single cast fixes the isolated SiLU1 BF16 output, the official-relative
target velocity **worsened** from 2.720172% to 2.736765%. The target
post-`tanh` gate went from 0.256120% to 0.256490%, and the modulated
attention input from 0.377958% to 0.378126%. Its target velocity SHA-256 was
`cd43ab5ec0f978c205266a3704de1639be4eac0334b3a3170494964f7988d82e`.
Thus this first BF16 boundary is real but not an individually promotable
full-output correction. A separate scratch treatment rounded all six BF16
timechain boundaries with the same pinned inputs. It improved the target
post-`tanh` gate from 0.256120% to 0.169585% and the modulated attention
input from 0.377958% to 0.348730%, yet **worsened** official-relative target
velocity from 2.720172% to 2.868087% (its velocity SHA-256 was
`9b591779cbc737040e9b1a0ecebdf5c741e22c6b3e35f6df6de35dbf04d2964a`).
The two native velocities differed by 0.886629% relative L2. A root-run
independent repeat of the all-six-boundaries 32-block forward, with a
separate output directory, reproduced its target-velocity SHA-256 exactly.
These A/B results were independently recomputed from raw tensors; both
treatments kept the image/text projections and pre-block-0 tensor byte-identical to
the official-feature native baseline. This is a concrete local-parity versus
global-output mismatch. It does not identify the downstream cause or prove
a face-quality change. The next discriminator was an observational
per-block error map, followed by an equal-input block replay to separate
new local error from propagation.

Official internal captures and their manifest are under
`/private/tmp/qwen21-dit-internal0-official-20260927/`; native boundary,
text-stage, and intervention captures are under
`/private/tmp/qwen21-dit-boundary0-native-20260927/`; the hash-gated
comparator is under `/private/tmp/qwen21-dit-boundary0-compare-20260927/`.
The selected block-0 Q/K/V payload hashes and weight-error audit are in
`/private/tmp/qwen21-block0-qkv-weight-audit-20260927.json`.
The paired timechain captures, isolated Metal SiLU replay, and BF16 canary
are under `/private/tmp/qwen21-timechain-boundary-20260927/`; the independently
recounted staged mismatches prevent claiming exact parity.
The successful time-feature intervention is under
`/private/tmp/qwen21-dit-boundary0-native-20260927/time_feature_official_mps_intervention_retry1/`;
the first-time-linear BF16-cast full-forward output is under
`/private/tmp/qwen21-timechain-boundary-20260927/timechain_first_linear1_bf16_rne_full_forward/`;
the all-timechain-boundaries output is under
`/private/tmp/qwen21-timechain-boundary-20260927/timechain_all_boundaries_bf16_rne_full_forward/`;
the independent repeat is under
`/private/tmp/qwen21-timechain-boundary-20260927/all_boundaries_root_repeat/`.
The original all-boundaries scratch report's embedded
`build_command`/`launch_command` strings retain
the earlier runner basename, while the actual all-boundaries binary was
`native_timechain_full_forward_all` (SHA-256
`a9cada6be0afcb4d798c85a3bfab2a5724f342b326e227ab3c4151bc0afed894`).
Treat those two report strings as stale provenance, not executable evidence;
an earlier scratch attempt imported the repository transformer instead of
the instrumented copy and was excluded after its missing capture failed the
guard. The retry added a model-free import canary and resident-input SHA gate.
These artifacts are ephemeral. Refresh after model/GGUF, conditioning,
Diffusers/Torch/MPS, Metal kernel, time semantics, or VAE changes.

### Selected post-block DiT state map at index 0 (2026-09-27)

An observational six-checkpoint capture compared the pinned official
BF16/MPS DiT with the native mixed-GGUF/Metal resident path at the same
index-0 x0, official Qwen3VL conditioning, and effective model time 1.0.
The native run injected the *official* MPS BF16 Fourier time features,
widened exactly to Float32, so these measurements apply to that controlled
time-feature route rather than the default native Fourier implementation.
Official forward hooks saved complete BF16 module-return tensors before
widening; native same-command-buffer copies saved `next_hidden_buf` after
the final FFN residual, before each buffer swap. Both are joint
`[230 text, 1024 image, 4096 hidden]` states. All capture hashes, shapes,
finite checks, and input gates passed. The official target-velocity SHA-256
was the canonical `f35c27ad...0401`; native was the prior official-feature
control's `3c2276b9...e066`. The block-0 snapshot bytes also matched each
path's earlier independent capture, ruling out observable capture-induced
changes in those controls.

| Block output | Image-token hidden-state rel-L2 | Image-token hidden-state RMSE | Text rel-L2 |
| ---: | ---: | ---: | ---: |
| 0 | 0.4403% | 0.02869 | 0.3622% |
| 4 | 0.6849% | 0.05402 | 0.8139% |
| 8 | 1.6458% | 0.09784 | 1.2041% |
| 16 | 5.5086% | 0.27023 | 1.4255% |
| 24 | 6.4548% | 0.38007 | 1.5646% |
| 31 | 3.7403% | 0.84547 | 3.5111% |

Relative L2 uses the official state norm at the same checkpoint. Its image
drop from block 24 to 31 is **not** recovery: the official image-state norm
grows from 12,059 to 46,293, while image absolute RMSE more than doubles.
The largest sampled image relative-L2 increase is between blocks 8 and 16;
the largest sampled L2 change in the native-minus-official error vector is
later, between 24 and 31.
These are cumulative state differences, not isolated per-block causal
contributions. BF16-rounding native snapshots for comparison did not erase
the gap. The finer map below narrows the growth interval; neither map alone
can name a bad block or blame Q/K/V quantization, arithmetic, or the VAE.

The scratch-only official manifest, native report, raw states, and SHA-gated
comparison are under `/private/tmp/qwen21-block-drift-map-20260927/`.
An initial official capture attempted to hook the Float32 temporal projection
before its BF16 consumer cast; it was incomplete and is excluded. The
corrected capture hooks the BF16 input to the timestep embedder. These
local artifacts may expire; refresh after model/GGUF,
conditioning, Diffusers/Torch/MPS, Metal code, or time semantics change.

### Every-block DiT state map at index 0 (2026-09-27)

A second scratch capture saved all 32 post-block states on both routes with
the same inputs and official-MPS time-feature intervention as the six-point
map. The official and native velocity SHA-256 gates again matched
`f35c27ad...0401` and `3c2276b9...e066`, respectively. All six overlapping
block snapshots matched the previous run byte-for-byte on *both* routes;
all 32 full states were finite. This is a single equal-input DiT forward,
not a 40-step denoising trajectory. The numbers below are for the 1,024
image-token rows of the post-block hidden state, not decoded pixels:

| Post-block | Relative L2 to official | Absolute RMSE | Adjacent error-vector change RMSE |
| ---: | ---: | ---: | ---: |
| 0 | 0.4403% | 0.02869 | — |
| 8 | 1.6458% | 0.09784 | 0.07762 |
| 13 | 4.5896% | 0.24940 | 0.18692 |
| 14 | 5.1100% | 0.27161 | 0.20605 |
| 27 | 7.7751% | 0.39985 | 0.15834 |
| 28 | 9.0978% | 0.44294 | 0.21058 |
| 29 | 11.0634% | 0.52874 | 0.32815 |
| 30 | 13.1201% | 0.74408 | 0.52692 |
| 31 | 3.7403% | 0.84547 | 0.45536 |

The adjacent column compares `(native - official)` after this block with
that vector after the immediately preceding block, element by element.
It is not a teacher-forced measurement of the block's intrinsic error.
There is no single early discontinuity: relative and absolute differences
grow through blocks 9–14, and the largest adjacent image-token shift is
29→30. The apparent relative-L2 recovery at 31 is a denominator effect:
the official image-state norm jumps from about 11,615 after block 30 to
46,293 after block 31, while absolute RMSE increases from 0.744 to 0.845.
Post-hoc BF16 rounding of native snapshots does not remove the gap. This
map narrows where the *observed* divergence accelerates; a fixed-input
single-block replay is required before blaming block 30, its quantized
weights, or a specific Metal kernel. The replay below supplies that control.

The all-32 official manifest, native report, raw states, and CPU-only
comparison are under `/private/tmp/qwen21-block-drift-all32-20260927/`.
The reported percentages and RMSE values were independently recalculated
from raw Float32 files for blocks 0, 8, 13–16, and 27–31. These artifacts
are ephemeral; refresh after input, model/GGUF, runtime, kernel, or time
feature changes.

### Fixed-input block replay at index 0 (2026-09-27)

To separate accumulated input drift from a block's own discrepancy, a
scratch-only runner replayed native Metal blocks 13 and 30 with the exact
official post-previous-block BF16 states widened to Float32. The official
MPS BF16 modulation projection was widened exactly and selected per token
with the same prefix/target layout. A separate block-30 resident-route
canary used the native captured post-block-29 state and native modulation:
its standalone output matched the full native post-block-30 Float32 tensor
byte-for-byte (SHA-256 `c7cb3679...a900d`, zero RMSE). Thus the standalone
API reproduced this measured native block before teacher-forced comparison.
All input, source, tensor, shape, finiteness, and model hashes passed their
guards. The first sandboxed GPU attempt stopped before any block calculation
because `MTLCreateSystemDefaultDevice()` returned nil; one authorized retry
with GPU access initialized Apple M2 Max and completed. The failed attempt
is not counted as a model result.

| Native block on official input and official modulation | Target hidden-state rel-L2 to official output | Target RMSE | Prefix rel-L2 |
| --- | ---: | ---: | ---: |
| 13 (official post-block 12 input) | 0.8695% | 0.04725 | 0.2721% |
| 30 (official post-block 29 input) | 2.0084% | 0.11390 | 0.3088% |

For block 30, a further replay held **native modulation fixed** while
switching only the hidden input between official and native post-block 29.
The target error vector has the exact identity
`N(native_pre) - O_post = [N(official_pre) - O_post] + [N(native_pre) - N(official_pre)]`,
where `N` is the same native block with the same modulation. The observed
post-block-30 target discrepancy was 13.1201% relative L2 / 0.74408 RMSE.
The same-input block term was 2.0145% / 0.11425; the input-drift transport
term was 12.9649% / 0.73528, each normalized by the official post-block-30
norm. Their vectors had cosine -0.000192 and reconstructed the observed
error with zero Float64 residual. These percentages are vector norms, not
additive causal shares. The incoming target RMSE was 0.52874 after block 29;
the native block mapped that input difference to 0.73528 RMSE (1.39x in this
one direction). The transported input difference dominates the *cumulative*
post-block-30 discrepancy; this decomposition does not partition the
adjacent change in error vectors from block 29 to 30. A real ~2% local
equal-input gap remains. Changing native to official modulation
on the official hidden input moved the block-30 target output by only
0.01726 RMSE; it did not remove the local gap.

This locates numerical divergence inside the DiT, before the VAE, and
rejects block 30 as the sole origin of the 13.12% cumulative difference.
It does **not** establish which earlier block is the dominant source or
predict facial quality from hidden-state L2 alone. The guarded report and
raw outputs are under `/private/tmp/qwen21-block-fixedinput-20260927/` and
may expire. Refresh after model/GGUF, inputs, official runtime, Metal code,
or time/modulation semantics change. The controlled weight/route split below
further narrows the local gap.

### Equal-input DiT weight-versus-route split (2026-09-27)

A scratch-only three-arm replay held the official input and modulation fixed
at blocks 13 and 30, with the same prefix/target layout and Metal block
implementation. Arm A used the existing mixed-GGUF projection weights and
quantized kernels. Arm B dequantized the **same** six GGUF projections to
Float32 and used a common Float32 Metal GEMV route. Arm C used the official
BF16 projection weights widened exactly to Float32 on that **same** route.
The six projections were Q, K, V, attention output, fused gate/up, and MLP
output; Q/K norm weights remained native and matched the official widened
weights exactly. The official gate/proj order was checked against the pinned
Diffusers source and the native SwiGLU interpretation. A's two full-output
hashes matched the preceding fixed-input replay byte-for-byte. A second
run saved all six full Float32 outputs, whose hashes matched the first run;
their target metrics below were independently recomputed against the
SHA-gated official BF16 outputs widened to Float32.

| Block, target hidden state | A: mixed GGUF | B: same GGUF weights, F32 route | C: official BF16 weights, F32 route |
| --- | ---: | ---: | ---: |
| 13 relative L2 to official | 0.8695% | 0.8693% | 0.4154% |
| 30 relative L2 to official | 2.0084% | 2.0089% | 0.5785% |
| 13 absolute RMSE | 0.04725 | 0.04724 | 0.02257 |
| 30 absolute RMSE | 0.11390 | 0.11393 | 0.03281 |

At block 30, A and B differ by only 0.0289% of the official target-state
L2 norm, while B and C differ by 1.9214% of that same norm; at block 13
the corresponding distances are 0.0132% and 0.7715%. These distances are
not additive shares of the teacher error. They were recomputed from raw
outputs with the **official teacher** norm; the report's pairwise fields
instead use the right-hand arm's norm. Under the controlled F32 route,
the GGUF-versus-official weight payload accounts for much more of these
two *local* output differences than quantized-versus-F32 projection
dispatch does. The largest static weight error is the Q5_K fused gate/up
projection (about 3.74% relative L2 in block 13 and 3.79% in block 30);
V and MLP output are Q6_K (about 1.8–2.1%), while Q/K/attention output
are Q8_0 (about 0.5–0.6%). Static matrix error alone does **not** establish
which projection dominates the block-output error; a selective swap is
needed. An initial selective-swap scratch harness stopped in CPU preflight
before any GPU forward because its shard-size guard serialized a 4.26 GB
file size as Int32; the corrected measurement is recorded below.

Arm C's nonzero residual is not a pure Metal-arithmetic measurement:
the official BF16 weights are widened, but the block still executes via
native F32 Metal operations rather than official BF16 MPS operations.
This single-input, two-block experiment does not prove that a different
quantization policy improves the 40-step trajectory, facial detail, text,
or final images. The reports do not self-bind the scratch runner source or
native Git revision, so their method lineage must be refreshed for a later
audit; independent raw-output recomputation and the prior A canaries are
the available controls here. The first-run report and raw-output replay
manifests are
`/private/tmp/qwen21-quant-vs-metal-20260927/gpu_run.json` (SHA-256
`12a2e094...a5c7816`) and `gpu_replay.json` (SHA-256
`1b7d7e4b...839c30`); these scratch artifacts may expire. Refresh after
GGUF/model, source checkpoint, input/modulation, or Metal route changes.

### Fixed-input block-30 projection-family swaps (2026-09-27)

The follow-up scratch runner retained the same official pre-block-30 hidden
state, modulation, teacher output, and Float32 Metal projection route as arm B
above. It independently re-created B and C byte-for-byte before replacing one
projection family at a time with official BF16 weights widened to Float32;
native Q/K norm weights stayed fixed. The two control output SHA-256 values were
`55780d42...306e31a` (B) and `63610d86...2bed38` (C), identical to the prior
raw-output replay. CPU preflight pinned the official checkpoint shard, GGUF,
inputs, source SHA-256 `2c135852...d421833d2`, and compiled binary SHA-256
`cdc39bbf...138b1d29`. The sandboxed launch had no Metal device; one
device-enabled launch on Apple M2 Max completed all arms without changing those
inputs or the runner.

| Block-30 target output on identical input | Relative L2 to official | Absolute RMSE |
| --- | ---: | ---: |
| B: all six GGUF projections dequantized to Float32 | 2.008916% | 0.11393194 |
| Only fused gate/up from official | 1.209111% | 0.06857250 |
| Only MLP output from official | 1.818562% | 0.10313637 |
| Only V from official | 1.917261% | 0.10873390 |
| Q, K, and attention output from official | 1.992175% | 0.11298249 |
| C: all six projections from official | 0.578489% | 0.03280793 |

Root independently checked the SHA-256 and 20,545,536-byte size of all six
raw Float32 outputs and the teacher, verified finite values, and recomputed
every target relative L2 and RMSE in Float64. The fused Q5_K gate/up payload
is therefore the largest *single tested family* in this fixed-input local
block discrepancy: replacing it alone closes 55.9% of the B-to-C
relative-L2 **metric gap**. This is not an additive causal share or a proof
that gate/up dominates other blocks or the 40-step image. The four individual
output deltas nearly sum to C minus B on this input (interaction residual
0.0346% of teacher L2 norm), but this does not license global linearization.

The report has a metadata defect: its C and swap-arm
`weight_sources_and_f32_sha256` objects are empty because the scratch runner
cleared their mutable hashes before JSON serialization. This does **not**
change the saved raw outputs or their independently checked metrics; the
compiled source specifies each swap and the B/C exact-output controls anchor
the route. It does weaken standalone provenance of the per-arm weight hashes,
so a repack decision must recheck tensor inventories and raw donor bytes.
`block30_group_swap_report.json` has SHA-256
`757d2a8ea37d179add54a01ff7e423ea2b091418fd5f533cd8195c2ccaf550cf`
under `/private/tmp/qwen21-quant-vs-metal-20260927/`, alongside the preflight,
runner, and raw outputs; all are ephemeral. Refresh after model/GGUF,
checkpoint, input/modulation, Metal route, compiler, or hardware changes.
Next test a higher-precision gate/up donor with strict per-tensor inventory,
then repeat at earlier blocks and across the full denoising trajectory before
claiming improvement in facial detail or text.

### Spatial check of the final denoising latent (2026-09-27)

To test whether the visible face defects coincide with unusually large
*spatial* latent disagreement, the matched official and native 40-step
BF16-state final snapshots were compared separately from the index-0
DiT map above. Both files are finite Float32 interchange views of
`[32, 32, 64]` `tokens_hwc` states from the same prompt, seed 7, initial
latent, official Qwen3VL conditioning payload, and Euler schedule. Their
SHA-256 values are `73aeef25...1f368` (official) and `4fb1a867...7fdb1`
(native). The previously documented face pixel crop, x=320–379 and
y=150–218 inclusive in the 512x512 image, maps approximately to latent
rows 9:14 and columns 20:24 (20 of 1,024 tokens). This is only a coarse
spatial correspondence; VAE receptive fields cross crop boundaries.

| Final-state area | Relative L2 to official | Absolute RMSE | Share of squared error |
| --- | ---: | ---: | ---: |
| Whole latent | 21.2774% | 0.23186 | 100% |
| Approximate face ROI | 16.7089% | 0.17639 | 1.1304% |
| Remaining tokens | 21.3535% | 0.23283 | 98.8696% |

The same SHA-gated endpoint pair shows no gross per-channel scale drift:
across the 64 latent channels, native/official spatial standard-deviation
ratios range from 0.9523 to 1.0741 (median 1.0045), and the largest
channel-mean shift is 0.0973 official-channel standard deviations. The
median paired residual RMS is still 0.2504 official-channel standard
deviations. These are descriptive statistics from one image, **not** a
learned-manifold test: correlations, spatial structure, and the VAE's
nonlinear response could differ despite similar channel moments.

The face crop occupies 1.9531% of tokens but carries only 1.1304% of
the total squared latent discrepancy. Thus this one seed does **not** show
a face-localized excess of native-versus-official latent error. It does not
exonerate the DiT, show that facial details are perceptually correct, or
rule out nonlinear VAE sensitivity: a small error in a semantically delicate
region can still change an eye. Quantized weights and distinct execution
paths remain confounders. The paired snapshots are under
`/private/tmp/qwen21-official-trajectory-20260927/official40-cache-default/`
and `/private/tmp/qwen21-bf16-state-20260927.b6UNJF/official40/`;
the ROI coordinates and layout justification are in the earlier face/VAE
probe and this document. Refresh after trajectory inputs, scheduler,
model/GGUF, or VAE changes.

Upstream, the native token embedding lookup exactly reproduced official
Qwen3VL `hidden_state_000` for all 244 raw tokens (0/999,424 BF16
mismatches). A one-block native Accelerate sweep starting from that official
input differed from official `hidden_state_001` in 315,527/999,424 BF16
values, with relative RMS 0.2000%; all 244 rows had mismatches. Thus the
text-path difference is present before the first image-latent step.

### Matched Russian layer-0 operation trace (2026-09-27)

A subsequent 244-token, CPU/BF16 per-operation comparison used the same
Russian reference payload SHA-256
`c5487a29449bd7335fd781e02c8372496873ba264749fa1f32a1b8735d5258d6`
and local text checkpoint on both sides. The native side used the Accelerate
projection backend; the official side used PyTorch 2.6.0, Transformers
5.17.0, and SDPA attention. The official trace was gated against the pinned
`hidden_state_000` and `hidden_state_001` at 0/999,424 BF16 mismatches at
each endpoint. The native trace started with the same input exactly and
reproduced the one-block endpoint above. All 16 stage sidecars were checked
for shape, byte count, and SHA-256 before comparison.

| Layer-0 boundary | Official/native BF16 mismatches | Relative RMS difference |
| --- | ---: | ---: |
| Input token embeddings | 0/999,424 | 0 |
| `input_layernorm` | 321/999,424 | 0.0119% |
| `q_proj` | 7,586/999,424 | 0.0201% |
| Attention output | 57,848/999,424 | 0.0618% |
| Block output | 315,527/999,424 | 0.2000% |

The first divergent operation is `layers.0.input_layernorm`. Its 321 small
BF16 differences occur in 12 of the 244 raw rows, all among the 230 rows
retained for image conditioning; maximum absolute error
is `0.000244140625`. An equal-input replay loaded the same exact BF16 input,
the checkpoint's BF16 norm weight, and `eps=1e-6`: the native serial-F32
reduction and BF16 rounding reproduced the native sidecar exactly, while the
official PyTorch module reproduced the official sidecar exactly. PyTorch's
mean-square and the serial-F32 mean-square had different F32 bits on all 244
rows (largest absolute difference `4.13e-9`). Substituting PyTorch's
mean-square into the native-style normalization and rounding removed all
321 output mismatches. This identifies reduction order as the first local
arithmetic cause on this fixture; the native per-row variance was reproduced
from source, not captured directly from the running Crystal process.

It is **not** the only arithmetic difference: on the 232 rows where the
normalized inputs still match exactly, `q_proj`, `k_proj`, and `v_proj`
already differ by 284, 85, and 73 BF16 values respectively. Those cannot
be downstream of this layer's RMSNorm mismatch. An equal-input PyTorch
`nn.Linear` replay with the exact checkpoint BF16 Q/K/V weights reproduced
all three official projection sidecars exactly on all 244 rows; the
284/85/73 native differences remained on the 232 input-exact rows.
Spot-checking three rows and four channels per projection with row-major
scalar F32 dots reproduced the native output in all 12 selected elements
for each projection. This supports, but does not prove for the full matrices,
an arithmetic reduction-order explanation rather than a weight-layout error.
The old red-cube fixture likewise showed that two RMSNorm reduction
changes improved layer-0 parity but *worsened* the final 36-layer embedding;
therefore no native arithmetic change is promoted from this local result.
Any candidate needs a full-text-encoder and same-seed image A/B gate.

The matched official trace and norm replay live under
`/private/tmp/qwen21-russian-official-block0-iYwyqW/`; the native trace is
under `/private/tmp/qwen21-russian-native-block0-0VaL0X/trace/`. These
scratch artifacts may expire. Re-run after changes to the checkpoint,
Transformers/PyTorch version, projection backend, or norm implementation.

### Same-input Qwen3VL layer-0 BF16 SwiGLU falsifier (2026-09-28)

The 244-row Russian fixture has BF16 gate/up sidecars on both the native
Accelerate and official CPU/PyTorch routes. For each route separately, a
scratch Crystal harness reopened the production `Qwen3VLTextBlock` module
and called its actual private `silu_bf16` and `bf16` methods on the saved
gate/up pairs. A PyTorch 2.6.0 CPU replay computed `F.silu(gate) * up` from
the **same** BF16 inputs. The output BF16 bytes matched exactly for all
2,998,272 elements per route, including the 14 dropped and 230 retained
rows. The native-input output SHA-256 was
`5e6383217c334b6a25e53f511901dfed9093357e927a17878fcfc7e755c0318e`;
the official-input output SHA-256 was
`11e7644cafa39b7711db42b1c51c96b048dbc27ace4d5a791149b1969dd33b9c`
on both Crystal and PyTorch. A separate source-matched NumPy BF16-RNE replay
also had zero per-element mismatches against PyTorch on both inputs.
Native gate/up input SHA-256s were
`8252377427b6e7070a3c235c2ceeaa1c68f5d382903d028b49ca378545fcd497`/
`f467f8b0e1c1afb344348c93b4ed53829857112a63f5e58fd4cebd73c68801ae`;
official gate/up input SHA-256s were
`ca093d46b747bad6d61fdf2364fbfdc7ca79fcea400dff50f74f23c52e96ef54`/
`63252d9500ca29f4630aa789eeb90d2434b9889e70580fc92fb6710ca234e75d`.

This rejects a standalone BF16 SiLU/product-staging mismatch on these saved
inputs; it does **not** erase upstream gate/up projection differences,
measure `down_proj`, establish a full-layer/full-encoder parity fix, or
predict image quality. The harness is
`/private/tmp/qwen3vl_bf16_activation_audit_20260928.cr` (SHA-256
`74cccfc79882084138fdc13e9728a0f05c0bbeab4935e3248a206cec3297e2c4`)
against production module SHA-256
`412daaf2fcde2bb13f35a91035909eb00995aa162147ea8bc15cd7fd4d97944a`.
No model checkpoint or full inference was run. Scratch may expire; refresh
after input sidecars, Crystal activation source, or PyTorch CPU arithmetic
change. The next Qwen3VL accuracy discriminator should target a same-input
projection/reduction or `down_proj` boundary, not this activation alone.

The downstream causal claim remains deliberately narrow: different Qwen3VL
outputs produce a small step-0 latent difference that accumulates under the
same native Q4-labeled mixed-quant GGUF/Metal DiT. This experiment does
**not** compare that DiT to the official BF16 DiT, prove a DiT implementation
bug, or prove the native latent is outside the VAE's training distribution.
The local text-encoder shards also lack independent content attestation in
this probe.

Scratch logs and all per-step tensors live under
`/private/tmp/qwen21-latent-drift-20260926.2s838A/`; the VAE sensitivity
report is under `/private/tmp/qwen21-face-vae-probe-20260926-r1/`, and the
one-layer text probe under
`/private/tmp/qwen21-russian-text-layer-probe-20260926-r1/`. Those files
may expire. Re-run after changes to the processor, text checkpoint,
GGUF/Metal path, scheduler, or VAE.

### Full-matrix equal-input Qwen3-VL layer-0 projection replay (2026-09-28)

A CPU-only follow-up removed the weight and layout confound left by the
earlier scalar spot checks. It loaded only the three exact BF16 layer-0
Q/K/V tensors from the local text checkpoint and replayed the pinned
244-row stage sidecars with PyTorch 2.6.0 `F.linear` and the source-matched
Accelerate `cblas_sgemm` row-major/transpose call, each rounded to BF16.
The official replay reproduced all three official captures byte-for-byte;
the Accelerate replay separately reproduced all three native captures
byte-for-byte. Source/sidecar/tensor hashes, shape, output-channel-order
negative controls, and a second deterministic run gated this result.

| Projection on the 232 BF16-identical norm-output rows | Native/official BF16 mismatches | Relative RMS | Maximum absolute delta |
| --- | ---: | ---: | ---: |
| Q | 284/950,272 | 0.010825% | 0.001953125 |
| K | 85/237,568 | 0.002591% | 0.00048828125 |
| V | 73/237,568 | 0.004931% | 0.00048828125 |

Root independently checked the six replay-output hashes against the
captured sidecars, the current source hashes, and the equal-input row mask
and mismatch counts directly from raw BF16 files. The same input and weight
bytes, exact per-backend capture replay, and strong channel-order negative
controls localize these small discrepancies to the **CPU projection
arithmetic path** on this fixture. They do not determine the micro-level
FMA/reduction explanation, quantify the downstream RoPE/attention effect,
or predict final 36-layer text-conditioning or image quality. The text path
remains distinct from the full-Q8 DiT parity trajectory above, which used
official Qwen3-VL conditioning; this result cannot explain that DiT drift.

The two-run report is
`/private/tmp/qwen21-vl-block0-cause-20260928/report.json` (SHA-256
`6eeda4b1107ca1bbcf7a832a44a927170b99b1de91fe09805c40acd960b30bbc`);
runner SHA-256:
`4195148c674e002feb2f3e13f7a4d2f5d7ee4ef12b6fa232dadc270423255407`.
It was executed at source HEAD `6b749860f784f68092df6de5115c02ec19fbffbe`;
later documentation-only commits leave the two pinned source-file hashes
unchanged. The replay hashes the selected local weight tensors, but does
not independently attest the upstream checkpoint shard provenance. Scratch
may expire; refresh after source, local checkpoint, captured inputs,
PyTorch/Accelerate, BF16 conversion, or shape changes. An arithmetic
change would require a full-encoder and same-seed image A/B gate.

### Same-input Qwen3-VL layer-0 down-projection cut (2026-09-29)

On the pinned 244-row Russian fixture, a CPU-only replay reconstructed each
route's BF16 SwiGLU activation from its saved gate/up sidecars. Both
activation hashes matched the independent Crystal/PyTorch falsifier above.
The replay used the same checkpoint BF16 `down_proj` weight (SHA-256
`b02a7008533f273efc0aac03c494a4109ee0c907fe69e404bbc1d93fb838af06`)
with PyTorch 2.6.0 BF16 `F.linear` and the native route's Accelerate F32
SGEMM followed by BF16 rounding. Official-input/PyTorch reproduced the
captured official `down_proj` byte-for-byte, and native-input/Accelerate
reproduced the captured native `down_proj` byte-for-byte. All 16 sidecars
per route, identical block input/model/fixture pins, 244/14/230 row
accounting, and a zero-input/no-bias control passed. Root re-ran the
scratch replay and obtained the same report SHA-256.

Holding the native Accelerate backend and exact weight fixed while replacing
only its activation with the official-route BF16 activation gave:

| `down_proj` versus official capture | Native observed | Native backend, official activation |
| --- | ---: | ---: |
| BF16 mismatches, all 999,424 outputs | 393,091 | 732 |
| Relative RMS, all 244 rows | 0.212298% | 0.006760% |
| Squared output error, all 244 rows | 0.103897214 | 0.000105342 |
| Squared output error, retained 230 rows | 0.102498025 | 0.000103872 |

The intervention removes 99.898609% of this **operator-output squared
error** on all rows and 99.898660% on retained rows. The small remainder
matches the measured same-input PyTorch-versus-Accelerate projection
arithmetic gap (732 BF16 values on official activation); native activation
gives 781 backend mismatches. Native and official gate/up sidecars already
differ, while same-input SwiGLU is bit-exact, so the activation discrepancy
is inherited from upstream gate/up values rather than intrinsic BF16
activation staging. This does not yet separate post-attention norm input
drift from gate/up projection arithmetic, nor establish a full-layer,
36-layer conditioning, DiT, VAE, or image-quality gain. The equal-input
gate/up cut immediately below tests that remaining projection boundary.

The scratch runner is
`/private/tmp/qwen21-qwen3vl-downproj-cut-20260929/downproj_same_input.py`
(SHA-256 `1ad6e53e02be5d13e9f14373a6b154ae607603367dfd5a13c1c8f59b01ee04ff`);
its report is `/private/tmp/qwen21-qwen3vl-downproj-cut-20260929/report.json`
(SHA-256 `7ae74a775f7671196886a2b4dd8fd9c191d437622206c390eaa4d17488238380`).
Refresh after checkpoint, source/backend, PyTorch/Accelerate, fixture, or
sidecar-boundary changes; scratch files may expire.

### Russian layer-0 gate/up equal-input projection cut (2026-09-29)

A CPU-only replay used the same pinned 244-row Russian block-0 fixture,
including 14 dropped prefix rows and 230 retained rows, and the exact BF16
checkpoint `gate_proj` and `up_proj` weights. The official PyTorch 2.6.0
BF16 `F.linear` on the official captured `post_attention_layernorm` output
reproduced both official projection sidecars byte-for-byte. The native
Accelerate F32 SGEMM followed by BF16 rounding on the native captured norm
output likewise reproduced both native sidecars byte-for-byte. All 16
sidecars per route, model revision, payload, source fingerprints, weight
hashes, zero-input/no-bias control, and a deliberately reversed-channel
negative control passed. Root reran the scratch replay with the same report
SHA-256 and independently recomputed the observed errors from raw BF16
sidecars.

Holding the exact native projection backend and weight fixed while replacing
only its input with the official norm output gave:

| Projection versus official capture, all 244 rows | Native observed mismatches | Official-input/native-backend mismatches | Native observed squared error | Official-input/native-backend squared error | Squared error removed |
| --- | ---: | ---: | ---: | ---: | ---: |
| `gate_proj`, 2,998,272 outputs | 781,510 | 874 | 0.398803834 | 0.000272334 | 99.931712% |
| `up_proj`, 2,998,272 outputs | 806,323 | 946 | 0.311308664 | 0.000314286 | 99.899044% |

On the retained 230 rows, the same counterfactual removes 99.935253% of
`gate_proj` and 99.906664% of `up_proj` squared output error. The captured
norm outputs themselves differ in 85,872 of 999,424 BF16 values across all
rows (85,300 on retained rows), with squared error 0.011901554. Using the
same PyTorch backend on native versus official norm input preserves nearly
the full observed projection error. Thus the large gate/up output gap on
this fixed fixture is inherited from their differing norm-output inputs;
the residual same-input backend arithmetic is small. This does **not**
identify why the norm outputs differ, prove a full block or encoder repair,
or establish an image-quality gain. The next text discriminator must split
the `post_attention_layernorm` input/residual path from the norm operator
under a matched block input, with a route-exact no-op guard.

The scratch runner is
`/private/tmp/qwen21-qwen3vl-gateup-cut-20260929/gateup_cut.py`
(SHA-256 `3636b22aa3acd1ef72adb3afcbb1e2fb589539b8f1f71dc12c9ab3975305bbfd`);
its report is `/private/tmp/qwen21-qwen3vl-gateup-cut-20260929/report.json`
(SHA-256 `3912f19dbe6af5f6073a8ebd8a93d45430c938ff15085c4ed5500527f7d79a4f`).
Refresh after checkpoint, source/backend, PyTorch/Accelerate, fixture, or
sidecar-boundary changes; scratch files may expire.

### Russian layer-0 post-attention residual/RMSNorm cut (2026-09-29)

A CPU-only replay used the same pinned 244-row Russian Qwen3-VL fixture and
BF16 checkpoint `post_attention_layernorm` weight. It reconstructed each
route's post-attention residual from the identical saved block input and
its own saved `self_attn.o_proj` output, then replayed that route's
RMSNorm arithmetic. Both the official and native replay matched their
captured norm output byte-for-byte: **0/999,424 BF16 mismatches** each.
The two BF16-add formulations also agreed for each route's operands.
Weight/model/payload/source hashes, all six consumed sidecars, a zero-input
no-bias control, and a reversed-channel negative control passed. Root
independently reran the final runner to the same report SHA-256 and
recomputed the observed norm-output squared error from the raw BF16 files.

| Comparison, all 244 rows | BF16 mismatches / 999,424 | Squared output error | Relative RMS |
| --- | ---: | ---: | ---: |
| Captured native norm vs captured official norm | 85,872 | 0.011901554 | 0.129916% |
| Native vs official norm arithmetic on the **same official residual** | 53 | 0.000013663 | 0.004402% |
| Official norm arithmetic on the **native residual** vs official capture | 85,945 | 0.011937540 | 0.130112% |

The reconstructed native and official residual inputs themselves differ at
83,784 BF16 values (squared error 0.003124782, relative RMS 0.085686%).
On the retained 230 rows, observed norm-output error is 85,300 mismatches
and squared error 0.011854107; same-official-residual arithmetic differs
at 53 values with squared error 0.000013663. Thus the large norm-output
gap on this fixture is inherited overwhelmingly from the post-attention
residual input, not the RMSNorm arithmetic. The same-input arithmetic
remainder is nonzero; these nonlinear counterfactuals are not additive
causal shares. The input drift originates upstream of this norm boundary,
but this cut does not distinguish the attention projection from its Q/K/V,
RoPE, or attention inputs, nor establish 36-layer conditioning, DiT,
decoded-image, or eye-quality benefit. The next text discriminator is a
matched-input cut within that attention branch, followed by full-encoder
and same-seed image A/B before any production arithmetic change.

The route formulas match the visible Transformers v5.17.0
`Qwen3VLTextRMSNorm.forward` and decoder residual expression. That norm
class is decorated with `use_kernel_forward_from_hub("RMSNorm")`, so source
text alone does not identify the active runtime kernel; the byte-exact
route replays certify this captured fixture, not universal backend
equivalence. The final scratch runner is
`/private/tmp/qwen21-qwen3vl-postattn-ln-cut-20260929/postattn_ln_cut.py`
(SHA-256 `c1b1dbea798d15df9f1f096f2c00b3797998b12b73814600e28649eeb0a622a8`);
the final report is
`/private/tmp/qwen21-qwen3vl-postattn-ln-cut-20260929/report_corrected.json`
(SHA-256 `b1b759d45f7cd15a1cf11c300320da084754ec3e647e92bc1bc8508f0b4ea6dc`).
The earlier `report.json` is superseded. These results were obtained at
HEAD `4af5669bc72b5f7d02539bf803b344c15b1775a2`; refresh after
checkpoint, trace, source/backend, BF16, fixture, or row-selection changes.
Scratch files may expire.

### Russian layer-0 attention output-projection crossover (2026-09-29)

A CPU-only, hash-gated 2×2 cut replayed the pinned Russian layer-0
`self_attn.o_proj` with both saved BF16 `attended` inputs and both
source-matched operator routes: PyTorch BF16 `F.linear` and Accelerate CBLAS
F32-to-BF16. Each route reproduced its own captured `o_proj` output
byte-for-byte (0/999,424 BF16 mismatches). The checkpoint BF16
`o_proj.weight`, common model/payload, both manifests and input/output
sidecars, and production-source hashes passed their gates. Zero/no-bias,
repeat, and reversed-channel negative controls passed. Root independently
reran the final runner to an identical report SHA-256.

| Layer-0 comparison, all 244 rows | BF16 mismatches / 999,424 | Squared error | Relative RMS |
| --- | ---: | ---: | ---: |
| Native versus official saved `attended` input | 57,848 | 0.000125138 | 0.061796% |
| Captured native versus official `o_proj` output | 161,871 | 0.002361587 | 0.082659% |
| Native projection route on **official** `attended` versus official capture | 480 | 0.000021552 | 0.007896% |
| Official projection route on **native** `attended` versus official capture | 161,871 | 0.002220906 | 0.080160% |

On retained rows 14–243, the observed `o_proj` output difference is 160,470
mismatches with squared error 0.002356449; native projection on the official
input leaves only 443 mismatches and squared error 0.000021447. Thus
substituting the official context into the unchanged native projection
removes 99.087413% of the *operator-output squared error* on this fixture.
The same-input backend gap is not zero (435 mismatches on native input,
480 on official input), but the dominant observed output difference is
inherited from the attention-context input. Both vector decompositions
close exactly and have negative cross-terms, so the component squared norms
are not additive causal shares. The saved traces do not independently log
the active runtime kernel identity; byte-exact route replay qualifies this
captured fixture only. The earlier saved-Q/K/V attention replay also found
the native attention-operator gap small relative to its input drift, but
Q/K/V projection, normalization, and RoPE contributions are not resolved
by this cut. Nothing here establishes full 36-layer conditioning parity,
DiT trajectory, decoded-image, eyes, or VAE benefit. The next text cut
should isolate Q/K/V normalization and RoPE under fixed inputs, then test
full-encoder and same-seed images before a production correction.

The scratch runner is
`/private/tmp/qwen21-qwen3vl-oproj-cut-20260928/oproj_cut.py`
(SHA-256 `5f03c3e9b3e8011122ff07e0c0c99a416ae8c51f52801bb732267fffef41ef33`);
its report is `/private/tmp/qwen21-qwen3vl-oproj-cut-20260928/report.json`
(SHA-256 `4d75f4634b99b40418086f4f3367b21701cfa54a000f759ea5b897524693b74d`).
The replay ran at docs-only HEAD `90051a795fca967632ee305bdc5d5b53dfe531ed`;
production-source hashes were unchanged. Refresh after checkpoint/model,
text trace/fixture, PyTorch/Accelerate/CBLAS backend, BF16 staging, or
operator-boundary changes. Scratch may expire.

### Russian layer-0 Q/K RMSNorm input/backend cut (2026-09-29)

A CPU-only, hash-gated 2x2 replay held the pinned 244-row Russian fixture,
the exact BF16 `q_norm.weight` and `k_norm.weight`, and each saved Q/K
projection input fixed while crossing the official PyTorch and native
source-matched RMSNorm formulas. Both formulas first reproduced their own
captured Q and K norm outputs **byte-for-byte** on all 244 rows and the
retained rows 14–243 (four zero-mismatch route checks). The official and
native layer-0 block inputs are identical. Model revision, prompt payload,
both trace manifests, every consumed BF16 sidecar, the two selected weight
tensors, and current production/trace source hashes passed their gates.
Zero/no-bias and deliberately wrong head-layout controls passed. Root reran
the frozen runner to the identical report SHA-256 and independently
recomputed the observed Q/K norm-output mismatch counts and squared errors
from raw BF16 sidecars.

| All 244 rows versus official norm capture | Q mismatches / 999,424 | Q squared error | K mismatches / 249,856 | K squared error |
| --- | ---: | ---: | ---: | ---: |
| Captured native output / native formula on native projection input | 7,324 | 0.267914916 | 1,741 | 3.069707751 |
| Native formula on **official** projection input | 16 | 0.000530243 | 3 | 0.000068665 |
| Official formula on **native** projection input | 7,308 | 0.267384673 | 1,738 | 3.069639087 |
| Official formula on official projection input | 0 | 0 | 0 | 0 |

The same pattern holds on retained rows 14–243. On this fixed fixture,
the Q/K norm-output drift is predominantly inherited from different
projection inputs; intrinsic norm arithmetic leaves a small but nonzero
same-input BF16 remainder. These squared errors are comparisons to one
official endpoint, **not additive causal shares**. At the time of this cut,
the saved post-RoPE Q/K outputs could not separate RoPE arithmetic from its
already-different inputs: neither trace persisted the actual position IDs
and consumed cos/sin tensors. The reconstructed fixture replay below narrows
this gap without claiming runtime-input capture. This cut alone says nothing
about other layers, conditioning quality, DiT, eyes, or VAE.

The frozen scratch runner is
`/private/tmp/qwen21-qwen3vl-qknorm-cut-20260928/qknorm_cut.py`
(SHA-256 `0a3ebbaa8865902e41bd58a370135ed5d2e21b9ce025f52494b967ceaa2930cb`);
its report is `/private/tmp/qwen21-qwen3vl-qknorm-cut-20260928/report.json`
(SHA-256 `128173c5d307441e1ec637dec0be7870f8071c2fcb384963d87cf6d4655cb0d2`).
The replay ran at docs-only HEAD `bbbe68952f529c40ab91a21be23a5f344b745146`;
scratch may expire. Refresh after model/checkpoint or payload, trace
sidecars, Q/K norm source, PyTorch/NumPy/BF16 behavior, head layout, or
the missing RoPE-input capture changes.

### Russian layer-0 reconstructed RoPE input/formula cut (2026-09-29)

A CPU-only, hash-gated replay reconstructed the effective text-only position
sequence `0..243`, theta `5,000,000`, and split-half RoPE from the saved
244-row Qwen3-VL Q/K norm and post-RoPE BF16 sidecars. It ran no model or GPU.
All four own-route replays (official/native Q and K) reproduced the captured
post-RoPE bytes exactly, both on all 244 rows and retained rows 14–243.
Changing every position by `+1` or using adjacent-pair rotation broke each
own-route match. The official `[3,1,244]` and native `[244]` position shapes
and cos/sin tables are **reconstructed**; the Qwen mRoPE sections are
`[24,20,20]`. The runtime-consumed position IDs and cos/sin tensors were
not captured.
Equal text-only position axes also cannot distinguish the three mRoPE
sections. Exact reproduction therefore anchors the effective transform on
these fixture inputs, not unique runtime provenance or all-input parity.

| Retained rows 14–243, versus official post-RoPE capture | Q BF16 mismatches / 942,080 | Q RMSE | K BF16 mismatches / 235,520 | K RMSE |
| --- | ---: | ---: | ---: | ---: |
| Native formula on the **same official** Q/K norm inputs | 85 | 0.000114593 | 20 | 0.000112265 |
| Official formula on the **native** Q/K norm inputs | 6,693 | 0.000566108 | 1,619 | 0.003615607 |
| Captured native post-RoPE output | 6,778 | 0.000577590 | 1,639 | 0.003617349 |

On this fixture, the larger observed post-RoPE gap follows the already
different norm inputs; intrinsic formula/rounding differences on matched
inputs are nonzero but much smaller. These are endpoint comparisons, not
additive causal shares. The next discriminating text experiment is a
Q/K/V or projection-input donor crossover, then full-encoder conditioning
and same-seed image A/B before any production correction. Nothing here
establishes DiT trajectory, decoded-face quality, or VAE behavior.

The scratch replay is
`/private/tmp/qwen21-qwen3vl-rope-20260928.6IjXx1/rope_replay.py`
(SHA-256 `908d15e44a4100ec1b9e9d72584614a712b41f3e1a2e50830cc8b3b45d7ca6a0`);
its report is
`/private/tmp/qwen21-qwen3vl-rope-20260928.6IjXx1/report_v2.json`
(SHA-256 `04e6cd5cf3225516d4481946c6c1552e9e433dd9611911ecffae751110683a5c`).
Root independently replayed it to an identical report; source HEAD was
`531e1feaffe12ce9d728e0173b7a1d68b2d8a023`. Refresh after model,
prompt/trace sidecars, RoPE or Q/K norm source, BF16 math, or runtime
position handling changes. Scratch evidence may expire.

### Russian layer-0 Q/K/V projection-input donor cut (2026-09-29)

A CPU-only, hash-gated 2x2 crossover used the saved official/native BF16
`input_layernorm` outputs and the selected official BF16 layer-0 Q/K/V weights
on the same 244-row fixture. Official PyTorch `F.linear` and source-matched
native Accelerate SGEMM each reproduced its own captured Q, K, and V outputs
byte-for-byte before donor comparisons. The saved layer-0 inputs were
byte-identical, but the operands *after* `input_layernorm` differed in 321
BF16 values across 12 of 244 rows; all 12 are in retained rows 14–243.
Root independently reran the frozen runner and recomputed these counts and
the observed projection-output mismatches from raw BF16 sidecars.

| Retained rows 14–243 | Q / 942,080 values | K / 235,520 values | V / 235,520 values |
| --- | ---: | ---: | ---: |
| Captured native versus official projection output mismatches | 7,563 | 1,838 | 2,278 |
| Same-input formula mismatches on 218 exactly equal operand rows | 261 | 83 | 70 |
| Official formula, native versus official operand on 12 changed rows | 7,303 | 1,754 | 2,207 |

Thus the first measured difference at this layer is the `input_layernorm`
output, before Q/K/V projection. The small same-operand projection remainder
is real, while the changed operand rows explain a much larger comparison on
this fixed fixture. Counts in the table are **not additive causal shares**:
BF16 rounding and crossed formulas interact. Row-shifted and raw-block-input
negative controls failed to reproduce the captures; a malformed width was
rejected. The next falsifier must pin native and official
`input_layernorm.weight`, epsilon, and accumulation/rounding behavior, then
replay both norms from the shared, byte-identical layer-0 input. This cut
does not establish a full-encoder conditioning or decoded-image improvement.

The scratch runner is
`/private/tmp/qwen21-qwen3vl-projcut-20260929.WGMGgt/projection_donor_crossover.py`
(SHA-256 `f55aa34c02614f24de691d3cac1e82a046b1e8112531d529b415ea7d83d02350`);
its report is
`/private/tmp/qwen21-qwen3vl-projcut-20260929.WGMGgt/report.json`
(SHA-256 `fd5b39a9349ab3a4d56178785c35bc3ef8dc29c7ffc4b659f6f0946c77d88249`).
The replay used clean docs-only HEAD `a086663f14b329c3991944de4c01a26500ffa56b`;
refresh after model/weight provenance, prompt or trace sidecars,
`input_layernorm` or projection source, PyTorch/Accelerate behavior, or BF16
staging changes. Scratch evidence may expire.

### Current-source Russian layer-0 input RMSNorm replay (2026-09-29)

The historical 321/999,424 BF16 `input_layernorm` discrepancy above is a
property of the saved native trace, **not a reproduced defect in the current
production implementation**. A fresh CPU-only harness called the current
`Qwen3VLTextBlock#rms_norm_rows` directly on the same byte-identical official
and native `[244,4096]` BF16 block input. It loaded the selected checkpoint
`layers.0.input_layernorm.weight` and used the pinned F32 `eps=1e-6`. The
fresh current-source output matched the saved official BF16 output exactly:
**0/999,424 mismatches**, 0 changed rows, and equal SHA-256
`39f0dbf28df1975ddb924698b8fb2adc639a56ad440aa691b5d793ebf6573bb5`.
It differed from the historical native sidecar in the original 321 values
across 12 rows, with maximum absolute difference `0.000244140625`.

A distinct no-op output clone was exact. Wrong epsilon (`1e-5`), reversed
gamma, and one-row-rolled input produced 941,874, 979,708, and 998,333
BF16 mismatches respectively; a truncated input failed the shape gate.
Root checked the production source and binary hashes, output bytes, and
historical mismatch count independently. The direct call excludes a
current-source arithmetic mismatch at this one saved norm boundary. It does
**not** establish which source/build/config produced the old native trace,
that a full current encoder follows this direct call identically, or where
the first current-source full-block difference lies. The next same-input
falsifier is the production Q/K/V projection route from this confirmed norm
output, followed by a fresh block and full-encoder comparison before any
decoded-image quality claim.

The replay manifest is
`/private/tmp/qwen21-l0norm-falsifier-20260929.OCETdN/current_replay/manifest.json`
(SHA-256 `30769269df00a310825c7c52ffb5dd8368ed30fb622c559c6e79345f6b964ce1`);
the current-source scratch binary SHA-256 is
`13a99e7928daa7ebf3a2050a0afd9b0323c627fc3e8a3837b5b01d9ade6c90dd`.
The manifest pins source HEAD `1f786c1d4455ff114c99213470f0865088c4576e`,
input, gamma, epsilon, output, controls, and production source digest.
Refresh after source, checkpoint/config, BF16 staging, trace provenance, or
fixture changes; scratch evidence may expire.

### Current-source Russian layer-0 Q/K/V projection replay (2026-09-29)

The next CPU-only, clean-state direct-production replay fed the exact
official `input_layernorm` BF16 output above into current
`Qwen3VLTextBlock.linear` with `ProjectionBackend::Accelerate` and the
selected local BF16 layer-0 Q/K/V weights. The loaded weights, re-encoded
to BF16, matched their pinned tensor hashes. No full block, model inference,
GPU, or Torch was used in this native replay. Unlike the historical trace,
this comparison has **no norm-input difference** at the projection entry.

| All 244 rows versus saved official BF16 projection | Q / 999,424 | K / 249,856 | V / 249,856 |
| --- | ---: | ---: | ---: |
| Current-source output mismatches | 301 | 87 | 76 |
| Rows with a mismatch | 177 | 69 | 65 |
| Maximum absolute difference | 0.001953125 | 0.00048828125 | 0.00048828125 |
| Distinct no-op clone mismatches | 0 | 0 | 0 |
| One-row input-roll negative-control mismatches | 997,688 | 249,440 | 249,655 |

Root independently recomputed BF16 mismatches, changed rows, maximum
absolute differences, and no-op equality from the raw sidecars. Among the
230 rows retained for image conditioning, mismatches were 278 Q, 85 K, and
73 V. These small same-input projection differences survive with the
current exact norm output, but the replay does not identify their precise
arithmetic cause, establish full-block/encoder parity, or measure a final
image effect. The selected local safetensor bytes are hash-gated against
the prior projection replay; their upstream Hub provenance is not
independently attested in this scratch run. Next capture a fresh current
block-0 per-operation trace and compare it with the pinned official
`hidden_state_001`, then run full-encoder and same-seed decoded-image A/B
for any candidate correction.

The clean-state manifest is
`/private/tmp/qwen21-l0norm-falsifier-20260929.OCETdN/current_qkv_projection/manifest.json`
(SHA-256 `0d683449ae1e2493d1c5b9930072c6a430a6e5d5c6d2ccab3f94d86d7dc44dbf`);
the binary SHA-256 is
`b21620ff1b833a52e5c874f70b484839985c81f305e65865ec8271e9af4e9dbf`.
The replay exited zero at clean docs-only HEAD
`a7dfe8449979f3eb76900fa01a8208038d6fb856`; source, input, weights,
official sidecars, controls, and output digests are pinned in the manifest.
The prior staged-doc run was rejected by its clean-state guard and is not
used for this claim. Refresh after source/backend, checkpoint, prompt or
trace sidecars, or BF16 staging changes; scratch evidence may expire.

### Fresh current-source Russian Qwen3-VL block-0 trace (2026-09-29)

A clean-state, CPU-only production `Qwen3VLTextBlock.forward` replay used the
same pinned official `[244,4096]` BF16 input, all-visible mask, layer-0
weights, and epsilon as the direct checks above. It captured every block-0
operator boundary with Accelerate projections and F32 SDPA. The input and
`input_layernorm` matched the official sidecars bitwise (0/999,424 BF16
mismatches each). The first observed mismatch is `self_attn.q_proj`:

| Boundary versus official BF16 | Mismatches / elements | Relative RMS |
| --- | ---: | ---: |
| Q / K / V projections | 301 / 999,424; 87 / 249,856; 76 / 249,856 | 0.0001081 / 0.0000253 / 0.0000490 |
| Attended context | 11,705 / 999,424 | 0.0002860 |
| Block-0 output | 242,284 / 999,424 | 0.0016507 |

Root independently counted raw BF16 sidecar mismatches. On retained
conditioning rows 14–243, the block output has 234,013 mismatches and
relative RMS `0.0017097`. The no-op control reproduced **every** stage
bitwise; a one-row input-roll negative changed the final output in
998,392/999,424 BF16 values versus official. These controls make the fresh
trace interpretable and supersede the historical claim of a current
`input_layernorm` mismatch. They do **not** prove that Q projection alone
causes the downstream block difference: K/V, attention arithmetic, BF16
rounding thresholds, and later MLP operations can contribute. Nor does a
single block establish full-encoder or image-quality impact.

The control manifest is
`/private/tmp/qwen21-block0-fulltrace-20260929.3VxMw8/manifest.json`
(SHA-256 `f26acd7d355af6bf57665d08b71c51827a5aa7ed0fe4239d36ba545a40d26eea`);
the primary capture is `capture.json` in the same directory (SHA-256
`ee016afd17a1f13f1e7bd23fda92e28b58eca27d8fed8e749c1527af39cc7144`).
The manifest pins clean source HEAD `89a96853d93a23fefd2d5c5eb99a9eb8aa72c1d5`,
runtime source and selected weight digests, the official fixture and trace,
both scratch builds, commands, and controls. Refresh after changing the text
block, projection/attention backend, BF16 staging, checkpoint, fixture, or
scratch sidecars. Next isolate the projection arithmetic with a same-input
operator control, then capture the full encoder and run a same-seed decoded
image A/B before considering a quality correction. Scratch evidence may
expire.

### Current Russian Qwen3-VL projection arithmetic and 36-layer drift (2026-09-29)

A CPU-only, same-input block-0 replay used the exact official BF16
`input_layernorm` output (`[244,4096]`, SHA-256
`39f0dbf28df1975ddb924698b8fb2adc639a56ad440aa691b5d793ebf6573bb5`)
and the selected local BF16 Q/K/V weights. Their tensor hashes matched the
earlier native replay. PyTorch 2.6 BF16 `F.linear` reproduced all three saved
official projection sidecars bitwise. PyTorch F32 `F.linear` followed by one
BF16 cast instead reproduced the current production Accelerate sidecars
bitwise:

| Block-0 projection | Torch BF16 versus official | F32 then BF16 versus official | F32 then BF16 versus native |
| --- | ---: | ---: | ---: |
| Q / 999,424 elements | 0 | 301 | 0 |
| K / 249,856 elements | 0 | 87 | 0 |
| V / 249,856 elements | 0 | 76 | 0 |

The same-input clone had zero mismatches; rolling input rows changed
997,689/999,424 Q values. Root independently checked all seven raw output
digests and the production F32 SGEMM/BF16-output code. This localizes the
*first observed* current-versus-official difference to projection
arithmetic/rounding, not the already-matched norm, a Q/K/V layout error, or
the selected local weight bytes. It does **not** independently attest the
official raw weight revision or establish that emulating BF16 improves an
image. Post-RoPE Q/K already differ by 398/86 BF16 values, respectively.

A freshly built current-source 36-layer CPU sweep then compared every layer
both with its official input (**isolated**) and with the previous native
output (**composed**). The official fixture, 244-token mask, 230 retained
conditioning rows, and Accelerate projection route were pinned. The BF16
comparator detected a one-element mutation and its exact self-comparison
returned zero mismatches. Selected retained-row relative L2 values are:

| Layer | Isolated | Composed |
| ---: | ---: | ---: |
| 0 | 0.001710 | 0.001710 |
| 1 | 0.001401 | 0.003563 |
| 8 | 0.001628 | 0.009299 |
| 16 | 0.000177 | 0.006933 |
| 34 | 0.001059 | 0.013250 |
| 35 | 0.001701 | 0.020084 |

The first block already differs; the final retained tensor has
836,322/942,080 BF16 mismatches in the composed run versus 136,607/942,080
for layer 35 on official input. The largest adjacent increase in composed
retained relative L2 is 34→35 (`0.006834`), but the sequence is not
monotonic. This shows material propagation of prior hidden-state differences,
not that layer 35 alone, Q/K/V alone, or any particular MLP operation causes
the final gap. The local encoder snapshot has no independently verified
whole-shard Hub revision correspondence. No DiT trajectory or decoded-image
quality improvement was tested in these two diagnostics.

The projection report is
`/private/tmp/qwen21-qkv-projection-cut-20260929/projection_operator_report_v2.json`
(SHA-256 `6ec010274043e767e3ae673e7bcd1c24a5092d303654d1bbc3c683eba0671395`);
its runner SHA-256 is
`264563f1cb873a2df935ee9917b25623daa9da9230002b0554a80924510c008e`.
The full layer report is
`/private/tmp/qwen21-qwen3vl-layer-drift-20260929/report.json`
(SHA-256 `809088cff39ab881f39426a2486f0fbff5b3fac9a8e7feb33184cc239b6378e9`);
the full isolated/composed stdout SHA-256 is
`3e7f6f3512879e7a0db1b770a8d4c6621a6d3b12670c108a819df3e549405d8e`.
Both use clean source HEAD `b71ac4d0d1567b46bd4979e5dbc9fe68733d8eea`;
the layer sweep exited zero under a 30,000-MiB RSS cap and 12% free-memory
floor. The next falsifier is a Q/K/V-only native arithmetic override with
fixed-sidecar tests, then a full-encoder comparison, and only then a matched
DiT trajectory and decoded-image A/B. Refresh after prompt/fixture, model
weights, projection or attention backend, BF16 staging, source, or scratch
artifact changes; scratch evidence may expire.

### Opt-in Qwen3-VL Q/K/V BF16 projection parity (2026-09-29)

The Q/K/V-only `Torch26Arm64Bf16` selector emulates the measured PyTorch 2.6
arm64 CPU no-BFDOT BF16 reduction with 32 F32 fused-multiply-add lanes, its
fixed reduction tree, and BF16 round-to-nearest-even output. It is pure
Crystal, opt-in through `Qwen3VLTextBlockConfig#qkv_projection_backend`, and
leaves the default projection route and all O/MLP projections unchanged. It
rejects input widths not divisible by 32; no tail arithmetic is inferred.

The previously red same-input layer-0 sidecar test reported Q/K/V BF16
mismatch counts `301/87/76` for both the Accelerate and scalar routes. With
the new selector, the test reports `0/0/0` across the full
`999,424/249,856/249,856` outputs. It pins the official normalized input,
each official output, and selected local weight hashes independently of trace
metadata. A one-bit output mutation is detected. Root independently reran the
test (`1 example, 0 failures`) and the existing text-block spec (`8 examples,
0 failures`); the formatter and whitespace checks passed. The test used the
saved official CPU/BF16 fixture under
`/private/tmp/qwen21-russian-official-block0-iYwyqW` and the local encoder
snapshot under `/private/tmp/qwen21-current-russian-full-encoder-20260929`.
Both scratch locations may expire.

An independent single-thread C++/NEON scratch reproduction also matched all
three official BF16 sidecars byte-for-byte. Its measured 0.46-second Q/K/V
total is a separate implementation measurement, not a speed claim for the
pure-Crystal selector or the full text encoder. The selector establishes
projection arithmetic parity only for the pinned input, weights, Torch CPU
version, and arm64 dispatch. It does not establish later projection, complete
block/36-layer, DiT, VAE, glyph, or face parity. Re-run after any relevant
checkpoint, trace, compiler, host arithmetic, or PyTorch dispatch change.
The controlled one-block ablation below now tests propagation beyond Q/K/V.
The composed encoder and image-quality comparisons remain open.

### Qwen3-VL block-0 Q/K/V-only ablation (2026-09-29)

At clean HEAD `1831bcc57808ceab22c2be022514a451ef840eae`, three CPU-only
production block-0 forwards used the same pinned 244-token Russian official
input, all-visible mask, local BF16 weights, Accelerate backend for non-QKV
projections, and F32 SDPA: default, an identical default repeat, and the
`Torch26Arm64Bf16` Q/K/V-only selector. The same compiled binary served all
three captures. All 16 saved stages in the default repeat were byte-identical;
a synthetic one-bit Q-projection sidecar mutation was counted as exactly one
changed element in one row. The mutation tests the comparator, not a perturbed
model forward. Root independently recomputed the selected stage counts and
relative RMS values from the raw BF16 sidecars.

| Boundary versus official BF16 | Default mismatches | QKV selector mismatches | Default / selector relative RMS |
| --- | ---: | ---: | ---: |
| Q / K / V projections | 301 / 87 / 76 | 0 / 0 / 0 | 0.0001081 / 0; 0.0000253 / 0; 0.0000490 / 0 |
| Q / K head norm | 412 / 81 | 5 / 0 | 0.0000962 / 0.0000106; 0.00000432 / 0 |
| Post-RoPE Q / K | 398 / 86 | 91 / 20 | 0.0001219 / 0.0000685; 0.00000985 / 0.00000745 |
| Attended context | 11,705 | 6,709 | 0.0002860 / 0.0002202 |
| Block-0 output | 242,284 | 192,841 | 0.00165071 / 0.00141599 |

The selector removes the first observed projection mismatch and improves the
local block output, but the first remaining mismatch occurs at Q head norm and
the final block remains far from bitwise parity. This is a causal local A/B
for the selector toggle on this one input and checkpoint, **not** evidence of
36-layer conditioning, DiT trajectory, glyph, eye, or decoded-image benefit.
The pure-Crystal selector took 13.34 seconds versus 2.10 seconds for the
default block in these single runs; cache/order effects and the whole-block
scope make this a warning about likely cost, not a throughput benchmark. Peak
RSS was 1.71 GB or less for each forward under a 2,048-MiB process-tree cap
and 12% system-free floor; process-group isolation was observed.

The curated scratch report is
`/private/tmp/qwen21-qkv-ablation-20260929/final-report-v2/ablation-report.json`
(SHA-256 `7aa373a47b55d8de8594c9a5a1ea821c1d9bd588ad8ea65a9754589f9307ebb0`).
It pins the source, binary, input, mask, weights, three captures, controls,
and run measurements. This evidence expires if the source, model snapshot,
fixture, official sidecars, compiler arithmetic, or scratch outputs change;
scratch files may also disappear. The composed 36-layer comparison below
supersedes the proposed next measurement; a matched DiT trajectory and paired
decoded images remain necessary before any image-quality claim.

### Qwen3-VL composed 36-layer Q/K/V-selector A/B (2026-09-29)

At the same source HEAD `1831bcc57808ceab22c2be022514a451ef840eae`,
one compiled binary, official Russian fixture (244 raw / 230 retained tokens),
local weight files, and Accelerate non-QKV backend, two **sequential CPU-only**
composed forwards differed only in the opt-in Q/K/V projection selector. The
fixture guard mapped attended `hidden_state_036` rows to the official
pre-final-RMSNorm embedding with 0/942,080 BF16 mismatches. Both 36-layer
arms exited zero under a 30,000-MiB process-tree cap, 12% system-free floor,
and 1,800-second timeout. The first default attempt at a 2,048-MiB cap was
stopped by the RSS guard before output; one wider sequential retry was
authorized. Large weight shards were identified by path, size, mtime, and
inode before and after both arms, not content-hashed against the cited Hub
revision.

| Retained encoder boundary versus official BF16 | Default | Q/K/V selector |
| --- | ---: | ---: |
| Layer 0 relative RMS | 0.00170974 | 0.00146352 |
| Layer 33 relative RMS | 0.01000112 | 0.00989607 |
| Layer 34 relative RMS | 0.01324951 | 0.02071418 |
| Final layer 35 relative RMS | 0.02008401 | 0.02171580 |
| Final exact BF16 mismatches | 836,322 / 942,080 | 835,202 / 942,080 |
| Final maximum absolute error | 68 | 112 |

All 230 retained rows differ from official in both final outputs. The selector
removes 1,120 exact BF16 mismatches but **raises** final relative RMS by
8.13% and maximum absolute error by 44. Its local block-0 gain therefore does
not compose into a clear final encoder parity gain. The sharp layer-34 change
is an observed localization for the next controlled cut, not proof that layer
34 alone causes the image defects. Root independently decoded and compared
both raw retained BF16 sidecars against the embedded official tensor; the
SHA-256 values and metrics matched the runner's output. The default and
selector output hashes are `68258e036ad03fb94840e83bfe9a1cb9c4db548c9160ee0ff83005bd428d7146`
and `f35b0d27b17659c928f0893ee9db0924d8b3975ed5cf9d44ce35c20dd180ba4e`.

This is a single-prompt encoder-boundary A/B, with no repeated full-sweep A/A,
DiT forward, VAE decode, or perceptual assessment. The selector is diagnostic,
not promoted: `/usr/bin/time -lp` observed 22.15 seconds default versus
450.01 seconds selector, while the run-safe wrapper recorded different elapsed
durations; neither single run is a throughput benchmark. The hash-gated
scratch report is `/private/tmp/qwen21-qkv-full-encoder-20260929/report.md`
(SHA-256 `2eefdabd664abdbf20720d395ee18bd80b7813fef8bfe84c732c35c0da68c88e`),
with structured pins in `summary.json` (SHA-256
`77f92601aabb8536b6e7cfabf9a967f397a9a0fb4d8df41caef0a67a7277eb46`).
Source, fixture, weight files, compiler arithmetic, and scratch artifacts are
decay triggers. Next distinguish the layer-34 local operator from accumulated
input drift, then use a matched DiT/decoded-image A/B before assigning the
visible eye or glyph defects to text conditioning.

### Qwen3-VL block-0 head norm and RoPE localization (2026-09-29)

With the Q/K projection outputs byte-identical to official in the opt-in
block-0 capture, saved native `q_norm` differs at 5/999,424 BF16 values while
`k_norm` is exact. Post-RoPE Q/K differ at 91/20 values. A bounded CPU NumPy
replay of the checked-in RoPE arithmetic exactly reproduced the saved native
post-RoPE sidecars; when fed official norm inputs it still differed at 86/20
values. This separates a RoPE arithmetic mismatch from the five Q-norm
mismatches. An FP32 reciprocal-power inverse-frequency candidate matched all
official post-RoPE Q/K values **only in this replay with official norm inputs**;
with native norm inputs, five Q mismatches remain. The exact arithmetic source
of those five norm values remains unresolved. No production source, full
encoder, DiT, or image was changed or tested by this replay. Its report is
`/private/tmp/qwen21-qnorm-rope-20260929/arithmetic-replay-report-v3.json`
(SHA-256 `9e0caba1306cde82c862bdd971ddfae68d5203374249dc9b0fc7d4952200c79c`).
Production promotion requires a failing fixture test, a same-source runtime
replay, and end-to-end evidence; a local bitwise gain is not an image-quality
proxy. Re-run after source, official trace, input, arithmetic runtime, or
scratch evidence changes.

### Qwen3-VL text RoPE reciprocal-power correction (2026-09-29)

The opt-in native text block now computes the inverse frequency as FP32
`1 / theta ** exponent`, matching the pinned CPU/BF16 reference arithmetic
instead of the former FP64 `exp(-exponent * log(theta))` route. A 141-token
synthetic block fixture failed before the edit at token 140, Q feature 1
(`-0.94140625` versus expected `-0.9375`) and passed after it; the adjacent
text-reference, weights, and block specs passed 27/27. Root reran those specs,
the formatter, and the corrected model-backed replay at production source SHA
`b75e63a639cf47927389669a114d4cbc2665c1d67ad0bf72904fe127a91ae277`.

The guarded replay consumed the pinned **raw** 244-row Russian block-0 input,
not the already-normalized input. With the opt-in exact-QKV projection route,
Q/K projection outputs matched the official CPU/BF16 sidecars at 0/0
mismatches. Q/K head norm differed at 5/0 values; post-RoPE Q/K likewise
differed at 5/0. The pre-edit selector capture had 91/20 post-RoPE mismatches
on this fixture. Thus the corrected RoPE removes the independently localized
frequency discrepancy at block 0, while the five Q-norm mismatches remain.
The earlier double-normalization replay was a harness error and is excluded.

The release replay binary SHA-256 is
`44d548f4b3658925cca5d7af96305cfe2c151b71bdd4425115eab3d327c795b7`;
its corrected log is
`/private/tmp/qwen21-qnorm-rope-20260929/russian-block0-guarded-replay.log`
(SHA-256 `85a55dd71c9dd203f5a8b5aa580ed0f2a2297797fe3cd09b7196d3a8da5a475c`).
The process-local guard enforced 2,048 MiB RSS and at least 12% system-free
memory without rejection; it did not measure peak or process-tree RSS. This
is a verified **block-0 boundary correction**, not full 36-layer conditioning
parity, a DiT trajectory gain, a decoded-image improvement, or a VAE-manifold
result. The hybrid official conditioner remains the production default.
Refresh after the source, compiler arithmetic, official fixture/checkpoint,
selected QKV backend, or scratch artifacts change; rollback is the former
inverse-frequency expression without enabling native conditioning.

### Five residual Q-norm mismatches: BF16 midpoint (2026-09-29)

A scratch-only replay of the saved block-0 Q/K projection donors with the
pinned PyTorch 2.6.0 CPU primitives reproduced the official Q-norm and K-norm
sidecars exactly (0/999,424 and 0/249,856 BF16 mismatches). The saved pre-fix
native Q-norm sidecar differs at five coordinates: tokens 2, 13, 16, 240, and 243,
all at head 13, feature 105; native K-norm is exact. At each coordinate,
PyTorch's FP32 variance is `0x3b772726` versus native's `0x3b772725`.
This one-ULP difference moves the normalized FP32 value from the exact BF16
midpoint `0.564453125` (rounds to `0x3f10`) to just above it (rounds to
`0x3f11`), yielding official `0x3f83` versus native `0x3f84` after the BF16
weight multiply. Holding variance fixed, Torch `rsqrt` and the native inverse
route produce the same bits at these coordinates; variance reduction is the
discriminator, not a post-hoc output-ULP adjustment.

The original scratch cut established the five-coordinate rounding mechanism,
not a whole-tensor native arithmetic emulator: its independent native mirror
had two unrelated Q and two K residual mismatches. A red production regression
subsequently reproduced the `0x3f84` native versus `0x3f83` official Q output
on all five donor coordinates. The production `Torch26Arm64Bf16` profile now
uses the pinned PyTorch 2.6 non-SVE ARM64 FP32 reduction topology for 128-wide
Q/K norm rows; the default profile, non-128 rows, and 4096-wide input/post
norms retain their prior reduction. `forward` and the direct diagnostic both
call the same `normalize_qk` operation.

The hash-gated direct production-operation test fed all 244 official BF16
Q/K projection rows through `normalize_qk` with only the pinned two norm-weight
tensors loaded. In both ordinary and release Crystal builds, the profiled
output matched the complete official Q norm sidecar at `0/999,424` BF16
mismatches and K at `0/249,856`. The default-profile negative control retained
exactly five Q mismatches and zero K mismatches. The five-coordinate focused
test and a non-128 profile-isolation control passed; the broader relevant
Qwen3-VL spec batch passed `35 examples, 0 failures`. The earlier full QKV
sidecar attempt timed out after 180 seconds while executing a roughly
6.14-billion-FMA scalar projection path; that projection test does not cover
Q-norm, so the timeout is inconclusive here. This new direct test
establishes exact output for the isolated norm operation on these saved
projection donors, **not** native projection parity, the composed 36-layer
encoder, DiT trajectory, eyes, glyphs, or image quality. The next falsifier is
a bounded composed-layer check that avoids repeating the scalar projection
cost, followed by same-seed decoded-image A/B before quality promotion.

The original hash-gated scratch report is
`/private/tmp/qwen21-qnorm-five-20260929/torch260-report.md` (SHA-256
`02ad56d15069dec4bd064fdbb8a05271733fdf660461b694d041a9e6b4fec434`).
The production sidecar test is `spec/qwen3vl_qnorm_sidecar_spec.cr`, gated by
`QWEN3VL_QNORM_FIXTURE_DIR` and `QWEN3VL_QNORM_TEXT_ENCODER_DIR`; its saved
trace, four sidecar hashes, and two weight hashes are checked before the
comparison. Refresh after
the saved donors, weights, sidecars, Torch/runtime/compiler profile, or native
norm implementation change; scratch may expire.

### Qwen3-VL hidden-width RMSNorm reduction frontier (2026-09-30)

Status: admitted isolated opt-in profile; the pinned four-layer diagnostic
replay below is qualified. Full-encoder and production-pipeline parity remain open.
The qualified fixed-input
layer-1 post-attention replay attributes 51 saved BF16 differences in token row
50 to the sequential-F64 versus official-F32 mean-square policy. A separately
frozen conditional four-lane, ILP-4 cascade matches all 244 captured official
F32 means and scales, and all 999,424 BF16 norm words. The eight-lane hypothesis
does not. This identifies a compatible arithmetic policy for this fixture,
not the active compiled dispatch or a general Torch backend equivalence.

Implementation: the independent `HiddenNormBackend::Torch26Arm64W4` selector,
defaulting to absent, opts 4096-wide input/post-attention norms into the measured
four-lane policy. Both `forward` norm calls and the direct diagnostic use the
checked `normalize_hidden_rows` operation. Its shape product uses Int64 and
rejects invalid dimensions before allocation. Non-4096 rows retain generic arithmetic;
QKV projection and 128-wide Q/K norm selection remain unchanged. The hybrid
official conditioner remains the production pipeline default.

Falsifiers before admission: reproduce the real row-50 arithmetic failure in
the current production helper (not a missing-API compile failure); match a
hash-pinned real donor and the full 244-row norm sidecar in ordinary and release
builds; retain a failing generic-profile negative control; detect a seeded
one-word comparator defect; preserve default, non-4096, and existing Q/K
behavior in the focused/broader specs. An opt-in regression or a diagnostic-only
fix that bypasses either `forward` norm call rejects promotion.

The pre-change production helper reproduced the 51-word row-50 arithmetic
failure (guarded handle 47932, intentional exit 1). Root then ran the focused
norm, explicitly enabled full-sidecar, existing Q/K, text-block, text-reference
and text-weight specs in ordinary and release builds. Each passed 38 examples
with no failures, errors or pending examples (handles 21309 and 54670, exit 0).
The profiled output matches all 999,424 pinned BF16 words and the complete
teacher hash; the generic output retains its exact saved hash and 51-word
negative control. Seeded comparator, non-4096 fallback, selector independence,
Q/K controls, malformed shapes and Int32::MAX token-count rejection pass.
Root also verified that existing projection, Q/K and RoPE method bodies were
unchanged and that both actual `forward` call sites consume the checked seam.
The initial formatter and two test-only API compile failures reached no
numerical examples and are not arithmetic evidence. ROBUST only within this
fixed-input isolated norm boundary, not full-encoder equivalence.

DoD (set `CRYSTAL_PATH` to this checkout's `src` plus the Crystal 1.21 stdlib,
`SDKROOT` to the local macOS SDK and a scratch `CRYSTAL_CACHE_DIR`; repeat with
`--release`):

```bash
QWEN3VL_HIDDEN_NORM_FIXTURE_DIR=/private/tmp/qwen21-block1-official-probe-20260930-DXK9ZN/block1_postattention_norm_frozen_v4 \
  COGNI_RUN_SAFE_MIN_FREE_PCT=50 COGNI_SPEC_MIN_FREE_PCT=50 \
  COGNI_SPEC_MAX_RSS_MB=3072 \
  scripts/run_safe.sh /opt/homebrew/bin/crystal 180 3072 spec \
    spec/qwen3vl_hidden_norm_reduction_spec.cr \
    spec/qwen3vl_hidden_norm_sidecar_spec.cr \
    spec/qwen3vl_qnorm_reduction_spec.cr spec/qwen3vl_text_block_spec.cr \
    spec/qwen3vl_text_reference_spec.cr spec/qwen3vl_text_weights_spec.cr \
    --error-trace
```

Both launches had fresh 74% system-free memory against the independent >=55%
launch gate and unchanged 50% runtime floor; no model or full weight shard was
loaded. Slot was explicitly released to the other goal after terminal results.

Rejected: automatic native-conditioning enablement, full 36-layer parity,
image-quality or latency claims, and attribution of the shared-conditioning
photo pair's middle-face/collar/shadow changes to this norm. A fresh composed
layer replay was subsequently qualified within the four-layer boundary below. Rollback
is the absent hidden-norm selector. Refresh after source, compiler arithmetic,
runtime profile, donor/weight/output changes, or missing scratch evidence.

#### Four-layer composed hidden-norm replay (2026-09-30)

At numerical source commit `75aca5c176d797768c81a5a402960a343e794056`,
the new scratch runner uses the actual public `normalize_hidden_rows` seam
for both hidden norms in blocks 0..3. All seven projections use the previously
qualified output-channel SIMD diagnostic shim; attention uses the pinned
CBLAS F32 QK/PV and softmax shim. This is not an invocation of the complete
production block `forward`, a Metal implementation, or a standalone dependency-free
encoder: the softmax diagnostic still resolves the pinned libtorch SLEEF symbol.

The candidate reads only 3904 input-ID/mask bytes from the fixture bundle,
performs native embedding lookup, loads/hashes one weight block at a time,
and freezes 64 BF16 stages without opening official intermediate outputs.
Three separate runs use one source/binary: `w4-repeat0`, `w4-repeat1` and
`generic-full`. Root independently authenticated all 192 new sidecars, their
finite BF16 words, manifests and connected layer boundaries before comparison.
The comparator additionally authenticates all 64 prior generic-baseline sidecars.

| Endpoint | Generic mismatches / 999,424 words | W4 mismatches / 999,424 words |
| --- | ---: | ---: |
| `hidden_state_000` (native embeddings) | 0 | 0 |
| `hidden_state_001` (after block 0) | 0 | 0 |
| `hidden_state_002` (after block 1) | 2,007 | 0 |
| `hidden_state_003` (after block 2) | 138,022 | 0 |
| `hidden_state_004` (after block 3) | 399,176 | 0 |

Both W4 runs match all five official endpoint slices and the 16 qualified
block-0 teacher taps exactly. All 64 W4 stages repeat exactly; all 64 new
generic stages match the previous generic run exactly. An independent root
integer-array word comparator reproduces endpoint and block-0 counts.
Clean/seeded one-word controls yield 0/1. A four-token row rotation changes
16,373 endpoint words; its generic-vs-W4 comparison is explicitly nondiscriminating.
ROBUST within this pinned four-layer diagnostic boundary. There are no
official internal stage taps for layers 1..3; candidate repeat equality does
not establish teacher equality for those internal stages.

Evidence namespace: `/private/tmp/qwen21-fourlayer-hiddenw4-20260930-alv3qL5f`.
Runner SHA `40545ab381de5ad22eb6cce6e358a287c1fb173530a3027f46a18d218bb1376b`;
binary SHA `c00a1111fd51f2eebffb0779d94f6647bb71ea0f869df9a4e9f7c0ef600dbaa6`.
Release build 52929, metadata preflight 52480 and candidate handles
42280 / 34026 / 19716 all exited 0. Each launch independently observed
75% free memory against a >=55% launch gate, with unchanged 180s/3 GiB
bounds, 50% runtime pressure floor and single-thread library settings.
The heavy slot was released between the first candidate and the repeat/control
batch, and immediately after the final terminal result. Recorded candidate
wall times (~74.5..74.7s) are not a matched performance benchmark.

Executed DoD: release-build the pinned scratch runner; execute `--preflight`;
then separately execute `--run-candidate` with `QWEN_HIDDEN_NORM_RUN_LABEL`
set to each of the three labels and `QWEN_FOURLAYER_BINARY` set to the freshly
hashed binary. Only after all sets are frozen, run
`compare_hiddenw4_frozen.py`, then `root_teacher_word_audit.py` with Python 3.
Both exited 0. Comparison report SHA
`bac9a2f9a6b2c065601c764f6b690577ce38b49a1ea66bd144eeea0263843eeb`;
independent root report SHA
`bcfcdc91ceea1636c4fcee082f1cf93268146b8a46007ea03e00484681f6cca1`.
The root fallback audit verifies raw candidate/teacher hashes and counts
using a separately constructed native-integer-array comparator.

The wider falsifier is beyond four layers with unchanged inputs/weights,
fresh source/build binding and separately admitted resource bounds. Distinguish
raw decoder-block outputs from final-normalized hidden states before widening.
Do not enable native conditioning automatically. No full 36-layer, image-quality,
VAE-manifold, or latency conclusion follows; the shared-conditioning photo
pair remains an independent DiT weight/arithmetic question. Refresh on
numerical source, compiler/runtime, input/weight/artifact changes or missing
scratch evidence. Default-off rollback and the hybrid conditioner remain unchanged.

### Qwen3-VL block-0 composed donor replay after Q/K norm fix (2026-09-29)

A bounded 244-token replay fed the hash-pinned official BF16 Q/K/V projection
sidecars into the production block immediately before `normalize_qk`, bypassing
the three native projection GEMMs. It then used production Q/K normalization,
RoPE, causal attention, O projection, post-attention norm, and MLP. The pinned
official trace reports PyTorch 2.6 CPU `sdpa`, **not** MPS. Model/source,
fixture, donor, weight, and trace hashes passed. The generic-profile negative
control retained five Q-norm mismatches; an identical profiled replay was
F32-bitwise repeatable at every captured stage. Root independently reran the
guarded binary with exit 0, 1.916 s wall time, 1,554.59 MiB sampled peak RSS,
and 71% minimum system-free memory (180 s / 3 GiB / 50% guard).

| Stage versus official BF16 sidecar | BF16 mismatches | Relative RMS |
| --- | ---: | ---: |
| Q norm, K norm, post-RoPE Q, post-RoPE K | 0 each | 0 each |
| Attention output (`attended`) | 741 | 0.004256% |
| O projection | 13,159 | 0.017598% |
| MLP down projection | 172,885 | 0.116457% |
| Block output | 117,358 | 0.108526% |

The first **observed** divergence after the exact donor boundary is attention
output. Later differences include both propagated input error and native
operator arithmetic; these counts do not assign causal shares. This verifies
the Q/K norm and RoPE boundary only for this pinned donor replay, not native
Q/K/V projection, full-encoder conditioning, image quality, or VAE behavior.
The next discriminator compares the exact post-RoPE inputs at selected
attention query/head positions against PyTorch 2.6 CPU SDPA score, softmax,
weighted-sum, and output-cast behavior before changing production code.

The scratch runner is
`/private/tmp/qwen21-block0-proj-donor-20260929/qwen21_block0_qk_fixed_replay.cr`
(SHA-256 `33ad48cf8e5c340bce2d4c764b4d68449cc09bf8c7958215aa31e71e6807f0d0`),
and the binary SHA-256 is
`91d19b49faf82a55e0a104bed0a935b78fa384f73845d20c96b125bcd70526c4`.
The replay command is
`python3 /private/tmp/qwen21-block0-proj-donor-20260929/guard_debug_replay.py`;
that guard script's SHA-256 is
`06d86f50ec734fcb8949790e249b1997e629a8c34a900ced8ce5f692b4c2e1e7`.
Refresh after source/runtime arithmetic, pinned model or fixture, official
trace, donor sidecars, or scratch artifacts change.

### Qwen3-VL block-0 attention arithmetic cut (2026-09-29)

On the same pinned 244-token official post-RoPE Q/K and V, a direct replay of
the production causal GQA attention reproduced the 741/999,424 BF16
`attended` mismatches. Forcing PyTorch 2.6 CPU `SDPBackend.MATH` reproduced
the official sidecar exactly (0 mismatches); the unforced CPU SDPA backend
instead differed in 657,017 values. An explicit full-shape F32 batched
Q@K, softmax, and P@V replay also matched the official sidecar exactly.
Thus backend selection is part of this oracle's arithmetic contract; a
generic "CPU SDPA" comparison is not a valid substitute.

A scratch-only scalar candidate split the attention scale between Q and K
before each product, leaving the scalar reduction, softmax, and V accumulation
otherwise unchanged. Across the full output it reduced mismatches from 741
to 262: 600 old mismatches disappeared, 121 new ones appeared, and 141
remained. Root independently recomputed these counts from all three pinned
BF16 sidecars. In 19 preselected mismatching query/head groups plus a
one-key exact control, the first observed production-versus-MATH divergence
was the QK score. This localizes those selected cases only; the full-output
count falsifies split pre-scaling as an exact or ready-to-ship repair. The
remaining differences may include reduction topology and later arithmetic.

No repository attention code or default route changed. This is a block-0
attention-output diagnostic, not a composed-encoder, latent-trajectory, face,
text, or VAE improvement. Next reproduce the MATH arithmetic with a bounded
production-compatible kernel and test the composed block/full encoder before
any same-seed decoded-image claim. The scratch report is
`/private/tmp/qwen21-block0-attention-arithmetic-20260929/attention_arithmetic_report.json`
(SHA-256 `6eb15e55cbd0192fc8b820df8312596a3e6e54212c14d6aa63cb49867709c8bb`);
the production and candidate output SHA-256 values are respectively
`01f81b8aa75f2b3380046c227db7ff60911342ca185b68b8bbcdaec264382579`
and `c197a62beb21ef4ce6778159ddfbea6a490deec1859c138227ef27c14d6e9334`.
Refresh after the official trace, operands, attention source, Torch backend,
compiler, or scratch artifacts change.

### Qwen3-VL block-0 official-attended donor crossover (2026-09-29)

To test whether fixing the 741 attention-output mismatches would matter after
the attention boundary, a scratch-only replay started from the same pinned
official BF16 Q/K/V projection donors as the composed Q/K-norm replay above.
It used production Q/K normalization, RoPE, and the unchanged native
Accelerate O projection, post-attention norm, and MLP. The intervention
replaced only `attended` with the hash-checked official BF16 sidecar; the
control computed `attended` through the production attention route. The
official trace, model/weight, fixture, source, and donor gates passed at HEAD
`506bc5cbac8107115e49fc7a62d09733aab43fdb`. The control reproduced
the earlier 741 attention and 117,358 block-output mismatches. Two guarded
CPU executions returned the same stage metrics; peak sampled RSS was 2,088
and 1,842 MiB, and minimum system-free memory was 71% and 74%.

| Stage versus official BF16 sidecar | Production-attention mismatches | Official-attended donor mismatches | Production-attention relative RMS | Official-attended donor relative RMS |
| --- | ---: | ---: | ---: | ---: |
| `attended` | 741 | 0 | 0.004256% | 0 |
| O projection | 13,159 | 480 | 0.017598% | 0.007896% |
| Post-attention norm | 4,353 | 262 | 0.032243% | 0.009636% |
| MLP down projection | 172,885 | 55,993 | 0.116457% | 0.057292% |
| Block output | 117,358 | 32,960 | 0.108526% | 0.053889% |

The controlled substitution removes 84,398 block-output BF16 mismatches
(71.915%) and 75.343% of squared block-output error on this fixture. These
are *intervention effects*, not additive causal shares: the downstream
nonlinearities and BF16 rounding change the propagation. The remaining 32,960
mismatches also refute attention-only full-block parity. Because the run
begins after the Q/K/V projection boundary, it says nothing about native
Q/K/V projection accuracy, full 36-layer conditioning, DiT trajectory,
decoded text/face quality, or the VAE. The next production-oriented cut is
an exact Torch-2.6-MATH-compatible attention route, followed by this same
composed-block gate and then full-encoder/image A/B.

The bounded runner is
`/private/tmp/qwen21-block0-attended-donor-20260929/qwen21_block0_attended_donor_replay.cr`
(SHA-256 `c76fe569c5fe52c8a591285eac312a68ac24c4d430b8eeca5e45a0a5086da782`);
the compiled binary SHA-256 is
`20e2994b4b487811a1bf941c8ab5f2d8ea1f40ec82e87438d1ec7025943a846a`.
Run `python3 /private/tmp/qwen21-block0-attended-donor-20260929/guard_replay.py`
from the worktree; the guard script SHA-256 is
`7fcc3d7d2288aadc2bb3c172af967e05f74186ad4f018cf3ddda9a946de1d11a`.
Refresh after any official sidecar, fixture, weight, attention/downstream
source, compiler, or scratch-artifact change.

### Qwen3-VL block-0 standalone-SLEEF attention arithmetic (2026-09-29)

The pinned 244-token Russian block-0 post-RoPE BF16 Q/K and BF16 V were
replayed through CBLAS F32 QK and P@V, with the Torch-2.6 CPU MATH split
Q/K pre-scale and a small arm64 NEON softmax shim. The shim calls
`Sleef_expf4_u10` from a separately installed SLEEF 3.9.0 dylib, **not**
from PyTorch. PyTorch 2.6 remains the test oracle, not a linked dependency
of the candidate shim. The standalone dylib and shim linkage were inspected
with `otool -L`; the installed SLEEF license is BSL-1.0.

Root independently reran the scratch probe with
`/opt/homebrew/Caskroom/miniconda/base/bin/python3 standalone_sleef_probe.py`
from `/private/tmp/qwen21-block0-attention-exact-20260929/`. It exited zero:
all valid softmax probabilities matched the PyTorch F32 bit words, and all
999,424 attended BF16 values matched the official sidecar (the candidate
output SHA-256 was
`5f15018635c8e62f32ab08ba873dea50f80efd72d2de21457f28a15790dc2845`).
All 65 adversarial rows across 13 lengths and five input families matched;
the scalar-softmax negative control differed in 24 attended BF16 values and
35/65 adversarial rows. A one-ULP score change altered one probability word,
and the candidate matched the correspondingly changed PyTorch result.

This is a **bounded arithmetic witness**, not a production integration,
full-block or 36-layer parity result, portable packaging, performance gain,
or decoded-image improvement. The shim currently resolves SLEEF through a
Homebrew install name; a distributable single package needs a bundled or
otherwise portable compatible library with correct install name, rpath,
license notice, and signing. The shim timing includes 7,808
Python-to-ctypes row calls and is not an in-process runtime estimate. The
next gate is an opt-in native attention path, then the same composed-block
donor crossover, full encoder, and matched image trajectory. The rerun report
is `/private/tmp/qwen21-block0-attention-exact-20260929/standalone-sleef-3.9.0/sleef_softmax_probe_report.json`
(SHA-256 `1911316808a15860e59786cb9acb965a2a74a72a0fa000499972be729ab298d2`);
the shim source SHA-256 is
`a195bf6e59edebda8c5d6dbefbefde112415e5f1e4b31977ac55f2fb5e27385e`
and the SLEEF dylib SHA-256 is
`e0ae0bebd5542b9f88be96947dd6f0f337ea2f6b75bce1d3b428093aa84f7f4f`.
Refresh after the official sidecar, Torch/Accelerate/SLEEF arithmetic,
compiler, CPU architecture, Q/K/V operands, or scratch artifacts change.

### Qwen3-VL block-0 downstream donor staircase (2026-09-29)

A fresh scratch replay at HEAD `555d109eb1744166e5a1763a75823af72c4d4fd1`
repeated the same pinned 244-token Russian block-0 official-Q/K/V-input
crossover, with production Accelerate CBLAS projections and native downstream
operators. It cumulatively substituted hash-checked official BF16 stage
outputs; all counts below compare the 999,424-element block output against
the official BF16 sidecar. The official-attended baseline was repeated with
all 16 stage hashes identical. A token-row-rotated O-projection donor was the
negative control.

| Cumulative official donors | Block-output BF16 mismatches |
| --- | ---: |
| None: native attention | 117,358 |
| `attended` | 32,960 |
| `attended`, O projection | 6,739 |
| Above plus post-attention norm | 6,739 |
| Above plus MLP gate | 4,608 |
| Above plus MLP up | 239 |
| Above plus MLP down | 0 |
| Wrong O donor (rotated token rows) | 997,926 |

With official `attended`, native O projection still differs in 480 BF16
values; injecting its official output makes the produced post-attention norm
exact and cuts the final mismatch count to 6,739. The final all-donor output
is byte-identical to the official `layers.0` sidecar (SHA-256
`b1d65e38a757ef5438f4eb36565dfe30715b0c2271e338a2e8e0910a5df7f814`),
independently checked with `cmp`. These cumulative intervention effects are
not additive operator-error shares. They identify O-projection arithmetic
and then gate/up/down GEMM arithmetic as production-relevant candidates
*after* exact attention, without proving a portable implementation, native
Q/K/V parity, whole 36-layer conditioning, or an image-quality gain.

The bounded CPU run took 38.527 seconds, peaked at 1,896.14 MiB RSS, and
observed 74% free system memory. The report is
`/private/tmp/qwen21-block0-attention-exact-20260929/donor-staircase/results/qwen21_block0_donor_staircase_report.json`
(SHA-256 `8fb08c54b88a06725bb9444dbacc30cf529a06d80108b4efeb9330da8c06b944`);
the runner and guard source SHA-256 values are respectively
`1a8e962dabc020bffbf782c0de12cf2cb021f2ae462b042ddb7466dd0dc0e83f`
and `d872c2f23745a912da6d4e571a2920763db70c876d767cfe7429fcaa879afe00`.
Root checked the report SHA, baseline-repeat bytes, and final-official bytes.
Refresh after source arithmetic, official trace, fixture, weights, compiler,
backend, or scratch artifacts change. An in-process exact-O arithmetic
crossover is reported below; exact-MLP composition and full-encoder/image
gates remain open.

### Qwen3-VL block-0 exact O-projection composed replay (2026-09-29)

At HEAD `46555196e9317f6d773d28e2c9260968e533c39f`, a scratch-only CPU
replay held the official 244-token Q/K/V and `attended` BF16 sidecars fixed.
It switched only the O-projection calculation between production Accelerate
CBLAS and the existing private Torch-2.6-compatible arm64 BF16 helper; all
post-O operators and weights stayed on the same native path. Root checked the
runner's switch, report SHA, and all four O/block BF16 output sidecars
directly against the official files (999,424 elements each).

| Fixed-attended replay | O-projection BF16 mismatches | Block-output BF16 mismatches | Block relative RMS |
| --- | ---: | ---: | ---: |
| CBLAS O projection | 480 | 32,960 | 0.053889% |
| Torch-2.6-compatible O helper | 0 | 6,739 | 0.023449% |

The exact-O result also makes the post-attention norm exact. Remaining
gate/up/down projection mismatches are respectively 874/946/15,747, so O
arithmetic is a causal local contributor but not full-block parity. A CBLAS
repeat was byte-identical at every stage; rotating the attended donor by one
token row gave 997,926 block-output mismatches. One unbenchmarked full-block
CPU replay took 9.339 seconds with the exact helper versus 0.444 seconds for
repeated CBLAS (~21x); this helper is an arithmetic oracle, not a production
speed candidate. No native-Q/K/V, 36-layer encoder, DiT trajectory, decoded
image, or face-quality improvement is claimed. The guarded child exited 0,
peaked at 2,610.52 MiB RSS below its 3-GiB cap, and observed at least 66%
free system memory.

Report: `/private/tmp/qwen21-block0-oproj-composed-20260929/composed_guard_report.json`
(SHA-256 `28986269b86999af245a3a76ea6ff321abbb7ec5d6d0b235223ec97750bd0df3`);
runner source SHA-256 `f8b3df306172b1805d9672b7e90fc78b6c5c12a13a8847abe3c4e55558bc9a8f`.
Refresh after official sidecars, fixture/weight bytes, production helper or
CBLAS arithmetic, compiler, CPU architecture, or scratch artifacts change.
Next isolate MLP arithmetic on this composed fixture before a full-encoder
conditioning and matched-image promotion gate.

### Qwen3-VL block-0 fixed-context MLP arithmetic factorial (2026-09-29)

At HEAD `f5017fa0d41270370d870231d33158e48d01ca2a`, a scratch-only,
hash-gated CPU replay held the official 244-token block input and O projection
fixed. The earlier exact-O replay had matched the official O sidecar; this
runner reconstructed the attention residual and post-attention norm from the
pinned inputs, matching all 999,424 official norm BF16 words. It then crossed
production Accelerate CBLAS and the existing Torch-2.6-compatible arm64 BF16
scalar helper independently for MLP gate, up, and down projections. The
activation, residual addition, weights, and fixed input were shared across
arms. Root independently compared the exact gate, up, down, and endpoint raw
sidecars with the official captures using `cmp`.

| Exact MLP projections switched from CBLAS | Block-end BF16 mismatches / 999,424 |
| --- | ---: |
| None | 6,739 |
| Gate only | 4,608 |
| Up only | 2,830 |
| Down only | 6,690 |
| Gate and up, native down | 239 |
| Gate, up, and down | **0** |

The all-exact arm also matched every official gate and up BF16 word
(2,998,272 values each), every official down word (999,424 values), and the
complete official block endpoint byte-for-byte. Repeating each native
projection was bitwise stable; the baseline reproduced the prior exact-O
6,739-mismatch result. Rotating the postnorm donor by one token row produced
998,068 endpoint mismatches. Pairwise and third-order endpoint interaction
vectors were nonzero, so the individual switch effects are conditional and
must not be added as independent error shares.

This establishes an exact *local fixed-context arithmetic oracle*, not a
production route. The scalar helper took approximately 17–21 seconds per
MLP projection versus 0.06–0.09 seconds for CBLAS in this one guarded run;
an unrelated concurrent Crystal workload confounds benchmark use. The runner
did **not** recompute native Q/K/V, attention, O, or the other 35 encoder
layers, and it did not generate or decode an image. It does not establish
native conditioning parity, a face/text improvement, or a VAE-support claim.

The guarded child exited 0 with a 3-GiB process-tree RSS cap, 50% sampled
free-memory floor, and 900-second timeout; the wrapper did not emit a peak
RSS or minimum-free measurement on successful exit. The factorial report is
`/private/tmp/qwen21-block0-mlp-exact-20260929-A1hncX/mlp_factorial_report.json`
(SHA-256 `4295e7063aba8c87ad45ba4e191eaf85d05395bc8867a304b59ebfb9647af577`);
runner source SHA-256 is
`31e500055925ee644d5a0db3e6d5fdd26eaacf184f1a8918e18d19112a824480`;
guard record SHA-256 is
`9f9598bfd7d971a65c49e3aa61e58b35928ac7c9a40ed3f74932d0e7a9908bbd`.
Refresh after fixture, official sidecars, BF16 weights, source arithmetic,
compiler/CPU backend, or scratch-artifact changes. Next seek a fast
parity-preserving vectorized MLP route, compose all block-0 boundaries, and
then test the 36-layer conditioner and matched images before promotion.

### Qwen3-VL donor-free composed block-0 arithmetic parity (2026-09-29)

At HEAD `a41b2b1ca384f5f33a0eef6723ca4b2f0dc0ddf9`, a scratch CPU
adapter recomputed the entire 244-token block 0 from the pinned initial
hidden state, mask, generated text positions, and BF16 block weights. It
used the production RMSNorm, QK norm, corrected RoPE, residual, and SiLU
primitives, the existing Torch-2.6 ARM64 BF16 scalar projection helper for
Q/K/V/O/gate/up/down, and the previously qualified CBLAS QK/PV plus active
SLEEF softmax attention policy. No official intermediate tensor supplied a
candidate computation input. Metadata-only preflight validated the official
trace schema and hashes without opening its intermediate sidecars.

The candidate wrote all 16 stage sidecars, including the supplied block
input and final endpoint, and persisted their frozen SHA manifest before
opening the official intermediate files for comparison. Root independently
checked the frozen hashes, official hashes, current source pins, and raw
bytes: **every saved stage is byte-identical to its official BF16 capture**.
The endpoint matches all 999,424 BF16 words, with zero maximum error, RMSE,
and relative RMS. This closes the previous fixed-donor gap for this single
block/fixture: exact local operators also compose into an exact block.

Two four-token candidate repeats matched every stage bit-for-bit; rotating
those four input rows changed 16,373/16,384 endpoint words. Two full-244
production-forward repeats also matched, under the explicit diagnostic
configuration (Torch26 QKV, Accelerate O/MLP, SdpaF32 attention), **not**
the default configuration. A full-row-rotation input control changed
998,402/999,424 endpoint words. These controls test repeatability and input
sensitivity; the exact full-244 candidate itself ran once.

The guarded command used `OMP_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`,
and `OPENBLAS_NUM_THREADS=1`, with `run_safe.sh <scratch>/composed_replay
900 3072 --run`, a 50%-free memory floor, and a fresh 79%-free launch sample
above the 55% gate. It exited 0. Successful wrapper output did not provide
continuous peak RSS or minimum free memory. The candidate timer was
99.556559 seconds; the explicit parity-config production repeats averaged
approximately 13.10 seconds. These are diagnostic costs, not a paired
production benchmark or an acceleration result.

Report:
`/private/tmp/qwen21-block0-composed-exact-20260929-i8sDMj/composed_replay_report.json`
(SHA-256 `5b0a56a883b0169dfecf93ca11adbd23a644630206164f5da5d001e16424333e`);
frozen manifest SHA-256
`c2266029be1a8831ba73e336adddbe307af675a8febc0be89115f7e1351ed107`;
runner source SHA-256
`d4244615df8a19ed1761f50e3914c8cdf0820ab47b4433f2f77cc51cad0d9b96`;
binary SHA-256
`bc08dfaa0f208cb6a188745af52911100e38531414516006782df2b420faac2d`.
The adapter is scratch-only and slower than the existing Accelerate route.
No production source changed, and no other encoder layer, full conditioning,
Metal implementation, or decoded image was tested. Refresh after input,
mask/positions, weights, source arithmetic, CBLAS/SLEEF binaries, compiler,
CPU architecture, or scratch artifacts change. Next seek a fast exact
projection implementation and then test all 36 layers and matched images;
do not substitute this one-block certificate for full-pipeline parity.

### Qwen3-VL exact-order SIMD block-0 partial certificate (2026-09-29)

At HEAD `cc84ab78206996d2e04374257972ed3d0d22053b`, a fresh scratch
adapter replaced all seven scalar projection calls with four-output-channel
ARM64 NEON SIMD. It preserves the 32 partial sums, ascending K traversal,
explicit +16/+8/+4/pair reduction, and BF16 round-to-nearest-even policy;
vector lanes represent different outputs rather than reassociating a single
output's reduction. Attention, norm, RoPE, residual, and SiLU arithmetic
remain the qualified donor-free composed block-0 path above. This is a
scratch CPU implementation, not a production Metal change or LTP/WBA claim.

The guarded attempt scheduled two full 244-token SIMD passes followed by
one same-build scalar pass. Both SIMD passes completed and froze all 16
stages. `run_safe` then exited 1 with
`[KILL] System memory pressure: free 50% <= 50% after ~89s`, before the
scalar stages froze. The process-tree cap was 3,072 MiB, timeout 900 s,
system-free floor 50%, and wrapper launch sample 66%. The guard was not
widened and no retry was made. No RSS-cap violation was reported; this
system-memory stop does not establish its cause or a continuous peak RSS.
The original triplet and paired scalar/SIMD benchmark remain **IN_PROGRESS**.
The start lock and incomplete artifacts are preserved.

A separate partial candidate manifest was pinned before root opened the
official stage bytes. Root independently verified sizes, hashes, and raw
bytes using at most 65,536-byte chunks: all 32 completed candidate files
(16 stages per repeat, 33,980,416 BF16 words in total) match both the saved
official stages and the prior scalar candidate with **zero mismatches**.
Each block endpoint matches all 999,424 BF16 words. The comparison helper's
one-word mutation control passed; the saved four-token row-rotation report
also agrees with the manifest (16,373/16,384 changed words), but root did not
rerun that model control. Analytic cancellation, odd-output tail/canary, and
invalid-K guard probes had independently passed on this exact fresh dylib
before the full attempt.

Recorded SIMD block timers were 24.453 and 24.961 s, including projection
packing in 24.375 and 24.885 s respectively. The earlier scalar oracle took
99.556559 s in a separate run, and the existing explicit parity-config
Accelerate route was faster still. These are diagnostic observations, not
a paired speedup estimate or evidence of production acceleration. The
preparation note is a historical prelaunch record; the partial manifest
supersedes its unlaunched status.

Scratch evidence:
`/private/tmp/qwen21-block0-composed-simd-20260929-BcMoRF/partial_candidate_manifest.json`
(SHA-256 `b95f6574065aba3cbc35bbf660d526c7d3eaa665eecc9b99f82d4aabd0e5a378`);
runner source SHA-256
`1016b46b8f6351d9824b8c6c406bd84d8fa9f40c94d733fd927ba59ee9893cd8`;
binary SHA-256
`16718eed9f27a39d751638650048fea5e19d2ffd8d47dbabd6a1616a4bde256b`;
shim source SHA-256
`0eebd6494f63e0e637a14cf66c1a8cda3ea03e2eb12192188c7e7759f8afb1a1`;
fresh dylib SHA-256
`53edca89e596a956dc5b77cb1fff1e26703c8732bec1ce5c87b1a331eff6fbe9`.
DoD command: `ruby <scratch>/root_stream_verify.rb` (script SHA-256
`4fa2b0bfdbb8c0c9d3893c3e70f1a9b5a56b1c5d61ecaf54fdb44d93210a2044`),
observed exit 0 and `PASS_TWO_SIMD_REPEATS_ONLY_TRIPLET_IN_PROGRESS`;
`root_stream_verification_summary.json` records that bounded result
(SHA-256 `130cad3c2d2d2589e23952ba49ac227c571066a04d1640a2de97afa6ead586b3`).
Adversary verdict: **ROBUST for the saved one-block/two-repeat raw parity
only**. Same-build scalar pairing, other 35 layers, full conditioning,
decoded images, and production speed remain unverified. Refresh after any
input, mask/positions, weight, arithmetic, compiler/CPU, linked-library, or
artifact change. Next model/build admission requires a fresh >=55%-free
launch sample and the unchanged 50% runtime floor; preserve this aborted
attempt rather than overwrite it.

### Qwen3-VL QKV-selector same-seed image preview (2026-09-29)

The pre-RoPE-correction full-encoder default and exact-QKV-selector BF16
sidecars were compared through the **same** pinned Metal Q4 DiT runner and
CPU/F32 VAE. This experiment therefore does **not** test the RoPE correction
above. The 512x512 Russian-sign prompt, seed 7, initial latents, both masks,
10 Euler steps, GGUF, VAE weights, and decode runtime were held fixed. The
earlier default PNG was reused only after its conditioning payload and
runner/model/source hashes matched; the selector arm ran once under the same
32,768-MiB process-tree cap and 12% system-free floor, then decoded to PNG.

The selector final-latent relative L2 was `0.04053974` versus default and
`0.06128801` versus the official-conditioning arm; the existing default arm
was `0.06345343` versus official. These are distances, not perceptual scores.
Root independently checked the latent lengths and distances, image/latent
hashes, and both 512x512 PNGs. Composition is very similar, while neither
preview makes the requested Cyrillic sign reliably legible. The small face
region at this size/step count does not support an eye-anatomy verdict. The
selector-only DiT call reported 101.26 seconds versus the historical default
arm's 85.76 seconds; sequential, unpaired host conditions prohibit a speed
claim. Its hash-pinned scratch report is
`/private/tmp/qwen21-qkv-image-ab-20260929/REPORT.md` (SHA-256
`4c5fd1ccf2054de7706428598eeac9c9f22fe1385b579b11ea6e9219941ddb0a`).
The opt-in selector remains diagnostic, not a quality promotion; refresh after
conditioning sidecars, runner, GGUF, VAE, solver, seed, or scratch outputs
change, and use multiple prompts/seeds for any broader quality claim.

### Qwen3-VL isolated layer-34 input discriminator (2026-09-29)

A scratch-only current-source probe fed the **official** 244-row
`hidden_state_034` into layer 34 with fixed local BF16 weights, F32 SDPA,
Accelerate non-QKV projections, and either default or exact-QKV projection.
It compared each output to official `hidden_state_035`. Both single-mode runs
passed the same 1,800-MiB process-tree cap and 12% system-free floor. An
initial combined-mode run exceeded that cap; the runner was split into two
processes without widening the guard.

| Retained layer-34 output on official input | Default QKV | Exact-QKV selector |
| --- | ---: | ---: |
| Relative RMS versus official | 0.00102114 | 0.00075602 |
| BF16 mismatches / 942,080 | 126,496 | 63,748 |
| Maximum absolute error | 4 | 4 |

The selector is locally closer on this *clean official input*, so the older
composed layer-34 RMS jump (`0.01325` default versus `0.02071` selector) is
not explained by a large isolated clean-input regression. Incoming-state
drift amplification or an input/backend interaction is plausible, **not
established**: the actual native composed `hidden_state_034` was not saved.
The scratch runner used block source SHA-256
`b75e63a639cf47927389669a114d4cbc2665c1d67ad0bf72904fe127a91ae277`
and recorded fixture, binary, weight, guard, and output pins in
`/private/tmp/qwen21-layer34-discriminator-20260929/report.md` (SHA-256
`041b1090a4cbf024f58f3f8f4558ff177e11fbaf830157fb929c3dbc805f9d8e`).
Root inspected its source and both run captures; the probe was not
independently rerun. Its result is bounded to this isolated input and decays
with source, fixture, weights, backend, or scratch artifacts. The next
discriminator needs the actual current-source composed layer-33 output as
the layer-34 input, with the official input as a paired control.

### Composed layer-34 input/backend crossover (2026-09-29)

The post-RoPE-fix 36-layer sweeps saved both actual native `h034` inputs,
then a 2x2 crossover held each input fixed while varying only L34's QKV
backend. Official `h034` through both backends was the positive control.
The first 2-GiB guarded sweep was stopped after layer 1 by the memory cap,
not by a parity failure. Both subsequent sweeps and six isolated arms passed
sequential 8-GiB/1800-second/12%-free guards, with unchanged fixture,
weights, mask, and non-QKV backend.

| L34 input | Default QKV retained rel-RMS | Selector QKV retained rel-RMS |
| --- | ---: | ---: |
| Native default `h034` | 0.013000210 | 0.012999178 |
| Native selector `h034` | 0.017802965 | 0.017799970 |
| Official `h034` | 0.001021139 | 0.000756018 |

The local backend change is tiny on either fixed native input, whereas
swapping the two native inputs changes output error by about 0.0048. Yet
*before* L34 the selector input is closer to official `h034`: retained
rel-RMS 0.009003876 versus default 0.011928596. Their ordering reverses
at `h035`: selector 0.017799970 versus default 0.013000210. This is
input-direction/L34-path sensitivity, not a larger scalar input error or
proof that one named operation caused it. On the final retained `h036`,
default is 0.018764452 and selector 0.020345479; neither is a decoded-image
quality score. The report and raw captures are under
`/private/tmp/qwen21-composed-l34-20260929/` (`report.md` SHA-256
`455766d6c1a1f192ecf348c92117634c8016dc54d5170af01efdc6d51c16cedc`).
The next causal cut should test the L34 sensitivity to the two residual
directions on matched input; a same-seed DiT/VAE image A/B is still needed
before quality promotion. Refresh after source, fixture, weights, backend,
or scratch artifacts change.

### Russian layer-0 attention replay on saved inputs (2026-09-28)

A CPU-only, SHA-gated PyTorch 2.6.0 SDPA MATH replay separated the native
attention operator from the already-different post-RoPE Q/K and V inputs in
the pinned 244-token Russian Qwen3-VL trace. It used the official all-visible
mask with causal attention, 32 query and eight KV heads of width 128, and
four-way `repeat_interleave` for GQA. No model/checkpoint, Transformers, or
GPU was loaded. Replaying the *official* saved Q/K/V reproduced its attended
BF16 output exactly (0/999,424 mismatches), establishing a layout and
backend positive control. Noncausal attention and group-major KV repetition
were large negative controls (47.203% and 118.181% relative RMS to the
correct native-input replay).

| Saved-input comparison | BF16 mismatches / 999,424 | Relative RMS |
| --- | ---: | ---: |
| Official-input SDPA vs official attended | 0 | 0% |
| Native-input SDPA vs native attended | 727 | 0.004291% |
| Native-input SDPA vs official attended | 57,683 | 0.061854% |
| Captured native attended vs official attended | 57,848 | 0.061796% |

Thus the native attention arithmetic has a small but nonzero same-input gap
on this fixture. Feeding the already-diverged native Q/K/V through official
SDPA yields nearly the entire observed attended-output gap, so attention
arithmetic alone is not a plausible dominant explanation for this layer's
composed error. These norms are not additive causal shares: upstream
normalization, projections, and RoPE remain mixed in the native inputs.
This does not establish 36-layer text-encoder parity or image-quality impact.
In the current full-Q8 DiT parity trajectory the conditioning is the
*official* Qwen3-VL output, so this native-encoder gap cannot explain that
trajectory's same-input DiT latent drift.

The scratch replay script and report are
`/private/tmp/qwen21-russian-attention-replay-20260928/replay.py` (SHA-256
`3d4a01d81be3fc0577d2d574e3f3267da8752efa1cb36cd0babc902c58e7b453`)
and `report.json` (SHA-256
`f0f86a827adb03675ab04e49dc0a312348a7d213579d713dae8a39afd36bbf6b`).
The original replay was pinned to source HEAD
`7aa36d9c202ec10eb007944b7ba6dd798c5fefb0`. Root re-executed its
`build_report` under the later docs-only HEAD
`cec39845ef213a6aa9191c86c2752fc8bc026a27`, changing only the expected
HEAD guard in memory; all pinned code and sidecar hashes passed, and every
comparison and replay-output hash matched the report. Scratch sidecars may
expire. Refresh after changing model/prompt, native attention source,
PyTorch SDPA backend, head/mask layout, or saved traces.

### Portrait resolution and latency probe (2026-09-24)

The daylight prompt above was also run through the unchanged hybrid path on
an Apple M2 Max, with pinned official CPU/BF16 text conditioning, the
Q4-labeled GGUF DiT on Metal, seed 7, and offline CPU/FP32 VAE decode.
The 512-, 768-, and 1024-pixel conditioning bundles retained identical text
embeddings and masks;
their initial-noise shapes necessarily differed. The immutable Metal runner
SHA-256 was
`39aa3ca65937b101033bd7bbce8fc2efe17649abd523b06e66824779110438f7`.
The source revision was `3782f406a0db5f0f4ee461a354ec7989b735ff3c`;
the GGUF and VAE SHA-256 values were
`51998ad7c068ce7d68e233237537900ffe874ab4d5c72e20758f5f18ceb15b8a`
and `a07a1b7c4ee2966a1b3bdc37de9b4f983d56937e46619f709a80b6e490675417`.
The 768-pixel conditioning payload SHA-256 was
`14f1c790d0edeb86e007ee61a43e8495d3eec02b83a08fd43e9faef34edcb86b`.

| Image size | Target latent tokens | Steps / path | DiT denoise time | Result |
| --- | ---: | --- | ---: | --- |
| 512x512 | 1,024 | 2, ordinary | 18.077 s | Latent payload emitted; timing probe only |
| 768x768 | 2,304 | 2, ordinary | 58.364 s | Latent payload emitted; timing probe only |
| 768x768 | 2,304 | 2, phase-split diagnostic | 113.856 s | Latents byte-identical to ordinary path |
| 768x768 | 2,304 | 40, ordinary | 2,006.751 s | Complete latent payload and decoded PNG |
| 1024x1024 | 4,096 | 2, ordinary, first attempt | Not available | A native command-buffer wait exceeded the 120 s watchdog; no latent output |
| 1024x1024 | 4,096 | 2, phase-split diagnostic | 131.021 s | Finite latent payload; no decoded PNG |
| 1024x1024 | 4,096 | 2, ordinary, one retry | 126.964 s | Finite latent payload, byte-identical to phase-split |

The 768x768 ordinary 40-step runner exited successfully after 2,006.94 s
wall time (33 min 27 s). Conditioning preparation took 23.75 s, and the
separate VAE decode took 53.58 s, for about 34 min 44 s from existing weights
to PNG, excluding downloads and environment setup. The PNG is 768x768 RGBA
with SHA-256
`306348ec73e07264d3edc263ecb6b86cf354f35feac98b493e860ae3c03b1926`;
the 589,824-byte float32 latent payload has SHA-256
`3f0005070d50de6240f59dd6bd93f9ac8bf8f6c17490a48250a150901ac400f6`.
All 147,456 latent values are finite. The portrait is visually photographic,
but its composition differs from the 512x512 output; this is not a controlled
causal proof of quality improvement from resolution alone.

The 768x768 two-step phase-split run tested the diagnostic path with the
default watchdog and produced exactly the same 147,456 float32 values as the
ordinary two-step run (`max_abs=0`), at 1.95x its denoise time. This phase
mode changes command-buffer boundaries and the projection route, so its
latency must not be reported as the ordinary path's speed. The ordinary
1024x1024 first-attempt failure hit the repository's per-command-buffer safety
watchdog, not an official Qwen-Image resolution cap or a proven out-of-memory
condition. A subsequent two-step phase-split diagnostic completed at 1024x1024
without changing that watchdog (131.157 s process wall time), emitting a
1,048,576-byte payload with all 262,144 float32 values finite, SHA-256
`8bee97ed578ab3ea628d7fda6d836188f6f6a76892ca24cdd18305cf8904c602`.
One ordinary-path retry then succeeded with the same unchanged watchdog:
126.964 s denoise, 127.103 s process wall, and a byte-identical finite latent
payload (`max_abs=0`). The first failure therefore did not reproduce under
this retry; its underlying cause remains unknown. Both successful runs are
execution-capability probes, not completed 1024-pixel images or sustained-run
latency measurements. Their total denoise times exceed 120 s because the guard
applies to each native command-buffer wait, not the entire run.

The current input validators accept dimensions divisible by 32 from 32 to
4096 pixels per side, but that is a syntactic limit, not a measured runnable
maximum. The [official Qwen-Image-2.1 model card](https://huggingface.co/Qwen/Qwen-Image-2.1)
shows a 2048x2048, 40-step example and presets near 4.2 megapixels; it does
not declare those dimensions an absolute maximum. Our highest completed
prompt-to-PNG result here is 768x768; the highest successful two-step latent
probe is 1024x1024. The current attention kernel scans keys for each query,
so its image-token work grows quadratically. Accordingly,
the observed 512-to-768 two-step denoise increase is 3.23x for 2.25x as many
pixels; the successful 768-to-1024 two-step comparison is 2.18x for 1.78x as
many pixels. The 768 two-step time extrapolates poorly to 40 steps:
58.364 s x 20 would predict 19 min 27 s, while the measured run took
33 min 27 s. Do not project full-image latency from a two-step probe without
sustained-run timing. These artifacts live under
`/private/tmp/qwen21-resolution-probe-20260924-r1` and are ephemeral; model,
conditioning, runner, driver, or host-pressure changes invalidate the timings.

## Goal

Admit Qwen-Image 2.1 weights into the native Metal engine without treating a
file name such as `Q4` as evidence of its actual tensor policy.

## Text-to-image prototype (2026-09-22)

The narrow text-to-image path uses the existing GGUF Metal DiT and FlowMatch
driver, with the official Qwen3-VL text encoder/processor and 64-channel VAE
running through local PyTorch/Diffusers components. Diffusers does not execute
the transformer. This is a hybrid integration, not a fully native image engine.
The initial route uses a deterministic seed, explicit pixel dimensions, and
40-step guidance-free sampling.

- **Admitted after evidence:** a versioned, shape-checked handoff of Qwen3-VL
  prompt embeddings, valid-token mask, target noise, and target shape to the
  native denoiser; a versioned, shape-checked handoff of its final latents to
  the reference VAE decoder; and a PNG produced from an actual prompt with
  the pinned real GGUF. On 2026-09-22, `red cube`, seed 7, 256x256, 40 native
  DiT steps produced an RGBA PNG (SHA-256
  `396ee177a3689ca7d9a035ab4d26ecd58a065215017df56ee64fb1d7084fd841`).
  The official component revision was
  `790c92633540aa0cb11d9abf19eb46d861714758`; the Diffusers source was
  `8b3c707ebd3ec4881f4190cf42931da07eaf3b65`. The finite real-prompt
  two-step Metal regression and all 52 Qwen-Image 2.1 Crystal examples passed;
  the Python bridge tests passed 14 cases with one expected skip. A second
  40-step run with the default code path reproduced both latent and PNG hashes.
- **Guard:** Qwen-Image 2.1 consumes *unpatched* 64-channel VAE latents. Its
  spatial sequence is `height/16 * width/16`, and each DiT token is one VAE
  spatial location. The VLM image-placeholder mask still expands one slot to
  four image tokens; that slot expansion is not 2x2 latent packing. Reject a
  bridge that uses the older Qwen-Image 2x2 pack/unpack or misaligns either
  mask with the target sequence.
- **Deferred in the initial prompt-to-PNG transition:** image-conditioned
  editing, classifier-free guidance, prompt rewriting, image-quality ranking,
  custom text-encoder/VAE kernels, and DiT speedups. Optimization is now a
  separate, measured transition; the other features remain deferred.
- **Falsifiers:** a mismatched binary length, non-finite float, wrong channel
  order, incorrect mask/placeholder count, wrong VAE normalization, or a PNG
  produced without executing the native GGUF denoiser. A smoke PNG is not an
  image-quality claim; visual inspection and a reference comparison remain
  separate checks.
- **Known guard:** the fused BF16 text projection originally yielded all-NaN
  output for real Qwen3-VL embeddings on M2 Max. A saturated-GELU guard now
  keeps its real projection finite, but `QWEN_IMAGE21_FUSED_TEXT=1` remains
  opt-in because full-run latency has not improved. The default route still
  uses separate Metal projections with host GELU. Fused timestep and resident
  block paths remain enabled.

The observed PNG supports basic prompt adherence only; quality, reference
parity, varied prompts and larger resolutions remain unverified. The evidence
decays if model revisions, GGUF packing, Diffusers behavior, Metal kernels or
the bridge schema change. Rollback is to remove the bridge and reference-side
scripts while retaining the earlier transformer/scheduler implementation.

With an isolated Python environment exposing Torch, Transformers 5.x,
Diffusers `QwenImage21Pipeline` and Pillow, and local official model components
under `$MODEL_DIR`, reproduce the same three boundaries as follows. `$GGUF`
must be the pinned file below; compile the native runner with the project's
Metal bridge before use.

```sh
MODEL_DIR=/path/to/Qwen-Image-2.1-components
GGUF=/path/to/Qwen-Image-2.1-Q4.gguf
crystal build --link-flags='-fuse-ld=/usr/bin/ld build/bridge.o -framework Metal -framework Foundation -lc++' \
  scripts/qwen_image21_generate_latents.cr -o /private/tmp/qwen-image21-generate-latents
python scripts/qwen_image21_prepare_conditioning.py \
  --model-dir "$MODEL_DIR" --output-dir /private/tmp/qwen21-condition \
  --prompt 'red cube' --width 256 --height 256 --seed 7
/private/tmp/qwen-image21-generate-latents "$GGUF" \
  /private/tmp/qwen21-condition/qwen_image21_conditioning.json \
  /private/tmp/qwen21-latents 40
python scripts/qwen_image21_vae_decode.py \
  --manifest /private/tmp/qwen21-latents/qwen_image21_latents.json \
  --model-dir "$MODEL_DIR" --output /private/tmp/qwen21-red-cube.png \
  --device cpu --dtype float32
```

These output directories must be new or empty. The prepared bundle records
the official model revision and payload SHA-256; the native reader checks the
schema, payload checksum and presence of a revision before running the DiT.
Reference components are loaded locally, without a network fallback during
generation.

## Optimization evidence (2026-09-23)

The pinned real `red cube`, 256x256, seed-7 path took 19.84 s for CPU prompt
conditioning, 57.99 s for 40 native Metal DiT steps, and 9.65 s for CPU FP32
VAE decode in one sequential cold run. These are stage observations, not a
repeatable end-to-end speed claim. A later `--device auto` conditioning run on
the same Mac selected CPU and reproduced the baseline binary payload SHA-256
exactly. Automatic MPS selection was removed because the default Qwen3-VL MPS
grouped-query attention path aborted; explicit MPS with eager attention is
experimental. One such run produced finite embeddings
and a PNG, but its final latents differed from CPU conditioning by relative
L2 `0.0207`, and quality across prompts is untested. CPU remains the safe Mac
default; CUDA selection is unchanged.

The fused Metal text chain's first BF16 projection was finite; its GELU
produced NaNs on large finite activations. Clamping only the saturated GELU
tails (`x > 10` to `x`, `x < -10` to zero) preserved finite real-model output:
the fused/separate text projections differed by at most `0.0002442`. The
40-step fused run had finite latents, relative latent L2 `0.000348` against
the default route, and a decoded PNG differing in 3216 of 65536 pixels by at
most two channel levels. Its 58.72 s denoise observation did not establish a
speedup against the approximately 58 s default. Keep the fused route opt-in.
The complete post-fix Qwen-Image Metal suite passed 54 examples against the
pinned real GGUF and conditioning bundle; the Python bridge suite passed 16
tests with one expected skip.

A run-local prompt-projection cache was prototyped and rejected for now. It
avoided the two text matrix multiplications on later steps, and all six
40-step runs preserved the baseline latent SHA-256. However, two on-first
pairs favored the cache slightly while a reversed off-first pair favored
uncached execution by 2.39 s. That falsified a robust speedup claim under
current host noise; the added mutable state and concurrency restriction did
not earn a place in the runtime. The evidence can be revisited if text
projection becomes a measured bottleneck at a different prompt scale.

A real 256x256 step profile attributes approximately 63% of diagnostic GPU
phase time to the Q8_0 Q, K, and attention-output projections and 10% to
attention itself. The diagnostic path splits a normal one-command-buffer step
into 418 buffers, so those shares rank optimization targets but do not predict
whole-step speedup. A proposed Q8_0 input-reuse tile passed exact output
parity but failed the normal-path latency gate below. Register-local reuse
across two output channels subsequently passed the bounded whole-forward
gate below on M2 Max, without staging input in threadgroup memory.

## Admitted now

- Parse GGUF `qwen_image` metadata without mapping the tensor payload.
- Support GGML BF16 tensor type 30 in byte sizing and CPU dequantization.
- Inventory actual per-tensor quantization types and storage sizes.
- Recover and validate ComfyUI `comfy.gguf.orig_shape.<tensor>` metadata.
- Validate the exact 32-block Qwen-Image 2.1 DiT tensor inventory.
- Report whether every tensor type is readable by the current Cogni-ML GGUF
  dequantization layer.
- Execute a parameterized one-block CPU reference with the upstream 2.1
  equations: affine-less LayerNorm, per-head Q/K RMSNorm, three-axis RoPE,
  block-causal attention, shared tanh modulation gates, and fused SwiGLU.
- Multiply BF16 GGUF matrices directly in the CPU reference path.
- Check the complete tiny block against an independent PyTorch oracle.
- Reject truncated GGUFs before exposing any mmap-backed tensor slice.
- Recover mathematical projection dimensions from Comfy `orig_shape` metadata
  while preserving ordinary GGUF `[in, out]` dimension semantics.
- Load all top-level and 32 transformer-block weights as zero-copy mmap slices,
  with exact per-projection shape validation and explicit mmap lifetime.
- Reuse the Qwen 3.5 Q8/Q5/Q6 Metal projection kernels inside the exact block
  reference. On two real tokens through block 0, the CPU/Metal boundary produced
  `max_abs=1.5258789e-5` and cosine `0.999999999999972` across 8192 outputs.
- Execute the exact batch-one outer transformer contract: zero-centered text
  RMSNorm and projection, VLM image-slot expansion, condition/target latent
  substitution, shape-derived image block ids, centered three-axis positions,
  padding validity, sinusoidal timestep embedding, causal `t=0` prefix
  modulation, all transformer blocks, adaptive output norm, and output head.
- Check that complete outer forward against an independent tiny PyTorch oracle,
  including the appended target placeholder slots used by the official
  pipeline. Adjacent image slots are explicitly kept as separate attention
  blocks, and prefix output is timestep-independent under causal conditioning.
- Execute the complete outer transformer with all 32 real mixed-quant blocks
  for a minimum valid `2x2` target. The measured hybrid run used 192 Metal block
  projections and produced finite output. Before the top-level BF16 Metal route,
  this minimum-size check completed in approximately `3.61` seconds.
- Keep a complete DiT block sequence Metal-resident behind one outer-transformer
  backend call. Affine-less LayerNorm and modulation, per-head Q/K RMSNorm,
  three-axis RoPE, segmented block-causal attention, SwiGLU, residual updates,
  and all six mixed-quant projections per block are encoded into one command
  buffer with shared scratch and ping-pong hidden buffers.
- Execute all 32 real mixed-quant blocks with one command buffer, zero
  intermediate readbacks, 192 projection dispatches, and one final hidden-state
  readback. Against the prior hybrid reference on the minimum valid `2x2`
  target, the outer output produced `max_abs=2.771616e-6` and cosine
  `0.9999999999998054`. A real single-block check produced
  `max_abs=0.00012588501` and cosine `0.999999999999791`.
- Cache the causal prefix K/V tensors for every DiT layer in persistent Metal
  buffers after the first transformer evaluation. Later FlowMatch evaluations
  recompute only the contiguous target suffix while assembling full attention
  K/V on-device and retaining one command buffer, zero intermediate readbacks,
  and one final readback. A real 32-layer check with an unchanged text prefix,
  changed target latents, and changed timestep recomputed four of five tokens
  and matched a complete hybrid reference with `max_abs=5.401671e-6` and cosine
  `0.9999999999988506`.
- Invalidate the prefix cache fail-closed when its token boundary, prefix hidden
  state, prefix modulation, prefix positions, prefix image ids, prefix key
  validity, layer objects, or block configuration changes. A tiny GPU check
  verifies both the cache-hit path and rebuild after a changed prefix value.
- Execute all eight top-level BF16 matrix shapes with a batch-capable Metal
  kernel; the empty-text minimum target evaluates six of them. The kernel reuses
  the registered whole-model mmap buffer plus tensor offset rather than copying
  weights into a second allocation, while synthetic heap-backed weights retain
  the existing per-weight upload fallback. A full real outer-forward check
  with one text token exercises all eight shapes; against a selective reference
  that leaves only BF16 on CPU it produced `max_abs=3.8146973e-6` and cosine
  `0.9999999999996982`.
- The prototype includes a fused text-projection/GELU command buffer and a
  separate fused timestep/modulation/output-scale command buffer. The real
  Qwen3-VL fused text chain is finite after the saturated-GELU fix, but remains
  opt-in without a measured whole-run gain; the separate BF16 Metal projections
  and host GELU remain the default text path. The fused timestep path remains
  in use. This is not a throughput claim.
- Keep the resident block result on-device through affine-less LayerNorm,
  per-token output scaling, and the BF16 output projection. The final head is
  encoded as the 193rd projection dispatch in the existing stack command
  buffer, so only the projected transformer output is read back. On a prefix
  cache hit, the persistent prefix output and resident target output are joined
  on-device before the final head; the target hidden state is not read back or
  re-uploaded. The real no-text 32-layer check produced
  `max_abs=2.1457672e-6` and cosine `0.9999999999997731`; the real changed-target
  prefix-cache check produced `max_abs=1.013279e-5` and cosine
  `0.9999999999977098`.
- For full passes without a reusable causal prefix, project `img_in` and the
  available timestep rows directly into the resident stack command buffer. GPU kernels
  assemble the mixed text/image joint sequence and select per-token modulation
  and output-scale rows; no image or timestep projection is read back to the
  host. Text normalization and its fused projection still return a host array.
  The real mixed condition-image/text/target-image check produced
  `max_abs=0.0039245486` against the hybrid reference and zero difference
  against the former stack input route. A separate causal two-row check
  produced `max_abs=2.3841858e-6`. The Qwen-Image hybrid reference now uses
  the same buffer-level K-quant GEMV route as the resident stack at all batch
  sizes; the general Qwen 3.5 Q5/Q6 batch GEMM route diverged on the mixed
  nine-token probe and is not used as this reference.
- Build and reuse causal prefix K/V with Metal-resident image projection,
  timestep projections, joint-sequence assembly, and row selection. A raw-input
  certificate compares encoder inputs and their projected text, condition-image
  latents, prefix source/layout metadata, the `t=0` timestep row, top-level
  projection tensor identities, text normalization, layer identities, and block
  configuration, assuming loaded tensor payloads remain immutable. Changed
  target latents and the active timestep row may hit;
  changed encoder or condition-image inputs rebuild. Prefix queries must not
  attend suffix keys. The real 32-layer text-prefix hit recomputed four of five
  tokens with `max_abs=1.013279e-5` against a full reference; a mixed
  text/condition-image prefix also hit and rebuilt on changed condition data.
- On a resident prefix hit with an ordered image-only target suffix, `img_in`
  uploads and projects only target rows directly into the active hidden buffer.
  Target modulation is selected for active rows; final output scales still
  cover the complete prefix-plus-target sequence. A nonconforming suffix takes
  the uncached full resident route. The real condition-image check projected
  eight image rows on build/rebuild and four on hit, while retaining output
  parity with the full reference at `max_abs < 0.05`. An eight-pair warm profile
  on M2 Max measured median full-forward wall time of `128.4 ms` on rebuild and
  `85.1 ms` on hit; complete GPU command time was `123.0 ms` and `80.7 ms`.
  The input-command encoding medians were `0.077 ms` and `0.052 ms`. This is a
  small paired hit-versus-rebuild observation, not an old-versus-new A/B or a
  component-level GPU attribution; DiT also processes fewer active tokens on
  a hit. A full resident pass over nine tokens and a cached pass over four
  cross the default eight-row GGUF GEMM/GEMV threshold: their outputs differed
  by `0.0021353364` maximum. Two independent full passes were identical, all
  32 prefix K/V tensors matched, and the difference survived temporary
  restoration of the former full-input preparation. With
  `QWEN35_GEMM_BATCH_THRESHOLD=16`, both paths used GEMV and this difference
  disappeared. Reproduce timing with `scripts/qwen_image21_prefix_profile.cr`.
- On the same host and minimum `2x2` target, the unfused outer-forward observation
  changed from approximately `3.61` to `0.92` seconds, and two FlowMatch steps
  changed from approximately `6.76` to `1.31` seconds. These are implementation
  smoke timings, not representative-token throughput claims.
- Profile the real 32-layer GGUF with 256 condition-image and 256 target-image
  tokens plus one text token (513 joint tokens), using synthetic embeddings and
  latents. On M2 Max, three warm paired samples measured median complete
  forward wall time of `5398 ms` for a cache rebuild and `2797 ms` for a hit;
  their GPU command times were `5356 ms` and `2757 ms`. A diagnostic mode
  splits the normally single DiT command buffer at phase boundaries, and
  matches the normal outputs exactly in this probe. Across two diagnostic
  samples, the combined Q/K/V plus output projections accounted for roughly
  73% of summed phase GPU time, attention roughly 12%, and cache-copy below
  0.2%. A further single diagnostic sample split Q, K, and V: on rebuild,
  Q=`1101 ms`, K=`1113 ms`, V=`78 ms`, output=`1107 ms`, and attention=`541 ms`;
  on hit, Q=`543 ms`, K=`543 ms`, V=`38 ms`, output=`541 ms`, and
  attention=`286 ms`. This is phase attribution under extra command-buffer
  submissions, not an end-to-end speedup or a production-resolution result.
  Q/K/output use Q8_0 GGUF tensors; at the time of this baseline, the buffer
  route selected Q8_0 GEMV for every batch size. The F32 prefix K/V allocation at this shape
  is theoretically `269484032` bytes; that is not a measured total Metal
  working set. The profile reports host buffer preparation and final readback
  separately, but does not isolate GPU transfer or launch cost from command
  waiting. Reproduce the old-route baseline with
  `QWEN_IMAGE21_Q8_BATCH=0 crystal run scripts/qwen_image21_prefix_profile.cr -- MODEL.gguf 3 16 16 2`.
- Use a Qwen-Image-local Q8_0 kernel that reuses each quantized weight block
  across eight adjacent batch rows for Q, K, and attention output projections
  at batch size `>=16`. Other weights and shorter batches retain the existing
  Qwen 3.5 route. `QWEN_IMAGE21_Q8_BATCH=0` restores the prior route without a
  weight-format change. A synthetic Q8_0 matrix test covers batch sizes
  `1,7,8,9,16,17,32,64,256`; a real mixed-quant block and three real-weight
  32-layer A/B shapes preserve output parity, with `max_abs=0` in the A/B
  profiles. After one warm pair, three alternating-order pairs on M2 Max gave
  median candidate/baseline wall ratios for rebuild/hit of `0.738/0.789` at
  16 target + 16 condition-image tokens, `0.631/0.632` at 64+64, and
  `0.693/0.671` at 256+256. These are scoped synthetic-latent, real-weight
  measurements, not production-resolution or image-quality evidence. The
  host's absolute timing drifted substantially between runs, so the paired
  ratios are more informative than cross-run millisecond comparisons. Set
  `QWEN_IMAGE21_Q8_BATCH_AB=1 crystal run scripts/qwen_image21_prefix_profile.cr -- MODEL.gguf 3 16 16 0`
  for the alternating route/parity probe.
- Reuse each Q8_0 input value across two output channels within a SIMDgroup,
  preserving the existing per-channel accumulation order and avoiding
  threadgroup storage and barriers. The automatic route is limited to exact
  `Apple M2 Max` and batch `>=256`; `QWEN_IMAGE21_Q8_REGISTER_REUSE=0` restores
  the established batched Q8_0 kernel, while `=1` forces the reuse kernel for
  eligible batched Q8_0 calls as an experiment. The outer
  `QWEN_IMAGE21_Q8_BATCH=0` rollback to the older Qwen 3.5 route is unchanged.
  Synthetic GPU checks compare the two Q8 kernels exactly across batch,
  output-channel, and odd-Q8-block tails with non-unit scales and a NaN mask.
  The bounded real-weight 513-token evidence and its scope are recorded below.
- With that Q8_0 batch route enabled, profile the same real 32-layer GGUF at
  larger synthetic condition/target image grids, each with one text token.
  After a warm pair, the `24x24 + 24x24` (1153-token) run used two normal
  rebuild/hit pairs and one diagnostic split pair; the `32x32 + 32x32`
  (2049-token) run used one normal pair and one diagnostic split pair. The
  diagnostic path matched normal outputs exactly on both rebuild and hit
  (`max_abs=0`). Its 418 command buffers make its phase sums unsuitable as
  direct estimates of normal one-command-buffer latency. Within each
  diagnostic pass, attention and the three Q8_0 Q/K/output projections took:

  | Joint tokens | Attention, rebuild/hit | Q/K/output, rebuild/hit |
  | ---: | ---: | ---: |
  | 1153 | 29.0% / 31.3% | 54.9% / 51.1% |
  | 2049 | 40.4% / 42.3% | 47.0% / 43.9% |

  Attention is the largest individual phase at 2049 tokens and approaches
  the three Q8_0 projections combined, but this single diagnostic sample per
  shape does not establish a stable crossover or a new kernel's speedup. The
  2049-token normal wall observations were `55.43 s` rebuild and `28.09 s`
  hit (`n=1`), with noisy host load; do not compare their absolute values to
  prior runs as an A/B. The theoretical F32 prefix K/V allocation at this
  shape is `1074790400` bytes, not a measured total GPU working set. Reproduce
  with `scripts/qwen_image21_prefix_profile.cr` using `1 32 32 1` for the
  2049-token probe.
- Reproduce the model's configured deterministic FlowMatch Euler schedule:
  linear input sigmas, exponential resolution shift over the exact
  `256..8192` sequence-length range, terminal stretching to `0.02`, and Euler
  updates. A two-step model-backed loop executed 396 Metal projections across
  two complete 32-block evaluations and produced finite changed latents.

## Pinned bootstrap artifact

- Repository: `realrebelai/Qwen-Image-2.1_GGUFs`
- Revision: `8d393b750593a72ee040fe7d40611f479ccee679`
- File: `Qwen-Image-2.1-Q4.gguf`
- Bytes: `5959127264`
- SHA-256: `51998ad7c068ce7d68e233237537900ffe874ab4d5c72e20758f5f18ceb15b8a`
- Actual tensor policy: `BF16:8,F32:65,Q8_0:96,Q6_K:64,Q5_K:32`

The repository README describes this policy as its Qwen-specific mixed Q4
release even though its recommended long `Q4_K_M-HQv3` label does not match the
current short filename. The loader trusts the inspected tensor directory, not
either label.

## Rejected attention probe

The one-SIMD-group-per-query/head prototype removed per-key threadgroup
barriers while retaining online softmax, the existing block-causal/image mask,
and O(1) per-query scratch. A real-weight, synthetic-latent full-forward A/B
warmed both routes and alternated their order over three measured pairs at each
shape. Median candidate/legacy wall ratios were:

| Joint tokens | Rebuild | Prefix hit |
| ---: | ---: | ---: |
| 513 | 0.984 | 1.031 |
| 1153 | 1.025 | 1.073 |
| 2049 | 0.983 | 1.096 |

Ratios below one favor the candidate. The 2049-token rebuild gain was only
1.7%, while the repeated cache-hit path regressed by 9.6%; both paths
regressed at 1153 tokens. Candidate-versus-legacy outputs had maximum
absolute differences up to 0.133 across these probes, exceeding the existing
0.05 resident-stack/cache parity limit despite cosine similarity above
0.99999. That numerical drift and the hit regression falsified promotion. The
candidate kernel, dispatch switch, and route-specific A/B harness were
discarded; the legacy kernel remains active. Host load varied, so these are
bounded paired observations, not a universal kernel ranking or an image-quality
result. A mixed text/image, invalid-key, prefix-build/hit/rebuild GPU
regression test remains as a guard for the next attention candidate.

## Rejected Q8 input-reuse tile

An opt-in 8-row by 8-Q8-block Metal threadgroup tile staged each input slice
once for four output channels, keeping the original quantized arithmetic and
output ownership. Synthetic parity covered 16- and 17-block K dimensions,
non-unit half scales, inactive output-channel simdgroups, and batch tails.
Two real-prompt two-step off/on pairs in opposite orders produced identical
latent payload hashes; the tiled route took 4.40/4.44 s versus 3.37/3.30 s
for the existing Q8 batch route, although those process-level totals included
pipeline setup. A warmed, alternating-order real-weight 513-token A/B then
confirmed exact full-forward parity but median tiled/default wall ratios of
1.375 on prefix rebuild and 1.371 on hit (`n=2` measured pairs, one warm pair).
The corresponding median one-command-buffer GPU times were 4036/2923 ms on
rebuild and 1999/1448 ms on hit. The candidate therefore regressed both
paths by roughly 37%; shared-memory loads and barriers are the leading
explanation, but their individual costs were not isolated. The prototype and
its A/B switch were discarded.
This rejection is scoped to the tested tile and host, not to every Q8 tiling
strategy or GPU. Reopen only with a distinct mechanism and a paired normal
full-forward falsifier, not an isolated kernel timing.

## Admitted Q8 register-local reuse on M2 Max

The register-reuse kernel computes two output channels per SIMDgroup over
eight adjacent batch rows. It reads each input value once for the two
channels, retaining the existing Q8_0 weight layout, block and lane reduction
order, and independent output ownership. It uses no threadgroup memory or
barriers. Synthetic Metal checks matched the established Q8 batch kernel
exactly across batch, output, and K-block tails, non-unit half scales, and
NaN propagation. The full model-backed Qwen-Image spec suite passed 56
examples with zero failures or pending cases after the automatic policy change.

The precommitted gate required exact output parity plus one warm pair and at
least three measured alternating-order, normal one-command-buffer A/B pairs
at 513 joint tokens; median paired wall ratios below 0.95 on both rebuild
and prefix hit, non-regressing GPU-command ratios, and no order reversal.
A forced-kernel screen against the established Q8 batch route gave median
reuse/baseline wall ratios of 0.896 on rebuild and 0.889 on hit, with GPU
command ratios of 0.895 and 0.886. Rebuild and prefix-hit full-forward
outputs matched exactly in every pair; the gain survived both execution
orders. These are full 32-layer forward passes using the pinned real GGUF
with synthetic input embeddings and latents, not an isolated projection or
phase-only speedup. The automatic policy is narrower than the forced-kernel
screen, so its dispatch was tested directly as well.

The final harness asserted the device name `Apple M2 Max`, compared the
automatic override-unset path against explicit rollback `=0`, and warmed both
routes before three alternating-order measured pairs. The normal 513-token
forward used one command buffer per rebuild and prefix hit. Median paired
auto/baseline wall ratios were 0.897 on rebuild and 0.890 on hit; GPU-command
ratios were 0.895 and 0.887. Every full-forward rebuild and hit output matched
exactly (`max_abs=0`), and neither execution order reversed the gain. The Q8
calls at this shape use 513 rows on rebuild and 256 on the hit target suffix,
both meeting the automatic batch threshold. Reproduce with
`QWEN_IMAGE21_Q8_REGISTER_AB=1 crystal run scripts/qwen_image21_prefix_profile.cr -- MODEL.gguf 3 16 16 0`
with the Metal bridge linked and the pinned GGUF; the harness
also retains `QWEN_IMAGE21_Q8_REGISTER_FORCE_AB=1` for the wider forced-on
experiment.

On the pinned real `red cube`, seed-7, 256x256, 40-step path, an automatic
policy run with the override unset took 48.113 s for denoising. Its latent
payload SHA-256 was identical to the rollback route's
`d835709261d2d36870ebd564cfb55d3d4db8a1173f1f8e8d511684c8eb7fa844`.
Two prior forced-on runs took 48.670 and 49.344 s versus one rollback run at
57.782 s. These sequential process observations support this one prompt and
host, but are not a paired end-to-end latency distribution; they do not
establish image quality or gains on another device, quantization policy, or
resolution. The unchanged latent bytes preserve the previous reference-VAE
decode input, but no new PNG was decoded in this optimization run.

## 768px portrait step-count and DiT timing probe (2026-09-24)

The same 768x768 photorealistic portrait conditioning (seed 7, Qwen model
revision `790c92633540aa0cb11d9abf19eb46d861714758`, conditioning payload
SHA-256 `14f1c790d0edeb86e007ee61a43e8495d3eec02b83a08fd43e9faef34edcb86b`)
was run through the native Metal DiT with 20 and 24 FlowMatch steps, then
decoded by the local CPU/FP32 Qwen-Image 2.1 VAE. The earlier 40-step run is
the reference. All three use the same GGUF (SHA-256
`51998ad7c068ce7d68e233237537900ffe874ab4d5c72e20758f5f18ceb15b8a`),
whose actual tensor types are `BF16:8,F32:65,Q8_0:96,Q6_K:64,Q5_K:32`, not
literal Q4 despite its filename. The VAE safetensors SHA-256 is
`a07a1b7c4ee2966a1b3bdc37de9b4f983d56937e46619f709a80b6e490675417`.

| Steps | Native DiT denoise | CPU/FP32 VAE decode | Output |
| ---: | ---: | ---: | --- |
| 20 | 1,024.582 s | 32.08 s | `/private/tmp/qwen21-step-quality-20260924-r1/20-metal/portrait.png` |
| 24 | 1,361.133 s | 24.22 s | `/private/tmp/qwen21-step-quality-20260924-r1/24-metal/portrait.png` |
| 40 | 2,006.751 s | 53.58 s | `/private/tmp/qwen21-resolution-probe-20260924-r1/768/full40/portrait.png` |

The 20- and 24-step latent bundles passed shape and finite-value checks
(48x48x64 Float32). Their decoded PNGs are 768x768 RGBA. Although the 20- and
24-step results share a rough composition, the eyes and ear lobes visibly
change; the 40-step result changes pose and crop enough to read as a different
portrait. Neither scene similarity nor pixel distance establishes facial
identity or image quality, and the 40-step output is a comparator, not ground
truth. The fixed seed and conditioning preserve the starting input, but each
step count constructs a different sigma grid. This observation alone cannot
separate normal trajectory sensitivity from a scheduler or port defect. The
pinned 20/24/40-step schedule comparison below now excludes a material
schedule-grid mismatch in the corrected source, but it does not validate the
earlier portraits against that source or establish their quality. The 20-step
run overlaps a brief unrelated Python import probe; none of these timings is a
quiet-host, repeated, paired A/B. The 24-step run's 22:41 DiT time is
disproportionately longer than the 20-step run's
17:05; do not infer a constant seconds-per-step rate or a universal quality
ranking. Host snapshots recorded no memory throttling or new swap-outs.

Opt-in per-step logging is now available with `QWEN_IMAGE21_STEP_TIMING=1`;
`QWEN_IMAGE21_TIMING=1` retains aggregate-only behavior. The per-step flag
also enables the existing one-command GPU elapsed-time profiler unless a
profile mode was already selected. A real 256px, two-step red-cube run produced
byte-identical latent payloads with and without per-step logging (both SHA-256
`02beea7d8d6688047f245742625a45179b41b540bb3e1c3d69d418417d9822c7`).
Its first pass built the causal prefix and the second hit it; each used one
command buffer and no intermediate readback. This establishes parity for that
model/input/step count, not every possible input. The focused FlowMatch spec
passed `6 examples, 0 failures`; the real-GGUF, real-conditioning Metal suite
passed `43 examples, 0 failures, 0 pending` with the new timer source. A run
without Metal device access only reported pending Metal cases and is not
counted as a passed model-backed suite.

An eight-step trace on the same 768px portrait reported GPU-command times
of `31.08, 30.61, 33.67, 38.71, 51.41, 64.16, 77.04, 63.42` seconds.
Every step used one command buffer and 198 projection dispatches. The first
step built the prefix; the other seven hit it, with 2304 active target tokens
on each hit. Wall step times tracked GPU-command time closely while rising
from roughly 31 to 77 seconds and then falling. This locates the variance
inside GPU execution, but does not identify thermal throttling, frequency
changes, or competing GPU activity as the cause. The eight-step latent bundle
is under `/private/tmp/qwen21-step-instrumentation-ab-20260924/trace768x8`.

The first DiT optimization candidate is now an opt-in tiled attention kernel
that reuses K/V loads across multiple queries while preserving block-causal
masks and online-softmax behavior. The earlier one-SIMD-group candidate failed
both numerical and prefix-hit latency gates; it is not a fallback. The full
32-layer output-parity and alternating-order, one-command-buffer paired A/B
gate at a real 768px token shape passed in the bounded run below, but noisy
host conditions and the missing multi-prompt decoded-image check still block
default promotion.
Reducing the number of steps is an explicit quality/latency trade, not an
exact-preserving kernel speedup. Do not promote 20 steps as a portrait mode or
default from this single sample. The schedule parity gate below is checked;
facial details across multiple prompts and seeds are not. A PyTorch MPS VAE
decode-only trial is a separate bounded follow-up: compare the same latent
against CPU/FP32 with fallback disabled, explicit MPS synchronization, and
raw/pixel parity.
VAE is called once, while DiT dominates the measured 768px path.

These `/private/tmp` artifacts are ephemeral. The input hashes, output paths,
runner logs, and exact source revision must be refreshed if the files are
removed or the model/runtime changes. The initial sandboxed 20/24 preflights
could not enumerate a Metal device; the successful runs used the same runner
with Metal device access outside that sandbox. This was an environment
permission boundary, not evidence of a model or numeric failure.

## Pinned 768px scheduler and causal-prefix parity gate (2026-09-24)

The portrait's model revision `790c92633540aa0cb11d9abf19eb46d861714758`
resolves to a `scheduler_config.json` with SHA-256
`5895f3a167c14a967fe9ac70c64924ae5acc79799e0679fd12907e594a713cd1`.
The reference runtime is Diffusers commit
`8b3c707ebd3ec4881f4190cf42931da07eaf3b65`, the commit recorded in the
conditioning bundle. `spec/support/qwen_image21_flow_match_reference.py`
requires those pins, checks the installed scheduler and pipeline source hashes,
and emits the checked-in `spec/fixtures/qwen_image21_flow_match_diffusers.json`.
The fixture uses the official Qwen-Image 2.1 pipeline's linear input sigmas and
resolution shift, then the real `FlowMatchEulerDiscreteScheduler` at 2304
target tokens. The Crystal spec compares every Float32 sigma and timestep at
20, 24, and 40 steps, not just the endpoints. It also checks the actual
transformer input against the pipeline's Float32 `timestep / 1000` operation.

The pre-fix exact-array spec failed. An isolated calculation of the old
Float64 formula found 12/20, 13/24, and 21/40 preterminal sigmas different
from the pinned reference, with a maximum absolute difference of `1.19e-7`.
The local schedule used Float64 shift/stretch intermediates where the
reference operates on Float32 arrays. Keeping those elementwise operations
in Float32 makes all three complete sigma and timestep arrays exactly equal
to the fixture. A further falsifier found one Float32-ULP model-input gap at
40 steps, index 26: reading raw sigma gave `0.48297691345214844`, while the
pipeline's `timestep / 1000` gives `0.4829769432544708`. `model_timestep`
now follows that division; the focused spec passed (7 examples, no failures or
pending cases). The model-backed Metal regression suite below passed 44
examples without failures, errors, or pending cases on the same M2 Max.
This is schedule parity, not an explanation for the visible 20/24/40-step
portrait differences. The earlier PNGs were generated before this numeric
correction and have not been regenerated or quality-ranked against it.

The real 768px, seed-7 conditioning bundle has 105 text tokens and 2304 target
tokens. `scripts/qwen_image21_cache_parity.cr` loads the full 32-layer GGUF,
builds a prefix on denoising step 0, advances the target latents by one Euler
step, then compares the step-1 cached hit against the same Metal stack's
uncached full resident-input route at identical latents and timestep. On an
Apple M2 Max, both the full 2409-token output and the target suffix had
`max_abs=0`, `RMS=0`, and cosine `1.0`. The cache hit processed 2304 active
tokens versus 2409 for the uncached forward; each evaluation used one command
buffer, zero intermediate readbacks, and one final readback. The probe was
rebuilt and rerun after both numerical corrections with the same parity result.
This rules out a cache-vs-full-output discrepancy for that one real transition;
it does not prove parity at later steps or other prompts, image quality, or a
latency gain. The subsequent tiled-attention A/B is reported below.

Reproduce with the pinned model config and Diffusers environment described
above, then run the focused spec. The GPU probe needs the local GGUF and
conditioning bundle plus Metal device access:

```bash
python spec/support/qwen_image21_flow_match_reference.py \
  --config /path/to/pinned/scheduler_config.json | \
  diff -u spec/fixtures/qwen_image21_flow_match_diffusers.json -
SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk make build/bridge.o
SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk \
  crystal spec spec/qwen_image21_flow_match_spec.cr \
  --link-flags="$(pwd)/build/bridge.o -framework Metal -framework Foundation -lc++"
SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk \
  crystal build scripts/qwen_image21_cache_parity.cr \
  -o /tmp/qwen_image21_cache_parity \
  --link-flags="$(pwd)/build/bridge.o -framework Metal -framework Foundation -lc++"
/tmp/qwen_image21_cache_parity MODEL.gguf CONDITIONING.json 40
```

## Opt-in tiled-attention candidate (2026-09-25)

`QWEN_IMAGE21_ATTENTION_TILE=1` selects an experimental head-dimension-128
kernel when there are at least eight keys and four queries. The default and
explicit `=0` retain the legacy kernel. Four query SIMDgroups share an
eight-key K/V tile (8 KiB of threadgroup K/V storage), keep the ordered four
partial dot products and online-softmax recurrence, and preserve the
absolute-offset block-causal/image/invalid-key mask. This is cross-query K/V
reuse, not LTP/WBA. The first tile implementation retained two threadgroup
barriers per key; the later SIMD-local recurrence below removes them while
retaining a barrier at each K/V tile boundary. The speed result must come
from measured full forwards, not the barrier count alone.

The direct Metal falsifier used head dimension 128, five local queries at
absolute offset six, mixed image IDs and invalid keys, an 8+3 key tail, and
three inactive SIMDgroups in the final query tile. It covered both one head
with ordinary scores and three heads with much larger dot products.
Candidate and legacy outputs were finite and exactly equal (`max_abs=0`) in
both cases. With the candidate enabled, the full model-backed Metal regression
suite passed **46 examples, 0 failures, errors, or pending cases**. A
separately rebuilt real 768px prefix probe found
`max_abs=0`, RMS `0`, and cosine `1.0` between candidate cached hit and
candidate uncached output on the same step-1 input.

`scripts/qwen_image21_attention_ab.cr` pins the inspected GGUF SHA-256
`51998ad7c068ce7d68e233237537900ffe874ab4d5c72e20758f5f18ceb15b8a`
and seed-7 conditioning payload SHA-256
`14f1c790d0edeb86e007ee61a43e8495d3eec02b83a08fd43e9faef34edcb86b`.
It checks that both full and cache-hit query shapes select the intended
kernel, derives step-1 latents once from the baseline step-0 Euler output,
then holds those latents and timestep fixed across both attention modes. Each
mode executes a 32-layer prefix build, cached hit, and uncached resident-input
forward at the real 105-text + 2304-image = 2409-token layout. Every route
used one Metal command buffer, no intermediate readback, and one final
readback; the hit processed 2304 active tokens and build/uncached 2409.
In one warmup and all six alternating AB/BA measured pairs, candidate versus
legacy full and target outputs were exactly equal (`max_abs=0`, RMS `0`,
cosine `1.0`) on all three routes. Within each mode, hit and uncached outputs
were also exactly equal.

| 32-layer route | Legacy median wall | Tiled median wall | Tiled/legacy wall | Tiled/legacy GPU-command |
| --- | ---: | ---: | ---: | ---: |
| Prefix build | 30.784 s | 24.735 s | 0.804 | 0.803 |
| Prefix hit | 29.174 s | 23.030 s | 0.789 | 0.788 |
| Uncached | 31.706 s | 24.657 s | 0.778 | 0.778 |

All six paired ratios were below one for every route, including both
measurement orders. These are bounded observations on Apple M2 Max for this
one GGUF, conditioning bundle, timestep pair, and token shape; they are not a
40-step-image runtime or image-quality result. The host-load observer
reported `noise_observed=true` throughout much of the series, so do not
attribute the exact percentage to the kernel in isolation or promote it as a
general device default. No unrelated processes were stopped. The route stays
opt-in pending a quiet-host replication and a multi-prompt/seed 40-step
decoded-image quality check; `QWEN_IMAGE21_ATTENTION_TILE=0` is the immediate
rollback. The A/B runner reports performance without a speed hard gate, but
fails closed on pin, route, finite-output, and numerical-parity violations.

### 512px product photo A/B (2026-12-11)

Set `QWEN_IMAGE21_AB_CONDITIONING_SHA` to the inspected conditioning payload
digest to run the same checks on another text-to-image bundle. The default
continues to pin the 768px seed-7 portrait. The 512px seed-1729 photo used
payload SHA-256 `0896478582b588ecfc9cefd171fc0287cc955005db07fbbd3e6bac1282baf12e`,
41 text tokens and 1024 image tokens. Build used step 0, and cache hit and
uncached used the shared baseline-derived step-1 latent. Schedule length was
40. Stage-level BF16 attention rounding was disabled in both modes.

| 32-layer route | Original median wall | Tiled median wall | Tiled/original GPU-command |
| --- | ---: | ---: | ---: |
| Prefix build | 7.393 s | 6.701 s | 0.9059 |
| Prefix hit | 7.887 s | 6.644 s | 0.8421 |
| Uncached | 7.358 s | 6.697 s | 0.9099 |

All three alternating AB/BA pairs favored tiled attention in each route.
Every full and target output was exactly equal (`max_abs=0`, RMS 0,
cosine 1.0), including cache hit versus uncached. The host observer reported
CPU-load noise in several samples. The candidate remains opt-in.

The same 512px bundle completed a full 40-step generation with original
attention and twice with tiled attention. All three final latent payloads
have SHA-256 `03ef1dd856c260ddeb8facb52eecddbb3a60845a3e6b6758ec30822b0488ea69`.
The original route reported 328.62 seconds for denoising. The first tiled
process took about 308 seconds including model load and bundle write. The
instrumented tiled repeat took 278.75 seconds for denoising. Its route
trace records 32 full-shape and 1248 cached-hit dispatches across the 32
layers, all on `qi21_block_causal_attention_tiled`. Use the alternating
pairs to estimate the kernel gain across similar host conditions.

### Exact vector loads for tiled attention (2026-12-12)

Set `QWEN_IMAGE21_ATTENTION_TILE=1` and
`QWEN_IMAGE21_ATTENTION_VECTOR_LOAD=1` on Apple M2 Max to stage K/V tiles
with aligned `float4` loads. The route requires at least 256 query rows and
at most 1536 total rows. The scalar and vector kernels share the mask,
dot-product reductions, value accumulation, and partial-tile handling.
Clear `QWEN_IMAGE21_ATTENTION_VECTOR_LOAD` to restore scalar staging.

Two paired two-step native runs with Q8 register reuse enabled cut denoise
wall time by 3.4–4.3%. The first step populated the text cache and the second
reused it. Step latents matched bitwise in both orders. Four fixed 512px
prompts at 36 steps also produced byte-identical final latents and PNG files
against their pinned original runs.

On the fixed typography prompt, a same-binary 36-step comparison measured
226.10 s with scalar staging and 224.26 s with vector staging in summed
Metal command time. Native denoise wall time was 228.78 s and 237.22 s,
respectively. First-step wall time was 7.91 s and 17.60 s, respectively.
The output matched byte for byte. Full-run wall speedup remains unconfirmed
for this flag, so the route stays opt-in.

The existing register-reuse `4×4` layout stayed faster than `8×2` on the
real-weight block-0 Q projection with 1065 rows. The latter matched all output
bits but took 31.61 ms versus 26.33 ms for `4×4`. Repeat the paired measurements
when the device, Metal compiler, weight package, or sequence shape changes.

### Static Q8 register slots on M2 Max (2026-12-12)

Set `QWEN_IMAGE21_Q8_REGISTER4=1` and `QWEN_IMAGE21_Q8_STATIC_SLOTS=1` to use
four compile-time variants for the live rows in the existing 4×4 register
tile. The route is limited to 4096×4096 Q8_0 projections with at least 256
input rows. The dispatch geometry, GGUF weight bytes, Q8 block order, and
SIMD lane reduction stay the same. Each lane decodes its weights in the
kernel. Clear `QWEN_IMAGE21_Q8_STATIC_SLOTS` to restore the previous route.

This adapts the static slot count from Qwen4 (`65638f07`). On the real
block-0 Q weights with synthetic activations, GPU time for the projection
fell by 20.7–21.7% with exact outputs over 1024, 1144, 1065, 1066, and 1067
rows. The last three cover all partial-tile sizes. Both vectorized loads
with lane reassignment and a separate aligned weight layout preserved the
bits but raised GPU time. The existing packed layout remained the better
input for static slots.

In a 36-step run on the fixed typography prompt, the old and new routes
alternated in four-step groups within the same loaded process. The new
route had lower GPU times in all eight groups. The median reduction was
6.5% after excluding the first group, and the mixed run matched the saved
final latent byte for byte. Two-step edit comparisons with a saved
single-reference sweater input matched both step latents under both
routes and reduced summed GPU time by 6.9%.

The normal native pipeline replayed each of the four pinned 512px prompts
with both routes at 36 Euler steps. Both arms and the saved originals
matched under `cmp` for every PNG and final latent. Paired native denoise
wall time fell in all four cases, with a median reduction of 7.7%. Summed
GPU command time fell by a paired median of 7.8%. Text encoder, VAE
loading, and first-step host latency varied across fresh processes. Keep
the specialization opt-in and re-run the comparisons after checkpoint,
compiler, device, or projection shape changes.

### Eight input rows per Q8 register tile on M2 Max (2026-12-12)

Set `QWEN_IMAGE21_Q8_STATIC_8_ROWS=1` along with
`QWEN_IMAGE21_Q8_REGISTER4=1` and `QWEN_IMAGE21_Q8_STATIC_SLOTS=1`.
The new tile is available for 4096×4096 Q8_0 projections with 1024–1536
input rows on M2 Max. The same four output channels serve eight input
rows per SIMD group, reusing the packed weight loads and scales. Each lane
still decodes Q8_0 inside the kernel. Every output keeps the same Q8
block order, FP32 accumulation, and SIMD reduction. Clear
`QWEN_IMAGE21_Q8_STATIC_8_ROWS` to restore the four-row tile.

On real block-0 Q weights with synthetic activations, the projection
used 23.4–24.4% less GPU time over ten row counts. All bits matched
the four-row tile, including all seven partial-tile sizes and both
limits of the dispatch range. The largest median A/A difference
was under 1% across those shapes.

The fixed typography prompt ran 36 Euler steps in one loaded process
using four-row and eight-row tiles in ABBA and BAAB groups. The selected
kernel trace showed 96 Q8 projections per step under both arms. All six
warm groups improved, with a median 11.1% reduction in GPU command
time and a maximum 1.8% difference in the two A/A groups. The 36
post-Euler hashes and the final F32 latent matched the pinned trajectory.

The four pinned 512×512 native replays each ran 36 Euler steps. Independent
`cmp` checks matched every conditioning payload, final latent, and PNG
against both the previous tuned run and the pinned original. The fresh
processes had a median 6.8% per-prompt reduction in native denoise time
and 4.5% in total wall time compared with the previous tuned run.
The materials prompt measured 180.55 s and 180.79 s for native denoise
across those runs. In its separate same-process trajectory, all six
mixed groups improved, with a median 9.9% reduction in GPU command time
and at most 0.54% A/A difference. Its final latent matched the pinned
output. Conditioning and VAE timings varied, especially for the street
scene. The first replay's verbose route trace was clipped. Its completion
time was recovered from the log timestamp and its output files passed
the same independent comparisons.

In the saved two-step sweater edit, the 2048-row cache build selected
96 four-row projections and the 1024-row cache hit selected 96
eight-row projections. Both step hashes and the final latent matched
the saved edit.

The `denoise-pass6` reports include the real-weight projection screen,
the alternating trajectories, and full stage timings and file hashes.
Keep the route opt-in and recheck after changing the device, Metal
compiler, GGUF checkpoint, scheduler, or sequence geometry.

### SIMD-local recurrence: implemented, opt-in, not speed-promoted

The experiment removes the two *per-key* threadgroup barriers used
to publish and consume each query's softmax probability/correction. Each query
is already owned by one SIMDgroup, so the candidate broadcasts those two
lane-zero scalars within that SIMDgroup. K/V remain shared across query
SIMDgroups: an unconditional barrier is required after every key tile, before
any SIMDgroup overwrites the staged K/V for the next tile. Inactive query
SIMDgroups and partial final tiles must take the same barrier path.

The mask/tail/multi-head direct Metal spec passed (two cases, `max_abs=0`).
The pinned real 768px 32-layer build/hit/uncached warmup and one measured pair
each produced exact candidate-versus-legacy full and target outputs, and exact
hit-versus-uncached outputs within each mode. One paired 256px, seed-7,
40-step denoise produced identical post-Euler SHA-256 hashes at all 40 steps,
identical final latent bytes, and an identical CPU-decoded RGBA PNG. The
model-backed resident Metal suite passed 23/23 cases, the flow-match suite
passed 8/8, and the combined Qwen-Image 2.1 suite passed 62 examples with
zero failures, errors, or pending cases. The one 256px pair measured 83.10 s
legacy versus 77.77 s tiled for denoising, but the host was noisy; this is
not a speedup claim. The 768px one-pair forward ratios were 0.706 build,
0.838 hit, and 0.823 uncached,
also with `noise_observed=true`. These are correctness checks and a pilot,
not a statistically reliable latency result.

The subsequent full-resolution pilot used source revision `05430b52`, the
same pinned 768x768 portrait conditioning (seed 7, payload SHA-256
`14f1c790d0edeb86e007ee61a43e8495d3eec02b83a08fd43e9faef34edcb86b`),
GGUF, 40-step schedule, and guarded generator for sequential legacy (`=0`)
and SIMD-local tiled (`=1`) runs. Both exited successfully with 40 post-Euler
step hashes, one causal-prefix build and 39 hits, one command buffer per
step, 198 projection dispatches per step, and no intermediate readbacks.
The operator reported launch settings `QWEN_IMAGE21_ATTENTION_TILE=0` and `=1`;
the generator does not log selected pipeline names, so route attribution
follows the source policy at head dimension 128 and these logged token shapes,
not a per-step selected-kernel counter.
All 40 `(index, timestep, SHA-256)` records matched exactly. The final F32
latent binaries and JSON manifests were byte-identical (latent SHA-256
`37bc64dc8933dc97c07fdb4c8dd7de3aece7be16fbcd9ee830bc3abe1a523a84`).
Separate decodes through the same local CPU/FP32 Qwen-Image 2.1 VAE yielded
byte-identical 768x768 RGBA PNGs and pixels (PNG SHA-256
`c5682ea31fb5e544ff585d780d25a03cd2afa7cf9306e86cea2c7c49ffbd6a5a`).
The outputs and logs are under `/private/tmp/qwen21-simd-full768.CvZJti`;
these scratch artifacts are ephemeral.

Generator-reported DiT denoising took 1,294.247 s legacy and 997.297 s tiled.
This is one sequential correctness pilot, **not** a 22.9% kernel or
end-to-end speedup certificate: host load varied during the runs and the
post-run quiet-host gate was still false. The safety wrapper's approximate
elapsed display is not the denoising timer. The result establishes exact
conditioning-to-PNG parity for this model, pinned conditioning, seed,
schedule, resolution, and runtime; the Qwen3-VL encoder was not rerun in
either arm. It does not establish parity or quality across prompts/seeds or
justify default selection. Refresh the certificate after kernel/compiler,
model, conditioning, schedule, VAE, device/OS, or runner changes.

For future runs, `QWEN_IMAGE21_ATTENTION_ROUTE_TRACE=1` now records the
selected kernel after the actual Metal attention dispatch call and prints
aggregated `(kernel, head_dim, total_tokens, query_tokens, dispatches)` rows
after generation. It is opt-in and does not change the kernel or command
boundaries. A separately rebuilt, guarded two-step run on the same pinned
768px conditioning emitted 32 legacy dispatches on the 2409-query prefix
build and 32 on the 2304-query cache hit with `ATTENTION_TILE=0`; with
`ATTENTION_TILE=1`, it emitted 32 tiled dispatches on each route. Both runs
used one command buffer per step, matched both post-Euler hashes and final
latent bytes exactly (SHA-256
`d1384af943ceb45547cdd8a5a76e9c347d2ca6e3df3b5b79bedd19a880901988`).
The CPU-only Metal-spec invocation reported 11 examples, zero failures/errors,
and eight expected Metal-dependent pending cases; the direct
model-backed two-step runs both exited successfully with Metal access.
Scratch logs are under `/private/tmp/qwen21-route-trace.72JwfT`. This new
instrumentation cannot retroactively supply selected-kernel records for the
earlier 40-step pair. Enabled tracing adds host-side locking/hash updates per
attention dispatch, so its denoising times are not uninstrumented speed
measurements; the noisy two-step timing is not a speed certificate. For a
future latency gate, bracket trace-off measurements with trace-on route
controls at the same model, shapes, source, and settings.

Admitted behavior remains the legacy default and the experimental opt-in
`QWEN_IMAGE21_ATTENTION_TILE=1` path. A quiet-host alternating AB/BA replication
and more paired 40-step conditioning-to-PNG checks across prompts/seeds are needed
before a stronger performance or image-quality claim. Isolated kernel or
forward latency alone cannot promote the path. Rejected claims include an
exact cross-step activation cache, an LTP/WBA certificate, and a general
device-wide speedup.
`QWEN_IMAGE21_ATTENTION_TILE=0` remains the immediate rollback.

```bash
SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk \
  crystal build scripts/qwen_image21_attention_ab.cr \
  -o /tmp/qwen_image21_attention_ab \
  --link-flags="$(pwd)/build/bridge.o -framework Metal -framework Foundation -lc++"
/tmp/qwen_image21_attention_ab MODEL.gguf CONDITIONING.json --pairs=6
```

## Same-prompt low-step preview probe (2026-09-25)

The local Metal generator with `QWEN_IMAGE21_ATTENTION_TILE=1` and the same
Q4 GGUF produced additional seed-7 portrait latents. The 512px baseline
conditioning payload is SHA-256
`9fca4e6ebc57d573b28612def1482a4931e4108e05ccb345479ed6f900c4bc58`;
its 105 text embedding rows and masks are byte-identical to the 768px
conditioning payload above. The initial noise shape changes with resolution,
and FlowMatch also changes its resolution-dependent shift. Each step count
builds a new sigma grid; these are distinct generated images, not checkpoints
on one 40-step trajectory. All decoded outputs below used the same local
CPU/FP32 Qwen-Image 2.1 VAE.

| Resolution | Steps | One-run DiT time | Decoded PNG |
| ---: | ---: | ---: | --- |
| 768px | 5 | 139.224 s | `/private/tmp/qwen21-preview-20260925-r1/5/portrait.png` |
| 768px | 10 | 408.813 s | `/private/tmp/qwen21-preview-20260925-r1/10/portrait.png` |
| 768px | 16 | 390.859 s | `/private/tmp/qwen21-preview-20260925-r1/16/portrait.png` |
| 768px | 40 | 997.297 s | `/private/tmp/qwen21-simd-full768.CvZJti/tile.png` |
| 512px | 5 | 36.120 s | `/private/tmp/qwen21-preview-512-20260925-r1/5/portrait.png` |
| 512px | 10 | 90.909 s | `/private/tmp/qwen21-preview-512-20260925-r1/10/portrait.png` |
| 512px | 16 | 213.635 s | `/private/tmp/qwen21-preview-512-20260925-r1/16/portrait.png` |

On visual inspection, the 512px 5-step image is recognizable but visibly
soft and changes clothing/face relative to the 10-step output. The 10-step
image already has a coherent face, window scene, and clothing; 16 steps
change details but retain much of its
composition. Both differ materially in person, crop, and clothing from the
768px 40-step output. Thus 512px/10 is a promising *scene preview* for this
one prompt and seed, not a faithful preview of the final portrait identity.
The 768px 10-step run took longer than 16 steps, while the 512px 16-step
per-step average exceeded that of 10 steps. These unpaired, single-run timings
do not establish a stable latency curve or isolate a kernel speedup. They omit
text conditioning and VAE time; scratch PNGs may disappear.
The instrumented 512px/5 run reported one 9.066 s prefix build and four
6.747–6.791 s cache-hit steps, each with one command buffer, 198 projection
dispatches, and no intermediate readbacks. That narrow trace does not explain
the slower per-step averages of the separate 10- and 16-step runs.
An instrumented repeat of 512px/10 took 85.044 s versus the first 90.909 s;
both produced the same F32 latent SHA-256
`96487a1fadad8ee3ab4c2e4b8ca29bddecf50263973ff06d53747992c018fb2e`.
Its cache-hit GPU-command time rose from 7.624 s at step 1 to 9.139 s at
step 9 despite the same 1024 active tokens, 198 projection dispatches, and
one command buffer. Source inspection found no step-count- or timestep-driven
shape/dispatch change on this route. Device throughput drift is a hypothesis,
not an attribution; replaying a fixed latent/timestep through the same
cache-hit forward is the cheapest next discriminator.

The next algorithmic falsifier was an opt-in variable-step Adams-Bashforth-2
solver on the actual FlowMatch sigma grid, with Euler on the first interval.
It still costs one DiT evaluation per step; only maintaining image quality
with fewer steps would accelerate generation. Neither this solver nor
ordinary attention tiling is an LTP/WBA certificate.

### Experimental solver frontier (design-sealed; not quality-promoted)

- **Admitted default:** the official-compatible shifted FlowMatch sigma grid,
  model timestep, and first-order Euler update remain unchanged.
- **Guard-only opt-in:** variable-step AB2 may reuse the previous DiT velocity
  on that same grid, with Euler on the first interval and one model evaluation
  per interval. It must not silently select itself or change the default
  trajectory. Its first intended use is a preview-quality experiment.
- **Rejected claims:** matching Euler latents, preserving portrait identity,
  reducing latency at a fixed evaluation count, or promoting a universal
  preview mode from one prompt/seed.
- **Falsifiers:** nonuniform-step analytic ODE and constant-field unit cases;
  default Euler byte parity; finite latents and valid schedule bounds; pinned
  Metal generation and VAE decode at fewer evaluations across distinct
  scenes/seeds; and paired prompt-to-PNG latency with visual quality review.
  A numerical error improvement alone cannot promote the mode.

The first pinned 512x512, seed-7 Q4 pilot decoded the following images with
the same conditioning bundle for each scene. DiT times are isolated single
runs, not paired end-to-end measurements; the separate Euler-10 portrait run
from the new binary took 166.099 s versus 85.044-90.909 s in earlier runs,
so throughput drift is unresolved.

| Scene | Solver and DiT evaluations | DiT time | Observation against Euler-10 |
| --- | --- | ---: | --- |
| Portrait | Euler-8 | 101.611 s | Coherent face, but different pose/details. |
| Portrait | AB2-8 | 100.907 s | Coherent face, visually closer to Euler-10 than Euler-8 in this sample; latent RMSE 0.1685 versus Euler-8's 0.2005. |
| Portrait | AB2-5 | 58.730 s | Rough scene preview; pose, clothing, and identity still differ materially. Latent RMSE 0.3942 versus Euler-5's 0.4054. |
| Castle | AB2-8 | 85.216 s | Castle/forest/bridge composition visually close to Euler-10. |
| City | AB2-8 | 82.118 s | Train/station composition close; sign lettering differs and is not reliable. |

The default Euler-10 latent SHA-256 from the new binary exactly matched the
pre-change binary (`96487a1fadad8ee3ab4c2e4b8ca29bddecf50263973ff06d53747992c018fb2e`).
AB2-8 and Euler-8 had similar measured DiT time on the portrait: AB2 does
not accelerate a fixed evaluation count. Reducing 10 to 8 evaluations saves
two DiT calls by construction, but no general quality or wall-time claim is
admitted from these single-seed samples.

A subsequent paired two-seed portrait probe (2026-09-26) used the same pinned
Q4 GGUF, 512x512 official CPU/BF16 conditioning, Metal DiT, and CPU/FP32 VAE
for Euler-10, AB2-8, and Euler-8. Each seed's three arms consumed the same
conditioning bundle; seed 7 payload SHA-256 was
`9fca4e6ebc57d573b28612def1482a4931e4108e05ccb345479ed6f900c4bc58`
and seed 11 was
`8f78b243a902b5565175ef0b5313aadf9e6b2a9681188c2fa92badb61c259a2a`.
These are single-run times, not a latency distribution:

| Seed | Euler-10 DiT / bundle-to-PNG | AB2-8 DiT / bundle-to-PNG | Euler-8 DiT / bundle-to-PNG |
| ---: | ---: | ---: | ---: |
| 7 | 68.890 / 84.84 s | 55.020 / 67.85 s | 55.111 / 67.29 s |
| 11 | 70.949 / 84.99 s | 55.525 / 68.37 s | 55.292 / 67.59 s |

The seed-11 conditioner was timed separately at 22.69 s and shared by the
three arms; seed 7 reused an existing bundle. Thus the table does not claim
independently measured package-level prompt-to-PNG throughput. AB2-8 saved
two DiT evaluations and about 20-22% of denoising time against Euler-10 in
these two runs, but was within 0.23 s of Euler-8 at the same call count.
All six decoded PNGs are coherent portraits; expressions and facial details
differ, and neither seed gives AB2 a clear visual win over Euler-8. The two
sigma grids are different trajectories, so this is scene preview evidence,
not portrait-identity preservation. Artifacts are under
`/private/tmp/qwen21-ab-paired-20260926-r1/` and
`/private/tmp/qwen21-ab-seed11-20260926-r1/`; they may disappear. The
3-step lower bound, blind quality review, broader prompts/seeds, and paired
full-package end-to-end timing remain open before any preview-mode promotion.

The shelved CogniFusion experiment's adjacent-layer coherence loss and
adjacent-step consistency loss are **training** regularizers, not inference
updates for frozen GGUF weights. Its historical logs show backward NaN and
overflow-skipped updates, but do not establish that either regularizer caused
the instability. A 3-5-evaluation student would require a separate trainable
distillation path with explicit finite-gradient guards and a distillation-only
control; the present AB2 pilot does not test that hypothesis.

### Coarse-step student frontier (gradient feasibility only)

- **Admitted experiment:** load the official Qwen-Image 2.1 DiT from the pinned
  `790c92633540aa0cb11d9abf19eb46d861714758` transformer snapshot outside
  the repository. Freeze the base transformer and attach a small, explicitly
  enumerated LoRA adapter. Reuse a pinned, checksummed text-conditioning bundle
  and the model's own latent geometry; do not reload or train Qwen3-VL or VAE.
  The first real-weight probe uses two frozen teacher forwards and one LoRA
  student forward/backward at batch one and 256x256 resolution, with **zero
  optimizer steps** and no weight artifact.
  Source preflight on 2026-09-25 matched both shard SHA-256 values in the
  snapshot metadata (`9e6bc2d641e67bf277895ea8777141044a38f3edb7101bc469b2961dd7c36b4b`,
  `3aaf234dcbe128530479735854a346b5e3e66283b7c11db56f836bbd1c13ebaa`);
  all 297 indexed tensors were present and BF16. Recheck after replacing the
  local snapshot.
- **Gradient gate:** fail closed unless the loss, outputs, and every trainable
  gradient are finite; at least one LoRA gradient must be nonzero; no base
  parameter may receive a gradient. Record model revision, source and bundle
  hashes, device/dtype, shapes, preflight memory budget, observed post-backward
  device allocation, and the exact loss tested. A
  tiny randomly initialized model test checks wiring, not real-weight
  feasibility or image quality.
- **Pinned numerical semantics:** the 4-step FlowMatch fixture supplies nested
  nodes for the two-substep teacher and one coarse student step. The official
  BF16 pipeline casts the raw scheduler timestep to the latent dtype *before*
  dividing by 1000; reversing that order changes the second teacher time
  embedding (`0.7421875` versus `0.74609375` at raw `744.611389...`). The
  probe and its regression test preserve the pipeline order. Endpoint loss is
  computed in FP32 for the gradient check, not presented as byte-for-byte
  pipeline output. LoRA initialization uses a fixed, reported seed `20260925`
  while restoring the caller's RNG state; the seed does not make MPS execution
  globally deterministic.
- **Current observation (2026-09-25):** eleven focused wiring/guard tests
  passed, including an actual Diffusers adapter-injection path with a tiny
  model. The first MPS attempt stopped at the host-memory preflight (65%
  pressure-free memory). After host memory was freed, a full attempt completed
  the frozen teacher forwards but stopped before LoRA injection: the shared
  Python environment exposed PEFT 0.15.1, below the pinned Diffusers adapter
  API's 0.17.0 minimum. An isolated, SHA-256-verified PEFT 0.21.0 wheel overlay
  then allowed the same pinned real-weight probe to complete on MPS with BF16
  base weights and FP32 LoRA weights. With fixed adapter seed `20260925`, two
  consecutive full MPS probes returned the same endpoint MSE
  (`0.02703850343823433`) and finite, nonzero LoRA gradient norm
  (`0.0012787174136338632`). Both selected LoRA parameters had finite
  gradient tensors, and no frozen base parameter received one. Post-backward
  MPS allocation was 14.25 GB (current) and 15.11 GB (driver); these are
  observations after the probe, **not measured peak memory**.
  No optimizer step or weight write occurred. This establishes one real-weight
  gradient-plumbing/stability point, not multi-step training stability or image
  quality. Reproduction requires compatible PEFT on `PYTHONPATH` (or in the
  environment) and the guarded command `python
  scripts/qwen_image21_lora_grad_probe.py --model-dir
  <pinned-transformer-dir> --conditioning <pinned-conditioning-manifest>
  --device mps --dtype bfloat16 --mps-memory-fraction 0.70`; the input paths
  may move, but their pinned contents must not change.
- **Native cogni-ml training boundary:** the generic F32 autograd/Adam stack is
  not yet wired to the Qwen-Image quantized/Metal forward path. Its generic
  matmul backward copies to CPU, the Qwen-Image kernels are forward-only, and
  the current transformer API does not expose an intermediate activation and
  modulation/layout bundle for a trainable suffix. Because the adapter is in
  block 31, blocks 0–30 can mathematically remain detached; the smallest
  hybrid candidate is a native frozen prefix plus a PyTorch-autograd final
  block/output head. This requires an explicit activation boundary, matching
  weight/numerical semantics, and gradient/update parity before replacing the
  working full-PyTorch probe. Porting the last-block VJP to Metal is a later,
  separately measured step, not a prerequisite for the first distillation
  control.
- **Next admitted comparison, only after that gate:** train a distillation-only
  control against a frozen teacher's integrated endpoint over a *coarse sigma
  interval*. Compare the student update with the teacher endpoint on the exact
  shifted FlowMatch grid; an instantaneous velocity at a different sigma is
  not an endpoint target. Add horizontal adjacent-step or vertical
  adjacent-layer losses one at a time only after a stable baseline, each with
  independent gradient and held-out image checks.
- **Rejected promotion:** an untested 3-5-step quality claim, conversion of the
  training loss into a frozen-GGUF inference heuristic, or calling a lower
  training loss an image-quality improvement. Any learned adapter remains
  experimental and opt-in; the current Euler/AB2 inference paths are unchanged.
- **Falsifiers and rollback:** reject the route on nonfinite/zero LoRA gradients,
  base-gradient leakage, unsupported training operators, memory pressure beyond
  the host guard, or a worse held-out quality/latency tradeoff than equal-cost
  controls. Stop before an optimizer step if the gradient gate fails. Reverting
  the opt-in training script leaves inference and model files untouched.

### Distillation-only optimizer control (bounded real-weight slice)

- **Admitted surface:** on the same pinned 256x256 bundle and official BF16 DiT,
  calculate the frozen two-substep teacher endpoint once. Optimize only the
  rank-4 FP32 LoRA on the last block's attention Q projection so one coarse
  student update approaches that fixed endpoint. Bound the first control to
  1-8 optimizer steps with explicit learning rate and gradient clipping. Log
  pre-clipping gradient norm, post-step loss, adapter finiteness, and memory.
- **Stop rule:** no optimizer step when loss or a selected gradient is missing,
  zero in aggregate, or nonfinite; when a base parameter has a gradient; or
  when the host/GPU memory preflight fails. After a step, roll back the current
  adapter update if its weights or freshly evaluated endpoint loss are
  nonfinite. The adapter, not the base transformer, is the optimizer's
  parameter set; an independent trainer check requires the exact final-block
  LoRA A/B names and every other parameter frozen before constructing AdamW.
  Keep the existing inference path untouched.
- **Falsifiers:** tiny-model tests must show a fixed teacher target, parameter
  isolation, a loss-reducing control case, and a deliberately broken gradient
  that prevents the step. The real-weight run must show finite per-step state;
  improvement on this one pinned sample is a training-plumbing signal only.
- **Observed control (2026-09-25):** the new
  `scripts/qwen_image21_lora_distill_control.py` passed 10 focused tests (21
  together with the existing gradient-probe tests). On the pinned `red cube`
  256x256 bundle, two independent MPS BF16 runs with the same LoRA seed,
  AdamW learning rate `0.001`, zero weight decay, and two optimizer steps
  returned identical FP32 `no_grad` evaluation losses:
  `0.027024995535612106` before training and `0.026850158348679543` after
  step two (final minus initial `-0.00017483718693256378`, about `-0.65%`).
  Both updates had finite adapter weights and nonzero finite gradients; no
  frozen base parameter received a gradient. Post-step MPS allocation was
  about 14.25 GB current and 15.11 GB driver, not a measured peak. The
  gradient-enabled loss immediately before a step is **not** interchangeable
  with the `no_grad` evaluation loss at the same weights on this MPS run:
  after step one they differed by about `1.3e-5`. The shared `no_grad`
  evaluator supplies the comparable initial/final observation. The control
  wrote no adapter checkpoint, changed no native/GGUF inference code, and
  demonstrates only local endpoint-loss reduction on one prompt and one
  coarse sigma interval. The evidence decays if the pinned model, bundle,
  schedule, runtime kernels, or evaluation context changes. Reproduce the
  bounded run with a compatible PEFT overlay using
  `python scripts/qwen_image21_lora_distill_control.py --model-dir
  <pinned-transformer-dir> --conditioning <pinned-conditioning-manifest>
  --device mps --dtype bfloat16 --mps-memory-fraction 0.70 --steps 2
  --learning-rate 0.001 --grad-clip-norm 1.0`.
- **Rejected/guard-only:** no claim about 3-5-step image quality, other prompts,
  stability over a long run, native Metal backward, or trained-adapter parity
  with quantized GGUF inference. No adapter checkpoint or runtime integration
  is admitted in this first optimizer slice; those require a separate format,
  source-revision, and parity gate after training is stable. The local artifact
  inventory on 2026-09-25 had no distinct-prompt 256x256 conditioning bundle;
  the available 256x256 copies are all the red-cube prompt. Re-inventory or
  create a separately pinned bundle before any held-out-prompt claim. Existing
  512x512 prompts cannot be substituted directly: this pilot's pinned 4-step
  FlowMatch fixture is for image sequence length 256, not 1024.

### Held-out prompt and adapter-export frontier (bounded control)

- **Admitted held-out evaluation:** prepare a separate official CPU/BF16
  256x256 conditioning bundle for the previously used elven-castle prompt,
  keeping source revision `790c92633540aa0cb11d9abf19eb46d861714758`
  and CPU noise seed 7. Check its manifest and payload hash, prompt identity,
  256-token image geometry, and source revision before the run. The frozen
  two-substep teacher target is computed independently for that bundle. Report
  both training-prompt and held-out endpoint MSE before/after the same two
  optimizer steps, with each pair evaluated under the same `no_grad` context.
  The held-out target and activations must never enter backward or AdamW.
- **Stop/falsify:** reject the held-out claim if the bundle duplicates the
  training prompt or payload, source/geometry/schedule differ, the held-out
  pass changes adapter weights or gradients, or either evaluation is nonfinite.
  A rising held-out loss is a negative generalization signal for this one
  sample, not a reason to relabel it as an image-quality gain. One prompt and
  one coarse interval cannot establish a useful 3-5-step student.
- **Adapter-export gate:** a small opt-in checkpoint may be emitted only with
  exact LoRA tensor names, rank, scale, source/bundle/schedule hashes and
  integrity metadata. Reloaded reference-Diffusers inference must reproduce
  the trained endpoint on both prompts before claiming reference portability.
  Native quantized-GGUF use needs a separate tensor-orientation/scaling contract
  and paired numerical checks; export alone does not establish native parity.
  Rollback is to omit the opt-in checkpoint and continue using unchanged
  Euler/AB2 inference. No source model, GGUF, or existing conditioning bundle
  is modified by this slice.
- **Observed on 2026-09-26:** the separate 256x256 elven-castle bundle has
  manifest SHA256 `17a57ee3b07a64c0bf0f9a559ea1e721d75e4ebea95f3930abe21314fea1c01f`
  and payload SHA256 `921cdc9a14685877887733ab0f032cc8cfb2b258d421edfdb38e00e8497f4ea6`.
  With the same frozen BF16 teacher, two AdamW steps, and shared no-grad
  evaluator, the red-cube training endpoint MSE was `0.0270249955` before and
  `0.0268501583` after; the castle held-out endpoint MSE was `0.0439844504`
  before and `0.0439081527` after. The opt-in rank-4 FP32 checkpoint was
  emitted with manifest SHA256 `266572b3d0f21b70b83c57e1ee80a8b9d5cb3d30fa62ce722e8ed9f2c0bce7f3`
  and payload SHA256 `e124404bce8842d056242f216ff89a83db8fd4b63193affea19a6d12c6101f41`.
  These small endpoint-loss reductions are a one-sample control observation,
  not a decoded-image quality result or a 3-5-step inference claim.
- **Reference reload check:** `scripts/qwen_image21_lora_adapter_replay.py` checks
  the official snapshot and runtime, captures both frozen teacher endpoints
  before LoRA injection, and measures the seeded initial adapter and reloaded
  saved adapter on two sequential fresh BF16/MPS models. The 2026-09-26 run
  with an explicit checkpoint-manifest SHA256 pin reproduced all four endpoint
  MSE values above with observed numeric delta `0.0` for each. The declared
  comparison envelope is `1e-6` absolute or `1e-4` relative, whichever is
  larger; the combined held-out allowance was `8.7893e-6`, below the recorded
  held-out improvement `7.6298e-5`. This is same-snapshot reference replay,
  not a general bitwise guarantee, decoded-image validation, or parity with the
  quantized native GGUF path. The low-level adapter injection requires a base
  created by the verified snapshot loader; callers must not modify its weights
  between verification and injection.

### Decoded-image control for the two-step LoRA checkpoint

- **Method and scope (2026-09-26):**
  `scripts/qwen_image21_lora_visual_compare.py` ran the pinned BF16/MPS
  reference transformer on the saved red-cube and held-out elven-castle
  256x256 conditioning bundles (seed 7). For each prompt it compared (1) four
  frozen-base Euler evaluations, (2) three evaluations with the seeded zero-B
  rank-4 adapter on only the first coarse `sigma[0] -> sigma[2]` interval and
  the base model on the last two intervals, and (3) the same hybrid route with
  the saved two-optimizer-step adapter. The adapter was disabled for both tail
  evaluations. All arms shared the same bundle, initial noise, schedule,
  explicit FP32 Euler recurrence, and one pinned CPU/FP32 VAE decode path.
  This is a matched custom evaluator, not bitwise parity with the standard
  Diffusers pipeline or native GGUF inference. The seeded first-interval
  enabled/disabled velocity and endpoint differences were exactly zero for
  both prompts.
- **Observed distances from the four-step base:** final-latent RMSE changed
  from `0.320405` (seeded hybrid) to `0.319890` (trained hybrid) for red cube,
  and from `0.325135` to `0.324810` for castle. RGBA MAE on the raw 0-255
  channel scale changed from `18.1143` to `18.1667` for red cube (worse), and
  from `9.0860` to `9.0849` for castle (effectively unchanged). Trained versus
  seeded hybrid RGBA MAE was `0.2503` and `0.3080`, respectively. These are
  descriptive distances, not perceptual quality scores.
- **Visual verdict:** the four-step red-cube image has distinct cube forms,
  while both three-step variants are mostly a diffuse red blob. The four-step
  castle has a discernible castle-like central structure; both three-step
  variants are darker, repetitive vertical forms with little recognizable
  castle structure. The trained and seeded variants look nearly identical at
  this resolution. Thus the small teacher-endpoint MSE reduction did **not**
  yield a useful three-step preview in these examples. The relevant next
  research move is a materially stronger distillation objective, broader
  adapter capacity/placement, or a separate short-step model—not presenting
  this checkpoint as a quality-preserving speedup.
- **Evidence and decay:** six decoded PNGs plus a content-hashed manifest were
  written outside the repository to
  `/private/tmp/qwen21-lora-visual-compare-20260926`; manifest SHA256
  `b012d2ac3d34277fdf70908862526072f63a390b90e4d5f5a41ff18aee2e0bd5`.
  The manifest records every input/source/image hash and the exact route.
  The focused LoRA Python suite passed 64 tests. This one-seed, two-prompt
  observation does not establish a general quality ranking or measured
  latency gain; refresh it after model, conditioning, checkpoint, schedule,
  decoder, or evaluator changes.

### Where the 40-step latents diverge: selective Q8 gate/up probe (2026-09-27)

- **Question and intervention:** the earlier fixed-input block-30 replay identified
  fused image-MLP gate/up weights as the largest tested local projection-family
  difference. A scratch repacker replaced exactly the 32
  `transformer_blocks.<0..31>.img_mlp.gate_up.weight` payloads in the native Q4
  GGUF (Q5_K for this family) with Q8_0 payloads from a separate community
  donor. Root independently checked all 32 target raw payloads against the
  donor and all 233 non-target raw payloads against the base; tensor order and
  shapes stayed fixed. A later re-read of the pinned GGUF files corrected the
  artifact attribution: base and hybrid metadata are byte-identical, both with
  `general.file_type=15`. The `15 -> 7` exception belongs to the donor
  compatibility check; the donor itself has type 7. The hybrid is therefore a
  tensor-payload-only intervention relative to the base (its tensor directory
  and offsets necessarily change). The earlier scratch policy/report text that
  describes `15 -> 7` as a hybrid metadata change is incorrect.
  Base Q4 SHA256: `51998ad7c068ce7d68e233237537900ffe874ab4d5c72e20758f5f18ceb15b8a`;
  Q8 donor SHA256: `c3ef62b2b7b53bf92418cbd77fbc24b43a26c8305a1f001c4a9a9a99b1373c03`;
  hybrid SHA256: `d9f6449ac9d75fa8cd1fdabfe89ec660fa5290b82640388a32cd05cd8a4914ff`.
  The correction used the pinned `repack.py` GGUF parser on all three files:
  the raw base/hybrid metadata blocks compared equal and their file types
  were 15/15, versus donor type 7. A streaming hybrid/donor comparison found
  byte equality for all 201 same-type tensor payloads (5,405,458,432 bytes);
  only 64 tensor types differ, exactly the 32 `attn.to_v.weight` and 32
  `img_mlp.out.weight` matrices. The current Qwen-Image loader records
  `general.file_type` but the DiT forward source does not consume that getter.
  This is an artifact comparison, not proof that the two changed projection
  families are individually responsible for any image defect.
  A subsequent full streaming check encoded all 64 official BF16
  `gate_layer`/`proj` source tensors into Q8_0 and matched every corresponding
  donor gate/up half byte-for-byte: 3,422,552,064 Q8 bytes, zero mismatches.
  Both source safetensors shard SHA256 values matched their cached 64-hex ETags
  at revision `790c92633540aa0cb11d9abf19eb46d861714758`; the donor's
  full-file SHA256 matched the pin above. A one-bit in-memory mutation was
  detected. This establishes the targeted donor payloads as an exact local
  Q8_0 encoding of the pinned official BF16 tensors, not the provenance of
  the donor's non-target payloads or of the Q4 base. No GGUF or generated
  image is committed to the repository.
  A separate bounded Q4-base falsifier compared 32 selected rows from each
  of the 64 official BF16 gate/proj tensors after the installed ggml
  no-imatrix `quantize_row_q5_K_ref` recipe against the fused Q5_K payloads
  in the Q4 base. Of 5,767,168 sampled bytes, 400 differed and only 26/64
  slices were byte-exact. The first mismatch was a one-byte block-scale
  difference in layer-0 `proj`. This rejects *that exact quantizer recipe*
  for the base; it does not establish a different checkpoint because the
  original converter version, importance matrix, and policy are unpinned.
  The full Q5 scan was deliberately not run after the sample falsifier.
- **Matched 40-step controls:** official BF16/MPS, native Q4, and native
  Q4-plus-Q8-gate/up used the same official Qwen3-VL
  conditioning payload SHA256
  `007ad14a01440a9f786ae874e78cb4aef3a3729d2768fec1a503363bf66114ab`,
  prompt, seed 7, 512x512 image, 1024x64 latent layout, 40-step Euler
  schedule, and BF16-effective timestep/state semantics. Independent read of
  all 120 finite snapshots confirmed 65,536 BF16-exact stored values per
  snapshot and the final bundle matching `step-039.bin` in each run. Global
  post-Euler latent relative L2 to the official state (Float64 recomputation,
  denominator = official L2):

  | Completed step | Native Q4 | Hybrid Q8 gate/up |
  | ---: | ---: | ---: |
  | 1 | 0.156901% | 0.129089% |
  | 10 | 2.357001% | 0.666186% |
  | 20 | 9.177365% | 3.744071% |
  | 30 | 17.335191% | 8.525851% |
  | 40 | 21.277440% | 11.341314% |

  Hybrid Q8 was closer in all 40/40 matched steps, but both error curves
  increased at every step. This is accumulated **whole-latent** distance, not
  a perceptual score or a unique bad-step detector. The hybrid still has an
  11.34% final residual. The earlier approximate face-token ROI did not show
  excess Q4 error relative to the rest of the image; it cannot localize eye
  defects within a decoded face.
- **Same-state DiT discriminator:** separate guarded native forwards fed both
  GGUF artifacts the *same official BF16 latent state*, conditioning, and
  effective time at model-call indices 0, 20, and 39. Native velocity
  relative L2 to the official teacher output was respectively 2.725202%,
  1.363841%, and 4.669017% for Q4; with Q8 gate/up it was 1.760615%,
  0.982294%, and 2.266090%. Direct Q8-minus-Q4 relative L2 at those
  identical inputs, normalized to Q4 output, was 2.001418%, 0.955071%, and
  4.251594%. The output differences are therefore present **inside DiT
  before Euler accumulation or VAE**. This isolates a local effect of the
  pinned GGUF variant at those states; it does not quantify the separate
  feedback/transport contribution along the other 37 steps. The targeted
  Q8 donor payloads are now source-matched, but this alone does not prove
  that the Q4 base gate/up payloads came from the same official revision or
  isolate quantization from every native-versus-official arithmetic difference.
- **Decoded-image check:** all three final latents were independently decoded
  through the same pinned CPU/FP32 VAE. On raw RGB 0-255 pixels, official-vs-Q4
  MAE was 9.78498 globally and 15.98519 in the fixed face crop
  `x=320..379, y=150..218`; official-vs-hybrid-Q8 MAE was 5.68384 globally
  and 8.87697 in that crop. The hybrid is visually closer for this one prompt
  and seed, including the face, but pixel MAE does not prove perceptual
  superiority or text/eye fidelity in general. The first image-comparator
  manifest accidentally pointed at an F32-state Q4 run; re-decoding the
  matched BF16-state Q4 manifest reproduced the prior PNG byte-for-byte, and
  the corrected comparator now fails closed on all three control identities.
- **Performance and decision:** the hybrid file is 7,167,086,816 bytes versus
  5,959,127,264 bytes for Q4. The single native runs logged approximately
  1,235 s hybrid versus 647 s Q4 denoising; this is a warning, not a
  quiet-host throughput estimate. Do not promote Q8 gate/up as the default
  yet. These controls reject a **VAE-only** explanation for the observed
  drift but do not establish a VAE off-manifold failure: the VAE may simply
  decode different, imperfect latents. Stronger next discriminators are a
  Q4-base target-payload provenance check and an exact-revision,
  multi-prompt/seed precision sweep with matched same-state forwards and
  decoded-face/text evaluation, followed by a throughput gate.
- **Evidence and decay:** trajectory files are under
  `/private/tmp/qwen21-q8-gateup-40-20260927`, official and Q4 BF16-state
  controls under `/private/tmp/qwen21-official-trajectory-20260927` and
  `/private/tmp/qwen21-bf16-state-20260927.b6UNJF`, and teacher-forced raw
  outputs/report under `/private/tmp/qwen21-q8-teacher-forced-20260927`.
  Teacher-forced report SHA256:
  `7cf6b34b359bb5d61a6358caf45e7796c7d643c2b987dbd4469c91bea1d08d81`.
  The complete donor gate/up byte comparison is under
  `/private/tmp/qwen21-exact-gateup-provenance-20260927` in
  `full_compare_report.json`; its `full_compare.py` SHA256 is
  `11480d0b751259331e22f37a0ffb4b3f5680c06e3d29c11cb2fffd07deabaee5`.
  The bounded Q5 falsifier and its sample report are in that same scratch
  directory as `q5_base_compare.py` (SHA256
  `b6ece86e4245e687cb40bfcd7663b33b98a5ec480cdbe426e320c59cb346c764`)
  and `q5_base_compare_report.json` (SHA256
  `21341623178880d12c31f83df9c23dd4e4d1db6c30a38067208cf5f9b98ffb6d`).
  Its exit 2 deliberately stops at the non-exact sample; it is not an
  infrastructure or model-inference failure.
  The scratch comparators and tests are under
  `/private/tmp/qwen21-q8-trajectory-compare-20260928` and
  `/private/tmp/qwen21-q8-image-compare-20260927`. The controls expire on a
  changed model/donor, conditioning, schedule, state arithmetic, Metal route,
  VAE, decoder, or comparator; ephemeral `/private/tmp` evidence must be
  regenerated if removed.

### Crossed-state DiT probe: local output error versus trajectory feedback (2026-09-27)

The Q8-gate/up trajectory already differs from the official trajectory at
the first DiT call. A new probe separated the *velocity* gap at calls 0, 20,
and 39 without reconstructing unavailable official velocities at other calls.
For Q8 DiT velocity `N`, official BF16 velocity `T`, official pre-Euler state
`x_ref`, and the hybrid's own pre-Euler state `x_q8`, the exact vector identity
is `N(x_q8)-T(x_ref) = [N(x_q8)-N(x_ref)] + [N(x_ref)-T(x_ref)]`. The first
bracket is the same-Q8-model state-transport term; the second is its
same-official-state local discrepancy. At call 0 both states are the same.
All values below are raw-velocity L2 norms across 65,536 elements, **not**
additive causal shares or image-quality scores:

| DiT call | Input-state gap | Q8 local velocity gap | Q8 state transport | Total velocity gap |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 7.334246 | 0 | 7.334246 |
| 20 | 7.151546 | 3.494177 | 38.585152 | 38.755341 |
| 39 | 30.866094 | 6.482357 | 51.478731 | 51.728717 |

At calls 20 and 39, the two velocity components are nearly orthogonal
(cosines 0.0035 and -0.0243), so the total norm is close to the larger
transport norm in this sample; no scalar percentage attribution is implied.
Relative to official teacher-velocity norm, the Q8 local discrepancy is
0.9823% and 2.2661%, versus 10.8472% and 17.9958% for the state-transport
term. The local discrepancy is not a pure quantization term: even its exact
subdivision into Q8-minus-Q4 at `x_ref` and Q4-minus-official at `x_ref`
does not separate Q4 weights from native/official arithmetic. The larger
late transport term shows that by those calls the already-shifted latent is
a major driver of the instantaneous DiT output difference. It does not
identify which earlier call originated that state shift.

Controls: the Qwen3-VL conditioning payload, seed, Euler schedule, effective
BF16 timestep, source revision, and hybrid GGUF are pinned to the preceding
section. Exact official raw BF16 velocities exist at calls 0, 20, and 39.
Six existing same-official-state native outputs were reused; only two new
Q8 forwards were run at its own pre-Euler states (`step-019` and `step-038`).
The first sandbox attempt could not create a Metal device and produced no
velocity files. One retry under `scripts/run_safe.sh` (600 s, 16 GiB RSS,
35% free-memory floor) completed. All six BF16 Euler poststate canaries
(official and Q8 at each selected call) reconstructed the saved states
byte-for-byte, and both forms of the vector decomposition had zero residual
at all selected calls. Root independently rechecked output SHA256 values,
raw-vector norms, prestate gaps, and the vector identity with Float64 NumPy.
Six CPU unit tests and the full SHA-gated preflight passed. The new Q8
velocity SHA256 values are
`8e780decf780404fc75625f2a431b88230297b66a792a6b40eda15db321dab6f`
(call 20) and
`2f2994055c4e2229e8a127892f7d011889e54361f38b7306754db8a312cafaf5`
(call 39); the analysis-report SHA256 is
`4975403f20b9283f3b3f249d458e5a5817db2f571926e38dc9ac732b3b5be88d`.
Scratch inputs, guards, outputs, and report are under
`/private/tmp/qwen21-crossed-state-20260927`.

The 40 saved post-Euler snapshots still show monotonic whole-latent error
growth rather than one bad step; the final Q8 gap is 11.341314% relative
L2. The approximate face-token ROI is less divergent (7.6959%) than the
whole latent, which neither rules out perceptually sensitive eye errors nor
establishes that the VAE is outside its training distribution. The strongest
next discriminator is a controlled earlier-call/layer precision sweep with
matched trajectories and eye/text-specific evaluation; VAE out-of-support
needs a separately calibrated reference distribution. These measurements
expire if the weights, conditioning, schedule, BF16 arithmetic, native
runtime, decoder, or scratch evidence change.

### Call-0 DiT hidden-state drift with Q8 gate/up (2026-09-27)

An observational 32-block capture tested where the targeted Q8 gate/up
replacement changes the *first* DiT forward. It reused the pinned official
BF16/MPS block outputs and the prior Q4 Metal capture at the same official
Qwen3-VL conditioning (`007ad14a...66114ab`), initial latent
(`d0315806...8358932c`), and official-MPS BF16 Fourier time features
(`661d6707...0cb85`, widened to Float32). The Q8 model was the previously
verified hybrid (`d9f6449a...d8a4914ff`); only its 32 image-MLP gate/up
tensor payloads differ from Q4. Its metadata, including `general.file_type`,
is byte-identical to Q4 as corrected above. This is an **injected-time call-0
diagnostic**,
not the ordinary native-time-feature Q8 path or a warmed prefix-cache hit.
The scratch Metal change only copied the joint hidden buffer immediately
before block 0 into a separate buffer on the same command buffer; all 32
post-block copies were read only after the complete forward. Its pre-block-0
joint state was reconstructed independently from the prior Q4 text and image
projection captures and matched the new Q8 capture byte-for-byte (SHA-256
`459974c11a29688749f9a2e3c6624c9042ef6e40cf53d6d912ff5aa31cfcf007`).
Against official pre-block projections, that common input already differs by
0.183084% relative L2 on text rows and 0.165677% on image rows. Therefore
gate/up precision cannot be the source of the *earliest* pre-block difference.

The table reports image-token hidden-state relative L2 to the official
post-block state, with each row normalized by that block's official norm.
Root independently recalculated all 32 rows from the raw Float32 captures,
including finiteness and the Q4 control values. Q8 was lower at all 32
post-block checkpoints, but the residual still grows through the network:

| Post-block | Q4 with official time features | Q8 gate/up with official time features |
| ---: | ---: | ---: |
| 0 | 0.440317% | 0.424135% |
| 8 | 1.645803% | 1.325617% |
| 13 | 4.589565% | 3.868095% |
| 30 | 13.120123% | 9.838294% |
| 31 | 3.740302% | 2.785633% |

This is deliberately an **image-token** metric: over the combined text-plus-
image stream, Q8 is slightly farther from official at blocks 0 and 5-9.
Therefore the table does not establish a universal hidden-state improvement.
The apparent percentage recovery at block 31 is again a denominator effect:
Q8's image-token absolute RMSE rises from 0.557961 after block 30 to
0.629670 after block 31. The largest Q8 adjacent error-vector change is
29->30 (RMSE 0.385908), but this cumulative map does not isolate that block's
own error from incoming state drift. The Q8 versus Q4 post-block-0 outputs
already differ by 0.064884% of the official block-0 norm on exactly the
same native pre-block input. At the final call-0 velocity, relative L2 to
the official raw BF16 teacher is 2.720172% for the Q4 injected-time control
and 1.764384% for the Q8 injected-time capture. The Q8 output SHA-256 is
`42fc2aad86fac13eab7fc6c3b4b53f7de67095294f8c61832b3564c603bab9c7`.
These local hidden-state and velocity improvements agree in direction with
the separate default-time Q8 40-step trajectory, but are not an eye/text
quality verdict or a causal share of its final latent distance. The capture
is observational in source, but this Q8 injected-time output did not have a
separate uncaptured, same-time-feature byte-parity forward; its scope is the
captured route, not an asserted exact parity certificate for an unobserved
route.

The saved default-time, BF16-state trajectory confirms that image-latent
distance starts after the first Euler update, rather than appearing suddenly
late: Q8 relative L2 exceeds 1%, 5%, and 10% after completed steps 13, 23,
and 34, versus steps 7, 15, and 21 for Q4. Late velocity discrepancies are
already dominated by state transport in the sampled crossed-state probes
above. These observations locate an early, distributed DiT/model-path
discrepancy and its accumulation, **not** a unique bad layer or VAE
out-of-support event. Qwen3-VL conditioning has a separate measured effect;
its Float32-state trajectory percentages cannot be added to the BF16-state
Q8-versus-official percentages. The next low-cost independent discriminator
is a shared-x0 conditioner-by-DiT first-call contrast, then fixed-input Q8
block replays or a warmed-cache call-1 trace if the residual must be localized
further.

The Q8 scratch runner, capture, and report are under
`/private/tmp/qwen21-earliest-dit-probe-20260927/`. The runner source and
binary SHA-256 values are `b276d6718bdb9ff32a20734eefd43351120f95674aa4c54df644a855b4d0c9c9`
and `5c414d5a6f2db0d5ee640331ed1e146cf977d3fbc77bc824a30c839c77e25744`;
the report SHA-256 is
`ac5b08f3ff00eeaccbeeaa0c734e03bd8f3d01b509f2b277eb11a5d5fd5fad6c`.
The independent all-32 comparator under the same scratch root has source
SHA-256 `c196bb74bc1a1251c0d366c4aae6bc9e26b155b63ea94432568cebb4e2876604`
and reproducible report SHA-256
`bda3dd813124e9e7a7c10a044204aa9f9e874e01c56e65ad7cbb598d99ed3a43`;
root reran it successfully and separately recomputed its selected metrics.
Model, conditioning, x0, time-feature, tensor-shape, finiteness, and source
hash gates passed before/after the single Metal forward. The sandboxed
first attempt created no Metal device and no model output; one device-enabled
retry completed. The report's embedded `launch_command` and `build_command`
strings were inherited from the earlier Q4 harness and incorrectly name its
binary/source and Q4 expected output; they are **stale provenance text**, not
the executed command or a valid Q8 output gate. The actual device-enabled
invocation, with input validation performed by the runner, was:

```sh
QWEN_IMAGE21_INJECT_OFFICIAL_TIME_FEATURES_MPS=1 \
  /private/tmp/qwen21-earliest-dit-probe-20260927/native_q8_early_call0 \
  --index 0 \
  --latent /private/tmp/qwen21-official-trajectory-20260927/official40-cache-default/initial_latents_f32le.bin \
  --output /private/tmp/qwen21-earliest-dit-probe-20260927/q8-official-mps-timefeatures-all-blocks/native_velocity_step-000_f32.bin \
  --report /private/tmp/qwen21-earliest-dit-probe-20260927/q8-official-mps-timefeatures-all-blocks/native_report_step-000.json \
  --expect-latent-sha256 d03158064c86fd691927cf93258b00fac2fc8d09e14a578d0f28b4fe8358932c
```

Refresh all claims after
checkpoint/GGUF, conditioning, schedule, BF16 arithmetic, official runtime,
Metal source/compiler, or scratch-artifact changes.

### Call-0 conditioning x DiT precision and pre-block intervention (2026-09-28)

Two matched first-call probes tested whether the observed image-latent drift
is mainly entering through Qwen3-VL conditioning, the DiT input projection,
or later DiT computation. They used the same Russian-sign/portrait prompt,
seed 7, BF16-exact initial latent (`d0315806...8932c`), 40-step Euler
schedule, pinned official BF16/MPS teacher, and *injected official MPS BF16
Fourier time features* (`661d6707...94dcb8fa90cb85`, widened to Float32
`310f9984...72e047`). The Q4-labeled mixed-quant GGUF is
`51998ad7...8ceb15b8a`; the selective-Q8-gate/up GGUF is
`d9f6449a...8a4914ff`. The two Qwen3-VL
conditioning payloads differ only in their 230x4096 embedding prefix;
the mask and latent suffix are byte-identical (SHA-256
`5ef9e503...1029997`). This is a captured, matched **call-0** comparison,
not a full 40-step cross-product or a default-time native route.

| Native DiT variant | Qwen3-VL embeddings | Call-0 velocity relative L2 to official BF16 teacher | First BF16 Euler latent relative L2 |
| --- | --- | ---: | ---: |
| Q4 | Official | 2.720172% | 0.156638% |
| Q4 | Native | 2.624811% | 0.153856% |
| Selective Q8 gate/up | Official | 1.764384% | 0.129104% |
| Selective Q8 gate/up | Native | 1.727515% | 0.124881% |

Independent reanalysis re-read all four 65,536-element Float32 velocity files,
checked their SHA-256 and finiteness, and recomputed the table in Float64.
The official teacher's first Euler state was reproduced exactly at
65,536/65,536 elements using `BF16_RNE(x0 + BF16_RNE(dt * velocity))`, with
`dt=-0.015080928802490234`; a plain Float32 product then BF16 cast was
**not** byte-equivalent. Within Q4 and Q8, switching only the saved
conditioning embeddings moves the velocity by 0.812495% and 0.900159% of
the teacher norm, respectively. The difference of those two *vectors* is
0.573518% of that norm (effect cosine 0.780388), so conditioning and the
GGUF variant interact at this point. The slightly lower teacher error with
native embeddings is compatible with error cancellation; it does not show
that native Qwen3-VL is semantically better or will improve a 40-step image.
The larger controlled first-call reduction here is from the targeted Q8
gate/up variant, without assigning an additive causal percentage to it.

The next probe copied a saved tensor directly over the **joint DiT hidden
state immediately before block 0**, after native image/text input assembly,
on the same Metal command encoder. It held Q8 weights, official Qwen3-VL
conditioning, x0, and the official MPS time-feature input fixed; the time
modulation chain was not replaced. A no-op injection of the native pre-block
tensor reproduced the baseline velocity byte-for-byte (SHA-256
`42fc2aad...bab9c7`) and captured the expected native input SHA-256
`459974c1...31cfcf007`. The official BF16 pre-block tensor
(`96582cb4...e751207e`) was independently widened byte-for-byte to the
injected Float32 tensor (`45ca4101...dccfefff`), and that exact digest was
captured before block 0. Against official, the original native pre-block
state differed by 0.182926% relative L2 overall: 0.183084% on its first
230 text rows and 0.165677% on the remaining 1,024 image rows.

Replacing this entire pre-block state moved the final call-0 target velocity
by 0.147016% of the teacher norm. Its teacher-relative error fell only from
1.764384% to 1.739396% (1.42% of the prior *error magnitude*), and the
first post-Euler latent error fell from 0.129104% to 0.128126%. The first
block's combined-stream error remained nonzero after injection
(0.395589% -> 0.364730%). Thus the pre-block mismatch has a causal effect,
but **most of this Q8 call-0 output discrepancy survives exact official
pre-block input**. The residual is downstream of that boundary *in this
hybrid intervention*; it may involve native modulation, block arithmetic,
other GGUF quantized weights, and the output head, not one proven defective
block. The earlier full 40-step Q8 latent gap and face defects are not
explained by these single-call percentages alone. No new VAE
out-of-support claim follows: the decoder receives different latents, but
these probes do not calibrate the VAE's training support or perceptual quality.

The 2x2 report and analyzer are under
`/private/tmp/qwen21-conditioning-dit-2x2-20260927/`. Both independent
reruns of `analyze_2x2.py` passed all raw tensor/hash gates and agreed on
the displayed metrics. Their full JSON SHA-256 values differ between
Python 3.12.2/NumPy 1.26.4 (`a24440d244675b9a6494f15a41902c35b8ebe22bae48dd497a29c10ec0dbc232`)
and Python 3.14.6/NumPy 2.5.2 (`da4b15e15520d2c068e80563136ec1e21cd7ff928e2adc0198b3db94b4eeef08`)
because their Float64 reduction results differ in the last decimal places;
neither JSON digest is a cross-runtime canonical reproduction gate. Use
the separately checked raw input/output SHA-256 values instead.
The native-Q4 cell is a **salvaged post-forward output**: the full model
forward and captures completed, but runner JSON assembly failed while
hashing an absent scratch source path. Its raw velocity SHA-256 is
`22985700...eb423e`; the native-Q8 cell completed with report and raw
velocity SHA-256 `73644a92...093e4778`. The reused official-conditioning
reports carry stale build/launch metadata as noted above; this analysis
uses their checked raw vectors, input hashes, and actual new-run controls,
not the stale command strings. Neither newly captured arm has an uncaptured
byte-parity forward. The pre-block probe's scratch runner, reports, and raw
captures are under `/private/tmp/qwen21-preblock-attribution-20260927/`;
no-op and official-injection report SHA-256 values are
`bfc0d430...6b516413` and `413cf072...77a724e8`. Their inherited
`run_history_note` incorrectly describes a time-only intervention; the
per-arm override mode, input/capture hashes, and output digests establish
the actual scope. All scratch evidence is ephemeral. Re-run after a change
to checkpoint/GGUF, embeddings, schedule/BF16 arithmetic, time-feature
source, Metal kernels/compiler, or reference runtime. The next discriminator
is an equal-input, block-0 Q8-versus-official boundary replay (attention,
MLP, modulation, output head separated), followed by multiple prompts/seeds
and visual eye/glyph checks before promoting a precision policy.

### Call-0 block-0 modulation boundary (2026-09-28)

A scratch-only selective-Q8 runner tested the next available boundary with
the same official conditioning, BF16-exact x0, and injected official MPS
time features as above. Its new binary first ran a full 32-block **no-op**
and reproduced the prior native velocity SHA-256 byte-for-byte
(`42fc2aad...bab9c7`). The intervention then injected the exact official
BF16-widened joint pre-block-0 state (`45ca4101...dccfefff`), post-modulation
attention input (`24264a20...05cddec2`), and `tanh(gate1)`
(`b4db133d...44cb3d1e`) before the native Q/K/V projections; all inputs
passed their raw-BF16/widened-F32 representation and SHA gates. The native
post-modulation values were captured **before** replacement, and differed
from official by 0.353862% (attention input) and 0.269771% (gate), relative
L2. Only block 0 received those two modulation overrides; subsequent
blocks and the head ran on the native Q8/Metal path.

| Q8 call-0 intervention | Post-block-0 joint state relative L2 | Final velocity relative L2 |
| --- | ---: | ---: |
| Same-binary native-preblock no-op | 0.395586% | 1.764384% |
| Official pre-block only, earlier scratch binary | 0.364727% | 1.739396% |
| Official pre-block plus block-0 modulated input/gate | 0.331287% | 1.793929% |

Independent reanalysis recomputed these errors from the pinned raw tensors
and reran the 18-hash-gate analyzer. The combined intervention improved the
immediate block-0 boundary by 16.25% of the same-binary no-op error, yet
**increased** final teacher-relative velocity error from 1.764384% to
1.793929%. Versus the prior official-preblock-only run, the block-0 error
fell by 9.17% while final error rose by 3.14%; this latter contrast is
cross-scratch (same repository source, different instrumented binaries),
not a same-binary isolated modulation effect. The new final velocity moved
by 0.395532% of teacher norm relative to the same-binary no-op, or
0.346121% relative to the earlier pre-block-only run. Local boundary
accuracy and final output accuracy are non-monotone here; error cancellation
or later amplification is plausible. This rejects promoting a block-0
modulation-only correction from this sample, but does not assign the
remaining error uniquely to attention, MLP, quantization, later blocks, or
the output head. Official internal attention/MLP/head outputs were not
captured, and the original Diffusers source path recorded in the official
capture manifest has since disappeared.

The scratch runner, both reports, captured tensors, and CPU analyzer are
under `/private/tmp/qwen21-block0-boundary-replay-20260928/`. Its runner,
binary, and analyzer SHA-256 values are respectively
`adb363d4...75041cc3`, `41f44c2f...2d46156e`, and
`95c6e37e...fd6fdee0f`; the intervention velocity and post-block-0 state
SHA-256 values are `97f2f2a8...8c80917c` and
`d0a00a18...d6b288f36`. The wrapper's first sandboxed attempt failed
closed because process inspection was denied; a scoped retry passed both
input-only preflights and the two bounded forwards. No timing claim follows.
Unlisted old post-block capture files in the scratch directory are not part
of this run's five-tensor report inventory and must not be used. Refresh
after a change to any pinned source/model/input, Metal compiler/kernel,
official capture, or scratch artifact. The next DiT discriminator needs
official attention/MLP intermediate captures or equal-input sublayer
replays, then multiple prompts/seeds and decoded eye/glyph evaluation.

At the preceding checkpoint, a planned CPU-only VAE interpolation along the
*actual* official-to-Q4/Q8 final-latent paths could not run because the old
Python environment had lost importable `diffusers`. The exact Diffusers
commit `8b3c707ebd3ec4881f4190cf42931da07eaf3b65` was recovered into a
scratch source checkout; its Qwen-Image 2.1 VAE source SHA-256 is
`afb341db5e9d081e568ae4703119d1141d124aaf2fa9c061b3d4eb80ce73c15b`.
A separate scratch checkout of Hugging Face Hub 1.32.0 supplied the API absent
from the host's Hub 0.36.0. Neither checkout changed repository dependencies
or existing Python environments, and no model weights were downloaded.

Here `Q8` names the selective Q8 gate/up trajectory recorded in the probe
manifest, **not** the later full-Q8 trajectory. The interpolation result
therefore cannot rule out a sharp decoder response on the full-Q8 path.

The CPU/FP32 decoder then reproduced all three independently saved official,
Q4, and Q8 endpoint PNGs byte-for-byte (RGBA pixels and PNG SHA-256). Only
after that gate did it decode nine points at `alpha = 0, 0.125, ..., 1` along
each normalized-F32 latent segment. The fixed face ROI is
`x=[320,380), y=[150,219)` in the 512x512 image. RGB RMSE versus the official
decode at `alpha = 0.25/0.5/0.75/1.0` was, respectively, `6.19/12.00/17.59/23.05`
for Q4 and `3.77/7.33/10.85/14.23` for Q8 in that ROI; full-frame RMSE was
`5.57/10.79/15.78/20.57` and `3.25/6.38/9.65/13.12`. Adjacent 0.125-step
face-ROI RMSE remained within `3.15-3.52` (Q4) and `1.92-2.07` (Q8), with no
isolated spike on this sampled path. Visual face crops changed progressively
rather than showing an abrupt broad collapse. This weakens a *sharp decoder
cliff on these two straight-line paths* as the explanation for this one
scene's eye/face differences; it does not establish VAE training-support
membership, rule out a narrower excursion between samples, or settle other
prompts, seeds, and text regions. The oracle-gated report, probe, endpoint
hashes, and full/face montages are under
`/private/tmp/qwen21-vae-interpolation-20260928/`; `report.json` is the
machine-readable source, and `interpolation_probe.py` SHA-256 is
`5952ef5e787742906e4822693ebb6a9038a77ced9abf363d08db197e6c105179`.
Refresh after a change to latent payloads, decoder source/weights,
normalization, ROI, or scratch artifact availability.

An equal-input **call-0 block-0 sublayer** comparison now narrows the first
measured DiT difference. The official BF16/MPS hooked forward used the same
model revision and pinned Diffusers commit above; its final velocity SHA-256
`f35c27adee76539f7dbe2771213c3122402618d553fadf915cf31e99a7300401`
was byte-identical to both the no-hooks canary and the earlier official
capture. All six earlier official boundary hashes re-matched; 37 saved
captures passed file-integrity and exact BF16-to-F32-widening checks, with
35 explicitly shape-checked. The official manifest is
`/private/tmp/qwen21-official-sublayers-20260928/hooked/block0_sublayer_capture_manifest.json`
(instrumentation script SHA-256
`6e2f6e380341434ae7ec5728fe9e19db47e21519fdb2a2ab37e3a4f8cfbad75d`).
The native Metal control and nine-sublayer-tap runs used the *same* official
pre-block-0 hidden state, official block-0 modulated attention input, and
official `tanh(gate1)` as interventions. They produced byte-identical final
velocity outputs with SHA-256
`97f2f2a8bc4a27809490d16c2e6503029e6dcafb465f4a19c3cf5c2f8c80917c`.
Their corrected reports are respectively under
`/private/tmp/qwen21-native-sublayers-20260928/control-accounted-block0-only-preblock_and_block0_modgate_override_official/`
and
`/private/tmp/qwen21-native-sublayers-20260928/sublayers-accounted-block0-only-preblock_and_block0_modgate_override_official/`.
Actual Metal snapshot allocation is 4 buffers/82,182,144 bytes in control
and 13 buffers/410,910,720 bytes with taps; the earlier scratch reports'
2/11-buffer counts were stale. These are correctness runs, not timing evidence.

Comparing the official tensors *as exact BF16 widenings* with native F32
tensors gives relative L2 error across all 1,254 rows of 0% at the injected
pre-block input, 0.280020% at attention `to_out` before gate1, 0.225712% after
the attention residual, 2.736642% at the norm2/modulated MLP input, and
0.331287% at the block-0 output. The official `to_out` pre/post-dropout
hashes are identical (dropout 0). The 230 non-target/text rows and 1,024
target rows were derived from the saved target/key-valid masks. On the
*native shadow computation before override*, modulated attention input differs
by 0.353862% overall, with one text row at 6.28%; it cannot cause the
measured attention `to_out` difference in this injected run. The first
matched exercised difference is therefore at or before attention `to_out`,
not a demonstrated single faulty kernel. Q/K/V, BF16-vs-F32 arithmetic,
weight quantization, and downstream cancellation remain confounded. A large
relative difference in normalized MLP input is not by itself amplification
of final error; block-0 output error is smaller.

A third, scratch-only native pass added raw Q/K/V taps immediately after the
block-0 projections and before the in-place fused QK RMSNorm+RoPE kernel, plus
post-fused Q/K taps. Its final output was byte-identical to the prior native
control and sublayer-tap outputs; the SHA-256 remains
`97f2f2a8bc4a27809490d16c2e6503029e6dcafb465f4a19c3cf5c2f8c80917c`.
The report is
`/private/tmp/qwen21-native-sublayers-20260928/sublayers-accounted-block0-only-preblock_and_block0_modgate_override_official_qkv_stage_taps/native_report_step-000.json`
(report SHA-256
`9eb1136b0d9efe4973efc833b4c2a3f8c50ed4c0e3cee6cc0041c2c2e1850f88`;
instrumented Metal source SHA-256
`e89bdd402961abc75888f7c710f53dd4100196cb665a96bc1ae04e57c84a1e63`).
The five new snapshots raise the active Metal capture allocation to 18
buffers/513,638,400 bytes (1,027,276,800 bytes of copy plus readback).
Against the official raw BF16 projections widened to F32, the native raw
Q/K/V F32 projections differ by **0.243992% / 0.237986% / 0.985289%**
relative L2, respectively. Their resident weight types are Q8_0, Q8_0, and
Q6_K. Thus drift is already measurable at the projection boundary, before
RMSNorm, RoPE, attention weighting, later DiT blocks, or VAE decode. V is
the largest of these three discrepancies; a weight-precision contribution is
plausible but not isolated from BF16-vs-F32 arithmetic or unproven Q4-base
provenance. This does not yet show that improving V will improve the final
image.

The official capture has Q/K after RMSNorm but not after RoPE. Applying the
pinned Diffusers RoPE function on CPU to those hash-gated BF16 Q/K tensors
and saved complex64 frequencies yielded a *CPU-derived*, not MPS-observed,
teacher comparison: native post-fused Q/K relative L2 is 0.39689%/0.40185%.
It combines already different projections with norm/RoPE and arithmetic
differences, so it cannot identify a RoPE defect. The source- and input-gated
CPU report is
`/private/tmp/qwen21-official-sublayers-20260928/cpu-postrope/cpu_postrope_report.json`
(SHA-256
`db5b88c2650bc4ef8a922589efd16445510b0313cfc9280e9fe9e523e957f73d`).
Static GGUF inspection found `transformer_blocks.0.attn.to_v.weight` in the
existing Q8 donor at type Q8_0, 17,825,792 payload bytes, SHA-256
`4ed437ce77c64ff1c1b4692c6195e7e57b7070ce6d356f8df4b0460287c98dd0`.
The current hybrid retains the Q4-base Q6_K V payload, 13,762,560 bytes,
SHA-256
`a5c9192eb6c5348bd8d369b5f256c94c116ab508fe60168b2b0baf2b83dc05fb`.
The Q8 payload is 4,063,232 bytes larger and would overlap the next tensor
if overwritten in place. A read-only source check instead reopened the pinned
official BF16 safetensors shard (index SHA-256
`17987f6623b1c814d0ef55a137d99142b7b3b040eb1bf241b5575dd35af803a2`,
shard-1 SHA-256
`9e6bc2d641e67bf277895ea8777141044a38f3edb7101bc469b2961dd7c36b4b`)
and Q8_0-quantized its `transformer_blocks.0.attn.to_v.weight` F32
widening. The resulting 17,825,792 bytes matched the donor V payload
byte-for-byte. This establishes that *donor V* source identity for the pinned
quantizer; it does not establish the Q6_K base V provenance or recipe.

A scratch-only, same-binary call-0 intervention then replaced only block-0
`to_v` in the loaded hybrid weight object, keeping all other block-0 weight
references and the 31 later layer objects unchanged. The Q8 donor was read
without mapping its full 7.69-GB model; no GGUF or repository code was
modified. OFF and ON used the same official pre-block state, official
block-0 modulated attention input and `tanh(gate1)`, official MPS temporal
features, BF16-exact initial latent, and 40-step scheduler's first model
call. The executable SHA-256 was
`bd073f8625a932985cf18d4ec5544e1cd6106d1ea142456ebbf246b7c55b3ce6`.
OFF reproduced the prior native final velocity byte-for-byte
(`97f2f2a8bc4a27809490d16c2e6503029e6dcafb465f4a19c3cf5c2f8c80917c`);
ON produced
`72eb70d3afd93f1f23924330660cab9b3b04a61972f749e6c77e437e3d603dda`.
The two hash-gated reports are under
`/private/tmp/qwen21-native-sublayers-20260928/` in the
`sublayers-accounted-block0-only-preblock_and_block0_modgate_override_official_qkv_stage_taps_block0_v_q8_off/`
and corresponding `_on/` directories (report SHA-256 values
`f5868ad7220c9c842b6102d9f14140e9023c6243104bda2fc3ee0e99ea8fb5d3`
and `1cc2b39fb7cdb8b70aa8f0c83890ec8e2f53f1e7d5fc39b7b56498c673b44c6f`).
The scoped comparison report is
`/private/tmp/qwen21-native-sublayers-20260928/v_q8_override_comparison_report.md`
(SHA-256
`6aa837d761ca3a77f4aebed42d63c03431275f7f4733d8adbfbca0b32ed97efe`).
Its official-source-match annotation is based on a separate read-only
reconstruction; the Crystal runner did not re-quantize official BF16 weights
during inference. Raw and post-RoPE Q/K, pre-block state, and captured
modulation inputs were byte-identical across arms.

Against the official BF16 tensors widened exactly to F32, the raw V
projection error fell from **0.985289% to 0.337856%** relative L2, and
attention `to_out` error fell from **0.280020% to 0.234882%**. Yet the
block-0 output error rose from **0.331287% to 0.337489%** overall: its
230 text rows improved 0.320078% to 0.316898%, while the 1,024 target
rows worsened 0.351888% to 0.373995%. The final target-velocity error
fell only from **1.793929% to 1.759205%**. The native
`step_bfloat16` scheduler first rounds model output to BF16, then rounds
the product and sum. With
`BF16_RNE(x0 + BF16_RNE(dt * BF16_RNE(velocity)))` and
`dt = -0.015080928802490234`, the independently recomputed official
first Euler state matched its saved 65,536/65,536 BF16 elements, while
the native first post-Euler latent error was **0.128879% OFF versus
0.128073% ON**. Omitting the initial native-velocity rounding yields the
distinct 0.128842%/0.127765% diagnostic, not the source-exact scheduler
result. This is a modest first-step
improvement with non-monotonic intermediate effects, not evidence of better
eyes, lettering, or a full 40-step image. ON also selects the specialized
Q8_0 batch kernel where OFF's Q6_K V uses generic quantized dispatch, so
the intervention is *V payload/type plus its dispatch*, not a pure
quantization-precision effect. The downstream norm2/MLP boundary test follows;
validate any promising policy on matched full trajectories,
multiple seeds, and decoded eye/glyph regions. Refresh after official or
native payload, input, kernel, capture, source, or scratch-artifact changes.

A further scratch-only **block-0 MLP boundary 2x2** used the base Q6_K V arm
and the same official pre-block state, modulated attention input,
`tanh(gate1)`, and MPS time features. At the exact native boundary after the
post-attention residual and norm2/modulation kernels, it copied the official
BF16-widened modulated MLP input, the official BF16-widened `tanh(gate2)`,
neither, or both into the buffers subsequently consumed by gate/up and the
MLP residual. The four arms ran sequentially with the same executable
SHA-256 `bddcac9ba1fccfe49aadc49f97f8949cb91f437c60a2222e2a4185c3be29c075`;
the OFF arm reproduced the prior velocity SHA
`97f2f2a8bc4a27809490d16c2e6503029e6dcafb465f4a19c3cf5c2f8c80917c`.
All four captured post-attention residuals are byte-identical (SHA-256
`53b1fe9c7dd786250717a6151e8dc15d165fed0c8c4a0d30e07249a22b174a27`),
as are the captured attention projections. The injected MLP input and gate2
captures exactly match their independently captured official F32-widening
hashes when selected. This is a controlled *native clamp effect*, not a
comparison of independent native and official MLP kernels at identical
upstream states: the residual state still contains native attention error.

Against official BF16 tensors widened to F32, the control's modulated MLP
input, `tanh(gate2)`, and down-projected MLP output differ by 2.736642%,
0.140559%, and 0.848225% relative L2, respectively. Injecting the official
MLP input reduced the down-projection mismatch to 0.311511%, identically
with or without the gate2 clamp; gate2 acts after this projection. The 2x2
effects are:

| Block-0 clamp | Post-block all rows | Post-block text rows | Post-block target rows | Final target velocity | First post-Euler target latent |
| --- | ---: | ---: | ---: | ---: | ---: |
| Neither | 0.331287% | 0.320078% | 0.351888% | 1.793929% | 0.128879% |
| Official MLP input | 0.284376% | 0.257019% | 0.330784% | 1.790202% | 0.128611% |
| Official gate2 | 0.346051% | 0.343868% | 0.350220% | 1.780770% | 0.128305% |
| Both | 0.280046% | 0.250599% | 0.329463% | 1.788628% | 0.128699% |

The first post-Euler column uses the source-exact BF16 roundings
`BF16_RNE(x0 + BF16_RNE(dt * BF16_RNE(velocity)))`; recomputing the official
state matched all 65,536 BF16 values and SHA-256
`fd01f30fd1891b0d9bc44f297ebb8996a1126df350b3237f36c152a0b0fb82e7`.
The best local post-block result is the both-clamps arm, but gate2-only is
closest at the final velocity and first latent step; local error reductions
are not monotone through later blocks. The large modulated-input discrepancy
does not by itself diagnose the norm2 kernel, since its native residual input
already differs from the official state. No arm was carried through a
40-step image trajectory, and no face/text quality improvement is claimed.
The per-arm captures and hash-gated JSON reports are under
`/private/tmp/qwen21-native-sublayers-20260928/` in the four directories
ending `_block0_v_q8_off_block0_mlp_{none,mlp_input,gate2,both}`. Their
CPU-only comparison is
`/private/tmp/qwen21-native-sublayers-20260928/block0_mlp_intervention_comparison.json`
(SHA-256 `1af28f750471ddedab7b6ba8ff7e6302222329dca16a5dbbec03bcd3fd897663`);
its fail-closed comparator script SHA-256 is
`9ece2b237921dcc760be3980b61fa54dcf25a62e7a59807a6265269b0ee136b6`.
Refresh
after a change to source tensors, model/Metal code, scheduler arithmetic,
input layout, or scratch-artifact availability; text-prefix/target-suffix
row accounting applies to this pinned fixture, not arbitrary interleaved
conditioning layouts.

### Spatial localization of the matched Q8 latent drift (2026-09-28)

A read-only audit independently hashed all 80 official/Q8 post-Euler state
snapshots from the pinned Russian-sign/portrait prompt, seed 7, at 512x512 and
40 BF16-state steps. Every file matched its recorded SHA-256, had 65,536
finite BF16-exact Float32 values, and the final snapshots matched the saved
bundles. The 40 sigma/timestep records matched within log precision. The
whole-latent relative L2 grows from 0.129% after step 1 to 11.341% after
step 40; there is no late, isolated onset in these snapshots.

The documented face crop `x=[320,380), y=[150,219)` maps coarsely to 20 of
1,024 latent tokens at the 16-pixel stride. An approximate eye-line window
estimated from the official PNG maps to only two tokens; VAE receptive fields
cross these cell boundaries, so this is not an exact eye attribution. At the
final step, the face's absolute RMSE is 0.08124 versus 0.12428 outside it,
and its *locally normalized* relative L2 is 7.696% versus 11.398% outside.
For the two-token eye estimate, RMSE is 0.05816 versus 0.12368 outside, and
local relative L2 is 4.787% versus 11.353% outside. A 12-token eye
neighborhood is also below its complement. The strongest contrary signal is
small and early: the estimated two-token eye RMSE is 1.045x its complement
at step 2, then falls below it by step 4. Thus this run does **not** show a
face- or eye-localized *excess* latent discrepancy, even after avoiding a
misleading whole-image denominator. It does not establish perceptual eye
quality or membership in the VAE's training support; fine facial features may
be sensitive to a distributed latent shift.

The SHA-gated report is
`/private/tmp/qwen21-latent-spatial-20260928/report.json` (SHA-256
`57d3f29dc4bff22edeeb71711696a2a879accd3c41ccb8f9636c6217f56df2d9`),
with a per-step CSV and analyzer in the same scratch directory (analyzer
SHA-256 `fc2212b12ac891c4ee073d93a47b065492843226bce84d332f0faf44c361cf2c`).
An independent final-step calculation reproduced the official and Q8 latent
file hashes, whole/face/eye RMSE, and local relative L2. Refresh the result
after any model, GGUF, conditioning, schedule, latent layout, decoder, ROI, or
ephemeral scratch-artifact change; it is one prompt/seed, not a general facial
quality verdict.

### Fixed-input block-0 Q/K/V discrepancy decomposition (2026-09-28)

The next CPU-only discriminator used eight deterministic rows (four text and
four target, source indices `0,76,152,229,230,571,912,1253`) from the same
call-0 official modulated attention input. The native report's *post-copy*
norm1 override hashes equal the official BF16 and exact-F32-widening input
hashes; the earlier `block0_native_attention_input_modulated` side-tap is
pre-override and must not be treated as the matmul input. Official Q/K/V are
bias-free BF16/MPS linear outputs; native Q/K/V are Q8_0/Q8_0/Q6_K raw
projections copied before Q/K RMSNorm and RoPE. The GGUF Q/K/V payloads,
official shards, captures, row mask, and input were hash-gated. Empirical
direct-versus-transposed comparisons reject a weight-layout transpose despite
the square 4096x4096 shapes.

For each projection, the exact sampled-vector identity is
`native - official = (native - CPU_GGUF_F32) +
(CPU_GGUF_F32 - CPU_BF16_weights_F32) +
(CPU_BF16_weights_F32 - official)`.
The entries below are relative L2 **percentages** normalized to the sampled
official output. They are magnitudes of different vectors, not additive
causal shares:

| Block-0 projection | Native vs official | GGUF payload vs official BF16 weights, same CPU F32 matmul | Native vs CPU GGUF F32 matmul |
| --- | ---: | ---: | ---: |
| Q (Q8_0) | 0.236714% | 0.171539% | 0.000099% |
| K (Q8_0) | 0.234419% | 0.168556% | 0.000095% |
| V (Q6_K) | 0.997847% | 0.984928% | 0.023769% |

The CPU F32 matmul with official BF16 weights, **BF16-rounded at output**,
matched the official MPS BF16 output exactly on all 32,768 selected values
for each head. This reproduces the observed output contract on these rows;
it does not prove MPS's internal reduction order in general. Without output
rounding, the CPU-full-to-official gap is about 0.163-0.166%, making it
unsafe to label that term a Metal error. The native V raw capture is exactly
F16-representable at all 5,136,384 values, unlike Q/K (~0.04%). Rounding the
matched input and dequantized Q6_K V weights to F16, doing CPU F32 matmul,
then F16-rounding and widening the result reproduced native V **exactly on
all 32,768 selected values**. This strongly supports the source's Q6 batch
GEMM F16-boundary route; the runner did not log or guard its route-affecting
environment variables or effective kernel, so the kernel identity is not an
independent runtime certificate. The V weight-payload term dominates this
one sampled raw projection, but its Q6_K base provenance is still unproved:
this is **not** a proof that quantization alone caused the difference, nor
that V dominates the final image error. Earlier Q8 gate/up trajectory tests
show broader distributed accumulation.

The independently rerun comparator, including a one-value corruption
positive control, is
`/private/tmp/qwen21-projection-decompose-20260928/projection_decompose.py`
(SHA-256 `ef20fafa05a2b2eaf49b10c818be58d5a064470dd483eefe6b3ff08e0f5323a4`);
its result JSON SHA-256 is
`15079bcb137ca14de91ee5ee499e35a9835fab0b0c3131169cf1b691e7d7ed69`.
The captured binary SHA-256 is
`bddcac9ba1fccfe49aadc49f97f8949cb91f437c60a2222e2a4185c3be29c075`.
It reports source commit `4821bc5d`; the intervening diff to the current
`c0540ca5` contains only this frontier document and `LANDMARKS.md`, not
math code. This certificate is limited to eight rows, call 0, block 0, and
the pinned GGUF/model/captures. Refresh it if the source/weights, capture
intervention, selected rows, compiler/device/dispatch, or ephemeral scratch
artifacts change. Before a production quality policy, verify Q6_K base
provenance and compare matched full trajectories and decoded eyes/glyphs
across more prompts and seeds, with paired latency and an explicit rollback.

### Fixed-input gate/up and Q6_K V source-candidate checks (2026-09-28)

Two CPU-only probes further separate the block-0/call-0 numerical discrepancy.
They use the same pinned official BF16 source and local GGUF artifacts as the
preceding section; neither establishes the historical converter recipe or
attributes a decoded facial defect.

For `attn.to_v`, exact widening of the official BF16 weight followed by the
tested local no-imatrix Q6_K quantizer did **not** reproduce the base GGUF
payload: 4,920 of 13,762,560 bytes differ, spanning 657 of 65,536 Q6 blocks.
The base and locally generated Q6 weights differ by only 0.065186% relative
L2 after dequantization, whereas their respective gaps to the official BF16
weight are 1.836780% and 1.836776%. A BF16-to-F16 pre-cast produced the same
locally generated Q6 payload, so that tested variant does not explain the
byte mismatch. As a source/layout positive control, quantizing the same
official V weight to Q8_0 reproduced the donor payload byte-for-byte across
17,825,792 bytes. The small Q6-versus-Q6 discrepancy is consistent with a
converter or recipe difference, but a different historical source checkpoint
cannot be excluded. The GGUF header does not record that provenance.

For gate/up, the probe selected four text-prefix and four image-suffix rows
`[0,57,115,229,230,571,912,1253]` and retained all 24,576 output
channels. The official BF16-widened MLP input and the native clamped input
are byte-identical (SHA-256
`1c6e92b512e74ba86e67837b514e2befd4e1a4498aca29c224c86224edc7713a`).
On this **same** official input, the base GGUF Q5_K gate/up projection has
2.229709% relative L2 error against the official BF16/MPS output; the Q8_0
donor has 0.371032%. An official-weight CPU matmul rounded to BF16 at output
is within 0.007648% of that capture (61 of 196,608 values differ). A local
no-imatrix Q5_K re-quantization changes the base Q5_K projection by only
0.042195% relative L2 on these rows. This supports weight precision as a
substantial source of the sampled base projection error, without proving
the original Q5_K conversion lineage.

There is also a distinct upstream-state effect: the native hybrid baseline MLP
input differs from the official input by 3.255375% relative L2 on these
rows. Holding Q8 weights fixed while changing only that input shifts the
projection by 1.593681%. These vector magnitudes are not additive shares
of trajectory error. The native packed Q8 Metal projection on the clamped
official input agrees with the CPU Q8 calculation to 0.0000232% relative
L2 (maximum absolute difference `7.15e-7`); a `+0.01` corruption was rejected
by the numerical matcher. Thus this probe finds no packed-Metal arithmetic
defect at this boundary. It does not determine where the earlier MLP-input
drift arose, nor whether either error controls eye or glyph quality.

The corrected, hash-gated Q6 provenance and dequantized-error reports are
`/private/tmp/qwen21-q6-provenance-20260928/q6_provenance_report_r3.json`
(SHA-256 `16f5f2ea72ac2a7cb4a3522535ce0dd5ce769a6b34fe1cf07b93ef3309375faa`)
and `q6_dequant_error_stats_r3.json` (SHA-256
`b57d3ba3e93504de0368f4b0081a6e7a60945c291b2a55d086245af103cec092`).
The gate/up script and report are
`/private/tmp/qwen21-gateup-precision-20260928/gateup_fixed_input_probe.py`
(SHA-256 `6072ccdcd7c54744e8f6ae63473b275c4fd0a9908d583d5b06410f4ba29e96d8`)
and `gateup_fixed_input_probe.json` (SHA-256
`b02e249523782ad6f32dd8ff34e7e665570f26a2dd81b99adfa0890d144ad931`).
Refresh these scoped results if the source or GGUF tensors, quantizer build,
row selection, model/Metal implementation, captures, or ephemeral scratch
artifacts change. Later-block matched MLP inputs and decoded multi-seed
comparisons remain necessary before selecting a precision policy.

### Same-state full-Q8 donor DiT discriminator (2026-09-28)

The earlier "Q8" trajectory and teacher-forced comparisons used the selective
gate/up hybrid, **not** the unmodified full-Q8 donor. A separate guarded
one-forward native Metal run loaded the full donor GGUF (SHA-256
`c3ef62b2b7b53bf92418cbd77fbc24b43a26c8305a1f001c4a9a9a99b1373c03`)
at official call indices 0, 20, and 39. All three variants used the same
official BF16-exact 65,536-value state, official Qwen3-VL conditioning payload
`007ad14a...66114ab`, and BF16-effective model time at each index. Root
independently re-read the raw official BF16 teacher and all nine native F32
outputs and recomputed the finite-value metrics in Float64:

| Official call | Q4 velocity error | Selective-Q8 velocity error | Full-Q8 velocity error |
| ---: | ---: | ---: | ---: |
| 0 | 2.725202% | 1.760615% | 1.350547% |
| 20 | 1.363841% | 0.982294% | 0.830599% |
| 39 | 4.669017% | 2.266090% | 1.974060% |

Each value is `||native velocity - official BF16 velocity||₂` divided by the
official velocity norm at that **same incoming state**, not a final-latent or
visual-quality score. At call 0 the official route extracts its prefix and the
native route builds it, making this the primary matched-state teacher contrast.
At calls 20/39 the official route uses a warmed cache while each native
one-forward run builds a fresh prefix; those teacher contrasts retain a
cache-route confound. Within the native runtime, the full donor differs from
the hybrid only in the 32 V and 32 MLP-output tensor qtypes/payloads plus
`general.file_type` metadata (unused by the forward source); the other 201
same-type tensor payloads were byte-identical in the streaming audit above.
The V/MLP-output contrast changes weight payloads and dispatch together, and
their complete source provenance is not established, so this is not a pure
quantization-error attribution.

The full donor lowers aggregate velocity relative L2 at all three sampled
states, yet its call-0 maximum absolute element error is **0.276533**, above
the hybrid's **0.266531**. Thus a better global norm does not certify every
feature, eye, or glyph. The remaining 1.350547% call-0 velocity discrepancy
occurs before Euler integration and VAE decoding, but this whole-forward
measurement does not localize the residual to a particular DiT block or
operation. The native cache-route and full-Q8 trajectory discriminators
follow below, followed by a 32-block equal-official-input replay. The earlier
selective-Q8 trajectory and cumulative block trace do not substitute for that
full-Q8 local replay.

The scratch comparator checks exact model/output hashes, official state and
teacher bytes, conditioning, time, shape, finiteness, and nonzero native
artifact contrasts. A deliberately altered byte string was rejected by its
output-hash guard. The comparator SHA-256 is
`009747a6c5b4dff659fec5fc89a58cff9f19586743dba25dbb2c8c0cfca94235`;
the resulting report SHA-256 is
`11d6f978732428af3d00973cb3c3231570616a6682f5f243c6f7ed4c0ca4a46c`
under `/private/tmp/qwen21-full-q8-teacher-20260928/`. Its source runner
inherits a misleading `model_sha256_verified=false` flag from the
inputs-only preflight even though the recorded full model SHA matches the
pre-pinned donor and root independently streamed the donor hash. The
comparator checks that actual SHA equality rather than trusting the flag.
Refresh this certificate after source, compiler/device/dispatch, model,
conditioning, schedule, cache route, or ephemeral scratch-artifact changes.

### Native full-Q8 prefix-cache route discriminator (2026-09-28)

A separate guarded Metal probe replayed the pinned official BF16 incoming
states at DiT calls 20 and 39 with the full-Q8 donor. For each call it compared
three **native, same-weight** routes: a prefix cached by the call-0 forward and
reused at the target call, a fresh stack that builds the prefix at the target
call, and a forced full resident-input path that bypasses prefix caching. The
call-0 seed was also checked against the pinned standalone full-Q8 output.
Each target route returned the full 1,254-token joint output, not merely an
unverified target slice. Its counters confirmed different execution routes:
cached hit `builds=1, hits=1, active_tokens=1024`; fresh build `1, 0, 1254`;
forced uncached `0, 0, 1254`. Each call had one Metal command buffer, zero
intermediate readbacks, one final readback, and 1,024 image-projection rows.

At **both** calls, all three full-output SHA-256 values were byte-identical,
as were all target-suffix values: call 20 full
`ab49da337b2603188b45247a1f6dbaffadf5ad0f1e0ffcccd8e0e0975dc0f0bb`
and target `e83a6a6d1941f3c733b518d145f22771a99cdf5e6aa799acacd5b5510a5bc71d`;
call 39 full
`4c791e2a5ea5a386b025588c35686a91531c2e97d7001eab80fe6e3c327059e3`
and target `9a2b652402204d25c0dd8588e53be8b6198ec0aa4794197b2ec5bed5e6c481f1`.
Pairwise maximum absolute difference and relative L2 were exactly zero. The
target hashes independently match the earlier fresh one-forward outputs, so
the test did not silently compare a different target state or timestep. This
removes **our native cache-route choice** as an explanation of the residual at
these two fixed inputs. It does not reproduce Hugging Face/MPS cached-prefix
values or prove that its cache arithmetic matches ours; the cross-runtime
official residual remains broader than this native route test.

The first isolated-agent launch could not create a Metal device and produced
no parity result; root reran both guarded indices with Apple M2 Max access.
The report has one non-computational bookkeeping error: its
`warm_seed.stats.prefix_cache_hits_after_call=1` is read after the target hit,
even though the runner asserted `hits=0` immediately after the call-0 seed.
The per-target route counters are snapshotted at the correct boundaries; this
delayed seed counter does not affect the output comparison. Source/binary
SHA-256: `ea575da6377e265a510d56d1f499e72bf584aff6be4dc0170a1178deb7160b0e` /
`1e17e778205c1e55bd86c994a5e6edf3825e1e02123ab999378b55dd75b48006`.
The reports under `/private/tmp/qwen21-cache-route-parity-20260928/results/`
have SHA-256 `0beb160bba1a0f0961a292e749f10d9a427d6d159ff0a81270d972f68ed80799`
(call 20) and
`efacde8bf7e0b891ab88a60b4c613b40d84eac176d9ef549e1564d0a35759009`
(call 39). Refresh after source, binary, GGUF, conditioning, schedule,
device/driver, or scratch evidence changes; an upstream cache comparison
would need separately pinned Hugging Face internal tensors.

### Full-Q8 donor 40-step latent trajectory (2026-09-28)

A guarded native Metal run completed all 40 Euler steps with the **full**
Q8 donor, the same official Qwen3-VL conditioning, seed 7, 512x512 latent
shape, pinned schedule, and BF16-effective timestep/post-step state semantics
used by the official, Q4, and selective-Q8 controls. The runner exited zero;
its independent comparison reported `COMPARISON_COMPLETE`, validated 40
candidate and reference snapshots, and checked the initial latent,
conditioning, model revision, scheduler config/sequence, and final bundle.
Root independently re-read all four sets of 40 F32-widened BF16 state files
and recomputed relative L2 in Float64:

| Completed step | Native Q4 | Selective Q8 gate/up | Full Q8 donor |
| ---: | ---: | ---: | ---: |
| 1 | 0.156901% | 0.129089% | 0.107892% |
| 10 | 2.357001% | 0.666186% | 0.476661% |
| 20 | 9.177365% | 3.744071% | 3.268054% |
| 30 | 17.335191% | 8.525851% | 7.437417% |
| 40 | 21.277440% | 11.341314% | 9.881818% |

Each entry divides the candidate-minus-official norm by the **same-step
official** latent norm. All three global error series increased at every
completed step; full Q8 was closer than the selective hybrid on all 40.
There is no isolated late-step cliff in this metric. At step 40, the
approximately mapped 20-token face ROI has 16.708862%/7.695944%/3.810557%
relative L2 for Q4/hybrid/full Q8, respectively; the approximate 70-token
sign ROI has 9.346851%/3.056520%/1.800065%. These are token-space distance
measurements, not pixel-aligned eye or glyph fidelity scores, and their local
denominators differ from the global denominator. The full-Q8 residual remains
large enough that better aggregate precision cannot be equated with a correct
rendered face. The same-state call-0 DiT residual above establishes an error
before Euler and VAE; the steadily growing trajectory is consistent with
feedback amplification but does not identify its exact source. Matched VAE
decoding and an independent-input replay of all 32 full-Q8 blocks follow below.

The run log, final bundle, and trajectory report live under
`/private/tmp/qwen21-full-q8-40-20260928/`. SHA-256 values: `run.log`
`cee9b3ce166c07ec832afb8d65899cfe32bb0fa4ba9b449f2a623160df0f3f92`,
final manifest `5db5f4695742fb6eb15cade80bb030d3eab7f7f749accaeb5e599f8043b22668`,
final payload (also `step-039.bin`)
`25745f532985948aa2837de7798624b4e17e460594f1e8e836196f4ec88521e9`,
and comparison report
`569f1bf660af378744a665c01ce963ba2367310c8cd5ec4f41fe87bfe7b1aa8f`.
The guarded driver SHA-256 is
`995bb94b6469438b484de8e600b0e5c7bd46d6b68936b13c85a43f18fcda3f28`.
Refresh after any model/conditioning/source/driver/scheduler/BF16 semantics,
Metal device or route, or ephemeral scratch evidence changes.

### Matched full-Q8 CPU/FP32 VAE decode (2026-09-28)

The full-Q8 final latent was decoded through the same pinned CPU/FP32 VAE
as the official, Q4, and selective-Q8 endpoints. Before candidate decoding,
the runner independently re-decoded those three baselines and required exact
RGBA pixel equality with their pinned oracle PNGs; all passed. A synthetic
one-pixel RGB defect in the fixed face crop and a one-byte hash mutation were
detected by the guards. Root independently recomputed RGB pixel differences
from all four PNGs:

| Candidate versus official | Full-frame RGB MAE (0–255) | Fixed face RGB MAE (0–255) |
| --- | ---: | ---: |
| Native Q4 | 9.784980 | 15.985185 |
| Selective Q8 gate/up | 5.683842 | 8.876973 |
| Full Q8 donor | 4.073781 | 4.409179 |

The fixed face crop is `x=[320,380), y=[150,219)` in the 512x512 image.
The full-Q8 face crop has RGB RMSE 6.391382 and maximum absolute RGB channel
delta 50 versus official. The VAE emits RGBA, and alpha arrays differ
slightly between *different* latents; RGB metrics explicitly exclude alpha.
The full-Q8 decode is visibly closer to the official scene and face on this
one prompt/seed, but small face details still differ. Pixel MAE does not
measure eye anatomy, lettering correctness, perceptual quality, or VAE
training-support membership. Exact baseline re-decode plus the earlier
same-state DiT error rejects a **VAE-only origin** for the drift, not the
possibility that VAE decoding magnifies some local latent differences.

The reviewed output under
`/private/tmp/qwen21-full-q8-visual-20260928/decoded-final-reviewed/`
is `full-q8-final-cpu-fp32.png` (SHA-256
`dd7b0187749d0cac4253038a285d65c023d0855f8a02f321219d7608c0d2bee7`)
and `report.json` (SHA-256
`d906df9512be133d0600891d1a3f168b1b7a2c1c71881a3030956c7c3cbf82da`).
The scratch driver SHA-256 is
`58ee64d9a90fc360513cf049f89abaa9b420f56407023402c9c9b7faf892bde5`.
Refresh after source/decoder/VAE/asset/baseline/candidate changes, or if
ephemeral scratch evidence is removed. Multi-prompt/seed perceptual and
eye/glyph evaluations remain open before any precision policy is promoted.

### Full-Q8 equal-official-input DiT block replay (2026-09-28)

A guarded Apple M2 Max Metal run independently invoked each of the 32 full-Q8
DiT blocks at official call 0. Block `i` received the **official BF16 output
of block `i-1` widened exactly to F32** (block 0 received the official
pre-block state), plus the captured official modulation. Each native output
was compared with that block's official BF16 output; no native block output
was passed to the next block. The runner validated all 33 official BF16
state hashes and every widening, the conditioning/layout and model pins, and
all six projection qtypes in each block as Q8_0. It completed 32/32 blocks,
and an exact second invocation of block 0 produced a bit-identical output.

| Block | Text relative L2 | Image relative L2 | Image absolute RMSE |
| ---: | ---: | ---: | ---: |
| 0 | 0.255690% | 0.346766% | 0.022596 |
| 5 | 0.358750% | 0.239864% | 0.018540 |
| 14 | 0.185531% | 0.480790% | 0.025555 |
| 30 | 0.203435% | **0.740903%** | 0.042019 |
| 31 | 0.325699% | 0.532138% | **0.120285** |

Every block has a nonzero local discrepancy: image relative L2 ranges from
0.225779% to 0.740903%, text from 0.165547% to 0.358750%. Block 30 has the
largest **relative** image discrepancy on its own official input; block 31
has the largest **absolute** image RMSE, but its official image-output norm
rises from 11,614.85 at block 30 to 46,293.41 at block 31. Thus its larger
raw RMSE does not by itself identify a new kernel failure or its contribution
to the final face. Rounding only each native output once to BF16
round-to-nearest-even increased image RMSE on all 32 blocks, so a final
output-format mismatch alone does not explain these block-level residuals.
The test cannot separate Q8 weight quantization/provenance from internal
Metal-vs-MPS arithmetic or implementation differences. It excludes the final
normalization/output head and does not measure how each local error propagates
through later blocks or Euler steps. Earlier selective-Q8 cumulative block
captures and this full-Q8 equal-input replay answer different questions; no
particular block is yet proven to cause the visible eye or glyph differences.

The guarded wrapper exited 0 after about 122 seconds with a 3,600-second,
24,576-MB process-tree and 35% system-free-memory stop guard; the runner
separately required at least 50% free memory before loading and observed 79%.
The report is
`/private/tmp/qwen21-full-q8-block-replay-20260928/gpu_replay_report.json`
(SHA-256
`f0550ba5fb25a14063118eeb65e361cbb061b5fdf985a06193ea8a45cfc5267e`);
the scratch runner and binary SHA-256 values are
`6ee848c25e65bbd1632e9b8b997b1b299a421283ddf8c8ae0d268307f6f2cdca`
and `0cad665e0c4e92f134e79a622bd6803608c42e8a45b88f7fd2b2ffc18cf164ce`.
The CPU preflight report SHA-256 is
`33d2bcba8562027699c8ec31acc9fd92e870e845443f23a814e59608faf718d5`;
its wrong-hash negative control, block-0 cross-capture identity, BF16
tie-to-even control, and metric known-answer control passed. Refresh this
certificate after source/compiler/device, model/conditioning, official
capture, modulation/layout, or scratch-artifact changes. The next causal
discriminator is an operator-level matched-input split of the strongest
image-error blocks and the output head, ideally with matched BF16 weights to
separate quantization from implementation arithmetic.

### Full-Q8 latent-drift onset and state transport (2026-09-28)

A separate SHA-gated spatial audit compared every one of the 40 saved
official and full-Q8 post-Euler latent states on the same prompt, seed,
schedule, and **saved official Qwen3-VL conditioning**. The full 32x32x64
latent relative L2 gap rises from 0.107892% after step 1 to 0.476661% after
step 10, 3.268054% after step 20, and 9.881818% after step 40. A fixed
20-token approximate face region (rows `[9,14)`, columns `[20,24)`) reaches
3.810557% locally normalized L2 at step 40. This is not an eye-anatomy
metric. A separate **post-hoc selected**, non-face 20-token hotspot (rows
`[18,23)`, columns `[5,9)`) contains 4.594% of cumulative squared error at
step 10, 10.520% at step 11, 21.706% at step 12, and 46.672% at step 20;
its area is 1.953% of image tokens. The post-hoc choice makes this a
description of where the error concentrates, not an unbiased detector or
proof of its cause. The squared *new error increment* within that same
region is 10.786% at completed step 10, 24.217% at step 11, and 35.867%
at step 12; the sharp local growth is around calls 10–12, not the first
appearance of a latent mismatch. Same-official-state full-Q8-versus-official
DiT velocity error is *not* concentrated there at the earlier sampled calls 0/20/39
(3.826%/1.744%/1.540% of squared velocity error), so the large latent
hotspot must not be read as an equally localized one-call operator error.

To discriminate local DiT output mismatch from propagation of an already
different input, a new same-binary full-Q8 Metal forward was run at both
official and native saved incoming BF16 states for calls 10 and 11. The
binary/input preflight checked the exact 65,536 BF16 values, and the reports
recorded the full-Q8 donor identity, official conditioning, and scheduler.
An independent CPU hash of the currently referenced 7.2-GB donor matches
the expected SHA; the capture itself did not assert model-byte rehash at
forward time. With the official FP32 sigma delta and BF16 round-to-nearest-even
at velocity, delta, and state-update boundaries, the counterfactual native
Euler update replayed the saved native post-step state **65,536/65,536
bitwise** at each call. The resulting
identity splits `native_next - official_next` into
`native_update(official_input) - official_next` and
`native_update(native_input) - native_update(official_input)`.
These are one-step state-vector terms, not a linearized derivative or a
unique causal allocation.

| Incoming call / completed step | Direct same-input one-step gap | Input-state transport term | Full next-state gap | Transport gain in post-hoc hotspot |
| --- | ---: | ---: | ---: | ---: |
| 10 / 11 | 0.116878% | 0.537981% | 0.549960% | 1.615x |
| 11 / 12 | 0.107540% | 0.699382% | 0.702207% | 1.806x |

The three gaps above are L2 norms relative to the official *next latent*,
so their scalar magnitudes do not add. Direct and transport vectors have
cosines -0.0050 and -0.0506. At call 11 the transport term contains 21.874%
of its squared energy in the hotspot, while the direct term contains 1.385%;
outside the hotspot, transport gain is still 1.170x, so this is local
amplification within broader drift, not an exclusively local failure. At
call 20, a separate exact native-state replay decomposes the **velocity**
gap into 0.830599% direct same-official-input and 9.568147% state-transport
terms relative to the official velocity norm (total 9.550403%); at call
39 these are 1.974060% and 16.237064% (total 16.317905%). Thus a
same-input DiT discrepancy exists early, and the propagated state difference
dominates by the measured calls. The strongest supported diagnosis is
positive feedback in the denoising trajectory, not a VAE-only failure.
This initial decomposition had no official raw velocities for calls 10/11,
so its table alone cannot label the direct one-step term a DiT-velocity
error. The subsequent official-velocity capture below closes that scheduler
confound for these two calls under the pinned native BF16 Euler formula.

This experiment does **not** establish the initial source of the mismatch:
Q8 weight representation, a Metal/MPS arithmetic boundary, block operator
ordering, and official cached-versus-native fresh-prefix behavior remain
separable hypotheses. The fixed official conditioner deliberately excludes
native Qwen3-VL accuracy from this A/B; it does not clear that encoder for
end-to-end use. A byte-exact CPU/FP32 VAE re-decode rejects a VAE-only
origin, but neither these norms nor spatial energy prove that the VAE was
fed an out-of-support latent or that this hotspot caused the visible eye or
glyph defects. The most useful next discriminator is an observationally
controlled operator-level split on official block-0 inputs, then a paired
official-versus-native conditioning trajectory and multi-seed perceptual
evaluation before any quality-policy change.

The spatial auditor and report SHA-256 values are
`238dd4fede0e29ea6fe40795c6d9a263432269e30c1145a6efb40ad7a7d0d718`
and `2836f90a843e0c047b8d5045fc373bc12f4e4bc3650f55d6a5f9626e5e4efe47`;
the guarded onset auditor/report values are
`4efa0acb8218783b237a3dcf44ae26bc3e14eb37be0c1e65b31046333b486dac`
and `6b2309f524155de5599f1a69142ec384a5c988487bdd4b99683062ea8211fe44`.
The onset full-Q8 binary SHA-256 is
`9446461e14fe2c5ae2a8a9175a3415b0c2f145789fdb7d999100e740192fe0e5`;
call-20/call-39 decomposition reports have SHA-256
`1d3b6109909bcd4c5157f0a445e92ffc7fac328a733a0c8a2857ddcb52086e9c`
and `d06c468fff311bdeba6f70792ac603d4ea8d9ed1a2c399bb0e1d01df74a6a70d`.
Scratch reports and source are under `/private/tmp/qwen21-spatial-drift-20260928/`,
`/private/tmp/qwen21-onset-20260928/`, and
`/private/tmp/qwen21-state-decomp-20260928/`. The reused onset binary's
free-text interpretation incorrectly calls native-input runs official, and
an input-subreport says `model_sha256_verified=false`; the auditor checks
input/output hashes and the reported model/conditioning identities, while
the independent donor rehash checks the current file, not bytes at capture
time. Refresh after source/compiler/device, quantized model, conditioner,
scheduler, trajectory captures, or scratch evidence changes, and before
generalizing to other prompts, seeds, resolutions, or precision policies.

### Full-Q8 first-block operator frontier (2026-09-28)

A guarded call-0 full-Q8 Metal comparison now narrows the earliest *matched*
DiT operator difference. The official BF16/MPS hooked capture retained exact
terminal-velocity parity with its no-hooks control. The native no-taps and
18-tap runs used one compiled binary and produced exactly the same terminal
velocity SHA-256
`f5fa49331995205540a67caa718a97d14c7399df82a33deaeeb2f726863ce2fe`.
All 32 layers' six projection families were validated as Q8_0. Both arms
used the same initial latent, saved official Qwen3-VL conditioning, official
time features, and an exact official BF16-widened pre-block-0 state. For
this diagnostic only, block 0 also *consumed* the exact official modulated
attention input and `tanh(gate1)` through explicit overrides. The saved
native norm1/gate1 values were copied **before** these overrides: they are
shadow observations, not the inputs to the measured Q/K/V projections or
attention residual. Their respective all-row relative L2 gaps were
0.353862% and 0.269771%, so the unclamped native path has an additional
upstream discrepancy that this intervention does not assign causally.

Under the matched consumed attention input, the first directly comparable
nonzero outputs are the parallel raw Q/K/V projections, before Q/K RMSNorm,
RoPE, attention weighting, later blocks, or VAE. Exact official BF16 captures
were widened to F32 for comparison with native F32 taps:

| Block-0 boundary | All-row relative L2 | Image-row relative L2 |
| --- | ---: | ---: |
| Injected pre-block state | 0% | 0% |
| Raw Q / K / V projections | 0.243992% / 0.237986% / 0.337856% | 0.244129% / 0.235977% / 0.335852% |
| Attention `to_out`, before gate1 | 0.234882% | 0.203929% |
| Post-attention residual | 0.238281% | 0.329206% |
| Norm2-modulated MLP input | 2.710809% | 2.833675% |
| MLP gate / up projections | 1.387420% / 1.496385% | 1.622878% / 1.931347% |
| SwiGLU / down projection | 1.454428% / 0.825618% | 2.348028% / 0.747446% |
| Post-block state | 0.331731% | 0.372024% |

The norm2 and later MLP gaps inherit an already-different attention
residual; none isolates a faulty norm2 or MLP kernel. A comparator initially
swapped the gate/up slices and falsely reported a 129.8% gate gap. The
corrected mapping follows the native shader's gate-first/up-second layout;
the packed buffer independently reconstructs its saved SwiGLU output at
5.81e-8 relative L2. Gate/up cosine checks also reject the swapped mapping.
The official post-RoPE Q/K reference remains CPU-derived, not directly
observed on MPS, and there is no official attention-context tap immediately
before `to_out`. This locates an operator *frontier*, not a unique kernel
or weight cause: Q8 representation, BF16-versus-F32 arithmetic, and backend
matmul behavior remain confounded. Nor does a call-0 block-0 discrepancy
establish which component caused the call-10-to-12 spatial hotspot or face
defects. The subsequent official raw-velocity capture and exact scheduler
replay resolve the call-10/11 direct term; matched-weight projection tests
remain the next discriminator between representation and execution paths.

The hash-gated comparator is
`/private/tmp/qwen21-block30-split-20260928/full-q8-block0/compare_full_q8_block0_official.py`
(SHA-256 `30f15ea66f5dedfe519011a8d1e2c0882d306e263057e1f0a2447b3862ba0dd0`);
its report is `operator_split_report.json` in the same directory (SHA-256
`2aa42c861628e70dd8dfb1b207e19c976e19489f7562618ff99337370eaaa7f7`).
The guarded runs exited zero with the 35% free-RAM floor, 24,576-MiB
process-tree RSS cap, timeout, and process-group containment intact.
Reproduce the CPU comparison with `python3` on the comparator path above;
refresh this evidence after official/native captures, model payload, Metal
source, BF16 runtime, conditioning, or scratch availability change.

### Official onset velocities: separating DiT from Euler (2026-09-28)

The pinned official BF16/MPS DiT was reloaded once, with the original
seed-7, 512px Qwen3-VL conditioning payload, 40-step schedule, and saved
incoming BF16 states. A call-0 `extract` prefill built the condition KV cache;
its raw velocity matched the saved official call-0 SHA-256 exactly. Two
`cached` forwards then measured **zero-based** calls 10 and 11 (saved
step-009 to step-010 and step-010 to step-011, respectively). The prior
section's notation means call 10 completes step 11 and call 11 completes
step 12: the saved files use zero-based filenames. Each official MPS
scheduler replay, with the appropriate isolated scheduler begin index,
matched its saved next latent **65,536/65,536 BF16 values**. The selected
velocity readback transfers the full BF16 transformer output to CPU before
slicing; an offset-view F32 readback disagreed at 65,454 elements in the
call-0 prefill and is not used as an oracle.

An independent hash-gated CPU comparison applied the native BF16
round-to-nearest-even Euler formula to the *captured official velocity* at
the same official input. At both calls it reproduced the saved official next
latent bit-for-bit. Swapping only the model's emitted velocity for the
captured native full-Q8/Metal F32 velocity, rounded to BF16 at the native
Euler boundary, then reproduced the full direct one-step term from the prior
decomposition. Only 7/65,536 and 5/65,536 native F32 velocity values at
calls 10/11 were already BF16-exact; retaining native F32 through the
product instead would yield 0.116888% / 0.108709% one-step gaps, not the
saved-native-path 0.116878% / 0.107540%. Thus the measured direct state
gap at these calls is due to a different emitted DiT velocity, **not** a
scheduler-only gap for these exact inputs. This does not establish why the
DiT emits a different velocity.

| Zero-based DiT call / completed step | Native-vs-official raw velocity relative L2, official velocity norm | Scheduler-only state gap | Velocity-swap state gap, official next-state norm | Post-hoc hotspot share of raw velocity squared error |
| --- | ---: | ---: | ---: | ---: |
| 10 / 11 | 1.255609% | 0% (bitwise) | 0.116878% | 13.076% |
| 11 / 12 | 0.951932% | 0% (bitwise) | 0.107540% | 1.494% |

The hotspot is the *post-hoc*, non-face 20-token region covering 1.953% of
image tokens. Its direct one-step squared-error shares are only 5.175% and
1.385% at these two calls. By contrast, at call 11 the earlier
state-transport term places 21.874% of its squared energy there and is
0.699382% of the next-state norm versus the 0.107540% direct DiT term.
This sharpens the finding: local DiT error is real, but the large
call-10-to-12 latent drift is predominantly propagation/amplification of
an already-shifted latent in this one trajectory. It is **not** an
eye-anatomy measurement or proof that the VAE received an out-of-support
input. Saved official conditioning means native Qwen3-VL quality is outside
this comparison. The full-Q8 block-0 Q/K/V split identifies an earlier
operator frontier, but connecting that specific boundary to the later
hotspot, and separating Q8 representation from BF16/F32 arithmetic and
backend implementation, still requires matched-weight interventions.

The guarded official capture script and report are under
`/private/tmp/qwen21-official-onset-velocities-20260928/` (SHA-256
`800dc5c2273ce218b6fd04b86fd52bddbf8856cb9a45b5d698073def8df51a00`
and `a7c5620622babb1fcf5c543d4800fe1134c258c26857dd29cbfe6f23034d4027`).
The independent comparator and report are under
`/private/tmp/qwen21-onset-20260928/` (SHA-256
`8239649d3d01f7c231b2b072dce457ec4d0d162e715fde3fcc549969ebe776a8`
and `e39d06f234b48e7d3ac0c51dcd67e05881faab4d01adcd340cde7db87b5ffb43`).
Controls expire if source weights, conditioning, schedule, BF16 runtime,
native Metal route, or saved scratch artifacts change. Neither a full
trajectory nor a decoded-image A/B was rerun in this slice.

### Sparse block-0 Q/K/V weight-versus-execution split (2026-09-28)

A CPU-only probe used the exact official BF16-widened modulated attention
input consumed by the native full-Q8 block-0 Q/K/V route. It selected seven
fixed joint-token rows: text 0/114/229 and image 230/758/811/1253. The
image positions include a center *proxy* and one post-hoc hotspot token;
image indices are offset by the 230 leading text tokens. Source BF16 shard,
full Q8 GGUF, official/native taps, mask, override-consumption proof, and
matrix layout are hash- or negative-control-gated. Both official and Q8
weights were multiplied by the *same* F32 input on the *same* CPU backend.
The wrong matrix orientation differs from the relevant captured tap by more
than 100% relative L2, whereas the selected dequantized-Q8 CPU output and
native Metal Q8 tap agree within about 0.0001% relative L2.

| Projection | CPU Q8-weight substitution vs CPU BF16-weight F32 output | CPU BF16-weight F32 vs official BF16/MPS tap | CPU dequant-Q8 F32 vs native Metal Q8 tap | Observed native Q8 vs official BF16/MPS tap |
| --- | ---: | ---: | ---: | ---: |
| Q | 0.175611% | 0.159989% | 0.000099% | 0.239672% |
| K | 0.176577% | 0.163396% | 0.000095% | 0.241529% |
| V | 0.309233% | 0.165307% | 0.000104% | 0.350058% |

Each cell is a vector relative-L2 on **these seven rows**, normalized by
the official MPS tap for a common scale. The official-weight CPU F32 result
becomes **bit-identical** to all sampled official MPS outputs after BF16 output
rounding; this is an observed sample property, not a general BF16-MPS GEMM
equivalence. Rounding the CPU Q8 output to BF16 does not close the gap:
Q/K/V remain 0.249424% / 0.252814% / 0.369436% from the official taps.
The three delta vectors (Q8-weight substitution, official output rounding,
CPU-to-Metal Q8 residual) exactly reconstruct the observed native-minus-
official delta on the sample; their norms are **not additive causal shares**.
Thus the sampled raw projection discrepancy is consistent with a substantial
Q8-weight substitution plus BF16 output-format difference, while the native
Q8 Metal projection arithmetic adds very little *on these rows*. This does
not prove the donor Q/K/V were quantized from the pinned BF16 matrices, a
full-tensor or later-step attribution, or a causal link to eyes, hotspot, or
VAE support. The call-10/11 matched-input intervention below tests whether
replacing only block-0 Q/K/V has a material terminal effect at the measured
onset; it does not run a complete trajectory or decoded-image A/B.

The CPU comparator, report, and sampled vectors are under
`/private/tmp/qwen21-block0-weight-vs-arithmetic-20260928/`; script SHA-256
`521d256dd0bb4ce6f09be348cd1327774be3a92de4f185eab461850eb841a6de`,
report SHA-256
`b066ef7328589812e54b8ef55267205d847cfcc0761c10310e11e5b98e937f78`,
and NPZ SHA-256
`1be326bf1a767c2147469c2969c2305721f7a36a23d55ff661421617f652de66`.
The guarded CPU-only, single-thread run exited zero below its 1.5-GB
post-run RSS threshold (observed ~1.00 GB). Wrong-hash and
wrong-orientation negative controls passed. Refresh if either model payload,
saved taps or input, mask/order,
modulation override, runtime arithmetic, or scratch artifact changes.

### Matched-input block-0 Q/K/V intervention at calls 10 and 11 (2026-09-28)

A scratch-only, one-forward Metal probe held the saved official BF16 latent,
official Qwen3-VL conditioning, schedule, and full-Q8 donor fixed at each
zero-based call. The Q8 no-op controls reproduced the earlier native velocity
files **bit-for-bit**: SHA-256 `cf040964...0bdc3d` at call 10 and
`5176ff28...cc959` at call 11. The probe captured the same block-0 modulated
attention input in each arm (identical 20,545,536-byte Float32 file and hash)
and rebuilt the prefix cache in a fresh process per arm. The treatment
replaced only block-0 Q/K/V with official BF16 weight values widened exactly
to Float32; all other block-0 weights were identity-checked. The earlier
call-0 sampled projection test supports the weight orientation, but there is
no official raw-Q/K/V teacher tap at calls 10/11.

| Call | Raw Q / K / V treatment-minus-Q8 rel-L2, normalized by Q8 tap | Q8 velocity rel-L2 to official | Treatment velocity rel-L2 to official | Q8 direct next-latent gap | Treatment direct next-latent gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10 | 0.143420% / 0.155463% / 0.293004% | 1.255609% | 1.254056% | 0.116878% | 0.116337% |
| 11 | 0.139149% / 0.153263% / 0.292894% | 0.951932% | 0.961180% | 0.107540% | 0.107928% |

The direct next-latent gaps apply the same BF16-rounding native Euler formula
to each arm's velocity at the *official* incoming state, then compare with
the saved official next state. Root independently recomputed those gaps and
the velocity/vector metrics from the raw files. At call 10, the treatment
reduces velocity squared error by only 0.2473%; at call 11 it increases it
by 1.9524%, with a treatment-delta cosine of -0.20954 toward the official
velocity. Therefore this particular block-0 Q/K/V intervention does not
explain the main same-input DiT velocity discrepancy at the measured onset.
It cannot rule out other block-0 operations, later blocks, Qwen3-VL drift,
or a spatially sensitive decoded-image effect. The 20-token face proxy and
post-hoc hotspot are not eye-quality or causal metrics.

This is deliberately a **mixed weight-and-execution-route** intervention:
the treatment's Float32 weights use Qwen35Metal F32 GEMV while the baseline
uses native Q8_0 projections. The small, non-monotone terminal response is
not a clean weight-only effect. The first default-sandbox launch could not
create a Metal device and produced no model output; the unchanged binary's
device-enabled retry passed the exact Q8 control before any treatment.
Each device-enabled forward ran under the 300-second, 32-GiB process-tree
guard. The probe binary/source/instrumented-Metal SHA-256 values are
`c479e58b...7e297` / `c47d12df...05459a` /
`cad06b88...8941`; the paired call-10/11 metric-report SHA-256 values are
`4e25caf8...15abf5d` / `eadcdb58...4b4fd0`. Scratch artifacts are under
`/private/tmp/qwen21-call10-matched-weight-20260928/`. Refresh after model,
conditioning, scheduler, source, compiler, Metal device/runtime, or saved
input/tap changes. The next useful discriminator is matched-state blockwise
capture/replay at this onset, followed by a complete trajectory and decoded
images only if a correction materially improves the terminal velocity.

### Call-10 full-Q8 latent-drift localization across all DiT blocks (2026-09-28)

At the measured onset (zero-based call 10), a pinned official BF16/MPS
`cached` forward and a full-Q8 native Metal forward consumed the same saved
official latent and Qwen3-VL conditioning. The official capture retained the
target-image hidden state immediately before block 0 and after each of the 32
blocks; the native capture copied the corresponding 1,024 target-token rows
within the same command buffer, without feeding observations back into the
forward. The official velocity matched the earlier capture and its Euler
replay matched the saved next latent 65,536/65,536 BF16 values. The native
baseline velocity matched its earlier no-tap control byte-for-byte. All
official BF16 dumps were checked as exact F32 widenings; all native dumps
were SHA-checked, finite, and full-Q8_0 across all six projection families
in every block.

The native pre-block target state differs from the official BF16-widened
state by 0.167342% relative L2, but this is almost entirely the output
representation boundary: after rounding the native F32 values once to BF16
round-to-nearest-even and widening, 4,194,190/4,194,304 values match the
official tensor exactly, leaving only 0.001177% relative L2. The first
material observed hidden-state discrepancy is **after block 0**. The following
values compare native F32 with the corresponding official BF16-widened state;
relative L2 uses the official state norm at each boundary, while RMSE keeps
the same elementwise scale across boundaries.

| Target-image boundary | Relative L2 gap | Absolute RMSE |
| --- | ---: | ---: |
| Before block 0 | 0.167342% | 0.001111 |
| After block 0 | 0.355676% | 0.025023 |
| After block 12 | 2.250187% | 0.139864 |
| After block 29 | 5.553507% | 0.315484 |
| After block 30 | 4.712782% | 0.389066 |
| After block 31 | 2.004610% | 0.442185 |

The relative percentage falls after block 29 because the official state RMS
grows from 5.681 at block 29 to 22.058 at block 31; the absolute error still
increases. The adjacent *error-vector* change is largest at blocks 30, 31,
and 29 (L2 480.12, 434.39, and 374.82 respectively), but these blocks
consume already-diverged inputs, so this does **not** rank their intrinsic
operator error. Rounding only each native block output to BF16 does not close
the gap: block-0 and block-29 relative L2 become 0.387136% and 5.555455%.
The terminal same-input DiT velocity gap is 1.255609% relative L2.

A separate single-variable intervention supplied the exact official
BF16-widened temporal features to the native forward. Its pre-block target
state was byte-identical to baseline, and its terminal velocity gap was
1.260615%, slightly *worse* than baseline; the squared velocity error rose
0.799%. Thus mismatched input Fourier timestep features are not the main
explanation for this call-10 velocity error. This is a bounded intervention,
not a general statement about timestep handling at other steps or prompts.

Together with the exact scheduler replay, these captures locate an observed
same-input divergence inside the DiT, beginning at or before its first block
and growing through the block stack; they reject a VAE-only origin for this
trajectory. They do **not** prove that the face defects are caused by a
particular block, that the final latent is outside the VAE's training support,
or that a Metal kernel is wrong. Q8 weight substitution and BF16-versus-F32
arithmetic remain confounded. The cached-prefix versus full-joint text route
was unresolved in this capture; the follow-on experiment below tests it at
call 10 and replays selected blocks from identical *consumed* inputs. The
target-only official capture in this paragraph cannot by itself provide the
full-joint predecessor states or modulation needed for that replay.

The scratch analyzer and report are
`/private/tmp/qwen21-call10-all32-20260928/analysis/analyze_call10_all32.py`
(SHA-256
`57f22877fa9a6ba1a284af04a5026cc1369f09fcca5ac28d77bbb675c7163246`)
and `call10_paired_analysis_rne_counts.json` (SHA-256
`3d07ec72a35f170a9fb355a4e80a78c532d931875d11402c7021c15ce706fc66`).
Its synthetic positive/BF16 tie-to-even and tampered-SHA negative tests
passed; the real run checked all 34 official and 33/34 native capture records.
The official, baseline, and time-intervention manifest SHA-256 values are
`957330fa0658bfe208b5919f6ac9356eeb7fbb92535a96e7d0ea79a5692abecb`,
`3ea0e25c4148bf293dda32e349c5058e0e52812b20798c271dc1917f05fa50ac`,
and `c02db824aaf432d09029ad32a8addedcdf1f7d6def79e3585d4aabff8c7ff033`.
Refresh after source/weights, conditioner, BF16 or Metal runtime, schedule,
saved artifacts, or diagnostic source changes; no end-to-end trajectory or
image-quality claim is promoted by this block trace.

### Call-10 full-joint route control and equal-input block replay (2026-09-28)

The official BF16/MPS DiT was rerun at zero-based call 10 without its prefix
cache, holding the saved official latent, conditioning, timestep, weights, and
output readback fixed. Its target velocity matched both the cached forward
and an unhooked noncached control **byte-for-byte** (65,536/65,536 BF16
values). A second, observational full-joint capture retained the 230 text
rows and 1,024 target-image rows before block 0 and after every block, plus
the exact BF16-widened time and modulation tensors. The target suffix matched
the earlier cached capture at **all 33 boundaries**: 138,412,032/138,412,032
BF16 values. Thus the official cached/full route is closed as an explanation
for the measured *target-state* gap at this call. This is not a claim that the
text-prefix states or other calls are identical. A direct offset-view-to-F32
MPS readback gave incorrect values; transferring the complete BF16 tensor to
CPU before slicing passed an offset-zero control and was used for every
admitted capture. The first hook-helper attempt produced no block output;
only the corrected, validated `retry1` capture is used here.

A scratch native full-Q8 Metal replay then fed each selected block its exact
official BF16 predecessor **full-joint** state, widened to F32, and the
official modulation. It did not feed a previous Q8 block's output to the
next selected block. The full-Q8 donor was SHA-checked and all 32 layers'
six projection families were asserted Q8_0. The block-0 repeat was bit-exact.
Root independently rehashed all six saved 20,545,536-byte native outputs and
recomputed the text, image, and joint metrics from the raw tensors. For image
rows, the matched-input local gap is much smaller than the gap in the ordinary
native full-stack forward:

| After block | Cumulative image rel-L2 | Equal-input local image rel-L2 | Prior-state/setup term rel-L2 | Equal-input local image RMSE |
| --- | ---: | ---: | ---: | ---: |
| 0 | 0.355676% | 0.343305% | 0.114539% | 0.024153 |
| 1 | 0.388854% | 0.226088% | 0.309607% | 0.017307 |
| 12 | 2.250187% | 0.431016% | 2.209737% | 0.026790 |
| 29 | 5.553507% | 0.491089% | 5.526691% | 0.027898 |
| 30 | 4.712782% | 0.488420% | 4.681694% | 0.040322 |
| 31 | 2.004610% | 0.373535% | 1.966848% | 0.082396 |

The third numeric column is the norm of the exact vector difference between
the ordinary native block output and the equal-input native block output,
divided by the same official output norm. The terms add as vectors, **not**
as the displayed L2 magnitudes. It includes preceding hidden-state drift
*and* the difference
between the native and injected-official modulation/setup routes; it is not
a pure input-Jacobian or causal attribution. At block 29, however, the
5.553507% cumulative gap versus 0.491089% local gap rules out treating that
block's equal-input discrepancy as the whole observed error. The direct
local image error remains below 0.5% relative L2 at all six selected blocks,
while its absolute RMSE rises to 0.082396 at block 31. Rounding only native
block outputs to BF16 does not close any of the six local gaps; their
relative-L2 values become 0.374467%, 0.268110%, 0.461605%, 0.516358%,
0.513701%, and 0.407863%, respectively.

This locates substantial within-stack accumulation by call 10 in addition to
the already measured between-diffusion-step feedback. It does **not** isolate
Q8 weight error from native F32-versus-official BF16 arithmetic, identify a
bad kernel, or prove which latent feature causes an eye defect. The same
pinned CPU/FP32 VAE still decodes different final latents differently;
neither this replay nor pixel differences measure whether a final latent is
outside the VAE training distribution. A useful next discriminator is a
matched-input *operator* tap at an early and a late block (Q/K/V, attention,
MLP, and residual/modulation boundaries), separating Q8 weight substitution
from arithmetic before any quality-policy or fusion change.

The official full-joint manifest SHA-256 is
`49370980cd2826b713b2f08fe5bcaeb2ca06ad1c76831e5dbab776addee6a58b`;
the native replay report SHA-256 is
`6ebcf6b90a8916fe9c467dcdc642a732ea59f7008fd4af9e0f553e9a9e6b3b65`.
The scratch runner/source and executed binary SHA-256 values are
`398eec0bea53504b49c6a4439613f85a2ac9a6cc3d50f7ed5773d3bea0627247`
and `6f94a271cef9b6ae17266a6dc6891f177926ea4fe8ac482e0bad6a97e4af10ab`.
Artifacts are under `/private/tmp/qwen21-call10-all32-20260928/official-full-joint/`
and `/private/tmp/qwen21-call10-matched-block-replay-20260928/`. A 60-second
quiet-host prelaunch guard exited 75 without launching the GPU; the one
successful correctness run exited zero under a 300-second, 32-GiB
process-tree guard and a 50% system-free-memory floor, with only the
benchmark-noise quiet requirement disabled. Refresh after changes to model
or conditioning payloads, Diffusers/native source, scheduler input, BF16 or
Metal semantics, or any saved scratch capture.

### Call-10 block-0 operator frontier on equal full-joint input (2026-09-28)

The first-block operator split used the same saved official BF16 input state
(widened exactly to F32 for native Metal), official modulation, full 230-row
text prefix and 1,024-row target image suffix, and the pinned full-Q8 donor.
The official noncached BF16/MPS forward retained its previous block-0 output
and terminal velocity **byte-for-byte** with passive hooks. The native Q8/Metal
block-0 output was bit-exact with and without its copy-only taps and on a
third repeat. The official and native reports have SHA-256 values
`cb2dce2d30fc140bdc66da036435d1e385e643c3d2768fea552ddea0274b883f`
and `4c2bc63ed8b73c9be08fc7faa1b08366d7077d79494becf0e0e161d2ebba4989`.
They are under `/private/tmp/qwen21-call10-op-tap-official-20260928/tap_run1/`
and `/private/tmp/qwen21-call10-op-tap-native-20260928/`, respectively.
These controls establish that the following comparisons observe the existing
routes rather than a changed attention processor or tap-dependent output.

| Matched block-0 boundary | Text relative L2 | Target-image relative L2 | Target-image RMSE |
| --- | ---: | ---: | ---: |
| LayerNorm-1 + modulation output / attention input | 0.312677% | 0.307104% | 0.002097 |
| Raw Q projection | 0.275226% | 0.245395% | 0.020098 |
| Raw K projection | 0.309767% | 0.257086% | 0.020021 |
| Raw V projection | 0.414948% | 0.377128% | 0.012031 |
| Attention output before projection | 0.924588% | 0.994056% | 0.001962 |
| Attention output after projection | 0.341333% | 0.199159% | 0.012997 |
| Modulated MLP input | 0.615365% | 0.690595% | 0.000193 |
| MLP output | 0.251810% | 0.381326% | 0.002104 |
| Block output | 0.255690% | 0.343305% | 0.024153 |

All percentages divide by the official tensor norm at their **own** boundary;
they cannot be added or compared as causal contributions. The earliest matched
nonzero output in this equal-input block is the fused native LayerNorm-1 plus
modulation result, before Q/K/V projections. A CPU F32 recomputation of
LayerNorm-1 plus scale from the exact teacher block input and modulation
matches the native Metal output within **0.00000664%** relative L2 on target
rows. The official modulated output is reconstructed **exactly at all
4,194,304 target elements** from its observed BF16 LayerNorm output by BF16
round-to-nearest-even of `1 + scale`, then BF16 rounding of the product.
Starting from the CPU/native F32 formula, successive hybrids using the
observed official LayerNorm output, then BF16-rounded scale, then BF16-rounded
product have target relative-L2 gaps to the official output of 0.307104%,
0.244607%, 0.165229%, and 0%. These are *non-additive vector magnitudes*;
the official MPS LayerNorm output also differs from an independent CPU BF16
LayerNorm at about 0.197395% relative L2. This localizes the first discrepancy
to precision/backend staging at normalization and modulation, not to a
demonstrated error in the native fused kernel formula.

The native post-RoPE Q/K taps are **not** compared with the official pre-RoPE
Q/K taps; those are different boundaries. The attention and MLP differences
include inherited upstream error, Q8 weight substitution, and BF16/F32
arithmetic. In particular, the 0.994056% attention-output ratio has a small
0.001962 absolute RMSE and does not by itself establish attention as the main
cause of the final latent or face defect. This is one zero-based diffusion
call (10), one block, one pinned prompt/seed and 512px trajectory. The
equal-input, no-op-controlled block intervention is reported below; the
terminal-velocity and decoded-image consequences remain open. Recheck after
changing the donor, conditioning, Diffusers/native source, BF16/Metal runtime,
or any saved tap artifact.

### Call-10 block-0 modulated-input intervention (2026-09-28)

A scratch-only full-Q8 Metal replay now performs that first causal test at the
same official call-10 full-joint input. Immediately after the native fused
LayerNorm-1/modulation kernel and before Q/K/V, it copies the **exact official
BF16-to-F32-widened** 1,254-by-4,096 modulated attention input into the native
attention-input buffer. It does not replace the native gate-1 buffer, Q8
weights, attention/MLP operators, or any later block. The source was limited
to a one-block replay and did not change repository production code.

The donor, 33 teacher states, official injection file, and pre-block state
passed shape, finite-value, byte-count, and SHA-256 preflight. The current
native baseline reproduced the previously pinned block output SHA-256
`cb6279ab6576458c7d67727bafc809d784f50dc1b966c1587b6c799b2c8683b2`;
injecting its own saved input was bit-exact to that
baseline; the official injected attention-input tap matched the teacher F32
file SHA-256
`3c5e57474287de70a1732c7a9567db01bde28049621a56cd5762cfec0f881222`
exactly;
and the injected block output repeated bit-for-bit. All 14 injected operator
taps were finite. The initial sandboxed attempt could not create a Metal
device and produced no block result; the separately pinned device-enabled
retry completed on the M2 Max.

| Matched target-image boundary | Native baseline relative L2 | Official-input injection relative L2 |
| --- | ---: | ---: |
| Raw Q, before RoPE | 0.245395% | 0.217448% |
| Raw K, before RoPE | 0.257086% | 0.224119% |
| Raw V | 0.377128% | 0.333655% |
| Attention output before projection | 0.994056% | 0.967274% |
| Attention output after projection | 0.199159% | 0.187117% |
| Modulated MLP input | 0.690595% | 0.671047% |
| MLP output | 0.381326% | 0.380913% |
| Block-0 output | 0.343305% | 0.312606% |

Root independently recomputed the table from SHA-checked raw arrays. The
target-image block-output RMSE fell from 0.024153 to 0.021993, or **17.085%
less squared error** at this boundary; the text-prefix output changed much
less (0.255690% to 0.255090% relative L2). Therefore the modulated attention
input contributes causally to the local image-row block-0 discrepancy, but
does not account for the remaining 0.312606% output gap. The smaller
downstream MLP-output response does not uniquely assign that residual to
weights, gate-1, MLP, or backend arithmetic. Percentages at different
boundaries have different denominators and are not additive causal shares.
No full-DiT velocity, accumulated latent, VAE-support, eye-quality, or final
image improvement follows from this one-block replay. The no-op-controlled
full-DiT call-10 velocity replay with this *same* block-0 intervention follows
below; a production precision change still requires a paired trajectory and
decoded-image A/B.

The completed retry report SHA-256 is
`3c435b7fe71b39dc9ac133f100312bfa111632fdb8debfd6393f6916c258f7e0`;
its CPU preflight and runner SHA-256 values are
`38585b076f544975cad62fb26fe77125b0eefbb5ac494ba1fd100a5e945c482b`
and `01e4e8ea66acb6b7350ca7c9e68db49f0dbb04aae783e3260610fedf17000fc4`.
All files are under
`/private/tmp/qwen21-call10-modulation-injection-20260928/retry1/`.
Refresh after changes to the donor, conditioning, official/native captures,
Diffusers/native source, BF16/Metal runtime, or scratch runner.

### Call-10 block-0 intervention through the DiT suffix (2026-09-28)

A scratch-only full-Q8 Metal A/B continued the two saved block-0 outputs through
the same 31 later blocks and final head. Both arms used the same official
call-10 modulation projection, token layout, and final scales reconstructed
once from the exact-widened official `temb` and native BF16 `norm_out.linear`.
The official final-scale tensor was not captured, so error versus the official
velocity is **not** an exact end-to-end parity measurement. The block-0 seeds
were generated by the earlier retry1 instrumentation overlay; the suffix
itself compiled from the SHA-pinned repository-only source at
`49fac7c92fb45dc5ec4ea9e9a0569b2e9029c601`. The seed lineage is not
retroactively a stock-repository run. A separately loaded baseline repeat
produced bit-exact full-joint and target-velocity files before the single
injected arm ran. The injected arm was not repeated or order-counterbalanced.

| Target-image result, 65,536 values | Baseline A | Injected B |
| --- | ---: | ---: |
| Call-10 velocity relative L2 to official BF16 | 1.004713% | 1.001539% |
| Call-10 velocity absolute RMSE | 0.01410030 | 0.01405576 |
| Next BF16 latent relative L2 to saved official step | 0.108470% | 0.108480% |
| Next BF16 latent absolute RMSE | 0.000904603 | 0.000904686 |

Root and a separate read-only agent independently recalculated these values
from raw output files. The velocity squared error decreased by **0.630735%**
(SSE `13.0297676` to `12.9475843`), much less than the local block-0
improvement of 17.085%. The velocity correction was only 4.570% of the
baseline velocity-error norm and had cosine 0.0919 with the direction toward
the official velocity. For the next-state comparison, the pinned official
BF16 input and velocity with `dt = -0.018813252449035645`, BF16-RNE velocity,
BF16-RNE product, F32 addition, and BF16-RNE state reproduced the saved
official next latent **65,536/65,536** values exactly. Applying this same
scheduler arithmetic to A and B reversed the tiny ranking: injected next-state
squared error increased by **0.018343%** (SSE `0.053628542` to
`0.053638379`). A and B differed at 512 BF16 next-state values. B had 22
fewer unequal values than A against the official state, but the magnitude-
weighted error was slightly worse. Thus a small velocity proxy gain does not
survive as a next-latent L2 gain on this fixed call-10 fixture.

This rejects promoting the isolated modulated-input precision change from this
experiment. It does not show that the normalization difference is irrelevant
at other calls, or determine eye quality, full-trajectory behavior, or VAE
training-support membership. The report's inherited `scope` string still says
"CPU preflight" despite its `status=complete`; the GPU result is anchored by
the A/A bit-exact output hashes, raw A/B arrays, and independent recalculation,
not that stale string. The retry4 run report, CPU preflight, and runner SHA-256
values are respectively
`dc61f028c69720b11ba6472deda8f4dfa2e02d907946d67932e202156225b39e`,
`2946e6f099cdf45f298f793ac026242c142abae07a940a6807300ce76015b09d`,
and `1ecd01c4f5e319aa61091237f27a7c0b152610e31f5bc7d85539948b54598662`.
Raw files are under
`/private/tmp/qwen21-call10-modulation-suffix-20260928/retry4/` and may expire.
Next discriminate larger downstream error sources with equal-input projection-
family swaps, then require a matched full trajectory and decoded-image A/B
before changing production precision. Refresh this evidence after donor,
conditioning, official captures, source, BF16 scheduler/Metal runtime, or
scratch-runner changes.

### Call-10 upstream-state rescue and exact-input output-head probe (2026-09-28)

The prior block-0 intervention did not improve the next BF16 latent. A new
scratch-only, SHA-gated Metal experiment instead asks whether the terminal
call-10 discrepancy is already carried in the 31-block input to the final
block. It uses the same official full-joint pre-block-0 BF16 state, saved
official conditioning, Q8 donor, token layout, modulation, and *captured exact
official MPS BF16* final norm scale rows for every arm. The reference Euler
calculation matches all 65,536 saved official next-latent BF16 values. Arm A
runs native Q8 blocks 0–31; A/A repeats that route bit-for-bit; the rescue arm
replaces only the input to native block 31 with the official post-block-30
BF16 state, then uses the same native block 31 and output head. This is a
controlled state-boundary substitution, not a candidate runtime fix.

| Target-image call-10 boundary | A: native blocks 0–31 | Official post-30 state + native block 31 |
| --- | ---: | ---: |
| Velocity relative L2 to official | 1.004713% | 0.308901% |
| Velocity RMSE | 0.01410030 | 0.00433517 |
| Next BF16 latent relative L2 to official | 0.108470% | 0.056747% |
| Next BF16 latent RMSE | 0.000904603 | 0.000473251 |

An independent recount checked the report's raw output hashes and error ratios.
The rescue removes 90.547% of A's velocity squared error and 72.630% of its
next-state squared error on this fixed input. The A/A velocity and next-state
files are byte-identical. This strongly suggests that a substantial sampled
terminal error is already transported in the DiT hidden state *before* block
31; the observed latent gap itself exists before VAE decoding and is not
created solely by the final output projection. This does not
allocate error to particular preceding blocks or prove the rescue improves a
40-step trajectory or decoded face. The upstream 0–30 run and isolated
block-31 run have different call topology; a native-state split/no-op control
is still desirable before a stronger causal share claim.

An independent scratch Metal probe feeds the **exact official MPS BF16
pre-`proj_out` tensor**, widened without numerical change to the native F32
API, through the native BF16 `proj_out` weights twice. The repeats match
bit-for-bit. Against the official BF16 terminal velocity, 65,513 of 65,536
target values match after BF16-RNE; the target relative L2 gap is 0.006001%
(23 unequal values). Thus the output projection has a small nonzero
exact-input backend gap on this fixture, not a demonstrated 0.309% residual
by itself. The final norm is isolated below; block 31 still needs a native
split/no-op control for stronger attribution.
The head-only comparison does not bound the head's behavior under a drifted
input.

A CPU-only final-norm audit used exact official post-block-31 BF16 hidden
state and the exact selected BF16 per-token scales. On target tokens, the
native-style F32 fused LayerNorm/scale formula rounded only at output differs
from the official BF16 `pre_proj_out` tensor by 0.309656% relative L2;
rounding at the official BF16 LayerNorm and `1 + scale` stage boundaries
reduces that comparison to 0.182975%. These percentages are for the 4,194,304
pre-projection hidden values, **not** the 65,536 terminal velocity values.
CPU LayerNorm reductions need not match MPS or Metal bit-for-bit. This makes
final-norm staging a plausible remaining source. On the exact official
pre-head input, the native projection changes only one of the 65,536 BF16
next-latent values after the pinned Euler step. As a positive control, a
separate MPS BF16 replay of the pinned
`LayerNorm(hidden, eps=1e-6) * (1 + selected_scale)` from the exact official
post-block-31 state reproduces the official `pre_proj_out` capture **all
5,136,384 BF16 values byte-for-byte** (including all 4,194,304 target-row
values). Thus the selected scale/layout and captured official boundary are
consistent; the CPU BF16 residual is a backend reduction difference, not a
teacher-capture discrepancy. The standalone MPS replay manifest and script
SHA-256 values are
`1546e28c94b8755f9b501c5206a4d0818194b3b047ce019fba2e31e835896007`
and `cbe28130d033f7fd81784d3aa6aa3895e544e9fe1586c0c8f6aec094c3b44bba`.

The two CPU-derived final-norm candidates were then fed, without rerunning
any transformer block, to the same native Metal BF16 `proj_out` twice per
arm; each A/A pair was bit-exact. Against official call-10 BF16 velocity,
the F32-unfused candidate has 0.223499% relative L2 (RMSE 0.00313662;
21,845/65,536 unequal BF16 values), while BF16-staged has 0.191439%
(RMSE 0.00268669; 16,006 unequal). After the *exact* saved BF16 Euler step,
their next-latent gaps are 0.038683% (1,409 unequal values) and 0.035144%
(938 unequal), respectively; the official velocity reconstructs the saved
next latent byte-for-byte. These candidates are closer than the rescued
native-block-31 result (0.308901% velocity, 0.056747% next latent), but do
not isolate a production fix: CPU LayerNorm reduction differs from the
byte-exact MPS replay, and neither candidate runs the actual native Metal
final-norm kernel. The exact official pre-head input remains the relevant
projection-only floor on this fixture. The candidate-probe manifest and
runner SHA-256 values are
`20f5a6c2bce117daf35f532ab7c11179b8adc6458d9978c0c7a6f3d05bb9cece`
and `157ccc5cacfd0e46c1df90d28a76e31691d6be83031922e52dbc12d740eb1b84`.

At this stage the saved native full-joint post-block-30 state was absent, so
the upstream rescue lacked an exact native split/no-op topology control;
the follow-up below closes that confound on the pinned call. A separate
exact-input native tap was run with the **production
`qi21_final_layernorm_scale` kernel** and launch geometry on exact official
post-block-31 BF16 hidden state and exact selected BF16 scale, both widened
to F32. It reruns neither DiT blocks nor VAE. Two kernel repeats and two
native BF16 `proj_out` repeats are byte-identical. The native pre-projection
F32 result is within 0.00000655% relative L2 of the independent CPU F32
fused calculation, but differs from the official pre-projection BF16-widened
target tensor by 0.270371% relative L2 (0.309656% after BF16-RNE). On that
exact official post-block-31 state, the native norm plus native projection
produces a BF16 terminal velocity gap of **0.223499%** (21,846 unequal
values), and its exact BF16 Euler next latent differs by **0.038683%**
(1,409 unequal values). By contrast, changing only the pre-projection input
to exact official BF16 values while keeping the same native projection gives
0.006001% velocity and 0.003659% next-latent gaps (23 and one unequal
values). The BF16 velocity difference *between those two native-head inputs*
is 0.223467% relative L2, so final-norm arithmetic/staging is a measured
same-state head-parity source, not merely a CPU hypothesis. It does not prove
that official BF16 staging improves decoded quality: no native precision
change or full denoising trajectory was tested. The scratch tap separates
norm and projection with a readback between command buffers, rather than
reproducing the fused production command buffer. Its runner and manifest
SHA-256 values are
`8a7de366da3faee2e4b5f9c03988e0351634ba47743f3567384d088fa7ce1585`
and `e973085a2879c8407a7c929804c3a04b863c85c1a5d98f7ba220c0b331811677`.

An independent SHA-checked spatial recount mapped the 32x32x64 row-major
latent to the 512x512 official decode. The two approximate face boxes cover
45/1,024 tokens (4.395%). They contain 4.554% of A's next-latent squared
error and 4.697% of the rescue's net squared-error reduction; 41 of the 45
tokens improve. The per-token reduction is only 1.072 times the non-face
rate, and the face-box result ranks at the 61.1 percentile among 392,721
same-shape disjoint non-face control-box pairs. The ten largest A next-state
token errors all lie outside those face boxes. This one-step rescue therefore
does not show persuasive face-specific latent concentration and cannot prove
the cause of visible eye defects. The selected boxes are approximate and
do not segment actual eyes; a multi-call segmentation-controlled audit would
be needed to revisit that question.

The rescue report SHA-256 is
`c486b913d53239fc374873b8cfcd92c0ba12453416e0c978562ed8ba0cab3d50`;
the head-only manifest and runner SHA-256 values are
`47a89ae2ce3811515f8ce46c2db41bc8065d3f04b218ba9a5cd59ef789748e92`
and `8b0530ddf12b87d1da275f3397dabc7b8bb9b2f751f7a3a8e661ca71c646693b`.
Scratch inputs and outputs are under
`/private/tmp/qwen21-call10-boundary-rescue-20260928/` and
`/private/tmp/qwen21-call10-head-tap-20260928/`. They may expire. Recheck
after model, source, official capture, BF16/Metal, scheduler, or scratch-runner
changes.

### Call-10 split-topology control and post-block-30 text/image state split (2026-09-28)

A scratch-only, SHA-gated full-Q8 Metal replay closed the previous rescue's
call-topology confound on the same fixed official call-10 latent, full-joint
pre-block state, conditioning, modulation, and captured BF16 final scales.
It first ran native blocks 0–31 plus the head twice, then ran blocks 0–30
without the head, serialized their full 1,254-by-4,096 Float32 hidden state,
reloaded it bit-exactly, and ran block 31 plus the same head. The two
unsplit outputs, the split output, and the preceding rescue baseline all
have the identical target-velocity SHA-256
`0344ba596ca42d40c22183e2ac8d7ed645ba5ab05c56e2bcb8ee11843b68a51e`.
The official-post-30 substitution also reproduced the preceding rescue
velocity SHA-256
`6603936b9371485e2529188db6f6eadd48737234833e0b15b83c9710747e64d4`.
The native post-30 checkpoint SHA-256 is
`6a6e8aab42e8884885c1dc2d8375a99bf16084fdcdd16d291e2e5f26c6b0fc10`.
Thus splitting and host save/reload do not account for the observed rescue
on this pinned fixture.

With that no-op established, a 2-by-2 intervention supplied native or
official post-block-30 rows separately for the 230 text tokens and 1,024
target-image tokens. Every arm ran the same native Q8 block 31 and head;
the shared official BF16 Euler update generated the next-state comparisons.

| Post-30 text rows | Post-30 image rows | Velocity rel-L2 to official | Next BF16 latent rel-L2 to official |
| --- | --- | ---: | ---: |
| Native | Native | 1.004713% | 0.108470% |
| Official | Native | 1.002718% | 0.108322% |
| Native | Official | 0.310462% | 0.056765% |
| Official | Official | 0.308901% | 0.056747% |

Root independently rehashed all six velocity and six next-latent files and
recomputed each relative L2 from the raw arrays against the captured official
BF16 velocity and saved next latent. Replacing only the image rows removes
90.452% of baseline velocity squared error on this one call, nearly the
90.547% removed by replacing both row groups; replacing only text rows
removes 0.397%. These are **conditional intervention results**, not additive
causal shares. The image-row state gap after block 30 is 4.442% relative to
the official image rows, versus 1.573% for text rows; the denominators differ.
The experiment establishes that most of this measured terminal discrepancy
is transported through the target-image hidden state at the post-30 boundary,
not an artifact of splitting the native call or a dominant text-row effect
at that boundary. It does not identify which earlier block, weight family,
or arithmetic boundary created the image-state drift, nor establish an
eye-specific, VAE-support, full-trajectory, or decoded-quality benefit.

The completed Metal report and scratch runner are
`/private/tmp/qwen21-call10-split-control-20260928/main_results_retry2.json`
(SHA-256
`63b87ad72ae0257cf27d5fc3d8e95f03672f4d413da6f75c166756a6b37be4de`)
and `split_control.cr` (SHA-256
`c67d75a32d0bf908e198adf24be33718d7f4ed84ca74b14f8efb4978b7178d82`).
CPU preflight checked the pinned source/kernel/bridge, donor, official
states and BF16 widenings, conditioning, scales, and prior rescue outputs.
The default-sandbox attempt stopped before model output because it could
not create a Metal device; the unchanged bounded retry on Apple M2 Max
completed. Scratch artifacts may expire. Refresh this result after source,
compiler/device/runtime, donor, conditioning, scheduler, saved input/tap,
or diagnostic-runner changes. A next discriminating probe should inject
official image rows at selected earlier block boundaries under a matched
split/no-op control, then require a full 40-step decoded A/B before a
production precision change.

### Call-10 image-state drift across selected DiT boundaries (2026-09-28)

A follow-up scratch-only full-Q8 Metal replay used the same official
full-joint pre-block-0 input, conditioning, modulation, final scales, and
call-10 teacher output as the split control above. The official MPS capture
contains full 230-text/1,024-image post-block states at all 32 boundaries;
this bounded probe selected blocks 0, 12, and 29. For each, the native prefix
produced a Float32 checkpoint that survived a bit-exact host round trip.
The native suffix from the unchanged checkpoint reproduced the unsplit
baseline velocity and next latent *byte-for-byte* at all three boundaries;
the unsplit A/A was also exact. Only then did the treatment replace the
target-image rows with the exact BF16-widened official state, leave native
text rows in place, and run the same native suffix and head.

| Image-row source at boundary | Velocity rel-L2 to official | Next BF16 latent rel-L2 | Baseline velocity squared error removed |
| --- | ---: | ---: | ---: |
| Native throughout | 1.004713% | 0.108470% | 0% |
| Official after block 0 | 0.942125% | 0.104182% | 12.071% |
| Official after block 12 | 0.666389% | 0.084176% | 56.008% |
| Official after block 29 | 0.324285% | 0.058132% | 89.582% |
| Official after block 30 (preceding control) | 0.310462% | 0.056765% | 90.452% |

The native-versus-official image-state relative L2 at the three newly
sampled boundaries was 0.343305%, 2.227963%, and 5.325171%, respectively;
these compare states produced by this matched full-joint replay. Root
independently rehashed and recomputed every saved velocity/next-latent arm,
the three native checkpoints, and the text/image state gaps from raw arrays;
all matched the report, and every native split no-op was byte-exact.
The first-block image-state discrepancy is measurable, but replacing it
alone recovers little of the terminal velocity error. A later replacement
has much more leverage because it removes the *accumulated* difference by
that boundary. It cannot distinguish new error created by blocks 1–29 from
amplification or transformation of earlier errors, nor assign a faulty
block, Q8 weight family, Metal kernel, or BF16/F32 boundary. The three
selected points do not imply monotonic behavior at unsampled boundaries.
No 40-step or decoded-eye improvement was tested.

The bounded run took 246.83 seconds on Apple M2 Max after the default
sandbox stopped before model output at Metal device creation. The completed
report, preflight, and runner are under
`/private/tmp/qwen21-call10-drift-source-20260928/`, with SHA-256 values
`e444672b16962f9088786fc9d10d335eaf1a8669737105a73a310e9dced7f886`,
`cfdb9366a46d4d0771a826ba79236f4f19523d9e60c606adb62a282f7e5604ce`,
and `1a49d430250200d9497bf9b1d13e2800e95ba087712850b707f935f932cbf328`.
The report records exact source/kernel/bridge/model/input/tap pins and the
launch command. Scratch may expire; refresh after source, compiler/device,
Q8 donor, official capture, conditioning, BF16 scheduler, or runner changes.
A useful next discriminator is an equal-input operator-level replay in an
early and a middle block that separately changes Q8 weights and precision
staging, followed by a complete trajectory and decoded A/B before
production promotion.

### Fixed-VAE face-region latent counterfactual (2026-09-28)

To test whether the matched final-latent difference actually drives the
visible face difference, a CPU/Float32 replay held the pinned Qwen-Image 2.1
VAE, its normalization, and decoding code fixed. The two endpoints were the
same official and full-Q8 40-step latents and independently saved decoder
images used above. The 512x512 face pixel ROI was `[320,150,380,219)`;
its coarse 32x32 latent-grid cover was `x=[20,24), y=[9,14)` (20 tokens).
A one-token halo was `x=[19,25), y=[8,15)` (42 tokens). Each treatment
started with official latents and copied full-Q8 values either inside or
outside one mask. The official/full-Q8 decoder endpoints were pixel-exact
against saved oracles, and all-off/all-on latent-mask controls were exact.

| Full-Q8 final-latent residual supplied to the fixed VAE | Face RGB RMSE versus official (0–255) |
| --- | ---: |
| All tokens | 6.391382 |
| Face core only (20 tokens) | 6.262167 |
| Outside face core only | 1.837282 |
| Face halo only (42 tokens) | 6.349274 |
| Outside face halo only | 0.624513 |

The core and halo contain just 0.272560% and 0.782783%, respectively, of
the *global squared final-latent residual*, yet their separate transplants
produce nearly the full face-ROI pixel RMSE. This establishes that spatially
local final-latent drift is sufficient to produce most of this measured face
difference through an unchanged VAE on this single fixture. It does **not**
prove that the VAE is off its training manifold, that it is unusually
sensitive, that the eyes specifically account for the ROI metric, or that
these artificial hybrid latents are valid diffusion trajectories. RMSE arms
are not additive through the nonlinear decoder. The mask is a coarse
pixel-to-latent mapping, not a receptive-field proof; one prompt/seed and
one ROI cannot establish general image-quality behavior.

The already-pinned full-Q8 trajectory report shows that the same core's
latent-space residual begins after the **first** DiT/Euler step, rather than
appearing abruptly at decode: its local relative L2 to the same-step
official latent is 0.108206% at step 1, 0.394316% at step 10, 1.052098% at
step 20, and 3.810557% at step 40. Both this local relative L2 and the
local absolute RMSE increase at every saved step (checked across all 40
entries). That locates onset and accumulation in the generated latent
trajectory; it still does not assign the drift to a particular DiT operator,
nor turn intermediate latent distance into an eye-quality score.

The completed report and six decoded PNGs are under
`/private/tmp/qwen21-vae-face-attribution-20260928/`. Report SHA-256:
`8ae6fe2f355b658618f1ca3290c6502c4cefb624576bb999c97f5851b514d5af`;
runner SHA-256:
`96d29321fc76bfa8c6fb93d531f69f48d10c7c6ef84b35aba0e7c9da1b66b48c`.
The report pins latent manifests/payloads, VAE config/weights, Diffusers
source commit `8b3c707ebd3ec4881f4190cf42931da07eaf3b65`, exact oracle
PNGs, and CPU/Float32 runtime. Root independently recomputed the face RGB
metrics from raw PNGs, checked output hashes, mask coordinates/complements,
and latent residual-energy fractions. Scratch may expire; refresh after
latent trajectory, decoder/model/source/runtime, ROI/mask, or metric changes.
The next causal question is which DiT operator/precision boundary introduces
the local final-latent error, followed by a matched full-trajectory decoded
intervention before any production change.

### Call-10 face-token DiT velocity versus BF16 Euler (2026-09-28)

A CPU-only saved-artifact replay narrowed one generated-latent boundary
without another GPU run. At zero-based call 10, both paths start from the
*same official* BF16 input latent; the native full-Q8 DiT velocity is
compared with the saved official BF16 velocity before either is consumed by
the pinned Euler/BF16 scheduler. The 20-token face core is
`x=[20,24), y=[9,14)` (1,280 channel values). Official 40-step snapshots
`step-009` and `step-010` exactly match the separately saved call-10 input
and teacher next latent. Native A/A velocity and next-state controls, and
the native post-block-30 split/no-op, are byte-exact.

| Same official call-10 input | Face-core relative L2 to official | Global relative L2 to official |
| --- | ---: | ---: |
| DiT velocity before Euler, native F32 vs official BF16-widened | 1.447204% | 1.004713% |
| Next latent after pinned Euler and BF16 staging | 0.111110% | 0.108470% |

The face core holds 3.982457% of the global squared *velocity* residual at
this call, compared with 1.953125% of the latent-grid tokens. The saved
next-latent face core has 236/1,280 BF16 mismatches. Root independently
recomputed both rows of metrics from the raw files and separately replayed
BF16 rounding of velocity, timestep product, and next state: the predicted
official and native next-latent bytes matched their saved outputs exactly
at all 65,536 values, including hashes
`7287f0254b1fd3e95ddcd947c332e4d931aae936c775015e370a7049dacbc058`
and `2d9c23fc05e9960d4d937efda72b622b207cfe657ed69e74adce1724f2865594`.
Using an F32 timestep product and only final BF16 rounding misses 2,650
official and 2,899 native values; BF16-product staging is needed to
reproduce these saved outputs. The generic pinned Diffusers Euler expression
does not independently certify the MPS intermediate dtype, and this exact
replay does not establish a unique internal implementation.
Thus the local next-latent drift is already present in the DiT velocity on
this exact same-input call; an additional scheduler or serialization error
is not required to explain it. This is not the actual full-Q8 step-11
trajectory state, whose call-10 input already contains preceding drift, and
it does not identify an operator or quantify decoded eye quality.

The pinned CPU analysis and report are under
`/private/tmp/qwen21-face-step-boundary-20260928/`, runner SHA-256
`b9bee62a2e146e0540b6e3b7a157adf7b1ff2a51d230312ad18d90c51a3632a6`,
report SHA-256
`4cc9137d1be3a91ed16dae03e47c46d0f36d1ece44d620ab80623151c0c7640c`.
The report records file and source hashes, BF16/Euler semantics, the exact
face-token mask, and the saved call-10/trajectory alignment. Scratch may
expire; refresh after model/conditioning/scheduler/code/BF16 semantics,
saved artifact, or ROI changes. The next discriminator is the pinned
equal-input DiT operator route, followed by a full-trajectory intervention
before any quality claim.

### Call-10 block-29 gate/up fixed-input discriminator (2026-09-28)

An instrumented, no-op-checked native replay began block 29 at the exact
official post-block-28 call-10 state widened from BF16 to F32. It captured
the native block-29 MLP input after native attention, residual,
normalization, and modulation, and the production Metal Q8_0 gate/up
projection output. This MLP input is **not** an official MPS tap. The
instrumented and uninstrumented block outputs were byte-identical.

The exact official BF16 gate and up weight payloads re-encoded byte-for-byte
to the fused Q8_0 donor tensor, including each half separately. On the same
frozen native MLP input, full 1,254-row single-thread F32 GEMMs compared
(a) official BF16 weights widened to F32, (b) the donor Q8_0 weights
dequantized to F32, and (c) the captured production Metal Q8 output.
Only after each full GEMM were image and face rows selected for metrics.

| Gate/up comparison | Joint relative L2 | Face-20 relative L2 |
| --- | ---: | ---: |
| Q8-dequant F32 versus original BF16-weight F32 | 0.363279% | 0.337199% |
| Production Metal Q8 versus Q8-dequant F32 | 0.000026527% | 0.000024900% |

Root independently recomputed both face-row comparisons from the saved
native tap and original/Q8 weights. BF16-rounding the captured input before
the original-weight GEMM changes the face output by 0.097090% relative L2;
BF16-rounding the production output changes it by 0.165611%. These are
separate controls, not additive error terms. The official MPS BF16 gate/up
accumulation was **not** captured, so the original-weight F32 arm is not an
official operator-output oracle. The separate full block-29 image-output
gap versus official MPS was 0.491089% relative L2; this operator-only test
does not assign that gap, the final velocity, the 40-step trajectory, or
decoded face quality to gate/up quantization. A no-op-guarded gate/up
intervention tested its effect at the block output.

The no-op-guarded scratch-only splice then replaced **only** this gate/up
projection output with the full 1,254-row original-BF16-weight F32 GEMM
result on the same native MLP input; the rest of block 29 stayed native.
The unspliced baseline reproduced the preceding replay, the live input
and Q8 gate/up taps were identical in every arm, and writing back the live
native gate/up result was byte-exact at the block output. Relative L2 to
the official MPS block-29 output changed from 0.491089% to 0.474352%
across image rows and from 0.467986% to 0.451475% in the face core.
This removed 6.700072% and 6.931958% of the respective *squared block-output
errors* (3.119477% over all joint rows). Root independently recomputed
all three fractions and the no-op from raw saved states. Thus a selective
gate/up weight/precision correction contributes to the local block-output gap
in this fixture, but most of that gap remains. The substitute was a CPU
F32 GEMM using original BF16 payloads, **not** an official MPS BF16 gate/up
capture. No terminal DiT velocity, scheduler step, complete 40-step
trajectory, decoded eye, or VAE-manifold effect was measured.

The fixed-input report, splice report, analysis/emitter script, and pinned
CPU reference are under `/private/tmp/qwen21-dit-operator-cause-20260928/`.
Fixed-input report SHA-256:
`e17521e5c51ddab47f2a533339453d0c60759ac331a9c4af937904c3d82f8e19`;
splice report SHA-256:
`d68fc63eaba7df8cf54b424b85c64e3eecd6bf69787ded058d8e1fff92019ab2`;
current analysis/emitter script SHA-256:
`ab0956a4bb0346a3f2ff141a8e7f9d5b4e50979922b4192808e39c9b2123378a`;
CPU reference SHA-256:
`85cc7b4af41e99755c063a891b18c76624865276e77f2510b401ed634d7eed47`.
The reports separately hash native taps, runner/source, model payloads,
official teacher captures, and saved block outputs. Scratch may expire;
refresh after model payload, quantizer, source/kernel, device,
call-10 official capture, or MLP input changes. The next discriminator
must test whether a selective higher-precision path also lowers final
velocity, next latent, and decoded face error on matched full trajectories
before a production precision/performance change.

### Call-10 block-29 official operator taps and MLP-input boundary (2026-09-28)

An isolated official MPS/BF16 block-29 replay loaded only its nine weight
tensors (436,208,128 bytes), the saved exact post-block-28 joint state and
modulation, and the pinned Diffusers RoPE/mask/segment route. The explicit
all-true joint key-valid mask was retained; replacing it with `None` would
select a different attention route. With no hooks, the entire
`[1,1254,4096]` BF16 block output matched the saved official call-10
post-block-29 tensor byte-for-byte (SHA-256
`7df76603d10ecab8cc1b5ef99ab8bf945d40c62056365c0dd1a5be2306109582`).
A second replay with 23 passive hooks produced the same exact output. Root
independently compared both raw outputs with the saved teacher. The hooked
report verified tap shapes, BF16/MPS provenance, finiteness, and raw hashes.
The run did not load the whole transformer or execute a diffusion trajectory.

The official hook on `img_mlp` captures the modulated norm-2 output just
before gate/up. The native operator tap captures the resident Metal `norm2_buf`
at the same boundary, with both blocks seeded from the same exact official
post-block-28 state. Comparing the native F32 values to the official BF16
values widened to F32 yields:

| Matched block-29 MLP input | Joint | Image rows | Face-20 rows |
| --- | ---: | ---: | ---: |
| Relative L2, native F32 versus official BF16-widened | 0.841881% | 0.914917% | 0.810215% |
| Relative L2 after rounding native F32 to BF16 RNE | 0.858045% | 0.929769% | 0.826535% |

Root and a separate CPU comparator independently reproduced the face values
from raw taps; the comparator reproduced the joint and image values too.
The face-only native rounding term is 0.165261% relative L2 against the
unrounded native input, so a final BF16 cast at this boundary does not erase
the discrepancy. This establishes a same-input drift **before** gate/up in
this one block. It does not distinguish Q8 attention projections, Q/K norm,
RoPE/attention, residual, LayerNorm/modulation, or BF16 staging inside that
prefix, and it does not assign a fraction of the final block-output error to
the prefix. The earlier gate/up splice remains a separate, bounded causal
result. The official gate/up taps and native production gate/up tap are on
*different* MLP inputs and must not be interpreted as a fixed-input
quantization comparison.

The no-hook report SHA-256 is
`d4c7384b40f9e5aa0385e64205758feda03ed1c99833cccea07cc05570073212`;
the passive-tap report SHA-256 is
`8187b131543bd80d111153d92e9774e3609e2d6c825e4370e904145db0414ce1`;
the pinned native MLP-input tap SHA-256 is
`83f55b3704fccd33f3d0cf632a41ad7668732381f90a1c564b542da004822f2a`;
the official MLP-input tap SHA-256 is
`6e9e9611febf73ee822e26b3f2b0cdbd56d959cb406a4c36df31d91e272c59e4`.
The current dual-mode isolated-block harness and CPU comparator are under
`/private/tmp/qwen21-dit-operator-cause-20260928/`; the passive runner
SHA-256 is `dc5bdaaae2a5a177658e3018dc964f96caf8051e35cd9324b4afad2db7ad56fd`
and the CPU comparator SHA-256 is
`b559068e98be8b8e843b22393e1d92e5b8915fb531219a8d26585109a6bb29e8`.
The original no-hook runner version was subsequently changed to add the
passive mode, so its recorded hash is retained in its report but that exact
source file is not currently preserved; the no-hook raw output and
byte-exact teacher comparison remain independently verifiable. Scratch may
expire; refresh after model/weights, Diffusers/Hub/PyTorch/MPS route,
masks/RoPE, native source, input fixture, or tap boundaries change. The
no-op-guarded MLP-input transplant is reported below; the existing
gate/up-only splice could not perform that cut without a new instrumentation
stage.

### Call-10 block-29 MLP-input causal splice (2026-09-28)

A scratch-only resident Metal replay seeded block 29 with the same exact
official call-10 post-block-28 BF16 state widened to F32 and the same
modulation in every arm. It froze the native `norm2_buf` after the native
attention, first residual, norm-2, and modulation prefix, then substituted
only the gate/up input before the native Q8_0 MLP suffix. `state_buf` and
`gate2_buf` remained native; therefore this intervention does **not** repair
the whole upstream prefix. The official donor is the BF16-widened
`img_mlp` prehook, not the unmodulated `norm2_output` hook. All arms retained
the full 1,254-row joint state, not an image-only cached state.

The native no-op splice and the earlier unspliced replay had the identical
full-output SHA-256
`82ff90f724520104cde4c970c1abbd97421f6399042643557679b4dc768bd6cf`.
The installed official donor matched its expected F32 SHA-256
`00a9a952d9c0d29cd2feaf8fcf61b7dece03c81c6159c5c255aeae20ec7d4ff0`
bitwise and changed the native Q8 gate/up tap. Root independently recomputed
the following squared L2 errors from the saved F32 arm outputs and the
official MPS BF16-widened block output (SHA-256
`edcc6e85a57b3b6e2ba68089b7c04ab1e3538ac998af1e176c2c6c45bc252c52`):

| Block-29 output versus official | Baseline squared error | Official-input splice squared error | Error removed |
| --- | ---: | ---: | ---: |
| Full joint state | 10,190.543619 | 9,677.000684 | 5.039407% |
| Image rows | 3,264.385298 | 2,885.289470 | 11.613085% |
| Predeclared face-20 rows | 60.821958 | 54.077347 | 11.089104% |

A control that merely BF16-rounds the *native* MLP input before native Q8
gate/up instead increased squared error by 0.338512% joint, 0.637715%
image-wide, and 0.952501% in the face-20 rows. This separates the
official-input intervention from a generic BF16 boundary cast. It is a
bounded causal effect on one block's hidden-state output, not the intrinsic
fraction of prefix error: the residual and second gate bypass the splice,
and the earlier gate/up-weight treatment may overlap it. The pre-MLP input
error was not face-concentrated relative to the image rows. Neither a
velocity change, a 40-step trajectory improvement, a decoded-image gain,
nor an eye-specific mechanism is established. The next causal split is
within the pre-MLP prefix, with no-op guards at a boundary between the
attention output/first residual and norm-2/modulation.

As a secondary same-artifact check, root independently widened the saved
official MPS BF16 gate and up preactivations and compared them with the native
Q8 F32 `[gate | up]` tap. With the donor MLP input, squared gate/up error
versus MPS dropped by 69.684881%/75.925718% on image rows and
65.554271%/72.537825% in the face-20 rows relative to the native-input
baseline. These composed comparisons include both input drift and Q8-versus-
MPS weight/arithmetic differences; they do not measure the intrinsic Q8
error or add to the block-output improvement.

The guarded replay status was `complete` on source commit `aff2a86c` with
all 32 runtime projection sets confirmed Q8_0. The scratch replay report is
`/private/tmp/qwen21-dit-operator-cause-20260928/mlp_input_splice_20260928/operator_splice/splice_report.json`
(SHA-256 `1eaa54c8ace6f08fd1c84c059e6702bd746e2d32d2c66197fd74768a4b13ddfd`);
runner SHA-256 is
`104474ac9ee0ee456952a1f42bd9c3c8c58c96fbbeceb8d4bf0fb5ddd8da343c`;
scratch-instrumented Metal-dispatch source SHA-256 is
`5082fe024e2f61768dfde5eb9e98d719ece33af24a4c574e8abc213fe724b90f`.
No production source was modified. Scratch can expire. Refresh this result
after model/weight, official framework/MPS, native source/kernel, fixture,
or tap/splice-boundary changes.

### Call-10 block-29 first-residual causal splice (2026-09-29)

A scratch-only resident Metal replay used the same exact official full-joint
post-block-28 state and modulation in four arms: unspliced native baseline,
native helper-input no-op, official BF16-widened first-residual donor, and
native first-residual BF16-rounding control. The intervention entered the
fused helper at `state = hidden + gate1 * attention_projection`, immediately
before LayerNorm and modulation. It passed the donor as helper `hidden` and
all-positive-zero `gate1`, leaving QKV, attention, and `to_out` computed from
the original native hidden state. The attention projection and `gate2` taps
were byte-identical across all arms; the official donor appeared in
`state_buf` bitwise. The native no-op matched both the prior unspliced block
output and every new operator tap bitwise. All 32 runtime projection sets
remained Q8_0, and no production source was modified.

Root independently widened the official BF16 block output and recomputed
the following squared F32 L2 errors from raw full-joint arm files. The
predeclared face-20 rows are the same rows used in the earlier block probes.

| Block-29 output versus official MPS | Native baseline | Official first-residual donor | Error removed | Native BF16-round control |
| --- | ---: | ---: | ---: | ---: |
| Full joint, 1,254 rows | 10,190.543619 | 4,446.770508 | 56.363756% | 7,645.529518 |
| Image target, 1,024 rows | 3,264.385298 | 1,094.100850 | 66.483710% | 3,453.418739 |
| Face-20 rows | 60.821958 | 22.804227 | 62.506589% | 63.853555 |

The same treatment reduced the native modulated MLP-input relative L2 gap
to the official tap from 0.841881% to 0.303978% joint, from 0.914917%
to 0.302385% image-wide, and from 0.810215% to 0.303807% in face-20.
Merely rounding the *native residual state* to BF16 slightly worsened the
image and face-20 block-output errors (5.790782% and 4.984380%);
its joint error improved 24.974272%, so it is not a universal null.

This cut establishes that an error already present at the first-residual
state has a substantial causal effect on this one block's output under the
fixed call-10 input. It does **not** distinguish native attention/to-out
error from gate-1 or residual arithmetic, and the donor changes both the
direct residual path and the downstream norm/MLP input. Therefore neither
the difference from the earlier MLP-input splice nor these percentages are
an additive attribution. No full velocity, 40-step trajectory, decoded
face, or VAE-manifold effect was measured. The next DiT discriminator
should split the attention projection from gate-1/residual formation using
the same full-joint input and no-op guard.

The successful guarded retry report is
`/private/tmp/qwen21-dit-operator-cause-20260928/residual_state_splice_20260928/operator_splice_elevated_retry_01/splice_report.json`
(SHA-256 `6d003b50ca5a182583d9ed6af0d65e60fba23e56583bdb2fcdf5fdaf019e27dc`);
runner SHA-256 is
`91a8e3330b884e3e61666a3f99cd68d7f63de253e19ad613a76ba1416ee47ce8`.
The first default-sandbox attempt failed before GPU execution because Metal
device initialization was unavailable there; its partial report was
preserved separately, not used as model evidence. Scratch may expire;
refresh after official framework/MPS or model, GGUF/native kernel, input
fixture, or splice/tap-boundary changes.

### Call-10 block-29 attention-projection input splice (2026-09-29)

A scratch-only resident Metal replay held the exact official BF16-widened
call-10 post-block-28 full-joint state, modulation, and native block-29
execution fixed. After native QKV, attention, and Q8_0 `to_out` ran, it
substituted only the projected-buffer argument to the fused
residual/LayerNorm/modulation helper. Four arms used the native projection,
an identical native no-op donor, the official MPS BF16-widened post-`to_out`
donor, or the native projection rounded through BF16. All 1,254 rows were
retained. The native projection, gate-1, gate-2, and hidden-input taps were
bitwise identical across arms; the installed donor buffers were checked
bitwise. Baseline and no-op outputs and all their taps matched bitwise,
including the pinned prior baseline output SHA-256
`82ff90f724520104cde4c970c1abbd97421f6399042643557679b4dc768bd6cf`.
There were no nonfinite projection values. The single guarded GPU run
completed with 78% free host memory at launch; production sources were
unchanged.

Root independently recomputed squared F32 L2 errors from all four saved
full-joint outputs against the exact official post-block-29 reference. The
face-20 rows are the same predeclared region used in earlier block probes.

| Block-29 output versus official MPS | Native/no-op baseline | Official projection donor | Error removed | Native BF16-round control |
| --- | ---: | ---: | ---: | ---: |
| Full joint, 1,254 rows | 10,190.543619 | 8,211.758448 | 19.417857% | 10,218.755032 |
| Image target, 1,024 rows | 3,264.385298 | 1,595.054262 | 51.137684% | 3,288.989055 |
| Face-20 rows | 60.821958 | 33.990453 | 44.114833% | 61.887517 |

On image rows, the first-residual relative L2 gap to the official tap fell
from 0.340660% to 0.176191%, and the modulated MLP-input gap fell from
0.914917% to 0.368888%; the face-20 MLP-input gap fell from 0.810215% to
0.36965%. Generic BF16 rounding of the native projection slightly worsened
all three block-output squared errors. Thus a discrepancy at or before the
post-attention/`to_out` projection boundary materially affects this one
block's image and face-region hidden-state outputs. It does **not**
distinguish attention-context drift from `to_out` weight/quantization or
arithmetic error. The projection-donor effect and the earlier
first-residual-donor effect are nonlinear, overlapping interventions, not
additive error shares. Nothing here proves a full velocity or 40-step
trajectory gain, decoded face/eye improvement, or a VAE-manifold mechanism.
The next DiT discriminator is a matched-input split at the pre-`to_out`
attention-context boundary, with passive official taps and exact no-op
guards if that boundary has not already been saved.

The completed report is
`/private/tmp/qwen21-dit-operator-cause-20260928/attention_projection_splice_20260929/attention_projection_splice/attention_projection_splice_report.json`
(SHA-256 `4a438e49dbc1878f3d8c0ba8e594911895e551b8925fc13f0d43284d1610b226`);
its CPU preflight report SHA-256 is
`dbd715bc344d5ed532ef84a23b8038b3c0cb869bccd658e3523d2dec5dc34928`.
The scratch runner source SHA-256 is
`fc04b0ccd17e90f8820aead6b057816b9f52d31dd5d3bcad3869fc32d93744b3`;
the official BF16 donor and its exact F32 widening have SHA-256 values
`fe57479cc658caa6d4974d578728173c0853e5c2a43b85014777f0b005cfca85`
and `87d3de388160dce3d26dac93de3f5282717e4a42eac927845369be23aaf6fc42`.
The probe ran at HEAD `4af5669bc72b5f7d02539bf803b344c15b1775a2`;
refresh after official framework/model/MPS, GGUF/native source/kernel,
input fixture, or splice/tap-boundary changes. Scratch may expire.

### Call-10 block-29 pre-`to_out` attention-context splice (2026-09-29)

A scratch-only resident Metal replay held the exact official BF16-widened
call-10 post-block-28 full-joint input and modulation fixed. Native QKV and
attention ran in every arm. Only the context buffer supplied to unchanged
native Q8_0 `to_out` was selected: native baseline, an identical native
no-op donor, the official MPS BF16 context widened exactly to F32, or native
context rounded through BF16. The native projected output then followed the
ordinary residual/normalization/MLP path. The official donor was checked
bitwise at the actual `to_out` input; the passive `attention_context` tap
records the unchanged native context *before* donor selection. Native hidden
input, gate-1, native QKV/attention, and gate-2 remained unchanged. Baseline
and no-op outputs and all taps matched bitwise, including the prior pinned
baseline SHA-256
`82ff90f724520104cde4c970c1abbd97421f6399042643557679b4dc768bd6cf`.
All context, projection, and block-output values were finite. One guarded
GPU run completed with 77% free host memory at launch; production sources
were unchanged.

Root independently recomputed squared F32 L2 errors from the four raw
full-joint outputs against the exact official MPS post-block-29 reference.
The face-20 rows are the same predeclared region used in earlier probes.

| Block-29 output versus official MPS | Native/no-op baseline | Official context donor | Error removed | Native BF16-round control |
| --- | ---: | ---: | ---: | ---: |
| Full joint, 1,254 rows | 10,190.543619 | 8,380.101267 | 17.765906% | 10,208.837087 |
| Image target, 1,024 rows | 3,264.385298 | 1,734.578563 | 46.863547% | 3,278.248257 |
| Face-20 rows | 60.821958 | 36.416240 | 40.126492% | 60.859092 |

The native-versus-official pre-`to_out` context relative L2 gap was
1.424002% joint, 1.437384% image-wide, and 1.452636% on face-20.
Supplying the *same official context* to native Q8_0 `to_out` and official
MPS `to_out` left a 0.457004% joint, 0.453716% image, and 0.447997%
face-20 projected-output relative L2 gap. Root independently recomputed
these comparisons from the raw tap files and verified their SHA-256 values.
The same-input gap combines weight quantization, kernel arithmetic, and
precision-route differences; it does not separate them. Merely BF16-rounding
native context slightly worsened all three block-output errors. The
official-context intervention materially affects this one matched-input
block, but neither its result nor the earlier post-`to_out` and residual
splices can be added as independent error shares. No full velocity,
trajectory, decoded image, eye-quality, or VAE-manifold effect was measured.
Next split QKV/projection, Q/K normalization/RoPE, and attention application
within this context boundary, then test the promoted change with a
same-seed full-trajectory and decoded-image A/B.

The completed report is
`/private/tmp/qwen21-dit-operator-cause-20260928/attention_context_splice_20260929/attention_context_splice/attention_context_splice_report.json`
(SHA-256 `3eba0be3a7287cc00588a5dd0a71fbfdaea9fbfb8b198ae99227cc74332c29b9`);
the preflight report SHA-256 is
`88c4ad5b015a9ad1b18eb1a2375edd125b02902ccfba029d600585c50359b78a`.
The scratch runner SHA-256 is
`177fde6aa1132fbc427d6ea73ac4b7b81e09bf02a6fafe732d61a04481977e1a`,
and instrumented scratch source SHA-256 is
`e4d39f08729232e1759f48c15e8e5adeb30248d7bcd905dd699479199deaaeab`.
The GPU run used source HEAD `bbbe68952f529c40ab91a21be23a5f344b745146`;
later documentation-only commits did not change the runtime. Scratch may
expire; refresh after official framework/model/MPS, GGUF/native source or
kernel, input fixture, or splice/tap-boundary changes.

### Call-10 block-29 official post-RoPE Q/K/V attention boundary (2026-09-29)

An isolated official BF16/MPS block-29 replay at the pinned post-block-28
input passively saved the exact Q/K/V returned by
`_qwenimage21_prepare_qkv` and consumed by `QwenImage21AttnProcessor`.
The observer was identity-only and fired once. With no intervention, the
block output matched the saved official teacher byte-for-byte (SHA-256
`7df76603d10ecab8cc1b5ef99ab8bf945d40c62056365c0dd1a5be2306109582`),
also matching the earlier hookless and passive-tap runs. One corrected,
guarded GPU retry completed at clean source HEAD
`a086663f14b329c3991944de4c01a26500ffa56b`; the earlier attempt failed
on a scratch metric-shape bug after forward and was not interpreted.

A same-process MPS replay fed those exact consumed Q/K/V to the pinned
`dispatch_attention_fn` route: causal 230-token text prefix, full 1,024-token
image attention, explicit all-true joint key-valid mask, and no extra attention
mask. Its pre-`to_out` context matched the passive official context **byte for
byte** (SHA-256
`e9a3f71fbb8d0f835d119fa3937e63d62cc1014046a98c886ef9afc2378b5c48`):
zero BF16 mismatches and zero relative L2 on joint, prefix, image, and
face-20 scopes. Root independently checked the equal context hashes and
guarded-run exit zero. A CPU surrogate had failed its predeclared 0.10%
own-route tolerance, so it is not used for attribution.

This anchors the **official** consumed-operand and same-backend attention
boundary, not the native cause of the measured 1.437384% image-context gap.
The saved native block-29 route has an attention-context tap but no consumed
post-RoPE Q/K/V taps. The next discriminating probe is a scratch-only native
capture of those operands, followed by an official-Q/K/V donor at the native
attention entry with exact mask/segment, baseline, and no-op controls. Any
remaining BF16/MPS versus F32/Metal difference is a combined route residual
until separately crossed; no trajectory, decoded-face, or VAE claim follows.

The official capture report is
`/private/tmp/qwen21-dit-attn-internal-ZfGzhH/official_block29_postrope_capture/isolated_block29_passive_taps_report.json`
(SHA-256 `c308085b6322f005ec9379df231674b272924bedbf9bbc377d7dea96333075fc`);
the same-process attention replay report has SHA-256
`704ff3ce3b924b5da4b02d126596942a6443148f2d20f0b55e550a0049803bef`.
Refresh after official model/Diffusers/MPS, input fixture, QKV boundary,
mask/segment route, or native attention changes. Scratch evidence may expire.

### Selective BF16 Q/K/V weight frontier (2026-09-29)

Status: **synthetic resident dispatch admitted; one model-backed block A/B
observed; decoded-image quality guard-only**.
The GGUF reader retains each tensor's type independently. Resident DiT Q/K/V
now dispatch BF16 weights to the existing BF16 Metal projection kernel and use
sequential encoding whenever the triplet contains BF16. All-quantized routing
is unchanged and remains the immediate rollback. A selected block can replace
only its Q/K/V weights while keeping every other weight, conditioning tensor,
input latent, and scheduler operation fixed. The pinned block-29 intervention
below exercises this route but does not establish full-image quality.
The one-block BF16 triplet costs approximately 96 MiB of weight payloads; this
is a budget estimate, not a measured peak-residency claim.

The pre-change mixed BF16/Q8 test failed with `no resident Metal route for Q/K/V
projections`. On Apple M2 Max, the same test now passes its strict-reference
outputs with Q8 batching both on and off, and the all-Q8 routing control is
bitwise identical. The full resident spec passed 25 examples with zero failures
or errors; eight model-backed examples remain pending. This checks routing and
small synthetic arithmetic only, not 4096-wide throughput or image quality.

The pinned official BF16 block-29 Q/K/V tensors, widened to F32 then converted
with the pinned `llama-quantize --pure --tensor-type ...=Q8_0` recipe, reproduce
the three donor Q8_0 payloads byte-for-byte: each comparison has 0 differing
bytes out of 17,825,792. A block-0 positive control matches; one-byte mutation
and Q/K swap controls fail as expected. This closes the tested Q8 conversion
recipe/source-content confound for these three tensors only, not historical
provenance or final-image quality. The guarded report is
`/private/tmp/qwen21-block29-qkv-lineage-20260929/qkv_lineage_report_r2.json`
(SHA-256 `f5c5f8f680612848efd63c8a77c8b7c6e58b9375aa19de47e85f68f8e4588633`);
the harness SHA-256 is
`07bcc4bbb11ddfcb1264f8760ccf22efd28b9e4d5c173ad9e61f0b1fd7af3dbf`.

A guarded Apple M2 Max replay then held the pinned official call-10 block-29
input, conditioning, reference taps, and all non-Q/K/V weights fixed. Only
exact-hash official BF16 Q/K/V weights replaced the resident Q8_0 triplet.
The official BF16 input widened to F32 and the baseline native block input
were byte-identical. All three projections dispatched through the resident
BF16 Metal kernel. A distinct-Q8 no-op arm matched the Q8 baseline output and
all eight taps bitwise.

| Image-row relative L2 versus official | Q8 baseline | BF16 Q/K/V |
| --- | ---: | ---: |
| Linear Q / K / V | 0.002930 / 0.002633 / 0.006395 | 0.002272 / 0.002264 / 0.002791 |
| Post-RoPE Q / K / V | 0.004388 / 0.004035 / 0.006395 | 0.003528 / 0.003445 / 0.002791 |
| Attention context | 0.014374 | 0.012283 |
| Block output | 0.004911 | 0.004656 |

Root independently recomputed a 10.104347% reduction in image-row squared
block-output error from the raw taps. Q8 Q/K/V quantization is therefore a
contributor to this one-block same-input drift, not its complete explanation.
The block-output maximum absolute error worsened from 1.476868 to 1.549133,
so even this local intervention does not uniformly improve every metric.
BF16 weights still execute through the native F32-accumulating/output Metal
kernel rather than the official MPS BF16 route; this experiment does not
isolate backend arithmetic parity, full-trajectory quality, eyes, glyphs, or
VAE behavior. The one-run arm timings are not a performance comparison.

The report is
`/private/tmp/qwen21-block29-bf16-weight-ab-20260929/output_guardfix/bf16_weight_ab_report.json`
(SHA-256 `b55af9885bea460781cff10ad001703d3991fec31674feabfe7e7bda5c518c59`);
the guarded scratch runner SHA-256 is
`900de862b1c96f94605a77fb61331454a71823f20792c9127bd80c68f9f485da`.
Next, splice the official post-RoPE Q/K/V at the native attention boundary to
separate upstream projection/norm/RoPE error from attention application. A
same-seed, same-conditioning full-trajectory and decoded-image A/B remains
required before a quality claim. Stop if no-op, source-mapping, or memory
guards fail. Refresh after GGUF/official weights, quantizer, resident
dispatch, Metal kernel, input fixture, or scratch evidence changes.

### Call-10 block-29 exact post-RoPE Q/K/V donor cut (2026-09-29)

A separate guarded, scratch-instrumented Metal replay held the same pinned
official block-29 input, modulation, joint layout, masks, all native weights,
and Q8_0 projection route fixed. It crossed three arms: Q8 baseline,
distinct-Q8 no-op, and the baseline with all three official BF16 post-RoPE
Q/K/V operands widened to F32 and inserted immediately before native
attention. The baseline and no-op outputs and all eight taps were bytewise
identical. The injected Q, K, and V taps each matched their selected official
BF16-widened donor byte-for-byte; all arms retained identical input,
modulation, and layout hashes. This is a diagnostic intervention, not a
production code or model change.

| Image rows 230–1253 versus official BF16 | Q8 baseline | Exact post-RoPE Q/K/V donor |
| --- | ---: | ---: |
| Attention-context relative L2 | 0.014374 | 0.010331 |
| Attention-context RMSE | 0.015819 | 0.011370 |
| Block-output relative L2 | 0.004911 | 0.004330 |
| Block-output RMSE | 0.027898 | 0.024596 |

Root independently recomputed the raw-tensor metrics. The image-row
attention-context relative L2 fell 28.127%, and block-output squared error
fell 22.271% at this one fixed block/input. The context maximum absolute
error instead rose from `0.624260` to `0.635010`, so the cut does not
uniformly improve all elements or metrics. Exact post-RoPE operands leave a
1.033085% image-context relative L2 gap: this residual combines native
attention arithmetic/rounding with any backend-route semantic difference
and cannot yet be assigned to a particular operator. Later native `to_out`,
residual, and MLP paths contribute to the measured block output. This cut
and the earlier BF16-weight or context splices are overlapping
interventions, **not additive error shares**. No full velocity trajectory,
decoded image, eye/glyph quality, or VAE benefit is established. Next
discriminate the remaining attention-application/backend gap on the same
Q/K/V, then require a full same-seed trajectory and decoded-image A/B for
any promoted correction.

The completed report is
`/private/tmp/qwen21-block29-postrope-cut-20260929-r2/output/all_qkv_report.json`
(SHA-256 `6040a54ecd666c4f4827044522ff82d8d0354130d368203b5a7cee2b518132ef`);
the preflight report SHA-256 is
`dd692344c44e5b5284ea6b6b62267d4a2bfc5127374be40a9591510a7d0d2e24`.
The scratch runner binary SHA-256 is
`25d8e56efc1f0de7be4bd9c69c9d3bfe50535a0ad7d246c1191d8650334c70d7`.
The run used production source HEAD `1f786c1d4455ff114c99213470f0865088c4576e`
and a corrected scratch-only route whitelist; the first scratch attempt
failed that whitelist before producing an intervention result. The successful
run exited zero under `run_safe.sh` with a 1200-second bound, 16-GiB RSS
limit, at least 50% free system memory, and a quiet-host gate. Refresh
after official model/MPS route, GGUF or native Metal source/kernel, input
and mask fixture, scratch instrumentation, or report changes. Scratch
evidence may expire.

### Call-10 block-29 exact-QKV attention-backend discriminator (2026-09-29)

A CPU-only PyTorch 2.6 `SDPBackend.MATH` replay consumed the same saved
official post-RoPE Q/K/V, widened exactly from BF16 to F32, as the native
Metal donor cut above. It used 230 causal text queries, 1,024 image queries
attending all 1,254 valid keys, 32 heads of width 128, and the pinned
official segmented-attention contract. The earlier same-process official
BF16/MPS exact-QKV replay matched the captured official attention context
byte-for-byte. No block/model forward, DiT trajectory, or GPU was run in
this new discriminator.

| Image-row attention-context relative L2 | Value |
| --- | ---: |
| CPU MATH F32 versus native Metal F32 | 0.0000014623 |
| CPU MATH F32 versus official MPS BF16 | 0.010328515 |
| Native Metal F32 versus official MPS BF16 | 0.010328527 |
| CPU MATH BF16 output versus official MPS BF16 | 0.010456727 |
| Native Metal F32 output rounded to BF16 versus official MPS BF16 | 0.010456855 |
| CPU and native F32 outputs each rounded to BF16 | 0.0000749001 |
| Deliberately wrong causal-image mask versus correct CPU F32 | 0.573335 |

Root reran the hash-gated CPU probe at the same runtime source before these
docs-only edits and confirmed the metrics. A separate read-only raw-tensor check BF16-rounded
the native F32 context before comparison; image-row relative L2 versus
official increased from `0.010331` to `0.010462`. Therefore a final-output
BF16 cast alone does not explain the official/native gap. The separate
output-cast replay confirms that CPU and native rounded outputs remain close
to each other, yet both move slightly farther from the official result.
The near identity
of independent CPU F32 and Metal F32 attention on the same exact operands,
alongside a large wrong-mask negative control, supports a backend/dtype
arithmetic difference over a gross native mask or layout error at this
boundary. It does **not** isolate the specific official MPS rounding stage,
exclude every semantic difference, establish which route produces better
images, or imply that forcing BF16 parity would improve quality. The next
candidate must be evaluated by a same-seed full-trajectory and decoded-image
A/B, not just an official-tensor distance proxy.

The current report is
`/private/tmp/qwen21-block29-attention-residual-20260929/cpu_exact_qkv_attention_output_cast_report.json`
(SHA-256 `f29356199650192b8695b47f70a11e873c51e63ac54b214fa2b53faaadd35ab8`);
the probe script SHA-256 is
`5a6c758d14bb0e9fd7716a3260045cb40d6ea3e86cb071d6ffaba5c49b57b45e`.
The report pins HEAD `ff9ab702ac7ad091007beea127b901685921fc52` with
only the present concurrent documentation edits,
unchanged production Metal source/kernel, official Diffusers route, donor
Q/K/V, and native context digests. Root reran the original arithmetic probe
before the output-cast extension and independently checked the extended
report's metrics and pins; the extension did not change the original
comparison metrics. Refresh after
attention source/backend, dtype/staging, mask or
fixture, official capture, or scratch evidence changes.

### Call-10 block-29 native-QKV CPU/Metal attention crossover (2026-09-29)

The previous exact-QKV discriminator used official donor Q/K/V. A separate
CPU-only PyTorch 2.6 MATH/F32 replay now uses the **saved native** post-RoPE
Q/K/V from the no-op block-29 baseline, with the same 230-row causal text
prefix and 1,024 image rows attending all 1,254 valid keys. It compares the
result with the saved native Metal F32 attention context; an official-QKV CPU
arm and a deliberately wrong image-causal mask are controls. It runs no model
forward, GPU kernel, trajectory, or decoder.

| Relative L2 by context rows | Joint | Prefix | Image |
| --- | ---: | ---: | ---: |
| Native-QKV CPU F32 versus native Metal F32 | 0.000001416 | 0.000000848 | 0.000001476 |
| Native-QKV CPU F32 versus official MPS BF16 | 0.014239 | 0.013206 | 0.014373 |
| Official-QKV CPU F32 versus official MPS BF16 | 0.010140 | 0.008617 | 0.010329 |

The wrong image-causal mask changes the image context by relative L2
`0.573541` against the correct native-QKV CPU route. The native-QKV own-route
comparison is far below the proposed `0.001` discriminator, while switching
only to official Q/K/V on the same CPU arithmetic moves toward the official
context in all three scopes. The threshold is a *candidate probe criterion*,
not a calibrated runtime tolerance. Root checked the replay's mask, dtype,
input-identity gates and report hash, and independently recomputed the native
Metal versus official image-context distance from raw tensors. This supports
matched native CPU/Metal attention semantics for this one fixed context; it
does not uniquely attribute the official gap, establish whole-block or image
parity, or show that a numerically closer route makes better pictures.

The first scratch preflight correctly rejected a mistakenly selected Q4 GGUF.
The source cut runner and lineage records both pin the Q8 donor; its actual
SHA-256 matched their recorded `c3ef62b2...` digest before the one replay.
The corrected hash-gated `run_safe.sh` invocation exited zero, with a
600-second timeout, 8-GiB process-tree RSS cap, and 12% minimum free-memory
floor (78% at preflight). The successful log did not record actual peak RSS.
The report is
`/private/tmp/qwen21-dit-attention-crossover-20260929/cpu_attention_crossover_report.json`
(SHA-256 `4ed70ddc5f0a4a6b867c694dd247fd086e27577f3ebbbd7b7dda4a732fa1f982`).
It pins the active HEAD `1831bcc57808ceab22c2be022514a451ef840eae`,
doc-only dirty state, unchanged production Metal wrapper/kernel/bridge,
native and official sidecars, model lineage, and replay route. Re-run after
any of those inputs, source, attention backend, fixture, or scratch outputs
change. The next quality discriminator remains a same-seed full trajectory
and decoded-image A/B, not attention-distance promotion alone.

### Exact-QKV block-29 sampled FP64 attention controls (2026-09-29)

With the same call-10 block-29 official post-RoPE BF16 Q/K/V, widened exactly
to F32, a CPU FP64 softmax/matvec reference was evaluated at four selected
query/head positions. Native Metal F32 and CPU MATH F32 contexts were compared
with that reference and with the captured official MPS BF16 context. One
image position (token 1064, head 23) was chosen as the largest **absolute**
native-official residual before FP64 evaluation; three further controls were
selected as a median-relative-residual image position, a seeded image
position, and a fixed causal-prefix position before their FP64 calculations.

| Query/head | Native F32 relative L2 to FP64 | CPU MATH F32 | Official MPS BF16 |
| --- | ---: | ---: | ---: |
| Worst absolute image residual, 1064/23 | 0.00000118 | 0.000000445 | 0.03609 |
| Median image residual, 862/0 | 0.00000262 | 0.000000565 | 0.007337 |
| Seeded image control, 621/26 | 0.000000909 | 0.000000871 | 0.007198 |
| Causal-prefix control, 115/16 | 0.000000411 | 0.000000247 | 0.006773 |

Root independently recomputed the worst-residual and median image rows
directly from raw BF16 Q/K/V and saved outputs. The worst row was deliberately
selected and its 3.61% official-versus-FP64 error is **not** an estimate of
the layer-wide error. The three controls support the narrower observation
that native F32 attention is close to F64 arithmetic at those locations,
whereas the official MPS BF16 context follows different numerical semantics.
These context-only probes cannot isolate precision from backend staging,
characterize the full tensor, or rank image quality. In particular, closeness
to FP64 is a numerical diagnostic, **not** the target: the protected outcomes
are decoded face/text fidelity and generation latency. Do not alter the
production attention route solely to minimize official or FP64 tensor error;
test any candidate on a same-seed full trajectory and decoded-image A/B.

The one-row report is
`/private/tmp/qwen21-block29-attention-fp64-20260929/fp64_one_row_head_report.json`
(SHA-256 `3de565c1c7d4948b8783ebf3ccb951b4950f5d43724c88e05b49f9da90f207b2`);
the three-control report is `fp64_three_controls_report.json` in the same
directory (SHA-256
`9f2eb1a7c9d78bf5a9dba659c5ee31b74a0dd3fe48102f8dc1067d16d2dd9164`).
Both pin clean source HEAD `89a96853d93a23fefd2d5c5eb99a9eb8aa72c1d5`,
the official Diffusers source, exact-QKV operands, native Metal source,
outputs, and prior A/B reports. Refresh after any of those inputs,
attention/mask implementation, dtype/backend, or scratch artifacts change.
No full trajectory or GPU model forward was run in these new probes.

### Exact-QKV BF16 attention staging candidate (2026-09-29)

On the saved call-10/block-29 official post-RoPE BF16 Q/K/V, a PyTorch 2.6
CPU replay varied only attention rounding stages. Relative L2 to the saved
official MPS BF16 context (joint/prefix/image) was
`0.010140/0.008617/0.010329` for F32 math,
`0.001953/0.001934/0.001956` after BF16 scaled-logit rounding,
`0.001656/0.001638/0.001659` after additionally rounding probabilities,
and `0.0000469/0.0000295/0.0000488` with BF16 P@V operands/output.
A bitwise repeat passed; a wrong noncausal-prefix mask changed prefix output
substantially. This is a strong *fixed-context arithmetic candidate*, not
an MPS emulator, full-block attribution, or face/text quality result. The
report is `/private/tmp/qwen21-staged-attention-20260929/staged_attention_report.json`
(SHA-256 `acbff02b27f83736c109ed0c56c33690ee23028f534c885c03b8278dabdee10d`).

A scratch-only Metal kernel and one-query/one-head, 1,254-key smoke compiled.
The first runtime attempt could not obtain a Metal device inside the sandbox;
the same small test under device-enabled execution passed the bitwise repeat,
mask reference/negative control, 1,253-token shape no-op, and 25 finite BF16
rounding boundaries. It used five tiny dispatches, no model weights or full
DiT forward, and about 17.8 MB maximum RSS.

The subsequent guarded full-grid crossover used all 1,254 queries, 32 heads,
and the same hash-pinned official post-RoPE BF16 Q/K/V and MPS context on an
M2 Max. Both routes produced 5,136,384 finite context values. Relative L2
to the saved MPS BF16 context was `0.0101423` for the legacy F32 online
softmax and `0.000312717` for BF16-staged attention; the latter matched
5,130,976 values exactly at BF16, versus 1,208,846 after BF16-rounding the
legacy output. Prefix/image relative L2 was `0.000623764/0.000241817` for
staged and `0.00861808/0.0103308` for legacy. One un-warmed dispatch took
`127.969` versus `91.7269` GPU ms, so this is an accuracy result and a
latency warning, not a speedup claim. The full-grid run exited zero, with
77% free host memory before dispatch and 210 MB measured peak RSS. Its
scratch runner source/binary SHA-256 are `0ace96ca832750fbea84be0d5db75cdbe43e5c9090f4a899708d247e56ec5bad`
and `9b04b159f35c9d36cc060bf1b5d89701b67591e1d951e6ab40b1472aaa5e8536`;
the guarded invocation is
`bash /private/tmp/qwen21-staged-attention-20260929/metal_preflight/run_capture_qkv_full_pilot.sh`.
The wrapper hash-checks the four official operands/context, Metal source and
metallib, and runner source/binary; its first attempt rejected a mistyped
expected V hash before GPU execution, which was corrected against the
official capture report before the successful run.

The exact-shape production route is now opt-in with
`QWEN_IMAGE21_ATTENTION_BF16_STAGES=1`; the unset default remains the legacy
attention kernel. A bounded device-enabled spec on Apple M2 Max compiled the
production Metal source through `newLibraryWithSource` and dispatched one
offset-230 image query against all 1,254 visible keys. The zero-Q/K finite
smoke agreed with the legacy output within `1e-2`; a NaN Q and an empty key
mask each yielded the staged kernel's all-NaN sentinel. The run exited with
`1 example, 0 failures, 0 errors, 0 pending` under a 120-second, 2-GiB RSS,
50%-free-memory guard. The same spec file's sandboxed non-device checks had
`17 examples, 0 failures, 0 errors, 9 pending`; the pending cases include
the conditional runtime test and unrelated Metal/model-backed cases. This
establishes production MSL compilation, one-row dispatch, and these guards,
**not** full-grid numerical parity for the production kernel: the full-grid
context result above still comes from the separate scratch runner. The
matched same-input full-block replay is reported below.
An already-built package denoiser does not acquire this source change; a
same-seed package-level A/B must rebuild and hash-pin its binary before the
environment flag can select the new route.

Current frontier: **guard-only exact-shape candidate**, not the default
attention route. The small GPU path and exact-official-QKV full-grid context
are evidenced; native-QKV full-block output is reported below. Denoising
trajectory, decoded face/text quality, and repeatable latency are not. The
candidate uses a serial thread-0 softmax
and may be slow. The scratch BF16 helper is not NaN-preserving; the production
helper preserves non-finite values and the runtime smoke checks a NaN input,
but numerical parity is still admitted only for captured finite operands.
Only a finite-input, `head_dim=128,total_tokens=1254` opt-in is admitted for
experiments; other shapes and the default retain the legacy route. A matched
full-trajectory and decoded-image A/B is required before quality promotion.
Refresh after source, donors, masks, arithmetic backend, device/compiler, or
scratch artifacts change.

### Native-QKV full-block BF16-staging crossover (2026-09-29)

A bounded M2 Max replay started call-10 block 29 from the same official
post-block-28 state, modulation, layout, masks, and native Q8_0 weights in
three arms: unset/default legacy, invalid setting `true`, and the production
`QWEN_IMAGE21_ATTENTION_BF16_STAGES=1` route. The production dispatch trace
recorded two legacy selections and one staged selection at
`head_dim=128,total_tokens=1254,query_tokens=1254`. The `true` control was
bitwise identical to default in both attention context and block output.
The legacy context/output SHA-256 values, `fa4bb5ef...25544` and
`82ff90f7...b6cf`, reproduced earlier independent same-input runs exactly.

| Relative L2 to official MPS BF16 | Legacy native QKV | Staged native QKV |
| --- | ---: | ---: |
| Attention context, all rows | 1.424002% | 1.597752% |
| Attention context, image rows | 1.437384% | 1.604751% |
| Block output, all rows | 0.215828% | 0.220974% |
| Block output, image rows | 0.491089% | 0.520984% |
| Block output, predeclared face-20 rows | 0.467986% | 0.493035% |

Root independently recomputed the raw-output metrics and found the squared
block-output error increased by 4.825% jointly, 12.545% on image rows, and
10.992% in the face-20 region. Thus the dramatic fixed-*official-QKV*
context improvement above did **not** transfer when the same arithmetic ran
on the production native Q/K/V; on this fixture, staged arithmetic alone
is a measured regression, not an image-quality correction. This does not
show that the staged arithmetic is intrinsically wrong: upstream QKV errors
and their interaction with attention rounding remain unresolved. The next
discriminator crosses native versus exact official post-RoPE Q/K/V with
legacy versus staged attention on one matched block input, including a
bitwise native-writeback control. Do not promote the opt-in to default or
claim decoded eye/text improvement from these block metrics.

The one-shot arm wall times, 5.155 s legacy, 3.439 s invalid-setting
control, and 3.607 s staged, are confounded by order and warmup and are not
a speedup result. The guarded 120-second/2-GiB/50%-free run exited zero;
preflight reported 76% free memory. The raw artifacts, matched-input hashes,
route trace, and per-region metrics are indexed by
`/private/tmp/qwen21-block29-attention-stage-ab-20260929/output/attention_stage_ab_report.json`
(SHA-256 `1ab72031d1c0d9d0bc05ddd3408078a5ce5cdfff129a6adad8466b708c71cccc`);
preflight SHA-256 is
`bef30631ba8d3a82b669ffa9dcbb1bb0b03db6c96f916c6feb21c8e46ab9d670`.
Refresh after source/kernel, GGUF, official capture, mask/layout, device,
compiler, or scratch artifact changes. No full trajectory, PNG, or repeatable
performance result was measured.

### Native/official-QKV attention-policy factorial (2026-09-29)

A fresh guarded attention-only M2 Max replay crossed native versus official
post-RoPE Q/K/V with legacy versus BF16-staged production attention at the
same call-10/block-29 layout (1,254 queries, 32 heads, 128 dimensions). The
scratch copy changed only host-method visibility; its Metal kernel is
byte-identical to production. No model weights or full DiT block ran. The
four raw F32 context hashes matched an independent audit; native legacy,
native staged, and official-donor legacy also reproduced their earlier pinned
hashes. A native Q/K/V read-write no-op and invalid-setting fallback were
bitwise exact; route tracing recorded four legacy and two staged dispatches.

| Q/K/V source and attention route | All-row context relative L2 to official MPS BF16 | Image-row relative L2 | Predeclared face-20 relative L2 |
| --- | ---: | ---: | ---: |
| Native Q/K/V, legacy | 1.424002% | 1.437384% | 1.452636% |
| Native Q/K/V, staged | 1.597752% | 1.604751% | 1.631958% |
| Official Q/K/V, legacy | 1.014233% | 1.033085% | 1.024371% |
| Official Q/K/V, staged | 0.031269% | 0.024192% | 0.005927% |

The staged-minus-legacy squared context error is positive on native Q/K/V
and negative on official Q/K/V in all three regions. The all-row vector
difference-in-differences RMS is `0.0132028`. Therefore the fixed-donor
staging gain depends strongly on its Q/K/V source; applying staging alone to
current native Q/K/V is a measured regression, consistent with the full-block
crossover above. This supports an upstream-QKV/arithmetic interaction, not a
unique defective operator, VAE-manifold claim, or decoded-eye improvement.
The opt-in remains guard-only and the default stays legacy. One-shot staged
GPU dispatches were slower here (about 141-142 ms versus 88-95 ms legacy),
but order and warmup prevent a stable performance claim.

The single controlled run exited zero under a 120-second, 2-GiB RSS,
50%-free-memory guard (observed minimum 73% free and 913,473,536-byte
sampled maximum RSS). Its report is
`/private/tmp/qwen21-block29-attn-factorial-20260929-r2/output/attention_factorial_report.json`
(SHA-256 `6eeab93637036995e04cd2e292f74cb9cd6d0d01960ed1cde283f0f368bfd3a3`);
preflight SHA-256 is
`bb88039220ad6f9b56d277894400464edc90becdd2fcd5869e4e69a58f62d404`.
An earlier concurrent attempt left four independently audited raw contexts
but no final report and remains diagnostic-only. The next quality gate is a
matched full-block/trajectory and decoded face/text A/B after upstream Q/K/V
and attention arithmetic are treated together. Refresh after source, Q/K/V
captures, official context, masks, device/compiler, or scratch artifacts
change.

### Native norm1 versus Q8/BF16 QKV at DiT call 10/block 29 (2026-09-29)

A guarded M2 Max one-block replay started from the official call-10 block-29
input, byte-identical after widening its BF16 capture to F32, and used the
saved official modulation. It compared native Q8 Q/K/V against official BF16
Q/K/V weights on the *same captured native norm1 bytes*. A distinct Q8
weights-object no-op reproduced the baseline block output and every captured
stage bitwise; route logs verified three Q8 dispatches and three BF16
dispatches. This changes both weight representation and native matmul route,
so it does not isolate quantization from kernel arithmetic.

| Stage relative L2 to official MPS BF16 | Q8 QKV | BF16 QKV |
| --- | ---: | ---: |
| Native norm1 / QKV input | 0.307398% | 0.307398% |
| Linear Q | 0.302883% | 0.229735% |
| Linear K | 0.272032% | 0.228484% |
| Linear V | 0.639860% | 0.287049% |
| Post-RoPE Q / K | 0.458622% / 0.427442% | 0.360642% / 0.354316% |
| Attention context | 1.424002% | 1.219132% |
| Block output, image rows | 0.491089% | 0.465618% |
| Block output, predeclared face-20 rows | 0.467986% | 0.441722% |

The first captured local difference is already native `norm1`, despite the
identical block input. Rounding its F32 output to BF16 still leaves
1,951,274/5,136,384 BF16 words different from the official norm1 capture;
the rounded-native versus official relative L2 is 0.349866%. This rules out
the *final* BF16 rounding of an otherwise identical native norm1 output as
the sole explanation, but does not separate normalization arithmetic,
intermediate dtype timing, and modulation semantics. The BF16 QKV route
reduces the linear-V error substantially, yet the residual context and
block-output differences remain. The image-row worst absolute block-output
error also rises from 1.47687 to 1.54913, so aggregate L2 improvement is
not a per-element or perceptual guarantee. Face-20 is the earlier
predeclared image-token region (rows `[9,14)`, columns `[20,24)`).

The preflight verified exact official input/tap/weight/model/source hashes,
the process guard, and 74% free memory. Each arm took 3.58-3.87 seconds in
this unbenchmarked one-shot run, with 74% free memory afterward and peak
sampled runner RSS 518,209,536 bytes. The report is
`/private/tmp/qwen21-block29-native-norm1-qkv-20260929-r1/output/native_norm1_qkv_report.json`
(SHA-256 `279466687e605abf45b05cbb9b9c0af69a2316f68943be11010600d8ccb77b22`);
preflight SHA-256 is
`38df4d74252222cb597776eaba66a34ce5047c9c7238c0731ad70ba73cd09b82`.
Root independently checked report SHA, baseline/no-op block bytes,
same-input bytes, route logs, BF16-rounding control, and predeclared
face-20 metrics. The next discriminator is an official-norm1-input donor
crossed with Q8/BF16 QKV before deciding whether to adjust the norm kernel,
weight format, or attention arithmetic. No full denoising, VAE, decoded
face, or repeatable speedup was measured. Refresh after source/kernel,
official captures, modulation, GGUF/weights, layout, device, compiler, or
scratch artifacts change.

### Isolated norm1 arithmetic and BF16 staging at DiT call 10/block 29 (2026-09-29)

On the same hash-pinned `1254x4096` official BF16 block input, an isolated
Torch 2.6 MPS `layer_norm(eps=1e-6)` reproduced all 5,136,384 official
pre-modulation `norm1` BF16 words exactly, twice. Changing only `eps` to
`1e-2` changed 164,399 words. Thus the saved official norm1 tap has an
independently repeatable operation-level oracle; this does not reproduce the
whole block. The MPS script is
`/private/tmp/qwen21-mps-norm1-replay-LxXYE6/replay.py` (SHA-256
`58dafb9b30d842f55975f4c1f955a59e3296fab855ff037dbbc3df31275b443a`).
It exited zero under `run_safe.sh` with a 120-second/2-GiB RSS/50%-free
guard; preflight observed 75% free memory.

A separate hash-gated CPU-only factorial on the same exact input used the
captured BF16 modulation rows and reproduced the official modulated QKV
input at **zero** BF16 mismatches when it combined official MPS norm1 with
Torch BF16-staged modulation. Swapping the text/image modulation rows gave
920,184 and 4,096,918 mismatches respectively. The native Metal fused F32
norm/modulation output almost equals the Torch CPU F32-fused formula
(`6.67e-8` relative L2; 77 BF16-rounded mismatches), making a gross
formula/layout error unlikely on this fixture. Relative L2 to the official
modulated QKV input was `0.307254%` for native F32 fusion, `0.247943%`
for official MPS norm1 followed by F32-fused modulation, and `0.198771%`
for CPU BF16 norm1 followed by BF16-staged modulation. CPU BF16 norm1 alone
still differs from official MPS norm1 in 671,987 BF16 words. These are
interacting counterfactuals, not additive error shares; the lower input
error is **not** a demonstrated block, trajectory, image, or speed gain.

The read-only CPU script is
`/private/tmp/qwen21-norm-stage-root-ckqVw2/audit_norm_stage.py` (SHA-256
`eb8384ec39669aa069ef20de7953049e1e50c67b21d5d79292af7cf886f9237d`),
run with `/opt/homebrew/Caskroom/miniconda/base/bin/python3` (Torch 2.6.0).
Both scripts hash-check the captured operands; refresh after official taps,
native norm output, source/kernel, modulation semantics, Torch/MPS backend,
or device changes. The matched block-29 QKV-input-by-projection-package
crossover is reported below; full-trajectory decoded-image A/B remains the
promotion gate.

### Block-29 QKV-input by projection-package factorial (2026-09-29)

A guarded M2 Max scratch run at HEAD
`46555196e9317f6d773d28e2c9260968e533c39f` completed the previously
specified call-10/block-29 crossover. The input is the same official block
input and modulation used above. The two QKV inputs are the captured native
F32-fused norm/mod output and the official MPS BF16 norm plus BF16-staged
modulation output, widened to F32 without changing its values. Each is crossed
with native Q8_0 and official BF16 Q/K/V projection packages; all other
weights, layout, masks, QK norm, RoPE, attention, and downstream native
operators are fixed. The official MPS outputs are comparison oracles, not a
matched backend for these four native arms.

| Native block arm | Linear V image-row L2 to official | Attention-context image-row L2 | Block-output image-row L2 | Block-output face-20 L2 |
| --- | ---: | ---: | ---: | ---: |
| Native input + Q8_0 QKV | 0.639529% | 1.437384% | 0.491089% | 0.467986% |
| Official modulated input + Q8_0 QKV | 0.598245% | 1.419486% | 0.488738% | 0.466101% |
| Native input + BF16 QKV | 0.279052% | 1.228253% | 0.465618% | 0.441722% |
| Official modulated input + BF16 QKV | 0.165878% | 1.206630% | 0.462611% | 0.438619% |

On this fixed block, changing the QKV projection package moves the block
metric more than changing its input donor, though the combined arm is the
closest of the four by these aggregate metrics. Interactions are not additive
error shares. A 0.462611% image-row block residual remains with both
interventions, so neither is a complete DiT fix. Q8_0 versus BF16 changes
weight representation **and** native matmul route; it cannot be labeled a
pure quantization error. These latent-token aggregates do not establish
better decoded eyes, text, or image quality.

The first whole-model GGUF loader attempt was stopped by the 50%-free-memory
watchdog before any factorial report. The completed run used a scratch
selective block-29 loader: GGUF stayed read-only mmap-backed, but only its
selected block was uploaded as per-weight Metal buffers. Before admitting
contrasts, its first Q8_0 arm reproduced the previous whole-mmap baseline
block output, every saved tap, and normalized route audit bit-for-bit; root
independently compared all baseline tap files. A separate Q8 no-op arm was
also bitwise identical. A one-token-row-shifted official input changed the
output strongly (15.415% image-row relative L2 to official versus 0.489%
for the correct-donor Q8 arm). The completed run exited 0 under
`run_safe.sh` with a 1,200-second timeout, 16-GiB RSS cap, and 50%-free
memory floor; the last arm recorded 57% free, and a later post-exit check
recorded 75%.

Report: `/private/tmp/qwen21-block29-qkv-input-weight-factorial-selective-20260929-r1/output/qkv_input_weight_factorial_report.json`
(SHA-256 `ac9cecd79adf870c54d4b2d308ed59d9ac98db7e47f3b65228ecbbefa40178dc`);
runner SHA-256 `44460cacf8a2ab274df90061456c01796381cccb70704dd685ac7a9d2cef4971`;
preflight SHA-256 `60b71fa7858cc7d956234b01d31e703688ca96979ea925ea729fe96e919e854a`.
Refresh after input/official taps, weights or GGUF bytes, source/kernel,
Metal buffer or matmul route, masks/layout, compiler/device, or scratch
artifacts change. The next quality discriminator is a matched full-trajectory
and same-VAE decoded-image A/B of a justified candidate, with face/text
inspection; do not promote either local intervention from this one-block
metric alone.

### Block-29 sampled QKV weight-values versus projection-route control (2026-09-29)

At HEAD `a41b2b1ca384f5f33a0eef6723ca4b2f0dc0ddf9`, a guarded
scratch-only projection probe separated two previously confounded contrasts:
native Q8_0 dispatch versus the Qwen35 resident F32 dispatch on exactly the
same dequantized Q8 values, and official BF16 weights widened exactly to F32
versus those Q8 values on the same F32 dispatch. Both used the pinned
**native** block-29 norm/mod QKV input, not the official MPS input. This
does not compare native F32 arithmetic with official BF16 matmul arithmetic.

Two samples each retained batch 32: text-prefix rows 0..31, and a balanced
selection of 8 prefix rows, 4 image-grid corners, and 20 geometric ROI rows
(`230 + row*32 + col`, rows 9..13, columns 20..23). Root independently
reconstructed the selected input bytes and checked their hashes and row IDs.
The preserved first-32 run and the new run produced identical Q/K/V hashes
for both Q8 and dequantized-Q8 F32 outputs. All F32 no-op repeats were
bitwise identical; shifting each selected input row to its next text token
or wrapped image-grid column changed Q/K/V under the same route and weights.

| Geometric ROI projection | Same Q8 values, Q8 versus F32 route relative L2 | Official versus Q8 values, same F32 route relative L2 |
| --- | ---: | ---: |
| Q | 6.160975e-8 | 0.001794972 |
| K | 5.553417e-8 | 0.001268693 |
| V | 9.984992e-8 | 0.006220245 |

Both columns use the dequantized-Q8 F32 output as denominator. The weight
value contrast is substantially larger than the route contrast on these
sampled linear projections; prefix and corner groups show the same ordering.
This is a local weight-representation attribution, not an additive error
budget or proof that replacing weights improves the official-reference
distance after attention, the block, the denoising trajectory, or VAE decode.
The ROI indexes latent tokens geometrically; no eye-specific decoder or
perceptual claim follows.

Batch 32 selects `qi21_q8_0_batch_matmul`. The M2 Max production batch-1254
route normally selects `qi21_q8_0_register_reuse_matmul`, so its numerical
contrast remains untested by this sample. Attention, context, block output,
and image decode were not executed. The compiled probe's full-block `--run`
mode remains disabled; root executed its rejection check and observed exit 1
(`preflight explicitly forbids full-block execution`) before weight loading
or GPU dispatch. Single-dispatch timings are not a benchmark or an
end-to-end speed prediction.

The child exited 0 under `run_safe.sh` with a 3-GiB process-tree RSS cap,
50%-free memory floor, and 55%-free launch preflight. Recorded free-memory
samples were 79% before and at least 78% after dispatches; the largest
reported runner RSS sample was 2,341,273,600 bytes. These samples are not
continuous peak/minimum measurements. Report:
`/private/tmp/qwen21-dit-qkv-weight-route-20260929-uQqqaz/output/qkv_projection_weight_value_slice_probe.json`
(SHA-256 `f756119cfc532643380d29988bc0b4d9b0bbfdde0c37deb985b868dab9b036db`);
runner source SHA-256
`49af674eec56bf2d93b96311a51763e0b1d188bfef96f9c8625995662aa5ee44`;
binary SHA-256
`6098e1e0ed1ed54565b5d65cb58de28bdef4173f92283f115a8c023f80ced354`.
The inherited preflight prose mentions stale HEAD `f5017fa`, all-tap
reproduction, and a context metric; those statements are not evidence for
this projection-only run. Its actual source/HEAD/input pins and the new
report define the admitted scope. Refresh after input/weight bytes,
dequantization, kernel or buffer dispatch, row/batch selection, compiler,
device, or scratch artifacts change. Next test the actual full-row dispatch
and a same-route full-block weight-value contrast before a matched
trajectory and same-VAE decoded-image promotion gate.

### Block-29 full-row QKV same-values dispatch control (2026-09-29)

At HEAD `abc6d4456b782b8c35c04daf0c8df7e60ee2023b`, a fresh guarded
scratch run tested all 1,254 rows of the same native call-10/block-29
norm/mod QKV input. It compared production Q8 dispatch with the Qwen35
resident F32 route on exactly the same production-dequantized Q8 Q/K/V
weight values. On Apple M2 Max, both `QWEN_IMAGE21_Q8_BATCH` and
`QWEN_IMAGE21_Q8_REGISTER_REUSE` were unset; the production Q8 selector
was enabled and the actual batch-1,254 kernel was
`qi21_q8_0_register_reuse_matmul`. The runner explicitly rejects a disabled
production selector before its direct Q8 helper call. This closes the
larger-dispatch gap left by the batch-32 sample above for these projections.

| Rows | Q relative L2 | K relative L2 | V relative L2 |
| --- | ---: | ---: | ---: |
| All 1,254 | 6.361581e-8 | 5.743121e-8 | 9.960900e-8 |
| Text prefix, 230 | 7.923735e-8 | 8.236777e-8 | 1.090383e-7 |
| Image, 1,024 | 6.174152e-8 | 5.583085e-8 | 9.692169e-8 |
| Geometric ROI, 20 | 6.160975e-8 | 5.553417e-8 | 9.984992e-8 |

Q8 output is the numerator; same-Q8-dequantized F32 output is the
denominator. Maximum absolute difference is at most `7.62939453125e-6`.
Root independently read and hash-checked all six full-row F32 sidecars,
recomputed all 12 subgroup metrics, verified the input/source/binary pins,
and compared Q8 bytes with the saved authoritative `linear_q/k/v` taps:
all three full-row Q8 outputs were byte-identical. Both routes' first-32
output hashes also matched the preserved batch-32 sample. The same-build
Q8 repeat/no-op was bitwise identical on Q/K/V. The selective loader still
changes weight-buffer residency, but the observed full-row Q8 endpoint
equality validates that change for these three projections, not every tap
or the complete block.

This is a scoped projection arithmetic result on the native input, not
official MPS input. No official dense weights, attention, context, full
block, trajectory, VAE decode, or perceptual quality test ran. Together with
the preceding sampled same-F32-route weight-value test, it supports the
observed ordering of local representation and route differences; it does
not make that ordering an additive error budget, prove a unique source of
latent drift, or establish that different weights improve decoded faces.
The strongest next discriminator remains a same-route full-block
weight-value intervention before a matched trajectory and same-VAE image
promotion gate. Full-block `--run` was not enabled.

The preflight and probe each exited 0 under `run_safe.sh`, with a
120-second timeout, 3-GiB process-tree RSS cap, 50%-free memory floor, and
55%-free launch/entry gate. The probe wrapper reported about 7 seconds;
recorded free memory was 68% before and 67% after, and the largest reported
runner RSS sample was 1,537,409,024 bytes. Samples are not continuous
peak/minimum measurements. Single-dispatch timers are not an end-to-end
benchmark. Observed probe command:

```text
run_safe.sh /private/tmp/qwen21-block29-fullrow-route-20260929.GMWRJ3/qwen21_block29_qkv_weight_route_factorial 120 3072 --qkv-fullrow-route-probe
```

Report:
`/private/tmp/qwen21-block29-fullrow-route-20260929.GMWRJ3/output/qkv_fullrow_route_probe.json`
(SHA-256 `4e482d3dc5b56df7b0e613f9e95867387df7f7928c656e64bb15100d4ef68cd2`);
preflight SHA-256
`c728f73c4b6bbc44acb3faf856db33e3b2b9099407a29217891957ffdeda4387`;
runner source SHA-256
`5b129971c076b4b611a753b963ce2a6f4b7e86bb3ed78710836937969ee9c7be`;
binary SHA-256
`be6e5df585917003db46b7d0e352ef3aa65b8a19f82d5781d379f0ad88b95665`.
The input SHA-256 remains
`cea62407bfb5cdd9e25d0788a66ca83bfeeb44fd810bfdbf3a58e9fbf0ff8276`.
The report records raw/dequantized weight, output, and active source hashes;
root checked the numerical sources against the authoritative checkout.
Refresh after input/weight bytes, dequantization, kernel or buffer dispatch,
environment policy, row/batch selection, compiler, device, or scratch
artifacts change. This is **ROBUST within the declared projection scope**;
image-quality and full-block claims remain unadmitted.

### Block-29 full-block same-route QKV weight-value intervention (2026-09-29)

At HEAD `7f3aff28363ca4798883340dba79957ca570fdc7`, four separate
guarded scratch processes ran call-10 block 29 on the saved official
post-block-28 input, official modulation, and fixed layout/masks. The native
norm/mod QKV input was recomputed in every arm and matched
`cea62407bfb5cdd9e25d0788a66ca83bfeeb44fd810bfdbf3a58e9fbf0ff8276`.
This is an isolated fixed-input block intervention, not a composed native
trajectory or a donor-free DiT certificate. Only Q/K/V weights changed;
output/MLP projections and norm vectors retained their original block objects.

The original Q8 arm and a distinct-wrapper Q8 no-op both reproduced the
prior complete block output byte-for-byte (SHA-256 `82ff90f7...b6cf`).
Their route TSVs also matched exactly. On Apple M2 Max, batch 1,254 and
both Q8 policy environment variables unset, they used
`qi21_q8_0_register_reuse_matmul`. The two dense arms used
`Qwen35Metal.encode_matmul_to_buffer` / `simd_mv_f32_f32`, once on exact
production-dequantized Q8 values and once on exact BF16-to-F32 widening of
official Q/K/V values. Each audit verifies exactly Q/K/V, dimensions,
batch, device, weight type, route, and actual weight-byte digests. Root
independently matched those dense digests to the earlier pinned weight-value
probe. The scratch instrumentation only records dispatches and a post-wait
input hash; the production numerical source and kernel remain unchanged.

| Block-output comparison | All rows relative L2 | Image rows relative L2 | Geometric ROI-20 relative L2 |
| --- | ---: | ---: | ---: |
| Same Q8 values: F32 route versus Q8 route | 4.524549e-8 | 1.622304e-7 | 1.511709e-7 |
| Same F32 route: official values versus Q8 values | 3.980936e-4 | 1.505249e-3 | 1.416235e-3 |
| Q8 route/values versus official block output | 2.158283e-3 | 4.910894e-3 | 4.679862e-3 |
| F32 route/Q8 values versus official block output | 2.158282e-3 | 4.910891e-3 | 4.679862e-3 |
| F32 route/official QKV values versus official block output | 2.118409e-3 | 4.656181e-3 | 4.417217e-3 |

The first comparison uses Q8 output as denominator; the second uses
Q8-values/F32-route output. The final three use the saved official MPS
BF16 block output exactly widened to F32. Weight-value differences exceed
the same-values route differences on this fixture, including after the
complete block. Nevertheless, replacing only Q/K/V reduces image-row L2
error by about 5.2%, not an additive percentage attribution of total drift.
Image-row maximum absolute error increases from `1.47686767578125` to
`1.54913330078125`; L2 improvement is not uniform elementwise improvement.
The official-values/F32-route output is also byte-identical to the prior
native BF16-kernel arm (SHA-256 `47e6f1e9...8f54`), resolving that older
QKV package's route-versus-value ambiguity within this tested block.

Root froze all four candidate reports/outputs before opening official output
bytes, then independently streamed all comparisons with 65,536-byte chunks.
The original Q8 metrics reproduced the prior report in all four groups
within `1e-12`. Synthetic known-answer metrics, exact-repeat, short-stream,
and non-finite rejection controls passed. Root also used `cmp` for baseline,
no-op, and prior BF16 output equality. A missing execution-gate binary test
rejected before any arm output; the unchanged safety wrapper's isolation
probe passed outside the sandbox, where `ps` is permitted. The initial
sandbox isolation stop and shell/constructor compile errors produced no
model arm and were resolved without weakening guards or changing arithmetic.

All four arm wrappers exited 0 with 900-second timeouts, 3,072-MiB
process-tree RSS caps, single-thread host settings, fresh >=55%-free launch
gates, and unchanged 50% runtime floors. Launch samples were 73/70/70/69%;
post-arm samples were 72/68/68/67%. The largest post-arm RSS sample was
1,486,815,232 bytes. Tracked MetalBuffer payload-counter peaks were
765,941,574 bytes for Q8/no-op and 913,790,790 bytes for dense arms; neither
counter nor post-arm RSS is a continuous total/unified-memory peak.

Scratch root:
`/private/tmp/qwen21-block29-sequential-ab-20260929.qWobRG`.
Metadata preflight SHA-256
`9b2b044328c889b7b69b8de420262bfe443bda488196b0019ee6fc694549a487`;
runner source SHA-256
`c666acc2deb103ac9f7b21b93e01617932b9346b7caaad553f310b797bb67c77`;
binary SHA-256
`435c0bd04c540a3e1be6a8c4b425ac9c2e0eb99b2c126ae02307e3484d98575d`;
instrumented source SHA-256
`b7bbd430e8751c358bc39d9b3dbeffa1da66ab308f1d2f5ce165a0b99254ddad`.
The frozen `output/complete_arm_manifest.json` pins each full arm report
and raw output (SHA-256
`de7927ed7767994e6944ff1523765341445907abc92230e1a4cf8ecf948ac51d`).
DoD: `ruby <scratch>/root_compare_outputs.rb <frozen-manifest-sha256>`;
observed exit 0 and `status=passed`. Helper SHA-256
`4c11ecb4ef634cb7f9673f0d51cf235ade6e784c2faf1ca679b3c8ea4c1a34f1`;
generated `output/root_output_comparisons.json` SHA-256
`504abede0ea848d1b78ea60c45c10e05e97a2f4e72b60a34305dfb9d2f064c9d`.

Adversary verdict: **ROBUST for this fixed-input QKV intervention only**.
It neither identifies a unique cause of trajectory drift nor establishes
decoded face/text improvement, full-model BF16 parity, or a speedup. Do not
promote BF16 attention staging alone: the earlier native-QKV regression
still stands. The next discriminating gate should treat upstream QKV
rounding and attention arithmetic together on this same fixture, before
any matched trajectory and same-VAE quality promotion. Refresh after any
input/modulation/layout, weight, arithmetic/dispatch, environment, compiler,
device, or scratch artifact change. No production code or default changed.

### Same-latent CPU/F32 VAE path and residual-direction control (2026-09-29)

Status: **endpoint-gated diagnostic complete; VAE off-manifold claim not
admitted**. The saved official and full-Q8 final latents have the same model
revision, prompt, conditioning, seed 7, 40-step Euler schedule, and
`32x32x64` normalized layout. A hash-gated scratch run used the pinned
Diffusers `AutoencoderKLQwenImage21`, config, weights, and CPU/F32 placement
for both endpoints. On the *same official latent*, the packaged renderer and
the pinned pipeline-style VAE decode produced pixel-identical RGBA images;
each endpoint also reproduced its saved PNG oracle pixel-for-pixel. This
tests the CPU/F32 decode route and its source pins, not a native Metal VAE or
whether the final latent is on the VAE training manifold.

An additional single-seed control applied a signed channel permutation to
the full-Q8-minus-official residual in VAE-input space. It preserved every
latent token's residual L2 and zero/nonzero support (maximum token-norm
error `3.55e-15`), preserved global L2 (`101.528842`), and changed direction
(actual/control cosine `-0.010108`). The predeclared face crop was pixels
`x=[320,380), y=[150,219)`; it is **not** an eye-only mask.

| RGB difference versus official decode | Actual full-Q8 residual | Equal-norm directional control |
| --- | ---: | ---: |
| Face-crop MAE (0-255) | 4.409179 | 4.740741 |
| Face-crop RMSE (0-255) | 6.391382 | 6.762500 |
| Full-image RMSE (0-255) | 8.576012 | 6.785575 |

By MAE and RMSE, the actual residual was not more damaging than this control
in the face crop, while the full-image RMSE ordering reversed. The result
therefore does not support a face-specific decoder cliff for the actual
residual under this one equal-norm discriminator. Direction plainly matters
to decoded pixels, but one artificial off-trajectory direction cannot
establish VAE manifold membership, refute every decoder sensitivity,
explain eye defects, or locate the upstream drift. The packaged renderer
and pinned pipeline show no CPU/F32 decoder-path mismatch on the official
endpoint; the full-Q8 pipeline decode matches its separately saved oracle.
Continue isolating
Qwen3-VL/DiT sources and require a full same-seed trajectory plus decoded
image A/B before promoting a quality change.

Scratch report:
`/private/tmp/qwen21-vae-same-latent-pjiJbs/report.json` (SHA-256
`b6274bf87f49959ffd281d75bc50ee31c5b9e69a`); runner SHA-256
`acea75ebf6fb70d7f06fe94ce1e2dc0db1ad19a6b4bce098629cd9147889718e`.
The run exited 0 under `run_safe.sh` with a 1200-second limit, 16-GiB RSS
limit, at least 50% free system memory, and a quiet-host gate. Refresh this
evidence if the latent bundles, crop, VAE source/config/weights, CPU library
overlay, renderer, or scratch artifacts change.

## Not admitted by this slice

- A production-scale, end-to-end resident Metal pipeline or native text encoder
  and VAE. A decoded image exists through the hybrid reference components, but
  is not a fully native decoded-image path. On the no-prefix route, layout
  metadata,
  sinusoidal timestep input, and text normalization/projection are still built
  on the CPU, and the final output is read back. The causal-prefix hit route
  skips condition-image projection for an ordered image-only target suffix,
  but still performs the timestep projections and a full-token output head.
- Production-resolution throughput, image-quality, or end-to-end latency from
  the synthetic-input profiles. The exact attention kernel remains
  correctness-first and quadratic in token count; its share did grow across
  the measured 1153- and 2049-token shapes, but behavior on other input
  distributions and a faster replacement remain unproven. The tested
  one-SIMD-group replacement is explicitly rejected at the measured shapes.
- A speedup from either Q8_0 batch projection or register reuse on other GPU
  families, quantization variants, or untested sequence lengths. Automatic
  register reuse is limited to the measured M2 Max batch corridor, with an
  explicit rollback switch.
- A compressed or bounded-memory prefix cache. The admitted implementation
  stores per-layer prefix K/V as F32 Metal buffers and therefore trades memory
  for repeated-step projection savings.
- A claim that a readable GGUF has acceptable image quality.
- A custom weight format derived from the resident-KV adaptive QBit codec.
- Trusting repository or file labels (`Q4`, `dynamic`, `HQ`) over tensor data.

## Guard and next transition

The raw-input certificate and GPU cache build/hit are admitted only for the
supported BF16 top-level route and a closed causal prefix. The older
host-projected route remains for unsupported weights. The local batched Q8_0
route keeps the prior GEMV path as an environment-controlled rollback; its
additional GPU allocation is zero because it reuses existing inputs, outputs,
and mmap-backed weights. Larger-token profiling still identifies attention as
a candidate, but removing per-key barriers by assigning one SIMD group to each
query/head did not pass the full-forward latency gate. At the tested real
256x256 prompt, Q8_0 Q/K/output projections dominate the diagnostic phase
profile; the first input-reuse tile failed the full-forward latency gate, while
register-local reuse passed the bounded 513-token gate. Keep the original
batched kernel as the immediate rollback. Before widening beyond exact M2
Max/batch `>=256`, repeat a full-forward paired A/B with exact output parity
on each new device, shape, and model packing. At larger token counts,
attention's measured share grows, so reprofile before assuming projections
remain the dominant target. Text encoding, sampling, and VAE decode remain
separate frontiers.

The model-backed checks are:

```bash
QWEN_IMAGE21_GGUF=/path/to/Qwen-Image-2.1-Q4.gguf \
  QWEN_IMAGE21_CONDITIONING=/path/to/qwen_image21_conditioning.json \
  SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk \
  crystal spec spec/qwen_image21_flow_match_spec.cr \
    spec/qwen_image21_transformer_spec.cr \
    spec/qwen_image21_weights_spec.cr spec/qwen_image21_metal_spec.cr \
    spec/qwen_image21_resident_metal_spec.cr \
  --link-flags="$(pwd)/build/bridge.o -framework Metal -framework Foundation -lc++"
```

## Falsifiers

- A real candidate contains an unimplemented tensor type.
- A `comfy.gguf.orig_shape.*` entry changes the tensor element count.
- Any required top-level or per-block tensor is absent, duplicated, or appears
  under an incompatible architecture.
- A full candidate is shorter than the last tensor extent declared in its
  directory.
- Any real block projection lacks a strict Metal route or exceeds the declared
  CPU/Metal tolerance.
- A resident stack uses more than one command buffer or performs an
  intermediate host readback for one outer-transformer evaluation.
- The resident final head reads back a hidden state, uploads a normalized
  intermediate, or issues a second command buffer before the output projection.
- Prefix caching changes a prefix hidden state, key, or value when only the
  target latents and FlowMatch timestep change.
- A changed prefix input or block configuration reuses the prior prefix cache
  instead of rebuilding it.
- A raw-input certificate reuses K/V after an encoder, condition-image,
  `t=0` row, prefix layout, or weight-identity change, or a prefix query can
  attend a target key while the target is omitted from cached prefix work.
- A closed resident cache hit reprojects condition-image rows, or the target
  suffix is not an ordered image-only sequence and still enters the cache path.
- Diagnostic phase splitting changes the forward output, or the Q8_0 batch
  route fails parity on Q/K/output shapes or loses its paired full-forward
  latency advantage at the tested token counts.
- A proposed attention replacement changes same-image bidirectional,
  cross-block causal, or invalid-key semantics; fails full-forward parity; or
  only improves its isolated phase while regressing paired one-command-buffer
  rebuild/hit latency or adding quadratic-size scratch.
- A later image-quality corpus shows that the selected mixed quantization
  policy is worse than its declared baseline.
