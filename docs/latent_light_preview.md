# Lighting preview lab

This is an opt-in 512 × 512 portrait experiment on Apple Silicon. It does
not change Studio defaults. The lab uses one frozen SceneLightResponse head,
one source latent, and its matching native VAE per process. It does not run
denoising or synthesize information about a new pose or scene.

## Using the example

With the project's Metal bridge built, compile from the repository root.

```sh
crystal build --release examples/qwen_image21_light_preview.cr -o /tmp/light-preview \
  --link-flags="-fuse-ld=/usr/bin/ld $PWD/build/bridge.o -framework Metal -framework Foundation -lc++"
/tmp/light-preview qwen HEAD_DIR SOURCE.f32 VAE_DIR 18871
```

Open the loopback URL printed after initialization. Use `ideogram` with the
matching head and checkpoint for the second codec. The input is one native
32 × 32 HWC Float32 little-endian array, 64 channels for Qwen and 128 for
Ideogram. Ideogram requires decoder packing, which differs from reference
packing. HEAD_DIR contains the scene response weights and metadata, not
the auxiliary local decoder. Trained weights and portraits are external.

Drag the light slider to inspect a draft. Release for a full-quality frame.
Keyboard changes settle for 220 ms. Original shows the VAE reconstruction
of the source. Undo and Redo restore native RGBA and Float32 latents together.
The lab keeps the original and up to eight edits in memory. All tabs share
one session. The example binds only to 127.0.0.1 and keeps a resident VAE.
Stop the process to free its buffers. GPU work uses the project Metal lease.

## Two different reuse boundaries

**Lighting.** For a fixed source, the head evaluates the same latent response
at the original light, zero and the reversed light. For each, the VAE retains
normalized activations immediately before the final SiLU. A Metal blit saves
the features before the original in-place tail runs. The cost of this setup
is three full decodes. The three feature maps plus scratch occupy 576 MiB
for Qwen or 512 MiB for Ideogram, excluding the VAE, outputs and history.

During a drag Metal interpolates adjacent feature maps, evaluates SiLU and
projects through the frozen 3 × 3 output weights. One SIMD group reduces each
output pixel. Interpolation and reduction are approximate. No RGB overlays
or color corrections are used. A final edit evaluates the requested latent
from the original. Only a byte-identical latent can reuse a completed anchor.
All other final edits use the unmodified numerical path of the full decoder.
A failed decode leaves history intact. Start a fresh process for a different
source, codec, head, checkpoint or edit path.

**Sparse changes.** The separate `LatentPreviewDecoder` experiment uses a
small convolutional network. Its local support allows exact invalidation
of the affected rows across each convolution and subpixel shuffle. Small
and full SGEMM shapes can round differently. This experiment is excluded
from the light slider because it loses fine portrait detail. Its locality
does not establish sparse equivalence for the full VAEs, which include
spatial attention and, for Ideogram, GroupNorm.

To train a local decoder offline on macOS with MLX and NumPy, pass a JSON
array of records with a scene `id`, a `train` or `valid` split, and relative
`latent` and `rgba` paths. Use source-group-disjoint splits. Each target is
a raw 512 × 512 RGBA8 frame. The training script exports per-channel
normalization and four OHWI layers. Inference uses Crystal and Accelerate.

```sh
python3 scripts/qwen_image21_train_latent_preview.py manifest.json qwen out --steps 3500
crystal spec spec/qwen_image21_{scene_light_response,latent_preview_decoder,light_feature_cache,light_preview_session,vae}_spec.cr \
  spec/ideogram46_vae_decode_spec.cr \
  --link-flags="-fuse-ld=/usr/bin/ld $PWD/build/bridge.o -framework Metal -framework Foundation -lc++"
```

The specs cover an independent convolution oracle, edge invalidation,
reversion, a GPU feature impulse, draft isolation, history eviction, and
failed commits. For a real image, compare preview and independent full VAE
at 25% and 75%, neither of which is an anchor. Verify committed latents and
PNG bytes separately. `window.previewStats` records input to the first
animation-frame callback after the canvas write. It cannot measure physical
display scan-out. Only samples still current at that callback are recorded.

## Optional learned feature correction

Supply a final predictor directory after the port to enable the experiment.
Omit it to recover the linear preview. Neither mode changes the exact decoder,
the source latent, or history. The model is specific to the native VAE,
lighting head and 512-square path used to collect its examples. Refit after
changing these. The loader checks codec, shape and finite weights. It cannot
detect a different checkpoint of the same shape.

For each spatial location, let A, B and C be the normalized pre-SiLU vectors
at 0%, 50% and 100%. A two-layer network predicts two corrections, one
for each interval. During fitting, a fixed shortcut adds (2B - A - C) / 8
to each prediction. This is the midpoint correction from fitting a single
quadratic through all three anchors. A 96-unit ReLU layer learns the remaining
error. Export folds normalization into layer one and implements the shortcut
with paired positive and negative ReLUs. The optional control exports the
shortcut alone. Use it to measure how much the trained part contributes.

The native lab runs the network once per scene in 1024-row Accelerate
batches. The two Float32 maps add 288 MiB for Qwen and 256 MiB for Ideogram.
During a drag, the Metal kernel adds the interval's correction multiplied by
4u(1-u) to the interpolated vector before SiLU, where u is the local fraction.
The correction vanishes at all three anchors. A general lighting response can
be asymmetric between the anchors. The preview can differ from exact output
and does not establish physically correct illumination.

### Offline reproduction

Build the teacher with the same link flags as the lab. Use a fresh output
directory for one codec and one frozen lighting head. Each source must have
a unique basename. This example uses shell brace expansion.

```sh
crystal build --release examples/qwen_image21_light_feature_targets.cr -o /tmp/feature-targets \
  --link-flags="-fuse-ld=/usr/bin/ld $PWD/build/bridge.o -framework Metal -framework Foundation -lc++"
/tmp/feature-targets qwen HEAD_DIR VAE_DIR data/qwen \
  z/qwen/{a0-0,b0-4,c0-0,d0-4,f0-0,g0-4,h0-0,i0-4,j0-0,k0-4}.f32
python3 spec/qwen_image21_feature_residual_spec.py
python3 scripts/qwen_image21_train_feature_residual.py data/qwen qwen models/qwen \
  --control control/qwen --train a0-0 b0-4 c0-0 d0-4 f0-0 g0-4 h0-0 i0-4 --valid j0-0 k0-4
/tmp/light-preview qwen HEAD_DIR SOURCE.f32 VAE_DIR 18871 models/qwen
```

Repeat with ideogram and matching paths. The teacher exports five Float32
arrays per scene (720 MiB for Qwen, 640 MiB for Ideogram) plus the frozen
projection and bias. Keep identities disjoint across splits. The trainer
rejects shared names and byte-identical initial features. It cannot detect
two different photographs of one person. It samples uniform 8×8 patches,
uses the 25% and 75% features as targets and combines normalized feature
error with bright-weighted RGB error through a differentiable approximation
of the frozen projection. Selection uses only validation patches. The
export includes metrics, split identifiers and source hashes in selection.json.

Evaluate all three previews on an independent portrait with full native
decodes at 12.5%, 25%, 37.5%, 62.5%, 75% and 87.5%. Compare both eye regions
and their brightest 5% of reference pixels separately from whole-frame error.
Bright pixels in a rectangle may include skin and sclera. Check extra bright
pixels outside the selected set as well. Time startup separately from
interleaved warm previews, then check browser frame callbacks and exact
commit, undo and redo bytes with and without the optional directory.

### Optional spatial context

The pointwise predictor sees only one feature vector at a time. To test
whether neighboring vectors help with thin highlights and shadow edges,
reuse the teacher maps above. Use separate directories for the two trials.

```sh
python3 scripts/qwen_image21_train_feature_residual.py data/qwen qwen spatial/qwen \
  --spatial --train a0-0 b0-4 c0-0 d0-4 f0-0 g0-4 h0-0 i0-4 --valid j0-0 k0-4
python3 scripts/qwen_image21_train_feature_residual.py data/qwen qwen refined/qwen \
  --refine models/qwen --train a0-0 b0-4 c0-0 d0-4 f0-0 g0-4 h0-0 i0-4 --valid j0-0 k0-4
/tmp/light-preview qwen HEAD_DIR SOURCE.f32 VAE_DIR 18871 refined/qwen
```

Repeat with the Ideogram codec and its own teacher, pointwise export and
output paths. The first trial trains all layers jointly. The second freezes
a version 1 pointwise export and fits only eight differences per hidden unit.
It requires the original width, ordered split and hashes of the initial
features. Use the same lighting head and VAE throughout. Initial hashes
alone cannot detect a change to the other target maps.

Both trials use the same 8×8 targets as the pointwise run. The input adds
one row or column of real context on every side, clamping at image edges.
Only the learned channels mix spatially, immediately before ReLU. With
96 units the filter adds 768 trainable coefficients. In the frozen trial
the update is `h + sum(k_i * (neighbor_i - h))`, preserving constant fields.
Export multiplies the first affine map by `g = 1 - sum(k_i)` and stores
`k_i / g` as the neighbor taps. Near-zero gain aborts export.

Version 2 metadata sets `spatial` to `depthwise3x3_clamp` and records
`context_channels`. The extra file `spatial.f32` is row-major Float32 in
[3, 3, context_channels] order. The stored center must be zero as the
runtime adds the center once. Native inference uses eight scanlines per
stripe plus two halo rows during cache construction. Both versions keep
the same two correction maps and run the same Metal kernel while dragging.
Omitting the predictor still selects linear interpolation.

Compare both exports with the pointwise control. Also replace each neighbor
by the center to test whether an apparent gain survives without spatial
information. Keep the full native references fixed. Measure the five
brightest reference pixels in each iris region and separate the error in
the horizontal shadow gradient from the error in cheek-to-bridge contrast
on both sides. On one held-out portrait the frozen trial reduced gradient
error for both codecs but increased contrast error. Lower mean feature
error alone is insufficient to select a default. Full decodes measure
preview fidelity and cannot validate the physical lighting of the scene.

### Multiscale features and separate lighting losses

Use the same pointwise checkpoint, scene split and 8×8 targets as above.
The two new switches are independent. The following example fits the
combined adapter. Run it for each codec using its own teacher and weights.

```sh
python3 scripts/qwen_image21_train_feature_residual.py data/qwen qwen detail/qwen \
  --refine models/qwen --multiscale --detail-loss \
  --train a0-0 b0-4 c0-0 d0-4 f0-0 g0-4 h0-0 i0-4 --valid j0-0 k0-4
/tmp/light-preview qwen HEAD_DIR SOURCE.f32 VAE_DIR 18871 detail/qwen
```

For a controlled comparison, keep `--refine` and change only the two new
switches. Always write each run to a fresh directory.

| Extra switches | Context | Objective |
| --- | --- | --- |
| Neither | 3×3 | Original |
| `--detail-loss` | 3×3 | Original plus both lighting terms |
| `--multiscale` | Two rings | Original |
| Both | Two rings | Original plus both lighting terms |

The two rings sample eight neighbors each at dilations 1 and 4. Sixteen
taps per learned channel cover a sparse 9×9 footprint with a single center.
The 96-unit adapter trains 1,536 parameters. It reads 16×16 inputs with
real context around the same 8×8 centers. Replication occurs only at the
image boundary. Version 3 adds `dilations: [1, 4]` and sets `spatial` to
`depthwise3x3_multiscale_clamp`. The weight layout is [2, 3, 3, width]
with both stored center entries zero. The frozen export folds the center
gain over all sixteen taps. Native cache construction uses 32 scanlines
plus four halo rows per side. Temporary storage grows during setup. The
persistent correction maps and Metal preview operations are unchanged.

The original objective is bright-weighted RGB MAE plus 0.9 times scaled
feature MAE. With `--detail-loss`, training and checkpoint selection add
0.4 times each of two errors on the 6×6 projected tiles, in 8-bit luma units.

- The highlight term weights interior luma errors by target brightness
  and positive contrast with the four immediate neighbors. A small floor
  keeps the denominator positive, even on black inputs.
- The shadow term compares signed differences of 2×2 luma averages spaced
  four pixels apart horizontally and vertically. It ignores a uniform
  exposure offset. The original objective still penalizes that offset.

Both terms apply across all patches. Neither requires face locations.
A specular eye reflection, a white garment and a sharp texture can all
produce bright peaks. Likewise, four-pixel contrast is a local signal
and does not directly constrain the entire cheek-to-nose difference.
Check both effects on the same held-out portrait and report light positions
other than 25% and 75% separately. Compare timing after the cache is built
and verify exact history against independent full decodes.

In the 512×512 trial with seed 1931, both codecs improved the validation
contrast objective on J and K. Across six light positions on one separate
portrait, mean iris error against full decode fell from 3.05 to 2.54 for
Ideogram and rose from 3.10 to 3.48 for Qwen relative to the frozen 3×3
adapter. Nose edge error increased for both. Median input-to-animation-callback latency
remained 16.6–16.7 ms in headless Chromium on an M2 Max. These checks
support opt-in evaluation only. Repeat them after changing the portrait,
codec, lighting head, feature layout or preview timing boundary.
