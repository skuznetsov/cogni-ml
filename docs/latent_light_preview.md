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
