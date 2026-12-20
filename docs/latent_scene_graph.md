# Latent Scene Graph for Image Studio

**Current scope** — Scene Lab is an isolated, known-geometry experiment at
`/scene-lab`. It starts from the [single receiver experiment](latent_cast_shadows.md)
at 37e794c2. An orthographic camera can see the same sphere at two heights
while a light casts two different shadows. Height and light visibility must
therefore survive between edits. A score on the raised surface alone misses
the continuation of the shadow on the table.

## What runs today

The [scene](../src/ml/models/qwen_image21/studio/scene_graph.cr) has one
movable sphere, one raised slab, a table, a directional light with finite
spread and a fixed camera. Units run from 0 to 192 with Y down and Z toward
the camera. Azimuth follows the cast shadow. The sphere stays above the
slab. Direct light is sampled with 13 rays on the receiving surface at its
own height. Light already intercepted by the slab cannot be removed twice.
The sphere highlight uses the central direction. There is no indirect light.

A drag edits XY. Sliders control XYZ and the light. The URL fragment
`#v1/x/y/z/azimuth/elevation` saves a committed pose after a short pause.
Up to 100 undo operations live in the tab until reload. The editor rebuilds
from absolute state on every request. The browser coalesces pending poses,
shows intermediate frames only within their owning gesture and enables
downloads only for a completed current pose. Editing geometry needs no Metal
worker. The lab never updates a Studio document or invokes a denoiser.

The two output paths have distinct jobs.

* The 512² preview shades the geometric scene directly in Crystal. Only
  immutable unlit receiver material is cached (6 MiB, lazy, scoped to this
  fixed geometry). Every pose recomputes visibility and lighting. The cache
  must be keyed or invalidated before supporting new materials or cameras.
* Each optional [native projection](../src/ml/models/qwen_image21/studio/scene_adapter.cr)
  consumes a 96 × 96 field of coverage, masked diffuse and specular terms,
  slab membership, visible direct light and normalized height. The prediction
  uses 8 × 8 patches, a shared 64-wide layer, a residual 3 × 3 convolution,
  a codec-specific output and the per-site mean of training latents.
  Ground-truth renders and corresponding VAE encodes serve as offline targets.
  No RGB input is supplied to the projection. Geometry already supplies
  shadow visibility. The network learns to encode the result.
* The export is a headerless little-endian float32 tensor for a 192² decode.
  Qwen Image 2.1 uses 12 × 12 × 64 and Ideogram 4.6 Dev uses 12 × 12 × 128.
  The same projection and serialization feed both download and inspection.
  Neither model's weights are changed.

## Inspect a projected latent in Studio

In the toolbar above the canvas, select Qwen or Ideogram and click **Decode
preview**. The [native decoder](../src/ml/models/qwen_image21/studio/scene_decode.cr)
runs once on the server for that request. Studio validates the 192 × 192 PNG
and scales it for display. The geometric view remains available. The browser
keeps one image per codec for the current pose, so switching back to an
already decoded view requires no further request. Editing position or light,
Undo and Redo release both images and return to geometry. Late results from
another view or pose cannot replace the canvas. Undo restores the five pose
values and recomputes the preview, with no reverse warp.

A configured projection enables raw export. Inspection additionally requires
an absolute path to the trusted codec executable and a local component
directory for that model. The server accepts only a pose and a fixed codec
name, creates a temporary directory per job and rejects overlapping decodes
with 409. An unavailable decoder returns 503. Changing views does not kill
an in-flight process. Model load time is included in the server timing.
This is a fixed synthetic scene. Both projections can distort boundaries,
highlights and texture. They do not encode an arbitrary imported photograph.

On 2026-12-20, on the M2 Max, the default and Split shadow poses gave four
PNG files byte-identical to separate native decodes of the corresponding
downloaded tensors. The default-pose browser check exercised both cached
views, discarded a deliberately late image after Redo and preserved geometry
on a simulated 503. The first Qwen request took 13.63 s. With warm file
caches one subsequent browser run measured 1.32 s Qwen and 0.48 s Ideogram,
each still using a new process. Geometry measured 17.1 ms p95 over 24 slider
edits to the next animation frame. These samples are not throughput bounds.
Repeat after changing adapters, VAE weights, codec, browser or GPU settings.

## Evidence from the first run

The [generator](../examples/qwen_image21_scene_dataset.cr) used seed 614233.
180 poses trained each adapter, 16 selected the checkpoint with minimum
validation MSE over 260 epochs (Adam, seed 42), and 12 held-out pairs tested
XY or height changes under fixed light per pair. Shapes, camera and textures
are shared across all splits. The two views of each pair are correlated.
This measures interpolation within one scene.

| Native decoder input | Slab soft IoU ↑ | Table soft IoU ↑ | RGB MAE ↓ |
| --- | ---: | ---: | ---: |
| Qwen round trip | 0.915 | 0.878 | 0 |
| Qwen projection | 0.708 | 0.521 | 4.05 |
| Qwen other pose | 0.056 | 0.056 | 10.07 |
| Qwen without sphere shadow | 0 | 0 | 3.88 |
| Ideogram round trip | 0.910 | 0.875 | 0 |
| Ideogram projection | 0.647 | 0.441 | 4.27 |
| Ideogram other pose | 0.057 | 0.056 | 10.36 |
| Ideogram without sphere shadow | 0 | 0 | 4.04 |

The [scorer](../scripts/qwen_image21_scene_score.py) measures attenuation
against the same decoder's shadow-free control and compares the footprint
to geometric coverage. The score includes false darkening elsewhere on that
receiver and excludes a margin around the ball. At least 80 visible shadow
pixel equivalents qualify a surface (22 slab poses, 12 table poses).
RGB MAE is against the corresponding native round trip, in 8-bit levels,
over all 24 poses. All reference and shadow-free controls are evaluation only.

Both projections beat the stale control for frame MAE and both controls for
footprint IoU. Even when only height changes, projection MAE was 4.09 vs 7.39
stale for Qwen and 4.32 vs 7.59 for Ideogram. The shadow-free oracle still
has lower whole-frame MAE than either prediction. Inspect test06a and test06b
for lost highlights, distorted outlines and changed texture. Table shadow
centers passed the localization check in only 10/12 and 7/12 eligible poses
respectively. Just one complete pair per codec qualified for table centroid
displacement. Smooth table motion remains unproven.

On the M2 Max the 24 HTTP exports per codec repeated byte-for-byte in
reverse order. Maximum absolute disagreement with MLX was 2.63e-6 or less
for Qwen and 5.25e-6 or less for Ideogram (gate 1e-4). Median native export
times were 7.30 and 7.76 ms. Median native decoder calls on the 24 projected
latents took 219 and 134 ms respectively with the wide Metal kernels. These
are separate timings, excluding model loading.

The unlit material cache reduced median server preview time over 24 poses
from 13.65 to 6.49 ms with identical RGBA bytes. Three warmed headless
Chromium runs measured 16.7–16.8 ms p95 over 24 slider edits each, ending
at the first animation frame after the canvas write. This is a browser proxy
for the 33 ms target and excludes physical display scanout. A 40-move drag
produced 37–39 in-gesture writes. Rejecting every superseded frame produced
zero. Browser undo restored the original canvas and both exports exactly.
Firmware, load, browser scheduling, fixture, material or codec changes
require fresh measurements.

## Reproduction

Use the native macOS checkout with a built Metal bridge. Set QWEN to the
components directory, GGUF to the local Qwen weights, IDEOGRAM to the
BF16 component directory and LAB to a fresh output directory. Use a Python
environment with MLX, NumPy and Pillow. For browser checks install
playwright-core and its Chromium in the development environment. The Studio
itself has no Python or browser automation dependency.

```sh
mkdir -p "$LAB"
link="-fuse-ld=/usr/bin/ld $PWD/build/bridge.o -framework Metal -framework Foundation -lc++"
crystal spec spec/qwen_image21_studio_*_spec.cr spec/qwen_image21_scene_*_spec.cr --link-flags="$link"
node web/qwen_image21_studio/scene_lab.test.js
python3 -m unittest discover -s spec -p 'qwen_image21_scene_*_spec.py'
crystal build --release examples/qwen_image21_scene_dataset.cr -o "$LAB/dataset"
crystal build --release examples/qwen_image21_relight_codec.cr --link-flags="$link" -o "$LAB/codec"
crystal build --release examples/qwen_image21_studio.cr --link-flags="$link" -o "$LAB/studio"
d="$LAB/data"
"$LAB/dataset" "$d"
export COGNI_IMAGE_VAE_CONV_CONTIGUOUS=1 COGNI_IMAGE_VAE_IMPLICIT_MMA=1
export COGNI_IMAGE_VAE_IMPLICIT_MMA_WIDE=1 COGNI_IMAGE_VAE_IMPLICIT_MMA_32X32=1
for m in qwen ideogram; do
  model="$QWEN"
  if [ "$m" = ideogram ]; then model="$IDEOGRAM"; fi
  "$LAB/codec" encode "$m" "$model" 192 "$d/z/$m" "$d"/frames/*.png
  python3 scripts/qwen_image21_scene_adapter.py train --root "$d" --codec "$m" --output "$LAB/models" --epochs 260
  python3 scripts/qwen_image21_scene_adapter.py predict --root "$d" --codec "$m" --weights "$LAB/models" --output "$d/mlx/$m" --split test
done
export COGNI_IMAGE_SCENE_CODEC="$LAB/codec"
export COGNI_IMAGE_SCENE_QWEN_DIR="$QWEN" IDEOGRAM46_BF16_MODEL_DIR="$IDEOGRAM"
COGNI_IMAGE_SCENE_ADAPTER_DIR="$LAB/models" "$LAB/studio" "$QWEN" "$GGUF" "$LAB/library" 18974
```

Leave the server running and use a second shell with the same path and
Metal settings. Missing adapters leave the procedural preview available.

```sh
d="$LAB/data"
node benchmarks/image_studio/scene_lab.cjs http://127.0.0.1:18974 "$LAB"
node benchmarks/image_studio/scene_lab_decode.cjs http://127.0.0.1:18974 "$LAB"
for m in qwen ideogram; do
  model="$QWEN"
  if [ "$m" = ideogram ]; then model="$IDEOGRAM"; fi
  "$LAB/codec" decode "$m" "$model" 192 "$LAB/replay" "$LAB/export-$m.f32"
  cmp "$LAB/replay/export-$m.png" "$LAB/native-$m.png"
  python3 scripts/qwen_image21_scene_verify.py "$d" "$m" --port 18974
  "$LAB/codec" decode "$m" "$model" 192 "$d/png/$m" "$d/z/$m"/test*.f32 "$d/native/$m"/*_pred.f32
  python3 scripts/qwen_image21_scene_score.py "$d" "$m" > "$LAB/score-$m.json"
done
```

## Next experiments and stopping conditions

1. **Preserve known detail.** The [marked pendant experiment](latent_marked_move.md)
   found that context helps Ideogram on grid-aligned moves. Qwen still distorts
   the face and neither codec retained fine detail on fractional moves. Keep
   these cases as regression probes. Isolate subcell motion at fixed lighting
   before adding more learned shadow corrections. Require preserved mark count,
   engraving and texture as well as correct shadows on both receivers.
2. **Separate observations from completions.** Track per-surface provenance
   (observed, inferred, generated or unknown), pose, camera and light
   visibility. Evaluate known geometry first, then estimates from one view
   and several. Generate missing content or requested changes on demand.
   Reuse accepted completions across views. A hidden product surface cannot
   be certified from a single photograph.
3. **Make interaction incremental.** Invalidate changed geometry, old and
   new occlusion, highlights, contacts and disocclusions, including dependent
   objects outside the selection. Check against full recomputation. Add a
   fast neural preview only after measuring its quality and input-to-frame
   latency against the full native decoder.
4. **Extend to motion.** Hold out entire trajectories, test flicker, repeated
   edits, viewpoint changes, path independence and A → B → A. Score physical
   reverse motion separately from exact restoration of a saved revision.

The lab can be removed in one feature revert. Its URL and optional external
adapter directory are independent of existing Studio documents.
