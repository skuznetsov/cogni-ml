# Local Image Studio

Image Studio runs Qwen-Image 2.1 and optionally Ideogram 4.6 Dev on Apple
Silicon. The browser connects to a loopback Crystal server. The native
executables load local checkpoints and emit PNGs. Qwen Studio reuses a
native VAE decoder process for generation and editing. The studio's
data directory holds the document and revision history.

The [warmed Studio benchmark](../benchmarks/image_studio/README.md)
compares both attention paths on the same four prompts, checks every
latent and PNG, and reports seconds per frame, GPU joules per frame and
back-to-back throughput.

## Build and run

From the repository root:

```sh
make qwen_image21_studio
make ideogram46_native     # optional
```

Point Qwen at the native components and a supported Q4 GGUF. To enable
Ideogram, provide its official BF16 and packed NF4 or FP8 snapshots.
Use separate directories for the checkpoints and document data.

```sh
export IDEOGRAM46_BF16_MODEL_DIR=/absolute/path/to/ideogram-bf16
export IDEOGRAM46_PACKED_MODEL_DIR=/absolute/path/to/ideogram-nf4
export IDEOGRAM46_ENABLE_EDIT=1

QWEN_IMAGE21_ATTENTION_TILE=1 QWEN_IMAGE21_ATTENTION_BF16_STAGES=0 \
  scripts/run_safe.sh build/qwen_image21_studio 43200 28000 \
  /absolute/path/to/qwen-model /absolute/path/to/qwen.gguf \
  /absolute/path/to/studio-data 8721
```

Open <http://127.0.0.1:8721>. Stop the server with Ctrl-C. The two
models share one serial job slot. The one-shot native stages release their
checkpoints on exit. The outer resource guard covers the Studio process tree.

For Ideogram generation, choose 512×512 or 1024×1024 in **Output size**.
Both sizes use the 12-step schedule. API clients can read the available
square sizes from `generation_sizes` in `GET /api/status`.

### Optional local Qwen 4 prompt suggestions

`make qwen_image21_studio` also builds `qwen4_scene_prompt`. To enable it,
set both paths before starting Studio. These examples use the two local
Qwen4-35B-A3B UD-IQ4_XS GGUF shards.

```sh
export COGNI_IMAGE_STUDIO_QWEN4_MODEL=/absolute/path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
export COGNI_IMAGE_STUDIO_QWEN4_PLE=/absolute/path/to/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf
```

Choose a model and output size, enter a scene and click **Enhance with
Qwen 4**. Review the suggested text, edit it and choose **Use prompt** or
**Discard**. **Restore original** brings back the initial text in the
current form. Generation still requires a separate click. Drafts are
temporary and do not create image revisions.

Qwen Image gets an English visual description. For Ideogram, a second pass
adds style and spatial layout using a subset of the
[Ideogram caption schema](https://github.com/ideogram-oss/ideogram4.6/blob/main/docs/prompting.md#json-caption-schema).
The original wording of inscriptions in double quotes or guillemets is
checked before the suggestion is shown. Review counts, positions and
lettering before rendering. This feature is for text-to-image only.
Both image models continue to use their existing text encoders.

`GET /api/status` exposes `prompt_enhancer.available`. Send a JSON object
with `model`, `prompt`, `width` and `height` to `POST /api/enhance-prompt`
to receive `prompt` and `elapsed_ms`. The one-shot Metal worker runs
locally in the Studio job slot, with an 8192-token context and a 180-second
deadline. Studio unloads resident image workers first to limit peak memory,
so the next render can incur a cold start. A failed suggestion leaves the
source text intact.

### Runtime options

On M2 Max, set `IDEOGRAM46_ATTENTION_LONG_ORDERED=1` with
`IDEOGRAM46_ATTENTION=original` to enable ordered attention for
1024×1024 generation without references and 4,097–4,608 joint rows.
This mode now reads K/V directly by default. For the staged kernel,
set `IDEOGRAM46_ATTENTION_LONG_DIRECT=0` and restart Studio.

For diagnostics, `IDEOGRAM46_STEP_TIMING=1` logs GPU seconds and
command counts for each denoising step. `IDEOGRAM46_STEP_LATENT_DIR`
writes one FP32 latent per completed Euler update. Give each run a
new path under an existing directory. The worker refuses to overwrite
an existing directory. Move the trace before the next request or
unset the variable for normal use.

Set `COGNI_IMAGE_STUDIO_RESIDENT_CONDITIONING=1` to keep a native text
worker between generation jobs for the active model. When the existing
M2 Max BF16 Metal projection path is active, the worker also keeps the
read-only Qwen3VL shard mappings. Each request releases its Metal views
and lease before denoising starts. The first accepted job for another
model reaps the old text worker before running either generation or
editing. Editing uses its one-shot conditioning path. A changed
checkpoint or failed worker falls back to one-shot conditioning for the
job.

Qwen loads the VAE lazily at the first decode. The worker releases its
Metal lease between requests and keeps its decoder weights across model
switches. Changing the VAE checkpoint or configuration replaces the
worker at the next Qwen decode. The Studio reaps a failed worker and
retries that decode once with the existing one-shot decoder. Closing
the Studio releases the resident worker's memory.

Set `QWEN_IMAGE21_STUDIO_RESIDENT_VAE=0` before starting Studio to
use one-shot decoding on a memory-constrained host. Set
`QWEN_IMAGE21_STUDIO_TIMING=1` to log native stage timings, VAE cache
hits, and the worker's Metal allocation counters to stderr. The
standalone generation script uses one-shot decoding by default.

On Apple M2 Max, Qwen Image 2.1 uses the wider Metal tile by default for
eligible 3×3 convolutions in native VAE encode and decode. Set
`COGNI_IMAGE_VAE_IMPLICIT_MMA_WIDE=0` before launching Studio to select the
original MMA tile. Set `COGNI_IMAGE_VAE_IMPLICIT_MMA=0` to use scalar HWIO
convolution or `COGNI_IMAGE_VAE_CONV_CONTIGUOUS=0` to use OIHW convolution.
Ideogram 4.6 enables the wider tile with all three flags set to `1`.

For an experimental 32-pixel by 32-channel VAE tile on M2 Max, set
`COGNI_IMAGE_VAE_IMPLICIT_MMA_32X32=1` before starting a freshly built
worker. This path requires HWIO packing and implicit MMA. For a matched
comparison on both codecs, leave all three flags above at `1` and vary
only the new flag. The 32×32 tile takes precedence for 3×3 convolutions
with stride and padding one and input and output channel counts divisible
by 16. Other shapes keep their existing dispatch. Unset the new flag or
set it to `0` to restore the existing selection. Run
`spec/vae_mma_32x32_parity_spec.cr` on the target hardware to check
channel tails, partial rows, bias and fallback shapes.

To pass denoised latents directly to the VAE on Metal, set
`COGNI_IMAGE_GPU_RESIDENT_LATENTS=1` when starting Studio or either
native generation script. Qwen supports uninterrupted FP32 Euler
generation with the native model's BF16 boundary projections.
Ideogram uses this path for uninterrupted 512×512 generation. The VAE
consumes the final device buffer in the same process after the denoiser
releases its weights. The default direct path loads a fresh Qwen
decoder per job. Ideogram generation at 1024×1024 uses a file-backed
handoff from denoising to decoding. Editing and resumable generation
also use the file-backed path.

Set `QWEN_IMAGE21_STUDIO_RESIDENT_GENERATION=1` together with
`COGNI_IMAGE_GPU_RESIDENT_LATENTS=1` to reuse the decoder in the same
native worker that runs Qwen denoising. It handles uninterrupted FP32
Euler text-to-image jobs without reference images or phase profiling.
The worker releases the DiT after each denoise and holds the decoder
between jobs. Studio schedules one job at a time and the worker
releases the Metal lease between jobs. It exits when Studio starts a
job on another model, starts a file-backed job, or shuts down. Studio
retries a failed worker job once through one-shot native generation.
With Studio timing enabled, `generation_worker_pid` and
`generation_vae_cache_hit` track reuse.

Set `QWEN_IMAGE21_PRESTEP_FAST` before starting Studio to choose how
the direct Qwen worker binds DiT weights. Restart the worker after
changing the setting. The two experimental modes require an Apple M2
Max, one 1024×1024 target and 1–512 text-only prefix rows. Both the
resident and one-shot direct workers support the switch.

- Unset or `0` uses one Metal buffer over the GGUF throughout. This is
  the default and also applies outside the supported geometry.
- `1` binds page-aligned views of individual weights and queues one layer
  ahead while building the prefix cache. Cache hits keep these views.
- `hybrid` uses the same views and lookahead on step 1. Once the stack
  and Euler update complete, it switches to a single buffer over the
  same mapping before step 2. Later steps reuse the prefix cache.

The stepping order, attention settings and shaders stay the same.
The [cold-start measurements](metal-kernel-audit-m2-max.md) cover
first-latent latency and total job time separately. With
`QWEN_IMAGE21_STEP_TIMING=1`, `denoise_prestep_ms` runs from the end of
model loading to the start of step 1. Add the first `elapsed_ms` to
include its Euler update. In hybrid mode `denoise_rebind_ms` measures
the switch between steps, outside both step timers. All three
intervals are already included in `denoise_ms`.

Set `QWEN_IMAGE21_VAE_OVERLAP=1` before launching Studio to prefetch
the decoder when the last Metal batch of the final denoise step is
about to run. This option defaults to off. It applies to single direct
1024×1024 generations with at least two Euler steps on Apple M2 Max. A
cached decoder, paired generation, reference edits and checkpoint jobs skip
this read. The option is independent of `QWEN_IMAGE21_PRESTEP_FAST`.
Restart the generation worker after changing either setting.

An isolated CPU thread reads the decoder and post-quantization weights
in file order through a reusable 1 MiB buffer. It skips the encoder and
temporal upsampling weights. File pages can remain in the system cache.
The owner still releases DiT before building the Metal decoder. A read
error leaves loading and validation to the usual decoder. Early exits
wait for the reader before releasing the worker lease.

On the same cold path, the worker runs one collection after the last
spatial upsample. This lets the runtime reclaim earlier GPU activations
before allocating the last full-resolution residual block. The current
activation and decoder weights stay live. The cost is included in
`vae_decode_ms`. On Apple M2 Max, eligible 1024×1024 decodes also
reclaim temporary Metal buffers by default. Set
`COGNI_IMAGE_VAE_RECLAIM=0` before starting Studio to disable this
behavior. Unset the variable or use `1` to enable it again. Restart
Studio after a change. This setting leaves cold prefetch unchanged.

- Qwen single-image direct generation runs one collection at the same
  upsample boundary on a decoder cache hit. It keeps the cached weights.
  This leaves paired jobs,
  checkpoints and reference edits alone. Step timing logs
  `vae_reclaim_scratch=1` after an eligible decode.
- Ideogram's unmasked file decoder runs a collection after the final
  upsample convolution and after each full-resolution residual block.
  At this size the decoder is a separate process per image. When the
  collection runs or the variable is set, its log includes `ideogram_vae_reclaim` and
  `ideogram_buffer_peak_bytes`.

The [Studio measurements](metal-kernel-audit-m2-max.md) show lower peak
memory on both paths. Allow for variation in end-to-end latency.

With `QWEN_IMAGE21_STEP_TIMING=1`, `vae_overlap_start` identifies the
step and `vae_overlap_bytes` counts the requested weight bytes.
`vae_overlap_done` reports the read duration, the portion completed
before denoise ended and the wait at the decoder boundary. The wait is
included in `vae_load_ms`. Do not add the background duration to wall
time. A failed prefetch reports `vae_overlap_skipped`.

Set `QWEN_IMAGE21_ATTENTION_SPLIT_FIRST=1` with
`QWEN_IMAGE21_ATTENTION_TILE=1` to try split attention while building
the first resident prefix cache on Apple M2 Max. This option defaults
to off. It requires a single 1024×1024 target, 4–512 valid text tokens
without image references, all keys valid and 32 heads of width 128.
The text queries keep the causal mask. The 4096 image queries use the
ordered dense kernel over the original full K/V buffers. Disabling
`QWEN_IMAGE21_ATTENTION_LONG_ORDERED` or
`QWEN_IMAGE21_ATTENTION_DENSE_SUFFIX` with `0` keeps the joint pass.
Paired warmups, other geometries and subsequent cache hits retain
their usual paths. With `QWEN_IMAGE21_ATTENTION_ROUTE_TRACE=1`, the
generation worker reports dispatch counts to stderr once per request.

With `QWEN_IMAGE21_ATTENTION_TILE=1`, eligible resident cache hits
use `qi21_block_causal_attention_cached_uniform` by default. This
requires Apple M2 Max, 32 heads of width 128, one 1024×1024 target,
1–512 text-only prefix rows, valid keys and a fully visible image
suffix. Long ordered and dense suffix attention must both be enabled.
The kernel keeps the ordered Q16/K16 reductions and the eight-key tail.
The first step can still be joint or split. Paired jobs, reference
images and other geometries retain their previous routes.

Set `QWEN_IMAGE21_ATTENTION_CACHED_UNIFORM=0` on the worker to restore
the previous ordered K16 cache hits. On a 12-step job with the split
enabled, the route trace should show 32 masked prefix launches, 32
ordinary dense launches and 352 uniform launches. With a joint first
step the first 64 launches are replaced by 32 joint launches.

To test direct K/V reads on the eligible single-image split or
uniform cache hits, set `QWEN_IMAGE21_ATTENTION_DIRECT=1`. With both
enabled, a 12-step job should trace 32 masked text launches and 384
direct image launches. Disabling uniform cache hits keeps the staged
cache path. The [timing comparison](metal-kernel-audit-m2-max.md)
found no consistent improvement for full requests. Leave the flag
unset for the normal staged kernels.

### Interleaved Q8 projections on cached steps

Enable the existing 4×8 static path and four-channel weights in the
resident generation worker's environment before launch. The
[benchmark profile](../benchmarks/image_studio/baseline-env.json)
already sets the first four switches.

```sh
export QWEN_IMAGE21_LONG_ORDERED_PROJECTIONS=1
export QWEN_IMAGE21_Q8_REGISTER4=1
export QWEN_IMAGE21_Q8_STATIC_SLOTS=1
export QWEN_IMAGE21_Q8_STATIC_8_ROWS=1
export QWEN_IMAGE21_Q8_VEC4=1
```

Leave Q8 batching and register reuse enabled. Unset the last switch or
set it to `0` for the original layout.

The route requires an M2 Max, a single 1024×1024 target with a text-only
prefix, the dense cached suffix and 4096×4096 Q8_0 weights. The first
step, references, paired requests, other sizes and other quantizations
keep their existing routes. The worker packs four output channels at
a time into one private 17 MiB buffer owned by the prefix cache. Each
projection consumes its weights before the next pack in the serial
Metal encoder. The buffer is released when the cache closes.

With `QWEN_IMAGE21_ATTENTION_ROUTE_TRACE=1`, a 12-step run of the Q4
checkpoint should record `qwen_image21_q8_vec4_dispatches count=1056
allocations=1 scratch_bytes=17825792` (11 cached steps × 32 layers ×
Q, K and attention output). The control has no such dispatch record.
The [projection replay](../benchmarks/image_studio/q8_vec4/README.md)
also supports isolated comparison on captured inputs.

### Q5_K accumulator geometry on cached steps

To try 64 channels × 16 tokens per SIMD group, start a fresh resident
generation worker with the [benchmark profile](../benchmarks/image_studio/baseline-env.json)
and set `QWEN_IMAGE21_MM128_Q5_C64T16=1`. The example includes the
required projection flags from that profile.

```sh
export QWEN_IMAGE21_ATTENTION_DENSE_SUFFIX=1
export QWEN_IMAGE21_LONG_ORDERED_PROJECTIONS=1
export QWEN_IMAGE21_Q56_WIDE=1
export QWEN_IMAGE21_Q56_WIDE_128=1
export QWEN_IMAGE21_MM128_Q5_INPUT_FIRST=1
export QWEN_IMAGE21_MM128_Q5_C64T16=1
```

Leave Q5_K batch GEMM enabled. Remove the last switch or set it to
`0` and restart the worker to restore 32×32. The Q8 layout is independent.

The specialization applies to Q5_K gate/up on a dense cached suffix
of one text-only 1024×1024 generation on M2 Max. Each group computes
two bands of eight tokens using the same 64 channels. The threadgroup
still covers 64 channels × 128 tokens with 24 KiB of shared memory.
The K32 panels, K8 update order, local dequantization and final rounding
are unchanged. Step 1, edits, paired requests, other shapes and Q6_K
keep their existing routes.

With `QWEN_IMAGE21_ATTENTION_ROUTE_TRACE=1`, the 12-step Q4 panel logs
`qwen_image21_q5_mm128_dispatches stock=0 c64t16=352` per request
(11 cache hits × 32 layers). The same profile with the switch off
logs `stock=352 c64t16=0`. The counters cover input-first Q5_K MM128
commands after encoding. The [projection replay](../benchmarks/image_studio/q5k_mm128/README.md#accumulator-geometry)
also exercises this pipeline on saved inputs.

### Resident handoff verification and paired requests

For parity checks, also set `COGNI_IMAGE_DUMP_GPU_LATENTS=1` to write
the usual final latent file after decode. Leave this flag unset for
normal generation. With Studio timing enabled, `resident_path=1`
identifies a completed direct handoff.

The native worker also accepts an explicit two-image text-to-image
request. Run `qwen_image21_generate_latents --worker MODEL.gguf MODEL_DIR`
and send one JSON line with two existing conditioning manifests,
matching image dimensions and step counts, and separate output paths.

```json
{"batch":[{"conditioning_path":"/tmp/first/conditioning/qwen_image21_conditioning.json","output_dir":"/tmp/first/latents","image_path":"/tmp/first/image.png","steps":12},{"conditioning_path":"/tmp/second/conditioning/qwen_image21_conditioning.json","output_dir":"/tmp/second/latents","image_path":"/tmp/second/image.png","steps":12}]}
```

The first step builds each prompt's own prefix cache. The following
steps share the DiT projections and retain separate attention and Euler
states. One resident VAE decodes the two GPU outputs in order. A
`generation_worker_batch_reply=` line contains the two results in request
order after both PNGs are written. Batch requests require FP32 Euler
with no references, preview, resume or step snapshots. Both jobs must
select the same Q8 projection route. Studio sends individual worker
requests.

### SAM 3 click selection

Build the optional [native SAM 3 point tracker](../scripts/sam3/README.md)
and obtain its local checkpoint bundle.
Set `SAM3_CLICK_BIN` to the native segmentation executable and
`SAM3_MODEL_BUNDLE` to its local checkpoint directory before starting
the Studio server. The segmenter receives the active revision's PNG and
the current set of clicks. It runs through `sam3rs` on Apple Silicon
Metal with macOS 26.1 or newer. Preview requests share the Studio's
image job slot.

With a current helper, the first click loads SAM 3 and encodes the image.
Further clicks on the same revision reuse the embedding and decode all
current positive and negative points. The worker keeps one embedding.
Switching to a different revision or document replaces it on the next
query. Undo can therefore require another encode. The model stays in
memory until two minutes of inactivity, a generation or prompt enhancement,
a change to the helper or bundle detected on the next request, or shutdown.

Studio detects worker support automatically and uses single calls with
older helpers. Set `SAM3_RESIDENT=0` to force a fresh process for each query,
or `SAM3_RESIDENT=1` to require worker mode. A timeout, mismatched reply or
invalid mask ends that worker and fails the preview. The next click starts
a fresh worker. See the [click benchmark](../benchmarks/image_studio/README.md#sam-3-clicks)
for timing, memory and byte comparisons.

## Preview and continue a generation

Choose **Make a resumable preview**, then generate. For Ideogram this
option is available at 512×512. The native model runs the first six
steps of its 12-step schedule. The VAE decodes a clean
estimate from the sixth prediction for inspection. Studio saves the
actual post-step latents and original conditioning in the local library.

Choose **Continue to 12** on that revision to run steps 7–12 with the
original model, prompt, dimensions, seed, and schedule. Qwen previews
require Euler, the default solver. On continuation, Qwen rebuilds its
Metal prefix cache with one extra transformer evaluation and discards
that prediction before applying the remaining six Euler updates. Keep the
model weights and runtime settings the same across server restarts. A failed
attempt leaves the checkpoint available for retry. A successful continuation
consumes the checkpoint and creates a new PNG revision. Undo and Redo switch
between the saved preview and the final PNG.

API clients can send `"preview_at_step": 6` and `"steps": 12` to
`POST /api/generations`. A completed preview exposes the active revision
and step counts in the document's `preview` field. When `can_resume` is
true, send `{"revision": "<preview revision>"}` to
`POST /api/documents/<id>/resume`. Only the active, unconsumed preview
can start a continuation.

## Edit a document

Open an RGB or RGBA PNG, or start with a prompt and generate a draft.
Choose a model for the next revision. Select the area to change with
the brush or import an 8-bit grayscale PNG mask of the same
dimensions. Black preserves the source pixels, white replaces them
and intermediate values blend all four RGBA channels.

With SAM 3 available, select the object tool and add a foreground
click. Use foreground and background clicks to add missing parts and
exclude neighboring pixels. Preview shows a proposal before any edit
mask changes. Applying a preview replaces the current edit mask.
The brush and eraser can then adjust the approved mask before running
either model. Starting a selection after an edit displays the active
revision so the clicks and the tracker see the same image.

After a successful selection preview, enable **Refine contour from
image**. The browser adds connected pixels whose colors match the
selected side of the boundary. It preserves existing mask coverage.
**Edge width** limits the search in source-image pixels (1–12, default 6).
Uncheck refinement to compare against the same SAM 3 proposal.
**Replace mask** applies the visible proposal. Inspect hair and fabric
edges before applying, especially where their colors blend. For a garment
with a new silhouette, extend the mask to cover the space the new garment
needs.

**Preview fringe** works with the current painted, imported, or SAM 3
mask. It marks likely leftover edge pixels in cyan, up to five source
pixels from the mask and within a custom edit window. After a masked
edit, previewing the same selection compares Input with Result to look
for original colors beside the area the model changed. Review the
proposal around fine hair.
**Expand mask** adds only the marked pixels. **Cancel** keeps the
current selection. To rerun the last edit from its original input,
expand the mask, choose Undo, and generate again with either model.

For a recolor where hair overlaps clothing, enable **Matte hair edges**
on the selection preview. The browser estimates fractional garment
coverage from nearby source colors in a four-pixel band. Both native
editors use the same grayscale mask. At mixed pixels with a reliable
cloth sample, the Studio applies the color change from nearby fully
selected cloth in proportion to the coverage. Uncheck the option to
compare before replacing the edit mask. Paint and erase take precedence
over matte coverage. For a subsequent edit, preview the matte again on
the active revision to update its color samples.

To get the model's decoded pixels throughout the selected area, enable
**Use model pixels inside mask**. Include the whole lock of hair and the
garment beneath it, and name what should stay in the edit prompt. The
overlay shows all nonzero mask pixels at full coverage and the edit
skips the hair matte. Uncheck the option to use the original grayscale
coverage and any applied matte. Both models preserve every source RGBA
byte at zero coverage.

Auto centers a conditioning crop around the selection. Full presents
the entire frame to the model. Draw or enter a custom context window
to control how much surrounding content the model sees. The window must
contain the entire nonzero mask. Qwen's window sides must be multiples
of 32 with at least 65,536 pixels. Ideogram uses a fixed 512×512 context
and a fixed 12-step schedule. Output keeps the full canvas dimensions
and copies every RGBA byte at zero coverage from the source.
For reflective objects, include the reflected region in the mask if it
should change with the edit. Original reflections outside the mask are
part of the preserved canvas.

Switching models retains the current document. For example, generate
a 512×512 draft with Ideogram, choose Qwen, paint the part to refine and
apply an instruction. The active frame is image 1 and supplies the pixels
that the mask preserves.

Use **Add reference image** beside the edit prompt to attach up to two
images to the active frame. For Qwen, try `Give the person in <image1>
the face from <image2> and the jacket from <image3>.` For Ideogram,
refer to `image 1`, `image 2`, and `image 3`. Paint the face and clothing
in the edit mask. Pixels outside the mask come from the active frame.

The browser fits each PNG, JPEG, or WebP into a 512×512 PNG and displays
the normalized input. References stay in order in the current tab
across edits and model switches. Replacing a reference retains its
number. Removing a reference renumbers the ones after it.

The edit endpoint accepts optional `reference_images`, an ordered array
of up to two base64-encoded 512×512, 8-bit RGB or RGBA PNGs up to 2 MiB each.
Existing clients can still pass the single `reference_image` field.
Files are stored in a private temporary directory and removed with the
job. The upstream
[Qwen model card](https://huggingface.co/Qwen/Qwen-Image-2.1) advertises
up to ten input images. The upstream
[Ideogram Dev pipeline](https://github.com/ideogram-oss/ideogram4.6/blob/main/docs/inference.md)
has a shared budget of 20,480 reference tokens, one per 32×32 pixel tile.
Qwen's native encoder counts both images and the prompt against its
1,024-token limit. Use a smaller context window when they do not fit.
For color edits, state the target hue in the prompt. In the 512×512
sweater trial, Qwen rendered navy teal with that explicit instruction.

Undo and Redo select stored PNG revisions. They are independent of the
selected model and require no inference. A successful edit after an
Undo starts a new history branch and clears the Redo path. Preserve a
revision by downloading its PNG. Keep the data directory to reopen the
history after restarting the server. The mask and context selection stay
in the current browser tab when switching models. Re-import the mask after
reopening the document in a new tab.

## Drag a detail

Open the latest image and choose **Refine the image → Drag a detail**.
Drag from the middle of an object to move it or sweep its edge sideways
to rotate it. Auto uses the grip, direction and mask geometry. Switch to
**Move**, **Rotate** or **Bend** to reinterpret the same gesture. Use
**Set pivot** or Shift-click before pulling to anchor a joint. Additional
drags adjust the draft against the same original pixels.

- With **Find objects with SAM 3** checked and no paint mask, hover the
  mouse over an object to see its outline. Move within the highlight
  to choose a grip without another SAM request. Drag to use that mask
  or click to lock it for refinement. **Reset** returns to hover selection.
  Leaving the canvas clears an uncommitted highlight. Hover alone never
  edits the image or history.
- You can also press and drag immediately, including on a touchscreen.
  Release while SAM runs. Studio keeps the gesture and ignores superseded
  previews. If SAM selects only a handle, choose **+ Include** and click the body
  on the original. **− Exclude** removes unwanted areas. Studio replays
  the gesture on each updated selection.
- A painted or imported mask takes priority. Without a mask or SAM,
  the brush bends a local region. Adjust **Bend radius** to set its reach.
- A move or rotation affects the source and destination. **Blend nearby
  background** also touches surrounding pixels, including a wider area
  for small rotations around a fixed pivot. It defaults on for automatic
  selection and off for a paint mask. The browser estimates exposed
  pixels from nearby colors. Inspect shadows, fine hair and textured
  backgrounds before applying.
- **Move soft shadows** is on by default for automatic selections. It
  requires **Blend nearby background** and a move. Toggle it to compare
  the same draft before applying. On a smooth opaque surface, Studio
  estimates the lighting around the selection, restores the exposed
  background and moves the connected soft shadow as a separate layer
  of attenuation. This can change pixels outside the selection at both
  locations. The shadow stays out of the object's selection mask.
  **No clear shadow** means Studio used the usual background fill.
  Check the preview on textured surfaces, near other objects and when
  changing surfaces. This estimate cannot reconstruct hidden texture
  or predict new lighting. Rotations and bends keep their usual behavior.
- **Restore surface texture** uses the same move and background-blending
  controls. It starts on for automatic selections and off for painted or
  imported masks. Toggle it to compare the same gesture. **Pattern**
  continues a repeating design by matching samples on opposite sides
  of the hole. **Grain** borrows fine detail from nearby patches with
  similar color and contrast, keeping the fill's lighting. With a detected
  soft shadow, the grain is applied before the shadow is cast again.
  The preview caches these samples for the current selection. They do
  not recover the exact hidden image. **No texture match** keeps the
  previous fill, including for transparent or feathered selections and
  regions too large for the local search. Inspect seams before applying.

**Cancel** or Escape discards the draft. **Apply to history** writes one
PNG revision and clears the paint mask. The server checks the source
revision and history epoch, including a change followed by Undo in
another tab. Undo and Redo restore saved PNGs. A generation checkpoint
can resume only on its original revision, which Undo can restore.

This is a local 2D pixel edit. It uses no denoising, pose model or latent
reconstruction. A moved selection is cached in the tab for another grip
on that revision. New point queries use the native SAM 3 embedding cache when available.

Run the geometry and history checks from the repository root.

```sh
node --test web/qwen_image21_studio/drag_{warp,hover,shadow,texture}.test.js
crystal spec -Dcpu_only spec/qwen_image21_studio_store_spec.cr spec/qwen_image21_studio_http_spec.cr
```

## Verify a masked edit

### Click selection boundary

SAM 3 previews are derived from the active immutable PNG revision, using
foreground and background clicks in source-image pixels. They share the
native job slot with generation and editing. A preview does not change
document history or the current edit mask. Apply explicitly replaces the
tab's editable mask with a same-size grayscale result. The mask remains
editable with the existing brush and eraser. Changing the active
revision invalidates an outstanding preview.

The HTTP checks cover unavailable models, stale revisions, invalid
clicks, and preview responses that cannot produce an edit mask. On the
640×512 red cable-knit portrait ([Pexels 3771123](https://www.pexels.com/photo/portrait-photo-of-woman-in-red-sweater-in-front-of-white-background-3771123/)),
one click selected a 1,597-pixel patch of knit. Five include and four
exclude points selected 45,436 pixels and followed the neckline and main
hair lock across the shoulder. Individual flyaway strands remained
imprecise. Chromium delivered a byte-identical SAM 3 PNG for the same
clicks as the HTTP client. Apply replaced an unrelated painted area while
the preview alone preserved it.

On this portrait, Qwen-Image 2.1 Q4 and Ideogram 4.6 NF4 each used the
same nine-click SAM 3 mask and the same `64,0,512,512` context crop to
recolor the sweater. Both changed all 45,436 selected pixels and preserved all
1,128,976 decoded RGBA bytes at mask value 0. A thin rim of red knit
remained where the mask excluded pixels near the neckline and hair.

At the default 6-pixel edge width, contour refinement preserved that
mask and added 354 pixels. Chromium's preview toggle left the painted
mask unchanged and restored the original proposal when unchecked. After
applying the refinement, both model selections sent the same 45,790-pixel
mask. The two native edits with the same crop, prompt and seed each
changed all 45,790 selected pixels and preserved all 1,127,560 decoded
RGBA bytes at zero mask coverage. The neckline rim became thinner.
Some red remains beneath the overlapping hair, and two dark pixels on
the hair–knit seam have ambiguous ownership. A negative control that
changed one outside byte was rejected for each output.

The same portrait and six-pixel contour with a four-pixel hair matte
added 857 fractional edge pixels. Chromium sent identical coverage and
cloth references for both model choices. With the same crop, prompt,
seed and model-specific step counts, both native results preserved all
1,124,132 decoded RGBA bytes at zero coverage. An independent check
recomputed the RGB transfer exactly at all 857 mixed pixels. Undo and
Redo reproduced the source and edited PNGs byte for byte.

In the same fixed hair-underlay and neckline rectangles, the strict
HSV red counts dropped from 244 to 192 and 32 to 25 with Qwen. With
Ideogram they dropped from 244 to 194 and 32 to 27. The collar rim
became less visible and a red trace remained under the hair. The skin
and central hair guards had zero changed pixels. The near-tip rectangle
had five changed pixels per model, exceeding the prior two-pixel guard.
These measurements cover this recolor and this source frame.

Compare the decoded RGBA samples of the source and edit wherever the input
mask has value 0. Require at least one changed pixel inside the mask as
well. Compare downloaded Undo and Redo results as complete PNG files with
`cmp`. The Undo download must equal the exact source PNG. The Redo
download must equal the first download of the edit.

Run the contour, matte, compositor, revision store and desktop HTTP
boundary checks from the repository root.

```sh
crystal spec -Dcpu_only spec/qwen_image21_edit_mask_spec.cr \
  spec/qwen_image21_studio_store_spec.cr spec/qwen_image21_studio_http_spec.cr \
  spec/qwen_image21_studio_hair_matte_spec.cr spec/qwen_image21_studio_resident_vae_spec.cr
node --test web/qwen_image21_studio/mask_refinement.test.js \
  web/qwen_image21_studio/hair_matting.test.js
```

For release checks with local checkpoints, use an offset context window and
a mask with intermediate coverage at the garment edge. Switch models on
the same document and use another edit to exercise the revision handoff.

The Q4 wardrobe check changed a blazer into a quilted jacket on an
Ideogram NF4 draft. Qwen used a `16,96,480,416` window on a 512×512
canvas. An independent PNG decoder found zero changes in 672,132
zero-coverage RGBA bytes, with 93,535 changed pixels inside the mask.
The original upload and the Undo download were identical, as were the
first edit download and the Redo download.

The separate Ideogram NF4 offset check used a `64,0,512,512` window on a
640×512 canvas. It changed 47,975 pixels inside the mask and preserved
1,116,308 zero-coverage RGBA bytes. The check covers the native text
and reference encoders, packed denoiser, decoder, and output compositor.

In the same Studio document as the Qwen check, Ideogram NF4 then used
the Qwen PNG as input and changed the jacket to burgundy. It changed
92,895 pixels inside the same mask and preserved all 672,132
zero-coverage RGBA bytes. Undo returned the exact Qwen PNG.
