# What travels through a frozen denoiser after a drag?

Offline experiment based on the [mechanism and Studio fixtures](qwen4_drag_kinematics.md)
at b74146d4. All three networks are frozen. The probe uses no training,
backpropagation, manual part labels, generated target images or motion
solver. Studio is unchanged. All three models share the main requests.
The experiment asks two separate questions.

1. Can we identify distant patches of the selected part by response strength?
2. Does the signed response predict how another part should move, including
   an end of a lever that should move against the pointer?

## Prior evidence and competing explanations

[Diffusion features](https://arxiv.org/abs/2306.03881) can match corresponding
points across images. [Counterfactual World Modeling](https://arxiv.org/abs/2306.01828)
uses structured prediction queries. [KL tracing](https://arxiv.org/abs/2507.09082)
tracks the propagation of a tracer through a future-frame predictor. Its
distributional, random-access setting differs from the continuous flow
estimators here. A marker carried by a moving point does not by itself reveal
which *other* points must follow it.

[MOFT](https://arxiv.org/abs/2405.14864) filters out content to isolate
motion features across time. [The Invisible Hand of Physics](https://arxiv.org/abs/2606.05328)
finds physical plausibility signals with a fitted linear probe on inverted
video trajectories. That is an important alternative to querying a final
velocity field on a still image. [Physics-IQ](https://arxiv.org/abs/2501.09038)
separately tests agreement with real outcomes. [Force Prompting](https://arxiv.org/abs/2505.19386)
uses additional training on simulated interactions, outside this experiment.

Earlier [palm interventions](latent_scene_memory.md#intervening-on-one-palm-token)
found an influence map with weak point localization. A simple explanation
of high sensitivity is self-attention between patches with similar appearance.
Another is a denoiser removing an implausible local change. Neither requires
a mechanical connection. A common pivot or a reaction on another link
should add directional evidence beyond these alternatives.

## Intervention

[Prepare](../scripts/scene_response_inputs.py) the first eight saved sources
of each of three mechanism families, selecting gesture index modulo four
by source index. Keep the first two sand layouts (start and partial overlap),
two source renderers and two target objects per rendering. The resulting
32 requests use 28 PNGs. The last eight requests reuse two layouts with the
same ninja and carton. They are hypothetical translations of visible matter,
not eight independent observations of motion in video. No other Studio
gesture is used. The source click comes from the original test. Source image,
click and drag are available to the runners. Masks, part IDs, attachment
labels and target flow are read only in the audit.

Let z denote each encoder's native spatial field. Form the local translation
tangent d = −12 w (u·∇)z in pixels of the 512 × 512 source, with u the unit
drag direction. The window w equals one out to 20 px, falls by a half-cosine
to zero at 40 px and stays zero outside. The two inputs are
x± = (1 − σ)(z ± d) + σ ε, with σ = 0.35. Reuse the same noise within a pair
and across scenes for that model (seed 1729). Different shapes and random
generators make the noise fields different across models. The intervention
is a finite latent perturbation, not an actual 12 px warp or a calibrated
force. Its sign is fixed by the translation derivative before observing outputs.

Measure R = ((x+ − σ v+) − (x− − σ v−)) / 2. Outside the disk the direct
input difference vanishes. This retains the odd response of the frozen
velocity estimator to the gesture. It does not perform a denoising rollout.

- [Qwen Image 2.1](../scripts/qwen_image21_scene_response.cr) uses Q4 GGUF,
  native VAE, 32 × 32 × 64 and the full native Metal transformer. It appends
  the 256 target image slots used by the normal flow-matching path.
- [Ideogram 4.6 Dev](../scripts/ideogram46_scene_response.cr) uses the native
  encoder and 34 NF4 transformer blocks. The 32 × 32 × 128 packed field
  is unfolded to 64 × 64 × 32 for injection and measurement and packed
  again for the transformer. Both image models use the same neutral text
  “A photograph of objects on a surface.” No reference image is supplied
  as extra conditioning.
- [HyNomas](../scripts/hy_nomas_scene_response.py) uses the upstream BF16
  DCAE with four copies of each still and a 16 × 16 × 32 grid. It streams
  all 54 double blocks and the final head from the distilled EMA checkpoint.
  PyTorch MPS computes the transformer in FP32 with a single attention
  segment using SDPA, one zero hidden text token and no camera or action.
  This is a restricted backbone diagnostic. It does not exercise the
  complete conditioned autoregressive video pipeline.

## What would count as a signal?

[Direction](../scripts/scene_response_score.py) uses the known local unit
motion e only at evaluation. Project R onto T = −(e·∇)z and divide by T·T.
A positive value agrees in sign. A zero does not count as agreement.
Drop flat cells. The primary comparison, fixed before looking at model
outputs, is the number of seesaws whose far end (≥150 px from the click)
has positive gain. Gain is the least-squares coefficient of these projections
against the requested local displacement magnitudes. The mean far-end
motion opposes the pointer on all eight sources. Some individual cells
have more transverse motion. Also check the subset with cosine below −0.5.
Fit the expected and perpendicular tangents jointly where their absolute
correlation is below 0.95. The stronger check requires a positive joint
coefficient larger than the absolute perpendicular coefficient. Gain is
a diagnostic, not a calibrated fraction of a drag. The original requests
move farther than the perturbation.

[Strength](../scripts/scene_response_audit.py) compares ‖R‖ of a moving
cell to each eligible control at the same distance in 16 px bins. Ties
earn half a win. Average per moving cell, then per scene within each family.
Score background, fixed support and visible neighbors separately. Skip
unmatched cells and report missing comparisons explicitly. Also restrict
pairs to a factor of two in source latent gradient magnitude. Compare
against that gradient alone, mean patch color similarity and cosine
similarity of scene-centered input latents to the click neighborhood.
Color and latent similarity are exploratory controls added after the first
response. Each uses only the unperturbed source. Cell counts do not
measure independent sample size.

All readouts exclude the 40 px disk. Labels live on the original 32 × 32
grid. Nearest-center sampling uses the larger index on ties. At 16 × 16 a
slider has only one to three remote moving cells. Adjacent cells share
encoder context. Comparing percentages across models therefore cannot
rank their overall physical understanding. The extra arm diagnostic
restricts the readout to the other moving link, using original part IDs.

## A second, explicitly exploratory question

The full-field cosine uses the dot product of the response with the
expected translation tangent multiplied by the displacement magnitude,
divided by their two norms across the entire region. This gives detail-rich
cells more weight than a mean of cell signs. In the original Ideogram
sample this cosine was negative on **all eight** distant ends. It was also
negative on the near regions following the pointer. The sign convention
matches the shipped clean estimator, which subtracts σ times velocity.

That observation led to testing **the response of the model velocity**.
On the unperturbed region this is exactly −R/σ. The two readouts contain
the same information. A sign change and a different weighting of the same
observations cannot count as independent confirmation. Use the original
criterion unchanged above. For the exploratory variant, use a disjoint set
of eight original seesaw fixtures, indices 008–015, with noise seed 2718
instead of 1729. The new inputs were reserved before their outputs were
available. Test whether the following hold on each source.

- Velocity template cosine is positive on the near part following the
  pointer (40–150 px, direction cosine >0.5) **and** on the distant end
  (≥150 px). Report the denominator when a region is absent.
- The distant cosine also beats the absolute cosine of the template
  rotated by 90°. Check per-cell normalized gain separately.
- As a further geometric control, score the entire unperturbed bar against
  two alternative templates. Translate every point by the movement of
  the clicked point, or move the rotation center to the middle of the bar.
  The latter subtracts the midpoint of the reference flow extrema on each
  axis, an approximation on the sampled grid. It preserves angular change.

All three templates use privileged evaluation geometry. No reference flow,
pivot, mask or proposed template enters the denoiser. A match means a
response favors a known candidate. It does not demonstrate automatic
discovery of the pivot or reconstruction of a motion field. Velocity in
a flow-matching network refers to change along the noise schedule. Its
units have no direct interpretation in scene time.

For HyNomas the additional probe encodes eight repeated still frames
as two temporal slots. Only the first receives the perturbation. The
second gets identical inputs in the pair, with its own unmodified latent
as the tangent reference. The two slots attend within a single bidirectional
segment. This measures transfer across slots without a causal forecast or
observed movement. The static and two-slot experiments share the source
images, so their results are correlated.

## Results on the original requests

The clearest negative result is the distant end of a lever. A large
response on the right object can point the wrong way. The primary test
keeps its original sign even when reversing it looks promising.

| Frozen readout | Positive far gain | Also dominant in joint fit | Mean far cell agreement | Agreement on the other arm link |
| --- | ---: | ---: | ---: | ---: |
| Qwen Image 2.1 | 1/8 | 0/8 | 18.1% | 66.9% |
| Ideogram 4.6 Dev | 1/8 | 0/8 | 41.3% | 42.6% |
| HyNomas, one slot | 2/8 | 1/8 | 38.5% | 39.6% |
| HyNomas, read second slot | 5/8 | 4/8 | 53.2% | — |

On the subset of far cells individually opposing the pointer, HyNomas'
two-slot positive gain fell to 3/6 eligible scenes. A second temporal
slot deserves a test with real history, but these repeated stills are
weak evidence. On the other arm link Qwen scored positive gain on 6/8
and dominated on 3/8. Simply propagating the pointer direction over the
entire field, without any transformer, scored 6/8 and 4/8 respectively,
with 83.4% cell agreement. On sliders the same baseline got 72.7% cell
agreement on the Qwen grid versus 88.8% for Qwen. Qwen improved on four examples and tied on four. Each uses only
two to eight remote slider cells. The signal deserves a test on new rail orientations. It does not by itself
establish that the model knows the permitted axis.

### Does the response at least find the moving part?

Each entry is the percentage of distance-matched comparisons won by a
moving cell, averaged per source. For mechanisms the control is background.
For the last two rows it is the other visible object at partial overlap.
The latter comparison has only two renderings of one layout per target.
The start layout has no eligible neighbor pairs. The values after the
slash use the source latent cosine without running the transformer.

| Target / control | Qwen response / cosine | Ideogram response / cosine | HyNomas response / cosine |
| --- | ---: | ---: | ---: |
| Seesaw / background | 97.0 / 99.8 | 94.0 / 99.0 | 49.2 / 93.2 |
| Slider / background | 48.9 / 94.0 | 45.4 / 93.8 | 39.6 / 84.7 |
| Two-link arm / background | 94.3 / 99.6 | 95.6 / 99.1 | 61.4 / 96.2 |
| Ninja / carton | 68.1 / 81.6 | 81.5 / 96.1 | 23.8 / 88.1 |
| Carton / ninja | 89.4 / 77.5 | 73.7 / 44.8 | 71.2 / 59.6 |

A second cheap control, color similarity alone, reached 94.7%, 92.3%
and 75.6% respectively on the carton. Qwen and Ideogram barely separated
the moving bar from its fixed support (50.6%, 51.8%) despite the strong
bar/background result. A high foreground score can be a texture cue.
On the hypothetical ninja and carton translations Qwen's mean clean sign
agreement was 89.4% and 74.6%. Uniformly moving **everything** in the drag
direction scores 100% on both targets, even though it moves the neighbor
and background. This is why the sign and selectivity tests are separate.

### Noise velocity and the new eight seesaws

| Readout | Both regional signs | Both and dominant far cosine | Beats translation | Beats midpoint |
| --- | ---: | ---: | ---: | ---: |
| Qwen | 0/8 | 0/8 | 8/8 | 1/8 |
| Ideogram, exploratory | 8/8 | 7/8 | 7/8 | 7/8 |
| Ideogram, new sources and noise | 6/8 | 6/8 | 4/8 | 5/8 |
| HyNomas, one slot | 1/7 | 1/7 | 6/8 | 2/8 |
| HyNomas, read second slot | 3/7 | 2/7 | 3/8 | 2/8 |

On the withheld set Ideogram's original clean gain was positive on 2/8,
dominant on 1/8. Velocity with per-cell normalization was positive on
6/8 and dominant on 4/8. The regional cosine agreed on 008–011 and
013–014, failing on 012 and 015. Regions strictly opposing the pointer
were available on six of these sources. The gains are descriptive. New
geometry and new noise were changed together. These tests cannot estimate
noise sensitivity separately. In particular, matching a rotation better
than a translation is insufficient if both expected signs are wrong.

### Stronger control — change the support and keep the same gesture

The two failures on 012 and 015 were precisely the two scenes without
any strongly opposing far cells. This motivated a [paired support
intervention](../scripts/scene_response_pivot.py). It uses eight further
bar geometries (016–023), each rendered twice by the same generator.
Only the support and pin change position. In local coordinates the pointer
is at −138, the support moves from −64 to +64, and the gesture is
perpendicular to the bar. Both members use noise seed 31415.

The central patch must initially move **against** the pointer and then
**with** it. The sign criterion was fixed before inspecting these outputs.
Measure the regional cosine of the velocity difference against the same
pointer direction in both images, on the bar inside a 24 px radius at
its center. The stricter count also requires both cosines to beat the
absolute transverse cosine. All pixels in the center disk and in the
40 px pointer disk are byte-identical between renders. Encoder context
can still change local features. This tests the response of the whole
encoder-transformer pipeline, without identifying the responsible layer.

| Model | Expected sign flip | Flip and transverse test | Cosine increased | Near → far, example 016 |
| --- | ---: | ---: | ---: | ---: |
| Ideogram | 0/8 | 0/8 | 0/8 | +0.731 → +0.616 |
| Qwen | 0/8 | 0/8 | 5/8 | −0.399 → −0.489 |

In all sixteen Ideogram renders the center velocity projected along the
pointer. In all sixteen Qwen renders it projected against the pointer.
Changing the global sign cannot fix either outcome. Ideogram's cosine
decreased in all eight pairs, so there is sensitivity to support location
or its appearance. The test cannot tell those explanations apart.
The signed response fails the proposed pivot test. This supersedes a
mechanical interpretation of the initial 8/8 and the new 6/8. HyNomas
was not run on the shifted supports. On its coarser grid only one or two cell
centers would fall on the bar inside the test disk in each of these pairs.

### Decision for Scene Lab

Keep these probes offline. A choice of sign, feature weighting or noise
scale after seeing results would need fresh pairs. For fast selection,
benchmark centered encoder features against the existing mask first.
For a drag, a more discriminating query is to compare **candidate short
motions** with the same first image, click, travel length and noise. Test
a translation, a rotation about the visible support, and a rotation about
the wrong support. Use a conditioned temporal model with past frames
and ask whether its per-candidate error ranks the physically allowed
continuation first. Check that its preference switches with the support
while static landmarks and the neighboring object stay fixed. Require a
new paired set and a texture-only control before promotion. Such a ranking
would still leave generation of the candidate paths to the editor.

The [follow-up ranking experiment](scene_frozen_ranking.md) tests both
rotations, translation and bending, including a history-only intervention.

### Verification and limits

- Repeated the first measured input at the end of each native series.
  The original Qwen cold prefix build differed from its cached replay by
  up to 0.0008592 (0.1395% of the first pair's difference in L2). The
  cold build and cached suffix project different sequence shapes. Discarded
  this mixed comparison and ran a separate warm-up followed by a full
  measured series on cache hits. The runner checks the build/hit counters.
  Its warm-up reproduced the old cold output, its measured first branch
  reproduced the old replay and all 63 other branches matched their old
  cached outputs byte for byte. The warmed first and last outputs matched
  exactly. Ideogram replays matched as well. No HyNomas replay claim.
- All measured grids were finite. Both native runners' raw paired inputs
  agreed byte for byte outside the injected region. Independent synthetic
  responses of zero and both signs on all 64 original image-model fields
  recovered the expected gains within 1e-12. The temporal input test
  checks that the second slot is identical across signs.
- The two Crystal runners compiled and ran on an M2 Max. The 20 probe,
  49 drag and 6 Vision tests passed. All 72 existing mechanism rasters
  and label arrays matched after adding the optional pivot override.
  The fixture generator reproduced the 32 main and eight withheld
  requests with identical labels.
- These are directional finite differences at one noise level. The
  fixed source derivatives, encoder context, grid resolution, sign,
  scale and timestep condition the result. No object moved on screen,
  no generated video was measured, and the model input did not contain
  ground-truth motion. This study does not establish which attention
  heads encode a joint or whether another readout could extract it.


## Reproduce

Use a fresh output directory and the original GRAPH and TRANSFER fixture
directories from the [graph experiment](qwen4_drag_graph.md#reproduce).
Only saved source PNGs, scene manifests and geometry labels are needed
for the experiment. The shared transfer loader also checks that the
original Vision captures exist. No training run or fitted weights are used.
Set py to a Python with NumPy, Pillow, OpenCV, PyTorch, safetensors and the
dependencies of the pinned HyNomas upstream checkout. Set the two Qwen
paths to the component directory and Q4 GGUF. Set IDEO and NF4 to the
Ideogram 3293483f and NF4 9de727a4 directories. HY contains the paths
in the [HyNomas runner](../scripts/hy_nomas_scene_response.py), including
upstream a31c0fe0bcc4 and distilled EMA bac719a8. The two native runners
require the normal Apple Silicon Image Studio toolchain.

~~~sh
set -eu
export PYTHONPATH="$PWD/scripts" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=4
export SDKROOT="$(xcrun --show-sdk-path)"
export QWEN_IMAGE21_MODEL_DIR QWEN_IMAGE21_GGUF
export COGNI_IMAGE_VAE_CONV_CONTIGUOUS=1 COGNI_IMAGE_VAE_IMPLICIT_MMA=1
export COGNI_IMAGE_VAE_IMPLICIT_MMA_WIDE=1 COGNI_IMAGE_VAE_IMPLICIT_MMA_32X32=1
export COGNI_IMAGE_TEXT_DIRECT_BF16=1 COGNI_QWEN3VL_TEXT_METAL_ATTENTION=1
export QWEN_IMAGE21_FAST_MMA=1 QWEN_IMAGE21_FAST_MMA_DENSE_ATTENTION=1
export QWEN_IMAGE21_MM128_Q5_INPUT_FIRST=1 QWEN_IMAGE21_FAST_MMA_SHARED_K=0
export QWEN_IMAGE21_ATTENTION_TILE=1 QWEN_IMAGE21_ATTENTION_BF16_STAGES=0
unset QWEN_IMAGE21_PROFILE
export IDEOGRAM46_ATTENTION_QUERY_TILE=1 IDEOGRAM46_NF4_CONTIGUOUS_FRAGMENTS=1
export IDEOGRAM46_NF4_WIDE=1
"$py" -m unittest discover -s spec -p '*scene_response*_spec.py'
"$py" scripts/scene_response_inputs.py "$GRAPH" "$TRANSFER" "$OUT"
mkdir -p "$OUT/qwen" "$OUT/ideo"
make qwen_image21_studio ideogram46_native
flags="-fuse-ld=/usr/bin/ld $PWD/build/bridge.o -framework Metal -framework Foundation -lc++"
crystal build --release scripts/qwen_image21_scene_response.cr --link-flags="$flags" -o "$OUT/qwen/probe"
crystal build --release scripts/ideogram46_scene_response.cr --link-flags="$flags" -o "$OUT/ideo/probe"
build/qwen_image21_prepare_native_conditioning "$QWEN_IMAGE21_MODEL_DIR" "$OUT/qwen/cond" \
  512 512 1729 "A photograph of objects on a surface."
"$py" scripts/qwen_image21_scene_response.py "$OUT"
"$py" scripts/ideogram46_scene_response.py --root "$OUT" --model "$IDEO" \
  --packed-model "$NF4" --runner "$OUT/ideo/probe" --replay
"$py" scripts/hy_nomas_scene_response.py --cases "$OUT/cases.json" --model-root "$HY" \
  --output "$OUT/hy" --device mps --blocks 54
"$py" scripts/hy_nomas_scene_response.py --cases "$OUT/cases.json" --model-root "$HY" \
  --output "$OUT/temporal/hy" --device mps --blocks 54 --category seesaw --temporal
"$py" scripts/scene_response_audit.py "$OUT" qwen ideo hy
"$py" scripts/scene_response_audit.py "$OUT" temporal/hy --category seesaw
"$py" scripts/scene_response_inputs.py "$GRAPH" "$TRANSFER" "$OUT/holdout" --holdout
"$py" scripts/ideogram46_scene_response.py --root "$OUT/holdout" --model "$IDEO" \
  --packed-model "$NF4" --runner "$OUT/ideo/probe" --replay --seed 2718
"$py" scripts/scene_response_audit.py "$OUT/holdout" ideo
"$py" scripts/scene_response_pivot.py "$OUT/pivot"
"$py" scripts/ideogram46_scene_response.py --root "$OUT/pivot" --model "$IDEO" \
  --packed-model "$NF4" --runner "$OUT/ideo/probe" --replay --seed 31415
mkdir -p "$OUT/pivot/qwen"
ln -s "$(cd "$OUT/qwen" && pwd)/probe" "$OUT/pivot/qwen/probe"
ln -s "$(cd "$OUT/qwen" && pwd)/cond" "$OUT/pivot/qwen/cond"
"$py" scripts/qwen_image21_scene_response.py "$OUT/pivot" --seed 31415
"$py" scripts/scene_response_pivot.py "$OUT/pivot" --audit ideo
"$py" scripts/scene_response_pivot.py "$OUT/pivot" --audit qwen
"$py" scripts/scene_response_gallery.py "$OUT" --holdout --temporal --pivot
~~~

Inspect each audit.json for scene-level counts, unsupported masks and
perpendicular controls. The portable gallery.html displays the three
single-slot results and explicitly separates source, reference motion,
response norm and sign. Keep datasets, captures, weights and HTML outside
Git. Discard caches and repeat after changes to inputs, encoder or model
weights, conditioning, attention layout, packing, perturbations or readout.
