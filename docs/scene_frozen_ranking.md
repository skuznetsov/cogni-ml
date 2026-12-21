# Can a frozen denoiser judge which way a bar should move?

This is the follow-up to the [shifted-support response test](scene_frozen_response.md#decision-for-scene-lab)
at aca56398. It is an offline diagnostic on an M2 Max. No model was
trained and the Studio drag path is unchanged.

## Question and decision rule

A proposed drag can look locally plausible under several mechanisms.
Changing just the support should change the preferred axis. A model that
always favors a small rotation gets eight of 16 individual choices right
and fails every pair. The primary test and the 6/8 screening threshold
were fixed before the first model output.

- Use the same eight synthetic bars (016–023), each with two supports.
  All 16 initial PNGs match the previous test byte for byte. The click is at
  local x = −138. The support moves from −64 to +64 between views. The
  camera, paint, bar and background are held fixed within the pair.
- [Render](../scripts/scene_rank_inputs.py) both rotations, a translation
  and a local bend. The support is always stationary within a clip.
  All four proposals start with the same tangent and advance 4, 8, 12 and
  16 pixels at the grab point. For rotations this measures arc length, so
  the final pointer coordinates differ slightly. The two rotations use
  known candidate pivots. The right motion is supplied by construction.
  The bend is a smooth vertical deformation with the far side fixed.
- For each model, use one shared Gaussian field (NumPy seed 31415) across
  all 64 trials. At sigma 0.35, give the denoiser
  `x = (1 − sigma) z + sigma noise`. Score the mean squared error of
  `x − sigma v(x)` against clean target z across the whole latent in FP64.
  Lower is better. Do not compare loss magnitudes between architectures.
  This is a noisy reconstruction task with the proposed answer partly
  visible to the network. It does not measure likelihood or free rollout.
- Count a switch only if the rotation about the near pin beats the far
  rotation with the near support **and** the reverse holds with the far
  support. Also count strict wins among all four motions. Ties fail.
  For sensitivity, set gap = near loss − far loss and count pairs with
  gap(far support) > gap(near support). This can be positive without a
  correct switch. A useful lead must switch on at least six pairs and
  outperform the appearance-only controls. Any lead needs fresh validation.

## What the networks see

[Qwen Image 2.1 and Ideogram 4.6 Dev](../scripts/scene_rank_images.py)
see **only the endpoint** with the same neutral text, "A photograph of
objects on a surface." The native runners use the Q4 and NF4 paths from
the response study. The tensors are 32 × 32 × 64 and 64 × 64 × 32,
respectively, after unpacking. The forward pass has no access to the
click, source frame or intended movement. It can grade visual alignment.
Qwen primes the prefix cache once before the 64 measured calls. Both
runners repeat the first measured input after the last one.

[HyNomas](../scripts/hy_nomas_scene_rank.py) uses four copies of the
source and four progressive frames at 512 × 512. The BF16 DCAE encodes
the source separately to prevent symmetric short-chunk convolutions from
leaking future pixels into history. The target is the second 16 × 16 × 32
slot encoded from all eight frames, which can carry source context.
The 54 upstream double blocks run in FP32 on MPS with one zero hidden
text token per segment, no camera or direction input, times 0 and 350,
and consecutive rotary positions. History cannot attend to the future.
Future tokens attend to both segments through cached history keys and
values. This probes the frozen distilled EMA with neutral hidden text
and different encoder boundaries for past and future.

A separate **history intervention** changes only that history slot for
each trial to the one from the opposite support. The encoded future and
noise stay fixed. It creates an impossible pin jump. It measures sensitivity
to the explicitly supplied past. It is neither a second valid sequence
nor an independent test set. For each fixed future support compare the
two rotation gaps as the past support changes from near to far.

## Results

Each pair contributes two views. The first two columns compare rotations
only. The next two add translation and bending. The last column measures
the direction of the gap change, independently of the winner.

| Readout | Switched pairs / 8 | Correct axis / 16 | Correct motion / 16 | Both motions / 8 | Gap improved / 8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen Image 2.1 | 1 | 7 | 4 | 0 | 1 |
| Ideogram 4.6 Dev | 5 | 13 | 3 | 1 | 7 |
| HyNomas | 2 | 10 | 2 | 0 | 6 |
| HyNomas, no step | 2 | 10 | 3 | 0 | 4 |
| HyNomas, least history change | 0 | 8 | 0 | 0 | 0 |
| HyNomas, swapped history | 0 | 6 | 3 | 0 | 5 |
| Least RGB change | 0 | 8 | 0 | 0 | 0 |
| Least total variation | 0 | 5 | 4 | 0 | 0 |
| Always near | 0 | 8 | 8 | 0 | 0 |
| Qwen, no step | 1 | 9 | 2 | 0 | 8 |
| Ideogram, no step | 1 | 8 | 5 | 0 | 6 |
| Known paint and axis | 8 | 16 | 8 | 0 | 8 |
| Rigid mask registration | 8 | 16 | 16 | 8 | 8 |

The two image models did not pass the paired screen. Qwen chose the near
rotation 11 times among the four proposals. Ideogram favored a bend seven
times and a translation four times. Pair 022 illustrates the distinction.
Both models ranked the rotations correctly on both views. Qwen still
preferred translation for each view. Ideogram got both four-way choices
right. The no-step control for Qwen shows why a positive interaction
alone is weak evidence. Its gap moved the right way on every pair, yet
it switched correctly on only one.

HyNomas preferred a local bend on 12/16 views. Its rotation totals matched
the no-step baseline, but four individual rotation choices differed. With
the future fixed, moving only the history support shifted the gap toward
that support on 9/16 views and on both views of 3/8 pairs. Six rotation
winners flipped, five toward the new history and one against it. The
model responds to the past. This small, deliberately inconsistent
intervention does not establish a reliable mechanical rule.

The first measured prediction replayed byte for byte on both image
models. All four HyNomas predictions in the replayed first batch matched.
Recomputing errors by FP64 dot products reproduced all model rankings.
Reconstructing the gallery tiles recovered all 256 candidate frames and
16 source images exactly.

### Sensitivity to the error measure

After seeing the first two image summaries we also computed mean absolute
error (MAE) over the full grid. We split squared error into two disjoint
regions using nominal latent cell centers. The inner region is the union
of 48 px radius disks around **both** possible supports. Its mask is the
same for all eight proposals in a pair and does not reveal which pin is
present. These are changes to the readout only. The models still see the
whole input, so the split cannot localize the underlying computation.

Each entry gives correctly switched pairs out of eight and correct rotation
choices out of 16. The original whole-grid MSE remains the primary readout.

| Model | Whole MSE | Whole MAE | MSE inside | MSE outside |
| --- | ---: | ---: | ---: | ---: |
| Qwen | 1, 7 | 0, 6 | 1, 5 | 0, 8 |
| Ideogram | 5, 13 | 3, 11 | 4, 12 | 1, 9 |
| HyNomas | 2, 10 | 3, 11 | 2, 10 | 3, 11 |

HyNomas gave the correct four-way motion on 7/16 views with the inner
readout, but only one pair was correct on both views. The inner region
also retains more of Ideogram's axis signal than the outer region.
This is compatible with scoring the fit of the visible joint.

### Rotation-only follow-up

Ideogram chose the correct rotation in 13/16 views yet won just 3/16
four-way comparisons. That observation motivated a narrower repeat. Before
running this repeat we fixed eight new cameras (040–047), a different
common noise seed (271828), the original 16 px travel, and only the two
rotations. The model, prompt, noise scale and scoring rule stayed fixed.
The repeat cannot validate rejection of translation or bending. Changing
both camera and noise tests transfer jointly, without identifying which
variable caused a change.

Ideogram switched correctly in **3/8** pairs and chose the right axis
in **11/16** views. It got all eight far supports right but only three
near supports. In the first set the corresponding counts were eight and
five. The more distant pivot gives the smaller angle at the same grab
travel. A preference for smaller rotations could account for some of the
asymmetry. Neither set isolates its cause. The rotation gap improved in
8/8 pairs, compared with 7/8 for the no-step control, which never switched
correctly. Replaying the first input gave identical bytes and recomputing
from raw outputs reproduced the results.

The secondary MAE readout gave 3/8 pairs and 11/16 choices. The inner
region gave 4/8 and 12/16, the outer region 1/8 and 9/16. The regional
totals repeated, but the inner region now got six near and six far views
right, versus eight near and four far in the first set. The narrower
question looks more promising at a visible junction, with no reliable
two-sided rule yet.

## Controls and limits

Source change minimizes raw RGB MSE against the original. Total variation
minimizes the sum of absolute horizontal and vertical RGB differences in
the endpoint. Fixed near always selects the same rotation. The no-step
control evaluates the noisy latent directly. The history-distance control
compares HyNomas target to its clean history. These deliberately uneven
choices expose motion and encoding biases.

The first positive control knows the pin paint and estimates the bright
bar's long axis. It prefers the pin closest to that line, which can also
favor a bent bar. The follow-up [rigid fit](../scripts/scene_rank_geometry.py)
samples the clicked color, finds the widest interior gap along the source
mask's principal axis, then rotates that mask around the gap by the
observed change of orientation. It counts disagreeing mask pixels. It
uses no pin coordinates or paint key for scoring. It **assumes** one
flat, solid-colored, rigid bar with an exposed gap at its fixed support.
This strong structural assumption makes it a diagnostic ceiling for
these fixtures. A painted stripe or a foreground occluder can produce
the same gap. A photograph alone may leave the mechanism ambiguous.

The rigid fit was developed after inspecting the initial paint control.
On 16 further camera/paint pairs (024–039) with inverted palettes and
a 12 px drag, reversed for 024–031, it chose the correct four-way motion
on 32/32 views. The mean pivot errors for the two groups were 0.623 and
0.653 px, maxima 0.937 and 1.099 px. The labels were used only to
measure error. This extension checked the geometric rule only and kept
the same renderer and pin locations. It does not test novel joint types,
real photographs, the ninja or the carton.

## Decision for Scene Lab

The [single-still follow-up](hy_pivot_still.md) removes motion history,
checks attention and gated FFN directly and repeats on fresh fixture seeds.

None of the three frozen scores passed the 6/8 screen. Keep the test
offline. It supplies the candidate axes and the trajectories and only
asks the model to choose. It gives no evidence that one of these scores
could discover a joint, choose a mechanical class and execute the drag
unaided. A different representation or query could still carry useful
information.

For a visibly pinned rigid part, check the geometric constraint first.
The next discriminator is to keep the pin appearance and endpoint motion
magnitude balanced while changing the attachment. Compare a working hinge
to a painted decoy with a short observed motion before the drag. Hold out
new shapes and textures. If the score still follows paint or favors the
smaller angular change regardless of history, discard it as a selector.
Require a reversible user choice when several mechanisms fit the evidence.

## Reproduction

Use a fresh directory OUT, an absolute Python interpreter py, and the
[weights and environment variables of the response study](scene_frozen_response.md#reproduce).
Use its Apple Silicon compiler, Metal exports and model paths, including
HY for upstream a31c0fe0bcc4 and distilled EMA bac719a8. Also set
COGNI_QWEN3VL_TEXT_METAL_DOWN_PROJECTION, COGNI_QWEN3VL_TEXT_METAL_GATE_UP,
COGNI_QWEN3VL_TEXT_METAL_GQA and COGNI_QWEN3VL_TEXT_METAL_MAPPED_WEIGHTS to 1.
No Vision captures, trained graph weights or prior scene directories
are needed. The measured run reused the two compiled runners and neutral
conditioning bundles from the previous experiment.

~~~sh
set -eu
export PYTHONPATH="$PWD/scripts" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$py" -m unittest discover -s spec -p '*scene_rank*_spec.py'
"$py" scripts/scene_rank_inputs.py "$OUT"
mkdir -p "$OUT/bin"
make qwen_image21_studio ideogram46_native
flags="-fuse-ld=/usr/bin/ld $PWD/build/bridge.o -framework Metal -framework Foundation -lc++"
crystal build --release scripts/qwen_image21_scene_response.cr --link-flags="$flags" -o "$OUT/bin/qwen"
crystal build --release scripts/ideogram46_scene_response.cr --link-flags="$flags" -o "$OUT/bin/ideo"
prompt="A photograph of objects on a surface."
build/qwen_image21_prepare_native_conditioning "$QWEN_IMAGE21_MODEL_DIR" "$OUT/qcond" 512 512 1729 "$prompt"
build/ideogram46-prepare-native-input "$IDEO" "$OUT/icond" 512 512 1729 "$prompt"
"$py" scripts/scene_rank_images.py "$OUT" qwen --runner "$OUT/bin/qwen" --conditioning "$OUT/qcond"
"$py" scripts/scene_rank_images.py "$OUT" ideo --runner "$OUT/bin/ideo" --model "$IDEO" \
  --packed-model "$NF4" --conditioning "$OUT/icond/input.safetensors"
"$py" scripts/hy_nomas_scene_rank.py "$OUT" --model-root "$HY"
"$py" scripts/scene_rank_score.py "$OUT"
"$py" scripts/scene_rank_geometry.py
"$py" scripts/scene_rank_gallery.py "$OUT"
rep="$OUT/replication"
"$py" scripts/scene_rank_inputs.py "$rep" --replication
"$py" scripts/scene_rank_images.py "$rep" ideo --replication --runner "$OUT/bin/ideo" \
  --model "$IDEO" --packed-model "$NF4" --conditioning "$OUT/icond/input.safetensors"
"$py" scripts/scene_rank_score.py "$rep" --replication
~~~

The [audit](../scripts/scene_rank_score.py) regenerates all expected rasters
in memory, checks trial mapping, geometry, finite tensor shapes, seed,
sigma and history consistency, and writes scores.json with per-trial
losses and signed gaps. The [portable gallery](../scripts/scene_rank_gallery.py)
shows the proposed paths, the two-rotation verdict and the four-way winners.
Keep the outputs outside Git. Repeat from a fresh directory if fixtures,
model weights, conditioning, precision, history boundaries, noise schedule,
packing or score definition change.
