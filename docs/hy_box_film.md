# Following a prompt through a HyNomas video segment

Scene Lab, 2026-12-21. Follow-up to the [whole-box intervention](hy_box_pose.md)
at `42ca4f9e`. The earlier probe supplied one clean history slot, one zero
text vector and a prescribed displacement in a single future slot. That
can test a response to a forced edit. It leaves open how a freely sampled
sequence acquires its own layout and motion.

## Two questions with different tests

1. Does changing a word reach the visual stream before the final head can
   interpret it? Swap visual states at a block boundary, keep the other
   prompt's text at that boundary, then finish denoising. An effect that
   survives subsequent steps establishes influence of that whole prefix.
   The swap includes the entire spatial and temporal stream. It cannot
   identify a particular head, a direction neuron or the moving object.
2. Does the decoded movie obey the command and preserve the depicted
   attachment? Inspect both trajectories and the gap between facing edges
   relative to visible box width. A common horizontal translation or uniform
   zoom cannot account for a change in that ratio. Perspective, occlusion
   and deformations can. Test the command before interpreting the behavior
   of a passive object as an inferred mechanical relation.

## What ran

The [two JSON captions](../spec/fixtures/hy_box_film/prompts.json) ask for
a red cube on the left and a blue one on the right, joined by a short
straight silver rod bolted to their facing sides. Only the red box gets
a motion command. One word changes between the two captions. Both start
from the same noise within each seed. There is no input image, mask,
history cache, trajectory, fitted probe or training. The generator is
free to change the initial scene as well as the action.

* [Conditioning](../scripts/hy_box_prompt_encode.py) uses Qwen2.5-VL-7B
  revision `eb6ba55b`, the pinned video template, Transformers 4.57.3,
  the first 26 decoder layers and no terminal norm. The padded length
  is 1,388. Keep 216 valid vectors of width 3,584 after cropping 108 rows.
  Both source checkouts agree on template and encoder hashes.
* [Sampler](../scripts/hy_box_film.py) uses distilled checkpoint `bac719a8`
  and source `a31c0fe0bcc4`. One five-second segment has 30 × 9 × 16
  visual sites with 32 latent channels, then 2,048 features per site.
  Joint attention sees the whole current segment and the valid text.
  Temporal and spatial RoPE dimensions are 16, 56 and 56 with theta 256.
  The shifted Euler schedule is 1 → 0.9375 → 5/6 → 0.625 → 0.
* This is a first-segment reconstruction on MPS with PyTorch 2.8.0,
  BF16 blocks, compact text and dense SDPA. It uses a device-local noise
  generator, one full-duration action, no camera input and guidance scale
  one. The upstream README lists 4, 6 and 8 steps. The general YAML
  preset uses eight steps at 1280 × 720. The preview uses the pinned
  original DCAE-V instead of the fine-tuned PixelUMM decoder. No numerical
  equivalence to the distributed CUDA pipeline is assumed.
* [Decode](../scripts/hy_box_film_decode.py) uses PyTorch 2.6.0, three
  consecutive ten-slot tiles per arm and one causal cache per movie.
  There are 120 frames per movie at 512 × 288 and 24 fps. The formation
  sheet separately decodes frame 3 of the first slot of each clean
  prediction. This is the beginning of the sequence, where the empty
  cache is appropriate.
* All block indexes here are **zero-based**. The earlier one-based
  22–31 window corresponds to 21–30, shaded in the plots. The primary
  swap follows index 31, the next block. It takes the visual state of
  `right` and the text state of `left` once on the first step. The text
  stream then evolves jointly with that hybrid. Later steps start with
  the `left` prompt. The reverse control exchanges donor and recipient.

## Reading the traces

For each step and block, a pre-hook on `img_norm2` observes the residual
after the gated attention update. The block return includes the gated FFN
update. For each boundary save the mean squared channel difference of
the residual and separately of the new update at every site. Also apply
the frozen output head at both boundaries. The 432 intermediate and final
readouts per run compare two unmodified trajectories. The final head is
trained to read the last boundary only. Its output there must reproduce
the actual difference in velocities exactly.

[Scoring](../scripts/hy_box_film_score.py) checks saved sample hashes and
the clean contrast identity Δclean = Δx − σ Δv before plotting. The solid
curves compare an intermediate velocity contrast with the last one at
the same Euler step. A different diagnostic compares **where** the
contrast is concentrated. Compute RMS over channels for each site of the
hidden contrast and the final right-minus-left latent contrast. Center
each spatial map within its own time slot and take the cosine over all
4,320 values. Uniform per-slot changes cannot raise this score.

For a swap, let d = donor − recipient and h = hybrid − recipient at
the same step. Report the projection (h·d)/(d·d), cosine and relative
distance ‖h−d‖/‖d‖. The projection can exceed one or become negative.
A second calculation first subtracts each site's time mean. The remainder
can include camera motion, shape changes and flicker. Neither score
measures a percentage of transferred physical motion.

## Primary run, seed 9017

The changed token was at offset 203 after cropping. Every earlier
Qwen output row matched bitwise and all 13 rows from 203 onward
differed. After text refinement all 216 differed. The refiner uses both
the masked mean of the sequence and self-attention, so even a single
change can spread to every row. After the first attention addition
4,317 of 4,320 video sites differed across all 30 slots. A nonzero BF16
difference alone says nothing about its meaning. Replaying block 0 with
the observer disabled reproduced both streams exactly.

| Step | Cosine of clean contrast with final latent contrast | Spatial cosine after blocks 0 / 31 / 53 | First block with post-FFN head cosine above 0.5 |
|---|---:|---|---:|
| 1 | 0.308 | −0.006 / 0.094 / 0.628 | 49 |
| 2 | 0.869 | 0.631 / 0.098 / 0.915 | 48 |
| 3 | 0.954 | 0.943 / 0.088 / 0.950 | 48 |
| 4 | 0.99995 | 0.978 / 0.114 / 0.939 | 50 |

To remove any time-independent offset, take the first difference along
the 30-slot time axis of each clean right-minus-left contrast. Compare it
with the same first difference of the final latent contrast. This cosine
rose from 0.224 to 0.840 to 0.943 to 0.99992. Much of the sequence of
changes was already predictable on step two. This metric includes all
29 transitions and all spatial sites. It cannot isolate object motion.
The near-perfect last match is expected because the final Euler step
ends at zero noise and only the latent state is rounded to BF16.

On step one, the post-FFN head cosine was 0.003 at 31, 0.033 at 40,
0.304 at 45 and 0.756 at 50. The value 1 at 53 follows by construction.
Block 31 had the largest absolute RMS contrast of FFN updates on all
four steps. That peak is sensitive to feature scale. It does not locate
a unique decision. The intermediate spatial pattern can become much
less like the output even when pasting the whole state has a large effect.

The block-31 swap projected 0.780 onto the right-minus-left contrast
after the first step and 0.767 at the end. The final cosine was 0.793
and relative distance to the donor was 0.634. After removing the time
mean, projection was 0.775 and cosine 0.793. The recipient prompt
continued to matter and off-axis differences remained substantial.

## What is visible

In frame 3 the first clean prediction already places two blurry colored
cubes. The second resolves flat faces, sharp corners and the rod. The
last two refine boundaries and table texture. These are clean predictions
at the same frame index, distinct from the noisy Euler states.

[Motion checks](../scripts/hy_box_film_motion.py) use decoded MP4 frames.
The initial detector's 8% area cap excluded these large cubes. It was
raised to 60% after seeing the first film. This is an exploratory tracker.
The synthetic tests include large boxes, a reflection on the rod, a pan,
a zoom, ambiguity and a scene cut. In the films, compare the first eight
and last eight frame medians. Positive x points right. Edge estimates
use the median leftmost and rightmost pixel of the dominant color component
across the central half of its rows. Width is averaged across the two
boxes. Normalized gap is measured per frame before aggregation.

| Arm | Red Δx, px | Blue Δx, px | Gap, px | Gap / width | Invalid background links |
|---|---:|---:|---|---|---:|
| left | +34.16 | −5.14 | 65 → 30 | 0.364 → 0.170 | 9 |
| right | +23.82 | −9.86 | 66 → 34 | 0.377 → 0.195 | 20 |
| right visual state into left at 31 | +28.33 | −8.50 | 66 → 28 | 0.379 → 0.158 | 3 |

Both colors were usable in all 120 frames of each arm, without flagged
jumps or competing components. All three background tracks lost at least
one link. Consequently the table reports **screen** motion only. In the
left film mean width changed from 177.75 to 176.25 pixels while the gap
more than halved. A simple change of scale is insufficient. The visible
rod appears to shorten while the boxes approach each other. A 3D change
of pose cannot be excluded from these views.

An alternate edge check took the median first and last color-dominant
pixel on rows 125 through 222, then compared edge midpoints over the
same endpoint windows. For dominance over both other RGB channels of
30, 50, 80 or 100 levels, the red midpoint always moved right and the
gap shrank in each movie. At 120 some rows lost a box. At 30 reflections
contaminated some edges, and at 100 the blue displacement changed sign
in the right movie. Do not interpret the blue displacement as a precise
world-space velocity.

The change in wording affected both the starting layout and the path.
The two red displacements have the same sign. Neither the direction
control nor constancy of the projected gap passed. This pair cannot
support an inference about passive mechanical coupling. The hybrid red
displacement lies between the controls while the final gap is smaller
than either control. A scalar latent projection cannot describe the
movie's geometry.

## Second noise draw, seed 35161

This run uses byte-identical text arrays and a new noise sample. It
extends the first-step swap to eight depths and reverses the swap at
31. For each arm the sampler runs all four steps. The second seed is a
latent-only check. The decoded measurements above apply to 9017 only.

The null swaps identical image tokens before the first block. The
terminal swap takes the donor image just before the final head. It
must match the donor on step one because the two input noise samples
and timesteps are identical within the pair. Subsequent steps again
use the recipient's prompt, so later equality is not required.

| Swap after index | Projection at step 1 | Projection at step 4 | Step 4 with time mean removed | Step 4 cosine |
|---|---:|---:|---:|---:|
| Before block 0 | 0 | 0 | 0 | undefined |
| 0 | 0.017 | 0.012 | 0.011 | 0.075 |
| 11 | 0.092 | 0.245 | 0.269 | 0.403 |
| 21 | 0.281 | 0.333 | 0.355 | 0.489 |
| 31 | 0.937 | 0.974 | 0.979 | 0.978 |
| 31 reversed | 1.025 | 0.992 | 0.985 | 0.971 |
| 41 | 0.993 | 1.006 | 1.006 | 0.988 |
| 50 | 0.993 | 1.008 | 1.010 | 0.994 |
| 53 | 1.000 | 1.006 | 1.006 | 0.993 |

The null matched the recipient byte for byte at all four steps and the
terminal control matched the donor byte for byte at step one. At 31 the
final relative distance to the donor was 0.211 forward and 0.243 in
reverse. The largest observed increase in first-step transfer occurred
between the boundaries after 21 and 31. The experiment did not sample
inside that interval. Only one seed has the complete depth sweep.

On this seed the first attention addition reached 4,318 sites. The
post-FFN head cosine at 31 on step one was −0.002 and first passed
0.5 at 47. The FFN update peak moved to 52 on steps two and four.
The clean slot-difference cosines were 0.224, 0.859, 0.968, 0.99997.
Both draws therefore show an early effect that the final head reads
poorly at that depth. A search restricted to high head cosine or the
largest update would miss useful intervention points.

## Implications for a still-image editor

The earlier tiny edit changed the object while removing almost all
conditions under which the model normally forms motion. This experiment
restores text and a full time axis together. It establishes neither
which change mattered nor that the model will propagate a drag from a
single still. The generator can change the initial composition. It also
has a common prior from the shared noise and the positions in the text.
The contrast includes shape, color, camera, lighting and timing. Whole
visual swaps also change how the following blocks update text. They
probe the influence of a prefix, with no guarantee that a particular
FFN or attention path is individually necessary.

Next use native first-frame conditioning with one centered cube, fixed
noise per pair and a mirrored layout. Require a reproducible change of
direction relative to the table for both commands. If this fails, check
the sampler against the upstream preset, then vary the action wording
and step count before searching for mechanical relations. After that
control passes, use the same initial layout with an intact rod and a
nearly identical broken rod. Compare the second object's response only
for matched motion of the first. In the effective interval, swap only
the time-varying features of the first box, then of the attachment,
against equally sized background swaps. Keep the recipient's initial
appearance and explicitly check the rod endpoints. A causal effect on
the second box that also survives the broken-rod control would weaken
the case for a specific connection. Leave automatic coupling disabled.

## Reproduction

Run from this checkout with the existing local checkpoints in
`/opt/mldata_ssd/models/hy-nomas`. Use the local 2.8 oracle environment
for the encoder and DiT, then the original 2.6 environment with OpenCV,
Matplotlib, Pillow and FFmpeg for diagnostics. Output directories must
be new. The second run reuses just the validated conditioning.

```sh
set -eu
export PYTHONPATH="$PWD/scripts"
export PYTORCH_ENABLE_MPS_FALLBACK=0 TOKENIZERS_PARALLELISM=false
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
TP=/opt/mldata_ssd/runtimes/cogni-ml/hy-nomas-oracle-torch2.8.0/bin/python
EP=/opt/homebrew/Caskroom/miniconda/base/bin/python3
OUT=$(mktemp -d)
echo "$OUT"
cp spec/fixtures/hy_box_film/prompts.json "$OUT/"
"$TP" scripts/hy_box_prompt_encode.py "$OUT"
"$TP" scripts/hy_box_film.py "$OUT" --seed 9017
"$EP" scripts/hy_box_film_score.py "$OUT"
"$EP" scripts/hy_box_film_decode.py "$OUT" left right splice
"$EP" scripts/hy_box_film_decode.py "$OUT" left right --formation
"$EP" scripts/hy_box_film_motion.py "$OUT" left right splice
mkdir "$OUT/seed35161"
cp "$OUT"/prompts.json "$OUT"/*.text.* "$OUT/seed35161/"
"$TP" scripts/hy_box_film.py "$OUT/seed35161" --seed 35161 --sweep
"$EP" scripts/hy_box_film_score.py "$OUT/seed35161"
"$EP" -m pytest -p no:cacheprovider -q spec/hy_box_film*_spec.py spec/hy_box_prompt_encode_spec.py
```

Look for four validated steps, 54 blocks per step, two boundaries per
block, 30 slots, exact observer replay and exact endpoint controls.
Inspect `analysis.json`, `layers.png`, `seed35161/cuts.png`,
`film/formation.png`, each movie and `film/motion.step4.json`. CPU
tests include a tiny four-step model that compares every reference
array with and without extra interventions. The tests cover bookkeeping.
The reported behavior depends on the named checkpoints, sampler, prompt
pair, seeds, spatial grid, decoder and measurement procedure. Re-run if
any changes. Keep generated movies, weights and traces out of Git.
