# HyNomas block 39 — fractional third coordinate replacement

## Question and controls

Does a weaker third intervention recover the missing travel on 52489
while preserving the red box and its white plus? Test it against a
rightward stop (9017) and left exit (35161). On 52489 the donor is
still moving at the end. A convenient endpoint alone can hide the
wrong speed, fading paint, a second box or a copied symbol.

Reuse the [timing experiment](hy_box_i2v_timing.md#paired-design),
including the per-seed rank-128 basis fitted on the other two unmarked
seeds, red image history, original red caption on all eight Euler
steps and the opposite blue direction. After zero-based visual block
39, use the live red state X and the matching blue donor state D on
each step. For each of the 4,320 tokens compute in FP32

```
X' = X + alpha * (((D - X) @ U) @ U.T)
```

Round once to BF16. Steps 1 and 2 use alpha = 1. Step 3 uses 0.25,
0.50 or 0.75. Steps 4–8 run unchanged. Reuse step12 for zero and
repeat3 for one. Require matching donor replay, basis, commands,
noise, first two injection hashes and first two Euler hashes. For
each fractional intervention, also reconstruct the counterfactual
full swap before scaling and check its BF16 result against repeat3.
Require one common third input and five distinct states after the
intervention, counting the unchanged input. Check the requested
fraction against the projected change after rounding.

## Reading the clips

Use raw 512 × 288 RGB at 24 fps for five seconds. Frame numbers are
zero-based. Reuse the [motion and appearance screen](hy_box_i2v_timing.md#evaluation).
For direct comparisons subtract the median position over shared
observations in the first eight frames. Compare horizontal displacement
relative to the table and signed velocity over 12 frame intervals.
Require all 13 observations in each velocity window. Drop split or
untracked observations and report their absence. Compare both all
five strengths and each candidate paired with zero, since one failing
control can truncate the common track.

Use the median of the final eight frames for the endpoint. Check the
first sustained entry into the box's own final ±5 px band separately
from the signed speed over frames 107–119. For 35161 check the first
contact with the left edge, disappearance of the last saturated region
of at least 50 px and any return. Inspect partial marks even on
clipped boxes. A second small badge can evade the full-print test.
Flag frames with two or more enclosed regions of at least 100 pixels
and 8 × 8 bounding dimensions in the inverse paint mask across all
three saturation cutoffs (75, 85, 95). These flags prompt inspection.
They cannot distinguish a second object from a second mark.

## Decoded results

All nine runs matched both controls through Euler step 2 and
reproduced the 100% third injection when evaluated at full strength.
The nine fractional updates had relative coordinate errors of
0.251–0.831% after BF16 rounding. Each continuation used five
further unmodified Euler steps. The measurement set also includes
the blue donor, red recipient, single-swap failure and the two
endpoint schedules for each seed. The nine new clips and 15 reused
controls contain 2,880 decoded frames. The earlier controls reproduced
their per-frame measurements, print classifications and paint area.
None of the new clips showed two full prints, an extra patch at all
three thresholds, a 1.5× area increase or a detected blue region.
These screens and visual review apply to these particular clips.

### 9017 — rightward stop

Only this donor stopped in view. Its final displacement was
+136.58 px, its terminal band began on frame 105 and its final
half-second velocity was +3.32 px/s. Use the same 120 positions
and 108 velocity windows for 0–75%. The 100% control lost the
red silhouette after frame 101 as the front faded to beige.
Its 102-position prefix cannot establish the stopping point.

| Third step | Path RMSE px | Speed RMSE px/s | Overshoot px | Band from frame | Final speed px/s |
|---|---:|---:|---:|---:|---:|
| 0% | 20.97 | 24.47 | 9.27 | 94 | −3.48 |
| 25% | 19.95 | 22.73 | 9.92 | 94 | −1.32 |
| 50% | 19.15 | 21.61 | 10.41 | 94 | +6.17 |
| 75% | 17.79 | 20.78 | 9.03 | 94 | −1.75 |

At 75% the speed error fell by 15.1% relative to zero. The
endpoint moved only 0.24 px closer. The box entered its own
terminal band 11 frames early in every case. Peak position error
was still 37.73 px at 75%.

All three fractions passed the strict plus check on 120/120 frames.
Tracking the white symbol instead of the silhouette confirmed the
early arrival. Across saturation thresholds 35, 40 and 45 the red
plus settled on frame 94, the blue ring on frames 106–107. Even
the 100% control retained a trackable white symbol, but at threshold
40 its surrounding median RGB ended at (159.5, 140, 124), versus
(181, 41, 25) at 75%. A successful symbol track alone would have
missed that loss of red paint.

### 52489 — still moving left

All 120 positions and 108 velocity windows were available in all
five variants. The donor ended at −137.37 px and was moving at
−42.92 px/s over the last half second. The endpoint is the median
of the last eight displacements, so it can differ from frame 119.

| Third step | Path RMSE px | Speed RMSE px/s | End error px | Final speed px/s | Strict plus |
|---|---:|---:|---:|---:|---:|
| 0% | 8.39 | 11.05 | 14.27 | −17.92 | 120/120 |
| 25% | 8.66 | 11.29 | 13.76 | −18.92 | 120/120 |
| 50% | 9.41 | 12.17 | 14.49 | −17.92 | 120/120 |
| 75% | 7.65 | 9.80 | 11.61 | −22.88 | 120/120 |
| 100% | 4.63 | 4.57 | 1.72 | −37.91 | 53/120 |

75% improved both speed and travel while keeping a single red box
with its white plus.
The endpoint still missed the 10 px tolerance. Paint MAE against
the original red rollout rose from 13.09 at zero to 13.89 at 75%
on a 0–255 scale. The 100% case displayed the donor ring on
frames 56–119. The known single-swap failure produced two full
prints on frames 43–119 and triggered the smaller patch check
on frames 41–119.

### 35161 — left exit

All five strengths shared 87 positions and 75 velocity windows.
The donor touched the left edge on frame 87 and fell below 50 px
of connected paint on frame 114. All three fractional cases did
so on frames 88 and 111, without returning. All had one recognizable
plus through frame 91. The position-sensitive check uses each
clip's own measurable red silhouettes, including 89 at 100%.

| Third step | Path RMSE px | Speed RMSE px/s | Strict plus | Extra patch at all thresholds |
|---|---:|---:|---:|---|
| 0% | 6.16 | 6.72 | 85/88 | None |
| 25% | 6.48 | 6.88 | 83/88 | None |
| 50% | 6.90 | 7.06 | 86/88 | None |
| 75% | 6.87 | 6.90 | 87/88 | None |
| 100% | 5.28 | 6.65 | 66/89 | 82–88 |

The three fractional cases passed the earlier path and exit screen,
but none improved the speed error over zero. A second pale mark
is visible on the side of the 100% box. It escaped the standard
full-print count. This is an appearance failure on a single box.

### Response of the final latents

Let Z be the complete latent tensor after Euler step 8. Project
`Z(alpha) - Z(0)` onto `Z(1) - Z(0)`, dividing by the squared norm
of that reference difference. A linear interpolation would give
alpha. The observed coefficients were

| Seed | 25% | 50% | 75% |
|---|---:|---:|---:|
| 9017 | 0.076 | 0.164 | 0.320 |
| 35161 | −0.007 | −0.019 | −0.007 |
| 52489 | −0.007 | −0.004 | 0.167 |

Even a nearly exact fractional update in block 39 did not reproduce
a proportional fraction of the final latent difference. That difference
includes appearance, motion and background. The projection alone cannot
measure transferred speed or establish a specific mechanism.

### Decision

75% was the best tested fraction for speed on 9017 and 52489.
Only 35161 passed both the path and endpoint or exit criteria
with intact appearance, and there the original 1+2 schedule had
lower speed error than all three fractions. Keep the baseline.
The three seeds are known cases, so these results do not estimate
generalization. In a follow-up, test whether 52489 closes the
remaining gap before the plus changes shape between 75% and 100%.
Keep 9017 and 35161 as appearance and timing checks. Reject any
speed gain that relies on losing the box, its paint or its mark.

## Upper range results

Hold the first two swaps at 100% and test 13/16, 14/16 and 15/16
on step 3. Compare each with the same seed's 75% run. The question
is whether an endpoint error below 10 px on 52489 can coexist with
the original white plus throughout the clip. A correct final frame
can conceal a broken mark in the middle. Keep 9017 as the only stop
test and 35161 as an exit test.

All nine runs reproduced the first two injections and Euler outputs
bit for bit. The input to the third swap matched 75% and reconstructing
its full-strength alternative matched the 100% control. The relative
coordinate error at step 3 was 0.202–0.256% after BF16 rounding.
The projections of the final latent change onto the 0-to-100% difference
were 0.522/0.742/0.888 on 52489, 0.004/0.040/0.421 on 35161 and
0.417/0.797/0.947 on 9017. A different response on each seed makes
linear prediction of the final edit unreliable.

### 52489 — moving left

The donor ended at −137.37 px and was still moving at −42.92 px/s.
The table uses the full silhouette track (120 positions, 108 velocity
windows) because inspection showed a single box even when the mark
broke into two pieces. The endpoint is the median of the last eight
positions relative to the start. The final column counts frames with
exactly one detected print classified as a plus by normalized shape.

| Step 3 | Path RMSE px | Speed RMSE px/s | Shortfall px | Final speed px/s | Single plus |
|---|---:|---:|---:|---:|---:|
| 75% | 7.65 | 9.80 | 11.61 | −22.88 | 120/120 |
| 81.25% | 6.22 | 7.48 | 7.29 | −29.89 | 63/120 |
| 87.5% | 5.39 | 6.14 | 4.54 | −35.93 | 63/120 |
| 93.75% | 5.07 | 5.21 | 2.73 | −35.92 | 51/120 |

The conservative comparison excludes all multi-print frames and
all velocity windows crossing them. On the same 113 positions and
56 windows, speed RMSE still fell from 8.30 to 6.67, 5.74 and
4.85 px/s respectively. All three gains failed the appearance test.

- At 81.25% the mark faded and deformed, especially on frames 55–97.
  A recognizable plus returned on frames 101–119.
- At 87.5% it split on frames 44–46. A hollow square-like mark
  matched the ring template on 62–77 and 88–103. The plus returned
  on 105–119.
- At 93.75% the plus disappeared after frame 50. The broken outline
  still resembled the donor ring at the end.

The largest second connected saturated region reached at most 8.4%
of the initial paint area across these three clips. It reached 96.0%
on the known single-swap split. The box stayed red with no detected
blue region. The print fragments were at most 30 px apart, compared
with 263 px in the split control. No single diagnostic proves object
count. In particular, `print_hole_px` counts the largest four-connected
hole inside a single measurable white region. A faded or fragmented
mark can have no measurable hole. Inspect missing detections as well.

### 35161 — exit through the left edge

All strengths share 87 positions and 75 velocity windows. The donor
touched the edge on frame 87 and its largest saturated region fell
below 50 px on frame 114. None of the new boxes returned. The strict
match is sensitive to position within the silhouette. The shape check
also observes the mark on partially clipped boxes.

| Step 3 | Path RMSE px | Speed RMSE px/s | Touch / below 50 px | Plus through frame | Strict match |
|---|---:|---:|---:|---:|---:|
| 75% | 6.87 | 6.90 | 88 / 111 | 91 | 87/88 |
| 81.25% | 6.65 | 6.74 | 88 / 110 | 91 | 87/88 |
| 87.5% | 5.99 | 6.45 | 88 / 110 | 91 | 86/88 |
| 93.75% | 5.65 | 6.85 | 87 / 109 | 90 | 75/87 |

87.5% had the lowest speed error, including against 0% (6.72 px/s).
93.75% matched the first edge contact but disappeared five frames
early. Each new clip retained the recognizable plus until clipping,
with no second badge at the three thresholds or on inspection of
the exit. The old 100% case displayed an extra side mark.

### 9017 — stop and competing position estimates

All four strengths shared 120 positions and 108 velocity windows.
The donor silhouette reached its own terminal band on frame 105.
Follow the symbol center separately using the same ±5 px rule and a
saturation cutoff of 40. With that estimator the donor arrived on
frame 107. Each estimator has its own reference and starting position.

| Step 3 | Path RMSE px | Speed RMSE px/s | Overshoot px | Band from frame | Mark speed RMSE px/s | Mark overshoot px | Mark band from frame |
|---|---:|---:|---:|---:|---:|---:|---:|
| 75% | 17.79 | 20.78 | 9.03 | 94 | 21.58 | 6.96 | 94 |
| 81.25% | 16.90 | 22.03 | 9.01 | 94 | 23.03 | 7.20 | 94 |
| 87.5% | 16.89 | 22.07 | 6.93 | 101 | 19.00 | 6.61 | 94 |
| 93.75% | 16.36 | 22.16 | 6.75 | 102 | 19.89 | 6.75 | 94 |

At 87.5% and 93.75% a second offset edge appeared on the right.
The silhouette's later entry into its own terminal band did not
survive the change of tracker. At saturation cutoffs 35, 40 and 45
all four symbols entered on frame 94, versus 106–107 for the donor.
The symbol's speed error improved at 87.5% and 93.75%, while the
silhouette's worsened. The apparent timing gain is unreliable.

At 81.25% the red body and plus stayed intact. At 87.5% the box
remained red but its shape changed. At 93.75% the front faded to
beige. Its final median RGB around the print was (165, 124.5, 104)
versus (181, 41, 25) at 75%. The white plus remained visible even
when its colored border failed detection after frame 102.

As a post-hoc contour check, measure the deepest upper-right
convexity defect on the largest painted component on frames 60–95.
Threshold R−B for red and B−R for blue at 30, 40 and 50, open with
a 3 × 3 kernel and keep defect points in the right half of the top
35% of the bounding box. Median depths were 1.7–1.9 px for the donor,
0%, 75% and 81.25%, 4.5 px for 87.5% and 5.6–5.8 px for 93.75%.
This corroborates the visible step in the outline. It cannot count
overlapping boxes. Saturation alone gave false defects on the donor.

### Upper range decision

The nine new clips and 18 reused controls covered 3,240 frames.
Recomputed control measurements agreed with the previous run. No new
clip showed two clearly separated boxes. Partial duplication of the
outline, fading paint and broken marks still disqualify individual
edits. Only 35161 passed the joint appearance, path and exit screen
at the new strengths. Keep the 1+2 baseline. For a further test,
hold the strength fixed and remove directions associated with the
donor's appearance using matched-motion, different-mark controls.
Retest the mid-clip failure on 52489 and both position estimates on
9017. The results concern only the three selected seeds. Refresh
them if the fixture, model, basis, schedule, decoder or scoring changes.

## Reproduction

Keep D, E, F and G from the [preceding runs](hy_box_i2v_timing.md#reproduction).
Use a fresh output H. TP runs the model, EP runs CPU analysis and
calls the native Metal decoder.

```sh
export PYTHONPATH="$PWD/scripts" PYTORCH_ENABLE_MPS_FALLBACK=0
"$TP" scripts/hy_box_marked_trials.py "$D" "$E" "$H" --phase fraction \
  --timing-reference "$F" --fraction-reference "$G" --seeds 52489 35161 9017
for seed in 52489 35161 9017; do
  "$EP" scripts/hy_box_marked_decode.py "$H" \
    "$H/seed$seed/frac25" "$H/seed$seed/frac50" "$H/seed$seed/frac75" \
    --decoder build/hy_box_i2v_decode
  "$EP" scripts/hy_box_marked_fraction_score.py "$H" --seeds "$seed"
done
"$EP" -m pytest -q spec/hy_box_*_spec.py
```

Use `trials/seed*/run.json` and `frac*.json` for Euler and intervention
receipts. In `seed*/fraction_measurements.json`, inspect
`matched_motion`, `operations`, `print_shapes`, `extra_patches`,
`paint_area`, `latent_response` and the 9017 `fade_diagnostic`.

For the upper range, keep H as the measured 75% reference and write to
a new directory K. This reuses the same donor prefix and 0% and 100%
controls. The scorer checks the 75% reference against the new runs,
including the BF16 input to the third intervention.

```sh
"$TP" scripts/hy_box_marked_trials.py "$D" "$E" "$K" --phase fraction \
  --timing-reference "$F" --fraction-reference "$G" --upper-reference "$H" \
  --seeds 52489 35161 9017
for seed in 52489 35161 9017; do
  "$EP" scripts/hy_box_marked_decode.py "$K" \
    "$K/seed$seed/frac8125" "$K/seed$seed/frac8750" "$K/seed$seed/frac9375" \
    --decoder build/hy_box_i2v_decode
  "$EP" scripts/hy_box_marked_fraction_score.py "$K" --upper --seeds "$seed"
done
```

Inside `matched_motion`, use `frac75_vs_frac*` to compare each new
strength with 75% on identical frames. Use `candidates_vs_frac75_and_step12`
for the shared track without the fading 100% control. Inspect
`frame_indices` and `velocity_start_indices` before comparing errors.
