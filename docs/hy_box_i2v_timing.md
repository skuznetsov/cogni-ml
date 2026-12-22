# Timing the second coordinate replacement in HyNomas block 39

## Question

Can either of two swaps keep the blue box's trajectory and the red
box's appearance, including its single white plus? The [three-swap
control](hy_box_i2v_trials.md#decoded-results) tracked two paths well
but transferred the ring on 52489, added a badge on 35161 and faded
the red face on 9017. The old single swap split the box on 52489.
A trajectory score on the frames before a split cannot answer this.

## Paired design

Run two new eight-step continuations per seed. Both start with the
same replacement on Euler step 1. Repeat once on step 2 or step 3.
Use the original red image history and caption throughout. The blue
donor moves right for 9017 and left for 35161 and 52489. The red
command points the other way. Each step affects the entire five-second
clip, with 120 frames at 24 fps and 512 × 288 pixels.

After zero-based block 39, apply `X + ((D - X) @ U) @ U.T` in FP32
to all 4,320 image tokens and round to BF16. Use the live recipient X
and the blue donor D at the matching step. Keep the previous seed-specific
2,048 × 128 basis U, fitted on the two other unmarked seeds. This
compares schedules on known failure cases, without fitting new weights.

Verify the three stored donor states and the corresponding Euler
hashes. Require the first injection and first Euler latent to match
the one- and three-swap controls. On step 2 require the 1+2 injection
and Euler result to match the three-swap run and the 1+3 Euler result
to match the single swap. Use the same noise and decoder inputs.

## Evaluation

Reuse the [motion and appearance screen](hy_box_i2v_trials.md#checks).
Score the raw decoded arrays before video compression. Compute horizontal
displacement relative to the table and the first eight frames. Compare
1+2 and 1+3 on their common support with the donor, independently of
the old controls. Report missing observations, splits and edge events.
Only 9017 is a stop test. Check the last eight positions, time of entry
into the final ±5 px band and the signed velocity from frame 107 to
119 when all 13 observations exist. For 9017 also track the white
print at three saturation thresholds, separately from the silhouette.

Require a single object, path RMSE at most 10 px and an endpoint
within 10 px or a matching exit within eight frames without return.
Check the paint and symbol separately, including visible fragments
and extra marks missed by the enclosed-print detector. Visual checks
use zero-based frame indices.

## Decoded results

All six continuations matched the required prefix hashes. The relative
coordinate errors at the 12 interventions ranged from 0.139% to 0.199%
after BF16 rounding. The two schedules first produced different
Euler latents on step 2, as expected. Across the 12 reused controls,
the per-frame measurements, silhouette tracks, print shapes, edge
records, paired appearance data and outer-table summaries reproduced
the previous results. In total, 18 clips provided 2,160 frames.

**1+2 had lower error on each matched prefix.** Only 1+2 on 35161
passed the motion screen with a visually intact red box and plus.
The first two error columns use the same frames for both variants.
The last two columns use each variant's own overlap with the donor.

| Seed | Common frames | 1+2 RMSE px | 1+3 RMSE px | 1+2 RMSE px / frames | 1+3 RMSE px / frames |
|---|---:|---:|---:|---:|---:|
| 9017 | 100 | 22.10 | 26.93 | 20.97 / 120 | 26.93 / 100 |
| 35161 | 87 | 6.16 | 13.10 | 6.16 / 87 | 13.10 / 87 |
| 52489 | 56 | 6.42 | 15.84 | 8.39 / 120 | 15.84 / 56 |

The strict check uses the position and shape of the plus on measurable
red boxes. Paint MAE compares those paired frames to the red recipient
on a 0–255 scale. Table MAE uses the two exterior strips on all 120
frames. No blue region was detected in any new clip. Neither the
paint score nor the table strips certify an unchanged image.

| Seed | Swaps | Strict plus / measured | Paint MAE | Table MAE | Two-print frames |
|---|---|---:|---:|---:|---:|
| 9017 | 1+2 | 120/120 | 12.83 | 1.61 | 0 |
| 9017 | 1+3 | 80/100 | 12.89 | 1.06 | 0 |
| 35161 | 1+2 | 85/88 | 5.02 | 1.64 | 0 |
| 35161 | 1+3 | 94/95 | 6.16 | 1.64 | 0 |
| 52489 | 1+2 | 120/120 | 13.09 | 1.13 | 0 |
| 52489 | 1+3 | 54/56 | 7.49 | 1.43 | 64 |

### 9017, rightward stop

With 1+2 the box ended at +145.85 px vs +136.58 for the donor.
It entered its own terminal band on frame 94 vs 105, 11 frames early.
Peak deviation was 40.70 px. The terminal half-second velocities were
−3.48 and +3.32 px/s. The plus stayed intact. Tracking the two white
symbols separately confirmed the early arrival by 12–13 frames at
all three thresholds. At saturation threshold 40 the median rim RGB
went from (189, 52, 36) to (183, 39, 24). The red face no longer
faded to beige as it did with three swaps.

With 1+3 the box reached the right edge on frame 100 and became
translucent. The table texture showed through the top, and a pale
mark appeared on the side. The saturated component fell below 50
pixels on 118. Neither the silhouette nor the white symbol supported
an endpoint, so this was a missed stop.

### 35161, left exit

The donor touched the left edge on frame 87 and disappeared at 114.
With 1+2 the corresponding times were 88 and 111–112. On 111 the
largest saturated component had only 41 pixels but still touched the
edge. On 112 there was no contact and only 28 saturated pixels total.
There was no re-entry. The plus stayed recognizable through frame 91
and the side stayed clear, including frames 85–91 where the three-swap
control added a white badge. Strict placement was ambiguous on 85–87.
The normalized print and the visible shape still agreed with a plus.

With 1+3 the first contact was on 95, and the largest saturated region
fell below 50 pixels on 117. The trajectory was already off before
clipping. The box also collapsed into a flat shape at the edge around
frames 105–112. The visible height at 105, 109 and 112 was 114, 73 and
65 pixels while the width was still 90, 72 and 44 pixels. Review the
frames as well as the counts since clipping changes the visible extent.
There were no two-print frames in either new clip.

### 52489, leftward motion

With 1+2 there was a single red box with a strict plus match in all
120 frames. The terminal median was −123.10 px vs −137.37 for the donor.
The last position was −124.83 vs −143.88 px, and the final half-second
velocity was −17.92 vs −42.92 px/s. Entry into the 5 px band on frame
110 does not imply a stop. This transfer missed the endpoint tolerance.

With 1+3 two enclosed prints appeared on frames 56–119 (64 frames).
Saturated area exceeded 1.5 times the initial median from 57 to 119
and peaked at 2.01 times the initial area. The two red boxes diverged
and were side by side at the end. The old single swap split on 43–119.
Three swaps avoided that split but changed the plus into the donor's ring
on 56–119. Comparing all four schedules only on their 43 shared frames
would miss both of these failures.

## Interaction in the output latents

An exploratory check uses the four available schedules as a 2 × 2
design with step 1 always on. Flatten each final float32 video latent
and compute in float64. Let A, B, C, D denote 1, 1+2, 1+3 and 1+2+3.
If the two extra interventions added independent fixed displacements,
D would equal B + C − A. The step 3 column compares C − A to D − B.
The step 2 column compares B − A to D − C.

| Seed | ‖D − B − C + A‖ / ‖D − A‖ | Step 2 cosine | Step 3 cosine |
|---|---:|---:|---:|
| 9017 | 0.801 | 0.611 | 0.032 |
| 35161 | 0.858 | 0.609 | −0.002 |
| 52489 | 0.750 | 0.695 | −0.021 |

The third swap has a very different final effect depending on whether
the second swap occurred. These are differences of whole output clips.
They mix displacement, appearance and background and include all
downstream computations. They cannot identify a dedicated motion
channel or establish which block produced the interaction.

## Decision

Keep 1+2 as the experimental baseline. A specific next test is to
scale only the third projected update to 0.25 and 0.5 after 1+2.
Check whether 52489 regains terminal displacement without losing
the plus. Reject a candidate that recreates the side badge, fades
the face or worsens the 9017 timing. Check fresh seeds before
generalizing. Re-evaluate after changes to inputs, model, basis,
schedule, decoder or tracking.

## Reproduction

Keep D, E and F from the [previous trials](hy_box_i2v_trials.md#reproduction).
Use a fresh G. TP runs the model and EP runs CPU analysis and invokes
the native Metal decoder.

```sh
export PYTHONPATH="$PWD/scripts" PYTORCH_ENABLE_MPS_FALLBACK=0
"$TP" scripts/hy_box_marked_trials.py "$D" "$E" "$G" --phase timing \
  --timing-reference "$F" --seeds 52489 35161 9017
for seed in 52489 35161 9017; do
  "$EP" scripts/hy_box_marked_decode.py "$G" \
    "$G/seed$seed/step12" "$G/seed$seed/step13" --decoder build/hy_box_i2v_decode
  "$EP" scripts/hy_box_marked_timing_score.py "$G" --seeds "$seed"
done
"$EP" -m pytest -q spec/hy_box_*_spec.py
```

Inspect `trials/seed*/run.json`, `step12.json` and `step13.json` for
step and injection receipts. Each `seed*/timing_measurements.json`
contains both new clips and the blue donor, red recipient, one-swap
and three-swap controls. Use `matched_motion.step12_vs_step13` for
the direct comparison. The intersection across all edits can be
much shorter because the single swap split on 52489.
