# Three block 39 interventions on marked HyNomas boxes

## Design

The [previous ordinary replacement](hy_box_i2v_replacement.md) gave
two visible white prints for 77 frames on seed 52489. Keep its rank-128
basis fixed within each seed. It was fitted using the two other seeds of
an unmarked scene. This is a paired investigation of known failures.
There are no new objects or held-out outcomes here.

Use the same two marked photographs, left/right prompts, 512 × 288
output, eight Euler steps, 120 frames at 24 fps and seed-matched noise.
The red recipient has a white plus and the blue donor a white ring.
For 9017 the red prompt says left and the donor prompt says right.
For 35161 and 52489 they say right and left respectively.

Each swap applies `X + ((D - X) @ U) @ U.T` in FP32 after zero-based
block 39 on all 4,320 visual tokens. Round back to BF16. X is the live
recipient state at that step. Keep the red history cache and the live
text stream. D comes from the donor at the matching step and noise
level. The basis U has 128 columns and 2,048 rows. The first step uses
the original red prompt in all edits. Only the aligned and caption-only
runs switch from the second Euler step. A step covers the whole video.

| Arm | Coordinate source | Steps with swaps | Prompt on steps 2–8 |
|---|---|---|---|
| Previous replacement | Blue, desired direction | 1 | Original |
| Same red | Red, desired direction | 1 | Original |
| Aligned | Blue, desired direction | 1 | Desired |
| Repeat three | Blue, desired direction | 1, 2, 3 | Original |
| Caption switch alone | None | None | Desired |
| Red target | None | None | Desired, also on step 1 |

Changing the donor photo can change the path as well as the paint.
Measure same-red against its actual red donor and also the common blue
target. Compare aligned against caption-only for the contribution of the
first swap. Compare repeat-three against the previous replacement for
the effect of the two extra swaps.

## Checks

Reconstruct the first three steps of the blue rollout. Require the
original BF16 block state on step one and the original hashes of all
three post-Euler latents. Reject a changed history, seed noise, schedule,
basis or mismatched first-step state. Check aligned and repeat-three
against the former injection and first Euler latent. Caption-only must
start at the unmodified recipient latent. Retain the earlier red control,
blue donor and single swap for every seed.

Use the [previous measurement rules](hy_box_i2v_replacement.md#evaluation)
on the raw decoded arrays. Screen a transfer at horizontal tabletop
path RMSE ≤ 10 px with one object, and a matching endpoint within
10 px or an exit on the same side within eight frames with no return.
Report support. A low error on the prefix before a split is insufficient.
Use the median of the last eight frames for the endpoint with at least
four observations. Report entry into the final ±5 px band only if the
last eight positions are all observed inside it. Check motion over the
last half-second as well. Slow drift can pass this band test without
stopping. Edge contact can indicate a partial exit. Check disappearance
and return visually and by area.

Count duplicate enclosed prints even when the silhouette tracker rejects
the frame. Inspect saturated area above 1.5 times the initial median,
the largest connected blue region and both side edges. Compare strict
mark placement and separately the shapes of the individual prints.
Measure red paint on paired observations and the two exterior strips
of the table on all 120 frames. These strips cannot certify preservation
of occluded grain or shadows.

## Decoded results

None of the nine transfers reproduced both the specified blue motion
and the red object's appearance. Three swaps improved the horizontal
path on every matched prefix, and passed the motion screen on 35161
and 52489. All three of these clips had visible appearance defects.

Fifteen new runs plus nine previous clips gave 2,880 decoded frames.
All three prefix replays passed the first three post-Euler hash checks.
Relative coordinate errors after rounding were 0.163–0.255% across
15 swaps. Rechecking the nine previous clips reproduced the original
per-frame silhouette records and outer-table summaries.

Frame numbers start at zero. Positions are signed horizontal
displacements after registration against the table, relative to each
track's median over its first eight frames. RMSE uses frames where
both silhouettes were complete. This support is especially important
for the split and the exits.

| Seed | Swap | Blue path RMSE px / shared frames | Red target RMSE px / shared frames | Two prints, frames |
|---|---|---:|---:|---:|
| 9017 | Same red | 39.89 / 119 | 9.17 / 119 | 0 |
| 9017 | Aligned | 31.78 / 99 | 16.09 / 99 | 0 |
| 9017 | Repeat three | 17.39 / 102 | 20.32 / 102 | 0 |
| 35161 | Same red | 21.09 / 87 | 5.26 / 120 | 0 |
| 35161 | Aligned | 14.08 / 87 | 17.59 / 96 | 0 |
| 35161 | Repeat three | 5.28 / 87 | 21.94 / 88 | 0 |
| 52489 | Same red | 17.44 / 57 | 5.59 / 57 | 63 |
| 52489 | Aligned | 60.58 / 120 | 5.00 / 120 | 0 |
| 52489 | Repeat three | 4.63 / 120 | 56.61 / 120 | 0 |

Against the previous blue swap on **identical** frames, three swaps
changed RMSE from 30.52 to 16.92 px on 9017 (99 frames), 14.99 to
5.28 on 35161 (87), and 4.33 to 2.07 on 52489 (43). Only the last
comparison ends before the old split. For caption switch alone vs
aligned, errors were 76.54 vs 31.78 (99), 37.38 vs 14.08 (87) and
148.96 vs 60.58 (120). Switching the caption by itself did not
reproduce the aligned trajectories.

### What happened at the end

* **9017, rightward stop.** The blue silhouette settled at +136.58 px.
  Same-red ended at +196.15 px and clipped at frame 119. Its own red
  target ended at +177.66 px. The aligned and prior single swap both
  clipped on frame 99 and stayed partially visible to the end.
  After three swaps the front developed a step and a small white
  fragment. The saturation tracker lost the box after frame 101 as
  the face faded to beige. The plus stayed visible. See the separate
  print check below.
* **35161, left exit.** The blue donor first touched the left edge
  on frame 87 and was gone from 114. Three swaps gave 88 and 109,
  with no return. The previous single swap gave 93 and 116. The
  aligned box first reached the edge at 96 and remained partly
  visible at the end. The same-red box stayed in frame, ending at
  −105.33 px against its own donor's −120.44 px. It drifted back
  right at 30.1 px/s over the last half-second despite entering
  the endpoint band. The actual red donor held still.
* **52489, still moving left.** The old single swap showed two
  enclosed prints on frames 43–119 (77 frames). Using the same
  red photograph delayed the split to 57–119 (63 frames). Saturated
  area exceeded 1.5 times its initial value from frame 58 in the latter
  clip. Both aligned and repeat-three removed the two-box split.
  Aligned ended at +4.60 px against +3.87 for the red target and
  −137.37 for the blue donor. Repeat-three ended at −135.65 px.
  At frame 119 it was at −140.89 vs −143.88 px, still traveling at
  −37.9 vs −42.9 px/s over the last half-second. This is no stop test.

### Checking the faded box

For 9017 a post-hoc diagnostic follows the white print in both the
blue donor and repeat-three. Require exactly one component of the
original print size, value above 105 and saturation below 40 in
OpenCV HSV. Drop the saturated-rim requirement. Register its centroid
against the table independently of the box center. Keep this track
separate from the primary silhouette metric. Rerun at 35 and 45.

All three settings support 120 frames. At 40 the print ends at
+149.47 vs +142.68 px, only 6.79 px beyond the donor. But it enters
the final ±5 px band on frame 94 vs 107. Path RMSE is 15.39 px,
with a 37.37 px gap at frame 95. Across thresholds, the end gap
is 6.79–6.90 px and the band entry is 12–13 frames early. A similar
endpoint hides a material timing error. The median RGB in a five-pixel
rim around the plus changed from (189, 53, 36) in the first eight
frames to (159.5, 140, 124) in the last eight. Rejecting the faded
frames would hide this failure.

### Appearance

The strict plus check is sensitive to placement and framing.
The shape check normalizes each separate print and can miss fragments.
Inspect the frames as well. On 35161 repeat-three rotates and adds a
white badge to a previously blank side, clear on frames 85–91. The
enclosed-print count misses this. On 52489 repeat-three changes the
plus to a ring, recognized for all 64 frames from 56 through 119.
Red paint survives in this clip even while the donor symbol appears.
On 9017 a single counted print coexists with a stepped silhouette.
Zero double-print frames alone cannot establish object integrity.

The first denominator below counts frames measured by the red detector.
Paint MAE uses those same paired frames. The silhouette tracker above
uses a different hue mask and loses one extra frame on 35161 repeat-three.
None of the nine edits produced a detected blue region. The background
strips on rows 4–47 and 266–283 changed in every clip. MAE is mean
absolute RGB difference on a 0–255 scale against the red recipient.

| Seed | Swap | Strict plus / measured | Paint MAE | Table MAE, 120 frames |
|---|---|---:|---:|---:|
| 9017 | Same red | 119/119 | 11.93 | 1.03 |
| 9017 | Aligned | 93/99 | 11.68 | 1.07 |
| 9017 | Repeat three | 102/102 | 12.72 | 1.56 |
| 35161 | Same red | 120/120 | 9.71 | 1.68 |
| 35161 | Aligned | 93/96 | 5.98 | 1.66 |
| 35161 | Repeat three | 66/89 | 7.09 | 1.64 |
| 52489 | Same red | 57/57 | 7.63 | 1.41 |
| 52489 | Aligned | 120/120 | 13.17 | 1.32 |
| 52489 | Repeat three | 53/120 | 12.99 | 1.24 |

### Interpretation

Donor photo mismatch is unnecessary for the split on 52489. The aligned
clip instead resembles the red target's return path. Repeated swaps
can steer the motion more closely and also transfer the ring. A low
projection error certifies only the intervention at block 39.

Next compare swaps on steps 1+2 and 1+3 with the same step-one hash.
Test whether a later swap is necessary for the path or primarily changes
the symbol. Keep the faded front, extra side badge and plus-to-ring
transition as separate failure cases. These observations apply to
the present fixtures and seeds. Recheck after changes to photographs,
captions, weights, basis, step schedule, decoder or tracking.

## Reproduction

Keep D and E from the [previous run](hy_box_i2v_replacement.md#reproduction)
available. Set F to a fresh directory. TP points to the model Python
environment and EP to the CPU analysis environment. Run serially.

```sh
export PYTHONPATH="$PWD/scripts" PYTORCH_ENABLE_MPS_FALLBACK=0
"$TP" scripts/hy_box_marked_trials.py "$D" "$E" "$F" --phase capture --seeds 52489 35161 9017
"$TP" scripts/hy_box_marked_trials.py "$D" "$E" "$F" --phase trials --seeds 52489 35161 9017
"$EP" scripts/hy_box_marked_decode.py "$F" \
  "$F"/seed{52489,35161,9017}/{same_red,aligned,repeat3,caption_only,red_target} \
  --decoder build/hy_box_i2v_decode
"$EP" scripts/hy_box_marked_trials_score.py "$F" --seeds 52489 35161 9017
"$EP" -m pytest -q spec/hy_box_*_spec.py
```

Inspect `donor_prefix/seed*/states.json` and `trials/seed*/run.json`
for step hashes, and the separate arm files under `trials/seed*/` for
injection hashes and errors. The donor prefix is never published as a
complete clip. Inspect `seed*/trial_measurements.json` for the trajectories,
edge observations, prints, color, table and matched-frame comparisons.
