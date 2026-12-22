# Querying HyNomas block 39 at the recipient latent

## Discriminator

In the [fixed-input experiment](hy_box_i2v_measured.md), the red target
used the blue donor's input to denoise step 3. The red and blue trajectories
had already diverged. If that mismatch accounts for the early stop on 9017
and late departure on 35161, querying the desired command on the actual
red state should reduce those errors. Track the front plus as a second
position estimate in case a changing silhouette moves its apparent center.
Check whether the clean right face on 52489 survives.

## Intervention

Use the same +0.60 world-X shift, images, captions, eight steps, seed noise,
rank-128 bases and native decoder as in the fixed experiment. Use three
previous runs per seed as controls (plain, network, fixed) and the observed
blue motion as the reference. The original red sampling caption remains
opposite to the donor command at all eight steps.

1. Recover the three blue block outputs and donor input to step 3. Verify
   both the block and Euler hashes. Initialize the red T0 history and
   reproduce the prior fixed target at the blue latent as a positive control.
2. Run the first two full swaps. Require identical input and edited tokens
   and Euler outputs. At the start of step 3, use the actual red Euler
   result from step 2 for a read-only query with the donor command at
   sigma 0.9375. Capture the red post-block-39 tokens T. Discard the
   diagnostic velocity. Check the red latent again after the query.
3. Run the original red command at that same input. Require its unedited
   post-block tokens X to hash exactly as before. Rebuild the old edit and
   check its BF16 hash. Apply the new direction in the same FP32 order
   as before, checking agreement with `(T - X) U` in projected coordinates.
   U has 128 orthonormal columns in the 2,048-channel space. Scale the
   update across all 4,320 visual tokens to match the realized BF16 norm
   of the plain 7/8 swap. Enforce a relative tolerance of 0.0001 against
   plain, network and fixed. The nominal 7/8 sets the reference norm,
   not the multiplier for each new direction.
4. Leave the remaining five steps unchanged. Decode to 120 RGB frames at
   512 × 288 and 24 fps. Use the [same metrics](hy_box_i2v_measured.md#measurements)
   on common frames and uninterrupted half-second windows across all five
   arms. Keep exits and continuing motion distinct from observed stops.

## What changed inside the block

The blue prefixes, earlier red edits, both Euler updates, unedited X and
fixed-target BF16 edits reproduced at all three seeds. The new targets
were distinct from the fixed targets. The maximum relative discrepancy
against the direct projected direction was 2.53 × 10⁻⁶. The largest
pairwise norm gap among the four red edits was 0.00229% or less.

| Seed | Fixed norm | Live norm | Live / fixed before scaling | Live gain | Angle to fixed |
| --- | ---: | ---: | ---: | ---: | ---: |
| 9017 | 104.31197 | 104.31140 | 0.329 | 2.679 | 79.66° |
| 35161 | 108.76744 | 108.76496 | 0.335 | 2.496 | 79.39° |
| 52489 | 92.01051 | 92.01195 | 0.352 | 2.500 | 78.42° |

The ratio uses the unscaled projected contrasts. Angles use the full
rounded changes relative to X. At live x3, the difference between T and
X comes from changing the command alone. The fixed contrast also changed
the latent. Equalizing the global norm amplifies the live command signal
by about 2.5–2.7×. This test cannot establish the effect of applying the
unscaled signal or which particular tokens convey motion.

## What changed on screen

Each pair below compares fixed blue x3 / live red x3. Errors are relative
to the observed blue trajectory. Horizontal position is relative to each
clip's median start over the first eight frames. The velocity estimate is
24 × (x[t] − x[t−lag]) / lag over uninterrupted common windows. The
table uses lag 12. At lags 6 and 24, live also had higher velocity error
on every seed with both the silhouette and the front print.

| Seed | Common frames / windows | Velocity RMSE (px/s) | Position RMSE (px) | Print velocity RMSE (px/s) |
| --- | ---: | ---: | ---: | ---: |
| 9017 | 120 / 108 | 19.47 / 22.69 | 28.81 / 34.37 | 20.61 / 23.09 |
| 35161 | 88 / 76 | 35.12 / 36.48 | 35.52 / 36.05 | 35.69 / 37.52 |
| 52489 | 120 / 108 | 7.61 / 8.86 | 7.01 / 7.92 | 7.73 / 8.80 |

**9017.** The live box entered its final ±5 px band at frame 78, versus
73 for fixed and 94 for blue. Tracking the front print gives 79, 74 and
95. The time gap shrank by five frames at this tolerance, but with an
8 px band both red silhouettes enter at 72. The earlier stop persists
with 3, 5 and 8 px tolerances. The live center settled at table x = 176.08
versus 170.59 for fixed and 122.10 for blue. Travel fell from 134.90 to
127.90 px left, further from blue's 183.88 px. The donor actually moved
left despite its rightward caption. This fixture cannot establish correct
response to rightward commands.

The narrow white-mark detector missed a pale rectangular patch on the
right face in the live clip. A post-hoc spot check in raw RGB confirms
the contrast on frames 94–119. Using right and top edges R and Y of the
tracked box, compare columns [R−10,R−7) with [R−15,R−12) and [R−6,R−3)
on rows [Y+56,Y+70). The median difference over these 26 frames was
(+42, +32.5, +33.5) in 8-bit RGB. The contrast is visible. This check
does not identify a symbol or calibrate a general detector of extra marks.

**35161.** The live, fixed and blue silhouettes first traveled 10 px
left on frames 35, 34 and 10. The print gives 34, 33 and 9, confirming
the 25-frame delay for live. At frame 40 the live box had moved 26.99 px
against 85.00 for blue. The live peak leftward speed on common windows
was 116.00 px/s against 81.81 for blue. The two reached the left edge on
frames 89 and 88. Neither stop is observable. The live right face has a
recognizable extra plus at frame 87, where fixed has a fragmented mark
and the donor has an extra ring. There were 42/89 live side flags on
tracked frames (47–88) versus 36/89 for fixed (53–88).

**52489.** Live traveled 177.38 px left versus 182.13 for fixed and
192.11 for blue. All three were still moving left in the last half
second, at 13.09, 21.09 and 34.09 px/s respectively. The extra side
plus returned. There were 54/120 flagged frames (47, 55, 63, 67 and
70–119) versus 0/120 for fixed. It is visible in the native frames
78, 94 and 119.

The three live clips retained red and the front plus on all 329 tracked
frames out of 360. The lowest per-frame median R−B was +137. Mean front
print IoU in seed order was 0.898, 0.905 and 0.913 versus 0.882, 0.903
and 0.906 for fixed. No large split was detected. These tests do not
establish pixel identity or exclude small changes on other faces.

Keep the normalized live update out of the editor default. On this
shifted fixture, all three blue references moved left. The next test
should keep the same two full swaps and compare no edit at step 3,
the live contrast at gain 1 and the measured norm-matched gains. That
would separate errors present after the first two edits from a possible
effect of amplifying the live contrast.

## Reproduction

Use the [previous setup](hy_box_i2v_measured.md#reproduction). D contains
the unmarked bases, L the shifted controls and M the fixed-target run.
N must be a fresh output directory. No intermediate arrays from M are needed.

```bash
set -eu
"$TP" scripts/hy_box_measured.py "$D" "$L" "$N" --color blue
"$TP" scripts/hy_box_live.py "$D" "$L" "$M" "$N"
for c in blue red; do
    for f in cube.png reference.json reference.npy; do
        ln -s "$L/$c/$f" "$N/$c/$f"
    done
done
"$EP" scripts/hy_box_marked_decode.py "$N" "$N"/seed{9017,35161,52489}/live \
    --decoder build/hy_box_i2v_decode
"$EP" scripts/hy_box_live_score.py "$L" "$M" "$N"
PYTHONPATH=scripts "$EP" -m pytest -q -p no:cacheprovider spec/hy_box_*_spec.py
```

On the M2 Max, 255 tests passed. Rescoring all 15 clips (three new live
clips and twelve controls) reproduced all three JSON reports byte for
byte. Replaying the fixed edit reproduced its BF16 hash on each seed.

Retain receipts and decoded clips. The recovered blue block arrays and
blue input latents may be removed after verification. Recheck if the
fixture, weights, basis, cache, schedule, conditioning, arithmetic,
decoder or tracker changes.
