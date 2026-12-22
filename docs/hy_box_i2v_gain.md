# How much does the third HyNomas edit contribute?

## Question

The [live red query](hy_box_i2v_live.md) needed gains of about 2.5–2.7
to match the older edit's norm. An extra side plus appeared on 52489
and both the early stop on 9017 and late departure on 35161 persisted.
If the amplified edit creates these defects, removing it should suppress
them. If they survive at zero gain, that edit is unnecessary for their
appearance in this setup. Zero gain still includes the first two edits
and all subsequent sampling, so it cannot localize the cause to a
particular early block.

## Paired intervention

Keep the +0.60 world-X shift, initial noise, T0 history, text,
schedule, rank-128 basis and eight Euler steps from the previous run.
Use two full swaps in visual block 39 on steps 1 and 2. At the input to
step 3 (sigma 0.9375), measure the block output T with the blue donor's
command and the current red latent. Discard that diagnostic velocity.
The actual red command remains unchanged for the entire rollout.

With X the unedited red block output, D the blue block output and U the
channel basis, compute the same direction as in the amplified replay:

```
delta = ((D - X) @ U - (D @ U - T @ U)) @ U.T
```

This FP32 order preserves the previous arithmetic. The projection is
equivalent to (T − X) U Uᵀ in exact arithmetic. The edit covers all
4,320 visual tokens. The following five steps are unmodified.

| Arm | Step 3 output | Source |
| --- | --- | --- |
| zero | Return the original X tensor unchanged | Fresh rollout |
| unit | BF16(X + delta) | Fresh rollout |
| live | BF16(X + gain × delta) | Previous clip after replaying its edit |

Use the exact per-seed gain from the live receipt. The previous 0.875
field specifies the baseline used for norm matching. Applying 0.875
directly to delta would be a different intervention.

Require matching hashes for both earlier block inputs and outputs, both
Euler results, the new query target and the original step-3 input.
Rebuild the amplified BF16 output and require its hash and measured norm
to equal the saved values. For zero, record a step-3 identity check in
the probe and only steps 1 and 2 as interventions in the decoded case.

## Scoring

Decode to 120 frames at 512 × 288 and 24 fps. Frame numbers start at
zero. Use the actual blue donor trajectory. All three donors moved left,
including 9017 whose caption specified right. Track registered horizontal
position relative to the initial median over eight frames. Use only common
valid frames and uninterrupted windows. Estimate velocity at 24 fps as
24 × (x[t] − x[t−lag]) / lag. Use a 12-frame lag and repeat with 6
and 24 frames. Check the silhouette against the front print, which shares
the table registration. Identify a stop by sustained residence within
5 px of the final eight-frame median with at most 5 px/s terminal speed.
Report edge contact and continuing movement separately. Compare each
red trajectory to the donor and also compare the red trajectories
directly on that same support. Two equally large errors against the
donor could otherwise hide very different motion.

Measure paint color, front shape, possible duplicate bodies and narrow
side marks separately. Side flags can include highlights and miss pale
prints. Inspect the native RGB frames before interpreting those flags.

## Intervention checks

The three red trajectories per seed first diverged on Euler step 3.
All nine step-3 inputs matched their respective controls and all three
amplified BF16 edits replayed exactly. The following norms use the
realized block changes after rounding. At zero gain the block input to
the intervention and the returned tensor were byte-identical.

| Seed | Unit norm | Amplified norm | Applied gain | Final norm ratio | Final cosine |
| --- | ---: | ---: | ---: | ---: | ---: |
| 9017 | 38.94644 | 104.31140 | 2.67888 | 2.420 | 0.619 |
| 35161 | 43.58412 | 108.76496 | 2.49597 | 1.463 | 0.729 |
| 52489 | 36.81279 | 92.01195 | 2.50000 | 1.730 | 0.735 |

For the last two columns, subtract the zero-arm final sample from
the other two saved latent samples in float64. Report the ratio of
amplified to unit residual norms and their cosine over all elements.
The final changes are not scalar multiples of each other. These
quantities include rounding and subsequent denoising and do not
directly measure on-screen displacement.

## Motion and appearance

Triples use zero / unit / amplified gain. Errors are against the blue
donor on identical support. The window count uses a 12-frame lag.

| Seed | Frames / windows | Velocity RMSE (px/s) | Position RMSE (px) | Print velocity RMSE (px/s) | Side flags |
| --- | ---: | ---: | ---: | ---: | ---: |
| 9017 | 120 / 108 | 22.33 / 22.24 / 22.69 | 33.53 / 33.61 / 34.37 | 23.05 / 23.05 / 23.09 | 75 / 74 / 0 |
| 35161 | 88 / 76 | 36.25 / 36.49 / 36.48 | 35.98 / 36.07 / 36.05 | 37.41 / 37.48 / 37.52 | 43 / 44 / 42 |
| 52489 | 120 / 108 | 8.38 / 8.55 / 8.86 | 7.38 / 7.57 / 7.92 | 8.51 / 8.61 / 8.81 | 55 / 54 / 54 |

Each red arm retained red paint and a recognizable front plus on
329/329 tracked frames (120 + 89 + 120). The minimum normalized shape
IoU was 0.796. No second large body was detected. Front scores do not
test uniqueness on side faces or pixel identity. Side counts use all
valid red frames, including frame 88 on 35161 after blue clipped.

**9017.** The donor traveled 183.88 px left and settled on frame 94.
Zero, unit and amplified edits traveled 128.92, 128.92 and 127.90 px
and all settled on frame 78. The early stop persists with 3 or 8 px
bands and when tracking the print. The greatest separation between
any two red displacements was 2.56 px, versus a 55–56 px shortfall
relative to the donor at rest.

The zero and unit clips have a bright stripe on the right face. The
amplified clip has a dimmer patch that the side detector missed.
Repeating the [same local RGB contrast measurement](hy_box_i2v_live.md#what-changed-on-screen)
on frames 94–119 gave (+16, +110.5, +117.25), (+14.5, +107, +112.25)
and (+42, +32.5, +33.5) respectively. The stripe does not resolve
into an unambiguous plus.

**35161.** All three red silhouettes first traveled 10 px left on
frame 35 against frame 10 for blue. The front print crossed the same
threshold on frames 34 and 9. By frame 40 red had moved only 27 px
against 85 px for blue. Red later reached 116–117 px/s leftward on the
common windows against 82 px/s for blue. Red contacted the left edge
on frame 89, just one frame after blue. The stop is unobservable.
The three red displacement traces stayed within 1.50 px of each other.
All three show a second plus on the right face by frame 87. The donor
itself has a second ring there.

**52489.** The final eight-frame medians give 177.40, 177.36 and
177.38 px of leftward travel against 192.11 px for blue. The last
half-second speeds were 12.11, 12.03 and 13.09 px/s leftward against
34.09 px/s for blue. None of these clips demonstrates a stop. The
maximum gap between red displacements was 4.52 px by silhouette but
only 1.53 px by print. All three show a second plus on the right.

As a separate check on 52489, the [fixed blue-state query](hy_box_i2v_measured.md)
left the right face clean on frames 75, 94 and 119. The live amplified
edit shows a plus at all three times despite practically equal realized
norms (92.01051 fixed and 92.01195 live). The two queries share the
same red prefix and unedited input. Changing the direction can suppress
the extra print in this case. The live edit is unnecessary for it to
appear.

## Decision

Do not promote a higher gain. Zero had the lowest displacement RMSE on
all three seeds. Amplification increased silhouette velocity error
relative to zero at all three lags on every seed. Small differences in
rank depend on the tracking method. On 9017 at lag 24 the print gives
19.64 / 19.57 / 19.54 px/s while the silhouette gives 18.85 / 18.74 /
19.01 px/s. The early stop and the late start survived the tests.

This result is limited to one shifted scene, three leftward donors
and one direction per seed. To localize the timing failures, keep the
third edit off and compare no edits, step 1 only, step 2 only and the
existing 1+2 arm. Separate any future direction test for appearance
from the timing test.

## Reproduction

On the M2 Max, six new rollouts and six archived controls produced
three four-way reports. Rescoring the twelve decoded clips reproduced
each JSON report byte for byte. The HyNomas box suite passed 267 tests.

Use the [live experiment setup](hy_box_i2v_live.md#reproduction).
D holds the bases, L the shifted controls, M the fixed measurement and
N the live measurement. O is a fresh output path. Retain the input
receipts, original references, latent samples and decoded clips.

```bash
set -eu
"$TP" scripts/hy_box_measured.py "$D" "$L" "$O" --color blue
"$TP" scripts/hy_box_gain.py "$D" "$L" "$M" "$N" "$O"
for c in blue red; do
    for f in cube.png reference.json reference.npy; do
        ln -s "$L/$c/$f" "$O/$c/$f"
    done
done
"$EP" scripts/hy_box_marked_decode.py "$O" "$O"/seed{9017,35161,52489}/{zero,unit} \
    --decoder build/hy_box_i2v_decode
"$EP" scripts/hy_box_gain_score.py "$L" "$N" "$O"
PYTHONPATH=scripts "$EP" -m pytest -q -p no:cacheprovider spec/hy_box_*_spec.py
```

After verification the blue step arrays and x3 can be discarded.
Recheck if the fixture, weights, captions, history, basis, schedule,
intervention arithmetic, decoder or tracking method changes.
