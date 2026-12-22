# Measured red coordinates at HyNomas visual block 39

## Question

The [context predictor](hy_box_i2v_context.md) improved velocity errors
slightly but a red box stopped too early and another acquired a second
symbol. Does removing prediction error also remove these failures?
This is a diagnostic using a known answer at one layer. It does not
test a new predictor or a production editing method.

Use the same +0.60 world-X shift, blue ring, red plus, fixed captions,
8-step schedule, T1 noise, seeds, rank-128 bases and decoder as before.
Keep the original donor, plain swap and contextual swap outputs. Repeat
the first three steps of the blue donor to recover the discarded tensors.
Verify both the BF16 block outputs and Euler step hashes against the
original run. For each red replay:

1. Fill the T0 cache with the red photograph. At the blue donor's exact
   input latent to step 3, read the red state **T** under the donor
   command at sigma 0.9375. This read leaves the cache unchanged.
   Require the hash of T to match the target queried after sampling
   in the previous blind test. T has 4,320 rows and 2,048 channels.
2. Start from the original noise. Keep the opposite red caption at all
   eight sampling steps. Use full donor coordinate swaps on steps 1
   and 2. Match the inputs, patched states, Euler outputs and live
   post-block-39 state **X** on step 3 to both prior red controls.
3. Let **D** be the step-3 blue state and **U** the same orthonormal
   basis learned on the two other, unmarked seeds. Replace the network
   output with the measured contrast D U − T U. Keep the FP32 order
   of operations. The proposed direction is
   `((D − X) U − (D U − T U)) Uᵀ`. Check that the coordinates agree
   numerically with `(T − X) U`. No network weights enter the replay.
4. Match the global Frobenius norm of the change **after** adding it
   to X and rounding to BF16. The control is the actual rounded
   `X + 0.875 (D − X) U Uᵀ`. Require the control hash and its norm
   to replay, and a relative gap at most 0.0001 from **both** the
   plain and contextual changes. The scalar applied to the measured
   direction can therefore differ from 0.875. No local token norm
   constraint or replacement of the remaining 1,920 dimensions is
   implied. Leave steps 4–8 alone.

The reference trajectory is the blue object's observed motion. T is
a measured answer to a cross-conditioned query at fixed donor x3.
It is not a video of the red object following a prescribed trajectory.
The queried x3 and the live recipient x3 are different. A remaining
failure would rule out prediction error as the sole explanation for it
in this test. It would leave the choice of conditioning, subspace,
normalization, earlier swaps and subsequent sampling unresolved.

## Measurements

Score raw 512 × 288 RGB at 24 fps, 120 frames per clip. Verify reference,
sample and decoded RGB hashes, common decoder noise and rotary inputs,
and the link between sampling and decoding. Register the box silhouette
to its table and repeat the horizontal tracking using the front symbol.
For each track subtract the median of the initial common observations
in frames 0–7. Compare displacement and signed velocity against blue on
common frames and contiguous 12-frame intervals (0.5 s) respectively.
Use the last eight samples for terminal displacement. Report a stop only
when the final band (±5 px, at least eight frames) is sustained and
the final half-second speed is at most 5 px/s. Keep edge contacts and
ongoing motion separate. All frame indices start at zero.

The paint check uses median R minus B on the largest saturated component
of each tracked frame. A red result must exceed +40 on the 8-bit scale.
A front symbol must have mask IoU at least 0.55 with its template and
beat the alternate template by at least 0.10. Review narrow light regions
on the sides separately. A reflection can also trigger this heuristic.
A clean front symbol alone cannot establish that all faces are correct.

## Replay checks

All nine donor states and their Euler outputs reproduced. For each red
seed the hash of T matched the blind query. The two earlier edits and
Euler outputs, the step-3 input X and the rounded plain control matched
the previous run. The maximum relative discrepancy between the proposed
coordinates and the direct computation of (T − X) U was 9.05 × 10⁻⁷.
The following norms cover all visual tokens, including background.
The cosine compares the rounded measured and plain changes.

| Seed | Plain norm | Network norm | Measured norm | Gain | Cosine |
| --- | ---: | ---: | ---: | ---: | ---: |
| 9017 | 104.31275 | 104.31265 | 104.31197 | 0.88184 | 0.693 |
| 35161 | 108.76713 | 108.76727 | 108.76744 | 0.83595 | 0.764 |
| 52489 | 92.01081 | 92.01147 | 92.01051 | 0.87922 | 0.715 |

The worst pairwise gap was 0.00105%. All three edits produced distinct
rounded states and distinct final samples per seed. Recomputing the
previous three-arm reports with the shared scorer reproduced all three
JSON files byte for byte.

## Decoded results

Errors are relative to the actual blue donor. Velocities are in px/s
and paths in px. Column entries are plain / network / measured. Common
windows are counted independently per seed. Values are descriptive,
since overlapping windows within one clip are highly correlated.

| Seed | Frames / windows | Velocity RMSE | Path RMSE | Front symbol velocity RMSE |
| --- | ---: | ---: | ---: | ---: |
| 9017 | 120 / 108 | 20.04 / 19.32 / 19.47 | 29.85 / 29.51 / 28.81 | 20.80 / 20.54 / 20.61 |
| 35161 | 88 / 76 | 35.32 / 35.14 / 35.12 | 35.74 / 35.54 / 35.52 | 35.98 / 35.69 / 35.69 |
| 52489 | 120 / 108 | 8.30 / 7.77 / 7.61 | 7.55 / 7.09 / 7.01 | 8.46 / 7.94 / 7.73 |

**9017.** The measured box settled at table x = 170.59, essentially the
same as plain (170.59) and one pixel to the right of the network (169.57).
The donor settled at 122.10. The measured box fell short by 48.98 px in
travel and entered the final band at frame 73 versus 94 for blue, a lead
of 0.875 s. The front symbol confirmed the 21-frame lead (74 versus 95)
and a 54.28 px shortfall. A small apparent path improvement measured
by the silhouette reversed when tracking the print. All three red
clips kept the front plus, with no narrow side flags. The blue donor
went left despite its right caption. The unedited red box also went
left in the prior experiment, so direction agreement here is weak evidence.

**35161.** Blue first moved 10 px left at frame 10, versus frame 34 for
all three red arms. At frame 40 the measured box had moved 28.48 px
versus 85.00 px for blue. Its peak leftward speed on common windows
was 114.96 px/s versus 81.81 px/s. The late acceleration masked this
delay at the edge. First contact was at frame 88 for blue, 89 for
plain and measured, and 90 for the network. Last observed left-edge
pixels occurred at 114 for blue and 116 for all reds. The stop is
unobservable. There were 33/89, 41/90 and 36/89 narrow side flags on
tracked frames for plain, network and measured respectively. The
measured arm triggered on frames 53–88. Frame 87 shows a fragmented
extra mark on the right face in all three red arms and a second ring
on blue. The original fixture has a single front print.

**52489.** The measured red box was still moving at −21.09 px/s in the
last half second, compared with −16.95 for the network, −18.01 for
plain and −34.09 for blue. It traveled 182.13 px left, 9.97 px short
of blue using unrounded values. The front symbol traveled 13.98 px
less than blue's ring. There is no observed stop. Side flags fell
from 73/120 with the network to 0/120 measured, matching plain.
Native crops at frames 52, 63, 78, 94 and 119 show an exposed red right
face with a second light symbol in the network arm only.

The measured arm retained the red class and a single recognizable front
plus on 329/329 fully tracked frames (120 + 89 + 120). Across those
frames the minimum per-frame median R minus B was +150. The three
per-clip medians were +158, +157 and +163, versus +155 in the original
red image. Mean front IoU was 0.882, 0.903 and 0.906 respectively.
These observations do not imply pixel-identical color or mark geometry.
No clip triggered a sizable second-body or multiple front-print flag.
These checks can miss overlapping bodies and, as seen here, side marks.

## Decision

Removing the predictor error cleared one secondary print but did not
recover the motion profile. Compared to the network, velocity RMSE
changed by +0.15, −0.02 and −0.17 px/s at the three seeds. The same
early stop and delayed departure survived. All donors moved left in
this one shifted fixture. Keep this diagnostic out of default inference.

Next isolate the choice of the input latent. Read the same desired red
command at the **live red x3** after steps 1 and 2, at the same sigma
and with the same cache. Compare its projected direction with the
fixed-blue-x3 target at equal rounded norm. If the timing errors persist,
test whether the earlier edits have already set the trajectory. Increasing
the predictor's capacity alone cannot correct the failures that remain
with its exact target in the current intervention.

## Reproduction

Use the [previous setup](hy_box_i2v_context.md#reproduction), including
D with the centered bases and L with the three shifted controls, their
input caches, receipts and decoded frames. Set M to a fresh output path.
The large token captures and learned checkpoints are not needed.

```bash
set -eu
for c in blue red; do
    "$TP" scripts/hy_box_measured.py "$D" "$L" "$M" --color "$c"
    for f in cube.png reference.json reference.npy; do
        ln -s "$L/$c/$f" "$M/$c/$f"
    done
done
"$EP" scripts/hy_box_marked_decode.py "$M" "$M"/seed{9017,35161,52489}/measured \
    --decoder build/hy_box_i2v_decode
"$EP" scripts/hy_box_measured_score.py "$L" "$M"
PYTHONPATH=scripts "$EP" -m pytest -q -p no:cacheprovider spec/hy_box_*_spec.py
```

All 243 box tests passed. A second score from the saved clips reproduced
the three four-arm measurement files byte for byte.
After verification the three blue state arrays and x3 per seed can
be discarded. Keep the small replay receipts, samples and decoded clips.
Recheck on any change to the fixtures, captions, basis, weights, cache,
schedule, intervention arithmetic, decoder or scoring method.
