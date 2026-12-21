# Where does a single-cube continuation acquire its trajectory?

## Findings on 2026-12-21

**One within-seed transfer survived.** On 9017, keeping the left
caption and replacing the visual stream after block 39 on step one with
the right-caption stream reproduced the rightward slide and hold. The
donor and edited displacements were +146.27 and +146.31 px. The original
left continuation ended at −71.37 px. All 120 edited frames were
registered. Both edges translated right (+148.17 and +148.39 px).
The table-relative center displacement agreed with the donor to
0.33 px RMSE, maximum absolute difference 0.86 px. The signed half-second
velocity RMSE was 0.70 px/s. The horizontal range over the last 24
frames was 0.48 px versus 0.53 px for the donor. Final latent and decoded
display hashes differed. The matching motion is approximate.

For that comparison, subtract each clip's median center over frames
0–7, compare the resulting 120 horizontal displacements, and difference
them at lag 12 frames for velocity. These are tracker measurements, not
a subpixel accuracy guarantee for the scene. The same comparison after
a block 31 splice gives 80.16 px position RMSE. No other seed was
confirmed through to a final movie at block 39. This is evidence for
transfer of a whole trajectory at fixed noise, not separate knobs for
heading, speed and stopping.

All 48 step digests matched the previous run, and all six final NPY
files were byte-identical. Final-grid tracking RMSE was 3.52–6.41 px
for position and 7.84–15.44 px/s for signed half-second velocities.

| Step | Heading | Velocity | Final-second range and hold | Entire path |
|---|---:|---:|---:|---:|
| 1 | 5/6 | 2/6 | 1/6 | 2/6 |
| 2 | 6/6 | 6/6 | 5/6 | 6/6 |
| 3 | 6/6 | 6/6 | 6/6 | 6/6 |

These are post-FFN block 53 counts. On step two the unbroken passing
suffix across all six starts at block 49 for heading, 50 for velocity,
and 52 for path. The corresponding post-attention boundaries are 47,
51 and 52. By step three all four checks pass from block 43 post-FFN,
and by steps seven and eight they pass from block zero. The same onset
across several measures can reflect the shared template confidence gate.

The second step predicts the six paths within 5.4–10.6 px RMSE,
including the initial leftward move of 35161/right. For 52489/right
the final-second ranges estimated on steps 1, 2 and 3 are 8, 98 and
126 px versus 122 px in the video. Even step two gets the binary hold
decision right in all six cases. Only its range tolerance fails here.

On the first step the time-centered head contrast first exceeds cosine
0.5 to its terminal value at blocks 47, 49 and 49 for 9017, 35161
and 52489. Direct time-centered hidden contrast alignment with 9017
is 0.016 and 0.015 at block 31 for 35161 and 52489. At 53 it reaches
0.122 and 0.459 (reversed time −0.054 and −0.086). The stronger match
on 52489 coexists with its late reversal.

Within seed, swapping just the visual states revealed a transition that
the head readout missed. The first-step projection onto the donor change
jumps between the cuts at 23 and 31. At 39 the hybrid is within 1.8–6.5%
of the donor, relative to the original donor–recipient separation. All
three unmodified suffix controls and the three terminal swaps were exact.

| Seed | Projection at 23 | At 31 | At 39 | Relative distance to donor at 31 |
|---|---:|---:|---:|---:|
| 9017 | 0.011 | 0.800 | 0.997 | 0.364 |
| 35161 | 0.047 | 0.885 | 0.996 | 0.206 |
| 52489 | 0.036 | 0.931 | 0.999 | 0.193 |

These numbers apply to the whole image stream, with the original text
stream retained at the cut. The suffix experiment samples eight depths.
It does not resolve a specific block inside the interval, separate
attention from FFN causally, or isolate a physical control variable.

## Decoded edits

All five edited clips had 120/120 usable registered observations.
Horizontal positions below are in pixels relative to the median of the
first eight frames. The endpoint is the median of the last eight.
The extremum is the largest excursion in either direction, with sign.
The early speed column averages the absolute half-second slopes in the
first two seconds of the four-frame median track.

| Recipient and intervention | Extremum | Endpoint | Early speed, px/s |
|---|---:|---:|---:|
| 9017 left original | −71 | −71 | 16.4 |
| 9017 flip at 31 | +128 | −15 | 14.0 |
| 9017 follow-up flip at 39 | +147 | +146 | 48.7 |
| 9017 right donor | +147 | +146 | 48.7 |
| 9017 right half-time contrast | +139 | −15 | 46.0 |
| 35161 right original | −119 | +61 | 69.8 |
| 35161 right donor contrast | −136 | −4 | 18.7 |
| 52489 right original | +138 | +16 | 68.4 |
| 52489 right late donor contrast | +132 | −14 | 65.7 |

The 31 flip moves both edges right by about 132 and 128 px at the
peak, then returns sharply. The half-time trial includes a 63 px jump
between consecutive frames. On 35161 the leftward displacement at
roughly 2 s shrinks from 118 to 31 px, but the later wrong-way excursion
is larger. None of the four block 31 trials gives a direct right slide and hold.

On 52489 the first four-frame bin at least 16 px back from the
rightmost bin shifts from 4.25 to 3.92 s. Both clips show rotation.
The edited silhouette ends about 20% wider than at the start, so these
are apparent image-plane motions. The change in the first 80 frames has
4.37 px RMSE and 10.22 px maximum absolute deviation despite the
late-only splice. A hard temporal mask at one block is not a guarantee
of unchanged earlier frames.

## Measurement

Replay the [fixed-photo I2V probe](hy_box_i2v.md) with the
[motion-first description](../spec/fixtures/hy_box_i2v/motion-first.json)
on 9017, 35161 and 52489 in both directions. The prompt pair differs at
token 112. The static photograph, caption encoder, history draw, initial
noise and eight-step schedule are held fixed within each pair. The
diffusion transformer uses the extracted upstream blocks with MPS SDPA.
The video decoder uses the native Metal path. The output is five seconds
at 24 fps and 512 × 288. There is no training.

The [observer](../scripts/hy_box_motion_trace.py) reads the image stream
at the input to the second image normalization (post-attention) and at
the output of each block (post-FFN). The 54 blocks are numbered 0–53.
For each point it applies the same final head and records
`x - sigma * head(hidden, time)`. This gives 5,184 grids of shape
30 × 9 × 16 × 32. Only the last post-FFN head is trained at this
boundary. At later denoise steps the input already contains part of the
trajectory. An early readout on step eight cannot identify the layer that
made the original decision.

The [readout](../scripts/hy_box_motion_readout.py) searches the latent
grid for a 5 × 4 reference patch by normalized correlation with a
horizontal sub-cell fit. The reference track consists of 30 medians of
four decoded frames registered to the tabletop. Compare displacement
from bin zero. Each bin needs three usable frames. The
[scorer](../scripts/hy_box_motion_score.py) rejects weak responses
(median similarity below 0.30 or less than 32 px total range). It reports
the earliest block in the unbroken passing suffix through block 53,
separately after attention and FFN. A lone pass at 53 is possible.

* **Heading** measures the sign of the displacement near 2 s (median of
  bins 10–12, at least 16 px). Compare with what the video did, including
  wrong-way motion.
* **Velocity** uses signed half-second differences with RMSE at most
  24 px/s. **Path** uses position RMSE at most 16 px.
* **Hold** means at most 16 px of horizontal range in the last six bins.
  Require the same classification and range error at most 16 px. This
  tolerance includes a slow drift. It does not establish zero velocity.

These exploratory cutoffs were calibrated on the same six final grids.
A separate continuous check subtracts the temporal mean from each
right-minus-left grid on step one and measures cosine similarity to the
final such contrast for this step and seed. Only step one starts both
arms from identical video latents.

For each block also compare the first-step post-FFN image activations
directly across seeds. Take the cosine of the two right-minus-left
activation tensors at corresponding sites, first in raw form and then
after subtracting the time average at each spatial site and channel.
Reverse the recipient timeline as a check on temporal alignment. A low
cosine does not rule out a common lower-dimensional representation.

## Interventions

At eight post-FFN boundaries on step one, swap the image stream with the
opposite-prompt run from the same seed. Keep the recipient text state
at that depth and recompute the remaining blocks with the recipient
history cache. Project the change in the final clean estimate onto
donor minus recipient, normalized by squared donor distance. Zero is the
unmodified projection and one is the donor projection. This scalar is
unbounded. Also report the relative off-axis norm and distance to donor.
These suffixes measure first-step influence, not final movie displacements.
The recipient is left on 9017 and right on the other two seeds. The null
suffix after 31 must exactly reproduce the recipient. An image swap at
53 must exactly reproduce the donor at this step by construction.

Four trials continue all eight steps. Change image activations only after
block 31 on step one. All subsequent steps use the recipient prompt.
Let M = (R + L) / 2 and D = R − L for the same seed at the cut.

| Trial | Recipient | Image state at cut |
|---|---|---|
| flip | 9017 left | 9017 right |
| half_time | 9017 right | M(t) + D(t/2)/2 with linear interpolation |
| contrast | 35161 right | M + D₉₀₁₇/2 |
| late_contrast | 52489 right | M + D₉₀₁₇/2 in slots 20–29 only |

The cross-seed edits leave the recipient midpoint intact up to BF16
rounding. The paired contrast can still depend on the noise, appearance
and timing of both donor trajectories. Full-segment attention can spread
a late edit into earlier frames. Testing temporal resampling of D is
weaker than independently specifying a desired physical speed.
The sampler also saves all eight clean estimates per intervention for
checking whether a first-step change survives later denoising.

After the first flip showed a return toward the origin, repeat it at
block 39 as a follow-up with the same noise and left caption. This cut
was chosen after seeing its near-donor first-step estimate. It is a
within-seed diagnostic, not an independent validation set.

## Replay

Start from the motion-first baseline and environments in
[the fixed-photo instructions](hy_box_i2v.md#local-replay). Set B to
the existing six-clip baseline and T to a fresh scratch directory with
at least 16 GiB free. Run from the repository root. The trace retains
exact BF16 image states for all blocks of step one and six cuts on
subsequent steps. Avoid running two model jobs simultaneously.

```sh
export PYTORCH_ENABLE_MPS_FALLBACK=0 PYTHONPATH="$PWD/scripts"
"$TP" scripts/hy_box_motion_trace.py "$B" "$T"
"$EP" scripts/hy_box_motion_readout.py --baseline "$B" --grids "$T" --output "$T/readout.jsonl"
"$TP" scripts/hy_box_motion_transfer.py "$B" "$T" "$T/transfers"
"$EP" scripts/hy_box_motion_decode.py "$B" \
  "$T/transfers/seed9017/flip" "$T/transfers/seed9017/half_time" \
  "$T/transfers/seed35161/contrast" "$T/transfers/seed52489/late_contrast" \
  --decoder build/hy_box_i2v_decode
"$TP" scripts/hy_box_motion_transfer.py "$B" "$T" "$T/confirm" --flip-block 39
"$EP" scripts/hy_box_motion_decode.py "$B" "$T/confirm/seed9017/flip" --decoder build/hy_box_i2v_decode
"$EP" scripts/hy_box_motion_score.py "$T" "$T/readout.jsonl" "$T/scores.json" \
  --transfers "$T/transfers" --confirmation "$T/confirm"
"$EP" -m pytest -q spec/hy_box_motion*_spec.py spec/hy_box_i2v*_spec.py
```

Each replay must match the original input and step digests. Inspect
`scores.json`, `transfers/seed*/sweep.json` and the decoded
`motion.json` tracks and previews in each case. The scoring step fails
on missing layer data, incomplete four-frame bins or failed final-latent
calibration. Match noise and rotary tables when decoding.
