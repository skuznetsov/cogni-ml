# Absolute latent poses and matched phase conditioning

Offline study of the two frozen VAEs at 192 × 192, following
[opaque Qwen refinement](latent_phase_bounds.md). The purpose is to
decide which operations to keep between mouse events. Nothing here
changes the Studio editor or its model defaults.

## Experiment

[Prepare](../scripts/qwen_image21_phase_canonical.py) a read-only source
latent and foreground coordinates from one decode, cached by source digest
within a single codec session. The anchor is the mean of pixels above the
same contrast threshold as the Teacher. This assumes an exposed uniform
plane. It can include unrelated content in a cluttered scene. At each
absolute pose, apply the frozen parent predictor and an optional residual
Student to the original source. Use a 3 × 3 halo around the source and
destination token footprints. Project *every* branch onto this support,
including full strides and the temporary X then Y diagonal composition.
The zero pose returns the stored original. It never attempts an inverse
prediction. This stores the source scene and coordinates. It does not yet
factor the object into a separate background-independent latent.

[Replay](../scripts/qwen_image21_phase_replay.py) also implements a negative
control. Repeatedly translate by one pixel, feeding each result back as the
next input. Track the anchor analytically. This avoids accumulating an
extra segmentation error. Each direct pose must replay byte for byte after
the chained run. Compare serialized floats outside support to the immutable
input and test zero motion in all three direct arms.

The matched Students use the existing 96-wide residual network with two
depthwise 3 × 3 and pointwise mixing blocks. Both receive the parent
features and six signed periodic displacement tags. In the phase arm, eight
extra coordinates encode sine and cosine of the X and Y source and target
anchors modulo the physical stride, 16 for Qwen and 8 for Ideogram. The
other arm zeros exactly those eight coordinates. Whole strides bypass
the correction. The packed token lattice uses 16 px for both codecs.
This ablation tests one centroid feature. It cannot rule out a learned
local representation in object coordinates.

Use the existing [disjoint calibration schedule](../scripts/qwen_image21_phase_bank.py),
40 train identities, 8 validation identities, one pose each. Run 120 epochs
of AdamW per arm with identical initialization and order (seed 719).
Select only by relative squared error on masked latent corrections.
A zero correction scores 1. Train Qwen on the new 32-evaluation RGB
L-BFGS targets and Ideogram on the earlier 32-update RGB Adam targets.
The Qwen Student has **no** supervision from the 48-evaluation constrained
restart. The experiment does not establish how well that restart distills.

| VAE | Phase validation / epoch | Displacement validation / epoch |
|---|---:|---:|
| Qwen | .96259 / 18 | .96043 / 17 |
| Ideogram | .92732 / 8 | .91866 / 10 |

## Native observations

Freeze predictions before scoring. Use the [same four checks](latent_phase_bounds.md)
and keep raw B, native B and aligned native A separate. Count the 30 positive
axial moves on the original pendant, excluding +8 X and +8 Y in Ideogram
because those bypass both Students. The four signed or alternate-start
controls stay separate. Lower MAE is better. Strip errors use unit RGB.

| VAE / arm | Detail | Engraving | Opening | Combined | Strip vs B | Strip vs raw |
|---|---:|---:|---:|---:|---:|---:|
| Qwen parent | 0/30 | 0 | 2 | 0 | .17181 | .17058 |
| Qwen displacement | 0/30 | 0 | 1 | 0 | .18805 | .18703 |
| Qwen phase | 0/30 | 0 | 0 | 0 | .18755 | .18755 |
| Ideogram parent | 28/28 | 0 | 26 | 0 | .12676 | .14856 |
| Ideogram displacement | 28/28 | 0 | 27 | 0 | .12887 | .15113 |
| Ideogram phase | 28/28 | 0 | 27 | 0 | .13313 | .15581 |

The two +8 Ideogram controls pass. No fractional pose passed the combined
test for either Student. The phase input improved strip MAE against the
displacement arm on 18/30 Qwen moves and 5/28 Ideogram moves. It won
against the frozen parent on just 1/30 and 8/28. Lower latent validation
loss alone cannot justify enabling a Student.

For the 28 moves of length 2–15, compare direct phase vs repeated one-pixel
updates, including the two direct Ideogram bypasses. Object MAE fell from
.18480 to .12385 for Qwen and .16089 to .04176 for Ideogram. Stationary
background MAE in byte levels fell from 1.655 to .412 and 8.963 to .596,
respectively. In every chained run the cells outside the final active
region still matched the original. Local token protection cannot prevent
visible drift inside the region or the decoder's contextual effects.

## Timing

One M2 Max, prepared source, 15 synchronized repeats per pose, median
within pose and then p50/p95 across the non-bypass poses. The update
includes the parent, mask, residual and materialized result. The native
decode used a separate process with contiguous convolution, implicit MMA
and wide MMA enabled. Report the last 14 of 15 horizontal decodes after
one warm-up. These CLI timings exclude source preparation, IPC and display.
They cannot establish Studio latency.

| VAE | Parent p50 ms | Phase p50 / p95 ms | Displacement p50 ms | Warm native decode p50 / p95 ms |
|---|---:|---:|---:|---:|
| Qwen | .593 | 1.009 / 1.073 | 1.007 | 539.5 / 540.8 |
| Ideogram | .666 | 1.219 / 1.258 | 1.231 | 290.8 / 292.1 |

All 180 timing-run latent files matched the first replay. All 30 timing
PNGs matched the prior native decodes. Before using the process-only
Metal options for Ideogram, four source encodes and seven decodes matched
the ordinary path byte for byte. Check again on different software,
hardware, codec weights, geometry or input distributions.

## Reproduction

Use the prepared parent and calibration inputs from
[the Student experiment](latent_phase_student.md). Generate Qwen targets
in a fresh bank using the 32-call RGB solve in
[the bounds study](latent_phase_bounds.md). Store its JSONL as teacher.log
and expose each KEY_rgb.f32 as out/qwen/KEY_refined.f32 together with
the original gated seeds. The bank loader checks the identity schedule,
source digests, support sizes and protected bytes. Retain the original
Ideogram Adam bank. Use a fresh output root and the native codec CLI.

```bash
export PYTHONPATH=scripts
python3 scripts/qwen_image21_phase_canonical.py "$BANK" "$PARENT" "$MODELS" "$MODEL" "$WEIGHTS" --epochs 120
python3 scripts/qwen_image21_phase_replay.py "$TEST" "$PARENT" "$MODELS" poses "$MODEL" "$WEIGHTS" \
  --repeat 15 --chain --keys p{01..15}{x,y} minus_x minus_y swap_x swap_y > poses.jsonl
mkdir png
"$CODEC" decode "$MODEL" "$WEIGHTS" 192 png poses/*.f32
python3 scripts/qwen_image21_phase_integrity.py "$SCORING" "$MODEL" png score.json \
  --arms gated phase displacement chain --keys p{01..15}{x,y} minus_x minus_y swap_x swap_y
python3 -m pytest -q spec/qwen_image21_phase_{canonical,replay}_spec.py
```

The parent and Student checkpoint digests must match at load time. Changing
the weights, correction target, training schedule, anchor estimate, support
or measurement requires new comparisons.
