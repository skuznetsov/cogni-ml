# Fine detail after RGB registration

Can a second-stage optimizer restore fine engraving while preserving
the three colored marks and the flat background? The
[previous field inversion](latent_phase_feature_teacher.md) often
improved its own loss while missing the engraving. This experiment
compares two continuations of the same 32-step RGB solution. Only the
latent tokens change. Both VAEs stay frozen. No target encoder, diffusion
pass, RGB compositing or Studio behavior is involved.

## Design

Use [RGB registration](latent_phase_decoder.md) from the tuned parent
for the first 32 Adam updates. The [continuation](../scripts/qwen_image21_phase_hybrid.py)
reads identical saved seeds for both branches, resets Adam and uses
16 more updates with the same cosine schedule. Alternate which branch
runs first. Keep the eighth hybrid update as a checkpoint on this
trajectory. It does not have a separately tuned eight-step schedule.

* **RGB48** continues the original RGB value and signed slope terms.
* **Hybrid48** adds .008 times the normalized 32-channel field loss from
  the previous experiment, .55 times a signed periodic response loss,
  .15 times mean smooth absolute RGB error on the decoded source plane
  (contrast below .04), and .01 times mean squared latent drift from
  RGB32. Measure all image terms on the overlap without wrapping. Use
  the same source-derived active tokens with a one-token halo and
  restore the original latent outside it at every step.

At every valid position along each axis, take three consecutive groups
of four luminances. Each group yields the pair
`((y0-y2)/2, (y1-y3)/2)`. Weight the window by the squared positive
part of the smallest of the three pairwise dot products in the source
minus .02². Normalize across both axes with a denominator floor of
.0001. Minimize the weighted mean squared error of the six signed
components. A single step edge has no three-period response. Reversing
the phase at constant amplitude incurs a penalty. The four-pixel period
uses prior knowledge of the synthetic pattern. The optimizer sees no
stripe location, pose, mask from the renderer or destination data.

### Rate selection on other scenes

Use the validation identities c072 through c075, respectively +4 X,
+6 Y, +15 X and +10 Y, with the same .12 first-stage rate. Compare
restart rates .06 and .02. Choose the lowest hybrid48 RGB MAE at
high-curvature foreground pixels among rates that keep background
MAE at or below RGB32. This is a small calibration set. It is separate
from the pendant and is not an independent estimate of generalization.

Evaluate native PNGs against the raw destination. The foreground differs
from the median color of the top eight rows by more than .10 in any
channel. Fine pixels have absolute luminance deviation from the average
of their two immediate neighbors above .13 along either axis. Background
excludes the foreground dilated three times with a four-connected cross.
Report equal-scene means in 8-bit levels, fine pixels / background.

| VAE | RGB32 | RGB48 at .06 | Hybrid48 at .06 | Hybrid48 at .02 |
|---|---:|---:|---:|---:|
| Qwen | 17.786 / 2.022 | 15.564 / 1.659 | 15.707 / 1.600 | 16.058 / 1.614 |
| Ideogram | 12.452 / .861 | 12.306 / .825 | 12.334 / .823 | 12.410 / .895 |

Select .06 for both VAEs and both branches before the pendant run.
On these four scenes RGB48 has slightly lower fine-pixel error than
the hybrid at the same rate. Retain this counterexample when interpreting
the repeated stripe results below.

## Pendant evaluation

Use the original 192 × 192 synthetic pendant on an exposed flat plane,
moving by 1–15 pixels on each axis plus nine separate controls. The
30 main poses share one source. Freeze all latents, native predictions
and logs before attaching labels. Exclude stride bypasses from solver
comparisons (16 px for Qwen, 8 px for Ideogram). Report both +8 moves
separately for Ideogram. No selection between iterations per pose.

Require all three centers within 3 px, no extra detections, every
color IoU ≥ .55, and mark and object RGB MAE ≤ .08. Strict engraving
requires MAE ≤ .08 on the 2 × 26 strip and signed gain in [.5, 1.5].
Compare these MAEs with the native reconstruction of the true destination
B and measure gain, amplitude and absolute phase error against the raw
pattern. Evaluate background and newly exposed regions against the raw
destination in byte levels. A smaller mean need not imply a strict pass.

| VAE / method | Marks | Engraving | Mark MAE | Strip MAE | Gain | Phase | Background | Vacated |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen RGB32 | 30/30 | 0/30 | .02877 | .15217 | .289 | 9.04° | .633 | 9.226 |
| Qwen RGB48 | 30/30 | 2/30 | .02616 | .13278 | .402 | 7.55° | .532 | 6.933 |
| Qwen hybrid40 | 30/30 | 0/30 | .03154 | .15628 | .529 | 4.84° | .599 | 8.514 |
| Qwen hybrid48 | 30/30 | 0/30 | .02708 | .14418 | .598 | 3.98° | .560 | 7.798 |
| Ideogram RGB32 | 28/28 | 19/28 | .02826 | .07579 | .655 | 6.44° | .855 | 2.061 |
| Ideogram RGB48 | 28/28 | 20/28 | .02853 | .07401 | .683 | 5.53° | .882 | 2.124 |
| Ideogram hybrid40 | 28/28 | 20/28 | .02903 | .07465 | .681 | 6.14° | .759 | 1.897 |
| Ideogram hybrid48 | 28/28 | 19/28 | .02849 | .07424 | .692 | 5.33° | .885 | 2.124 |

* **Qwen.** RGB48 passes at +4 and +13 X. Hybrid48 improves relative
  to RGB32 on 20/30 engraving errors. Against equal-budget RGB48 it
  improves only 12/30, and background error improves on just 4/30.
  Contrast alone passes on 23/30 versus 10/30 for RGB48. Every hybrid
  move misses the strip MAE gate. At +4 X gain rises from .638 to .790
  while MAE rises from .0764 to .1210.
* **Ideogram.** Both +8 bypasses pass, bringing RGB48 and hybrid48
  to 22/30 and 21/30 overall. The only gate change between these two is
  +10 X, where strip MAE is .078783 versus .080040. The latter exceeds
  the threshold by .000040. Avoid reading a perceptual difference into
  this one count. Hybrid48 lowers strip MAE on only 9/28 pairs. The
  earlier hybrid checkpoint ties RGB48 on strict passes.
* **Stationary pixels.** Compare the output to the native source A
  outside both silhouettes with two pixels of margin. No optimized
  hybrid48 frame preserves the entire region byte for byte. A mean
  48.64% of Qwen pixels and 41.87% of Ideogram pixels change in at
  least one channel, but only 1.799% and .003% change by more than
  five byte levels. Even native B changes 11.94% and 37.09% of pixels
  there. Exact latent support does not imply exact RGB support.

### What the stripe score measures

Compare the source strip in its original coordinates directly with
the destination strip at its translated coordinates, without rendering
an edit. Use the same signed gain against raw B, centering each column.
A perfect copy of decoded A would pass the strict stripe test on 29/30
Qwen positions (MAE .0535) and 19/28 Ideogram positions (.0758).
This is a diagnostic of the reference, not an upper bound on a solver.
B itself passes every move.

For Qwen, the hybrid strip differs from the aligned decoded source by
.1435 MAE, compared with .1264 for RGB48. Mean absolute per-channel
bias against B, computed by averaging each signed error over the strip
before taking its magnitude, rises from .0892 to .1129. After removing
this offset for analysis only, MAE drops slightly from .1179 to .1134.
The signed filter ignores constant offsets. Fitting its response can
leave the local color seriously wrong. For Ideogram the hybrid is
already within .0166 MAE of the source strip. Even a perfect copy of
that source may disagree with how the same decoder represents a
different token phase. Report both references when testing a successor.

### Ablation and failure cases

Rerun +4 X, +11 Y, +9 X and +2 Y with only the hidden term removed.
The [probe](../scripts/qwen_image21_phase_hybrid_probe.py) uses a zero
projection on both sides of that term. The other weights, seed and
restart schedule remain unchanged. These poses form the replay subset,
not a new validation set. Below are means over those four moves.

| VAE / method | Mark MAE | Strip MAE | Gain | Both gates |
|---|---:|---:|---:|---:|
| Qwen RGB48 | .02753 | .12464 | .425 | 1/4 |
| Qwen hybrid48 without field | .02839 | .13616 | .636 | 0/4 |
| Qwen hybrid48 | .02819 | .13356 | .633 | 0/4 |
| Ideogram RGB48 | .02785 | .07567 | .687 | 3/4 |
| Ideogram hybrid48 without field | .02798 | .07599 | .688 | 3/4 |
| Ideogram hybrid48 | .02799 | .07565 | .692 | 3/4 |

Spread each source window's weight uniformly over its 12 samples.
The labeled stripe receives 79.3% of this weight for Qwen and 78.2%
for Ideogram. The detector finds the intended region in this example.
Adding the field reduces mean strip error slightly on this subset
without changing a single pass. This comparison does not isolate the
phase term from the plane and drift penalties.

On nine separate controls, hybrid48 passes both gates 3/9 times for
Qwen and 9/9 for Ideogram. RGB48 passes 3/9 and 8/9. Inspecting the
native +11 Y crop exposes another limitation. Both Qwen branches
pass the three-mark gate despite a diffuse gold halo where the small
loop should be. The loop is distinct in native B. The existing gates
cannot certify preservation of the entire piece.

Keep this Teacher offline. Neither model shows a convincing improvement
over matched RGB updates for engraving. Defer Student distillation.
Next, constrain local color means around the detected repeats and
measure the outline and loop separately. Compare fidelity to the
translated source and to native B on another object before drawing
conclusions about real jewelry.

## Timing and repeatability on Apple M2 Max

Seconds per move, p50 / p95, from a prepared RGB32 seed. Measure
each non-bypass sweep move once per branch with synchronized latent
readback. The final PNG time includes the native worker round trip
and disk write. It excludes loading the seed, preparing source
features and support, and the additional intermediate PNG.

| VAE / method | Moves | Latent | Through PNG |
|---|---:|---:|---:|
| Qwen RGB48 | 30 | 4.414 / 4.835 | 4.679 / 5.210 |
| Qwen hybrid48 | 30 | 4.580 / 5.090 | 4.840 / 5.407 |
| Ideogram RGB48 | 28 | 2.512 / 2.592 | 2.658 / 2.761 |
| Ideogram hybrid48 | 28 | 2.550 / 2.617 | 2.701 / 2.905 |

Also replay from the parent prediction with the source already
prepared. Recompute RGB32 and compare it byte for byte with the
archived seed before continuing. The medians below are cumulative
over the four nonzero replay poses. Exclude the zero bypass.

| VAE | Through RGB32 | Through hybrid48 latent | Through final PNG |
|---|---:|---:|---:|
| Qwen | 8.828 | 13.199 | 13.585 |
| Ideogram | 5.049 | 7.590 | 7.738 |

In the main sweep, initial source preparation took 126 and 74 ms
respectively. Native worker startup took .965 and .253 s, followed
by two warmup decodes. The machine was shared, including scoring
during part of the Qwen replay. Treat timings as observations on
this host without a controlled speed claim.

All 234 PNGs from 39 poses, three checkpoints and two VAEs matched
byte for byte after a native decoder restart. The full replay on
four moves plus zero reproduced all 20 hybrid checkpoint latents
and their PNGs. All Qwen RGB48 latents also matched the archived
48-step RGB run. These checks measure repeatability on this fixture,
not agreement with the target or a guarantee across runtime versions.

## Reproduction

Continue from the [32-channel Teacher run](latent_phase_feature_teacher.md#reproduction).
Use its scored directory `$b` only to copy the archived RGB seed and
support witness into the blind run. The offsets and source latents come
from the separate source-only archive. Keep the scored results out of
the fresh prediction directory. Use Bash, MLX for the optimization,
the resident native decoder for PNG delivery, and the scoring interpreter
with SciPy and Pillow for the audit.

```bash
set -euo pipefail
x=$(mktemp -d)
c="$x/data"
mkdir "$c"
cp -R "$g/archive/z" "$g/archive/rows.json" "$c/"
for m in qwen ideogram; do
  mkdir -p "$c/out/$m"
  cp "$b/out/$m"/*_{gated,refined}.f32 "$c/out/$m/"
  for f in "$c/out/$m"/*.f32; do cmp "$f" "$out/out/$m/${f##*/}"; done
done
shasum -a 256 "$c/rows.json" "$c"/z/*/*.f32 "$c"/out/*/*.f32 \
  "$u"/ch32/cache/*/basis.npz > "$x/inputs.sha"
for m in qwen ideogram; do
  weights=$IDEOGRAM
  if [[ $m == qwen ]]; then weights=$QWEN; fi
  "$fit" scripts/qwen_image21_phase_hybrid.py "$c" "$u/ch32/cache" \
    "$m" "$weights" "$j/decode" --lr .06 > "$x/hybrid-$m.log"
  test "$(wc -l < "$x/hybrid-$m.log")" -eq 39
done
shasum -a 256 -c "$x/inputs.sha"
shasum -a 256 "$c"/out/*/*.f32 "$c"/png/*/*.png "$x"/hybrid-*.log > "$x/frozen.sha"
for m in qwen ideogram; do
  mkdir -p "$x/check/$m"
  files=("$c/out/$m"/*_{rgb48,hybrid40,hybrid48}.f32)
  test "${#files[@]}" -eq 117
  run_codec decode "$m" "$x/check/$m" "${files[@]}"
  for f in "$x/check/$m"/*.png; do cmp "$f" "$c/png/$m/${f##*/}"; done
done
shasum -a 256 -c "$x/frozen.sha"
s="$x/scoring"
mkdir "$s"
cp "$b/rows.json" "$s/"
for dir in frames oracle masks; do ln -s "$b/$dir" "$s/$dir"; done
ln -s "$c/z" "$s/z"
arms=(refined feature32 rgb48 hybrid40 hybrid48)
for m in qwen ideogram; do
  mkdir -p "$s/png/$m" "$s/out/$m"
  cp "$b/refine-$m.log" "$s/"
  cp "$b/out/$m"/*_feature32.f32 "$c/out/$m"/*.f32 "$s/out/$m/"
  cp "$b/png/$m"/*_{a,b,gated,refined,feature32}.png "$c/png/$m"/*.png "$s/png/$m/"
  for f in "$s/oracle/"*_b.png; do
    k=${f##*/}
    cp "$f" "$s/png/$m/${k%_b.png}_raw.png"
  done
  for a in rgb48 hybrid40 hybrid48 feature32; do
    "$score" scripts/qwen_image21_phase_student_audit.py "$s" "$m" \
      --method "$a" > "$x/$a-audit-$m.json"
  done
  "$score" scripts/qwen_image21_phase_detail_audit.py "$s" "$m" \
    --methods "${arms[@]}" > "$x/details-$m.json"
  "$score" scripts/qwen_image21_phase_multi_audit.py "$s" "$m" \
    --methods b raw "${arms[@]}" --controls > "$x/regions-$m.json"
  for metric in score background; do
    "$score" "scripts/qwen_image21_phase_$metric.py" "$s" "$m" \
      --methods raw "${arms[@]}" > "$x/$metric-$m.json"
  done
done
```

For a full replay, repeat the setup into an empty directory with rows
restricted to `p04x`, `p11y`, `p09x`, `p02y` and `zero`. Pass
`--replay-from "$lab/tuned"` to the same command. It checks both
first-stage tensors before running the hybrid branch. Compare both
checkpoints with the frozen predictions using `cmp`. Exclude zero
from timing. For the ablation on this subset run
`"$fit" scripts/qwen_image21_phase_hybrid_probe.py "$subset" "$m" "$weights" "$dest" --lr .06`.
Use a fresh destination per model. Decode the resulting four files with
`run_codec decode`, pass the native images to the same
`qwen_image21_phase_score.score` function, and sum the saved footprint
over the source engraving. Keep the scored poses separate from the
probe input. The probe only receives the blind replay subset.
