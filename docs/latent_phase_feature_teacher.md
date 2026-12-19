# Inverting 32 transported decoder features

This offline experiment follows the [channel ablation](latent_phase_channels.md).
The prior readout test showed that 32 coordinates suffice to recover the
frozen decoder's RGB output directly from its final hidden field on this
source. Can an edited latent reproduce that field after a translation?

## Matched experiment

Use the same synthetic pendant at 192 × 192 on a flat plane. Move by
1–15 pixels on X and Y separately, plus nine control moves. The main
sweep shares one source. These are 30 poses of one object, with no
estimate of variation across objects. A physical stride bypasses the
optimizer (16 px for Qwen, 8 px for Ideogram). Exclude Ideogram's two
+8 moves when comparing the solvers.

The [feature Teacher](../scripts/qwen_image21_phase_feature_teacher.py)
receives the source latent, key and axial displacement only. Load the
same parent predictor and use the [RGB Teacher](latent_phase_decoder.md)
support, source contrast weighting, 32 Adam updates and cosine schedule
starting at .12. Reinsert the source outside the support at every update.
The decoded source determines support and weights. Only the latent is
optimized. There is no target encoder, denoising, parameter update or
pixel compositing. Save iteration 8 of that trajectory as a checkpoint.

Cache the source field immediately before the final convolution. The
basis covers 27 directions from the three RGB output filters and five
complementary directions fitted to 72 training sources. Scale each
channel by its training standard deviation. The training mean cancels.
Match the source at (x,y) to the candidate at (x+dx,y+dy) on the common
domain without wrapping or filling uncovered pixels. Apply the existing
smooth absolute penalty plus .8 squared error to these differences
and .35 times the smooth penalty on horizontal and vertical first
differences. This changes the space and scale of the loss. It does not
establish that .12 is a good learning rate for both spaces.

Freeze both sets of emitted latents and native PNGs before adding poses,
masks and targets. Compare the same 32-channel Student, the RGB Teacher
and the two feature checkpoints. Require all three centers within 3 px,
no spurious detections, IoU ≥ .55 for every color and both mark and
object MAE ≤ .08. The 2 × 26 engraving must have MAE ≤ .08 and signed
gain in [.5, 1.5]. MAE compares to B, the native reconstruction of the
true destination. Gain, carrier amplitude and phase compare to the raw
engraving. Phase is unstable when amplitude approaches zero.

## Native output

Counts exclude stride bypasses. Hits count matched centers across the
three colors. Extras count spurious components. Amplitude and phase
describe the luminance carrier. Background and vacated errors are in
byte levels against the raw scene, using the same region masks as v8.

| VAE / method | Hits | Extras | Strict marks | Strict stripe | Mark MAE | Stripe MAE | Gain | Amplitude | Phase | Background | Vacated |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen Student 32 ch | 75/90 | 8 | 0/30 | 0/30 | .11298 | .18221 | .006 | .050 | 56.1° | .399 | 5.470 |
| Qwen RGB 32 | 90/90 | 0 | 30/30 | 0/30 | .02877 | .15217 | .289 | .315 | 9.0° | .633 | 9.226 |
| Qwen field 8 | 86/90 | 45 | 0/30 | 0/30 | .09363 | .18731 | .226 | .264 | 27.5° | 1.503 | 16.644 |
| Qwen field 32 | 89/90 | 14 | 19/30 | 0/30 | .05168 | .16031 | .403 | .424 | 12.5° | 1.398 | 13.702 |
| Ideogram Student 32 ch | 84/84 | 0 | 28/28 | 1/28 | .04586 | .10753 | .285 | .351 | 30.9° | .525 | 2.094 |
| Ideogram RGB 32 | 84/84 | 0 | 28/28 | 19/28 | .02826 | .07579 | .655 | .651 | 6.4° | .855 | 2.061 |
| Ideogram field 8 | 84/84 | 0 | 28/28 | 13/28 | .03268 | .08579 | .601 | .598 | 6.8° | 1.246 | 2.544 |
| Ideogram field 32 | 84/84 | 0 | 28/28 | 17/28 | .02796 | .07581 | .686 | .680 | 5.3° | .898 | 1.988 |

* **Qwen.** At 32 steps, mark and stripe MAE improved over Student in
  29/30 and 22/30 moves. Against RGB these counts were 1/30 and 12/30.
  Horizontal moves produced much stronger signed contrast than vertical
  ones (.517 vs .289). Eight moves passed the gain limit. None passed
  the stripe MAE limit. Extra detections, object error and visible
  background changes make the higher average contrast a poor guide to
  preservation.
* **Ideogram.** All 28 moves passed the contrast limit after 32 steps.
  Stripe MAE improved against RGB in 16/28 cases, but the mean error was
  nearly identical. The strict check gained +3 Y and lost +2 Y, +10 X
  and +10 Y. Including both +8 bypasses, strict engraving passed 3, 21,
  15 and 19 times out of 30 in table order.
* **Controls.** The nine extra poses include zero, aligned displacements,
  alternate placements and negative moves. Qwen field 32 passed both
  gates on 3/9 (zero, +16 X and +16 Y). Ideogram passed 9/9. Native
  direct destination reconstruction passed both gates in 30/30 main
  poses per model. Every gated starting latent matched the earlier
  solvers byte for byte. No update changed a latent bit outside the
  support. All 156 checkpoint PNGs matched fresh native decodes.
  Recomputed Student and RGB scores matched their archived records.

## Is the target achievable inside this support?

The [diagnostic](../scripts/qwen_image21_phase_feature_probe.py) runs
only after freezing predictions. Construct a known-answer control from
target B tokens on exactly the active support and original A elsewhere.
Verify B against the archived native PNG and replay the measured feature
loss at the initial, intermediate and final latents. Each entry below is
the mean over non-bypass poses. Latent RMSE compares only active scalars
to encoded B in each model's own units. A latent distance is not a
perceptual metric.

| Method | Qwen field loss | Qwen latent RMSE | Ideogram field loss | Ideogram latent RMSE |
|---|---:|---:|---:|---:|
| Gated parent | 1.48604 | .18210 | .39699 | .21899 |
| Student 32 ch | 1.42483 | .22614 | .37762 | .24561 |
| RGB Teacher | .62976 | .31350 | .19651 | .38056 |
| Field 8 | 1.26001 | .32285 | .21575 | .32231 |
| Field 32 | .72136 | .34117 | .16254 | .35068 |
| Known B inside support | .30716 | 0 | .27344 | 0 |
| Full B | .27164 | 0 | .27304 | 0 |

The known-answer control passed both checks on **30/30 Qwen and 28/28
Ideogram**. Stripe MAE was .02300 and .00228, respectively. Thus the
mask admits a solution on this fixture. The control needs the actual
destination, which is unavailable in a real edit.

* For Qwen, the known-answer control has lower loss than the feature
  Teacher on every move. Even RGB optimization wins on the mean field
  loss. Test a more stable initialization or step schedule before
  widening the representation again.
* For Ideogram, the feature Teacher scores lower than both the control
  and full B on all 28 moves, yet fails strict engraving on 11. This
  reversal persists in the mean over the 27 RGB-filter directions alone
  (.171 vs .290 for the control). Fitting a translated feature map can
  favor a different solution from re-encoding the translated scene.
* On both models the final field loss improved over the gated parent
  on every optimized sweep move. Active latent RMSE against B increased
  on every such move. Neither exact inversion nor product fidelity
  follows from a lower feature loss.

Keep the existing Studio behavior. A useful next comparison is an
RGB-initialized solve with a penalty on the signed, phase-sensitive
response of the final output filters and a constraint on background
drift. Tune on calibration sources, then test a different marked object.

## Timing on Apple M2 Max

Seconds per non-bypass edit with a prepared source, p50 / p95. Each
pose is timed once in X/Y order with Qwen first. Step 8 is a synchronized
intermediate checkpoint. Measure its time before any PNG work. Step 32
includes synchronized prediction and host readback. Wall time runs from
the parent prediction to the native worker's reply after PNG writing.
The separate render for step 8 and validation happen afterwards.

| VAE | Latent at 8 | Latent at 32 | Native PNG stage | Wall through PNG |
|---|---:|---:|---:|---:|
| Qwen | 2.113 / 2.764 | 8.639 / 11.734 | .310 / .492 | 8.930 / 12.122 |
| Ideogram | 1.417 / 1.552 | 5.703 / 6.324 | .166 / .234 | 5.872 / 6.531 |

Initial source preparation took 131 and 85 ms respectively. The median
over five additional distinct sources was 100 and 62 ms. Native process
startup took 1.010 and .287 s. Each worker then decoded two warmups.
Rates varied during the run on a shared host. In particular Qwen took
about 7.4 s for the first solves and over 11 s toward the end. These
are sample timings, with no controlled thermal or cross-run speed claim.
The earlier 32-channel Students took 3.31 and 3.86 **ms** to return
latents on the same workload. Keep the iterative Teacher offline.

## Reproduction

Continue the Bash session from the [width experiment](latent_phase_channels.md#reproduction).
Keep the paired archive `source_set` from the [decoder run](latent_phase_decoder.md#reproduction)
separate from the source-only archive. Use MLX for inversion and a native
resident worker for delivery. Create a fresh output directory per run.

```bash
set -euo pipefail
n=$(mktemp -d)
b="$n/data"
mkdir "$b"
cp -R "$g/archive/z" "$g/archive/rows.json" "$b/"
for m in qwen ideogram; do
  weights=$IDEOGRAM
  if [[ $m == qwen ]]; then weights=$QWEN; fi
  "$fit" scripts/qwen_image21_phase_feature_teacher.py "$b" "$lab/tuned" \
    "$u/ch32/cache" "$m" "$weights" "$j/decode" > "$n/teacher-$m.log"
  test "$(wc -l < "$n/teacher-$m.log")" -eq 39
  for file in "$b/out/$m"/*_gated.f32; do
    cmp "$file" "$y/out/$m/${file##*/}"
    cmp "$file" "$out/out/$m/${file##*/}"
  done
done
shasum -a 256 "$b"/out/*/*.f32 "$b"/png/*/*.png "$n"/teacher-*.log > "$n/frozen.sha"
for m in qwen ideogram; do
  mkdir -p "$n/replay/$m"
  run_codec decode "$m" "$n/replay/$m" "$b/out/$m"/*_feature{8,32}.f32
  for file in "$n/replay/$m"/*.png; do cmp "$file" "$b/png/$m/${file##*/}"; done
done
shasum -a 256 -c "$n/frozen.sha"
cp "$d/rows.json" "$b/"
for dir in frames oracle masks; do ln -s "$d/$dir" "$b/$dir"; done
arms=(ch32 refined feature8 feature32)
for m in qwen ideogram; do
  cp "$d/refine-$m.log" "$b/"
  cp "$d/out/$m"/*_refined.f32 "$y/out/$m"/*_ch32.f32 "$b/out/$m/"
  cp "$d/png/$m"/*_{a,b,gated,refined}.png "$y/png/$m"/*_ch32.png "$b/png/$m/"
  for arm in ch32 feature8 feature32; do
    "$score" scripts/qwen_image21_phase_student_audit.py "$b" "$m" \
      --method "$arm" > "$n/$arm-audit-$m.json"
  done
  "$score" scripts/qwen_image21_phase_detail_audit.py "$b" "$m" \
    --methods "${arms[@]}" > "$n/details-$m.json"
  "$score" scripts/qwen_image21_phase_multi_audit.py "$b" "$m" \
    --methods b "${arms[@]}" --controls > "$n/regions-$m.json"
  for metric in score background; do
    "$score" "scripts/qwen_image21_phase_$metric.py" "$b" "$m" \
      --methods "${arms[@]}" > "$n/$metric-$m.json"
  done
  weights=$IDEOGRAM
  if [[ $m == qwen ]]; then weights=$QWEN; fi
  diag="$n/diagnostic/$m"
  "$fit" scripts/qwen_image21_phase_feature_probe.py "$b" "$source_set" \
    "$n/teacher-$m.log" "$u/ch32/cache" "$m" "$weights" "$diag" > "$n/probe-$m.json"
  mkdir "$diag/png"
  run_codec decode "$m" "$diag/png" "$diag"/*.f32
  for file in "$diag/png/"*_b.png; do cmp "$file" "$b/png/$m/${file##*/}"; done
done
shasum -a 256 -c "$n/frozen.sha"
```

For the feasibility check, call `qwen_image21_phase_score.score` for each
key in the probe JSON with the native `*_known.png` as the candidate
and the same B, oracle, masks, pose and offsets as the main sweep.
Compute timing percentiles independently over the non-bypass `p*` records.
