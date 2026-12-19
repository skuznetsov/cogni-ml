# Decoder feature width for subtoken pendant motion

## Question

Does the [folded Student](latent_phase_fold.md) lose marks or engraving
because it receives only 12 channels from the frozen VAE? Vary the width
of the source field while keeping the output grid, hidden widths, spatial
paths, parent, correction support, training labels and schedule fixed.
Require the same fitted stripe and color checks at the destination. More
hidden variance or lower validation loss alone cannot establish fidelity.

## Input and training

[Build](../scripts/qwen_image21_phase_channels.py) an orthonormal basis of
the final 192 × 192 decoder features immediately before the output
convolution. The first 12 coordinates reproduce the v7 projection. Keep
the remaining 15 right singular directions of the 3 × 3 RGB kernel before
adding principal axes of the covariance in its orthogonal complement.
Fit the latter and per-channel normalization on the 72 calibration
training sources only. The alpha kernel is excluded. Full width is an
invertible rotation of all channels before normalization, up to rounding.

The variance columns measure the fraction of the training covariance
trace. Cache sizes are for a single FP32 field and exclude latents,
support, weights and temporary buffers. Counts cover the folded Student.

| Width | Qwen variance | Ideogram variance | Qwen parameters | Ideogram parameters | Cache MiB, Qwen / Ideogram |
|---|---:|---:|---:|---:|---:|
| 12 | 28.75% | 24.84% | 1,282,400 | 790,656 | 1.69 / 1.69 |
| 32 | 87.75% | 81.83% | 2,105,440 | 999,296 | 4.50 / 4.50 |
| 64 | 99.04% | 97.86% | 3,422,304 | 1,333,120 | 9.00 / 9.00 |
| All (144 / 128) | 100% | 100% | 6,714,464 | 2,000,768 | 20.25 / 18.00 |

All 80 cached source fields per VAE have identical first 12 coordinates
to v7, including the eight validation sources. The wider caches also
share the same prefixes with each other. [Expand](../scripts/qwen_image21_phase_fold.py)
the direct and first hierarchical maps with zero weights **per spatial
phase**. This preserves shared initial weights and lets the new columns
learn. Gather shifted features on demand per minibatch. An independent
shift check covers negative offsets, edge replication and repeated indices.

Replay the original 12-channel Fold Features checkpoint. Train the three
wider Students for each VAE from the same seed (913), using 40 epochs
of AdamW with batch size 16 and 576/64 training/validation moves for Qwen
or 542/61 for Ideogram. Fine-tune each for four epochs with seed 719,
batch size two, the v7 Teacher bank (40/8) and identical RGB, quadrature,
latent and intermediate feature supervision. Keep the final checkpoints.
The comparison measures fixed-budget widening. The number of trainable
weights grows with the width and there is one training seed per arm.

## Evaluation

The [benchmark](../scripts/qwen_image21_phase_channels_bench.py) receives
only starting latents and displacement records. It runs all arms in
rotating order. Freeze both models' predictions before attaching reference
images, poses or masks. There is no target lookup, denoising or image
compositing in a move. Use the same 192 × 192 synthetic pendant on a flat
surface for 1–15 px along X and Y. Nine additional controls cover identity,
aligned, negative and alternate placements. The 30 offsets share one
source. The suite provides no estimate of generalization to other objects.

Report learned moves separately. The two Ideogram +8 px offsets bypass
the Student, leaving 28 learned moves for Ideogram and 30 for Qwen.
[Strict marks](../scripts/qwen_image21_phase_score.py) require all three
centers within 3 px, zero extras, IoU ≥ .55 per color, and both object and
mark RGB MAE ≤ .08. Engraving needs stripe MAE ≤ .08 and signed gain
in [.5, 1.5] together. MAEs on a 0–1 scale compare against B, the native
reconstruction of the destination. The signed gain and the separate
2 × 26 luminance carrier amplitude and phase refer to the raw pattern.
Phase becomes unreliable for faint stripes. B has zero MAE by definition.

| VAE / width | Hits | Blue | Extras | Strict marks | Strict stripe | Mark MAE | Stripe MAE | Gain | Amplitude | Phase error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen 12 | 64/90 | 6/30 | 12 | 0/30 | 0/30 | .11452 | .17907 | .006 | .073 | 57.4° |
| Qwen 32 | 75/90 | 16/30 | 8 | 0/30 | 0/30 | .11298 | .18221 | .006 | .050 | 56.1° |
| Qwen 64 | 57/90 | 3/30 | 19 | 0/30 | 0/30 | .12315 | .17862 | .018 | .056 | 50.4° |
| Qwen 144 | 53/90 | 3/30 | 13 | 0/30 | 0/30 | .13882 | .17428 | .014 | .047 | 49.9° |
| Qwen B | 90/90 | 30/30 | 0 | 30/30 | 30/30 | .00000 | .00000 | .894 | .898 | 5.2° |
| Ideogram 12 | 84/84 | 28/28 | 0 | 28/28 | 0/28 | .04576 | .10408 | .321 | .364 | 27.6° |
| Ideogram 32 | 84/84 | 28/28 | 0 | 28/28 | 1/28 | .04586 | .10753 | .285 | .351 | 30.9° |
| Ideogram 64 | 84/84 | 28/28 | 0 | 28/28 | 0/28 | .04707 | .10405 | .315 | .382 | 28.1° |
| Ideogram 128 | 84/84 | 28/28 | 0 | 28/28 | 1/28 | .04875 | .10750 | .311 | .365 | 24.1° |
| Ideogram B | 84/84 | 28/28 | 0 | 28/28 | 28/28 | .00000 | .00000 | .745 | .748 | 7.3° |

* Qwen's 32-channel model recovered 13 blue centers missed by the baseline
  and lost three. Blue IoU passes rose from 1 to 8. The other colors,
  spurious detections and RGB errors still matter. No width passed the
  combined mark check even once. Full width reduced stripe MAE in 22/30
  moves while reducing carrier amplitude and increasing mark and object
  error on every move.
* Ideogram passed strict marks on every move at every width. The only
  learned engraving pass was +12 on Y, shared by 32 and 128 channels.
  Their MAE/gain pairs were .07607/.540 and .07959/.540. The baseline
  measured .08889/.514. Including both +8 bypasses, the four widths
  passed both gates on 2, 3, 2 and 3 of 30 cases. At 64 channels,
  horizontal stripe MAE improved from .09941 to .09390 and vertical
  error worsened from .10874 to .11421. The aggregate difference
  (.10408 to .10405) hides this reversal.
* Direct destination reconstruction passed both checks 30/30 with both
  VAEs. The 78 baseline latents, native PNGs and per-case metrics matched
  v7. All 234 new native PNGs matched fresh worker decodes. All 3,120
  synchronized latent repetitions matched their deliveries byte for byte.
  Corrections preserved every latent bit outside the parent support.
  This leaves room for decoded background changes.

### Validation and paired checks

Pretrain is validation squared correction error normalized to v5.
Half and final are normalized feature losses after fine-tuning. The
remaining columns cover learned pendant moves. Background and vacated
MAE compare to raw targets in byte units. Paired results give counts
of lower / equal / higher MAE relative to 12 channels.

| VAE / width | Pretrain | Half tap | Final tap | Object MAE | Background | Vacated | Mark wins | Stripe wins |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen 12 | .3324 | .996 | .916 | .11459 | .384 | 5.19 | — | — |
| Qwen 32 | .3389 | 1.014 | .934 | .11690 | .399 | 5.47 | 17/0/13 | 11/0/19 |
| Qwen 64 | .3765 | 1.040 | .959 | .12213 | .401 | 5.09 | 9/0/21 | 17/0/13 |
| Qwen 144 | .4590 | 1.077 | 1.016 | .13065 | .438 | 4.88 | 0/0/30 | 22/0/8 |
| Ideogram 12 | .4403 | .930 | .886 | .04104 | .554 | 2.02 | — | — |
| Ideogram 32 | .4440 | .949 | .910 | .04247 | .525 | 2.09 | 12/0/16 | 11/0/17 |
| Ideogram 64 | .4509 | .941 | .890 | .04342 | .622 | 2.17 | 11/0/17 | 15/0/13 |
| Ideogram 128 | .5243 | .979 | .934 | .04603 | .585 | 2.02 | 9/0/19 | 12/0/16 |

### What survived before latent prediction?

As a separate diagnostic after freezing the benchmark, reverse the channel
normalization, multiply by the transposed basis and apply the frozen RGB
output convolution. For each offset, compare the moved stripe at its
destination to this readout at its original position. The 2 × 26 strip
was identical in all 240 comparisons. With 32 or more channels the maximum
absolute RGB error on the unshifted tile versus the complete MLX source
decode was below 1.2e-6. The first 27 basis vectors span all RGB kernel
taps. This check concerns one source readout, without alpha, changed
background or any learned inversion.

| Source or projected field | Qwen amplitude / phase error | Ideogram amplitude / phase error |
|---|---:|---:|
| Source VAE | .967 / 3.34° | .690 / 5.49° |
| 12 | .824 / 3.65° | .506 / 7.28° |
| 32, 64 or full | .967 / 3.34° | .690 / 5.49° |

For a sensitivity check, replay each wider checkpoint with all normalized
coordinates after the first 12 set to zero. Divide the L2 norm of the change
in predicted latents by the L2 norm of the original correction relative to
the frozen v5 proposal. Median ratios in ascending width order were
.911, .844, .799 for Qwen and 1.196, 1.156, 1.155 for Ideogram. Even
retaining 64 coordinates in the full checkpoint gave .618 and .781.
All intact replays were byte-exact. The intervention shows dependence on
the new coordinates. Zeroing correlated inputs can create unusual samples,
so these ratios do not estimate their contribution to accuracy.

A wider field can preserve the signal before prediction without improving
its transfer into the final latent. This comparison cannot separate
learned compression, support constraints, data volume and optimization.
Keep the 12-channel baseline for now. Use Qwen 32 as a blue-mark control.
A useful next test is to fit only the active destination latents to the
transported RGB-visible features through the frozen decoder. Compare the
same stripe and mark gates to a direct destination reconstruction before
trying to distill that fit. Keep Studio unchanged.

## Warm timing on Apple M2 Max

Milliseconds per 192 × 192 edit with a prepared source. Prepare is
separate and reports the median of the next five distinct sources after
the first preparation for each arm. Remaining columns show p50 / p95.
The synchronized move includes the parent, v5, folded correction and host
readback, ten repetitions per move. Each arm has a separate delivery per
move. Worker time includes decoding, pixel conversion and PNG writing.
Wall time starts before prediction and ends on the worker reply, including
transfers. Compute the percentiles independently over learned moves.

| VAE / width | Prepare | Synchronized move | Native worker | Wall through PNG |
|---|---:|---:|---:|---:|
| Qwen 12 | 100.2 | 3.110 / 3.494 | 239.1 / 265.1 | 251.7 / 278.7 |
| Qwen 32 | 99.3 | 3.310 / 3.753 | 236.6 / 253.4 | 249.9 / 267.6 |
| Qwen 64 | 99.7 | 3.806 / 4.212 | 236.2 / 250.7 | 249.6 / 264.4 |
| Qwen 144 | 101.5 | 5.072 / 5.519 | 237.4 / 248.5 | 250.7 / 262.2 |
| Ideogram 12 | 53.2 | 3.593 / 4.320 | 136.4 / 147.4 | 145.9 / 156.5 |
| Ideogram 32 | 53.4 | 3.860 / 4.476 | 135.3 / 150.1 | 144.5 / 159.3 |
| Ideogram 64 | 53.3 | 4.351 / 4.881 | 138.9 / 155.3 | 148.2 / 164.3 |
| Ideogram 128 | 53.2 | 5.242 / 5.991 | 137.5 / 158.1 | 146.8 / 167.7 |

Native worker startup was 1,006 ms for Qwen and 236 ms for Ideogram.
Every wider arm was slower than 12 channels on every paired median
latent time. Full width added 63% / 46% to median latent time for Qwen /
Ideogram. The worker dominates delivery. Small wall-time differences in
this single rotated run do not establish a change in end-to-end speed.

## Reproduction

Continue the [v7 procedure](latent_phase_fold.md#reproduction) in Bash.
Use the same MLX interpreter `fit`, SciPy interpreter `score`, weights,
native codec, worker and completed v7, v6 and v5 directories. Keep all
generated files outside git. The fresh data directory must initially
contain only the source-only archive.

```bash
set -euo pipefail
u=$(mktemp -d)
y="$u/data"
mkdir "$y"
cp -R "$g/archive/z" "$g/archive/rows.json" "$y/"
arms=(ch12 ch32 ch64 chfull)
for m in qwen ideogram; do
  weights=$IDEOGRAM
  bank="$j/bank/ideogram"
  if [[ $m == qwen ]]; then weights=$QWEN; bank="$g/bank"; fi
  "$fit" scripts/qwen_image21_phase_channels.py \
    "$v/cal" "$h/cache" "$u" "$m" "$weights"
  for arm in ch32 ch64 chfull; do
    run="$u/$arm"
    "$fit" scripts/qwen_image21_phase_local.py \
      "$v/cal" "$run/cache" "$lab/tuned" "$g" "$run/pre" "$m" fold
    "$fit" scripts/qwen_image21_phase_carry_fit.py "$v/cal" "$run/cache" \
      "$lab/tuned" "$g" "$run/pre" "$bank" "$run" "$m" "$weights" \
      fold_features --feature-root "$k/targets"
  done
done
shasum -a 256 "$u"/ch*/{pre/fold,fold_features}/*/* > "$u/weights.sha"
for m in qwen ideogram; do
  weights=$IDEOGRAM
  if [[ $m == qwen ]]; then weights=$QWEN; fi
  "$fit" scripts/qwen_image21_phase_channels_bench.py "$y" "$lab/tuned" \
    "$g" "$h" "$k" "$u" "$m" "$weights" "$j/decode" --repeat 10 \
    > "$u/bench-$m.json"
  for file in "$y/out/$m"/*_ch12.f32; do
    key=${file##*/}
    key=${key%_ch12.f32}
    cmp "$file" "$z/out/$m/${key}_fold_features.f32"
    cmp "$y/png/$m/${key}_ch12.png" "$z/png/$m/${key}_fold_features.png"
    cmp "$y/out/$m/${key}_gated.f32" "$z/out/$m/${key}_gated.f32"
  done
done
shasum -a 256 "$y"/out/*/*.f32 "$y"/png/*/*.png "$u"/bench-*.json > "$u/frozen.sha"
for m in qwen ideogram; do
  mkdir -p "$u/replay/$m"
  run_codec decode "$m" "$u/replay/$m" "$y/out/$m"/*_ch{32,64,full}.f32
  for file in "$u/replay/$m"/*.png; do cmp "$file" "$y/png/$m/${file##*/}"; done
done
cp "$d/rows.json" "$y/"
for dir in frames oracle masks; do ln -s "$d/$dir" "$y/$dir"; done
for m in qwen ideogram; do
  cp "$d/refine-$m.log" "$y/"
  cp "$d/out/$m"/*_refined.f32 "$y/out/$m/"
  cp "$d/png/$m"/*_{a,b,gated,refined}.png "$y/png/$m/"
  for arm in "${arms[@]}"; do
    "$score" scripts/qwen_image21_phase_student_audit.py "$y" "$m" \
      --method "$arm" > "$u/$arm-audit-$m.json"
  done
  "$score" scripts/qwen_image21_phase_detail_audit.py "$y" "$m" \
    --methods "${arms[@]}" > "$u/details-$m.json"
  "$score" scripts/qwen_image21_phase_multi_audit.py "$y" "$m" \
    --methods b "${arms[@]}" --controls > "$u/regions-$m.json"
  for metric in score background; do
    "$score" "scripts/qwen_image21_phase_$metric.py" "$y" "$m" \
      --methods "${arms[@]}" > "$u/$metric-$m.json"
  done
done
shasum -a 256 -c "$u/weights.sha" "$u/frozen.sha"
```
