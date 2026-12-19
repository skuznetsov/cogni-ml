# Spatial phase packing and decoder supervision for subtoken moves

On the [v6 pendant](latent_phase_carry.md), the new Ideogram Student
retains all three marks and brings the engraving closer to its target.
Neither VAE passes the engraving test on any learned move. Qwen loses
more blue diamonds with feature supervision. This is an offline MLX
experiment. Studio and the native VAE remain unchanged.

## Intervention and controls

* **Carry RGB** replays the original v6 checkpoint using its 12-channel
  projected decoder field and stride-two convolutions.
* **Fold RGB** [packs](../scripts/qwen_image21_phase_fold.py) the shifted
  field in (dy, dx, channel) order. One path repeats 2 × 2 Space-to-Depth,
  a linear map and SiLU with widths 12 → 48 → 80 → 128, plus 192 for Qwen.
  A direct skip packs a whole physical token (16 × 16 for Qwen, 8 × 8 for
  Ideogram) before projecting to 160 channels. The permutation is exactly
  reversible. Learned projections can discard information.
* The two paths join the v5 proposal and the two normalized offsets at
  width 192. A spatial residual block feeds a 256-channel coarse branch.
  Depth-to-Space returns to the fine grid, where the network adds the
  fine skip, refines and predicts a residual with a zero-initialized head.
  Qwen predicts 64 channels per site, Ideogram 32 before repacking.
  The new branches have 1,282,400 and 790,656 parameters respectively,
  up from 277,064 and 121,272. The comparison with v6 combines layout,
  receptive field, capacity and optimization effects.
* **Fold Features** uses the same architecture, initialization, labels,
  batch order and budget as Fold RGB. The single intervention is adding
  two [feature losses](../scripts/qwen_image21_phase_carry_fit.py), each
  weighted 0.30. They compare the frozen decoder's hidden states just
  before the last upsample (96 × 96) and before the output convolution
  (192 × 192). The widths are 288/144 for Qwen and 256/128 for Ideogram.
  Apply the robust value and spatial difference loss with region weights
  0.50/0.35/0.15 for interior, contour and background. Average the masks
  over 2 × 2 cells at half scale. Normalize each term by its gated parent
  error with a 1e-4 floor. Fold RGB records the same terms with zero
  contribution to its gradients.
* The input at inference is the source latent plus the displacement.
  The shared v6 cache, active cell detector, frozen v5 prediction, hard
  correction support and whole-stride bypass remain in place. One pass
  predicts the correction. The feature targets are training-only.
  No evaluation masks, mark locations, target latents, denoising or
  post-decode compositing enter the move.

## Training and checks

Pretrain each branch on the same 72 training and 8 validation identities
as v6. Exclude zero and aligned offsets, leaving 576/64 moves for Qwen
and 542/61 for Ideogram. Use AdamW for 40 epochs, batch 16, seed 913.
The final validation correction error relative to v5 fell from .4281
to .3324 for Qwen and .5164 to .4403 for Ideogram versus v6. Qwen's
first epoch reached 67.58 before dropping below 1 at epoch two.
All comparisons use the final checkpoint.

Fine-tune for four epochs with the same 40 training and 8 validation
Teacher examples, seed 719, batch two. Retain v6's RGB, per-channel
quadrature and latent terms. [Encode](../scripts/qwen_image21_phase_feature_targets.py)
the translated calibration labels with the native VAE and use the frozen
MLX decoder to obtain detached targets. Bind each label and latent by
SHA-256. All 11 poses per codec also present in the calibration archive
matched in pixels and native latent bytes. The 680 training, 77 validation
and 6 test source hashes were disjoint across splits for each VAE.
The two taps produced finite nonzero gradients to the input latent and
preserved the normal output bytes on one real calibration input per codec.

On eight validation examples, Fold RGB → Fold Features changed the
half/full normalized feature errors from 1.038/.956 to .996/.916 for
Qwen and 1.005/.953 to .930/.886 for Ideogram. The RGB phase term rose
from .705 to .747 and .786 to .810 respectively. A validation loss
alone cannot establish that an individual mark survives.

## Native evaluation

Use the same 192 × 192 synthetic pendant on a flat plane. The 30 moves
start from one source and translate 1–15 px along X or Y. Nine controls
exercise zero, aligned moves, negative directions and other placements.
These correlated views are a regression test on a known fixture. They
cannot establish performance on new objects or real jewelry.

The table excludes the two Ideogram +8 px bypasses. Hits count individual
centers within 3 px of the raw marks. RGB MAE is relative to the native
reconstruction of the true destination (B) on a 0–1 scale. Gain is the
signed contrast against the raw pattern. Amplitude and absolute phase
error use the fitted luminance carrier on the 2 × 26 stripe. Phase
becomes unreliable when the carrier is weak.

| VAE and method | Hits | Extras | Mark MAE | Stripe MAE | Gain | Amplitude | Phase error |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen Carry RGB | 71/90 | 18 | .12598 | .17874 | .003 | .057 | 71.3° |
| Qwen Fold RGB | 71/90 | 10 | .11093 | .18028 | .004 | .054 | 53.0° |
| Qwen Fold Features | 64/90 | 12 | .11452 | .17907 | .006 | .073 | 57.4° |
| Qwen B | 90/90 | 0 | 0 | 0 | .894 | .898 | 5.2° |
| Ideogram Carry RGB | 84/84 | 0 | .04589 | .11576 | .225 | .308 | 46.7° |
| Ideogram Fold RGB | 84/84 | 0 | .04839 | .10679 | .294 | .335 | 28.5° |
| Ideogram Fold Features | 84/84 | 0 | .04576 | .10408 | .321 | .364 | 27.6° |
| Ideogram B | 84/84 | 0 | 0 | 0 | .745 | .748 | 7.3° |

The [mark check](../scripts/qwen_image21_phase_score.py) requires three
hits, zero extras, IoU ≥ .55 per color and both object and mark MAE ≤ .08.
The engraving needs MAE ≤ .08 and signed gain in [.5, 1.5] together.
The direct reconstruction B passes both on 30/30 for each codec. B is
also the MAE reference, so its MAE is zero by construction.

* All Qwen arms fail both checks on 30/30. Feature supervision versus
  Fold RGB reduces blue center hits from 13 to 6 and blue IoU passes
  from 7 to 1. Red and green hits stay at 30 and 28. The average stripe
  MAE versus Carry RGB improves on X (.1810 → .1720) and worsens on Y
  (.1765 → .1861). In the latter direction the mean signed gain is
  negative (−.013).
* All Ideogram arms pass the mark check on 30/30. Only the two aligned
  bypasses pass the engraving check. Versus Fold RGB, feature supervision
  lowers mark MAE on 28/28 and stripe MAE on 22/28 learned moves. Versus
  v6 it lowers stripe MAE on 20/28 and object MAE on 28/28. Only +7 and
  +15 on X pass the stripe MAE cutoff, with gains .475 and .461. Five
  Y offsets pass the gain cutoff (+4, +5, +9, +12, +13), all with too
  much RGB error. Both axes still need improvement.
* Corrections preserve every latent bit outside the gated support.
  Decoded pixels can change there. Against the raw target, background
  and vacated-region MAEs in byte units change from .381/4.98 to
  .384/5.19 for Qwen and .595/2.24 to .554/2.02 for Ideogram between
  v6 and Fold Features.
* All 78 Carry RGB latents, PNGs and per-case scores reproduced v6.
  All 156 new native PNGs matched separate worker restarts. All 2,340
  synchronized latent predictions matched the corresponding deliveries.

## Warm timing on Apple M2 Max

Values are p50 / p95 in milliseconds over learned moves. The latent
column includes the frozen parent, v5, local residual and host readback,
with 10 repetitions per case in rotating order. The other two columns
use a separate delivery per case and method. The native worker includes
conversion and PNG writing. Wall time covers the move through the worker
reply, including transfers. Percentiles are computed independently.

| VAE and method | Synchronized move | Native worker | Wall through PNG |
|---|---:|---:|---:|
| Qwen Carry RGB | 2.015 / 3.594 | 215.0 / 224.0 | 226.3 / 235.2 |
| Qwen Fold RGB | 2.009 / 3.563 | 215.6 / 241.0 | 226.1 / 253.8 |
| Qwen Fold Features | 2.001 / 3.584 | 212.9 / 238.5 | 223.8 / 250.0 |
| Ideogram Carry RGB | 2.068 / 3.298 | 138.2 / 167.3 | 146.5 / 176.5 |
| Ideogram Fold RGB | 2.210 / 3.492 | 137.1 / 154.0 | 145.1 / 162.3 |
| Ideogram Fold Features | 2.202 / 3.504 | 136.7 / 208.6 | 145.2 / 234.1 |

Source preparation with loaded weights took 119.0 / 99.2 ms for Qwen
and 74.8 / 53.9 ms for Ideogram (first / median of next five).
Native startup was 995 / 233 ms respectively. The two Fold arms execute
the same inference code. Ideogram Fold Features was slower than v6 on
all 28 paired median latent times. The higher PNG p95 in both models
and small sample preclude a claim of faster delivery.

## Reproduction

Continue the [v6 procedure](latent_phase_carry.md#reproduction) in Bash
with its completed run `$h`, evaluation data `$d`, v5 run `$g`, v3
worker `$j/decode`, calibration `$v/cal` and parent `$lab/tuned`.
Set `CODEC` to the absolute path of the executable built from
[the native codec](../examples/qwen_image21_relight_codec.cr).
Use the same VAE weights, MLX Python (`fit`) and SciPy Python (`score`).
Keep generated data and checkpoints outside git.

```bash
set -euo pipefail
k=$(mktemp -d)
z="$k/data"
mkdir "$z"
cp -R "$g/archive/z" "$g/archive/rows.json" "$z/"
for m in qwen ideogram; do
  weights=$IDEOGRAM
  bank="$j/bank/ideogram"
  if [[ $m == qwen ]]; then weights=$QWEN; bank="$g/bank"; fi
  "$fit" scripts/qwen_image21_phase_feature_targets.py \
    "$v/cal" "$bank" "$k/targets" "$m" "$weights" "$CODEC"
  "$fit" scripts/qwen_image21_phase_local.py \
    "$v/cal" "$h/cache" "$lab/tuned" "$g" "$k/pre" "$m" fold
  for arm in fold_features fold_rgb; do
    "$fit" scripts/qwen_image21_phase_carry_fit.py "$v/cal" "$h/cache" \
      "$lab/tuned" "$g" "$k/pre" "$bank" "$k" "$m" "$weights" "$arm" \
      --feature-root "$k/targets"
  done
done
shasum -a 256 "$k"/fold_{rgb,features}/*/* > "$k/weights.sha"
for m in qwen ideogram; do
  weights=$IDEOGRAM
  if [[ $m == qwen ]]; then weights=$QWEN; fi
  "$fit" scripts/qwen_image21_phase_carry_bench.py "$z" "$lab/tuned" \
    "$g" "$h" "$m" "$weights" "$j/decode" --fold-run "$k" --repeat 10 \
    > "$k/bench-$m.json"
  for file in "$z/out/$m"/*_{gated,carry_rgb}.f32 "$z/png/$m"/*_carry_rgb.png; do
    cmp "$file" "$d/${file#"$z/"}"
  done
done
shasum -a 256 "$z"/out/*/*.f32 "$z"/png/*/*.png "$k"/bench-*.json > "$k/frozen.sha"
for m in qwen ideogram; do
  mkdir -p "$k/replay/$m"
  run_codec decode "$m" "$k/replay/$m" "$z/out/$m"/*_fold_{rgb,features}.f32
  for file in "$k/replay/$m"/*.png; do cmp "$file" "$z/png/$m/${file##*/}"; done
done
cp "$d/rows.json" "$z/"
for dir in frames oracle masks; do ln -s "$d/$dir" "$z/$dir"; done
arms=(carry_rgb fold_rgb fold_features)
for m in qwen ideogram; do
  cp "$d/refine-$m.log" "$z/"
  cp "$d/out/$m"/*_refined.f32 "$z/out/$m/"
  cp "$d/png/$m"/*_{a,b,gated,refined}.png "$z/png/$m/"
  for arm in "${arms[@]}"; do
    "$score" scripts/qwen_image21_phase_student_audit.py "$z" "$m" \
      --method "$arm" > "$k/$arm-audit-$m.json"
  done
  "$score" scripts/qwen_image21_phase_detail_audit.py "$z" "$m" \
    --methods "${arms[@]}" > "$k/details-$m.json"
  "$score" scripts/qwen_image21_phase_multi_audit.py "$z" "$m" \
    --methods b "${arms[@]}" --controls > "$k/regions-$m.json"
  for metric in score background; do
    "$score" "scripts/qwen_image21_phase_$metric.py" "$z" "$m" \
      --methods "${arms[@]}" > "$k/$metric-$m.json"
  done
done
shasum -a 256 -c "$k/weights.sha" "$k/frozen.sha"
```
