# Local decoder features for subtoken moves

This offline experiment extends the [frequency study](latent_phase_frequency.md).
It evaluates the same asymmetric pendant at 192 × 192 on a flat plane.
There is one source for the 30 positive moves, 1–15 px along each axis.
Nine controls cover zero, aligned moves, prior placements, other starting
phases and negative directions. These correlated views say little about
other jewelry or complex backgrounds. Studio and the native decoder are
unchanged.

## What the Student sees

1. Open the source once. The frozen MLX decoder optionally exposes the
   final hidden activation before its RGB or RGBA convolution. The existing
   contrast heuristic still uses the source decode to find active cells.
   The [cache](../scripts/qwen_image21_phase_carry.py) projects the activation
   onto the leading 12 right singular vectors of the 27 RGB filter taps,
   excluding alpha. The field occupies 1.6875 MiB in float32 per 192 px tile,
   in addition to the source latent and active coordinates. Training sources
   alone determine channel means and standard deviations.
2. Run the frozen axis predictor and multiscale v5 Student (guided for Qwen,
   spectral for Ideogram). Either keep the source field stationary or gather
   at (x−dx, y−dy) with nearest-edge extension. All sites are shifted on this
   isolated-object fixture. No target image, scoring mask, or mark position
   enters inference.
3. The [new network](../scripts/qwen_image21_phase_local.py) uses 4 × 4
   stride-two convolutions and SiLU. Qwen uses 12 → 24 → 48 → 80 → 112
   channels and Ideogram uses 12 → 24 → 48 → 80. Concatenate that result,
   the v5 proposal and (dx,dy)/16. Project to 128 channels, mix with a
   depthwise 3 × 3 convolution and a pointwise residual block, and predict
   64 or 32 channels on the respective native grids. The output projection
   starts at zero. These branches add 277,064 and 121,272 parameters.
4. [Apply the correction](../scripts/qwen_image21_phase_carry_bench.py)
   only to packed cells changed by the gated parent. Stride-aligned moves
   bypass both Students. The warm path includes the parent, the v5 network
   and one local forward pass. There is no iterative refinement, RGB
   compositing or test-time optimizer.

## Controls and training

A stationary branch with identical capacity and a luminance-only spectral
loss isolate two effects in a 2 × 2 comparison. The four new arms receive
the same training budget. The original v5 Student is a frozen baseline
with no additional training. Improvements against v5 can include the
effects of the extra network and data.

* Pretrain on shifted calibration encodings, minimizing masked squared
  error relative to the energy of the correction needed by v5. Use 40
  epochs, AdamW, seed 913, batch 16. Of 80 identities with nine poses each,
  identities 0–71 train and 72–79 validate. Skip whole strides and zero.
  This leaves 576/64 Qwen and 542/61 Ideogram train/validation moves.
* Each matched color pair starts at the same pretrained checkpoint.
  [Fine-tuning](../scripts/qwen_image21_phase_carry_fit.py) reuses the
  v5 Teacher banks, 40 training and 8 validation identities. Backpropagate
  through the frozen decoder for four epochs, batch two, seed 719. Keep
  the regional weights 0.50/0.35/0.15, magnitude 0.35, phase 0.45 and
  latent 0.15. The [RGB objective](../scripts/qwen_image21_phase_rgb.py)
  applies the same eight local quadrature pairs per channel and averages
  informative channels equally. Only the spectral terms differ within
  each pair. Their normalized loss values are not directly comparable.
* Save the final epoch, reload and repeat validation. Training, validation
  and the six unique test sources are disjoint by latent SHA-256 for both
  codecs. Freeze delivered predictions before attaching the evaluation
  assets. The pendant has been used in prior experiments and is a
  regression fixture, not a fresh generalization test.

## Results

The [existing gates](latent_phase_frequency.md#how-to-read-the-evidence)
require all three mark centers within 3 px, no extras, per-color IoU at
least 0.55, and both mark and object RGB MAE at most 0.08. The separate
engraving gate requires MAE at most 0.08 against the native destination
reconstruction B and signed contrast gain in [0.5, 1.5] versus the raw
stripe. Both must pass in the same frame. A post-hoc sinusoidal fit to
the 2 × 26 stripe at 1.65 rad/px estimates strength, absolute phase error
and complex distance against the raw carrier. A nearly missing signal
can have an arbitrary phase.

The table includes only moves which use a learned correction. Ideogram
bypasses both Students at +8 px on X and Y. Hits count individual matched
centers before the full mark gate. MAEs use [0,1] units against B.
Strength is a fraction of the original engraving amplitude.

| VAE and method | Hits | Extras | Mark MAE | Stripe MAE | Strength | Phase error |
|---|---:|---:|---:|---:|---:|---:|
| Qwen v5 guided | 70/90 | 25 | .12015 | .18361 | .083 | 72.8° |
| Qwen static luma | 72/90 | 32 | .12561 | .18311 | .059 | 67.3° |
| Qwen static RGB | 64/90 | 28 | .13189 | .17900 | .065 | 67.2° |
| Qwen carry luma | 75/90 | 20 | .12161 | .18071 | .058 | 67.5° |
| Qwen carry RGB | 71/90 | 18 | .12598 | .17874 | .057 | 71.3° |
| Ideogram v5 spectral | 84/84 | 0 | .05335 | .13065 | .298 | 64.7° |
| Ideogram static luma | 84/84 | 0 | .04736 | .12305 | .333 | 55.2° |
| Ideogram static RGB | 84/84 | 0 | .04794 | .12315 | .313 | 56.0° |
| Ideogram carry luma | 84/84 | 0 | .04657 | .11808 | .331 | 51.9° |
| Ideogram carry RGB | 84/84 | 0 | .04589 | .11576 | .308 | 46.7° |

* The destination encode/decode control B passes both gates on all 30
  moves for each VAE. All five Ideogram arms pass the mark gate on 30/30
  and the engraving gate only on the two bypasses. Qwen passes neither
  gate on any move. The centered shapes can still have badly distorted
  outlines, colors and false positives.
* For Ideogram, transported RGB lowers stripe MAE on 28/28 moves versus
  v5, 22/28 versus stationary RGB and 15/28 versus transported luma.
  The last comparison gives limited evidence for RGB supervision alone.
  For Qwen the corresponding counts are 19/30, 15/30 and 19/30. The
  reduced error versus v5 coincides with a weaker Qwen stripe.
* The correction preserves every latent bit outside the parent support.
  Decoded pixels can still change there. Against the raw target, mean
  background error in byte units fell from .394 to .381 for Qwen and
  .613 to .595 for Ideogram between v5 and carry RGB. Mean vacated-area
  errors went from 5.51 to 4.98 and 2.25 to 2.24 respectively.
* The 78 v5 replays matched saved latents and PNGs byte for byte.
  All 312 new deliveries matched separate cold native PNG decodes.
  All 3,900 synchronized latent repetitions matched their deliveries.

### Depth follow-up

After inspecting the primary results, we inserted two 128-channel residual
blocks before the output projection of carry RGB. Each computes
`x + linear(silu(x + depthwise3x3(x)))`. Zero weights and bias in each
new linear map made both blocks exact identities at initialization. We
checked the shared initial weights, training splits, schedule, projection
and Teacher against the original run. The two new branches have 312,648
and 156,856 parameters. Their relative validation errors at the end of
pretraining fell from .4281 to .3952 for Qwen and .5164 to .5027 for
Ideogram. We repeated the same four epochs through each frozen decoder.

| Additional blocks | Hits | Extras | Mark MAE | Stripe MAE | Strength | Phase error |
|---|---:|---:|---:|---:|---:|---:|
| Qwen +2 | 65/90 | 20 | .12654 | .17685 | .067 | 70.7° |
| Ideogram +2 | 84/84 | 0 | .04693 | .11961 | .331 | 48.9° |

The deeper networks improved stripe MAE on 20/30 and 11/28 moves.
Neither gained a single strict pass. A second paired run reproduced all
78 original RGB latent and PNG controls. All 78 deeper PNGs matched cold
native decodes and all 1,560 latent repetitions matched delivery. Keep
both variants experimental.

A separate diagnostic read the stripe using the source decoder's output
convolution. After normalization, transport, denormalization and projection
back through the transposed basis, the stripe differed from the unshifted
projected readout by less than 2e-6 per channel on every move. Qwen retained
82.4% of raw amplitude at this point (96.7% before projection), Ideogram
50.6% (69.0% before projection). Phase errors were 3.6° and 7.3°.
This diagnostic uses evaluation coordinates only to score the readout.
The much weaker final stripe motivates testing phase-preserving spatial
rearrangement before latent prediction. The probe does not isolate a
particular layer or show that the latent correction is invertible.

## Time on Apple M2 Max

Median / p95 in ms on non-aligned moves. The same worker rotates five
methods. Latent times synchronize the prediction to host memory ten
times per move. Delivery is a separate single run per method and move
including prediction, transfer, native decode and PNG output. The
worker interval includes decode, pixel conversion and writing the PNG. Different sample
sets and percentiles cannot be added.

| VAE and method | Ready latents | Native worker | Through PNG |
|---|---:|---:|---:|
| Qwen v5 guided | 1.58 / 2.14 | 235.3 / 321.7 | 247.7 / 335.0 |
| Qwen static luma | 3.15 / 3.82 | 232.6 / 574.4 | 245.7 / 590.3 |
| Qwen static RGB | 3.16 / 3.88 | 231.5 / 550.7 | 244.5 / 567.8 |
| Qwen carry luma | 3.26 / 3.82 | 234.1 / 568.4 | 246.8 / 586.1 |
| Qwen carry RGB | 3.27 / 4.04 | 235.5 / 489.0 | 247.7 / 504.6 |
| Ideogram v5 spectral | 1.93 / 4.07 | 139.6 / 156.7 | 147.7 / 164.9 |
| Ideogram static luma | 3.25 / 5.73 | 139.2 / 160.6 | 147.8 / 169.4 |
| Ideogram static RGB | 3.23 / 6.02 | 139.2 / 163.5 | 147.9 / 171.9 |
| Ideogram carry luma | 3.34 / 5.91 | 141.3 / 153.3 | 148.8 / 162.3 |
| Ideogram carry RGB | 3.35 / 6.94 | 139.2 / 163.3 | 148.6 / 172.5 |

Source preparation is shared and excluded above. With the MLX weights
loaded, first source / median of the next five took 124.5 / 99.0 ms
for Qwen and 77.9 / 54.1 ms for Ideogram. Native worker startup took
962 and 259 ms respectively. Qwen had clusters of slow decodes across
multiple methods. Treat this single warm run as a latency observation,
not evidence of an end-to-end speedup.

In the separate two-arm depth run, median synchronized latency rose from
3.19 to 3.37 ms for Qwen and 3.60 to 3.80 ms for Ideogram. Median delivery
through PNG was 227.7 vs 229.5 ms and 143.2 vs 142.4 ms respectively.
Only compare arms within the same run.

## Reproduction

Continue [the v5 run](latent_phase_frequency.md#reproduction) with its
source-only archive, checkpoints, workers and two Python environments.
Use Bash and a new working directory for outputs. The first stage needs
only the calibration bank and the previous predictors.

```bash
set -euo pipefail
h=$(mktemp -d)
d="$h/data"
mkdir "$d"
cp -R "$g/archive/z" "$d/"
cp "$g/archive/rows.json" "$d/"
arms=(static_luma static_rgb carry_luma carry_rgb)
for m in qwen ideogram; do
  weights=$IDEOGRAM
  bank="$j/bank/ideogram"
  if [[ $m == qwen ]]; then weights=$QWEN; bank="$g/bank"; fi
  "$fit" scripts/qwen_image21_phase_carry.py "$v/cal" "$h/cache" "$m" "$weights"
  for branch in carry static; do
    "$fit" scripts/qwen_image21_phase_local.py "$v/cal" "$h/cache" "$lab/tuned" \
      "$g" "$h/pre" "$m" "$branch"
  done
  for arm in carry_rgb carry_luma static_rgb static_luma; do
    "$fit" scripts/qwen_image21_phase_carry_fit.py "$v/cal" "$h/cache" \
      "$lab/tuned" "$g" "$h/pre" "$bank" "$h" "$m" "$weights" "$arm"
  done
done
shasum -a 256 "$h"/{static,carry}_{luma,rgb}/*/* > "$h/weights.sha"
for m in qwen ideogram; do
  weights=$IDEOGRAM
  old=spectral
  if [[ $m == qwen ]]; then weights=$QWEN; old=guided; fi
  "$fit" scripts/qwen_image21_phase_carry_bench.py "$d" "$lab/tuned" "$g" \
    "$h" "$m" "$weights" "$j/decode" --repeat 10 > "$h/bench-$m.json"
  for file in "$d/out/$m"/*_{gated,"$old"}.f32 "$d/png/$m"/*_"$old".png; do
    cmp "$file" "$r/${file#"$d/"}"
  done
done
shasum -a 256 "$d"/out/*/*.f32 "$d"/png/*/*.png "$h"/bench-*.json > "$h/frozen.sha"
for m in qwen ideogram; do
  mkdir -p "$h/replay/$m"
  run_codec decode "$m" "$h/replay/$m" "$d/out/$m"/*_{carry,static}_{luma,rgb}.f32
  for file in "$h/replay/$m"/*.png; do cmp "$file" "$d/png/$m/${file##*/}"; done
done
cp "$r/rows.json" "$d/"
for dir in frames masks oracle; do ln -s "$r/$dir" "$d/$dir"; done
for m in qwen ideogram; do
  old=spectral
  if [[ $m == qwen ]]; then old=guided; fi
  cp "$r/refine-$m.log" "$d/"
  cp "$r/out/$m"/*_refined.f32 "$d/out/$m/"
  cp "$r/png/$m"/*_{a,b,gated,refined,regional}.png "$d/png/$m/"
  for arm in "${arms[@]}"; do
    "$score" scripts/qwen_image21_phase_student_audit.py "$d" "$m" \
      --method "$arm" > "$h/$arm-audit-$m.json"
  done
  methods=(regional "$old" refined "${arms[@]}")
  "$score" scripts/qwen_image21_phase_detail_audit.py "$d" "$m" \
    --methods "${methods[@]}" > "$h/details-$m.json"
  "$score" scripts/qwen_image21_phase_multi_audit.py "$d" "$m" \
    --methods b "${methods[@]}" --controls > "$h/regions-$m.json"
  for metric in score background; do
    "$score" "scripts/qwen_image21_phase_$metric.py" "$d" "$m" \
      --methods "${methods[@]}" > "$h/$metric-$m.json"
  done
done
shasum -a 256 -c "$h/weights.sha" "$h/frozen.sha"
```

### Repeating the exploratory depth check

Use the same imports and inputs as the main fit. The following helper
runs in a separate Python process with `scripts` on `PYTHONPATH`. Pass
Path objects for the calibration directory, tuned parent, v5 output,
current run, Teacher bank and decoder weights. The local substitution
keeps the four-arm experiment and its checkpoints unchanged.

```python
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import qwen_image21_phase_local as local
from qwen_image21_phase_carry_fit import fit


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.context = nn.Conv2d(128, 128, 3, padding=1, groups=128)
        self.mix = nn.Linear(128, 128)
        self.mix.weight = mx.zeros_like(self.mix.weight)
        self.mix.bias = mx.zeros_like(self.mix.bias)

    def __call__(self, x):
        return x + self.mix(nn.silu(x + self.context(x)))


class Deeper(local.LocalStudent):
    def __init__(self, codec):
        super().__init__(codec)
        self.out = nn.Sequential(Block(), Block(), self.out)


def depth_check(cal, parent, previous, h, bank, weights, codec, train=True):
    cache = h / "cache"
    with patch.object(local, "LocalStudent", Deeper):
        if train:
            local.pretrain(cal, cache, parent, previous, h / "deep", codec, "carry")
            fit(cal, cache, parent, previous, h / "deep", bank, h / "extra",
                codec, weights, "carry_rgb")
        return local.load(h / "extra", codec, cache, previous, "carry_rgb")
```

In a fresh source-only benchmark directory, use the same `run_arms`
call, source preparation and correction as the primary benchmark. Supply
`carry_rgb` and `deep_rgb` as the two delivery names. Each tuple uses
`(oldnet, stats, "carry_rgb", net)` with its matching network so both
inputs receive the same shift. Give the deeper metadata the delivery
name `deep_rgb`. Compare ordinary RGB latents and PNGs against the primary
run before attaching scoring assets. Repeat the support audit for
`deep_rgb` and the two-arm score, region and detail audits.
