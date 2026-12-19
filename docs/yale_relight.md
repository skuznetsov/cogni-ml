# Real-light transfer in frozen VAE latents

This offline experiment fits one small MLX network per codec. It leaves Studio
and the VAE weights unchanged. Only training, inference and diagnostic scoring
use Python. The image codecs run through the native Crystal and Metal path.
There is no denoising, pixel compositing or adjustment of decoded light.

## Data and split

Use an authorized local copy of [Cropped Extended Yale Face Database B in PNG](https://www.kaggle.com/datasets/tbourton/extyalebcroppedpng).
The archive used for this run had SHA-256
`ff64acc0b704582ea936d6629e3df06045b87e10fcfc487dafa7d21b6948fa32`.
Follow the original research and attribution terms. Keep images, generated
derivatives, parameters and caches outside the repository. See Georghiades,
Belhumeur and Kriegman (2001) and Lee, Ho and Kriegman (2005).

Select 30 common frontal lighting conditions per identity. Replicate the 168
grayscale columns into RGB, extending each edge by 12 columns to make 192
square without rescaling. The 38 identities have disjoint roles.

| Partition | IDs | Images | Role |
| --- | --- | ---: | --- |
| Train | 01–29 except 14 | 840 | normalization, fitting, mean control |
| Validation | 30–33 | 120 | checkpoint selection by relative latent RMSE |
| Test | 34–39 | 180 | six bilateral transfers per person |

Each test pair changes only the sign of the labeled azimuth. Use ±25° and
±50° at elevation 0°, and ±35° at elevation 15°. These are filename labels.
The six test identities are unseen, while the light directions are familiar.
The 36 transfers have correlated targets and sources. No significance or
generalization to unseen directions is implied.

## Reproduction

Run from this checkout on Apple Silicon with a built Metal bridge, Crystal,
MLX and NumPy. Set ROOT to a fresh absolute output directory, YALE to the
extracted CroppedYalePNG directory, QWEN to the model's components directory
and IDEOGRAM to the directory containing vae/diffusion_pytorch_model.safetensors.
Set EVAL_PY to a Python executable with NumPy, Pillow and SciPy. The optional
SWEATER variable points at the original 512px square person.png fixture.

```bash
set -eu
mkdir -p "$ROOT"
crystal build examples/qwen_image21_prepare_yale.cr -o "$ROOT/prepare"
crystal build examples/qwen_image21_relight_codec.cr -o "$ROOT/codec" \
  --link-flags="-fuse-ld=/usr/bin/ld $PWD/build/bridge.o -framework Metal -framework Foundation -lc++"
"$ROOT/prepare" "$YALE" "$ROOT"
export COGNI_IMAGE_VAE_CONV_CONTIGUOUS=1 COGNI_IMAGE_VAE_IMPLICIT_MMA=1
export COGNI_IMAGE_VAE_IMPLICIT_MMA_WIDE=1
for m in qwen ideogram; do
  if [ "$m" = qwen ]; then weights="$QWEN"; else weights="$IDEOGRAM"; fi
  out="$ROOT/runs/$m"
  "$ROOT/codec" encode "$m" "$weights" 192 "$ROOT/z/$m" "$ROOT"/input/frames/*.png
  python3 scripts/qwen_image21_yale_relight.py "$ROOT" "$m"
  if [ -n "${SWEATER:-}" ]; then
    "$ROOT/codec" encode "$m" "$weights" 512 "$ROOT/control/$m" "$SWEATER"
    python3 scripts/qwen_image21_apply_yale_relight.py "$ROOT" "$m" \
      --sweater "$ROOT/control/$m/person.f32"
    "$ROOT/codec" decode "$m" "$weights" 512 "$out/girl" "$out"/girl-z/*.f32
  else
    python3 scripts/qwen_image21_apply_yale_relight.py "$ROOT" "$m"
  fi
  "$ROOT/codec" decode "$m" "$weights" 192 "$out/test" "$out"/test-z/*.f32
  for prefix in '' mean-; do
    "$EVAL_PY" scripts/qwen_image21_evaluate_yale_relight.py \
      "$out/${prefix}manifest.json" "$out/${prefix}scores.json"
  done
  "$EVAL_PY" scripts/qwen_image21_score_yale_shape.py "$out/manifest.json" > "$out/shape-scores.json"
done
```

Qwen produces 12×12×64 float32 values and Ideogram produces 12×12×128.
Ideogram uses the posterior mean in decoder packing. The existing 512px
reference encoder keeps its own 4×4 packing and input constraints. Inputs
are assumed opaque. Output images retain decoder alpha where present.
The evaluators read stored RGB without alpha compositing.

## Model and controls

A convolutional trunk estimates source angles and local features from the
latent grid and fixed coordinates. A shared response network predicts the
difference between requested and inferred light. The head uses a robust
latent loss with extra weight on fixed nose and eye regions and an auxiliary
source-angle loss. The two fits use seed 8461, batch 24 and 1,800 AdamW
steps. One third of a batch uses the six evaluation direction pairs on
training identities. A request at the estimated source must give zero delta.

For each codec compare to the decoded unchanged source, an average training
delta supplied with both true angles, and the decoded real target. Measure
against the actual target photo. The model receives only the source latent
and requested direction. Normalization and template statistics use train
identities only. Application checks the split, direction table, parameter
hashes and duplicate latents. Rerun the experiment when the split, codec,
preprocessing, model or evaluation definitions change.

## Observed result on M2 Max

| Metric | Qwen Image 2.1 | Ideogram 4.6 Dev |
| --- | ---: | ---: |
| Selected step | 1500 | 1100 |
| Relative latent RMSE, unchanged = 1 | 0.547 | 0.796 |
| Relative latent RMSE, mean control | 0.598 | 0.830 |
| Nose shape MAE, unchanged / mean / network | .1048 / .0711 / .0560 | .1053 / .0698 / .0553 |
| Nose shape MAE, decoded target | .0056 | .0048 |
| Nose edge MAE, mean / network | .0201 / .0193 | .0189 / .0177 |
| Strongest eye peak hits, mean / network / decoded target | 13 / 17 / 47 | 15 / 19 / 45 |

Nose shape MAE removes the best affine intensity plane in a fixed nose crop.
It still includes skin texture and alignment errors. Both networks beat
unchanged in 36/36 cases and the mean control in 29/36, averaging better
than the mean control on five out of six identities. Subject 34 is the
exception for both. A lower error can coexist with a visible old shadow.

The eye proxy has 47 eligible windows from 72. It excludes real targets
without a distinct dominant peak. The stricter post-hoc check allows only
the single strongest predicted peak within three pixels of the target.
Skin highlights and artifacts can trigger it. Physical catchlights and
perceived realism remain unproven.

The optional color probe uses a known face location, tokens [11:21,11:21]
in a 32×32 grid. The head sees a 12×12 resampling, and only its predicted
delta is resized back and tapered at the border. This single portrait has
no measured new-light target. Both networks retained the original nose
shadow at the requested opposite light. Neither is suitable as a default
color relighter. Review the actual decoded controls alongside the scores.

## Frozen-decoder feedback

Use the same trained parents and real target frames. We keep the latent
objective and backpropagate a second error through the actual frozen decoder
to the latent prediction. Only the small lighting head enters the optimizer.
Both training decoders use FP32 MLX operations and the local VAE checkpoints.
The inference path is unchanged. Final images and scores use the native
Crystal and Metal decoders. No output image is corrected in RGB.

The additional term compares unclipped RGB to the real grayscale target
with a smooth absolute cost. It also compares local nose contrast and slopes
at one and five pixels, eye luminance and highlight-weighted high-frequency
responses. Qwen includes an opacity penalty. This is paired reconstruction
of the same person under known target light. There is no separate face
recognition model. All region coordinates are fixed for the Yale framing.

The experiment uses two matched continuations of each parent. Each has
420 AdamW updates, two transfers per batch and a cosine learning rate from
5e-5 to 8e-6. Seed 4081 controls pair order, source sampling and noise.
All 840 training photographs serve once each as targets. For the six paired
directions the source is the opposite side, otherwise another direction is
sampled from the same person's photos. The control omits decoder feedback.
The two arms use the same last step without selecting on evaluation results.
These are repeat evaluations on the same six test identities as before.

### Running both arms

First reproduce the preceding experiment. Use a new absolute directory FT
outside the parent run. The fine-tuning script uses OpenCV to read lossless
PNG files, in addition to the previous MLX requirements. For each codec
prepare an unedited native reconstruction of the same frontal training
frame for the preflight check. The input latent gradient must be finite,
move the true training objective downhill and agree with a centered finite
difference. A detached decoder or a mismatched reference must fail.

```bash
set -eu
for dest in "$FT" "$FT/control-arm"; do
  mkdir -p "$dest"
  ln -s "$ROOT/input" "$dest/input"
  ln -s "$ROOT/z" "$dest/z"
done
for m in qwen ideogram; do
  if [ "$m" = qwen ]; then weights="$QWEN"; else weights="$IDEOGRAM"; fi
  "$ROOT/codec" decode "$m" "$weights" 192 "$ROOT/control/$m" \
    "$ROOT/z/$m/yaleB01_P00Ap000Ep00.f32"
  python3 scripts/qwen_image21_finetune_yale.py "$ROOT" "$FT/control-arm" "$m"
  python3 scripts/qwen_image21_finetune_yale.py "$ROOT" "$FT" "$m" --weights "$weights"
  for dest in "$FT/control-arm" "$FT"; do
    out="$dest/runs/$m"
    python3 scripts/qwen_image21_apply_yale_relight.py "$dest" "$m" \
      --sweater "$ROOT/control/$m/person.f32"
    "$ROOT/codec" decode "$m" "$weights" 512 "$out/girl" "$out"/girl-z/*.f32
    "$ROOT/codec" decode "$m" "$weights" 192 "$out/test" "$out"/test-z/*.f32
    "$EVAL_PY" scripts/qwen_image21_evaluate_yale_relight.py "$out/manifest.json" "$out/scores.json"
    "$EVAL_PY" scripts/qwen_image21_score_yale_shape.py "$out/manifest.json" > "$out/shape-scores.json"
  done
done
python3 spec/qwen_image21_finetune_yale_spec.py
```

For a Yale-only run omit the sweater argument and the 512px decode. Check
that parent hashes and schedule digests match between arms, and that the
two output head hashes differ. In the measured run we reused unchanged
native control PNGs after checking the corresponding latent files byte for
byte. We decoded all new predictions. Check the validation result and
gradient probe in each selection.json, the frozen predictions in test.json
and the per-pair diagnostics in shape-scores.json. Repeat the decoder and
gradient checks after changes to weights, packing, precision or backend.

### Results of one matched pass on M2 Max

The columns show the parent, another 420 latent-only updates, then 420
updates including decoder feedback. Errors use real target photographs.

| Metric | Qwen Image 2.1 | Ideogram 4.6 Dev |
| --- | ---: | ---: |
| Relative latent RMSE | .5468 / .5483 / .5528 | .7960 / .7950 / .7994 |
| Face MAE | .06734 / .06819 / .06673 | .06830 / .07029 / .06592 |
| Nose shape MAE | .05600 / .05692 / .05130 | .05530 / .05605 / .05125 |
| Nose edge MAE | .01934 / .01956 / .01724 | .01771 / .01800 / .01584 |
| Strongest peak hits out of 47 | 17 / 14 / 18 | 19 / 18 / 20 |
| Any peak hits out of 47 | 25 / 24 / 24 | 24 / 25 / 23 |

Nose shape error fell relative to the parent on 35/36 and 30/36 transfers,
respectively, and on average for all six people for each codec. Edge MAE
fell in all 36 transfers for both codecs. A post-hoc smoothing control
exposed a weakness of edge MAE. For each codec we blurred parent luminance
with one Gaussian radius chosen to match the mean absolute nose gradient
of the new predictions across the set. The target was excluded from radius
selection. Apply the filter before cropping and plane removal, then use
the same horizontal and vertical first differences as the edge metric.
At sigma .792 and .840 px, the smoothed parents scored .01680 and .01562
on edge MAE, beating the new heads. Shape error remained lower for the
new heads by 5.5% and 4.8%. This comparison is for evaluation only.

The actual target latents reproduced 47 and 45 of 47 strongest eye peaks.
Predicted latents gained only one hit per codec relative to the parent.
The sweater portrait retained its original nose shadow with both heads.
These results support a modest shape improvement on aligned grayscale
faces. They do not establish natural shadow placement or realistic eye
reflections on other portraits. Keep both checkpoints experimental.

## Network capacity and spatial supervision

The target reconstruction already carries the requested light. In the 36
test pairs, encoding and decoding the real target gave face luminance MAE
of 1.54 and 1.29 on a 0–255 scale for Qwen and Ideogram, respectively.
Only 24.3% and 26.6% of the grayscale values in the unpadded face crop were
identical. This reference isolates codec loss. It cannot supply the target
latents from a source under different lighting.

Two comparisons address different questions.

* **Capacity.** Change 64 hidden channels and two stacks of three residual
  convolutions to 128 channels and two stacks of five. This changes both
  width and depth. Qwen grows from 230,466 to 1,493,634 parameters and
  Ideogram from 238,658 to 1,510,018. The original starting learning rate
  of 0.001 was unstable for the larger networks. Run both architectures
  at 0.0002 with the same data, NumPy pair schedule, seed 8461, batch 24,
  1,800 updates and validation selection rule. Initialization and MLX
  noise streams need not agree across shapes. For the values below both
  sets of predictions used the same frozen FP32 MLX decoder per codec,
  with batches of two Yale frames, rounding clipped RGB to 8 bits.
* **Spatial supervision.** Start at the original selected 64-channel
  checkpoint for both continuations. Compare the earlier decoder objective
  with the same objective plus row-wise cumulative darkness differences,
  eye peak marginal distributions, contrast and peak strength. The
  cumulative costs penalize displacement even without overlap. Marginals
  can miss joint errors. No alignment or detection is learned. The
  128-channel spatial experiment starts at its own 0.0002 checkpoint.
  Comparing those two final sizes also changes the pretraining schedule.
  All post-feedback predictions use the native decoder for reporting.

### Reproduce the comparisons

Use the original ROOT and FT above and an empty absolute directory EXTRA.
The architecture defaults to base for existing checkpoints. Keep each
training run in its own directory. Apply and decode each run as above.
Using native decodes throughout may slightly change the capacity metrics.

```bash
set -eu
for d in small big spatial big-ft; do
  mkdir -p "$EXTRA/$d"
  for data in input z control; do
    ln -s "$ROOT/$data" "$EXTRA/$d/$data"
  done
done
for m in qwen ideogram; do
  if [ "$m" = qwen ]; then weights="$QWEN"; else weights="$IDEOGRAM"; fi
  python3 scripts/qwen_image21_yale_relight.py "$EXTRA/small" "$m" --learning-rate 0.0002
  python3 scripts/qwen_image21_yale_relight.py "$EXTRA/big" "$m" --architecture wide --learning-rate 0.0002
  python3 scripts/qwen_image21_finetune_yale.py "$ROOT" "$EXTRA/spatial" "$m" --weights "$weights" --spatial
  python3 scripts/qwen_image21_finetune_yale.py "$EXTRA/big" "$EXTRA/big-ft" "$m" --weights "$weights" --spatial
  for d in small big spatial big-ft; do
    out="$EXTRA/$d/runs/$m"
    python3 scripts/qwen_image21_apply_yale_relight.py "$EXTRA/$d" "$m" --sweater "$ROOT/control/$m/person.f32"
    "$ROOT/codec" decode "$m" "$weights" 512 "$out/girl" "$out"/girl-z/*.f32
    "$ROOT/codec" decode "$m" "$weights" 192 "$out/test" "$out"/test-z/*.f32
    "$EVAL_PY" scripts/qwen_image21_evaluate_yale_relight.py "$out/manifest.json" "$out/scores.json"
    "$EVAL_PY" scripts/qwen_image21_score_yale_shape.py "$out/manifest.json" > "$out/shape-scores.json"
    "$EVAL_PY" scripts/qwen_image21_yale_shadow_motion.py "$out/manifest.json" > "$out/shadow.json"
  done
  "$EVAL_PY" scripts/qwen_image21_yale_shadow_motion.py "$FT/runs/$m/manifest.json" > "$FT/runs/$m/shadow.json"
done
python3 spec/qwen_image21_yale_relight_spec.py
python3 spec/qwen_image21_finetune_yale_spec.py
"$EVAL_PY" spec/qwen_image21_yale_shadow_motion_spec.py
```

The new diagnostic compares the horizontal centroid of below-row-mean
luminance in a fixed 40×34 nose region after Gaussian smoothing. All 36
pairs qualified for both models. A low-contrast prediction incurs a
40-pixel penalty. Report profile error and contrast as well. The optional
projections onto decreases and increases in darkness can distinguish
erasing from casting a shadow. Even a correct centroid and projections
near one can coexist with a visible outline. Inspect actual images.

### Results on the six previously held-out identities

Each cell gives the small and large networks before decoder feedback.

| Metric | Qwen Image 2.1 | Ideogram 4.6 Dev |
| --- | ---: | ---: |
| Training relative latent RMSE | .5302 / .4353 | .7688 / .6742 |
| Test relative latent RMSE | .5570 / .5413 | .8018 / .7831 |
| Face luminance MAE | .06788 / .06346 | .06580 / .06125 |
| Nose shape MAE | .05970 / .05237 | .05421 / .05194 |
| Nose centroid error in pixels | 1.376 / 1.119 | .639 / .825 |
| Strongest peak hits out of 47 | 11 / 18 | 19 / 23 |

The larger model improved average placement on four of six people for
Qwen and two of six for Ideogram. The large training gain overstates
the test gain. These single-seed runs do not isolate width from depth.

Each cell below gives the previous decoder loss on the original model,
the added spatial loss on that same parent, and the spatial loss on the
larger model. The parent weights, VAE weights and pair schedules were
checked against the saved hashes. Applying the four new heads per codec
again with access to only test latents reproduced all 888 latent files,
including controls, byte for byte.

| Metric | Qwen Image 2.1 | Ideogram 4.6 Dev |
| --- | ---: | ---: |
| Face luminance MAE | .06673 / .06827 / .06479 | .06592 / .06784 / .06278 |
| Nose shape MAE | .05130 / .05143 / .05094 | .05125 / .05311 / .04811 |
| Nose centroid error in pixels | 1.050 / .966 / 1.029 | .679 / .608 / .632 |
| Strongest peak hits out of 47 | 18 / 11 / 9 | 20 / 19 / 16 |
| Unmatched peaks | 128 / 237 / 233 | 87 / 214 / 197 |

The spatial term improved average centroid placement on five and six of
six identities respectively. Unmatched peaks increased despite the gain
in placement. The larger combined model gave a smaller face error but
fewer strongest-peak hits than the previous decoder objective. On the
sweater portrait the original shadow remained visible for both codecs.
No paired photograph exists for this portrait. Only the 10×10 latent
region changed, which does not imply identical decoded pixels outside it.
Keep the new options experimental. Recheck these results after changes
to the split, codec, loss weights, crop, schedule or precision.

## Two source lights and one target

The offline trainer also supports `--architecture large` (256 channels,
8 residual layers in each stage, 9,476,866 parameters on Qwen and 9,509,634
on Ideogram). Existing checkpoints still default to the original network
when the architecture field is absent.

For a triple, pick one person, two distinct source lights and a third
target light. Both branches use the same weights and each branch predicts
the target from one source. The network still receives only one source at
inference. The default batch stays at 24 predictions per step. In triples
mode that means 12 targets, with 8 of the first 12 predictions forced to
the opposite-side stress pairs. The other source is uniform among the
remaining 28 lights. Noise is applied to network inputs only.

Let p = z + delta denote the predicted target in training-standardized
latent coordinates. Each prediction keeps its original latent reconstruction
and direction losses. The optional term is the mean of
`consistency * region_weight * (p1 - p2)^2`. Matching deltas would penalize
the very corrections required to cancel different source lighting. With
`--triples --consistency 0` the draws and compute budget match the regularized
case. Only the agreement term is disabled. Checkpoint metadata records a
SHA-256 of the full int32 [step, person/source/target, prediction] schedule.
The best step is still chosen using only validation relative latent RMSE.

### Matched experiment

Use the prepared ROOT including the optional sweater controls, model paths,
native codec and EVAL_PY above. Set TRIAL to a new absolute directory.
A 100-step Qwen large pilot had
validation relative RMSE 1.4914 at 0.0002 and 0.5960 at 0.00005. All four
new arms therefore use 0.00005, 1,800 updates, batch 24 and seed 8461.
The new large architecture defaults to 0.00005. Base and wide retain
the previous CLI default. Compare separately to the earlier 128-channel
pair checkpoint trained at 0.0002. A matched low learning rate can
disadvantage the smaller model.

```bash
set -eu
export COGNI_IMAGE_VAE_CONV_CONTIGUOUS=1 COGNI_IMAGE_VAE_IMPLICIT_MMA=1
export COGNI_IMAGE_VAE_IMPLICIT_MMA_WIDE=1 COGNI_IMAGE_VAE_IMPLICIT_MMA_32X32=1
for arm in wide pair shared consistent; do
  d="$TRIAL/$arm"
  mkdir -p "$d"
  for k in input z control; do ln -s "$ROOT/$k" "$d/$k"; done
  case "$arm" in
    wide)       options=(--architecture wide) ;;
    pair)       options=(--architecture large) ;;
    shared)     options=(--architecture large --triples) ;;
    consistent) options=(--architecture large --triples --consistency 0.25) ;;
  esac
  for m in qwen ideogram; do
    if [ "$m" = qwen ]; then weights="$QWEN"; else weights="$IDEOGRAM"; fi
    out="$d/runs/$m"
    python3 scripts/qwen_image21_yale_relight.py "$d" "$m" --learning-rate 0.00005 "${options[@]}"
    python3 scripts/qwen_image21_apply_yale_relight.py "$d" "$m" --sweater "$ROOT/control/$m/person.f32"
    python3 scripts/qwen_image21_yale_consistency.py "$d" "$m" --examples "$out/examples-z" > "$out/consistency.json"
    "$ROOT/codec" decode "$m" "$weights" 192 "$out/examples" "$out"/examples-z/*.f32
    "$ROOT/codec" decode "$m" "$weights" 192 "$out/test" "$out"/test-z/*.f32
    "$ROOT/codec" decode "$m" "$weights" 512 "$out/girl" "$out"/girl-z/*.f32
    "$EVAL_PY" scripts/qwen_image21_evaluate_yale_relight.py "$out/manifest.json" "$out/scores.json"
    "$EVAL_PY" scripts/qwen_image21_score_yale_shape.py "$out/manifest.json" > "$out/shape-scores.json"
    "$EVAL_PY" scripts/qwen_image21_yale_shadow_motion.py "$out/manifest.json" > "$out/shadow.json"
  done
done
python3 spec/qwen_image21_yale_relight_spec.py
python3 spec/qwen_image21_yale_consistency_spec.py
```

The diagnostic crosses the six historical target lights with six other
source lights for each held-out person. The source angles in degrees are
(−60, −20), (−20, 10), (0, −20), (5, −10), (20, −10), and (60, 20).
The optional examples export a pair of extreme sources relit to (−35, 15)
for each person. The 216 predictions per checkpoint are correlated.

- Source dispersion is the RMS distance from the six-source mean for
  each fixed person and target. A constant output gets zero.
- Target RMSE compares every prediction to its true target. Both RMS
  measures use the codec's own standardized latent units. Compare
  variants within a codec.
- Response gain projects the source-averaged prediction onto the real
  light response after centering both across targets per person. An
  output independent of the requested light scores zero. Perfect
  predictions score one. Also check response error, since gain alone
  cannot expose orthogonal distortions.
- The original 36 opposite-side tests use raw latents and a different
  denominator. Their relative RMSE values are not interchangeable with
  standardized target RMSE.

### Results on M2 Max

Each row uses one validation-selected checkpoint. The previous networks
used a higher learning rate and are shown for context. Dispersion,
target RMSE and gain use the six-by-six light grid. The last three
columns use the 36 opposite-side transfers, with face luminance on a
0–255 scale, nose centroid error in pixels and strongest eye peak
matches within three pixels. Peaks are proxies for catchlights.

| Codec | Training | Dispersion | Target RMSE | Gain | Face MAE | Nose px | Peaks / 47 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen | 128 previous | 0.3227 | 0.5011 | 0.599 | 16.18 | 1.119 | 18 |
| Qwen | 128 pairs | 0.3344 | 0.5153 | 0.560 | 17.82 | 1.305 | 11 |
| Qwen | 256 pairs | 0.3241 | 0.5031 | 0.593 | 16.12 | 1.058 | 18 |
| Qwen | 256 triples | 0.3162 | 0.4961 | 0.589 | 15.90 | 0.998 | 16 |
| Qwen | 256 triples + agreement | 0.3119 | 0.4982 | 0.574 | 16.47 | 0.942 | 14 |
| Ideogram | 128 previous | 0.5046 | 0.7901 | 0.253 | 15.63 | 0.824 | 23 |
| Ideogram | 128 pairs | 0.5275 | 0.8127 | 0.225 | 17.92 | 0.660 | 18 |
| Ideogram | 256 pairs | 0.5212 | 0.8051 | 0.240 | 17.34 | 0.727 | 21 |
| Ideogram | 256 triples | 0.4956 | 0.7853 | 0.259 | 15.79 | 0.788 | 22 |
| Ideogram | 256 triples + agreement | 0.3911 | 0.7289 | 0.244 | 15.89 | 0.576 | 24 |

The training runs used a single seed and the same six held-out people
as earlier comparisons. The two 256-channel triple schedules matched
exactly. All eight new networks reproduced all 888 saved latent files
(including controls) byte for byte when applied with access to test
latents only. Both requested portrait edits left the latent grid
outside the selected 10×10 rectangle unchanged. The decoder can still
affect pixels beyond the rectangle.

For timing, alternate the four new heads and reverse their order on
each round. For a single prepared 12×12 portrait input, evaluate both
outputs and synchronize MLX. Discard eight warm-ups and measure 60 calls
per checkpoint. Times exclude loading, crop preparation, VAE and UI.

| Codec | 128 pairs median / p90 (ms) | 256 pairs | 256 triples | 256 triples + agreement |
| --- | ---: | ---: | ---: | ---: |
| Qwen | 1.81 / 1.88 | 6.96 / 6.98 | 6.98 / 6.99 | 6.96 / 6.99 |
| Ideogram | 1.86 / 1.93 | 6.98 / 7.08 | 7.00 / 7.11 | 6.99 / 7.16 |

At the matched rate, increasing capacity lowered target RMSE for both
codecs on all six subjects. The older 128-channel pair runs at 0.0002
still beat the new 256-channel pair runs on that metric. Larger models
alone did not reliably improve decoded shadows or eye details.

With the same triple schedule, agreement reduced dispersion on all six
people for both codecs. Target RMSE fell for six people on Ideogram and
one on Qwen. In both cases the error of the six-source mean increased
slightly. Its MSE equals target MSE minus dispersion squared. Ideogram's
gain came from reduced variation across sources. Its response to changes
in target light remained weak. Unmatched eye peaks fell from 187 to 112
for Ideogram and rose from 205 to 207 for Qwen. On Qwen, the improved
pooled shadow centroid concealed worse profile MAE for all six people.

In a post-hoc control on the 36 transfers, retain the source features
and requested response but subtract the response at the labeled source
angle instead of the estimated one. Relative latent RMSE changed by less
than .004 for every checkpoint. A model trained on its own estimates can
compensate for their errors. This intervention tests that substitution
only, with no implication for angle accuracy on other portraits.

For the unpaired sweater portrait, repeat the edit at (+35, 15) instead
of (0, 0) alongside the original (−35, 15). The latter's latents matched
byte for byte. For the agreement runs, the cheek-adjusted left-minus-right
nose contrast was +3.64 and +5.78 stops for Qwen at −35 and +35 degrees,
and +2.32 and +3.54 for Ideogram, from +3.86 unedited. Compute mean log2
linear luminance in x intervals [240,248) and [264,272), subtracting
24/66 of the difference between [216,230) and [282,296), all at y in
[238,255). The right side stayed darker at both azimuths in every run.
The eyes darkened and the skin changed visibly. Keep this experiment
offline. Recheck these findings if the split, source lights, loss, crop,
VAE weights, training schedule or inference backend changes.

## Learning a shared face code from all 30 lights

Train one 256-channel model per frozen VAE, with eight residual convolutions
on each side of a 12×12 spatial code. The code has as many channels as the
codec. Each update uses one person's 30 views. A shuffled cyclic schedule
pairs each source with every other target exactly twice over 1,624 updates
(48,720 transfers per codec). The 28/4/6 split above is unchanged.

Supervise each single-view code against the mean of all 30 standardized
latents of that training person. Supervise the renderer against the actual
target and the difference from that mean. The mean is a lighting-dependent
reference. It has no interpretation as measured albedo. A separate head
estimates source angles before projection to the code. No views are pooled
in the single-image inference path. The sweater is never a training input.

Use the same frozen parameters for both readouts. With input x, code c,
renderer R, requested light t and estimated original light s, the direct
output is R(c,t). The difference output is x + R(c,t) − R(c,s). Only the
latter guarantees zero change at s. Log direct drift explicitly. Select
on direct validation error alone, including for the difference readout.

### Reproduction

Use the previously prepared ROOT, codec executable, environment and portrait
latents above, and a fresh absolute GROUP directory. The learning rate starts
at 0.00005 with cosine decay. Seed 8461 controls initialization and scheduling.
The optional 24-view controls reuse the decoded direct test references.

```bash
set -eu
export COGNI_IMAGE_VAE_IMPLICIT_MMA_32X32=1
for a in direct delta; do
  mkdir -p "$GROUP/$a"
  ln -s "$ROOT/input" "$GROUP/$a/input"
  ln -s "$ROOT/z" "$GROUP/$a/z"
done
for m in qwen ideogram; do
  if [ "$m" = qwen ]; then weights="$QWEN"; else weights="$IDEOGRAM"; fi
  python3 scripts/qwen_image21_yale_canonical.py "$GROUP/direct" "$m"
  python3 scripts/qwen_image21_yale_code_probe.py "$GROUP/direct" "$m" --controls \
    > "$GROUP/code-$m.json"
  python3 - "$GROUP" "$m" <<'PY'
from pathlib import Path
import json, sys
root, codec = sys.argv[1:]
src, dst = (Path(root, a, "runs", codec) for a in ("direct", "delta"))
dst.mkdir(parents=True)
for name in ("net.safetensors", "stats.npz"):
    (dst / name).symlink_to(src / name)
meta = json.loads((src / "selection.json").read_text())
(dst / "selection.json").write_text(json.dumps(dict(meta, readout="delta")))
PY
  for a in direct delta; do
    d="$GROUP/$a"
    out="$d/runs/$m"
    python3 scripts/qwen_image21_apply_yale_relight.py "$d" "$m" \
      --sweater "$ROOT/control/$m/person.f32"
    python3 scripts/qwen_image21_yale_consistency.py "$d" "$m" > "$out/consistency.json"
    "$ROOT/codec" decode "$m" "$weights" 512 "$out/girl" "$out"/girl-z/*.f32
    "$EVAL_PY" scripts/qwen_image21_yale_portrait.py \
      "$out"/girl/{base,reverse,neutral,opposite}.png > "$out/portrait.json"
    sets=test
    if [ "$a" = direct ]; then sets="test pool24 mean24"; fi
    for k in $sets; do
      prefix="$k-"
      if [ "$k" = test ]; then prefix=""; fi
      "$ROOT/codec" decode "$m" "$weights" 192 "$out/$k" "$out/$k-z/"*.f32
      manifest="$out/${prefix}manifest.json"
      "$EVAL_PY" scripts/qwen_image21_evaluate_yale_relight.py "$manifest" "$out/${prefix}scores.json"
      "$EVAL_PY" scripts/qwen_image21_score_yale_shape.py "$manifest" > "$out/${prefix}shape-scores.json"
      "$EVAL_PY" scripts/qwen_image21_yale_shadow_motion.py "$manifest" > "$out/${prefix}shadow.json"
    done
  done
done
```

### Does the code discard illumination?

Compute within-person RMS across all 30 lights and between-person RMS of
the six test means, in training-standardized units. Fit a separate linear
ridge regressor on training identities, selecting regularization on validation
identities. Report held-out errors in degrees. A constant predictor gives
24.27° azimuth and 14.83° elevation MAE.

| Codec | Within, input → code | Between, input → code | Code azimuth / elevation MAE | Joint R² |
| --- | ---: | ---: | ---: | ---: |
| Qwen | .488 → .140 | .284 → .154 | 7.46° / 6.90° | .882 |
| Ideogram | .605 → .193 | .416 → .235 | 8.55° / 8.46° | .838 |

Both codes retain recoverable illumination. Both also attenuate differences
between people. Replacing the other 29 views of a batch left the first
code unchanged. Changing from batch 30 to batch one moved no component
by more than 0.000013 in a spot check on the first test subject.

### Decoded checks and counterexamples

Direct validation selected step 1,064 for Qwen and 1,624 for Ideogram.
The earlier triple results are historical context. The objective, schedule
and number of predictions changed. Columns below refer to the 36 transfers
and the same 47 eligible eye regions as before. Face MAE uses a 0–255 scale.
The eye score tests location of a strong local peak, with no physical label
for a specular reflection.

| Codec | Readout | Relative latent RMSE | Face MAE | Nose px | Peaks / 47 |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen | Previous agreement | .539 | 16.47 | .942 | 14 |
| Qwen | Direct | .485 | 18.22 | .766 | 4 |
| Qwen | Difference | .575 | 19.98 | 1.368 | 9 |
| Qwen | Average 24 predicted codes | .458 | 16.47 | .734 | 4 |
| Qwen | Average 24 input latents | .411 | 12.99 | .744 | 17 |
| Ideogram | Previous agreement | .732 | 15.89 | .576 | 24 |
| Ideogram | Direct | .677 | 18.84 | .577 | 14 |
| Ideogram | Difference | .817 | 19.56 | .760 | 14 |
| Ideogram | Average 24 predicted codes | .645 | 18.47 | .612 | 13 |
| Ideogram | Average 24 input latents | .594 | 13.26 | .568 | 21 |

For each new single-view readout all 36 eligible predicted darkness
centroids crossed x=95.5 to the real target side. The previous agreement
model did too. A correct side can coexist with a poor shape or face.
Direct same-light standardized RMS drift was .3525 and .5578. Difference
was exactly zero for both. All 448 primary latent files, including controls,
replayed byte for byte using only held-out Yale latents and the portrait.
All 12 edited portrait latents preserved every byte outside the 10×10 token
region. This does not guarantee unchanged decoded pixels.

The post-hoc multi-view controls exclude all six test directions and
their opposites from the reference panel. For each person, average the
24 remaining predicted codes (pool24) or standardized VAE inputs (mean24).
Pass this shared grid and each target angle to the same frozen renderer.
Both controls have additional input. Their relative errors use the same
single-source denominator as before. The gap indicates a limitation in
the learned representation even with multiple views. The 144 control
predictions reproduced byte for byte. No such references exist for the
sweater portrait.

### Unpaired color portrait

Use the cheek-adjusted contrast above, positive for a darker right side
in image coordinates. The unedited control is +3.86 stops. For each eye,
check the original 3×3 core, its local contrast, brightest 2×2 patch and
clipping against the codec reconstruction. Require at least .35 stops
and 65% of original contrast, at most .75 stops of dimming, at most 2.5 px
peak displacement and at most one additional clipped core pixel per
threshold. This exploratory rule measures retention of the old glints.
It cannot establish physically correct reflections at the requested angle.

| Codec | Readout | (−35°, 15°) | (0°, 0°) | (+35°, 15°) | Retained eyes / 6 |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen | Direct | +1.62 | +2.12 | +3.04 | 0 |
| Qwen | Difference | +3.39 | +3.78 | +5.05 | 5 |
| Ideogram | Direct | +.25 | +.94 | +2.24 | 1 |
| Ideogram | Difference | +1.94 | +3.24 | +4.94 | 6 |

For direct Ideogram at −35° the raw nose difference was −.23 stops.
After compensating for cheek illumination it stayed positive for all 25
integer translations of the measurement boxes within ±2 px, ranging from
+.16 to +.31. There is no robust reversal on this portrait. Direct outputs
also lose color and facial detail. Difference retains texture and much of
the old shading. This is a grayscale-to-color transfer on a single fixed
crop without a paired target. Leave Studio unchanged. Repeat before extending
the result to different faces, data, lighting, VAE versions or crop geometry.

## Multi-view teacher and single-view student

The one-view encoder above still retained source illumination. Test whether
a learned representation of a whole lighting panel gives a better training
target. Use the same 1,140 frontal grayscale Yale crops, split by identity
(28 training, four validation, six test), frozen VAE latents and seed 8461.
This is a single run on previously used evaluation subjects.

The teacher pools the mean, standard deviation and two light cross-moments
on the 12×12 grid. A learned residual corrects the mean. Alternate all
30 views with random 24-view subsets for 32 epochs (896 updates), predicting
all 30 targets and anchoring the code to the mean. At validation and test
time exclude **all six** bilateral evaluation directions from the input
panel. Replacing those six standardized views with 5,000 changed none of
the 72 teacher predictions across the two codecs.

Cache training-only teacher codes, projected material features and rendered
targets. Freeze the selected teacher renderer in a new single-view network.
The student matches these three signals, fits real targets and source angles,
and penalizes code variation projected onto the five centered linear and
quadratic light terms. Use the same 1,624 updates and 48,720 ordered examples
as the grouped baseline. Select by validation relative RMSE on the direct
output. Teacher and student selection use their own predictions. The teacher
uses extra views. Only the student can process an unpaired portrait.

### Reproduction

Use a new absolute GROUP and the earlier ROOT, QWEN, IDEOGRAM and EVAL_PY.
The separate scene directory keeps full-frame outputs apart from crop results.

```bash
set -eu
export COGNI_IMAGE_VAE_IMPLICIT_MMA_32X32=1
for a in teacher direct delta scene; do
  mkdir -p "$GROUP/$a"
  ln -s "$ROOT/input" "$GROUP/$a/input"
  ln -s "$ROOT/z" "$GROUP/$a/z"
done
for m in qwen ideogram; do
  if [ "$m" = qwen ]; then weights="$QWEN"; else weights="$IDEOGRAM"; fi
  python3 scripts/qwen_image21_yale_teacher.py "$GROUP/teacher" "$m"
  python3 scripts/qwen_image21_yale_distill.py "$GROUP/direct" "$m" --teacher "$GROUP/teacher"
  python3 scripts/qwen_image21_yale_teacher.py "$GROUP/teacher" "$m" --evaluate
  python3 scripts/qwen_image21_yale_code_probe.py "$GROUP/direct" "$m" > "$GROUP/code-$m.json"
  for a in teacher direct delta scene; do
    d="$GROUP/$a"
    out="$d/runs/$m"
    if [ "$a" = delta ] || [ "$a" = scene ]; then
      mkdir -p "$out"
      src="$GROUP/direct/runs/$m"
      for f in stats.npz net.safetensors; do ln -s "$src/$f" "$out/$f"; done
      python3 -c 'import json, sys; print(json.dumps(dict(json.load(open(sys.argv[1])), readout="delta")))' \
        "$src/selection.json" > "$out/selection.json"
    fi
    if [ "$a" != teacher ]; then
      extra=()
      if [ "$a" = scene ]; then extra=(--whole-frame); fi
      python3 scripts/qwen_image21_apply_yale_relight.py "$d" "$m" \
        --sweater "$ROOT/control/$m/person.f32" "${extra[@]}"
      "$ROOT/codec" decode "$m" "$weights" 512 "$out/girl" "$out"/girl-z/*.f32
      "$EVAL_PY" scripts/qwen_image21_yale_portrait.py \
        "$out"/girl/{base,reverse,neutral,opposite}.png > "$out/portrait.json"
      if [ "$a" = scene ]; then diff -qr "$GROUP/delta/runs/$m/test-z" "$out/test-z"; continue; fi
    fi
    "$ROOT/codec" decode "$m" "$weights" 192 "$out/test" "$out"/test-z/*.f32
    "$EVAL_PY" scripts/qwen_image21_evaluate_yale_relight.py "$out/manifest.json" "$out/scores.json"
    "$EVAL_PY" scripts/qwen_image21_score_yale_shape.py "$out/manifest.json" > "$out/shape-scores.json"
    "$EVAL_PY" scripts/qwen_image21_yale_shadow_motion.py "$out/manifest.json" > "$out/shadow.json"
  done
done
```

### Held-out results

Selected teacher updates were 840 and 896, student updates 952 and 1,512
(Qwen and Ideogram respectively). The selected renderer hashes matched
after distillation. All 448 student latent files, including controls,
replayed byte for byte. Metrics use the same definitions as above.

| Codec | Readout | Relative latent RMSE | Face MAE | Nose px | Peaks / 47 |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen | Teacher, 24 views | .410 | 13.03 | .709 | 13 |
| Qwen | Student, direct | .490 | 18.89 | .747 | 2 |
| Qwen | Student, difference | .581 | 20.43 | 1.189 | 7 |
| Ideogram | Teacher, 24 views | .594 | 13.74 | .569 | 22 |
| Ideogram | Student, direct | .682 | 19.82 | .595 | 10 |
| Ideogram | Student, difference | .826 | 20.45 | .818 | 14 |

All six rows put 36/36 darkness centroids on the target side. The teacher
barely changed latent error against the earlier mean of 24 inputs. Neither
student improved relative error over the corresponding grouped readout.
A linear probe still recovered source angles from student codes with joint
R² of .877 and .829. In a follow-up check, supplying the true source angles
to the difference readout gave .583 and .825 relative RMSE. Better source
angle estimation alone did little for these transfers.

### Sweater portrait and whole-frame counterexample

The original right-side nose contrast is +3.86 stops. Compare identical
student weights and fixed target angles. Each eye is tested at three
angles against its original highlight. The exploratory whole-frame path
takes a single 32×32 grid with normalized coordinates and a shared source
estimate. It applies no crop, resampling or taper. This changes the scale,
context and inferred source of a model trained on face crops.

| Codec | Readout | −35° | 0° | +35° | Retained eyes / 6 |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen | Direct crop | +1.31 | +1.99 | +2.79 | 0 |
| Qwen | Difference crop | +2.86 | +3.49 | +4.56 | 5 |
| Qwen | Difference whole frame | +2.82 | +3.88 | +4.84 | 3 |
| Ideogram | Direct crop | +.17 | +.84 | +1.90 | 1 |
| Ideogram | Difference crop | +1.93 | +3.30 | +4.79 | 6 |
| Ideogram | Difference whole frame | +1.84 | +3.59 | +5.34 | 5 |

All adjusted nose contrasts stayed positive across 25 translations within
±2 px. Both direct crops lost facial detail and color. All six whole-frame
edits changed every token, yet the dark band beside the head remained on
the right. The wall probe compares two side bands, subtracting the same
contrast above the head. Right-side darkening started at 1.01 stops. At
−35° and +35° it reached 1.24 and .78 for Qwen, 1.01 and 1.76 for Ideogram.
On the left it never exceeded .18 at the nominal positions. The sides
remained ordered across nine translations within ±4 px. Uneven materials
and nonlinear gradients can affect this measurement.

At fixed source and target angles, eight 3×3 encoder and eight 3×3 renderer
layers give a radius of 16 tokens in the relighter. On these inputs, zeroing
standardized columns 0–7 affected nearby columns 8–10 but left columns
28–31 exactly unchanged before VAE decoding. Allowing the two inferred
source angles to change did affect those far columns. This shared estimate
does not encode where a distant object blocks the light. A scene test needs
paired full frames with moving cast shadows and multiple occluders. No
paired target exists for the sweater. Keep this experiment outside Studio.
