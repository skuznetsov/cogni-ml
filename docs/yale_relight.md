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
