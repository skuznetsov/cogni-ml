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
