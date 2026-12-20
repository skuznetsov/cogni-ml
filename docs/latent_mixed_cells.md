# Learning depth corrections for mixed VAE cells

## Question and controls

Can a small network correct mixed cells after [foreground priority and object
SVD](latent_pendant_move.md) without denoising? A small color change when a
hidden diamond is toggled could also result from destroying the entire mark.
We therefore reverse depth and check that the **visible** diamond returns.
A second failure is getting the front material wrong even if the diamond
has no effect. We check color against the correctly ordered native joint
reconstruction as well.

The fixed A and moving B are opaque, pre-separated pendants on a known
192 × 192 plane. The 64 training scenes use 32 designs at two heights and
a horizontal move of (−64, 0). The eight test scenes use the novel shape
family, a larger diamond (85 pixels vs 61), new placement and overlap, and
all four combinations of dx in {−48, −80} and dy in {−16, +16}. Each
motion occurs on a flat and a textured plane. Layout and material also
vary, so these are paired method comparisons within scenes. They do not
isolate the effect of background type or translation length.

Only initial isolated A, B and plane latents, silhouettes, anchors, order
and the requested translation enter each prediction. The comparison
without a diamond is a separate inference from a different source. No
mark mask, counterpart, target encoding, RGB patch or composite enters
prediction. The inference code writes float32 latents. All evaluation
images come directly from native Crystal/Metal decodes.

## Method

- Translate the B residual on the packed grid, with zero fill on both axes.
  Retain the two 32-mode local corrections and the 16-mode global head.
- Allow an update only where both object masks touch a cell, including
  occlusion, or where the union covers part of a cell. This selects 24–29
  of 144 cells. The learned correction leaves every other SVD float intact.
  Context in the decoder can still change the corresponding RGB pixels.
- Use plane-relative SVD, front and rear latents, a 4 × 4 map of front,
  visible rear and intersection coverage and one order indicator. A
  96-channel projection, residual 3 × 3 and 1 × 1 convolutions, and
  zero-initialized output predict three layer skip coefficients and a
  per-channel correction. Qwen has 122,083 parameters and Ideogram 146,723.
- Warm up for 24 epochs on 256 examples with masked latent MSE. Then
  backpropagate through the frozen float32 MLX decoder for 128 paired
  updates, both depth orders for every layout. AdamW uses cosine schedules
  of 0.001 to 0.00005 and 0.0002 to 0.00002 with gradient clipping at 0.5.
  The final checkpoint is fixed by step count.
- Visibility uses unpremultiplied RGB errors over the union, overlap and
  mark, plus marked-minus-plain contrast. Contour uses RGB first differences
  in bands around the union and front silhouette. Opacity penalizes positive
  color drift toward the known plane where the target has adequate contrast.
  This projection is a proxy and can also measure color errors. Only Qwen
  has real alpha and gets additional mean and worst-pixel opacity penalties.
  Ideogram emits RGB. All these scenes are opaque, so this does not establish
  matting of translucent materials.
- The objective weights visibility, contour and opacity by 1, 0.5 and 0.6,
  with a background guard at 0.8 and latent MSE at 0.15. RGB targets are
  native joint round trips. The raw plane supplies the projection direction.

### Why a second training run

In the first run, input SVD and mixer shared the same training designs.
Holding designs 0–7 out of the SVD fit at **both** heights increased the
input mixed-cell latent MSE on those designs from 0.00252 to 0.02217
for Qwen and from 0.00546 to 0.06427 for Ideogram. The second run was
specified before inspecting diagonal scores. It uses four folds of eight
designs, with both heights and both marked and plain images together.
Each training input uses SVD fitted to the other 24 designs. The test
basis still uses all 32 training designs. Architecture, optimizer,
training schedule and test cases are common to both runs.

## Measurements

Use medians over eight cases per order. Hidden response is mean absolute
RGB change on toggling the diamond behind A divided by the native visible
contrast on the mark. A pass requires response ≤10% **and** mean absolute
RGB error on that area ≤5 on a 0–255 scale. Visible gain is the signed
projection of the predicted contrast onto the native visible contrast,
normalized by its squared norm. A pass needs gain ≥50%. These are
exploratory screens, with the same thresholds as the previous experiment.

| Codec | Correction | Hidden response | Mark MAE | Hidden pass | Visible gain |
|---|---|---:|---:|---:|---:|
| Qwen | Priority SVD | 3.39% | 9.93 | 0/8 | 88.20% |
| Qwen | In-sample, latent | 3.36% | 10.07 | 0/8 | 87.92% |
| Qwen | In-sample, decoder | 3.44% | 10.16 | 0/8 | 87.75% |
| Qwen | Cross-fit, latent | 5.90% | 9.18 | 0/8 | 77.44% |
| Qwen | Cross-fit, decoder | 2.88% | 9.81 | 0/8 | 88.39% |
| Ideogram | Priority SVD | 0.44% | 3.30 | 8/8 | 93.80% |
| Ideogram | In-sample, latent | 0.47% | 3.43 | 7/8 | 93.02% |
| Ideogram | In-sample, decoder | 0.93% | 3.76 | 7/8 | 91.61% |
| Ideogram | Cross-fit, latent | 2.76% | 5.12 | 3/8 | 89.81% |
| Ideogram | Cross-fit, decoder | 1.01% | 3.38 | 8/8 | 92.74% |

All rows pass the reversed-depth visibility screen in 8/8 cases. The
minimum native visible contrast exceeds 82 byte levels for each codec.
Both final cross-fit networks pass the response threshold on all hidden
cases. Qwen misses the front-color threshold on every one (6.4–13.0).
Ideogram already passed both checks with SVD alone. The visible gain
checks a contrast direction, so distorted shapes can still pass.

### Where the error goes

Median absolute RGB errors against the correct native joint decode,
over the 16 marked outputs per method and codec. The edge is the first
three background pixels around the union. Vacated pixels are exposed
parts of the old B footprint. The last column isolates the 69 background
pixels exposed inside B. This last diagnostic was added **after** visually
inspecting the results. The checkpoints and primary scores stayed fixed.

| Codec | Correction | Objects | Background | Edge | Vacated | B opening |
|---|---|---:|---:|---:|---:|---:|
| Qwen | Priority SVD | 17.228 | 0.711 | 12.476 | 0.398 | 29.13 |
| Qwen | Cross-fit, latent | 15.764 | 0.655 | 10.899 | 0.370 | 26.15 |
| Qwen | Cross-fit, decoder | 16.241 | 0.698 | 11.738 | 0.401 | 28.25 |
| Ideogram | Priority SVD | 11.844 | 0.781 | 6.793 | 0.648 | 22.89 |
| Ideogram | Cross-fit, latent | 11.264 | 0.804 | 7.123 | 0.591 | 22.90 |
| Ideogram | Cross-fit, decoder | 10.783 | 0.845 | 7.327 | 0.653 | 25.16 |

- Relative to SVD, the final cross-fit models lower median object error
  by 5.73% for Qwen (16/16 improved) and 8.96% for Ideogram (14/16).
  Edge error improves in 15/16 and 7/16. Decoder training recovers
  visible contrast from the latent checkpoint at a cost to Qwen's
  object and edge scores. Ideogram's edge and background medians regress.
- No final output preserves the whole background byte for byte, either
  against the native joint or against the native start on unchanged
  pixels. In the latter comparison the median fraction of identical
  RGBA pixels is 55.94% for Qwen and 22.13% for Ideogram. RGB MAE is
  0.787 and 0.778. Even the native joint differs from the native start
  there by 0.258 and 0.457. Against the raw final plane, background
  errors are 0.825 and 1.247 (native joint 0.326 and 1.054).
- In textured scene m05 with A in front, the opening shows a bright
  patch where gray texture should be visible. Local MAE is 56.37 for
  Qwen and 63.51 for Ideogram. The failure also exists in SVD alone
  (63.34 and 66.37). Broad background averages hide this defect.
- Median positive drift toward the plane falls from 0.166 to 0.127
  and 0.134 to 0.105. Qwen's minimum alpha rises from 109 to 116
  (native minimum 149), yet pixels below 240 increase from 51 to 56
  across 16 images. The drift proxy cannot certify opacity.

Keep the mixer experimental. The next test should distinguish enclosed
background, visible rear material and rim within a cell, vary the backing
and position of the same aperture in training, then score new diagonal
moves against SVD and the latent checkpoint. Require improvements at
apertures without losing front color or the reversed-depth diamond.
These findings apply to the tested codecs, separated opaque layers and
grid-aligned moves. They do not establish generalization to photographs.

### Checks on the recorded run

The local evidence directory is `scene-response/phase-v18`. The first
fit is at its root and the grouped fit is in `crossfit/`. Scores with
the additional aperture diagnostics are in
`replay/{original,crossfit}/test/{qwen,ideogram}/score.json`.
Both frozen decoders propagated finite nonzero gradients for visibility,
contour and opacity on the first training design in both orders. The
float32 training decodes of the corresponding target latents were within
0.29 byte levels on average of native output, with a worst difference
of 4.01 or less. Native output is used for every reported score.

The 218 related tests passed. Rebuilding the SVD reproduced both bases.
Prediction with all target frames, target latents and mark masks removed
reproduced all 384 latent files across the two runs, including controls.
Independent scoring agreed on the 192 primary comparisons. A second
native decode of 16 network outputs from m01 and m06 reproduced every
PNG byte. This checks replay using saved weights. Retraining variability
across seeds remains unmeasured.

## Reproduction

Run in Bash on macOS with the Metal bridge built, NumPy, SciPy, MLX,
Pillow and pytest installed, and QWEN_VAE and IDEOGRAM_VAE pointing to
model roots. Use a fresh directory for each run. For the first run omit
`--cross-fit`.

```bash
set -euo pipefail
out="$(mktemp -d)"
export COGNI_IMAGE_VAE_CONV_CONTIGUOUS=1 COGNI_IMAGE_VAE_IMPLICIT_MMA=1
export COGNI_IMAGE_VAE_IMPLICIT_MMA_WIDE=1
export VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2
crystal build examples/qwen_image21_composition_pairs.cr \
  --link-flags="-fuse-ld=/usr/bin/ld" -o "$out/pairs"
crystal build --release examples/qwen_image21_relight_codec.cr \
  --link-flags="-fuse-ld=/usr/bin/ld $PWD/build/bridge.o -framework Metal -framework Foundation -lc++" \
  -o "$out/codec"
"$out/pairs" move_train "$out/train/data"
"$out/pairs" mixed_test "$out/test/data"
py=scripts/qwen_image21_mixed_cells.py
for m in qwen ideogram; do
  weights="$QWEN_VAE"
  if [ "$m" = ideogram ]; then weights="$IDEOGRAM_VAE"; fi
  for split in train test; do
    d="$out/$split/$m"
    frames="$out/$split/data/frames"
    files=("$frames/"*_{bg,a,b0,b0plain,ab,ba,baplain}.png)
    refs=(ab ba baplain)
    if [ "$split" = test ]; then
      files+=("$frames/"*_start.png)
      refs+=(start)
    fi
    mkdir -p "$d"
    "$out/codec" encode "$m" "$weights" 192 "$d/z" "${files[@]}"
    targets=()
    for arm in "${refs[@]}"; do targets+=("$d/z/"*_"$arm".f32); done
    "$out/codec" decode "$m" "$weights" 192 "$d/png" "${targets[@]}"
  done
  python3 scripts/qwen_image21_pendant_move.py fit "$out" "$m" --variant priority
  python3 "$py" fit "$out" "$m" --weights "$weights" --cross-fit
  python3 "$py" predict "$out" "$m"
  d="$out/test/$m"
  "$out/codec" decode "$m" "$weights" 192 "$d/png" "$d/latent/"*.f32
  python3 "$py" score "$out" "$m"
done
python3 -m pytest -q -p no:cacheprovider spec/qwen_image21_{phase,pose,composition,pendant,mixed}*_spec.py
```
