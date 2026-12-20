# How many shared coefficients recover two-object VAE context?

In the 2026-12-19 M2 Max experiment, eight predicted coefficients removed
94.5–96.8% of the median squared error in distant cells across four
model/panel combinations **when the inner cells were supplied**. Sixteen
passed the joint screen on all 60 primary model-scene cases in this
diagnostic. Moving the pendants down by 48 pixels broke transfer. The same
32 scene-wide coefficients did not reliably repair a new placement.

## Experiment

Following [the composition test](latent_composition.md), the
[generator](../examples/qwen_image21_composition_pairs.cr) creates a plane,
A alone, B alone and A in front of B, all opaque. Each setting has gaps
of +56, 0 and −22 pixels. There are no physical shadows, reflections,
diffusion steps or changes to Studio. The native decoder operates on
12 × 12 packed cells at 192 × 192 resolution. Qwen uses 64 channels per
cell, Ideogram 128. The latter groups four sites of 32 channels each.

- Fit 96 examples from 32 settings with varying placement, contour,
  colors, textures and marks. All shared weights use this split only.
- Evaluate the 18 previous cases and 12 with new contours, holes and
  markings separately. The latter reuse the first four training placement
  and texture settings. No A, B or joint PNG was byte-identical across
  splits. Backgrounds recur.
- After the primary scores, move both new objects down 48 pixels on the
  same plane. This changes absolute position and distance from the frame
  edge. Both masks and on-object RGB match under translation, with no
  clipping. These 12 matched controls add no independent designs.

The [analysis](../scripts/qwen_image21_composition_svd.py) computes the
FP32 sum and fits two uncentered thin SVDs in float64 per model.

    sum = (Z_A + Z_B) − Z_bg
    correction = Z_AB − sum
    captured = 1 − ||Z_AB − estimate||² / ||Z_AB − baseline||²

Each row of the training matrix flattens a whole scene, giving dimensions
96 × 9,216 or 96 × 18,432. Each retained right singular vector costs
**one scalar per scene** plus the shared basis. One SVD uses the full
correction. The other zeroes every cell touching A or B and one ring of
eight neighbors. The remaining cells define the remote context here.
This definition isolates one effect of composition on the decoder. It
does not identify a physical lighting layer.

| Output | Baseline | Access to the held-out joint latent |
| --- | --- | --- |
| global | Exact inner cells and sum elsewhere | Exact inner cells and best remote coefficients by masked least squares |
| blind | Same | Exact inner cells only, with predicted remote coefficients |
| full | Sum everywhere | Orthogonal projection of the entire true error |
| predict | Sum everywhere | None, with predicted full coefficients |
| carry | Sum at new position | None, with the previous source-only correction shifted down three cells and zero padding |

The predicted coefficients come from linear ridge regression, penalty
0.03, on the concatenation of three separately unit-normalized vectors
(Z_A − Z_bg, Z_B − Z_bg, Z_bg) and a constant. The remote predictor
learns coefficients of zero-filled training corrections. The diagnostic
uses a test mask to supply the true inner cells. The full predictor and
transport need no test masks or joint images. Transport requires the
known common translation and a previous prediction. Both positions use
native encodings of their own A, B and plane. This is not a measurement
of drag latency or a test of moving A alone.

The two oracle projections optimize latent squared error. Their decoded
RGB can be worse than another coefficient choice. For comparison, an
SVD of the cells × channels matrix **within each individual image**
retained 99.2% for Qwen and 95.7% for Ideogram at rank eight on the
shifted panel. That factorization needs spatial and channel vectors for
each image and uses the answer. It cannot establish that eight shared
scalar coefficients transfer.

### Training spectrum

Cumulative squared singular values divided by total squared energy
measure compression on the fit split. These values precede the
held-out projection and prediction checks below.

| VAE | Matrix | Rank 1 | Rank 8 | Rank 16 | Rank 32 |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen | Remote | 63.46% | 91.78% | 96.03% | 98.62% |
| Qwen | Full | 76.54% | 97.54% | 98.71% | 99.51% |
| Ideogram | Remote | 57.11% | 93.35% | 96.36% | 98.54% |
| Ideogram | Full | 52.08% | 83.82% | 90.57% | 95.65% |

## Measured errors

All entries use medians of per-scene metrics. RGB MAE is the mean
absolute channel difference in 0–255 units against the native decode
of the joint encoding. Object MAE uses the union of the two exact pixel
masks. We measure straight RGB, alpha and compositing over black and
white separately. Ideogram supplies RGB with an opaque alpha placeholder.

The exploratory screen set before primary scoring required at least
90% captured squared latent error, at least 50% lower object MAE, and
no increase in remote RGB or alpha MAE. We applied it to panel medians
and to paired cases. These are engineering thresholds. A high capture
percentage alone cannot guarantee detail preservation.

### Remote correction with exact object cells and ring

Triples are for 8, 16 and 32 components. Oracle and predicted capture
use the remote baseline. The last three columns refer to the predicted
coefficients (blind).

| VAE | Panel | Oracle capture % | Predicted capture % | Object MAE before | Object MAE after | Paired passes |
| --- | --- | --- | --- | ---: | --- | --- |
| Qwen | Previous | 97.2 / 98.5 / 99.2 | 95.2 / 96.5 / 96.7 | 2.90 | 0.98 / 0.79 / 0.72 | 18 / 18 / 18 |
| Qwen | New shapes | 95.6 / 97.7 / 98.9 | 94.5 / 96.4 / 97.5 | 2.89 | 0.98 / 0.84 / 0.67 | 12 / 12 / 12 |
| Ideogram | Previous | 97.1 / 98.2 / 98.9 | 96.8 / 96.9 / 97.1 | 2.52 | 0.25 / 0.22 / 0.21 | 18 / 18 / 18 |
| Ideogram | New shapes | 95.1 / 97.6 / 98.7 | 94.6 / 96.6 / 97.7 | 2.42 | 0.29 / 0.22 / 0.21 | 11 / 12 / 12 |
| Qwen | Shifted | 60.0 / 64.7 / 70.0 | 37.0 / 39.0 / 40.2 | 2.50 | 2.10 / 2.05 / 2.04 | 0 / 0 / 0 |
| Ideogram | Shifted | 82.2 / 84.2 / 85.9 | 76.7 / 77.3 / 77.7 | 2.44 | 0.93 / 0.94 / 0.93 | 2 / 2 / 2 |

With 32 predicted coefficients on the shifted Qwen panel the **remote**
MAE rose from 0.422 to 1.146 in median and increased in every case.
Even least squares with the true answer raised it to 0.568. The
position-specific basis is a limitation even with ideal latent fitting.

### Predicting the entire correction without the target

| VAE | Panel | Captured % at 8 / 16 / 32 | Object MAE before | Object MAE at 8 / 16 / 32 | Frame MAE before → 32 | Paired passes |
| --- | --- | --- | ---: | --- | --- | --- |
| Qwen | Previous | 98.2 / 98.8 / 98.9 | 33.06 | 8.21 / 7.25 / 6.21 | 5.79 → 1.02 | 18 / 18 / 17 |
| Qwen | New shapes | 95.9 / 97.3 / 97.6 | 28.36 | 7.90 / 6.88 / 5.80 | 5.14 → 1.09 | 11 / 12 / 12 |
| Ideogram | Previous | 85.2 / 90.3 / 92.0 | 20.91 | 8.04 / 6.76 / 5.30 | 4.01 → 0.97 | 0 / 11 / 14 |
| Ideogram | New shapes | 81.5 / 86.7 / 88.3 | 20.23 | 8.04 / 6.13 / 5.29 | 4.16 → 1.08 | 0 / 2 / 2 |
| Qwen | Shifted | 66.0 / 69.5 / 71.3 | 28.13 | 15.47 / 15.68 / 15.25 | 5.09 → 2.88 | 0 / 0 / 0 |
| Ideogram | Shifted | 33.6 / 35.8 / 38.5 | 20.49 | 13.42 / 12.92 / 12.59 | 4.18 → 2.68 | 0 / 0 / 0 |

Object MAE improved over the sum on all 60 primary model-scene cases at
each rank. At 32, the two Qwen panels and the previous Ideogram panel
passed the median screen. On the new shapes even the full Ideogram
oracle reached only 89.37% capture at 32. After translation the two full
oracles reached 77.57% and 46.93%. Changing the coefficient predictor
alone cannot clear the energy threshold in those fixed subspaces.

On new shapes at 32, far / contact / overlap object MAE was
1.74 / 5.80 / 15.55 for Qwen and 3.85 / 5.29 / 13.74 for Ideogram.
Remote RGB fell from 0.169 to 0.037 and 0.950 to 0.163. Qwen alpha
MAE fell from 0.605 to 0.0265, but a pixel still reached alpha 151.
Over white, frame MAE went from 5.08 to 1.09 for Qwen. Against the raw
input rather than the joint decode, corrected frame MAE was 1.81 and
2.17, compared with 1.16 and 1.81 for joint round trips. Neither output
is an exact reconstruction.

### Moving the predicted correction with the objects

This additional test followed the observed transfer failure. We held
the trained basis fixed. On all 12 translated cases per VAE, carrying
the previous rank-32 correction beat a new prediction at the absolute
position on both object and full-frame MAE.

| VAE | Carried capture % at 8 / 16 / 32 | Object MAE at 8 / 16 / 32 | Frame at 32 | Remote sum → carried 32 | Alpha sum → carried 32 |
| --- | --- | --- | ---: | --- | --- |
| Qwen | 81.6 / 82.4 / 82.9 | 9.40 / 8.42 / 7.93 | 1.61 | 0.152 → 0.209 | 0.637 → 0.035 |
| Ideogram | 60.3 / 67.8 / 70.4 | 7.97 / 7.16 / 6.37 | 1.49 | 0.900 → 0.453 | 0 → 0 |

No translated case passed the joint screen with carry at any rank.
Remote Qwen MAE increased against the sum in 9/12 cases at 32. In
t00_overlap the blue mark from the rear pendant remains visible through
the front in both models. The next discriminating experiment should
anchor a local correction to each object, explicitly model visibility,
and predict a separate background correction in scene coordinates.
Move only one object and test both depth orders on unseen placements.

## Reproduction and checks

Use Bash at the repository root on macOS with the Metal bridge built,
QWEN_VAE and IDEOGRAM_VAE set to the respective model directories,
and Python with NumPy, SciPy, Pillow and pytest. Use a fresh directory.
The scorer consumes the native PNGs. The transport stage runs before
reference-based probes.

```bash
set -euo pipefail
out="$(mktemp -d)"
export COGNI_IMAGE_VAE_CONV_CONTIGUOUS=1
export COGNI_IMAGE_VAE_IMPLICIT_MMA=1
export COGNI_IMAGE_VAE_IMPLICIT_MMA_WIDE=1
export VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2
crystal build examples/qwen_image21_composition_pairs.cr \
  --link-flags="-fuse-ld=/usr/bin/ld" -o "$out/pairs"
crystal build --release examples/qwen_image21_relight_codec.cr \
  --link-flags="-fuse-ld=/usr/bin/ld $PWD/build/bridge.o -framework Metal -framework Foundation -lc++" \
  -o "$out/codec"
script=scripts/qwen_image21_composition_svd.py
for panel in fit fixture novel shifted; do
  "$out/pairs" "$panel" "$out/$panel/data"
done
for model in qwen ideogram; do
  weights="$QWEN_VAE"
  if [[ "$model" == ideogram ]]; then weights="$IDEOGRAM_VAE"; fi
  for panel in fit fixture novel shifted; do
    root="$out/$panel"
    "$out/codec" encode "$model" "$weights" 192 "$root/$model/z" \
      "$root/data/frames/"*_{bg,a,b,ab}.png
  done
  for stage in train predict transport probe; do
    python3 "$script" "$stage" "$out" "$model"
  done
  for panel in fixture novel shifted; do
    d="$out/$panel/$model"
    "$out/codec" decode "$model" "$weights" 192 "$d/png" \
      "$d/z/"*_ab.f32 "$d/latent/"*.f32
  done
  d="$out/shifted/$model/carried"
  "$out/codec" decode "$model" "$weights" 192 "$d/png" "$d/latent/"*.f32
  python3 "$script" score "$out" "$model"
  python3 "$script" score-transport "$out" "$model"
done
python3 -m pytest -q spec/qwen_image21_composition{,_svd}_spec.py
```

The fit directory stores the shared basis, ridge weights and training
spectrum. Per-scene results and group medians are in score.json and
summary.json under each evaluation directory, including carried.
The local run under scene-response/phase-v16 reused the matching
previous encodings and baseline PNGs. Eighteen repeated native decodes
matched byte for byte. Codec and bridge SHA-256 prefixes were
d04a4df9b406 and bf44094876be.

A fresh fit, prediction and transport replay with no held-out joint
files or masks available reproduced the source estimates byte for byte.
Adding those files back reproduced the oracle tensors and all scores.
A separate eigendecomposition of the training Gram matrix checked all
84 model-scene cases. The largest absolute difference between
reconstructed correction tensors was below 5e-7. An independent PNG
check recomputed 4,992 frame, object, remote and alpha MAEs from 1,248
candidates and 84 joint decodes with zero discrepancy. Recheck after
changes to the codecs, packing, resolution, masks, geometry or training
distribution. No production defaults changed.
