# Separating visible surfaces and exposed backing in VAE cells

## Question

The [previous depth mixer](latent_mixed_cells.md) sometimes placed a bright
patch in the moving pendant's hole despite low average background error.
Can explicit surface coverage and supervision make the hole show the
destination plane and keep a hidden blue diamond from affecting the front
material? The two outcomes need separate controls. A uniform dark patch can
look good on a dark plane. Erasing the mark can mimic correct occlusion.

## Design

- Use 192 × 192 opaque synthetic scenes. A is fixed and teal. Red B moves.
  The input consists of the isolated initial layers on their backing, the
  empty plane, their silhouettes, the requested translation and depth order.
  The system is given geometry. It learns to compose latents under that
  geometry. No mark coordinates, counterpart, target image, joint encoding,
  denoise or pixel correction are used in inference.
- Train on 32 designs with two different backings each, horizontal shifts
  of −48 or −80 px and vertical shifts of ±16 px. The 12 test scenes use
  four held-out placements with vertical shifts of ±32 px, crossed with
  dark, light and patterned planes. Within each triple the object pixels
  and geometry are identical. These are four geometries, not 12 independent
  motions. Background types, the mark position within B and the shape
  family are familiar. The training shape family is correlated with the
  sign of the vertical shift. Both holes expose the plane in either order.
- For each scene and order predict once from B with the blue diamond and
  once from a separate source without it. The raw target is identical in
  the A-front order. Reversing the order exposes the entire 85-pixel mark.
  A's green diamond remains part of A in both sources. Score each output
  against its own codec's native Crystal/Metal joint reconstruction.
- Compare priority SVD and the previous cross-fit mixer on these same
  inputs. Train the new network from scratch for each VAE. The new run
  changes the training scenes, initial composition, network and losses
  together. Only the within-run stage comparisons below separate the
  contribution of learned updates from the initial composition.

## Model

Translate the isolated B and plane codes on the 12 × 12 grid with zero
fill. Estimate initial layer weights from silhouette coverage per decoder
site, including exposed holes in the front patch. Qwen has one site
per packed cell. Ideogram has four 8 × 8 sites. Outside the object cells
the base is the isolated stationary scene. Corrections are allowed in
mixed cells and their one-cell halo (51–55 of 144 cells in this test).
Elsewhere the latent must equal the routed base byte for byte.

A 4 × 4 coverage map inside each packed cell encodes front, visible rear,
rim, each exposed hole, edge and overlap. A 128-channel projection and
a residual 3 × 3 and 1 × 1 block combine these features with the layer
codes, depth order, destination plane and its difference from the shifted
source plane. The network weights four residuals per site and adds a
channel-wise correction. The output head starts at zero. Qwen has 220,228 trainable parameters
and Ideogram has 262,800.

Use 48 epochs of masked latent MSE on 256 examples per codec, then 128
paired AdamW updates through frozen differentiable MLX decoders. The
second stage uses raw training renders and latent targets. It penalizes
front and visible rear RGB separately, marked versus plain contrast,
rim and edge errors, hole color, brightness bias and bright outliers,
opacity drift and background errors. Qwen additionally predicts alpha.
The final checkpoint is fixed by step count. This run used seed 1901.
All 128 gradient norms per codec were finite and positive. Fitting took
89 s for Qwen and 61 s for Ideogram, excluding fixture generation, native
encoding and evaluation. These are single training runs.

## Results

All MAEs below are medians of per-image RGB absolute errors in byte units.
The aperture is the 69-pixel opening of B. An aperture passes when its
MAE is at most 10, absolute signed mean RGB bias is at most 5 and at most
5% of its pixels exceed the reference by more than 20 in mean RGB. There
are 24 marked comparisons per codec across both orders.

| Codec | Stage | Hole MAE | Hole pass | Hidden response | Front MAE at mark | Hidden pass | Visible gain |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen | Priority SVD | 28.92 | 0/24 | 2.37% | 11.19 | 0/12 | 79.0% |
| Qwen | Previous mixer | 26.69 | 0/24 | 2.86% | 10.18 | 0/12 | 78.8% |
| Qwen | Geometry alone | 24.58 | 0/24 | 3.96% | 25.48 | 0/12 | 72.9% |
| Qwen | Latent fit | 18.49 | 2/24 | 14.19% | 19.06 | 0/12 | 88.3% |
| Qwen | Decoder fit | 15.19 | 3/24 | 12.72% | 14.02 | 0/12 | 96.3% |
| Ideogram | Priority SVD | 26.27 | 0/24 | 0.35% | 4.85 | 7/12 | 82.4% |
| Ideogram | Previous mixer | 25.20 | 0/24 | 0.81% | 5.22 | 6/12 | 76.4% |
| Ideogram | Geometry alone | 9.81 | 9/24 | 0.30% | 6.35 | 1/12 | 107.9% |
| Ideogram | Latent fit | 7.45 | 13/24 | 2.23% | 4.50 | 8/12 | 100.3% |
| Ideogram | Decoder fit | 6.01 | 18/24 | 2.04% | 5.90 | 3/12 | 96.1% |

Hidden response is the mean absolute RGB change at the mark on toggling
the hidden diamond divided by the native visible contrast. Require ≤10%
and front RGB MAE ≤5 there. The final Qwen passes the response test in
4/12 and Ideogram in 12/12. The median signed projection of the hidden
change onto the native visible contrast is 10.30% and 1.00% respectively.
This measures influence, not the fraction of a diamond a viewer can see.
When B is in front, both final networks pass the ≥50% contrast projection
test in 12/12. This test does not certify exact shape.

In the A-front order alone, aperture passes are 0/12 and 8/12. Only
0/12 and 3/12 pass both aperture and hidden-mark tests. Ideogram passes
both on h02, h09 and h10. Its latent-only fit also passes both in 3/12.
For Qwen h11, the hole improves from 59.91 to 17.02 while the hidden
response reaches 18.01% and front MAE at the mark reaches 19.92.

| Backing | Qwen hole MAE, previous → final | Pass | Ideogram hole MAE, previous → final | Pass |
|---|---:|---:|---:|---:|
| Dark | 23.69 → 16.68 | 1/8 | 25.98 → 6.48 | 8/8 |
| Light | 18.87 → 13.62 | 2/8 | 19.41 → 4.14 | 7/8 |
| Pattern | 59.14 → 14.23 | 0/8 | 35.63 → 10.06 | 3/8 |

Aperture MAE improves on 23/24 Qwen and 24/24 Ideogram outputs. The bright
outlier test alone fails on 14 → 9 and 12 → 4 outputs. On the eight matched
dark-to-light changes per codec, median projected responses inside the
opening are 94.3% and 97.2% of the reference change. This checks coarse
lightness tracking. Pattern fidelity remains limited.

| Region | Qwen previous → final | Ideogram previous → final |
|---|---:|---:|
| Front surface | 15.80 → 11.84 | 12.33 → 6.77 |
| Visible rear surface | 40.23 → 20.97 | 27.96 → 10.41 |
| Visible B rim, three dilations around hole | 48.32 → 29.66 | 50.08 → 15.58 |
| Union of objects | 26.38 → 14.90 | 20.69 → 8.35 |
| Whole background | 1.33 → 0.78 | 0.97 → 1.07 |

No whole background is byte-exact. Unchanged latents outside the selected
cells do not guarantee unchanged pixels after spatial decoding. Minimum
Qwen alpha in the new outputs is 192/255 on an opaque task. Ideogram
emits RGB. No claims about real transparent materials follow.

### Earlier bright-spot witness

On the original m05 textured plane with A in front, Qwen changes from
67/69 overly bright pixels to 9/69. Hole MAE falls from 56.37 to 18.30.
The signed bias is only +0.25 after fitting, hiding substantial local
errors. Ideogram changes from 69/69 to 0/69 and from 63.51 to 7.49 MAE.
Its −6.53 bias misses the full aperture screen. Hidden responses are
14.64% and 1.47%, with mark-area MAEs of 13.37 and 4.93. This old witness
is separate from the held-out scores.

### Decision and checks

Keep the experiment out of Studio. The hidden response rises during the
latent fit. Decoder supervision only partly recovers it. For Ideogram it
also worsens foreground color at the hidden mark relative to warmup.
Next, isolate the rear contribution in fully covered regions, keep the
exposed backing path and retest on new layouts, including a rear surface
seen through a front hole. Vary the mark location and break the association
between motion direction and training shape.

Evidence under scene-response/phase-v19 includes train/*/aperture/fit.json,
test/*/score.json, probes/*/score.json, comparison.html and aperture.png.
Source-only replay with all frames, mark masks and target codes removed
reproduced all 288 main predictions byte for byte. Independent geometric
masks and native PNG arithmetic agreed on 144 comparisons. Sixteen repeated
native decodes were byte-identical. All 200 supplementary probe latents
were reproduced. The three earlier fixture modes and two new modes rebuilt
byte-identically. The 227 related tests passed. In a separate check on
r00, each of the seven image losses independently propagated finite,
nonzero gradients through each decoder to the network in both orders
(28 checks in grad.log). The experiment tests saved checkpoints on these codecs,
layouts and masks. Retraining variance and transfer to photos remain open.

## Reproduction

Use Bash on macOS with the same dependencies, model roots and bridge as
[the preceding experiment](latent_mixed_cells.md#reproduction). Set
PREVIOUS to its completed cross-fit directory with both test PNG sets.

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
"$out/pairs" aperture_train "$out/train/data"
"$out/pairs" aperture_test "$out/test/data"
py=scripts/qwen_image21_aperture.py
probe=scripts/qwen_image21_aperture_probes.py
for m in qwen ideogram; do
  weights="$QWEN_VAE"
  if [ "$m" = ideogram ]; then weights="$IDEOGRAM_VAE"; fi
  for split in train test; do
    d="$out/$split/$m"
    frames="$out/$split/data/frames"
    files=("$frames/"*_{bg,a,b0,b0plain,ab,ba,baplain}.png)
    if [ "$split" = test ]; then files+=("$frames/"*_start.png); fi
    mkdir -p "$d"
    "$out/codec" encode "$m" "$weights" 192 "$d/z" "${files[@]}"
  done
  python3 "$py" fit "$out" "$m" "$weights"
  python3 "$py" predict "$out" "$m" "$PREVIOUS"
  d="$out/test/$m"
  "$out/codec" decode "$m" "$weights" 192 "$d/png" \
    "$d/z/"*_{start,ab,ba,baplain}.f32 "$d/latent/"*.f32
  python3 scripts/qwen_image21_aperture_score.py "$out" "$m"
  python3 "$probe" predict "$out" "$m" "$PREVIOUS"
  d="$out/probes/$m"
  "$out/codec" decode "$m" "$weights" 192 "$d/png" "$d/latent/"*.f32
  python3 "$probe" score "$out" "$m" "$PREVIOUS"
done
python3 -m pytest -q -p no:cacheprovider spec/qwen_image21_{phase,pose,composition,pendant,mixed,aperture}*_spec.py
```
