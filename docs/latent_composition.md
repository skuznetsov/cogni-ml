# Two-object composition in the native VAEs

On 2026-12-19 we measured whether encoding two pendants separately and
subtracting the shared background recovers their joint encoding. The
linear rule failed even on disjoint supports where the corresponding
**pixel arithmetic was exact**. At overlap the visible error was strongly
concentrated around the intersection. A separate intervention showed that
distant latent errors still affected the visible pixels of each object. This is an
offline experiment. Studio, weights and inference defaults are unchanged.

## Matched scenes

The [fixture generator](../examples/qwen_image21_composition_pairs.cr)
renders opaque pierced pendants with colored marks on a shared 192 × 192
plane. Six settings vary position, color and fine pattern. Three have a
flat plane and three have a textured plane. Each setting holds A fixed and
moves B horizontally. The signed horizontal gaps are +56 px, 0 px with
a shared four-neighbor boundary, and −22 px. There are no cast shadows,
reflections, soft masks, latent translations or denoising. This excludes
several sources of physical interaction. It does not establish a distance
threshold for photographs or larger canvases.

The [native Metal codec](../examples/qwen_image21_relight_codec.cr) on
M2 Max encoded the plane, each object against the plane and both objects
together. The primary reference has A in front. The [analysis](../scripts/qwen_image21_composition.py)
uses decoder-ready FP32 values on a 12 × 12 grid, with 64 channels per
Qwen cell or 128 per Ideogram cell. Ideogram packs 2 × 2 sites of 32
channels each. A cell addresses a 16 × 16 image tile. Its influence can
extend beyond this tile.

    estimate = (Z_A + Z_B) − Z_bg
    residual = estimate − Z_AB
    relative error = ‖residual‖₂ / ‖Z_AB − Z_bg‖₂

We calculate the estimate before creating any reference-based latent
patches. We hash the source fixtures, encodings and predictions and check
them at the next two stages. Decoded errors compare the two native
decodes D(estimate) and D(Z_AB). Raw input comparisons are separate.

## Primary results

Entries are medians of six settings. Top 90 counts the fewest cells
containing 90% of squared latent error, allowing noncontiguous cells.
Remote means outside all cells touching either silhouette and their
one-cell ring of eight neighbors. This leaves a median 63, 83 and 95
of the 144 cells respectively. The remote share uses squared latent
error. RGB columns are mean absolute channel differences in 0–255
levels across the frame, the exact union of object pixels or the remote
tiles. They exclude alpha.

| VAE | Gap | Relative error | Top 90 | Remote share | RGB frame | RGB objects | RGB remote |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen | +56 | 38.37% | 88 | 17.62% | 1.26 | 6.61 | 0.085 |
| Qwen | 0 | 53.51% | 77 | 16.74% | 5.79 | 33.06 | 0.153 |
| Qwen | −22 | 68.79% | 73 | 19.39% | 8.70 | 61.66 | 0.263 |
| Ideogram | +56 | 31.92% | 110.5 | 33.50% | 3.50 | 18.34 | 0.853 |
| Ideogram | 0 | 53.51% | 77 | 19.56% | 4.01 | 20.91 | 0.866 |
| Ideogram | −22 | 75.18% | 51.5 | 13.62% | 6.08 | 44.69 | 1.024 |

Relative latent error and object RGB error increased from far to touch
to overlap in all six settings per model. Full-frame RGB followed this
order for six Qwen settings and five Ideogram settings. Even at +56 px
the relative errors ranged from 32.19% to 44.48% for Qwen and 30.37%
to 33.98% for Ideogram. Directly comparing the joint reconstruction
with the raw fixture gave median RGB errors of 1.27, 1.25 and 1.06
for Qwen and 1.86, 1.98 and 1.92 for Ideogram.

At −22 px Qwen's joint reconstruction had alpha at least 251 in all
six scenes. The estimate reached zero in five scenes and one in the
sixth. A median 7.65% of the entire image fell below alpha 240.
Compositing both decodes over white increased median RGB error from
8.70 to 12.72. Ideogram returns RGB and the codec supplies opaque alpha,
so it cannot exhibit this particular failure.

## Where the error lives

The interface includes both pixels of each shared horizontal or vertical
edge at contact, or the actual intersection at overlap. We select every
cell it touches and add one neighboring ring. Median areas are 15 and
31.5 cells out of 144. The table reports shares of **squared** error
in that region. The final columns show full-frame RGB MAE after replacing
specific cells of the estimate with the true joint latent. These patches
require the answer and are diagnostic only.

| VAE | State | Latent share | RGB share | Sum | Interface only | Interface + ring |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen | Touch | 49.27% | 80.47% | 5.79 | 6.72 | 6.37 |
| Qwen | Overlap | 70.56% | 99.68% | 8.70 | 8.03 | 3.56 |
| Ideogram | Touch | 67.29% | 75.32% | 4.01 | 3.00 | 2.12 |
| Ideogram | Overlap | 83.99% | 99.57% | 6.08 | 2.27 | 1.47 |

At contact, patching the interface plus ring improved the Ideogram
decode and worsened the Qwen decode in all six settings, even though
Qwen's relative latent error decreased to 38.01%. Its RGB error within
the region decreased from 34.62 to 23.19 while the error beyond the
region increased from 2.04 to 4.13. At overlap the larger patch improved
all six settings for each VAE. In Qwen the median remote maximum channel
error still rose from 5 to 17.5.

**Distant cells alone.** In an exploratory follow-up we supplied exact
joint latents on both silhouettes and their one-cell ring. We kept the
sum only on remote cells. The resulting RGB error *inside the object
masks* was 2.06, 2.90 and 4.65 for Qwen and 1.95, 2.52 and 3.02 for
Ideogram, in gap order. The effect was positive on A and on the visible part of B separately
in every setting of both schedules. This rules out strict independence across this boundary.
It does not isolate the responsible layer or imply that every distant
cell matters.

**Visibility.** The estimate is unchanged when the front switches.
At overlap, using B in front instead gave relative errors of 71.69%
and 76.75% and frame RGB errors of 7.95 and 6.09 for Qwen and Ideogram.
Re-encoding the back object with its hidden pixels replaced by the plane
makes signed RGB addition exact in both orders. With this extra visibility
information the A-front frame errors were still 5.64 and 3.70, and B-front
errors were 5.95 and 3.70. The ordering ambiguity explains only part of
the failure.

**Grid phase.** A paired control used gaps +48, 0 and −16, so B moved
by whole packed cells. Median relative errors were 40.25%, 53.51% and
63.84% for Qwen and 32.40%, 53.51% and 68.13% for Ideogram. The gaps
also changed, so this checks the ranking without isolating the effect
of phase. Touch repeats matched byte for byte, including all 24 source
latents, six sums, 18 diagnostic latents and 30 PNGs per model. These
repeats do not add independent scenes.

For a next test, compare visibility-aware local correction with and
without a small scene-wide correction on unseen shapes. Measure the
decoded object, remote plane and opacity separately. A smaller latent
norm alone would have promoted a worse Qwen contact result.

## Reproduction

On macOS with the repository's Metal bridge built, provide local VAE
model directories in QWEN_VAE and IDEOGRAM_VAE. Use Bash and Python
with NumPy, Pillow and SciPy. Choose a new output directory for each
run. The two schedules together execute 360 encodes and 384 decodes.

```bash
set -euo pipefail
out="$(mktemp -d)"
export COGNI_IMAGE_VAE_CONV_CONTIGUOUS=1
export COGNI_IMAGE_VAE_IMPLICIT_MMA=1
export COGNI_IMAGE_VAE_IMPLICIT_MMA_WIDE=1
crystal build examples/qwen_image21_composition_pairs.cr \
  --link-flags="-fuse-ld=/usr/bin/ld" -o "$out/pairs"
crystal build --release examples/qwen_image21_relight_codec.cr \
  --link-flags="-fuse-ld=/usr/bin/ld $PWD/build/bridge.o -framework Metal -framework Foundation -lc++" \
  -o "$out/codec"
script=scripts/qwen_image21_composition.py
for schedule in fixture aligned; do
  root="$out/$schedule"
  "$out/pairs" "$schedule" "$root/data"
  for model in qwen ideogram; do
    weights="$QWEN_VAE"
    if [[ "$model" == ideogram ]]; then weights="$IDEOGRAM_VAE"; fi
    d="$root/$model"
    "$out/codec" encode "$model" "$weights" 192 "$d/z" "$root/data/frames/"*.png
    python3 "$script" predict "$root" "$model"
    python3 "$script" probe "$root" "$model"
    "$out/codec" decode "$model" "$weights" 192 "$d/png" \
      "$d/z/"*_{ab,ba}.f32 "$d/pred/"*.f32 "$d/oracle/"*.f32
    python3 "$script" score "$root" "$model"
  done
done
python3 -m pytest -q spec/qwen_image21_composition_spec.py
```

Each model directory contains 90 encodings, 30 predictions, 42
diagnostic tensors and 96 PNGs. The scorer emits per-scene metrics in
`score.json`, normalized spatial maps in `score_maps.json` and group
medians in `summary.json`. The original run under
`scene-response/phase-v15/replay/{fixture,aligned}` reused matching
encodings and PNGs from the initial run and decoded the 18 remote
controls per model and schedule separately. The codec and bridge SHA-256
prefixes were `d04a4df9b406` and `bf44094876be`. Recheck with different
weights, packing, native precision, masks, sizes or geometry.
