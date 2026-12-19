# Moving cast shadows in frozen VAE latents

This is an offline experiment. It tests whether moving a sphere can change
the shadow on a separate slab with lighting fixed. The predictor edits decoder
latents. The Crystal/Metal codecs are frozen. MLX fits the predictors. Only the
fixture generator and scorer use rendered pixels. Studio is unchanged.

## What is known

Each 192 × 192 orthographic scene has two poses. A sphere moves at constant
height, with a mostly vertical displacement. A slab, its material, the table,
the camera and the light stay fixed. Independent streams from seed 210121
produce 96 training, 12 validation and 20 test pairs. Each pose has a clean
render and a render adding occlusion of the slab by the sphere, sampled
with 49 incident directions. The table does not receive the sphere shadow.
Masks are for evaluation only. A few footprints clip slightly against the slab.

The input is the clean 12 × 12 latent grid and a **known** projected light
offset. The latter encodes a light slope times a fixed 65-unit height.
The network never receives the center, radius, pose ID or shadow map.
It learns the residual between the clean and shadowed encodings. Four
attention heads look upstream, near the projected ray, using a fixed Gaussian
prior and learned content gates. The control uses the same architecture,
training, light inputs and initialization with its prior centered locally.
The prior supplies most of the geometry. This does not recover arbitrary
depth, separate a baked-in shadow, or solve multi-source relighting.

For each codec, train each variant for 720 updates of six pairs (seed 8461).
Minimize standardized residual MSE plus half the MSE on within-pair changes.
Keep the checkpoint with the lowest validation relative latent RMSE.
Compute each test response independently. The stale control applies the other
pose's predicted residual to current geometry. The isolation test holds the
seven receiver-side token columns byte-identical across poses, allowing
only the five sphere-side columns to change. Decode the isolated clean
grid again for the darkness baseline.

## Reproduction

Use a fresh absolute ROOT and the QWEN, IDEOGRAM and EVAL_PY settings from
[yale_relight.md](yale_relight.md). Build CODEC from the same Crystal example.
Use Python with MLX and NumPy for fitting, and EVAL_PY with NumPy, Pillow
and pytest for fixtures, scoring and tests. Run from the repository root.

```bash
set -eu
export COGNI_IMAGE_VAE_CONV_CONTIGUOUS=1 COGNI_IMAGE_VAE_IMPLICIT_MMA=1
export COGNI_IMAGE_VAE_IMPLICIT_MMA_WIDE=1 COGNI_IMAGE_VAE_IMPLICIT_MMA_32X32=1
"$EVAL_PY" -m pytest -q spec/qwen_image21_cast_{scenes,score}_spec.py
python3 spec/qwen_image21_cast_model_spec.py
python3 spec/qwen_image21_light_channels_spec.py
"$EVAL_PY" scripts/qwen_image21_cast_scenes.py "$ROOT"
mkdir -p "$ROOT/isolated"
ln -s "$ROOT/rows.json" "$ROOT/isolated/rows.json"
ln -s "$ROOT/masks" "$ROOT/isolated/masks"
for m in qwen ideogram; do
  if [ "$m" = qwen ]; then w="$QWEN"; else w="$IDEOGRAM"; fi
  base="$ROOT/runs/$m"
  iso="$ROOT/isolated/runs/$m"
  "$CODEC" encode "$m" "$w" 192 "$ROOT/z/$m" "$ROOT"/frames/*.png
  python3 scripts/qwen_image21_cast_model.py "$ROOT" "$m"
  python3 scripts/qwen_image21_cast_model.py "$ROOT" "$m" --predict
  python3 scripts/qwen_image21_cast_model.py "$ROOT" "$m" --predict --isolate
  "$CODEC" decode "$m" "$w" 192 "$base/png" "$ROOT/z/$m"/e*.f32 "$base"/z/*.f32
  "$CODEC" decode "$m" "$w" 192 "$iso/png" "$ROOT/z/$m"/e*_lit.f32 "$iso"/z/*.f32
  for dir in "$ROOT" "$ROOT/isolated"; do
    "$EVAL_PY" scripts/qwen_image21_cast_score.py "$dir" "$m" > "$dir/runs/$m/scores.json"
  done
done
```

The paired gate in [the scorer](../scripts/qwen_image21_cast_score.py) requires
both reliable centers within 10 px, a positive motion dot product and a
motion vector error of at most 12 px. It also checks contrast, darkening of
the new core, clearance of the old core and RGB MAE at most 0.035 on the
clear slab. It does not require pixel identity. Missing centers fail and are
excluded from means, so check counts. The experiment required at least 16/20
complete pairs per codec and improvement over both controls.

## Channel diagnostics

Use YALE_ROOT from the existing [Yale experiment](yale_relight.md), with
its manifest and both encoded caches. The probe uses all 30 shared directions
per identity, including the six held-out identities. It fits ridge regressions
on 3 × 3 spatial means, selecting the penalty by validation error. R² uses
azimuth and elevation scaled by 60 and 45 degrees against the train mean.
Channel indices are zero-based in decoder packing.

```bash
probe=scripts/qwen_image21_light_channels.py
python3 "$probe" yale "$YALE_ROOT" --output "$ROOT/channels/yale.json"
for m in qwen ideogram; do
  if [ "$m" = qwen ]; then w="$QWEN"; else w="$IDEOGRAM"; fi
  out="$ROOT/channels/cast/$m"
  python3 "$probe" cast "$ROOT" "$m"
  "$CODEC" decode "$m" "$w" 192 "$out/png" "$out"/z/*.f32
  "$EVAL_PY" "$probe" score "$ROOT" "$m"
done
```

The *oracle* experiment substitutes target latent values for selected
channels on the first eight test pairs. The *prediction* experiment uses
all 20 pairs and projects the same learned response onto eight original
axes or one or eight linear combinations. Axes use training mean squared
shadow changes divided by clean channel variance. Mixtures use the leading
eigenvectors of the **uncentered** training delta Gram matrix, shared across
tokens. The zero response remains zero. Test target deltas are used for
diagnostic energy accounting and oracle substitutions only. The projection
is post hoc. It does not reduce the cost of the current network.

## Observed at seed 8461

| Metric | Qwen Image 2.1 | Ideogram 4.6 Dev |
| --- | ---: | ---: |
| Global / local / stale pairs passing | 20 / 4 / 0 | 20 / 1 / 0 |
| Global motion vector error, mean px | 0.890 | 0.894 |
| Isolated global / local pairs passing | 20 / 0 | 20 / 1 |
| Isolated global motion error, mean px | 0.916 | 0.890 |
| Global contrast relative to decoded target | 94.4% | 95.8% |
| Clear slab RGB MAE, global | 0.00731 | 0.00645 |
| Eight original axes, contrast / passing | 28.1% / 0 | 12.0% / 0 |
| One mixture, contrast / passing | 36.9% / 0 | 60.2% / 2 |
| Eight mixtures, contrast / passing | 90.6% / 20 | 90.1% / 20 |
| Yale R², all / refit without top eight | 0.9126 / 0.9111 | 0.9132 / 0.9130 |

The global and local comparison was specified before training. Isolation and
channel projections are follow-up diagnostics on the same held-out scenes.
They do not constitute an independent replication. A second fit with the
same seed on the same machine reproduced all four selected weights and both
prediction sets byte for byte. Recheck after changes to fixtures, packing,
codec, estimator, split, scoring thresholds or runtime. All generated data,
checkpoints, photographs and galleries remain outside version control.
