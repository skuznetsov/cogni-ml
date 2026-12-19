# Single-light estimation from an image latent

This opt-in lab trains a separate source estimator for each frozen VAE. A single
packed latent is the only input at inference. The estimator has no access to
subject IDs, landmarks, masks, reference images, exposure metadata, other light
settings or the scene-response model. It neither edits a photo nor changes
the Studio preview. The experiment asks which lighting cues survive encoding.

## Native inference

```sh
crystal build --release examples/qwen_image21_light_analyze.cr -o /tmp/light-analyze
/tmp/light-analyze "$LAB/models/qwen" qwen "$LAB/z/qwen/n-00.f32"
/tmp/light-analyze "$LAB/models/ideogram" ideogram "$LAB/z/ideogram/obj10-00.f32"
```

Pass one or more 32 × 32 HWC little-endian Float32 files in **decoder** packing.
Qwen uses 64 channels, Ideogram uses 128. Ideogram reference packing has the
same byte count but a different order. A headerless file cannot identify its
packing. The output is one JSON object per file, in argument order.

- `az` and `el` are azimuth and elevation in degrees. The direction from the
  scene to the source is (sin az cos el, sin el, cos az cos el), with positive
  X right and Y up. Positive Z points forward out of the portrait. Object labels
  use the renderer's fixed world axes with a slightly elevated camera.
- `rgb` is relative linear source color normalized to mean one.
- `ev` is log2 of the source energy multiplier at fixed rendering exposure.
  Doubling the energy adds one stop. This is not a measurement in lux.
- `diameter` is the full angular diameter of a disk in degrees. Physical
  diameter and distance are not individually observable here.
- `raw` contains azimuth, elevation, log2(R/G), log2(B/G), EV and
  log2(diameter in degrees). Predictions are not clipped to the training range.

The native model directory needs only `model.json` and `weights.f32`.
Version 1 stores the input means and inverse deviations, row-major W1 and b1,
row-major W2 and b2, then six output means and deviations. The head uses
64 ReLU units. Inference has no external numerical runtime.

## Offline training and evaluation

Use Python 3 with NumPy for fitting and scoring. Keep model assets and data
outside git. The lab root contains `z/{qwen,ideogram}/KEY.f32` and a
`rows.json` array. Example row:

```json
{"key":"n-00","id":"n","kind":"portrait","split":"test","variant":"base",
 "az":18,"el":54,"rgb":[1.1,1.0,0.9],"ev":0.2,"diameter":6}
```

Use disjoint `id` values across train, valid and test. A test row with a
`pair` key names a base test frame with the same settings except diameter.
A stress row names a test frame with the same lighting and a changed surface
(`tint`) or backdrop (`background`). Both kinds, portrait and object, share a
single head within each codec. Specify an optional second root with matching
test portrait keys in `z/CODEC` to measure sensitivity to relief geometry.

```sh
python3 scripts/qwen_image21_train_light_analyzer.py "$LAB" qwen
python3 scripts/qwen_image21_train_light_analyzer.py "$LAB" ideogram
python3 scripts/qwen_image21_evaluate_light_analyzer.py "$LAB" /tmp/light-analyze \
  --alternate "$LAB/relief"
python3 spec/qwen_image21_light_analyzer_spec.py
crystal spec spec/qwen_image21_light_analyzer_spec.cr
```

Training reads only train and validation latents. Each channel contributes
16 block means, 16 block standard deviations, a global mean and deviation,
and mean absolute differences along X and Y. Standardization and the span
of the data are fit on training rows only. Ridge regression initializes 12
positive/negative ReLU units. Another 52 units start with random projections
and zero output weights. Full-batch Adam updates both layers for 180 steps in
the training span. Validation selects the ridge penalty and the neural
checkpoint by standardized six-output MSE. The projection into the training
span folds into W1 on export. The initial ridge estimator remains a control.

Other controls return the mean training target in raw coordinates, omit block
statistics, or permute training targets within each subject. Evaluation checks
the fitting manifest and hashes, rejects duplicate latent contents across
keys, and compares the native predictions with the exported NumPy reference
for every frame before writing `summary.json` and `predictions.json`. The
maximum absolute raw-coordinate discrepancy must be at most 1e-7.
A matched material or backdrop pair measures prediction drift at fixed lighting.
A diameter pair checks the order and magnitude of the change independently
of the average diameter error.

## Scope of the fixtures

The 512 × 512 run uses 160 fitting frames (eight portraits and eight object
scenes), 24 validation frames (two of each), 60 test frames (three of each)
and 24 extra stress frames. Each held-out subject contributes eight sampled
settings plus two size-only changes between 6° and 40°. Multiple observations
of one subject are correlated. The alternate check reuses the same 30 portrait
settings. It adds no independent subjects.

Each fixture varies a single disk light over azimuth −65° to 65°, elevation
−25° to 55°, energy −1 to +1 EV and diameter 5° to 45°. The relative red and
blue channels vary independently over ±0.8 stops against green. Renderers use
different exposure conventions for portraits and objects. Object scenes use
procedural geometry and ray-traced shadows. For negative elevations the floor
receives little or no direct illumination. Portraits use generated base photos
with existing lighting, an approximate facial height field and an added light.
The primary relief can cast an exaggerated shadow from bridge to mouth. The
alternate uses a lower landmark-based bridge and tip and estimates visibility
per disk sample. That comparison changes both geometry and visibility, so it
cannot isolate their individual effects. Neither version is a measured light
stage. Good scores do not establish natural shadows, transfer to real photos,
or reliable estimation under multiple lights.

## Observations on this fixture set

Mean absolute errors, 30 held-out settings per row. Direction is the angle
between 3D vectors. Color is the angle between linear RGB vectors.

| Codec | Family | Direction (°) | Color (°) | Energy (EV) | Diameter (°) |
|---|---|---:|---:|---:|---:|
| Qwen | Portrait | 20.11 | 6.84 | 0.308 | 11.49 |
| Qwen | Object | 21.40 | 6.69 | 0.373 | 7.55 |
| Ideogram | Portrait | 24.61 | 5.89 | 0.396 | 9.28 |
| Ideogram | Object | 18.59 | 7.85 | 0.388 | 6.98 |
| Training mean | Portrait | 37.90 | 10.95 | 0.476 | 12.11 |
| Training mean | Object | 36.70 | 11.99 | 0.495 | 11.95 |

Removing spatial blocks raised direction error to 33.25° and 27.03° for
Qwen portraits and objects, and 39.98° and 31.34° for Ideogram. Shuffling
training labels gave 33.62°–40.13° across the four groups. These controls
support a spatial cue for direction. The neural fit improved Qwen direction
over its ridge initialization (24.81° and 24.99°). Ideogram selected step 1
and did not clearly outperform ridge. On portrait p, Ideogram predicted
negative elevations for all ten settings, with mean direction error 43.8°.

Each head ordered all 12 size comparisons correctly. For the true 34°
increase, mean predicted changes were 4.69° and 10.28° for Qwen portraits
and objects, 13.66° and 15.89° for Ideogram. The absolute sizes remain poorly
calibrated. Changing only the backdrop shifted the predicted color by
12.07°–18.53° across the four groups, more than the mean color errors on
the base tests. A result on a neutral backdrop is a weak guide to an
unknown environment. Treat these figures as fixture-specific, particularly
if the geometry, materials, VAE packing, exposure or identity split changes.

On all 30 paired portraits, changing the relief and visibility shifted direction
predictions by 0.86° for Qwen and 1.23° for Ideogram. On the six portraits
with a backdrop control, this shift was 0.85° and 0.93° versus 12.28° and
10.47° after changing the backdrop alone. These are sensitivities to the
tested interventions. They do not identify which image locations caused
the estimates or show that the networks can reconstruct a nose shadow.
