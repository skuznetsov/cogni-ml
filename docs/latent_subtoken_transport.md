# Subtoken transport of the marked pendant

Offline experiment on the [marked scene](latent_marked_move.md) starting at
`71dc56c4`. Both frozen VAEs ran through the native Crystal/Metal codec at
192 × 192 on M2 Max. The small transport networks use MLX offline. No
denoising, pixel compositing, Studio integration or model weight changes.

## Fractional motion

The same asymmetric plate, piercing, three inlays and engraved stripe move
over a constant plane with no occlusion or cast shadow. This isolates motion
of the latent field. The model receives the source encoding and one signed
axis displacement. It has no target, masks, per-object coordinates or RGB.
The boundary extends the nearest latent cell. This translates the field,
so it is only an object motion test on this stationary, uniform background.

[Calibration](../examples/qwen_image21_phase_train.cr) used 72 training and
eight disjoint validation identities with nine phases each. Tiles have
random inlays, rims and hatching. The pendant was excluded. For each axis
the 5 source positions yield 20 ordered nonidentity pairs per identity.
The [networks](../scripts/qwen_image21_phase_fit.py) lift each cell with
a local depthwise convolution and channel mixing, shift ordered subcells
across cell boundaries, then learn a correction to linear interpolation.
The loss is standardized latent MSE excluding a 16 px border. Each axis
has separate weights. Integer cells bypass the network.

Qwen uses a 12 × 12 × 64 lattice at stride 16. Ideogram's packed
12 × 12 × 128 tokens contain four 32-channel samples. We invert the
slot-specific affine normalization from the native packer and work at
24 × 24, stride 8, then repack. Thus the ±8 px moves need no inference.
Normalization statistics come from training only. Selection used mean
validation MSE in the same **packed**, unstandardized interior for every
candidate, including exact lattice shifts. All 160 pairs per axis count.

| Candidate | Qwen MSE | Ideogram MSE |
|---|---:|---:|
| Linear, packed stride 16 | .08570 | .24833 |
| Linear, native stride | .08570 | .11070 |
| Packed, width 192, 60 epochs | .03007 | .10741 |
| Packed, width 320, 160 epochs, bias-free correction | .05242 | .13448 |
| Packed, width 320, 160 epochs | .06148 | .17255 |
| Selected native stride | .02952 | .03835 |

The packed fits used LR .002 and batch 32. The selected fits used LR .001.
Qwen used width 192, 1,440 pairs per axis, 160 epochs, batch 32, selected
epochs 157/160. Ideogram used width 96, 1,334 noninteger pairs per axis,
90 epochs, batch 24, selected epochs 90/87. The schedules and capacities
also changed, so these runs cannot isolate the effect of width.

### Held-out results

Motion from (85,86) by +1 through +15 px along X and Y gives 30 correlated
observations on one pendant. Nine controls are separate. We hashed all 156
blind output tensors before rendering the target frames and replayed them
byte-for-byte from source latents and offsets only. Zero displacement also
reproduced the decoded source PNG bytes for each codec.

[Scoring](../scripts/qwen_image21_phase_score.py) uses RGB MAE in [0,1]
against the codec's target round trip. Detail requires exactly three marks
with correct colors, centers within 3 px, IoU ≥ .55 per color versus the
raw reference, and both mark and object MAE ≤ .08. Engraving requires a
signed contrast projection of .5–1.5 against the original 2 × 26 px stripe
and stripe MAE ≤ .08. Projection 1 means matching amplitude along the raw
pattern, without guaranteeing equal pixels. Both target round trips pass
both tests 30/30. Their mean engraving gains are .894 and .740.

| Codec / method | Mark MAE | Object MAE | Stripe MAE | Gain | Detail | Engraving | Both |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen linear | .1974 | .1821 | .1765 | −.011 | 0 | 0 | 0 |
| Qwen learned | .1435 | .1286 | .1889 | .091 | 0 | 0 | 0 |
| Ideogram linear at 8 px | .1148 | .1381 | .1717 | .082 | 2 | 2 | 2 |
| Ideogram learned | .0378 | .0415 | .1260 | .250 | 29 | 4 | 4 |

Ideogram passes both at X+7, X+8, Y+8 and X+15. The two 8 px cases are
exact cell shifts. X+12 produces an extra green component. Excluding exact
8 px bypasses leaves 27/28 for detail and 2/28 for both. Qwen finds 67/90
mark centers versus 36/90 for interpolation, with 75 unmatched components.
Its unchanged-region MAE rises from .00275 to .00864. Lower latent error
does not establish accurate decoding. Both codecs pass the two central
+16 px controls. Qwen fails the joint test on both +80 px flat controls
near a boundary. Ideogram passes both.

Two follow-ups used frozen weights. Color permutations at +5 X and −11 Y
from a fresh position (103,107) passed detail 4/4 on Ideogram and 0/4 on
Qwen. Neither passed engraving. An assisted test supplies perfect unmarked
bases A0 and B0 and computes B0 + F(A) − F(A0) in latent space. Qwen's
unchanged-region error falls to .00127 but detail stays 0/30. Ideogram
reaches 30/30 detail. Joint counts stay 0/30 and 4/30.

## Why whole-token Qwen moves broke

The [diagnostic](../scripts/qwen_image21_phase_probe.py) uses the **correct
marked target** in four prior +80 px scenes (t00/01/12/13). Replacing only
its face cells with exactly shifted source cells yields mark MAE .1044 for
Qwen and .0109 for Ideogram. Including a one-cell halo gives .0353 and
.0113. Replacing just the surrounding strip while retaining the target
face gives .0884 and .0198. A wider five-row copy contaminates unrelated
pixels. The translated paired color difference has central cosine .989
and .997 on the two Qwen pairs. Replacing colors via a central difference
on the known destination gives .0115 versus .1045 for absolute replacement.
This identifies context dependence. It does not localize a decoder layer.

A separate [native experiment](../examples/qwen_image21_marked_move.cr)
uses all 14 prior aligned moves. A0 and B0 are either the old adapter's
predictions or actual encodings of **undecorated** scenes with correct
geometry, background, lighting and shadows. The two color permutations
give identical blank encodings. Only A contains marks and engraving.
We transport A − A0 by an integer offset, with no wrapping. The old gate
retains the source outside changed support. The next three rows use a
complete destination B0 with different support for the transported detail.

| Unmarked base and support | Qwen mark MAE | Ideogram mark MAE | Qwen strict joint | Ideogram strict joint |
|---|---:|---:|---:|---:|
| Predicted, old gate | .1920 | .1086 | 0/14 | 0/14 |
| Predicted, full difference | .1686 | .1073 | 0/14 | 0/14 |
| Exact, old gate | .1037 | .0091 | 0/14 | 12/14 |
| Exact, complete B0 + face gate | .0423 | .0083 | 1/14 | 14/14 |
| Exact, complete B0 + one-cell halo | .0243 | .0077 | 8/14 | 14/14 |
| Exact, complete B0 + full difference | .0239 | .0075 | 8/14 | 14/14 |

With a halo both codecs pass all 14 older detail and shadow tests.
The stricter stripe criterion exposes six Qwen failures. These are
controlled upper bounds with supplied shadows. Accurate base prediction,
coherent context and detail support each matter. Widening support alone
with a predicted base fails. A one-cell halo is a promising bound for
this fixture, with no guarantee for real photographs or local decoding.
Keep this out of Studio defaults. The [decoder-supervision follow-up](latent_phase_decoder.md)
measures the gap between validation loss and visible stripe recovery.
Repeat on changes to codecs, weights, geometry, sampling or thresholds.

## Reproduction

Use Bash, the environment and native codec build from the
[original experiment](latent_marked_move.md#reproduce). Set `codec` to
that executable. Set `fit` and `score` to Python interpreters with MLX
and NumPy, and with SciPy, Pillow, NumPy and pytest respectively.

```bash
set -euo pipefail
export PYTHONPATH="$PWD/scripts"
v=$(mktemp -d)
echo "$v"
crystal build --release examples/qwen_image21_phase_train.cr -o "$v/tiles"
crystal build --release examples/qwen_image21_marked_scenes.cr -o "$v/scenes"
crystal build --release examples/qwen_image21_marked_move.cr -o "$v/move"
"$v/tiles" "$v/cal"
"$v/tiles" --ideogram-affine > "$v/cal/affine.json"
run_codec() {
  local mode=$1 m=$2 weights=$QWEN dest=$3
  if [[ $m == ideogram ]]; then weights=$IDEOGRAM; fi
  shift 3
  "$codec" "$mode" "$m" "$weights" 192 "$dest" "$@"
}
net=scripts/qwen_image21_phase_fit.py
for m in qwen ideogram; do
  for pair in 01 23 45 67; do
    run_codec encode "$m" "$v/cal/z/$m" "$v/cal"/c0[$pair][0-9]_*.png
  done
  args=()
  if [[ $m == ideogram ]]; then args=(--width 96 --epochs 90 --batch 24); fi
  "$fit" "$net" fit "$v/cal" "$v/models" "$m" "${args[@]}"
  "$fit" "$net" validate "$v/cal" "$v/models" "$m"
done
for suite in phase color-check; do
  t="$v/$suite"
  "$v/scenes" inputs "$t" "--$suite"
  for m in qwen ideogram; do
    run_codec encode "$m" "$t/z/$m" "$t"/frames/*.png
    "$fit" "$net" predict "$t" "$v/models" "$m"
  done
  test ! -e "$t/oracle"
  shasum -a 256 "$t"/out/*/*.f32 > "$t/freeze.sha"
  "$v/scenes" oracle "$t" "--$suite"
  for m in qwen ideogram; do
    run_codec encode "$m" "$t/z/$m" "$t"/oracle/*.png
    run_codec decode "$m" "$t/png/$m" "$t/z/$m"/*.f32 "$t/out/$m"/*.f32
    "$score" scripts/qwen_image21_phase_score.py "$t" "$m" --methods stale bilinear learned > "$t/$m.json"
  done
  shasum -a 256 -c "$t/freeze.sha"
done
"$fit" spec/qwen_image21_phase_fit_spec.py
"$score" -m pytest -q spec/qwen_image21_{phase_probe,phase_score,marked_score}_spec.py
crystal spec spec/qwen_image21_marked_transport_spec.cr
```

For the diagnostic controls, set `prior` to the original lab with
`initial`, `fresh` and `models`. Use the same Bash session.

```bash
mkdir "$v/prior"
ln -s "$prior/initial" "$v/prior/data"
ln -s "$prior/fresh" "$v/prior/fresh"
"$v/scenes" bases "$v/bases"
"$v/scenes" bases "$v/planes" --phase
probe=scripts/qwen_image21_phase_probe.py
for m in qwen ideogram; do
  run_codec encode "$m" "$v/planes/z/$m" "$v"/planes/*.png
  "$fit" "$net" predict "$v/phase" "$v/models" "$m" --blank "$v/planes"
  run_codec decode "$m" "$v/phase/png/$m" "$v/phase/out/$m"/*_assisted.f32
  "$score" scripts/qwen_image21_phase_score.py "$v/phase" "$m" --methods assisted > "$v/assisted-$m.json"
  "$score" "$probe" prepare "$v/prior" "$v/probe/$m" "$m"
  run_codec decode "$m" "$v/probe/$m/png" "$v/probe/$m"/*.f32
  "$score" "$probe" score "$v/prior" "$v/probe/$m" "$m" > "$v/probe-$m.json"
  run_codec encode "$m" "$v/bases/z/$m" "$v"/bases/*.png
  for series in data fresh; do
    "$v/move" "$v/prior/$series" "$m" "$prior/models" "$v/bases"
  done
  run_codec decode "$m" "$v/bases/png/$m" "$v/bases/out/$m"/*.f32
  "$score" "$probe" bases "$v/prior" "$v/bases" "$m" > "$v/base-$m.json"
done
```
