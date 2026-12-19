# Moving a marked object between two shadow receivers

The [Scene Lab](latent_scene_graph.md) follow-up is an offline falsification
test. Both VAE checkpoints remain frozen. It changes no Studio routes or
editing defaults. The test uses a 192 × 192 view of one scene. It gives the
editor a shadowed source encoding, object and receiver geometry, a known
displacement and a known light. It cannot establish recovery of hidden
jewelry details, geometry estimation from a photo or arbitrary viewpoint
changes.

## What the editor knows

The [fixture](../examples/qwen_image21_marked_scenes.cr) projects a thin
asymmetric pendant with a hole, three distinct colored inlays and an engraved
stripe. A stationary bar and a 20-unit step affect visibility. Each of 13
light rays can be intercepted before reaching the wood or raised slab.
The camera and materials stay fixed. The light stays fixed during each move.

An [offline MLX fit](../scripts/qwen_image21_marked_fit.py) per codec uses
200 **unmarked** poses, a per-site training median and 20 validation poses.
Both networks have the same architecture as the native scene adapter.
The six features are visible face coverage, bevel coverage, bar, slab,
visible illumination and height. For the explicit geometry control, a
separate field records the moving caster's coverage on each receiver.
These fields contain no mark positions or colors. Thus the experiment
supplies the geometry of the shadow and tests its expression through a VAE.
It does not estimate the light or discover the shadow from appearance.
The validation minima over 260 epochs were at 239 for Qwen and 192 for
Ideogram in this run. The test silhouette and decorations are held out.

The [native runner](../examples/qwen_image21_marked_move.cr) takes
12 × 12 × 64 or 12 × 12 × 128 source latents. The [transport
code](../src/ml/models/qwen_image21/studio/marked_transport.cr) produces
four alternatives without an RGB operation or denoising.

* **Shift** backprojects the face tokens. It fills the vacated footprint
  from the median and makes no explicit shadow change.
* **Geometry** also clears the old shadow and carries the source attenuation
  relative to that median, gated by common visibility on the same receiver.
  Where a new surface has no matching source sample it can miss the shadow.
* **Residual** uses the unmarked prediction at B plus the transported
  difference between the observed and predicted face at A.
* **Context** carries observed tokens directly, retaining up to one
  neighboring cell. It suppresses transfer where stationary bar coverage
  differs. The B projection supplies the rest of the changed neighborhood.
  Outside this support the original latent tokens are untouched. Decoder
  outputs can change beyond that boundary.

All variants use bilinear sampling for fractional offsets. The first
three were frozen before revealing the first 12 targets. Context was
designed after seeing those failures. Eight additional placements used
the frozen checkpoints and the same criteria. For each series the
predictions under test were hashed before rendering its target images.
Replaying all 160 outputs with only A, geometric fields, motion metadata
and weights produced identical bytes. Swapping the two encoded sources
t12 and t13 while keeping their identical geometry swapped all outputs
exactly. This checks dependence on observed appearance. The pairs t00/t01
and t12/t13 each share a pose, so counts are descriptive and correlated.

## Results on Apple M2 Max

Each entry counts cases passing **detail / old shadow / both new shadows /
all**. Controls are the stale source and a native round trip of the correct B.

| Method | Qwen first 12 | Ideogram first 12 | Qwen fresh 8 | Ideogram fresh 8 |
| --- | --- | --- | --- | --- |
| Stale | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| Shift | 0 / 0 / 0 / 0 | 8 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 6 / 0 / 0 / 0 |
| Geometry | 0 / 12 / 0 / 0 | 7 / 12 / 3 / 2 | 0 / 8 / 0 / 0 | 5 / 8 / 2 / 2 |
| Residual | 0 / 12 / 0 / 0 | 0 / 12 / 11 / 0 | 0 / 8 / 0 / 0 | 0 / 8 / 6 / 0 |
| Context | 0 / 12 / 4 / 0 | 7 / 12 / 9 / 5 | 0 / 8 / 2 / 0 | 6 / 8 / 6 / 5 |
| Round trip | 12 / 12 / 12 / 12 | 12 / 12 / 12 / 12 | 8 / 8 / 8 / 8 | 8 / 8 / 8 / 8 |

For context on t12–t19, Qwen passed the slab on 7/8 and wood on 3/8.
Ideogram passed the slab on 8/8 and wood on 6/8. Mean residual darkening
at the old shadow was 1.27% and 0.13% respectively. Clearing the old
shadow does not certify restoration of the wood grain. Qwen left color
blotches and distorted the bar even with negligible residual darkening.
In Ideogram t15 the wood received only 27% of the expected attenuation
despite a plausible slab shadow. In t18 both shadows passed but all three
mark centers were missed. No method passed detail on a fractional move.

The [evaluator](../scripts/qwen_image21_marked_score.py) compares RGB
against each codec's decoded B. Three visible marks must have the right
colors, no extra components and centers within 3 px. Mean absolute RGB
error must be at most 0.08 in each of the face, mark, bar, unchanged and
exposed regions. The old-only shadow must retain at most 25% of its
original darkening and meet the same error bound. New shadows require
soft IoU ≥ 0.55 and mean core attenuation ratio 0.65–1.35 on **each**
receiver, against a separately decoded no-cast control. Both receivers
qualified in every case. Correct B is the reference for the primary
scores, so a perfect score there says nothing about VAE fidelity to raw RGB.

A supplementary check projects the mean-centered two-pixel engraving strip
onto the same strip of the raw procedural B. Signed gain is 1 for an exact
copy and 0 for a constant. It was added after inspection, outside the pass
criteria. On the six new grid-aligned moves, Ideogram averaged 0.902 for
context vs 0.933 for the B round trip. Qwen averaged 0.308 vs 0.739.
On the two new fractional moves both context gains were near zero.
These are contrast measurements, not exact reconstruction.

Do not enable this path by default. Next isolate subcell displacement on
fixed-light, shadow-free controls and test phase-aware transport against
bilinear interpolation. Keep Qwen's grid-aligned artifacts as a separate
counterexample. Refresh the measurements on changes to fixture geometry,
transport, evaluator, calibration, weights or codec implementation.

## Reproduce

Use a fresh output directory, a built Metal bridge and local model paths
in QWEN and IDEOGRAM. Python needs MLX, NumPy, SciPy, Pillow and pytest.
The Python executables for fitting and evaluation may differ. Run in Bash
from the repository root.

```bash
set -euo pipefail
: "${QWEN:?}" "${IDEOGRAM:?}"
fit=${FIT_PYTHON:-python3}
score=${SCORE_PYTHON:-python3}
export PYTHONPATH="$PWD/scripts"
export COGNI_IMAGE_VAE_CONV_CONTIGUOUS=1 COGNI_IMAGE_VAE_IMPLICIT_MMA=1
export COGNI_IMAGE_VAE_IMPLICIT_MMA_WIDE=1 COGNI_IMAGE_VAE_IMPLICIT_MMA_32X32=1
lab=$(mktemp -d)
echo "$lab"
link="-fuse-ld=/usr/bin/ld $PWD/build/bridge.o -framework Metal -framework Foundation -lc++"
crystal spec spec/qwen_image21_studio_*_spec.cr spec/qwen_image21_scene_*_spec.cr \
  spec/qwen_image21_marked_transport_spec.cr --link-flags="$link"
"$fit" spec/qwen_image21_marked_fit_spec.py
"$score" -m pytest -q spec/qwen_image21_marked_score_spec.py
crystal build --release examples/qwen_image21_relight_codec.cr --link-flags="$link" -o "$lab/codec"
crystal build --release examples/qwen_image21_marked_scenes.cr -o "$lab/scenes"
crystal build --release examples/qwen_image21_marked_move.cr -o "$lab/move"
for series in initial fresh; do
  d="$lab/$series"
  flag=()
  if [[ $series == fresh ]]; then flag=(--followup); fi
  "$lab/scenes" inputs "$d" "${flag[@]}"
  for m in qwen ideogram; do
    weights=$QWEN
    if [[ $m == ideogram ]]; then weights=$IDEOGRAM; fi
    "$lab/codec" encode "$m" "$weights" 192 "$d/z/$m" "$d"/frames/*.png
    if [[ $series == initial ]]; then
      "$fit" scripts/qwen_image21_marked_fit.py "$d" "$m" --output "$lab/models"
    fi
    "$lab/move" "$d" "$m" "$lab/models"
  done
  test ! -e "$d/oracle"
  shasum -a 256 "$d"/out/*/*.f32 > "$d/predictions.sha"
  "$lab/scenes" oracle "$d" "${flag[@]}"
  for m in qwen ideogram; do
    weights=$QWEN
    if [[ $m == ideogram ]]; then weights=$IDEOGRAM; fi
    "$lab/codec" encode "$m" "$weights" 192 "$d/z/$m" "$d"/oracle/*.png
    "$lab/codec" decode "$m" "$weights" 192 "$d/png/$m" \
      "$d/z/$m"/t[0-9][0-9]_*.f32 "$d/out/$m"/*.f32
    "$score" scripts/qwen_image21_marked_score.py "$d" "$m" > "$d/score-$m.json"
  done
  shasum -a 256 -c "$d/predictions.sha"
done
```
