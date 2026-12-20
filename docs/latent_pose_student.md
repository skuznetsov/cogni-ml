# Direct pose prediction from an immutable VAE latent

This is an offline experiment on isolated synthetic pendants at 192 × 192.
Studio behavior is unchanged. A user supplies an exact pivot, displacement and
in-plane clockwise quarter turn. There is no learned pose estimation, 3D
reconstruction, shadow transport or background repair in this experiment.

## Question and controls

The [previous study](latent_phase_transfer.md) established feasibility with
a target-dependent solver. Here a small network predicts B directly from
A in one pass. The goal was to beat the earlier two-axis Student on matching
diagonals and retain the signed engraving when the rest of the pendant stays
fixed. The earlier Student has no rotation path.

[The fixture](../examples/qwen_image21_pose_pairs.cr) varies the outline,
finish, marks and engraving phase on a constant plane. The engraving is a
two by 26 pixel strip with a four pixel period. The opening and strip have
fixed local coordinates. Train, validation and test have disjoint identities.
There are 64 training designs and eight validation designs. The eight test
inputs comprise six new designs and two copies of designs 72 and 73 with only
the engraved contrast reversed. Four poses per input give 32 correlated
observations per codec. Neither these poses nor the counterfactual comparisons
are independent samples of real jewelry.

* The primary schedule uses (-7, -11), (+9, +5), a pure 90° turn and
  90° followed by (+11, +11). The first two shifts are congruent modulo 16.
* The follow-up uses (-3, +12), (+14, -6), (+1, -1) and 90° followed by
  (-5, +14). It holds weights and inputs fixed and varies subcell phase.
  Keep its results separate since the same eight inputs recur.

We froze predictions and SHA-256 digests for both codecs before generating
each set of test targets. An independent integer rotation and translation
of A matched every raw B byte in all 288 train/validation and 64 test pairs.
The twin differences were confined to the 52-pixel strip.

## Model

[The Student](../scripts/qwen_image21_pose_student.py) normalizes on training
frames only. Qwen has 64 channels at stride 16. Ideogram's packed tokens are
unpacked to 32 channels at stride 8 using the codec's affine constants.
Four residual blocks mix local depthwise convolution and channel projections.
Two subpixel reshapes lift an object window to a learned 128 × 128 × 8
field. Integer pull indices apply the supplied rigid transform to the field
using pixel centers. The reverse reshapes and projections predict a normalized
latent patch. Inference needs only the original latent, transform and fitted
parameters. It uses no RGB, masks, target features, solver or denoiser.

The 8 × 8 packed target patch replaces 64 of 144 packed tokens. The other
80 are byte-identical to A. The zero-motion path copies A exactly. Global
decoder dependencies can still change output pixels outside the patch.

The first stage uses 20 ordered pairs among five views per training identity
(1,280 pairs), latent MSE and an auxiliary RGB head on the hidden field.
Validation uses the 32 original-to-destination pairs. AdamW with seed 193
selected epochs 39 and 40 of 40 for Qwen and Ideogram. Training took 29.4
and 31.1 seconds respectively. [Fine-tuning](../scripts/qwen_image21_pose_tune.py)
backpropagates through each frozen differentiable MLX decoder on 256 training
pairs with weighted color, slope, latent and applicable alpha losses.
Only training and validation use target-local loss weights. Validation at
step 0 and every 64 updates uses one fixed pose per validation identity
(index modulo four). Both selected update 256, after 63.7 and 42.7 seconds.
Native Metal decoding provides all reported test PNGs.

## Primary results on M2 Max

All three marks must each have a detected center within three pixels, with
no extras. The stricter detail test also requires at least .55 IoU for
each mark and at most .08 RGB MAE on both marks and object against native
B. The engraving test requires legacy signed gain in [.5, 1.5] against raw
B and at most .08 strip MAE against native B. Errors are on a unit scale.

| Codec and pose | Cases | All marks | Strict detail | Engraving | Object MAE vs native B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen diagonal | 16 | 0 | 0 | 0 | .0637 |
| Qwen 90° | 8 | 0 | 0 | 0 | .0638 |
| Qwen 90° and offset | 8 | 0 | 0 | 0 | .0617 |
| Ideogram diagonal | 16 | 16 | 16 | 0 | .0216 |
| Ideogram 90° | 8 | 8 | 8 | 0 | .0211 |
| Ideogram 90° and offset | 8 | 8 | 7 | 0 | .0224 |

The smallest blue mark failed detection on all 32 tuned Qwen results.
Red and green centers matched in 27 and 24. Ideogram's only strict detail
failure was the blue IoU of .488 on p077_d3. Omitting the contrast twins
gives 0/24 and 23/24 strict passes. On the same diagonals the previous
Student passed strict detail 0/16 and 13/16, and engraving 0/16 for each.
Its native object errors were .0631 and .0245.

Tuning improved Ideogram strict detail from 26 to 31, but reduced mean
signed engraving gain from .171 to .129. The earlier two-axis Student
retained .290 on diagonals versus .155 with the tuned direct path.
Qwen alpha coverage (all pixels at least 240/255) rose from 14 to 30
frames while its blue detection count fell from 10 to zero. Ideogram
outputs RGB with a synthetic opaque alpha. Mean opening IoU of the central
background-colored component was .126 and .525 versus .847 and .709 for
native B. The old gold threshold rejected 8/32 raw targets themselves,
so the legacy combined score is unsuitable here. Outside an eight-pixel
halo around both object footprints, mean RGB differences from decoded A
were .742 and 1.071 byte levels.

## Where the engraved contrast disappears

A raw image can fail the native strip error limit. Raw B itself passes the
mixed engraving test 27/32 and 9/32 times. As an independent control,
least squares fits the four-pixel carrier with DC and linear trend removed
in the object's own frame. The signed gain of every tuned output is below
.5. All 32 native targets pass both tests for each codec. A native target
is the VAE round trip of separately rendered B, an upper control that
requires knowing B.

For each pair of twins subtract their responses at the same pose. Report
the projection of this difference onto the expected difference, divided
by the expected squared norm. Exact matching gives 1 and inversion gives
−1. RGB columns use complex luminance carriers relative to the raw
difference. The latent column compares normalized predicted patches to
independently encoded B patches, before decoding. The scales differ.

| Codec | Decoded A vs raw A | Decoded B vs raw B | Predicted latent vs encoded B | Decoded prediction vs raw B |
| --- | ---: | ---: | ---: | ---: |
| Qwen | .724 | .763 | .002 | .006 |
| Ideogram | .791 | .667 | .179 | .117 |

These are means over two twin pairs and four poses per pair. The native
source retains measurable contrast. The predicted difference has little
projection onto the independently encoded target difference. A later
[Qwen intervention](latent_pose_optimizer.md#counterexample-to-a-latent-alignment-diagnostic)
showed that even orthogonal changes can recover the engraved contrast.
Judge fidelity by decoded responses. No version qualifies for faithful
product editing. A useful next
experiment is to supervise paired contrast differences during training
and withhold entire patterns and strip locations for evaluation.

## Timing and repeatability

Each pose has a warmup and 21 timed calls including index construction,
materialization and host patch insertion. The table pools 672 direct calls
per codec. The diagonal comparison pools 336 calls per method, excluding
the old method's one-time source preparation. Native times cover 32
separate latent file reads, full decodes and PNG writes per codec in a
warm process. They exclude initial encoding and UI work.

| Codec | Direct p50 / p95 ms | Direct vs previous diagonal p50 ms | Native decode and PNG p50 / p95 ms |
| --- | ---: | ---: | ---: |
| Qwen | .697 / 1.533 | .701 vs 2.902 | 563.1 / 745.8 |
| Ideogram | .819 / 2.550 | .806 vs 3.294 | 308.1 / 442.1 |

A separate replay without the prior model reproduced all 128 base and
tuned primary latents bytewise. Native repeat decodes for all four p072
poses per codec reproduced eight PNGs bytewise. These timings describe
the offline harness on one host. Only the latent prediction ran in under
one millisecond at the median.

## Follow-up under different subcell phases

The tuned networks repeated the primary counts on 32 additional poses
per codec. Ideogram passed strict detail on all 24 diagonals and seven
of eight shifted turns. The same design, p077, missed on blue IoU (.526).
The prior Student passed 14/24 strict diagonals here. Qwen passed no
strict cases. Neither tuned network passed engraving. The untuned Ideogram
network passed it 5/32 times in this series, another warning against
selecting a model by mean color error. The latent twin projections were
.036 and .187 for Qwen and Ideogram. The follow-up p50s were .640 and
.744 ms for prediction, 540.3 and 292.0 ms for decode plus file I/O.

## Reproduction

Use a fresh external WORK directory. Set QWEN and IDEOGRAM to the codec
weight paths, PARENT to the axis predictor root containing
`ideogram/norm.npz` and MODELS to the previous [phase Student](latent_phase_canonical.md)
root. The previous predictors serve only the prior arm. Standalone
training requires the Ideogram affine packing constants in that NPZ.
Use the project's Metal bridge and a Python environment with MLX, NumPy,
SciPy, Pillow and pytest. The measured build used MLX 0.30.0 on M2 Max.

```bash
set -euo pipefail
export REPO="$PWD" PYTHONPATH="$PWD/scripts"
export COGNI_IMAGE_VAE_CONV_CONTIGUOUS=1 COGNI_IMAGE_VAE_IMPLICIT_MMA=1
export COGNI_IMAGE_VAE_IMPLICIT_MMA_WIDE=1
python3 -m pytest -q -p no:cacheprovider spec/qwen_image21_{phase,pose}*_spec.py
link="-fuse-ld=/usr/bin/ld $PWD/build/bridge.o -framework Metal -framework Foundation -lc++"
crystal build --release examples/qwen_image21_relight_codec.cr --link-flags="$link" -o "$WORK/codec"
crystal build examples/qwen_image21_pose_pairs.cr -o "$WORK/fixture"
cd "$WORK"
./fixture train train
weights() {
  if [[ $1 == qwen ]]; then echo "$QWEN"; else echo "$IDEOGRAM"; fi
}
for m in qwen ideogram; do
  ./codec encode "$m" "$(weights "$m")" 192 "train/z/$m" train/frames/*.png train/oracle/*.png
  python3 "$REPO/scripts/qwen_image21_pose_student.py" train "$m/model" "$m" --norm "$PARENT/$m/norm.npz"
  python3 "$REPO/scripts/qwen_image21_pose_tune.py" train "$m/model" "$m/tuned" "$m" "$(weights "$m")"
done
for series in primary stress; do
  flag=()
  if [[ $series == stress ]]; then flag=(--stress); fi
  mkdir "$series"
  ./fixture test "$series/test" "${flag[@]}"
  for m in qwen ideogram; do
    d="$series/$m"
    mkdir "$d"
    ln -s "$WORK/$m/tuned" "$d/tuned"
    ./codec encode "$m" "$(weights "$m")" 192 "$series/test/z/$m" "$series/test/frames/"*.png
    python3 "$REPO/scripts/qwen_image21_pose_replay.py" "$series/test" "$d/z" \
      "$d/tuned" "$m/model" "$m" --prior "$PARENT" "$MODELS" "$(weights "$m")" --repeat 21
    shasum -a 256 "$d/z/"*.f32 "$d/z/timing.jsonl" "$m/"{model,tuned}/*.{safetensors,npz} > "$d/locked.sha"
  done
  ./fixture oracle "$series/truth" "${flag[@]}"
  for m in qwen ideogram; do
    d="$series/$m"
    ./codec encode "$m" "$(weights "$m")" 192 "$d/target" "$series/truth/oracle/"*.png
    ./codec decode "$m" "$(weights "$m")" 192 "$d/png" "$series/test/z/$m/"*.f32 \
      "$d/z/"*_direct.f32 "$d/z/"*_prior.f32 "$d/z/"*_base.f32 "$d/target/"*.f32 > "$d/decode.log"
    shasum -a 256 -c "$d/locked.sha"
    python3 "$REPO/scripts/qwen_image21_pose_audit.py" "$series/test" "$series/truth" \
      "$d/png" "$d/score.json" --arms direct base --diagonal-arms prior
    python3 "$REPO/scripts/qwen_image21_pose_report.py" "$series/test" "$d" "$m" > "$d/report.json"
  done
done
```

To omit the comparison arm, remove the three-value `--prior` option, the
prior glob and `--diagonal-arms prior`. Keep each schedule in a separate
directory because their pose keys coincide. Re-run the tests and both
schedules after any fixture, model, codec, support or scoring change.
