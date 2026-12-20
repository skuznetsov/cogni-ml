# Object memory across two real clips

A local, offline test on the same physical figure and carton in two recordings.
The test measures recovery of an aligned object crop when the future image is
unavailable. Camera registration, the object identity, a visibility flag and
the desired view are supplied. Studio behavior and both VAEs are unchanged.

## Split and controls

- IMG_6322 → IMG_6321 and then IMG_6321 → IMG_6322. Reset network weights,
  optimizer and normalization for each codec and direction. No source data
  are committed. The annotation index is the zero-based decoded frame number
  divided by 15, about two samples per second. Two clips of the same objects
  do not measure transfer to unseen objects.
- 86 helmet-centered squares and 64 quadrilaterals of the same Drug Facts
  panel, from full 2160 × 3840 frames. Rectification uses 720 × 1280
  annotations, cubic sampling at 384 and area reduction to 192. Each native
  Metal codec produces a 12 × 12 grid (64 or 128 channels). No denoiser,
  output compositing or pixel cleanup. The panel is already upright. The
  network does not learn its perspective transformation.
- At test time input A is an earlier clear view, B is a later observation
  that can be occluded, C is the withheld target. The two codes, coordinates
  in the crop, object class, visibility of B, approximate yaw or panel edge
  angle, scale and shape cues drive a four-convolution residual network.
  Only geometry from C is available during prediction. Target pixels and
  codes are never fed to the predictor. Pose and hidden-box locations are
  approximate, supplied from video inspection.
- The skip path copies A when B is unreliable, otherwise the closest yaw
  for the ninja or B for the carton. The network learns a scalar per-cell
  mixture adjustment and a channel residual. Width 80, 132,625 parameters
  for Qwen and 148,049 for Ideogram. Train on 640 stratified triplets drawn
  with replacement, 480 AdamW steps of 16, then 32 single-example steps
  through the frozen MLX decoder with RGB, gradient and latent losses.
  Native Metal decoding is used for all reported scores. Source clips 22
  and 21 contributed 589 and 549 distinct triplets from 80 and 61 crops
  respectively. The original fits took 10.35 and 10.00 s for Qwen, 6.91
  and 6.55 s for Ideogram, excluding preprocessing, native codecs and OCR.
- Copy uses the unmodified skip. Off substitutes B for A, keeping geometry
  and flags fixed. This is an input ablation and can be out of distribution.
  Hold changes only the requested yaw to B's yaw while keeping the same
  skip choice. Native encodes and decodes the actual C, providing a
  reconstruction control unavailable to the predictor.

The fixed event list lives in [video_data](../scripts/qwen_image21_video_data.py).
There are seven ninja and six carton cases. Clip 21 includes the figure
covering the text and a hand covering both objects. Clip 22 includes a carton
covering the torso, a back view and a return to the front. The printed panel
leaves the frame in clip 22. That return is distinct from physical occlusion.
The two-input model sees no intervening video between its sampled views.

## What survived

Averages below are over cases, with equal weights for helmet, sword and
hand/forearm rectangles marked on C for scoring only. Report RGB MAE in
byte units and contour F1 using Canny edges within two pixels. These measure
spatial alignment as well as content. A textured wrong image can score well
on F1, a blurred one on MAE. Neither demonstrates correct 3D shape.

| Train → test | Codec | Cases | Native F1 | Copy F1 | Net F1 | Off F1 | Copy MAE | Net MAE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 22 → 21 | Qwen | 3 | .964 | .487 | .534 | .494 | 46.11 | 42.25 |
| 21 → 22 | Qwen | 4 | .985 | .384 | .411 | .471 | 52.23 | 55.55 |
| 22 → 21 | Ideogram | 3 | .976 | .478 | .371 | .453 | 46.34 | 37.48 |
| 21 → 22 | Ideogram | 4 | .983 | .381 | .310 | .342 | 52.47 | 54.09 |

In the hand case, the outlines of the figure survive amid ghosting from the
occluder. In the back case (22, indices 60 → 66 → 72), the extended arm
remains near the previous orientation and the sloping sword hilt is lost.
The four held-yaw comparisons are front, left, back and profile. The true
requested yaw improved local MAE over Hold in 2/4 Qwen and 1/4 Ideogram
cases. In particular, 21 lacks a rear view for training. A response to yaw
does not establish an accurate rotation.

Vision OCR, English with language correction off, counts an exact normalized
Drug Facts heading near the top. The second metric counts distinct matches
per crop out of 17 predefined smaller label words also recognized in C.
There were 51 such word/crop pairs, including only one in the oblique view
and zero upon reentry. This is a readability check, not character accuracy.
OCR can misread even a clear input at high confidence. The same physical
words recur in both clips.

| Train → test | Codec | Native | Copy | Net | Off | Rank two | Rank history |
|---|---|---:|---:|---:|---:|---:|---:|
| 22 → 21 | Qwen | 22/37 | 19/37 | 0/37 | 0/37 | 19/37 | 25/37 |
| 21 → 22 | Qwen | 10/14 | 2/14 | 0/14 | 1/14 | 11/14 | 11/14 |
| 22 → 21 | Ideogram | 27/37 | 23/37 | 0/37 | 1/37 | 23/37 | 25/37 |
| 21 → 22 | Ideogram | 13/14 | 6/14 | 1/14 | 1/14 | 12/14 | 13/14 |

The heading survived all six native reconstructions and all copies for both
codecs. Net recovered 2/6 Qwen and 3/6 Ideogram, neither recovered it in
the two full occlusions. In the blocked case, copy → net whole-crop MAE
fell from 32.3 to 21.6 and 33.7 to 20.2 while both lost all 11 small words.

## Follow-up and decision

After seeing the failures, fit a separate ridge regressor on clear panels of
the training clip. The training label is the count of recognized dictionary
words plus two for a correct heading on the native reconstruction. At query
time the score uses only per-channel spatial contrast, first and second
differences of past registered latents. Choose a complete code, with no
mixing, from either the same two inputs or all clear observations through
B. History gets extra inputs. Choices are written before target OCR runs.
All ranked results retained the heading. On two additional target frames
(21/77 and 22/39), copy → history yielded 17 → 21 and 21 → 23 hits out
of 26. These are correlated follow-ups, not an independent replication.
Retrieval can beat the reconstruction of a blurred target because an earlier
view is sharper. This does not match the target lighting or guarantee exact
lettering.

Keep these networks experimental. Prefer a persistent record of observed
surface detail, test predicted visibility separately and withhold unobserved
surfaces from any fidelity claim. A next discriminating test would triangulate
stable landmarks from multiple calibrated views and predict the projected
hilt, helmet and hand positions and occlusions in a held-out view before
rendering texture. These runs did not reconstruct geometry.

## Reproduction

Local macOS, the original untrimmed MOVs, MLX, NumPy, OpenCV, Pillow, SciPy,
ffmpeg, Swift Vision and the [native build prerequisites](latent_mixed_cells.md#reproduction)
are required. Set CLIP21 and CLIP22 to the respective recordings, QWEN_VAE
and IDEOGRAM_VAE to the model roots. Use a fresh private directory. The
commands also decode all clear panels needed for the follow-up.

```bash
set -euo pipefail
out="$(mktemp -d)"
export COGNI_IMAGE_VAE_CONV_CONTIGUOUS=1 COGNI_IMAGE_VAE_IMPLICIT_MMA=1
export COGNI_IMAGE_VAE_IMPLICIT_MMA_WIDE=1
export VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2
crystal build --release examples/qwen_image21_relight_codec.cr \
  --link-flags="-fuse-ld=/usr/bin/ld $PWD/build/bridge.o -framework Metal -framework Foundation -lc++" \
  -o "$out/codec"
swiftc -O scripts/qwen_image21_video_ocr.swift -o "$out/ocr"
for c in 21 22; do
  input="$CLIP21"
  if [ "$c" = 22 ]; then input="$CLIP22"; fi
  mkdir -p "$out/raw/$c"
  ffmpeg -nostdin -v error -threads 4 -i "$input" \
    -vf "select='not(mod(n,15))',scale=in_range=auto:out_range=full:in_color_matrix=bt709,format=rgb24" \
    -fps_mode passthrough -compression_level 1 -threads 3 -start_number 0 \
    -an "$out/raw/$c/%03d.png"
done
python3 scripts/qwen_image21_video_data.py "$out"
for m in qwen ideogram; do
  weights="$QWEN_VAE"
  if [ "$m" = ideogram ]; then weights="$IDEOGRAM_VAE"; fi
  d="$out/$m"
  "$out/codec" encode "$m" "$weights" 192 "$d/z" "$out"/crops/*.png
  for c in 22 21; do
    python3 scripts/qwen_image21_video_memory.py fit "$out" "$m" "$c" --weights "$weights"
    python3 scripts/qwen_image21_video_memory.py predict "$out" "$m" "$c"
  done
  "$out/codec" decode "$m" "$weights" 192 "$d/png" "$d"/z/*.f32 "$d"/pred/*.f32
done
python3 scripts/qwen_image21_video_score.py "$out" "$out/ocr"
python3 scripts/qwen_image21_video_bank.py "$out" "$out/ocr"
python3 -m pytest -q spec/qwen_image21_video_spec.py
```

The four fits repeated in directories containing only the corresponding
training clip crops and codes. The largest absolute parameter difference
was zero. Isolated replay with just A and B from each query reproduced all
60 predicted F32 arrays byte for byte, including Off and Hold. Refresh on
any change to the videos, registration, network, codec or OCR environment.
