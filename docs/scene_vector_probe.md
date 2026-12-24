# Scene Lab · Independent token motion on new photographs

The [previous photo experiment](scene_photo_probe.md) let each patch take
a fraction of the wrist drag. This experiment fits a full 2 × 2 matrix
per token, using shared coefficients. A patch can move sideways, backwards
or farther than the hand. The wrist token follows the drag exactly.
The two frozen VAEs provide features. No image denoiser, decoder or video
predictor runs. The viewer shows predictions over photographs. Studio
defaults are unchanged.

## What the experiment tests

Can a small learned response to a single drag generalize across scenes?
For each VAE, the [readout](../scripts/scene_vector_field.py) combines
relative coordinates, distance, local cosine similarities and coherence
over a 5 × 5 neighborhood. Its 72 fitted numbers produce 1,024 matrices.
Horizontal reflection changes the signs of the cross-axis coefficients.
The geometry control uses the same fit with visual inputs removed.
All fields are linear in a continuous drag, so a stationary hand always
produces zero motion. There is no autonomous velocity or contact state.

Training used only the seven earlier real pairs (throw, lift, hatch, dog).
Taking turns as the grip, landmarks moving at least 24 px yield 454
correlated supervision rows. Each sequence has equal weight. Within it,
fixed and mobile rows carry equal total weight. Leave-one-sequence-out
selection on these old sources used mobile endpoint error. Averaging that
error with background drift encouraged near-static predictions. The
selected ridge penalties were 0.003 for Qwen and geometry, 0.03 for
Ideogram. We froze the weights before scoring any of the new scenes.

The [new set](../scripts/scene_vector_photos.json) has 11 images, six
distinct inputs, eight gestures, 40 non-grip tracks and 32 background
checks. These are four sequences, including five related gestures from a
single throw. Each sequence contributes one quarter to the final means.
Each forecast uses only its own source tokens and grip. The measured
wrist displacement acts as a user's drag. Other manually marked points
and reference photos enter evaluation only. A later frame can supply the
start of a different gesture. The gallery exports the same coefficients
rounded to six decimals that generated the reported measurements.

- [CDC biceps machine](https://commons.wikimedia.org/wiki/File:Muscle_Strengthening_at_the_Gym_-_Bicep_Machine.webm).
  Real footage at 19 and 23 seconds, aligned on the wall and mirror.
- [Atlas Stones](https://github.com/yuhonas/free-exercise-db/tree/main/exercises/Atlas_Stones).
  Two Free Exercise DB photos aligned by a background similarity transform.
  The camera pans by about 215 original pixels. Missing coverage is black.
  All measured landmarks lie in photographed regions.
- [Aiurri 224](https://commons.wikimedia.org/wiki/File:Herri_kirolak_Santama%C3%B1a_jaietan_%2895-224%29.jpg)
  to [223](https://commons.wikimedia.org/wiki/File:Herri_kirolak_Santama%C3%B1a_jaietan_%2895-223%29.jpg).
  Registered crops of the same lifter under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
  The marker tracks the center of the bulky part of the rotating load.
  This is a low-to-high pose comparison. The archive numbers do not
  establish temporal order.
- [Rock skipping in slow motion2](https://commons.wikimedia.org/wiki/File:Rock_skipping_in_slow_motion2.webm),
  TonyRaccoon, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).
  Zero-based frames 0, 25, 41, 60 and 78, aligned on the treeline.
  The small stone is partly obscured during wind-up. Frame 25 is near
  release. These tracks do not locate the exact instant of lost contact.

## Measurements

All errors are mean Euclidean distances in a 512 px square. Fixed drift
measures predicted motion at stationary anchors. For the wrong-photo test
we substituted each source from a different sequence, keeping the same
gesture, and averaged substitutions within a trial before aggregation.
Projection removes the transverse part of each prediction after inference.

| Method | Mobile error | Fixed drift | Wrong photo | Projected |
|---|---:|---:|---:|---:|
| Qwen Image 2.1 vector | 77.61 | 20.76 | 77.12 | 76.16 |
| Ideogram 4.6 Dev vector | 75.40 | 22.55 | 76.03 | 73.98 |
| Qwen scalar graph | 83.55 | 2.45 | 73.58 | 83.55 |
| Ideogram scalar graph | 87.75 | 1.89 | 75.71 | 87.75 |
| Geometry vector | 75.16 | 19.31 | 75.16 | 74.74 |
| Distance only | 74.90 | 4.03 | 74.90 | 74.90 |
| Grip only | 77.75 | 0 | 77.75 | 77.75 |

The vectors beat the previous graph on aggregate mobile error while
increasing background drift. Neither outperformed simple distance.
Removing transverse motion slightly **improved** both. Swapping the
image changed the vector scores by under one pixel on average.
This sample gives little evidence of transferable visual mechanics in
these readouts. It cannot determine what a full generative model knows.

| Observable | Marked | Qwen vector | Ideogram vector |
|---|---:|---:|---:|
| Gym elbow angle at end, from 153° | 20° | 34° | 37° |
| Gym projected forearm length | 164 px | 88 px | 90 px |
| Round stone rise | 166 px | 126 px | 107 px |
| Rotating weight rise | 123 px | 111 px | 109 px |
| Late stone x relative to wrist | +141 px | −137 px | −171 px |
| Stone travel from frame 60 to 78 | 164 px | 7 px | 6 px |

- **Arm.** Leaving the elbow and shoulder fixed and moving only the wrist
  gives 18°. The learned elbow errors are 79 and 90 px against 24 px for
  that control. A plausible projected angle alone is weak evidence.
- **Lifts.** Both vector fields moved the round stone slightly left while
  the grip went right, matching the sign on the photo. On the rotating
  weight, both missed which side of the wrist its center ends up on.
  Errors of 52 and 58 px beat the old graphs at 105 and 103 px.
- **Throw.** In 25 → 78, the gap lengths of 139 and 172 px look close
  to 159 px. The horizontal sign is wrong. Stone endpoint errors are
  283 and 317 px. Perturbing x and y of both endpoints of both tracks
  independently by −8, 0 or +8 px still gives the wrong side in all
  6,561 combinations per model. This post-hoc sensitivity check revisits
  one throw. It supplies no additional independent scenes.

## What the drag omits

Starting at frame 25, the wrist endpoints at 60 and 78 are 11 px apart
and fall in one 16 px cell. The stone endpoints differ by 163.52 px.
A predictor seeing only the destination **cell** for those two requests
must incur at least 81.76 px mean error on the stone by the triangle
inequality. Our predictor sees continuous displacement, so that bound
does not apply to its scores.

From 60 → 78, even starting with the stone visible in flight, the two
models miss by 157 and 158 px. A separate post-hoc extrapolation of the
manually measured stone positions at 41 and 60, using the known 18-frame
horizon, misses by 37.12 px. This control has extra observations. It
cannot serve as a single-photo result or establish a general law of flight.

Keep these vectors experimental. Next test a held and a released
continuation on unseen real scenes, with matched endpoints but distinct
cursor velocities and release times. Ask whether the extra gesture signal
helps without prior video, while holding background drift to the distance
control. An image-blind rule and shuffled gesture timing should compete.

## Reproduce

Use the [previous photo run](scene_photo_probe.md#reproduce) as PREV
through its encode step. Set a fresh OUT and build only its two VAE
executables there with the same environment and weights. Use the same
Python environment plus curl and FFmpeg. The measured build used
OpenCV 4.12 and FFmpeg 9.1. Only fetch accesses the network.

~~~bash
set -eu
export PYTHONPATH="$PWD/scripts" PYTHONDONTWRITEBYTECODE=1
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
probe=scripts/scene_vector_probe.py
for suite in scene_vector scene_photo qwen4_drag; do
    "$py" -m unittest discover -s spec -p "${suite}*_spec.py"
done
for stage in fit fetch prepare encode report; do
    "$py" "$probe" "$stage" "$PREV" "$OUT"
done
~~~

Open OUT/index.html beside frames/. Use metrics.json for per-point
forecasts, direction, sensitivity and the extra-history control. Two runs
on M2 Max matched byte-for-byte on prepared images, fitted weights, all
12 VAE fields, metrics and gallery data. Fetch pins the originals by
SHA-256. If a photo or codec changes a crop, inspect alignment and labels
before updating the manifest. Recompute after any change to tracks,
sources, encoders, packing, feature definitions, fit or sampling.
