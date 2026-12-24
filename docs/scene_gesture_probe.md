# Scene Lab · Contact and velocity on the real photo set

The [previous vector probe](scene_vector_probe.md) put a thrown stone
behind the wrist. This replay asks whether a timed gesture and a release
event can sustain motion after the hand slows down. It reuses the six
source frames, both frozen VAE caches, the two vector heads and the
image-blind head from that run. The experiment overlays predicted points
on photographs. There is no denoising, decoded image edit or change to
Studio defaults.

## Gesture and contact

The [wrist tracks](../scripts/scene_gesture_tracks.json) document the
registration, approximate picks, uncertainty and playback rate of the two
videos. The [source manifest](../scripts/scene_vector_photos.json) supplies
image hashes, credits, endpoints and background anchors. The eight trials
come from four sequences, with five correlated trials from one throw.
These scenes were already inspected. All added rules are exploratory.

For a live drag the viewer reads pointer positions and event timestamps.
For the video replay it substitutes the measured wrist. The two lifts only
have before and after photos. Their interpolations have no measured time,
velocity or acceleration. Frame 29 of the slow-motion throw is a manually
estimated release, analogous to pointer-up. We also evaluate frames 27
through 30. Release detection is outside this test. Seconds refer to
playback, with unknown physical capture speed.

The [contact layer](../scripts/scene_gesture_motion.py) uses one 2 × 2
matrix per source token. If D is a radial Gaussian with width four cells,
R is the same falloff over the prior VAE graph and M is the old matrix,
the held response is DR I + (1 − DR) D M. The grip follows the pointer.
Only cells within four steps in both distances may detach, excluding
the grip. The first attempt also detached the elbow. A second rule
estimates a carrier direction from the first moment of R − D at radii
(4, 8] and detaches only cells on the opposite side. Without directional
evidence it keeps all candidates. The rules read no part names or masks.
The evaluation looks up marked points after all 1,024 vectors are formed.

On release the free cells retain their displacement and mapped velocity.
Their subsequent position is linear in elapsed time, independent of later
cursor positions. There is no gravity, camera perspective or collision
model. A cold start in flight has no inherited velocity. We tested three
velocity estimates over the same prefix ending at t, with h = min(100 ms, t/2).

- The default uses displacement over the final h divided by h.
- Acceleration uses the second difference at t, t−h and t−2h divided by h².
  Add half of h times that acceleration to the velocity, capping the
  correction at half the speed. Acceleration is used only at launch.
- Smoothing fits a line to five equally spaced picks over the last 2h.
  A stationary final interval cancels stale momentum.

## What changed

Coordinates are in a registered 512 px square. The forecast begins at
frame 25. Positive horizontal offsets put the stone ahead of the wrist.
Each endpoint error is a two-dimensional Euclidean distance.

| Forecast at frame 78 | Qwen offset | Ideogram offset | Qwen error | Ideogram error |
|---|---:|---:|---:|---:|
| Measured | +141 | +141 | 0 | 0 |
| Previous vector | −136.9 | −170.7 | 282.8 | 316.5 |
| Same contact field, never release | −57.4 | −52.5 | 208.7 | 204.7 |
| Release with velocity | +168.1 | +180.9 | 57.0 | 64.5 |
| With acceleration correction | +254.0 | +269.4 | 129.3 | 143.2 |
| With five-point smoothing | +77.9 | +87.9 | 74.5 | 66.6 |
| Reverse the four pre-release increments, velocity only | −3.7 | +3.7 | 146.9 | 139.6 |

Reversal preserves the starting point, release point, event time and
later wrist path. It changes the launch speed. The default estimate put
the stone ahead at all four release times. Acceleration helped at frames
27 and 28 and overshot at 29 and 30.

Between frames 60 and 78 the wrist moved (+11, −1) and the stone
(+163, +13). With continuous state, the velocity forecasts moved the
stone (+142, −19) and (+146, −19). Both missed the downward turn.
Starting fresh at 60 moved it just 8.2 and 8.5 px. No future stone
coordinate or measured stone speed enters release.

The image-blind velocity control missed by 59.4 px at frame 78. It
detached the elbow too, incurring 159.8 px elbow error. Using the
unfiltered VAE neighborhoods cost 213.8 and 211.0 px at the elbow.
The directional split reduced these to 52.3 and 51.1 px. Substituting
the three unrelated photographs still yielded stone errors of 59.5–62.9
and 52.4–62.5 px, with comparable or smaller elbow errors. The gesture
and release rule explain most of the gain. The experiment does not
establish that either VAE inferred the right object or the physics.

We perturbed each x and y pick at frames 26–29 by −8, 0 and +8 px,
holding the starting grip and later observations fixed. These 6,561
deterministic stress cases are correlated variants of one launch.
With the default velocity, 4,455 and 5,103 ended ahead and median errors
were 238.4 and 261.5 px. With smoothing, 5,832 ended ahead for each
model, with median errors 111.7 and 115.9 px. This sensitivity makes
a precise landing claim inappropriate.

## Arm and lifts

| Endpoint check | Measured | Qwen Image 2.1 | Ideogram 4.6 Dev |
|---|---:|---:|---:|
| Elbow angle from held field | 20.0° | 46.5° | 42.4° |
| Elbow angle with completed wrist arc | 20.0° | 24.4° | 24.1° |
| Round stone rise | 166 | 124.6 | 113.6 |
| Rotating load rise | 123 | 193.3 | 191.7 |

The optional arc check fits a circle to the entire recorded wrist path.
It dampens motion near the inferred pivot at the endpoint only. Elbow
errors fell from 87.4 and 89.5 to 26.9 and 27.4 px. A stationary elbow
misses by 24.2 px and the image-blind arc by 13.5 px. The other wrist
still misses by about 254 px. This is a diagnostic for a completed
gesture, with no evidence of a general joint detector.

The round stone and knee start at (258, 399) and (259, 387) in the
same 16 × 16 cell. Their true displacements (−11, −166) and (+16, −22)
differ by 146.51 px. Any single shared displacement costs at least
73.25 px mean error on these two points, by the triangle inequality.
With rotation, coupling the load to the wrist increased its endpoint
error from 51.9 and 58.0 to 96.0 and 95.3 px.

Across equally weighted sequences the velocity variant reduced mean
mobile error from 77.61 and 75.40 to 72.38 and 72.38 px. Fixed-anchor
drift went from 20.76 and 22.55 to 2.73 and 2.24 px. The held variant
gives the same drift. Distance attenuation accounts for the improvement
at those anchors.

Keep this as a controlled comparison. Next test two independent motions
inside a shared token and a reversible hold/release choice on unseen
real actions. Include a wrong-photo control and compare to the same
kinematics without image features.

## Reproduce

Set PREV to the complete [vector run](scene_vector_probe.md#reproduce)
and OUT to a separate directory. Use that run's Python environment.
The replay is offline. It validates the 11 frame hashes, both VAE hash
manifests and all 12 fields, all three fitted heads and the 432 previous
prediction components. Refresh the comparison after changes to the
inputs, picks, feature packing, response, release rule or timing.

~~~bash
set -eu
export PYTHONPATH="$PWD/scripts" PYTHONDONTWRITEBYTECODE=1
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
for suite in scene_gesture scene_vector scene_photo qwen4_drag; do
    "$py" -m unittest discover -s spec -p "${suite}*_spec.py"
done
"$py" scripts/scene_gesture_probe.py "$PREV" "$OUT"
~~~

Open OUT/index.html beside frames/. The viewer compares four gestures
and supports dragging from the marked wrist, holding, releasing, varying
the release frame, smoothing and acceleration. The optional arc is only
available at the end of the recorded curl. OUT/metrics.json covers all
eight trials, ownership, wrong-photo scores and perturbations.
OUT/summary.json contains the aggregate metrics. Replaying on M2 Max
matched both JSON files, the viewer and all eight viewer photographs
byte for byte. Chromium matched the numerical replay on 200 checks,
including all four release frames, with maximum absolute difference
below 1e−9 px. A live pointer test also checked a moving release and a
pause before release.
