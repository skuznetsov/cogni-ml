# Sparse geometry and reference retrieval for the two tabletop clips

The [video memory test](latent_video_memory.md) lost the sword on a turn.
This probe measures how much of that problem can be addressed by a shared
rigid shape, per-view pose and known observations. It operates on manual
landmarks. It does not extract geometry from VAE tokens, estimate metric scale
or run a generator. No Studio execution path changes.

## Reproduction

Run from the repository root with NumPy, SciPy and OpenCV. The local verification
used Python 3.12.2, NumPy 1.26.4, SciPy 1.13.1 and OpenCV 4.12.0.

```sh
export OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
python3 scripts/qwen_image21_landmarks.py --out /tmp/landmarks.json
python3 scripts/qwen_image21_landmarks.py --out /tmp/landmarks-replay.json
cmp /tmp/landmarks.json /tmp/landmarks-replay.json
python3 -m pytest -q -p no:cacheprovider spec/qwen_image21_landmarks_spec.py
```

The annotation tables suffice for fitting, scoring and finding references.
Private source images and local gallery files stay outside Git. A frame key
`(21, i)` or `(22, i)` identifies IMG_6321 or IMG_6322 and zero-based
decoded frame `15*i`, approximately `i/2` seconds. Coordinates are pixels
in the upright 720 × 1280 review frame. A pair is a visible observation,
`null` means hidden or out of frame, and `"?"` excludes ambiguous points
from scoring. Visibility is manually judged. A single pixel of error is below
the expected precision of several observations, especially the palm and
helmet centers, moving edges and small far corners.

## Shape and data boundaries

- Use two local coordinate systems. The figurine rotates independently of
  the carton. X points right, Y down and Z away from the viewer in the
  canonical front view. Neither absolute scale nor relative depth between
  objects is measured. Assume a pinhole camera, center (360, 640), focal
  length 1000 review pixels, no lens correction.
- Fit a shared template and one rigid pose per eligible training view by
  robust bundle adjustment with soft L1 loss. The pose vector stores yaw,
  pitch, roll in degrees (extrinsic y-x-z with yaw negated), the image
  coordinates of the local origin and focal length divided by origin depth.
  The figurine starts with all five points at zero. Use the helmet center
  as origin and approximate diameter as unit. Training views supply manual
  yaw and diameter estimates with soft priors, plus weak pitch/roll priors.
  At least three visible landmarks including the helmet are required.
- Constrain the carton to a cuboid of unit width. Use SQPnP and EPnP
  initializations on views with at least four visible corners. The front
  is the full upright Drug Facts panel, excluding the flap. The corner IDs
  are top/bottom and left/right in that view, with an additional r prefix
  for the rear. The open flap is an approximate occluder.
- The main split has 36 withheld figurine views and 19 carton views across
  50 unique video frames. The two fits are independent. Of the remaining
  46 and 32 object views, 45 and 31 support poses (199 and 154 points).
  The skipped training views are 22/40 and 22/24 respectively. Their
  visible measurements remain available to the 2D control.
- For a **blind** view only the time and clip ID are supplied. Interpolate
  the two bracketing training orientations by shortest-arc SLERP and the
  projected center and scale linearly. This is offline interpolation with
  future observations. The 2D control linearly interpolates the closest
  available observations per point, holding the only side if necessary.
  Score every visible target even if predicted hidden. Report visibility
  separately, including targets with no visible points.
- For the **anchored** diagnostic, exclude one visible point, then refine
  the pose from at least three other visible target points with a weak
  penalty relative to the blind pose. The 2D control fits a similarity
  transform to the other observations starting from the 2D prediction.
  Each held point gets its own fit. This is not one pose recovered using
  all the answers. No claim of automatic tracking follows.
- The visibility model projects rays against a helmet and torso or a
  cuboid and open flap. The extra two-object test supplies a front order
  per clip (figurine in 21, carton in 22). It refits the foreground model
  excluding every background query time and all of its own holdouts. Use
  its projected proxy only when bracketed within 16 sample intervals.
  Otherwise fall back to self-visibility. A human hand has no proxy. The
  baseline copies the nearest training visibility, with unknown treated as
  absent. This comparison is separate from the pose diagnostic.

## Fitted coordinates

| Figurine point | X | Y | Z |
| --- | ---: | ---: | ---: |
| Helmet center | 0 | 0 | 0 |
| Sword handle end | 0.763 | -0.962 | 1.009 |
| Scabbard end | -1.539 | 2.324 | 1.479 |
| Anatomical right palm | -1.503 | 1.222 | -1.326 |
| Anatomical left palm | 0.787 | 1.221 | -1.368 |

The sword is represented by two visible endpoints, without an estimate of
the blade inside the sheath. Carton corners are all sign combinations of
(0.500, 1.022, 0.442), with front Z negative. Dimensions are approximately
1 × 2.043 × 0.885. The fitted training reprojection medians are 3.07 and
2.31 pixels. These are not test errors or independent 3D ground truth.

Fitting each recording separately keeps both palms closer than the helmet
and the sword behind it. Left palm Z ranges from -1.50 to -1.29. Carton
ratios range from 1 × 1.928 × 0.942 to 1 × 2.068 × 0.890. With focal lengths
800 and 1250 the joint depth/width changes from 0.912 to 0.864. Across
800, 1000 and 1250 the all-view blind medians span 29.2–29.7 and 20.5–21.7
pixels respectively. Retain the scale and calibration uncertainty.

## Primary holdouts

Euclidean error in review pixels, median / 90th percentile, pooled by
visible point. Adjacent frames and points are correlated.

| Task | Paired points | 3D | 2D |
| --- | ---: | ---: | ---: |
| Blind figurine | 137 | 29.2 / 74.4 | 27.8 / 85.1 |
| Blind carton | 69 | 22.9 / 54.8 | 22.0 / 62.5 |
| Anchored figurine | 111 | 11.9 / 27.5 | 14.9 / 62.1 |
| Anchored figurine turns | 52 | 12.5 / 37.7 | 22.0 / 91.4 |
| Anchored carton | 64 | 6.9 / 16.4 | 5.7 / 31.3 |

3D wins 37/52 on anchored turns. The 2D control wins the blind medians
and the anchored carton median. On 22/76 the errors for the two palms drop
from 163 and 145 to 18 and 7 pixels with anchors. The handle worsens from
18 to 30. On 21/51 the scabbard error rises from 31 to 123. Conditional
fits are unavailable for the heavily occluded group. An extra carton
control completes a parallelogram when three other face corners are present.
It gets 18.0 pixels versus 5.3 for anchored 3D on those 46 points.

| Primary visibility | Hidden caught, self | With second object | Nearest view | Visible retained, with second object |
| --- | ---: | ---: | ---: | ---: |
| Figurine | 10/41 | 14/41 | 26/41 | 135/137 |
| Carton | 36/78 | 52/78 | 52/78 | 69/69 |

The second-object test was added after inspecting the initial errors. On
the blocked sequences alone it moves hidden recall from 5/28 to 9/28 and
12/43 to 28/43. Do not use it as an automatic reveal mask. A high overall
accuracy masks poor recall for hidden points.

## Further checks and limits

- The results JSON separates `metrics.primary` from `metrics.all`. Two
  supplemental carton views (21/47 and 21/49) were annotated after the
  first run to cover the otherwise untested rear bottom left corner.
  These add 12 visible targets and four hidden ones. No training input
  changed. Across all 21 carton views blind error is 20.5 versus 20.4,
  and anchored is 6.8 versus 5.5. Only two direct position tests exist for
  that rear corner. There are 57 object queries across 51 distinct frames.
- Post-hoc grouping by manual yaw at least 15 degrees from every training
  yaw leaves 22/64, 70, 75 and 76. Yaw is used only after prediction.
  The blind median is 36.8 versus 42.8 on 16 points. Only two views have
  enough anchors, with 8.2 versus 23.0 on 10 points. This small subset
  cannot establish generalization to arbitrary orientations.
- Removing the entire sideways carton interval from fitting (22/35, 37,
  39, 40) leaves a 30.5 s bracket for 22/34, 36, 38. Blind prediction
  fails at 377.3 pixels median. Re-estimating pose from other corners gives
  6.2 median but 42.0 at P90 across 15 points. Pose uncertainty and the
  missing motion history are confounded here.
- For each query point, retrieve two observed training examples by the
  angular distance between object-local camera rays from that 3D point.
  A candidate is within 30 degrees of the predicted direction for 38/41
  and 63/78 hidden primary points. This is a coverage count, not a measured
  texture match or proof of accurate viewing direction. Sources may include
  later frames. A labeled endpoint does not certify all surrounding pixels.
- Preserve an actually occluded surface behind its occluder. For a newly
  exposed surface, first test alignment of observed detail, then treat
  generated fill as a separate hypothesis. Compare with the true withheld
  image after masking a known region. Evaluate detail, text and outside-mask
  pixels separately. No generative restoration was tested in this probe.

The split, labels, pinhole model and proxy geometry define these results.
Re-run after changing any of them. Tests cover known synthetic depths,
rotation wraparound, foreground exclusion, poisoned holdout labels, reference
provenance and visibility accounting. A same-environment replay matched the
results JSON byte for byte. Floating point identity across toolchains is
not assumed.
