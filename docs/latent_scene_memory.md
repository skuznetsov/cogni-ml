# Object memory in Scene Lab

Open **Object memory** from Scene Lab or go to `/scene-lab/memory`. Select
Ninja or Box, drag it, cover the selection, then reveal it
or undo the move. The list keeps a fully hidden object selectable. Undo
and Redo restore poses, background and shutter in the current tab. Only
the bank survives a page reload. **Layout proxy** uses 2D images for
interaction. **Decode scene** produces the measured native 512² VAE view.

## Separate cutouts

With the extended bank, **Separate cutouts** is the initial assembly.
Switch between **Slate** (blue grid) and **Sand** (warm wavy grain).
Both plates were created independently of the video. The two registered
observations come from [the tabletop recordings](latent_video_memory.md).
One is a backlit, cropped upper body with an exposed sword handle
(`ninja22_072`). The other is a rectified, opaque Drug Facts face
(`box21_044`). The bottom of the figure is cut off in the observation.
We do not infer a blade, a complete box, other viewpoints, cast shadows
or new lighting.

At import, the largest 8-connected dark component supplies the binary
ninja silhouette (14,743 of 36,864 positions). This removes the manual
torso seed. The resulting mask, neutral input and both object codes
matched the previous import byte for byte. The importer
discards the window and furniture outside it, fills that area with a
constant neutral color and encodes the 192² input once per VAE. The panel
uses its entire area and its code must match the archive. This mask is
specific to this backlit view. The layer bank keeps an independent 12²
code per object, its coverage and a separate 32² code per background.
The destination never enters the stored object code.

The decoder keeps each layer's spatial context through its last
normalization and SiLU activation. A Metal kernel gathers visible feature
vectors into fresh 512² scratch (144 channels for Qwen, 128 for Ideogram).
The last 3 × 3 convolution projects the scene once. No denoising or RGB
compositing follows. The resident renderer caches one codec, one plate
and three foreground slots by exact input bytes. Moving a layer reuses
its immutable features. Switching codec releases the previous renderer.
The box wins depth ties. A shutter covers the selected square in full,
including holes. This allows the panel to be hidden in its entirety.

**Object** exports the selected float32 array. Coverage stays in the bank.
**Scene** exports a replayable visible frame. For poses on the original
16 px grid with no rotation or scaling, the `SLM1` format consists
of four magic bytes, a little-endian uint32 channel count (64 or 128),
HWC float32 arrays for the background, ninja, panel and shutter in that
order, then 512² little-endian uint32 indices into the concatenated
feature planes. Fully hidden slots are zeroed. A partially visible slot
contains its entire code. Keep the bank to edit or reveal a hidden layer.
The exported frame alone cannot restore zeroed slots.

### Affine cutouts

In **Separate cutouts**, drag or use the sliders in 0.25 px increments.
Arrow keys on the canvas move the selection by 1 px, Shift + arrow by
0.25 px. Rotation is clockwise from −180° to 180° and scale ranges from
50% to 150%. Both use the center of the 192² observation. The canvas
clips transformed corners. Each pose reads the original cached features
so a sequence of resamplings cannot accumulate blur. The proxy is immediate.
Use **Decode scene** for the native result. Older servers and rectangular
modes retain 16 px grid placement.

The server advertises `X-Scene-Affine: 1`. Pose x and y stay in token units
and allow fractions. Optional angle and scale default to 0 and 1.
Off-grid or transformed scenes use `SLM2` with the same latent slots as
`SLM1` and two 512² little-endian uint32 maps, back then front. Zero
leaves the previous layer in place. Nonzero entries encode
`(slot << 30) | (coverage << 26) | (v << 13) | u`. Slots 1–3 select
ninja, panel and shutter. Coverage is 1–15, and u and v are clamped
1/32 px coordinates from 0 to 6112. Test complete enclosure by an opaque
square before rasterization. Otherwise coincident antialiased boundaries
can expose a hidden slot, even when one square is rotated by 90°.

Rotating only the feature grid turns the decoder's directional filters
relative to the object. At 90° this gave interior panel RGB MAE of
7.67 for Qwen and 6.16 for Ideogram. The renderer now samples all nine
projection taps in object coordinates in opaque interiors. It uses
Catmull–Rom interpolation of cached activations, falling back to bilinear
at the edge of the stored patch. At seams it blends bilinear feature
samples and uses the scene-space convolution. On the first 11 transformed
poses, cubic sampling reduced mean panel MAE after inverse registration
from 4.76 to 3.70 for Qwen and 5.44 to 4.32 for Ideogram versus object-space
bilinear sampling. Mean handle edge F1 fell from 0.996 to 0.986 and from
0.998 to 0.991 respectively. The choice favors small text.

Results below include three additional poses. The numeric reference is
an independently transformed isolated native decode, with a 4 px erosion
of opaque interiors. OCR counts distinct words from the observed panel
after registering the output back to the original orientation. This adds
a second sampling step. The report includes a resampling control.

| 512² on M2 Max | Qwen | Ideogram |
| --- | ---: | ---: |
| First decode after loading codec | 2.76 s | 1.53 s |
| Warm median, 14 transformed decodes | 66.5 ms | 44.2 ms |
| Median packet assembly alone | 1.04 ms | 1.05 ms |
| Mean handle edge F1 within 2 px | 0.989 | 0.993 |
| Panel words at 1 px and ±90° | 10/10 | 10/10 |
| Panel words at 45° | 8/10 | 10/10 |
| Panel words at 75% scale | 8/10 | 8/10 |

Server decode times include PNG encoding and exclude the browser and
network. The 1 px and ±90° cases had zero interior RGB error on the
handle and panel. Other transforms retained 7–10 and 8–10 words
respectively. These results cover the observed handle and panel only.
They give no guarantee for arbitrary small text or new viewpoints.

Across 15 poses and 10 guard states per codec, all 50 packets passed
independent map and slot checks and all 50 PNGs replayed byte for byte.
All RGBA samples outside nonzero coverage plus the 3 × 3 projection
footprint matched the clean plate. A 50% silhouette alone can exclude
blended edge pixels. Returning to the original pose and removing the
shutter reproduced both packet and PNG. A quarter-turned rear square and
a smaller enclosed square left no rear addresses or code. All 80 earlier
grid files (40 packets and 40 PNGs) matched the saved fixtures.

### Ninja arm control

Select **Ninja** in **Separate cutouts**. Drag the ring over the visible
palm, focus it and press an arrow key, or use the **Palm bend** slider.
One gesture makes one history entry. **Reset arm** keeps the object's
placement. **Decode scene** renders the current pose from cached features.
The ring disappears when the palm is behind another layer. The slider
can still pose the hidden arm and **Reveal** shows the new pose.

The ring marks the estimated palm. **E** marks the elbow, **S** and
**B** are fixed points at the shoulder and on the body. Studio estimates
these points at bank load from the ninja silhouette. The two VAE banks
use identical masks, so the geometry is shared. Each codec supplies its own
features and final projection.

[SceneArm](../src/ml/models/qwen_image21/studio/scene_arm.cr) traces
overlapping vertical foreground runs inward from either side. It requires
a single exposed, roughly horizontal arm with a broad torso attachment.
A peak of the smoothed lower sleeve contour estimates the elbow. The
centroid after sustained narrowing estimates the palm. The torso runs
supply two pins and a boundary that keeps both outside the warp. A
separate lobe below the arm limits motion near the knee. The pins label
the stationary side of the boundary. No skeleton or 3D pose is inferred.

When detection succeeds, the background response includes
`X-Scene-Arm: 1` and `X-Scene-Arm-Rig` with points, side, radius, root x
and lower cutoff in the 192² observation. The browser hides bend controls
if this metadata is missing or invalid. An unsupported bank rejects
nonzero bend and retains whole-object transforms. There is no manual
coordinate fallback. Only `ninja` accepts numeric `bend` from −55° (lift)
to +35° (lower), mirrored for a left-facing arm. Zero retains the old
packet path. A bend uses existing SLM2 addresses and coverage.

Invert the object transform first. Rotate the central ±32° of the forearm
rigidly, tapering to zero at ±115°. Both intervals stay monotone. The
same inverse map locates coverage and decoder samples. The browser uses
a nearest-neighbor proxy. Native rendering reads cached post-SiLU features
and projects them without denoising or touching up the output RGB.

On `ninja22_072` the detected elbow was (150.50, 99.50), the palm
(179.06, 95.35), shoulder (118.50, 93.00) and body (94.50, 114.50).
The elbow and palm were 0.71 and 0.65 px from the earlier hand placement.
The earlier hand placement is only a reference for this view. The median
of 101 release-build detections on a preloaded mask was about 0.1 ms.
All four points followed translation and reflection within 1e−6 px.
At eight smaller mask scales from 50% to 98%, the largest deviations
from the scaled elbow and palm were 1.94 and 0.66 px respectively.

**Coverage limit.** Applying the same backlit importer and arm detector
to 86 available ninja crops enabled bending only on `ninja22_072`.
These include clipped and overlapping arms and changes in illumination.
This is coverage on the archive, without independent landmark labels.
Testing transformed copies of one silhouette cannot establish transfer
to a new pose.

| 512² on M2 Max, 91 poses at 1° intervals | Qwen | Ideogram |
| --- | ---: | ---: |
| First scene decode in this run | 15.31 s | 1.64 s |
| Warm median including PNG | 58.46 ms | 35.97 ms |
| Warm p95 including PNG | 61.58 ms | 37.78 ms |
| Maximum hand centroid error | 0.22 px | 0.26 px |
| Median hand silhouette IoU | 0.930 | 0.924 |
| Minimum IoU, both at −43° | 0.883 | 0.885 |

Timings exclude the browser and network. First decodes include setup
and are single observations. For each native Slate frame, compare the
hand to the rotated 0° silhouette using the previous 24–44 px annulus
around the estimated hinge and summed RGB below 65% of the clean plate.
The starting hand contained 157/159 foreground pixels. Including the
deforming sleeve down to 55% of the palm radius gave a 1.45 px error
for Qwen at −55°. The rigid arc test applies only to the distal hand.
It cannot certify individual fingers, hidden surfaces or new shadows.

All 182 sweep frames matched resting RGBA outside the allowed region
plus the one-pixel projection halo. Independent guards on the shoulder,
torso and knee also matched exactly. Forty scene packets passed map and
ownership checks and replayed byte-exact PNGs, including transformed poses,
partial overlap, complete cover and reveal. Sixteen unbent packet and PNG
files matched the previous study. Browser drags exercised both codecs,
including rotated and scaled poses. Undo and Redo reproduced packets
and native PNGs byte for byte.

### Decoder feature connectivity

This offline probe asks whether the last decoder features locate a bend
and its anchors. The native Scene Lab detector above remains unchanged.
The inputs are the same 86 registered 192 × 192 crops from IMG_6321
(37) and IMG_6322 (49). The automatic detector reads only the frozen
decoder activations from each stored code, one view at a time.
The two clips were visually annotated from the source crops before
scoring, one reviewer per clip. The approximate landmarks in
[the fixture](../spec/fixtures/qwen_image21_scene_arms.json) are for
evaluation. These are development views. The mask and edge guards were
refined after inspecting failures. There is no held-out accuracy estimate.

[The native probe](../examples/qwen_image21_scene_connectivity.cr)
extracts 144 Qwen or 128 Ideogram post-SiLU channels before the final
3 × 3 projection. [The detector](../scripts/qwen_image21_scene_connectivity.py)
pools 2 × 2 blocks, isolates a central foreground component and searches
a graph with eight neighbours. It prefers thick paths from a central
body pin, rejects diagonal corner crossings and assumes a lateral arm.
The shoulder is the transition from a plausible sleeve to thicker support.
An upward 24° bend resamples only the connected distal region and its
destination in the full-resolution feature tile. Native Metal projects
both resting and warped tiles. There is no RGB retouching or denoise.

The **weak section** variant tries each station from 30% to 70% of
the palm-to-shoulder path. It sums inverse edge costs crossing a local
plane perpendicular to the chord, with a soft preference for the middle.
The **fixed** control uses 48% of the same path. Each is tested with
feature distances, geometry alone and a deterministic permutation of
foreground vectors. All three keep the same VAE-derived foreground.
This isolates the contribution of internal edges. It cannot establish
the contribution of the VAE to foreground extraction.

[The verifier](../scripts/qwen_image21_scene_connectivity_verify.py)
requires a single clear reference arm within 14/20/22 px of the predicted
palm/elbow/shoulder. Both the proposed and annotated palms must track
the rotation of an 11 × 11 gradient patch by at least 3 px, with
correlation ≥ 0.55 and a margin ≥ 0.12 over leaving the patch still.
The decoded bytes must match rest on all proposed and annotated shoulder
and torso disks (radii 7 and 12 px), and outside the actual map plus
the one-pixel projection halo. Rest is compared to direct native decode
with opaque alpha normalized. Abstention must reproduce the identity map
and unchanged pixels. A pass certifies these local checks only. It cannot
establish a physical joint, unchanged anatomy everywhere or clean fill
behind a moved hand.

There are 38 views with a clear arm, 41 with only ambiguous arms and
seven with no identifiable arm. Automatic passes can use either clear
arm. The separate grab test supplies only a synthetic pointer on the
first clear palm offset by (+4, −3) px. It counts only that specific arm.
Neither test supplies elbow or anchor coordinates to the detector.

| Hinge and edges | Qwen auto | Ideogram auto | Qwen grab | Ideogram grab |
| --- | ---: | ---: | ---: | ---: |
| Weak section, feature | 20/38 | 21/38 | 13/38 | 15/38 |
| Weak section, geometry | 23/38 | 23/38 | 13/38 | 14/38 |
| Weak section, shuffled | 20/38 | 22/38 | 14/38 | 14/38 |
| Fixed, feature | 21/38 | 21/38 | 14/38 | 14/38 |
| Fixed, geometry | 23/38 | 23/38 | 15/38 | 15/38 |
| Fixed, shuffled | 20/38 | 21/38 | 15/38 | 14/38 |

With the feature-weighted weak section, both decoders passed on the same
19 automatic views and 12 simulated grabs. Scoring automatic selection
against just the first clear arm gives 12/38 and 13/38 respectively.
On automatic proposals with identical endpoints near a clear reference
arm, median elbow errors increased from 6.11 to 9.12 px for Qwen (20
pairs) and 7.38 to 10.61 px for Ideogram (21 pairs). Pair selection
does not use the elbow or the output image. A synthetic moving seam in
a fixed silhouette does move the estimated cut. A feature boundary is
an unreliable proxy for the physical pivot in this archive.

Across all 86 views the weighted weak section proposed 64/66 motions,
including three on the seven no-arm views for each decoder. In 9/6
views at least one anchor patch changed. No change was measured beyond
map support and the projection halo. In the grab test 24/26 motions were
proposed with zero anchor changes, including unsuccessful tracks.
Inspect these counterexamples in the gallery before reusing the detector.

- On `ninja22_072` both decoders track the hand without anchor changes.
  Its crop-edge reference is ambiguous and excluded from the pass count.
- On `ninja21_076` automatic proposals change 83/80 anchor pixels.
- On `ninja22_052` the palm passes but the fingertips stretch toward
  the box. On `ninja22_086` a fringe remains beside the moving hand.

Keep this as a diagnostic. A next test could estimate the pivot from
relative motion of tracked regions on articulated examples and reserve
unseen poses for scoring. A camera orbit around a rigid toy supplies
view changes but does not demonstrate joint motion.

Run from the checkout with the native Metal bridge built and QWEN
and IDEOGRAM exported as in the reproduction section. VIDEO must contain
the registered `crops/ninja*.png` and corresponding `{qwen,ideogram}/z/ninja*.f32`.
Choose a fresh OUT with space for the feature cache and renders.
The Python environment needs NumPy, SciPy, OpenCV and Pillow.

```sh
PYTHONPATH=scripts python3 -m unittest discover -s spec -p 'qwen_image21_scene_connectivity*_spec.py'
PYTHON=python3 bash benchmarks/image_studio/scene_connectivity.sh "$VIDEO" "$OUT"
```

Open `comparison.html` in OUT and in its `clicked` subdirectory. Each
contains all six variants. Check `score.json`, `assessment.json`,
`predictions.json` and both sets of maps and PNGs on a clean repeat.
Re-evaluate after changes to crops, visual labels, weights, activation
layout, geometry, warp, native projection or scoring thresholds.

### Sleeve bend depth

This offline ablation separates the location of a deformation inside a
frozen VAE from the choice of joint and the geometric warp. It uses 19
clear 192 × 192 views where the previous feature-cut probe tracked the
same labelled arm for both codecs, plus one **separate** cropped stress
case (`ninja22_072`). These are correlated development views from two
videos of a rigid toy. They contain no ground truth for new cloth folds.
The angles are additional in-plane forearm rotations about the marked
elbow, not absolute anatomical angles. No denoiser or training is involved.

[Registration and verification](../scripts/qwen_image21_scene_bend_depth.py)
use the same annotated landmarks and union of both foreground estimates
for every depth. An inverse field rotates the hand, eases the transition
at the elbow, protects two anchor disks and borrows nearby background
vectors where the sleeve used to be. Every grid samples that rule at its
own cell centers. The 192-grid map picks up the palm within 0.25 px except
for 072 at 120°, where the target falls inside the protected shoulder disk.
The [native probe](../examples/qwen_image21_scene_bend_depth.cr) applies
one bilinear resampling across all channels and resumes the frozen decoder.

| Tap | Qwen Image 2.1 | Ideogram 4.6 Dev |
| --- | --- | --- |
| Input to post-quant convolution | 12² × 64 after latent preparation | 24² × 32 after unpacking 12² × 128 |
| Intermediate | 48² × 1152 after up block 1 | 48² × 512 after level 3 upsampling |
| Final | 192² × 144 after SiLU | 192² × 128 after SiLU |

The final tap has only the 3 × 3 projection left. All images at zero
rotation must match direct decode as PNG bytes. Direct decode must match
the earlier control in decoded channels. The scoring pass regenerates and
compares every map and mask. At the final tap it also rejects changes
outside the warp plus a one-pixel halo. A **tracked** palm passes the
11 × 11 gradient test above. **Fixed** means both disks (7 px shoulder,
12 px torso) are byte-identical to rest, including Qwen alpha. It does
not establish rigidity of the entire figure. A one-level intensity change
can fail this check without measurable geometric motion.

| Codec and tap | Palm tracked at 45° / 90° / 120° (each of 19) | Fixed / 57 | Both / 57 | Median elbow RGB MAE vs geometry (0–255) |
| --- | --- | ---: | ---: | ---: |
| Qwen input | 0 / 0 / 0 | 0 | 0 | 23.86 |
| Qwen middle | 12 / 5 / 3 | 8 | 5 | 6.60 |
| Qwen final | 19 / 19 / 18 | 57 | 56 | 2.28 |
| Ideogram input | 4 / 3 / 1 | 0 | 0 | 12.00 |
| Ideogram middle | 10 / 8 / 3 | 0 | 0 | 7.78 |
| Ideogram final | 19 / 19 / 19 | 57 | 57 | 2.42 |

The old hand can leave a visible trace, and displaced background samples
can cut a notch into the elbow. Some intermediate taps produce streaks.
Qwen input warps produced alpha below 128 on 29/57 views and poses.
Worst absolute channel drift on either disk at the middle tap was 7 for
Qwen and 5 for Ideogram. At 120° on `ninja21_048`, Qwen final missed the
palm margin (0.669 moved vs 0.609 stationary). Ideogram final passed that
margin but the elbow texture correlation was −0.009. Both final taps kept
the pins on 072, where only the 45° and 90° palm tests passed.

**Folds.** The RGB geometry control applies the field to direct decode for
comparison only. The [diagnostics](../scripts/qwen_image21_scene_bend_folds.py)
compare the transported foreground within 17 px of the elbow. Dark-line
proposals require two brighter flanks, tangential continuity and a gain
over nearby lines in the control. Neither strict nor faint settings
found a new line in the final tap. Both also missed existing low-contrast
structure on the primary controls, so a negative count alone is weak.
The single strict proposal (Qwen input, `ninja21_050`, 90°) coincided with
a corrupted hand. A faint Ideogram middle proposal on the same view at
45° is too small to establish a new fold.

A second diagnostic compares band-pass luminance (Gaussian σ 0.65 minus
1.35 px) on a three-pixel inset with displacement ≥ 2 px. It requires
at least 24 samples and control standard deviation ≥ 0.4 on the 0–255
scale. Median correlations with geometry on the same usable poses were
0.003 / 0.124 / 0.868 for Qwen (45/57) and 0.004 / 0.104 / 0.857 for
Ideogram (41/57) in input / middle / final order. Visual comparison
of the synchronized crops supports transport and smoothing of existing
detail. It does not demonstrate generation of physically plausible folds.
Keep Studio unchanged. For a stronger test use real articulated cloth at
matched poses, ideally with a known pattern and controlled lighting.

Use the registered VIDEO archive and the unclicked CONNECTIVITY output
from the preceding section, a fresh OUT and the same native environment.
Two runs matched on 520 native PNGs including 120 zero-rotation controls,
160 geometry controls, 320 maps, 20 masks, JSON reports and the gallery.
Recheck after changes to the inputs, registration, warp, decoder taps,
weights, rendering settings or metrics.

```sh
PYTHONPATH=scripts python3 -m unittest discover -s spec -p 'qwen_image21_scene_bend*_spec.py'
PYTHON=python3 bash benchmarks/image_studio/scene_bend_depth.sh "$VIDEO" "$CONNECTIVITY" "$OUT"
```

Open `comparison.html` and select an angle and view. Click a detail to
center all crops at that position. See `score.json` for counts and
`assessment.json` for per-pose diagnostics and candidate locations.

### Learned local bend residuals

This offline experiment asks whether a small model can repair the sleeve and
the old hand after the [same final-tap warp](#sleeve-bend-depth). The moved
hand is explicitly protected. The warp carries it as part of the forearm
and has no wrist joint. A successful palm tracking test says nothing about
wrist anatomy. Studio is unchanged.

Run from the repository root with the Metal bridge, weights and environment
above, plus CPU PyTorch, NumPy, SciPy, Pillow and safetensors. Use the same
CONNECTIVITY cache, the preceding bend-depth output as BEND and a fresh OUT.

```sh
PYTHONPATH=scripts python3 -m unittest discover -s spec -p 'qwen_image21_scene_bend*_spec.py'
PYTHON=python3 bash benchmarks/image_studio/scene_bend_residual.sh "$CONNECTIVITY" "$BEND" "$OUT"
```

The [trainer](../scripts/qwen_image21_scene_bend_residual.py) fits four
2,426-parameter models, one per codec and test video, with AdamW for 850
updates. All 20 evaluation views are excluded from every fit. Test video
21 uses 30 train and 6 validation views from 22. Test video 22 uses 25
and 5 from 21. These are views of the same rigid toy. The 45°, 90° and
120° test bends are absent from the training angle list. We inspected
the poses while refining the support around the thumb, so these results
are exploratory.

* The crease head learns a synthetic compressed strip at other angles.
  It controls shading along a sleeve feature direction estimated from the
  training views. Simulated shading RMS fell from 8.22–9.19 to 0.81–0.98.
  There is no observed fabric deformation in these videos.
* The fill head learns a gate from artificial holes in visible background
  patches, where clean targets are known. Validation feature and brightness
  loss ranged from 28.71–55.91 without repair, 9.48–31.46 with the donor
  alone and 2.95–8.40 with the gate. Behind the real palm the background
  is unknown. The donor control uses the same extended support and fade,
  a fully open gate and no crease head.

The [native replay](../examples/qwen_image21_scene_bend_residual.cr)
first reproduces each prior final-tap PNG byte for byte. It then adds
sparse vectors to the warped 192 × 192 post-SiLU features (144 channels
for Qwen, 128 for Ideogram) and runs the frozen 3 × 3 output projection
on Metal. There is no denoising or RGB blending. The
[scorer](../scripts/qwen_image21_scene_bend_residual_score.py) checks
the zero-angle PNG, shoulder and torso disks, destination palm, and
locality relative to the uncorrected warp. Changed rows must be within
17 px of the elbow or 30 px of the old palm. Output changes may extend
one pixel past the rows. Qwen alpha can change inside this support.

| 19 primary views × 3 angles | Qwen | Ideogram |
| --- | ---: | ---: |
| New faint line at 45° / 90° / 120° (each of 19) | 15 / 14 / 12 | 17 / 16 / 12 |
| New strict line / 57 | 0 | 0 |
| Palm tracked / 57 | 56 | 57 |
| Both anchor disks exact / 57 | 57 | 57 |
| Poses with a dark cluster, warp / donor / learned | 33 / 19 / 19 | 30 / 19 / 19 |
| Old tip pixels retaining ≥65% contrast, warp / donor / learned | 189 / 128 / 58 | 201 / 123 / 59 |

Open `comparison.html` and toggle the donor control. See `score.json` and
`assessment.json` for the split and per-pose measurements. Two full runs
on M2 Max matched across all 320 rendered PNGs, 640 sparse data files and
all arrays of the four checkpoints. Repeat after changing the data, pose
maps, tap, projection, support, training recipe or diagnostics.

**Limits.** No donor-only pose triggered a new line. The learned shading
often looks striped. Median fine-detail correlation with the warped sleeve
was 0.368 and 0.336 on eligible poses. Physically plausible folds remain
unproven. The [dark-cluster test](../scripts/qwen_image21_scene_bend_ghost.py)
counts at least four connected dark pixels in the vacated palm region.
The wider support accounts for the drop in affected poses. The gate
reduces total retained tip pixels but can leave a pale outline or damage
texture. Inspect `ninja21_048` and `ninja21_058` at 90° for the desk and
box respectively. On the separate cropped `ninja22_072` stress view the
cluster test misses the old tip, with retained contrast 0.834 for Qwen
and 0.174 for Ideogram at 120°. For both codecs the palm misses its
target there. Neither test establishes recovery of the hidden surface.

### Local wrist denoising and FFN interventions

This Qwen Image 2.1 Q4 experiment runs offline on M2 Max. Start from the
[previous bend residual](#learned-local-bend-residuals) output. Set
`QWEN_IMAGE21_BIN_DIR` for the native edit preparer, `QWEN_IMAGE21_MODEL_DIR`
for the frozen decoder and `QWEN_IMAGE21_GGUF` for the transformer. Build
`build/bridge.o` first. The Python interpreter needs NumPy, Pillow and OpenCV.

```sh
PYTHON=python3 benchmarks/image_studio/scene_wrist.sh "$BEND_RESIDUAL" "$NEW_RUN"
python3 scripts/qwen_image21_scene_wrist_score.py "$NEW_RUN" --complete
python3 scripts/qwen_image21_scene_wrist_trace.py "$NEW_RUN"
```

The [fixture](../examples/qwen_image21_scene_wrist_inputs.cr) resamples
84 × 84 pixels from the previous Qwen PNGs of ninja21_048 to 256 × 256.
Its three ellipses are calibrated to this view at 45°, 90° and 120°.
This is a new VAE encode of an existing feature warp. The original detail
is limited by the 192 px toy crop. Seed 1729, one reference and the same
repair prompt across angles. The [solver](../benchmarks/image_studio/scene_wrist_flow.cr)
starts at (1 − σ)z + σε and takes 1–4 equal Euler steps to zero for each
of σ = 0.25 and 0.55. This short linear schedule is experimental.

The [native driver](../examples/qwen_image21_scene_wrist.cr) compares
unrestricted updates, restoring the forward-noised source after each step
outside the 30–32 touched cells, and performing this restoration within a
centered 8 × 8 target. The compact target keeps all 256 reference tokens
and the same centered RoPE coordinates. Dropping outer target keys changes
bidirectional attention. Separate prefix caches isolate poses and layouts.
The main timing is the median across six pose/strength pairs per cell,
including host Euler work. The sum includes VAE decode and RGBA conversion.
It excludes input preparation, cache creation, composition and file I/O.

| Warm method | One step | One + decode | Four steps | Four + decode |
| --- | ---: | ---: | ---: | ---: |
| Free 256 | 1.396 s | 1.784 s | 5.786 s | 6.249 s |
| Clamp 256 | 1.412 s | 1.790 s | 5.726 s | 6.107 s |
| Clamp 64 | 0.427 s | 0.796 s | 1.694 s | 2.073 s |

Fresh prepare processes took 13.62–44.70 s. The first dense step including
prefix build took 13.60 s. Compact prefix build plus step took 1.81–2.10 s
after the dense prime. Reusing these times for a changed image would be
misleading. All 72 composites preserved source RGBA outside support and
all 48 constrained latent outputs preserved untargeted FP32 bytes.
Six cold/hit first steps matched exactly. Free and clamp first steps
also agreed within support. At four steps, median raw outside RGB MAE
against the decoded reference was 1.50, 0.15 and 0.27 respectively on
a 0–255 scale. Exact presentation uses the separate pixel composite.

The 19-run 90° probe includes a smaller centered 6 × 6 target and a
full-noise stress test. Three consecutive runs per size at σ = 0.55 gave
median warm denoise times of 2.43, 0.71 and 0.46 s at 256, 64 and 36
tokens under profiling. Host speed varied. Inside MAE rose from 1.75 to
3.14 and 5.07. Small σ mainly copied the kink. Full noise with the
reference wrist tokens cleared left a gap or artificial cuff even after
four steps. The vision encoder still saw the old wrist. Inspect
`comparison.html` and `score.json` before treating speed as useful.

The [student](../scripts/qwen_image21_scene_wrist_student.py) fits a ridge
readout over local features plus 32 fixed tanh projections. Each fold
holds out one angle, with the other two angles at both strengths used to
learn the four-step clamp delta. Median CPU prediction including features
and scatter took 0.193 ms over six cases, 31 timed repetitions each.
Median masked latent RMSE was 0.120 for the student, 0.109 for no change
and 0.056 for one full step. Student raw RGB MAE vs teacher was 2.20,
against 1.75 from unchanged latents. This baseline has no requested motion
input. One view and one noise realization cannot establish transfer.

#### Direction contrast

The [FFN tap](../benchmarks/image_studio/scene_wrist_trace.cr) is linked
only into this benchmark. The separate direction experiment uses the
45° source, full noise, all 256 editable tokens and raw decodes. The
up 30°, down 30° and hold 00° conditions have identical 127-slot layouts,
reference latents and noise. Capture gate and projected FFN values on the
cached t = 1 pass. Rank the 32 layers by RMS of the difference in gated
residuals across the two directional commands. Transplant four layers in
either direction using the original fused add, keeping the receiver's
attention state. Subsequent steps use the receiver normally. Capture
replay and an all-layer self-transplant matched the original latents.
Two runs reproduced all 23 shared files including the self-control PNG.

| First-step intervention | First output projection | Four-step projection |
| --- | ---: | ---: |
| Up into down, layers 30, 29, 28, 15 | 47.4% | 42.3% |
| Down into up, same layers | 42.0% | 36.9% |
| Up into down, layers 0, 2, 1, 4 | −8.8% | −6.1% |
| Down into up, same control | 8.2% | 9.7% |

The [assessment](../scripts/qwen_image21_scene_wrist_trace.py) projects
the final latent change onto donor minus receiver, divided by the squared
norm of that difference. The four-step top patches moved the dark
silhouette centroid 3.6 and 3.9 px toward the donor in a fixed distal
hand box. The direction persisted at thresholds 70, 90 and 110. At 90,
source / up / hold / down y was 99.3 / 108.2 / 116.9 / 123.5 px.
Even hold redrew fingers. Polar edge matching rejected all three angle
estimates. A sign-flipped delta about hold increased full latent L2 error
by 51% and 31% vs hold alone. See `trace/result/comparison.html` and
`trace/result/assessment.json`.

This establishes sensitivity to the command on one example. Layer selection
and testing used the same pair. The residual includes attention history
and appearance changes. Keep Studio unchanged. Next test a pose-conditioned
student on held-out views with known transforms, zero-motion identity,
visible anchor checks and direct geometric supervision. Re-evaluate after
changing the seed, pose, prompts, schedule, geometry, checkpoints, layer
order, prefix route or measurements.

### Multiscale wrist draft with FFN supervision

The [offline runner](../benchmarks/image_studio/scene_draft.sh) uses the
[feature connectivity](#decoder-feature-connectivity) cache, including its
Qwen control PNGs. Set `QWEN_IMAGE21_MODEL_DIR` and `QWEN_IMAGE21_GGUF`
as above. Build `build/bridge.o` and the native conditioning tool
`build/qwen_image21_prepare_native_conditioning` (override with
`QWEN_CONDITIONER`). Python needs CPU PyTorch, safetensors, NumPy,
SciPy, Pillow and OpenCV. Choose a new output directory.

```sh
PYTHONPATH=scripts python3 -m unittest discover -s spec -p 'qwen_image21_scene_draft*_spec.py'
PYTHON=python3 benchmarks/image_studio/scene_draft.sh "$CONNECTIVITY" "$NEW_RUN"
```

Open `comparison.html` alongside the resulting directories. The page
uses the saved PNGs and embeds the measurements from `report.json`.
`score.json` and `near/score.json` include negative controls. Inspect
`nets/*.json` for training losses and `timing.json` for individual requests.

**What the test predicts.** The toy has a fixed wrist. We constructed
[known in-plane rotations](../scripts/qwen_image21_scene_draft.py)
on seven IMG_6321 views at ±15°, ±30° and ±45°. We tested ±20° and
±34° on twelve IMG_6322 views, then on five other IMG_6321 views as a
follow-up with frozen weights. These are correlated views of one object.
Source palm and elbow coordinates come from the arm fixture. A source
feature component selects the hand. Five views use a manual limit at the
carton edge. Labelled cuff centers set training targets and evaluation
references. The held-out cuff is excluded from the preview inputs.
All methods use the same tapered rotation, foreground support and nearest
background donor. Real articulations, separate finger motion, revealed
surfaces and reliable background reconstruction remain untested. Some
references have small cuff notches, background fragments or clipping.

**Teacher.** The [native exporter](../examples/qwen_image21_scene_draft_ffn.cr)
encodes each resting and rotated 64 px patch at 256 px. Both use the
same noise (seed 123), σ = 0.35 and neutral text “A simple image.”
The [benchmark-only tap](../benchmarks/image_studio/scene_draft_ffn.cr)
subtracts the gated FFN output at rest from the gated output in the
known pose, before residual addition at layers 15, 28, 29 and 30.
Each 16 × 16 map contains 64 signed means of 64 adjacent hidden channels.
All four identical-input maps were zero. Among the 42 training pairs,
cosine nearest-neighbour retrieval excluding the same view recovered
the sign 39, 41, 42 and 42 times respectively, and the exact command
33, 30, 31 and 31 times. This measures responses to already rendered
turns. It cannot show whether a layer can generate a requested pose.

**Draft.** The [three-scale network](../scripts/qwen_image21_scene_draft_train.py)
has 32, 16 and 8 px stages, skip connections and 27,942 inference
parameters. It reads four local feature components, support, coordinates,
coarse flow and angle. It predicts a bounded inverse flow correction on
top of rotation about the elbow–palm midpoint. A zero gesture suppresses
the correction exactly. Smooth L1 weights the foreground. The optional
16 px head predicts RMS-normalized teacher maps with MSE weight 0.35.
We matched initialization, batches and AdamW schedules for 360 updates
with seeds 1729, 2903 and 4211. The shuffled control deranges the six
commands within each view. The auxiliary head is discarded at preview.
Even on all training pairs the final normalized teacher MSE was
0.968–0.975 vs 1.000 for a zero prediction and 0.969–0.973 with shuffled
targets. This particular head learned little of the FFN maps.

**Results.** The [scorer](../scripts/qwen_image21_scene_draft_score.py)
fits source gradients to the emitted PNG over −64° to +64° in 2° steps.
The primary fit allows ±1 px per axis. The independent orientation fit
uses rotated templates and allows ±8 px. Counts include weak, ambiguous
and search-boundary rejections as misses. Slash-separated counts in a cell
follow seed order. The last two columns give mean similarity of gradient
magnitudes over the distal hand against the synthetic target, first at
the intended position and then after only translation (±8 px per axis).
Values near 1 indicate agreement. Neither check counts individual fingers.

| Method | IMG_6322 within 5° of 48 | With realignment of 48 | IMG_6321 follow-up within 5° of 20 | Edges on 6322 | Aligned edges |
| --- | ---: | ---: | ---: | ---: | ---: |
| Known turn | 48 | 48 | 20 | 1.000 | 1.000 |
| Midpoint geometry | 37 | 48 | 8 | 0.716 | 0.911 |
| Mean training offset | 29 | 48 | 18 | 0.566 | 0.895 |
| Flow only | 20 / 25 / 22 | 46 / 43 / 45 | 19 / 19 / 16 | 0.518–0.552 | 0.852–0.855 |
| Flow + FFN | 22 / 20 / 20 | 44 / 44 / 45 | 19 / 19 / 16 | 0.521–0.540 | 0.847–0.863 |
| Flow + shuffled FFN | 20 / 22 / 21 | 44 / 42 / 45 | 20 / 20 / 16 | 0.523–0.550 | 0.843–0.867 |

On IMG_6322, the unchanged, erased and opposite controls scored 0/48
at position. A blurred reference still scored 48/48 yet its aligned
edge score fell to 0.740. The separate contour F1 failed to distinguish
blur consistently, so it is excluded from the decision. Median best
edge displacement grew from 2 px with geometry to 3.6–4.1 px with FFN.
For example, on 052 at −34° the first FFN draft fit −42° at position
and −34° after a (−1, +4) px search shift. Both leftward and rightward
arms lost accuracy across clips. The two radius-3 shoulder and body
disks were exact throughout. The area outside the hand also includes
the cuff and is not pixel-exact. Zero-command replay after alternating
poses recovered all 17 held-out source PNGs byte for byte.

**Latency.** The [preview harness](../scripts/qwen_image21_scene_draft_preview.py)
times a registered source already resident in the
[native renderer](../examples/qwen_image21_scene_draft_render.cr).
It alternates 48 geometry and 48 seed-1729 FFN drafts per primary run.
On M2 Max the two runs gave wall medians 14.92 and 15.07 ms, p95 18.88
and 19.63 ms. Geometry medians were 13.68 and 13.44 ms. The CPU network
plus upsampling took 0.66–0.67 ms. Native feature transport, upload,
final Metal projection and RGBA readback took about 13.1 ms. Wall time
includes map interchange and excludes PNG writing, browser display,
source encoding, full decoder execution and denoising. The first frame
of a new renderer using precomputed features took 954–964 ms. The next
view loads with first projection had medians 34–37 ms.

A fresh run matched all 172 FFN maps, tensors of nine checkpoints, 884
test PNGs (including controls and sources) and both score files byte for
byte. Keep this offline. The same-clip gains can largely be obtained with
a constant training offset. Next separate pivot estimation from rigid
finger transport and restrict learned deformation to the cuff. Retest on
independent real articulations before interpreting this as anatomy or
promoting a change. Recheck after changing crops, labels, maps, model,
layer order, teacher projection, precision, runtime or measurement.

### Wrist localization from Qwen queries

Run the [offline benchmark](../benchmarks/image_studio/scene_pivot.sh)
with the preceding draft experiment's cache, output, model settings and
dependencies. Allow about 5 GiB for the float32 attention captures alone.

```sh
PYTHONPATH=scripts python3 -m unittest discover -s spec -p 'qwen_image21_scene_*_spec.py'
PYTHON=python3 benchmarks/image_studio/scene_pivot.sh "$CONNECTIVITY" "$PRIOR_DRAFT" "$NEW_RUN"
```

Open `pivot-gallery.html` next to the generated folders. Select a command
in either row, change the final column, toggle markers or inspect the
direction control below. The initial pair shows median edge improvement
on IMG_6321 and median regression on IMG_6322 among cases of each sign.
The full measurements are in `results.json`, `direction_scores.json`
and `vae_control.json`.

**Question.** Can a query vector localize a wrist accurately enough to
rotate a hand? The [source crops](../scripts/qwen_image21_scene_pivot.py)
are centered at the rounded midpoint of a registered elbow and palm.
Seven rightward arms from IMG_6321 supply wrist labels. No held-out
wrist position, requested angle or turned image goes into the detector.
We use the same 5 + 12 held-out views and 20 + 48 synthetic rotations
as the previous experiment. Count a wrist once per view. These are
correlated observations of one rigid toy, with no ground truth for real
articulation or individual fingers.

**Capture and search.** A [benchmark-only Metal hook](../benchmarks/image_studio/scene_pivot_qk.cr)
captures Q and K immediately before and after RMS normalization and RoPE
in zero-based blocks 3, 10, 18 and 28. The [exporter](../examples/qwen_image21_scene_pivot_qk.cr)
uses neutral text, a 64 px source crop sampled at 256 px, σ = 0.05 and
seed 123 with a spatial permutation of noise per view. The first input
of every group is captured twice and checked byte for byte. The
[readouts](../scripts/qwen_image21_scene_pivot_query.py) operate on 8 × 8
candidate cells inside each 16 × 16 token grid, spaced 4 source pixels
apart. We compare a centered mean wrist Q to Q and K, an average of
per-head Q→K spatial softmaxes, and a ridge fit on Q or K with Gaussian
training labels. The spatial softmax excludes text and other tokens.
Pre-RoPE probes use unit vectors per head. Standardize scores within the
window and average the four layers equally, then refine the peak over
its immediate neighbors. Pre-RoPE features can still contain position
information from earlier layers.

**Results.** Median Euclidean wrist error is in pixels of the 192 px
source. Hits use the previous ±5° criterion with ±1 px translation.
The last column is mean distal gradient similarity at the requested
position on IMG_6322. The alignment and equal blend are exploratory
follow-ups after seeing errors on leftward arms.

| Method | IMG_6321 error | Hits / 20 | IMG_6322 error | Hits / 48 | Edges |
| --- | ---: | ---: | ---: | ---: | ---: |
| Midpoint | 8.32 | 8 | 4.76 | 37 | 0.716 |
| Decoder feature heatmap CNN | 9.27 | 8 | 7.90 | 23 | 0.546 |
| Mean Q→Q before RoPE | 4.39 | 19 | 10.08 | 14 | 0.521 |
| Mean Q→K after RoPE | 2.48 | 20 | 6.46 | 31 | 0.622 |
| Per-head spatial Q→K | 3.22 | 20 | 5.59 | 38 | 0.671 |
| Learned Q before RoPE | 3.01 | 20 | 6.05 | 29 | 0.612 |
| Learned K before RoPE | 3.29 | 20 | 5.46 | 31 | 0.623 |
| Learned Q with leftward crops reflected | 3.01 | 20 | 5.73 | 32 | 0.625 |
| Equal blend of aligned Q and midpoint | 4.41 | 20 | 4.35 | 38 | 0.690 |

The blend's mean IMG_6322 error rose to 5.09 px from 4.85 px. Its one
extra hit hides weaker edge placement. The learned Q alone recovered
48/48 orientations when allowed ±8 px translation, consistent with a
pivot placement error. K is competitive. These data do not single out
Q as a unique carrier of joint identity.

**Counterexamples.** Shift the crop by 8 px along each axis while keeping
the candidate centers fixed in the source. Median drift on IMG_6321 /
IMG_6322 was 9.33 / 15.11 px for centered post-RoPE Q→K and 0.42 / 2.53 px
for learned Q. This changes scene context and noise alignment as well
as position. It does not isolate the causal effect of RoPE.

Train a second linear probe with the label moved 8 px right, toward the
palm in training. Test the displacement between the two predicted peaks
on unreflected views. Horizontal sign agreed on 17/17, but only 16/17
had positive projection on the elbow-to-palm axis. The
[follow-up](../scripts/qwen_image21_scene_pivot_direction.py) uses every
clear arm from frames outside the original 24, including nearly vertical
arms. Of 19 arms in 14 frames, only 8 pointed toward the palm and 4
were within 45°. These additional views have no wrist labels. Applying
the same ridge procedure to flattened 4 × 4 patches of cached final VAE
features gave 17/19 and 12/19, yet the median wrist error on the original
IMG_6322 split was 11.78 px. Direction cannot certify pivot accuracy.

**Local correction.** The [heatmap CNN](../scripts/qwen_image21_scene_pivot_net.py)
averages predictions from three seeds on arm-aligned patches. At that
same predicted pivot the [local draft](../scripts/qwen_image21_scene_pivot_joint.py)
can only change the inverse flow in an 18 px strip around the hinge.
Training compares smooth and abrupt hinges at identical labelled pivots.
The FFN teacher uses the previous layers and noise settings with this
new contrast. In a radius-9 disk at the predicted pivot, mean absolute
RGB error against analytic smoothing fell from 3.97 to 2.03 on IMG_6322
with flow supervision alone. It was 2.21 with FFN and 2.33 with shuffled
FFN (one matched seed, 1729). Against the labelled turn all three still
had about 12.7 RGB error at the actual cuff, versus 4.24 at the midpoint.
A better transition cannot repair the misplaced joint. Only the flow
is restricted to the strip. Final convolution can affect adjacent pixels.

**Cost and scope.** On M2 Max the median instrumented Qwen forward was
1.13 s per crop excluding model loading, VAE encoding and disk export.
With the point cached, the median warm 192 px feature transport and
projection took 13.9 ms for learned Q, 14.3 ms for the midpoint and
15.4 ms for the local FFN variant, excluding PNG output and browser
display. The radius-3 body and shoulder disks were unchanged throughout.
Zero motion after alternating edits restored all 17 source PNGs exactly.

A repeat with fresh native captures, resumed after a Metal lease timeout,
matched all 1,264 Q/K arrays, 172 FFN maps and 952 newly rendered PNGs
byte for byte. All six checkpoint tensor sets and non-timing scores
matched. The repeated warm Q preview median was 14.8 ms. The gallery
also includes 272 reused reference and baseline PNGs.

Keep this offline. Try scoring candidates along a registered arm with
a geometry prior and reject ambiguous matches. Retest on independent
articulated motion before using automatic selection in Studio. Recheck
after changing registration, views, weights, taps, precision or scoring.

### Finding parts with a Qwen prefix

The [offline component benchmark](../benchmarks/image_studio/scene_search.sh)
uses the same Q4 GGUF, VAE, Metal bridge and neutral conditioning as
the wrist probe. It leaves the Studio arm detector unchanged. Allow
about 5.2 GiB per run for intermediate tensors. Use a fresh output
directory. The optional local control reuses the earlier wrist experiment.

```sh
PYTHON=python3 benchmarks/image_studio/scene_search.sh "$CONNECTIVITY" "$PRIOR_DRAFT/teacher/neutral" "$NEW_RUN"
ln -s "$PRIOR_PIVOT/render" "$NEW_RUN/render"
python3 scripts/qwen_image21_scene_search_wrist.py "$PRIOR_PIVOT" "$NEW_RUN" \
  --turns "$CONNECTIVITY" "$PRIOR_DRAFT" "$QWEN_IMAGE21_MODEL_DIR"
PYTHONPATH=scripts python3 -m unittest discover -s spec -p 'qwen_image21_scene_*_spec.py'
crystal spec spec/qwen_image21_scene_search_readout_spec.cr
```

Open `search-gallery.html` next to `frames/`. It starts with the median
and largest worst-view error on IMG_6322 for the selected method. Gold
rings mark eligible targets. Dashed rings mark excluded arms. See
`search.json`, `timing.json`, `prefix.log` and `wrist.json` for the scores.

**Whole crop.** We used all 38 registered 192 × 192 toy crops with at
least one clear arm. Seven IMG_6321 crops train the readout. Six more
from that clip and 25 from IMG_6322 test it. Mirroring each test input
before VAE encoding adds a paired control, with the same spatial noise
offset. No test palm, elbow, side, silhouette or cuff coordinate enters
the full-crop search. These are correlated views of one figurine. The
experiment excludes frames with no clear arm and cannot measure false
positives on empty scenes or detection of unrelated objects.

[Fit](../scripts/qwen_image21_scene_search.py) four centered ridge probes
on 256 image tokens from each 256 px input. The targets average Gaussian
maps over eligible points of the same part. Normalize Q and K per head
before fitting. The spatial attention control uses training prototype Qs
and test Ks after RMS and RoPE, with a softmax over the 256 image keys
per head. This omits text keys and differs from the model's full attention.
The VAE control uses clean packed latents, whereas the transformer sees
the neutral bundle at σ = 0.05. Refine one maximum per part over its
3 × 3 neighborhood. A hit is within 12 source pixels of any eligible
point. A joint hit requires the palm and elbow of the same arm.

| Features | Palm | Mirrored palm | Elbow | Same arm | Mirrored same arm |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training position prior | 4 | 6 | 4 | 2 | 6 |
| VAE alone | 23 | 24 | 18 | 12 | 14 |
| Isolated Q3, refitted | 22 | 24 | 15 | 9 | 13 |
| Isolated Q10, refitted | 22 | 21 | 13 | 7 | 9 |
| Q3 with preceding blocks | 27 | 27 | 18 | 14 | 21 |
| Q10 with preceding blocks | 27 | 27 | 22 | 16 | 18 |
| Q10 and Q18 averaged | 26 | 26 | 19 | 14 | 19 |
| Q3, Q10, Q18 and Q28 averaged | 27 | 25 | 16 | 11 | 19 |
| Spatial Q→K at layer 10 | 22 | 20 | 13 | 10 | 6 |
| VAE with length prior | 23 | 24 | 21 | 17 | 17 |
| Q3 with length prior | 27 | 27 | 20 | 18 | 23 |
| Q10 with length prior | 27 | 27 | 23 | 20 | 21 |

Every count is out of 31. The exploratory length prior keeps the palm
and reranks the elbow using the median and scaled median absolute deviation
of training forearm lengths, with a 6 px width floor. Q3 chose the same
nearest labelled palm in 26 of 27 double hits, Q10 in 23 of 27. On
`ninja22_044`, Q3 missed the scored palm by 96.1 px yet landed 2.6 px
from an excluded one. Q10 hit the shoulder in 8/31 and torso pin in
1/31. These peaks alone cannot safely choose the arm for a drag.

**What can be skipped.** The [native readout](../benchmarks/image_studio/scene_search_readout.cr)
uses a 64 KiB matrix and emits four points. The benchmark retains access
to the GGUF and builds the text cache separately for each route. It can
stop in the terminal block immediately after the fused QKV projection,
before RMS, RoPE, attention and FFN. It copies Q to shared storage and
fences the Metal command before leaving the stack. A second mode feeds
the projected image directly into the selected block, skipping every
earlier block. The resulting distribution changes. Reusing the original
Q3 and Q10 probes on isolated blocks found just 0 and 7 palms. Refitting
helps, but neither isolated route beat the clean VAE on this metric.

Two M2 Max runs gave these ranges of warm medians in ms, excluding model
load and the first cache-building frame. The total spans PNG read, VAE,
noise, transformer and Crystal readout. File comparisons and logging are
outside the timer. Some replay samples overlapped host tests.

| Route | Transformer through Q | Readout | Total |
| --- | ---: | ---: | ---: |
| Isolated Q10 | 23.2–23.3 | 5.6 | 141–142 |
| First 4 blocks through Q3 | 130–142 | 5.5–5.6 | 244–269 |
| First 11 blocks through Q10 | 376–456 | 5.6 | 497–589 |

The first pass with loaded weights and a cold cache took about 1.0 s for
Q3 and 1.5 s for Q10. In a separate four-input test retaining Q/K before
and after RoPE, median times for 4, 11, 19 and all 32 blocks were
132–137, 376–381, 656–668 and 1129–1144 ms respectively. Captured bytes
matched the full stack at every retained tap. On all 69 inputs Q3 and
Q10 matched the full run byte for byte. Isolated routes matched their
own exports. The two runs reproduced all 1,311 feature tensors and 69
VAE codes exactly. Native and offline coordinates differed by less than
0.00005 px on the 62 evaluated inputs with identical hit decisions.
Recheck after changes to the cached route, block order, weights, noise,
crop sampling or readout.

**Cuff transfer.** The [local follow-up](../scripts/qwen_image21_scene_search_wrist.py)
uses registered elbow and palm positions from the previous experiment.
It tests the component choice separately from full-crop detection.
The hybrid averages Q and K maps from 10 and 18, penalizes displacement
from the midpoint with widths of 8 px along and 4 px across the arm,
and falls back to the midpoint if the VAE decoder probe predicts the
wrong direction. All 17 labelled test arms passed this direction check.
The gate could not remove any misplaced endpoints on those arms.

| Local pivot | Median error 6321 / 6322, px | Turns within 5° 6321 / 6322 | Placed edges 6322 |
| --- | ---: | ---: | ---: |
| Midpoint | 8.32 / 4.76 | 8/20 · 37/48 | 0.716 |
| Q3 | 2.84 / 5.26 | 20/20 · 26/48 | 0.605 |
| Q10 | 3.12 / 3.62 | 20/20 · 30/48 | 0.646 |
| Hybrid | 2.22 / 4.46 | 19/20 · 33/48 | 0.663 |

Mean Q10 error on IMG_6322 rose to 8.01 px vs 4.85 for the midpoint.
Its median drift on shifted windows was 1.48 px vs 4.45 for Q3 and
15.15 for the layer 10 spatial softmax. The 68 midpoint controls
reproduced the previous PNGs exactly. Angles and edges measure placement
against synthetic turns on a rigid toy. They cannot certify finger anatomy.

For the other 19 arms from 14 views, two same-family model reviewers
marked the visible cuff in each source crop without detector outputs.
Their [estimates](../spec/fixtures/qwen_image21_scene_wrist_estimates.json)
disagreed by a median 2.26 source pixels and share potential biases.
Against their mean the median distances were 4.93 px for the midpoint,
7.49 for Q10 and 5.99 for the hybrid. Treat these as a sensitivity
check only. A future drag test should condition on which palm the user
actually grabbed, preserve the midpoint fallback, and evaluate on new
objects with real joint motion before changing the editor.

### Distilling Q3 part search into a latent student

Run the [distillation benchmark](../benchmarks/image_studio/scene_search_student.sh)
on the previous full search output and the same neutral conditioning bundle.
In addition to the search dependencies, training needs CPU PyTorch and Pillow.

~~~sh
PYTHON=python3 benchmarks/image_studio/scene_search_student.sh "$NEW_RUN" "$PRIOR_DRAFT/teacher/neutral" "$STUDENT_RUN"
~~~

**Scope.** Predict the four landmark maps of the preceding experiment.
The [Crystal student](../benchmarks/image_studio/scene_search_student.cr)
takes the clean 16 × 16 × 64 Qwen VAE code from a 256² crop. It scales
each token to norm 8, applies a 64→32 pointwise convolution, two residual
3 × 3 convolutions with ReLU, and a 32→4 pointwise readout. It shares
the teacher's peak refinement. The Q3S1 export contains 20,708 parameters
in little-endian float32, 82,836 bytes including the four-byte header.
One serial worker owns the reusable convolution buffers. Inference uses
Crystal and Accelerate on CPU. No text, transformer or registration is
needed once the code is available.

**Controls.** Seven training frames from IMG_6321 yielded 70 views with
four shifts, the unchanged view, and a reflection of each. Encode each
view again before extracting pre-RoPE Q3. The seven unchanged latents
and queries had to match the full run byte for byte. The teacher's
linear readout and the centered, whitened 32-component PCA basis both
fit those seven originals only. Train all five variants with identical
initializations and schedules for seeds 17, 29, 43, 61 and 83. Use
180 AdamW steps of 14 examples. Compare labels alone, a 50/50 average
of standardized label and teacher maps, and an auxiliary prediction of
the PCA targets with MSE weight 0.35. Discard that auxiliary head at
export. The shuffled control permutes the PCA targets spatially per view
while retaining the teacher maps. Export seed 17 before scoring.

**Results.** Each entry is a mean hit count across seeds on 31 held-out
views. Mirrors are a paired stress test. Joint hits require palm and
elbow on the same clear arm within 12 px each on the 192² source grid.
The rows below use raw peaks without the optional length prior.

| Input or supervision | Palm | Elbow | Joint | Mirrored joint | Joint on IMG_6322 / 25 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Linear VAE | 23 | 18 | 12 | 14 | 7 |
| Teacher Q3 | 27 | 18 | 14 | 21 | 8 |
| Labels, originals only | 18.2 | 11.0 | 8.6 | 7.2 | 3.2 |
| Labels, 70 views | 26.0 | 13.0 | 12.0 | 12.0 | 6.0 |
| Labels and teacher maps | 26.4 | 19.2 | 15.0 | 17.2 | 9.4 |
| Maps and features | 26.6 | 20.0 | 15.8 | 17.6 | 10.0 |
| Maps and shuffled features | 25.4 | 18.8 | 14.2 | 16.0 | 8.6 |

Augmentation explains most of the palm gain. The teacher maps helped
associate the elbow. The incremental advantage of aligned features
over maps alone was small and the mirrored joint score trailed Q3.
All views show the same rigid toy. The second clip includes 25 views
of this object, and nearby frames are correlated. This split was used in
earlier probes and cannot establish generalization to a new object.

The exported features student reached 27/31 palms on each orientation,
21/25 on IMG_6322, and the same labelled palm on both views in 26/31.
Q3 matched those counts with different misses. The student hit 15/31
jointly on originals and 16/31 on mirrors. The length prior made that
20/31 on each orientation. Shoulders reached only 2/31 on originals.
In the default gallery, the mirror of ninja22_048 moved the selected
peak to the sword side, 120.7 px from the labelled palm while Q3 was
4.5 px away. Keep this offline until a user-selected hand can be followed
through distractors. These tests establish neither wrist angles nor
complete pose recovery.

**Timing and repeatability.** Two runs with reversed route order on
M2 Max used the same 69 inputs. The cached student took 0.252–0.264 ms
median and 0.274–0.280 ms p95 over 50 warm calls per input including
normalization and four peak refinements. The teacher took 136.2–136.4 ms
median from the start of the transformer through the readout. PNG to
points took 152–154 ms for the student and 240–251 ms for Q3 excluding
the first call, with different VAE medians (152–154 vs 104–114 ms).
One student run overlapped host tests. The reversed run was separate.
Measure the full path directly whenever an encode is needed.

With fresh convolution allocations the student immediately after VAE
had a p95 of 8.63 ms. Reusing buffers brought the observed p95 to
0.31–0.53 ms with byte-identical score maps. Training twice reproduced
all five seed-17 exports byte for byte. The native student differed
from PyTorch by at most 0.000011 in raw scores and 0.00005 px in points
with identical hit decisions. The benchmark checks fresh VAE codes and
teacher taps against the originals. Inspect search-gallery.html,
seeds.json and timing.json in the run directory. Recheck on changes to
the encoder, readout, precision, preprocessing, split or hardware.

### Palm-conditioned arm selection

The [offline field benchmark](../benchmarks/image_studio/scene_click_field.sh)
uses the previous search and student output directories. It additionally needs
OpenCV for training views. Set QWEN_IMAGE21_MODEL_DIR to the same components
as in the student run. The optional browser check needs Playwright with Chromium.

~~~sh
PYTHON=python3 benchmarks/image_studio/scene_click_field.sh "$NEW_RUN" "$STUDENT_RUN" "$CLICK_RUN"
node benchmarks/image_studio/scene_click_field.cjs "$CLICK_RUN"
~~~

Open click-gallery.html at the root for the global student comparison or
in calibration/ for the paired two-view experiment. Click a palm, drag the
pointer, use arrow keys or select an exact example with a hand button.
References can be hidden. The initial point and buttons simulate labelled
palm clicks. Scoring follows the nearest labelled palm within 24 px in the
gallery. The benchmark always scores the originally requested hand, including
perturbed clicks. The prototype suggests joints only. It does not manipulate
pixels, rotate the limb or update the Studio rig.

**Design.** The global peak readout can return a single prediction on
a frame with two hands. The [Crystal field](../benchmarks/image_studio/scene_click_field.cr)
maps normalized clean Qwen VAE tokens and four unscaled frozen student
scores to six offsets per token. A pointwise 68→32 convolution feeds
three residual 3 × 3 convolutions with dilations 1, 2 and 4 and a 32→6
linear head. QCF1 stores 30,150 little-endian float32 parameters in
PyTorch order after four magic bytes. One worker owns the scratch space.
Keep the 16 × 16 × 6 field for an unchanged frame and weights. Reading
a different palm only requires bilinear sampling, multiplication by 48
and addition to the pointer on a 192² grid. A new crop, orientation, VAE,
student or field checkpoint requires a new field.

**Experiment.** Fit seven IMG_6321 frames with nine clear arms and seven
registered cuffs. Use 70 translated and mirrored views plus 224 additional
rotated, scaled and translated views, each encoded by the VAE. Assign
each token within 24 px of a labelled palm to the nearest training palm.
Regress displacements with Gaussian weights (sigma 10 px), normalized per
arm and joint. Omit absent cuffs. Use 320 AdamW steps at batch 16, cosine
decay from 0.002 to 0.00015, seeds 17, 29, 43, 61 and 83. Export seed 17
without selecting on test performance. The underlying Q3S1 student is fixed
throughout. Report originals separately from reflections and jitter.

Evaluate 47 clear arms on 31 frames, including 40 arms from IMG_6322.
An elbow or shoulder hit requires distance ≤12 px to that particular arm.
Wrist hits use ≤6 px on 17 registered cuffs. Another 19 provisional estimates
are scored separately and 11 unlabelled wrists are omitted. The free and
length-based controls approximate cuffs by midpoints. The geometry control
uses median training offsets with the horizontal direction chosen from the
click's half of the frame. The two rightmost columns require both clicks on
each of the 16 two-hand frames to pass. Selection means the predicted elbow
is closer to its requested elbow than the other one. Distance additionally
has its own strict count, independent of selection.

| Original view | Elbow / 47 | Shoulder / 47 | Wrist / 17 | Both selected / 16 | Both elbows within 12 / 16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Global peaks | 17 | 2 | 5 | 0 | 0 |
| Click and length prior | 21 | 2 | 5 | 6 | 1 |
| Click and median offsets | 19 | 9 | 5 | 14 | 1 |
| Field, seed 17 | 25 | 5 | 12 | 16 | 2 |
| Field, five-seed mean | 25.2 | 5.4 | 10.2 | 15.8 | 2.6 |
| VAE only, five-seed mean | 25.0 | 5.8 | 10.6 | 16.0 | 2.0 |
| Translations only, five-seed mean | 24.4 | 7.8 | 10.2 | 14.6 | 2.8 |

The field uses the image. Replacing it with each other original in the
same clip at the unchanged click reduced five-seed elbow hits from 25.2
to 14.8 on average, weighting each target arm equally. The frozen student's
four scores had no clear benefit over VAE tokens alone. Geometry by itself
already chose the nearer elbow for both hands on 14/16 frames. The strict
distance test remains essential. The field's wrist head also failed to beat
its own click-to-elbow midpoint consistently (10.2 vs 10.6/17 on average).
Seed 17 hit 25 elbows and 13 registered cuffs on mirrored views. On the
mirror of ninja22_048, the old palm peak was on the sword. With the click
supplied, elbow error fell from 16.9 to 5.3 px, shoulder error was still
19.3 px and the provisional wrist error was 3.4 px. With eight offsets per
palm on originals, seed 17 hit 198/376 elbows at radius 6 and 179/376 at
radius 12. The respective registered cuff counts were 79/136 and 66/136.
Mirrors, adjacent frames and offsets are correlated observations.

**Exploratory calibration.** The primary seed missed all 40 shoulders in
the other clip. In a separate experiment add only the first and middle
clear frames of IMG_6322 (018 and 058) to the training set, with their
registered cuffs and no provisional estimates. Train from scratch. Exclude
both anchors and all views within four frame indices of either. On the
same remaining 26 arms in 18 frames, mean elbow hits rose from 12.4 to
15.4, shoulder hits from 1.0 to 7.0, and joint hits from 0.8 to 6.8.
For seed 17, elbows regressed from 12 to 11 and shoulders rose from 0 to 5.
These are same-toy, within-clip diagnostics. The data do not establish
transfer to different figures. Keep the experiment offline. Test a separate
torso anchor and a local joint refinement before using the predictions to
bend a limb.

**Verification.** On M2 Max, 69 fresh PNG encodes had byte-identical latent
buffers to the search run. On the 62 held-out orientations in the first
run, PNG to latent took 150.1 ms median. Given cached latents, both networks
together took 0.576 ms median and 0.621 ms p95 over 30 warm calls per view.
Per-click arithmetic and allocation averaged 0.094 microseconds at the
median of batch means. These timings exclude UI events and painting.
Crystal vs PyTorch differed by less than 0.00005 px per coordinate, with
no changed distance decisions. Chromium reproduced Crystal's coordinates
on 1,598 primary and 884 calibration queries. A clean second run reproduced
all 20 field checkpoints, all 98 native fields and both sets of metrics
byte for byte. Its primary field median was 0.585 ms. Inspect metrics.json,
center.json and verified.json under each output directory. Recompute after
weights, labels, preprocessing, splits, numerical paths or hardware change.

### Torso-guided shoulder and elbow placement

Reuse the three unchanged search, student and click runs above. Supply a
fresh output directory on macOS with Accelerate. The optional browser
checks need Playwright and Chromium.

~~~sh
PYTHON=python3 benchmarks/image_studio/scene_torso.sh "$NEW_RUN" "$STUDENT_RUN" "$CLICK_RUN" "$TORSO_RUN"
node benchmarks/image_studio/scene_torso.cjs "$TORSO_RUN"
node benchmarks/image_studio/scene_torso.cjs "$TORSO_RUN/calibration"
~~~

Open torso-gallery.html and choose **Both hands** to compare the two
supplied palm clicks on one frame. The [offline prototype](../benchmarks/image_studio/scene_torso.cr)
predicts joint overlays only. The original Studio rig and pixels are unchanged.

**Method.** Fit a torso heatmap to the same 294 transformed views of seven
training frames. A 64→16 projection of normalized Qwen tokens feeds two
residual 3 × 3 convolutions and a one-channel head (5,697 parameters).
Train for 320 AdamW steps, batch 16, cosine decay from 0.003 to 0.00015,
using spatial cross-entropy against a Gaussian with sigma 9 px. QTB1–3
record the second convolution's dilation, followed by little-endian float32
weights in PyTorch order and three geometry values. Average the 3 × 3
neighborhood of the peak using softmax weights. Propose shoulders at
(±28, −33) relative to that center. Choose the proposal nearest the old
field's shoulder. Blend 75% of the shoulder-to-click midpoint shifted
down 3 px with 25% of the old elbow. Keep the wrist. The offsets are
medians from the original nine clear training arms, fixed across runs.
Recompute both cached predictions on a new frame, crop, orientation,
VAE or model checkpoint. Reuse them across clicks.

**Matched results.** Keep the previous 192² grid, 12 px threshold, 47
clear arms on 31 originals and five paired training seeds. A complete
pair requires both shoulders and both elbows to pass on the same frame.
The dilation comparison used these same views and is exploratory.

| Readout | Elbows / 47 | Shoulders / 47 | Both elbows / 16 | Complete pairs / 16 | Both selected / 16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Field, seed 17 | 25 | 5 | 2 | 0 | 16 |
| Guided, dilation 3, seed 17 | 38 | 13 | 9 | 2 | 15 |
| Field, five-seed mean | 25.2 | 5.4 | 2.6 | 0 | 15.8 |
| Guided, dilation 1, mean | 30.4 | 4.6 | 5.0 | 0 | 14.6 |
| Guided, dilation 2, mean | 32.2 | 10.8 | 6.2 | 1.2 | 14.4 |
| Guided, dilation 3, mean | 33.2 | 10.8 | 6.4 | 1.2 | 14.4 |

For seed 17, median elbow error fell from 11.72 to 8.26 px and shoulder
error from 26.05 to 18.58 px. Hand 1 went from 9 to 18 elbows and 0 to 8
shoulders out of 24. Hand 2 went from 16 to 20 elbows and stayed at 5
shoulders out of 23. Hand numbers follow fixture order. In IMG_6322 alone
the totals rose from 19 to 31 elbows and 0 to 9 shoulders out of 40.
Mirrors gave 25 to 33 elbows. Offsetting each click in eight directions
gave 198 to 273 elbows at radius 6 and 179 to 230 at radius 12 out of
376 each. On the separate two-view calibration split, mean elbow hits
rose from 15.4 to 19.0 and shoulders from 7.0 to 11.4 out of 26.
These correlated views all show the same figure.

**Controls and failure.** The torso itself hit only 6/31 for both detectors.
Refining elbows with the old shoulders still hit 25/47. Using the old
body detector with the new geometry hit 33 elbows and 9 shoulders. Giving
the true shoulder as an oracle yielded 46 elbows. Both chains passed on
ninja22_018 and 082. On 062 both hands chose the same shoulder. The
gallery warns about a shared proposal or an old shoulder within 6 px
horizontally of the predicted torso. Falling back on the latter condition
restored selection on 16/16 but cut dual elbow hits to 7/16. Keep the
warning advisory. Test view-dependent shoulder locations and local
arm-to-shoulder evidence before automatic bending. In 078 both labelled
shoulders project onto the same side of the torso.

**Replay.** Two runs matched all 20 torso checkpoints and 196 native
field and logit arrays byte for byte. Crystal and PyTorch agreed within
0.000028 px on the primary split. Chromium matched all 1,598 primary
and 884 calibration queries exactly. On M2 Max, 30 paired warm calls
per orientation gave median preparation of 0.575 vs 0.713 ms from cached
latents (p95 0.612 vs 0.764 ms). Median batch means for a click were
0.096 vs 0.154 microseconds. On 052 in headless Chromium, 80 paired
events after 16 warmups took 0.40 vs 0.45 ms to update the DOM and
16.6 ms each to the next animation callback. These exclude image encoding,
denoising and display latency. Inspect verified.json, center.json and
browser.json. Repeat after changes to the inputs, split, implementation
or hardware.

### Intervening on one palm token

The [offline Metal probe](../examples/qwen_image21_scene_influence.cr)
measures a directed response to one change in the Qwen Image 2.1 Q4
transformer. It does not change Studio. Use a neutral 256² text bundle
("A simple image.", seed 123), the same 192² crops resized to 256² and
the earlier 95% VAE / 5% shifted noise mix. Each of 16 × 16 packed tokens
covers a step of 12 source pixels. All frames show the same figurine.
The two hard frames were selected after earlier experiments.

**Intervention.** Keep the text prefix, noise and input fixed. Just before
normalization in block index 3, add and subtract a fixed random sign
vector times 10% of the source row RMS. This perturbs the shared residual
stream H3, including the inputs to Q, K and V. At each destination take the
RMS difference over 4,096 channels divided by twice that amplitude. A3 is
the attention output projection before gating. H4, H7 and H11 are residual
states after 4, 7 and 11 blocks. These are sampled rows of a directed
sensitivity matrix. Neither arm movement nor the full 256 × 256 matrix
was measured.

**Finding points.** Give only a labelled palm click at prediction time.
Use a 12 px hit radius. Outside 18 px of the click take the two strongest
H11 responses separated by more than 18 px, assigning the nearer peak to
the elbow. This found 5/47 elbows and 0/47 shoulders, including no hits
on 062 or 078. Fit a separate [linear readout](../scripts/qwen_image21_scene_influence_readout.py)
on nine clear arms in seven other frames. Use palm geometry alone or add
source-masked normalized response and its 3 × 3 mean. Test all 47 clear
arms on 31 frames. The maps in the viewer show these estimates as diamonds.

| Input | Elbows | Shoulders |
|---|---:|---:|
| Geometry | 24 | 10 |
| Geometry + H11 | 22 | 10 |
| Geometry + H11 of another image at the same coordinates | 24 | 10 |
| Geometry + H7 | 22 | 12 |
| Geometry + H7 of another image at the same coordinates | 24 | 9 |

H7 errors (elbow, shoulder) in px were (26.1, 32.6) and (7.6, 20.9)
on 062, (11.3, 11.0) and (11.7, 26.8) on 078. Arm 1 is the lower
palm in both views. Geometry alone passed the same four of eight points.
Propose two peaks per joint from the existing Q3 ridge method before
looking at the click. H7 and distance both scored 20 elbows and 2
shoulders. Even picking the better candidate using the labels would give
only 25 and 8. This particular proposal method limits the result.

**Choosing between two known joints.** On the 16 frames with both arms
clear, independently score both annotated candidate positions for each
source. Count ties as failures. H11 chose 30/32 elbows. H7 looked more
promising, so the additional direction and elbow interventions below are
exploratory. A successful chain requires both links on the same arm.

| Method | Palm → elbow | Palm → shoulder | Elbow → shoulder | Whole chain |
|---|---:|---:|---:|---:|
| Distance | 27 | 24 | 25 | 25 |
| H7 on a different view at identical source and target coordinates | 26 | 21 | 24 | 22 |
| H7, direction seed 17 | 32 | 21 | 30 | 30 |
| H7, direction seed 29 | 31 | 20 | 27 | 26 |

On 062 the lower palm is closer to the opposite elbow, yet its own
elbow responded 1.36 times as strongly on H7. On 078 the two shoulders
are 13 px apart. For the lower hand, the ratio of own to opposite
shoulder response rose from 0.80 at the palm to 1.07 at the elbow,
then fell to 0.63 at the elbow with the second direction. Both chains
passed on 062 for either direction. H7 reciprocal geometric means for
the two hard frames gave 4/4 elbow and 3/4 shoulder choices from the
palms. Joint annotations only enter these oracle diagnostics and training
labels, never the test-time coordinate estimator. Given *all six* points
and a one-to-one constraint, minimizing total Euclidean length already
resolved both chains in 16/16 frames. The evidence supports testing a
link score with better proposals and crossed limbs, not automatic rigging.

**Checks.** The exporter checks prefix reuse, a byte-identical no-op at
all five taps on the first frame of each invocation and exact isolation
of the H3 edit on every branch. The 12 repeated hard-case probes matched
all numeric maps. Across their 255 non-source cells the median H7
Spearman correlation was 0.993 at half amplitude and 0.942 for the
alternate direction. Re-encoding all 76 inputs reproduced the cached
latents byte for byte. On M2 Max the 64 primary pairs took median 944 ms
(p95 1,034 ms) each, including both instrumented forwards, snapshot
copies and map reduction. This excludes startup, encoding, the base
forward and JSON output. Keep this out of the drag loop.

**Replay.** Use the environment and link flags of
[scene_search.sh](../benchmarks/image_studio/scene_search.sh), the
existing Q/K exporter, a fresh output directory, and the directory of
all 86 resized, registered crops including the donor pool. Recompute
after changing the data, fixture order, weights, bundle, taps or kernels.

~~~sh
set -e
py="${PYTHON:-python3}"
probe=scripts/qwen_image21_scene_influence.py
"$py" "$probe" prepare "$OUT" "$FRAMES"
crystal build --release examples/qwen_image21_scene_influence.cr --link-flags="$link" -o "$OUT/influence"
"$QK_EXPORT" --latents "$OUT/images.json" "$OUT/vae" > "$OUT/vae.log"
QWEN_PIVOT_STOP_BLOCKS=4 "$QK_EXPORT" "$NEUTRAL" "$OUT/queries.json" "$OUT/taps" > "$OUT/queries.jsonl"
capture_influence() {
  "$OUT/influence" "$NEUTRAL" "$OUT/vae" "$OUT/requests/$2.json" "$3" "$4" > "$OUT/$1.jsonl"
}
capture_influence primary primary 17 0.1
capture_influence half hard 17 0.05
capture_influence other hard 29 0.1
capture_influence control control 17 0.1
capture_influence repeat hard 17 0.1
capture_influence elbows elbows 17 0.1
capture_influence donors donors 17 0.1
capture_influence second second 29 0.1
"$py" "$probe" analyze "$OUT"
"$py" scripts/qwen_image21_scene_influence_gallery.py "$OUT/examples.json" "$FRAMES" "$OUT/influence.html"
PYTHONPATH=scripts "$py" -m unittest discover -s spec -p 'qwen_image21_scene_influence*_spec.py'
~~~

Inspect results.json for direct and reverse response, control and
proposal scores, readout.json for fitted estimates, and influence.html
for both frames. Each map shows raw values on hover. The outlined source
is excluded from the shared color scale for the selected layer.

### Reading arm links from one Qwen pass

The [seven-block capture](../examples/qwen_image21_scene_heads.cr) uses the
same Q4 model, cached neutral prefix, noise offsets and 76 encoded inputs
as the intervention experiment. It saves raw Q/K, post-RMS/RoPE Q/K,
valid prefix keys and actual per-head attention outputs before the output
projection. One capture serves every click on that image. The extra passes
below are diagnostics only. No Studio inference path changes.

**Head selection.** Use zero-based blocks 3 and 6 and 32 heads per block.
The [offline readout](../scripts/qwen_image21_scene_heads.py) reconstructs
float32 reference log probabilities including all 12 valid text keys.
These scores need not reproduce Metal MMA rounding. For each annotated
palm–elbow and elbow–shoulder link, average the log probabilities in both
directions. Standardize against other tokens at the same distance (±6 px),
clip at ±3 and subtract the score at the same positions in the other
training views. Average over 18 links in nine arms on seven IMG_6321
frames. Select the top two heads per block and match each to an unused
head in that block by training RMS of its attention output.

| Selected | Selected in leave-one-frame-out fits | Matched |
|---|---:|---|
| B3 H27 | 6/7 | B3 H26 |
| B3 H05 | 4/7 | B3 H24 |
| B6 H07 | 4/7 | B6 H16 |
| B6 H18 | 5/7 | B6 H28 |

Given both candidate positions on 16 two-arm test frames, these four
heads chose 31/32 elbows from the palm and 23/32 shoulders from the
elbow. The matched heads got 28 and 14, the mean of all 64 got 28 and
17, and a different view at the same coordinates got 19 and 16.
Distance **between token centers** got 26 and 25. This test supplies
the joints and cannot establish localization.

**Finding unseen coordinates.** Center raw Q, K and aggregated values
over the image, then unit-normalize each kind and head independently.
Project the resulting 1,536 features onto the first eight right singular
vectors of 27 training contrasts (palm, elbow and shoulder against a
24–48 px annulus). They explain 88.6% of the training contrast energy.
Fit the previous geometry ridge with incoming/outgoing click edges,
projected features and their products with the clicked features.
An exploratory paired decoder additionally scores all 256² joint pairs
using the training distribution of shoulder offsets from the elbow,
mirrored according to the candidate forearm. This favors extended arms.
It was introduced after seeing the large shoulder miss on 078.

| Input | E ≤12 /47 | S ≤12 /47 | Both /47 | Both and closer to own joints /32 |
|---|---:|---:|---:|---:|
| Geometry | 24 | 10 | 9 | 6 |
| Geometry + selected attention | 28 | 14 | 13 | 9 |
| Geometry + eight features | 28 | 13 | 11 | 7 |
| Selected attention + rank 8 with geometry | 30 | 12 | 11 | 8 |
| Same model with another image at the same click | 17 | 9 | 3 | 2 |
| Random eight axes in place of the learned eight | 27 | 10 | 9 | 5 |
| Axes 9–16 in place of the first eight | 29 | 16 | 15 | 10 |
| Paired geometry | 22 | 15 | 14 | 8 |
| Paired selected + rank 8 | 29 | 15 | 14 | 7 |
| Paired matched + rank 8 | 31 | 15 | 14 | 7 |
| Paired selected + rank 8 with another image | 14 | 10 | 5 | 1 |

The final column uses only the 32 arms with two clear annotations.
On 062 the paired readout missed the lower elbow and shoulder by
14.5 and 38.3 px. Upper errors were 9.1 and 6.8 px. On 078 the
upper errors were 11.8 and 9.7 px, down from 11.8 and 54.8 px without
the pair prior. Lower errors were 1.1 and 10.7 px, but that shoulder
prediction was closer to the opposite shoulder. Only two of four chains
passed both tests. Matched heads and other axes remain competitive.
The readout uses image content, but these measurements do not identify a
unique connectivity subspace. All 31 test frames show the same figurine,
and the two hard views were previously inspected.

**Path intervention.** In a [separate diagnostic](../examples/qwen_image21_scene_heads_patch.cr)
repeat the earlier ±10% H3 changes, restoring the selected heads' value
aggregates at all image positions before the output projection to their
unperturbed values. Check the restored and untouched lanes bitwise,
including a zero-change control. For directions 17 and 29, the number
of correct H7 chains among known candidates changed from 30 and 26 to
31 and 26. Matched restoration left both counts unchanged. The own
elbow response decreased by 3.0% and 1.7%, the opposite elbow by 8.9%
and 10.2% (geometric mean over 32 arms). Cells at corresponding distances
decreased by 2.2% and 1.2% versus 5.8% and 7.3%. Location explains part
of this contrast. The selected heads carry signals to distractors as well.
Their necessity for arm binding has not been established.

**Replay.** Use the previous intervention directory as PREV with its
requests, latents and traces. Use the same flags, bundle and resized
frames. On M2 Max, capture across 38 primary inputs took 275 ms median
and 315 ms p90 with taps and prefix reuse, excluding startup, VAE and
file output. Once attention maps and projections were already in memory,
the Python readout took about 0.19 ms median per click and 0.52 ms
with pairing. These timings exclude loading and preparing the maps.
Recompute after any changes to model, preprocessing, taps, labels or split.

~~~sh
set -e
mkdir -p "$RUN"
probe=scripts/qwen_image21_scene_heads.py
crystal build --release examples/qwen_image21_scene_heads.cr --link-flags="$link" -o "$RUN/heads"
"$RUN/heads" "$NEUTRAL" "$PREV/vae" "$PREV/images.json" "$RUN/taps" > "$RUN/capture.jsonl"
"$py" "$probe" select "$PREV" "$RUN"
"$py" "$probe" evaluate "$PREV" "$RUN"
"$py" "$probe" click "$RUN" ninja22_078 54 86 --paired
"$py" scripts/qwen_image21_scene_heads_gallery.py "$RUN/examples.json" "$FRAMES" "$RUN/heads.html"
crystal build --release examples/qwen_image21_scene_heads_patch.cr --link-flags="$link" -o "$RUN/patch"
for group in selected control; do
  for seed in 17 29; do
    suffix=""
    if [ "$seed" = 29 ]; then suffix="-29"; fi
    "$RUN/patch" "$NEUTRAL" "$PREV/vae" "$RUN/patch-requests.json" "$seed" 0.1 \
      "$RUN/$group-heads.json" > "$RUN/patch-$group$suffix.jsonl"
  done
done
"$py" "$probe" patch "$PREV" "$RUN"
PYTHONPATH=scripts "$py" -m unittest discover -s spec -p 'qwen_image21_scene_heads_spec.py'
~~~

### Native Qwen 4 Vision and palm-conditioned localization

The [native encoder](../src/ml/models/qwen4/metal/vision.cr) reads 333 BF16
vision tensors from the indexed MLX Qwen4-35B-A3B checkpoint. It reuses
Qwen3-VL patch preparation, position interpolation and spatial RoPE, with
the Qwen 4 patch layout, 27 bidirectional blocks and 2048-wide merger.
Crystal handles PNG preparation and the [click readout](../benchmarks/image_studio/qwen4_vision_click.cr).
Metal runs the patch projection, transformer and merger. The MLP uses
48 zero channels after 4304 so both projections use blocked BF16 matrices
with the same K32 reduction order for the learned channels.
This is a standalone tower for a single already-sized image, without a
language model, video input or a change to Studio's default rig.

Dimensions must be multiples of 32 with 65,536 to 1,048,576 pixels in
total. Qwen3-VL retains its previous edit limit. The trained probe is
specific to 256 × 256 inputs and palm coordinates on the original 192 ×
192 crop. A tap is the residual stream **after** a block, before spatial
merging, in 2 × 2 group order. These experiments do not isolate Q vectors
or establish the causal role of any attention head.

**Checks on Apple M2 Max.** The [offline CPU FP32 reference](../scripts/qwen4_vision_reference.py)
uses the MLX convolution layout directly. On 062, 078 and three RGBA
patterns (288 × 320, 736 × 768 and 1024 × 1024) all 145 comparisons
of embedding, blocks 0–26 and merger passed at relative RMS ≤ 5e-5.
The maximum was 1.80e-5. Deliberately interpreting the packed 062 input
as row-major gave 0.74. This is numerical agreement with a separate
mathematical implementation. It does not claim bitwise parity with an
external BF16 runtime. Changing the K/V layout preserved all 2204
captured tensors on 76 primary and control inputs byte for byte.

**Readout.** Fit rank-eight spatial contrasts and a ridge predictor of
two score maps separately per block. Select by leave-one-frame-out mean
joint error on seven training frames (nine arms), refitting both stages
in every fold. Block 22 scored 10.048 px and block 5 scored 10.063 px.
Evaluate on 31 other frames of the same figurine. A strict hit requires
both joints within 12 px and each closer to the selected arm than to the
other arm. Only 32 of 47 arms have both sides annotated. The donor
control replaces the image while retaining the palm coordinates.

| Inputs | Elbow ≤12 / 47 | Shoulder ≤12 / 47 | Both ≤12 / 47 | Strict / 32 |
| --- | ---: | ---: | ---: | ---: |
| Click geometry | 24 | 10 | 9 | 6 |
| Block 22 and click | 32 | 11 | 9 | 6 |
| Block 22 and donor | 23 | 7 | 5 | 2 |
| Geometry with segment prior | 22 | 15 | 14 | 8 |
| Block 22 with segment prior | 30 | 13 | 11 | 6 |

Block 22 found the upper arm on 062 (9.2 and 5.3 px errors). The lower
arm missed by 14.8 and 40.8 px. On 078 the upper errors were 26.9 and
26.7 px. The lower errors were 1.6 and 11.0 px but the predicted shoulder
was closer to the opposite one. Inspecting the test sweep afterwards,
blocks 2–6 each found the upper arm on 062 and the lower arm on 078.
No single tested block with either readout solved more than two of four.
The unpaired readout sometimes maps both palms to the same joint.
Test joint assignment across both arms on fresh views before choosing
a block for automatic manipulation.

At `2bc3445a`, direct and cached Crystal inference agreed on 47 clicks, with
maximum coordinate deviation below 5e-7 px from the offline readout.
Across 30 warm frames the median from PNG read through prediction was
59.9 ms, including 50.5 ms GPU and 3.9 ms for projection and readout
(component medians). Loading resident weights took 865 ms with warm
file caches. Peak process RSS was 2.02 GiB. Reusing a projected frame
took 0.088 ms median per click over 940 calls, excluding UI and I/O.
The separate 1024 × 1024 pattern took 16.65 s GPU in capture mode.
Do not extrapolate the small-crop latency to full-resolution frames.

**Ordered attention and prefixes.** An isolated five-block profile of
the original tower at 4096 patches measured 627 ms per attention block
against 18 ms for QKV, output and both MLP projections combined. At
256 patches the MLP cost more than attention.

The [vision kernels](../src/ml/metal/kernels/qwen4/vision.metal) reuse
K/V across queries as in [Qwen 4](../src/ml/metal/kernels/qwen4/attention_flash.metal)
and separate packed score calculation from ordered value accumulation
as in [Inkling 2](../src/ml/metal/kernels/inkling2/inkling2_prefill_ordered.metal).
Each of 16 bidirectional heads has 72 channels. RoPE packs Q/K by channel
and V by patch. Eight queries share each read of four keys. Softmax keeps
the original 128-thread reduction and each output accumulates all values
in ascending patch order. An incomplete tile duplicates four queries
and discards those outputs. The key span is always the real patch count.
No causal mask, FP16 cache or online softmax is used. A 2048-query panel
needs at most 32 MiB inside the existing QKV/MLP scratch allocation.
Resident Metal allocation grew from 850.6 to 854.0 MiB with MLP padding.

On M2 Max, byte comparisons against the prior native implementation passed
for all 2204 tensors on 76 Scene Lab inputs and 261 tensors in a separate
nine-input sweep (including 062 and 078 again, a 34 × 34 patch grid and
the maximum grid). The five stored CPU reference cases passed all 145
comparisons with maximum relative RMS 1.80e-5. A synthetic 18 × 18 grid
passed the Metal API and shader validation test. Recheck after changes
to the checkpoint, kernel compiler, tile geometry or buffer lifetimes.

**Full tower latency on M2 Max.** Run the old and new release executables
in ABBA then BAAB order. Each process encoded the same 31 crops and
four 512, two 768 and one 1024 square patterns, without taps or readout.
Discard the first four crops and take the median per size, then the median
of four runs per version. All merged outputs matched. Times in ms exclude
model loading and file writes. Wall time includes PNG input and encoding.

| Side | GPU before | GPU after | GPU speedup | Wall before | Wall after |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 63.9 | 42.2 | 1.51× | 70.0 | 47.8 |
| 512 | 621.3 | 208.8 | 2.98× | 640.0 | 225.3 |
| 768 | 2835.6 | 823.7 | 3.44× | 2876.8 | 864.1 |
| 1024 | 18135.1 | 2357.4 | 7.69× | 18223.6 | 2421.5 |

For the lowest observed latency, compare the fastest individual warm
frame on each build in these same eight runs. Keep both sample counts
equal within each row. The medians above describe typical shared-host
performance. The minima below are observations, not hardware limits.

| Side | Frames per build | Best GPU before (ms) | Best GPU after (ms) | Speedup |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 108 | 49.68 | 40.13 | 1.24× |
| 512 | 16 | 443.60 | 174.47 | 2.54× |
| 768 | 8 | 2310.53 | 552.83 | 4.18× |
| 1024 | 4 | 18070.04 | 1456.91 | 12.40× |

The two 256 minima came from different crops. Comparing each crop's
best of four against its own baseline gave a median 1.29× speedup
(range 1.23–1.48× across 27 crops). Larger sizes repeat a single pattern
per size. The runs lack synchronized GPU frequency, temperature and
per-process utilization traces, so the cause of individual stalls is open.

Concurrent host work varied. The four 1024 GPU times spanned 18.07–18.36 s
before and 1.46–2.59 s after. These are observed ranges on a shared host.
Maximum process RSS across these runs was 2.05 GiB before and 2.08 GiB
after. Median model load was 850 and 858 ms respectively, with a
12.3 s outlier on the new build. There is no cold-start speedup claim.

`encode_until` and `--stop-at N` return the hidden state after zero-based
block N without running later blocks or the merger. Use an exact matching
readout. A block-5 prefix cannot feed a predictor fitted on block 22.
Blocks 0, 5, 22 and 26 matched the corresponding full captures byte for
byte. All 47 block-22 predictions matched the full tower. This shortens
the work on a new frame. A cached click on an unchanged frame still
requires only the readout.

In a separate forward/reverse pass over the same 31 crops, the median
PNG-to-prediction time after four warmups was 80.6 ms originally, 62.5 ms
for the new full tower and 50.2 ms stopping at block 22. Stopping at
block 5 took 15.0 ms from PNG to features alone (9.8 ms GPU). These
timings exclude model load, disk output and UI latency.

**One palm per prefix.** Refit the same rank-eight predictor separately
on blocks 2–6 and 22. Block 5 led the early blocks on the seven training
folds. The previous sweep already examined these 47 test clicks, so this
is a paired replay on one figurine. Distances are in the original 192 × 192
coordinates. Each joint must be within 12 px. Strict hits also require
correct arm assignment on the 16 frames with two labelled arms.

| Block | Elbow / 47 | Shoulder / 47 | Both / 47 | Strict / 32 | Mean joint error (px) | Frame min / median (ms) | Cached min / median (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 28 | 13 | 13 | 9 | 19.81 | 14.84 / 16.37 | 0.079 / 0.090 |
| 3 | 27 | 13 | 12 | 8 | 20.63 | 14.22 / 16.07 | 0.079 / 0.090 |
| 4 | 25 | 13 | 12 | 9 | 21.11 | 15.62 / 16.78 | 0.080 / 0.091 |
| 5 | 27 | 14 | 14 | 9 | 18.05 | 16.93 / 17.69 | 0.079 / 0.092 |
| 6 | 27 | 14 | 13 | 8 | 19.76 | 18.56 / 19.23 | 0.079 / 0.093 |
| 22 | 32 | 11 | 9 | 6 | 17.53 | 41.93 / 42.98 | 0.079 / 0.090 |

Each M2 Max series used a resident tower, four extra warmups, then 47
single-palm requests with fresh 256 × 256 encodes. Pool four series in
forward, reverse, rotated and reverse-rotated order (188 samples per
block). Frame time covers PNG read through native coordinates, excluding
model load, tap writes and UI. Cache hits include lookup and localization
after projection (20 × 47 calls per block). Host load was uncontrolled.
Comparing the fastest of four for each matched click, block 5 was
2.37–2.51× faster than 22. All 1,224 prefix tensors including warmups
matched the full captures byte for byte. Direct and cached predictions
agreed exactly, within 4.25e-7 px of the offline scores' coordinates.

Block 5 gained six strict hits and lost three against 22. Replacing the
image with its donor reduced its strict hits to 3/32. At 062 the lower
palm still selected the wrong shoulder (40.7 px error). At 078 its lower
palm found the correct elbow and shoulder (1.4 and 6.9 px). The upper
palm missed both (18.8 and 20.3 px). No tested single block solved both
arms on the same frame. On 13 of 32 clicks block 5 put the shoulder
closer to the opposite annotation. Keep automatic rigging unchanged
and test joint assignment across both palms on new views.

**Replay.** Set MODEL to the MLX directory, PREV to the earlier
intervention directory containing images.json and requests, FRAMES to
the resized PNG directory, RUN to a fresh output directory and py to a
Python with NumPy, SciPy, Pillow and PyTorch. The reference and fitting stages
are offline. The native executables need no Python at runtime. Repeat
after changes to weights, preprocessing, kernels, split or annotations.

~~~sh
set -e
mkdir -p "$RUN"
link="-fuse-ld=/usr/bin/ld $PWD/build/bridge.o -framework Metal -framework Foundation -lc++"
crystal build --release examples/qwen4_vision.cr --link-flags="$link" -o "$RUN/vision"
crystal build --release examples/qwen4_vision_click.cr -o "$RUN/click"
"$RUN/vision" "$MODEL" "$PREV/images.json" "$RUN/taps" --capture > "$RUN/capture.jsonl"
ref=scripts/qwen4_vision_reference.py
"$py" "$ref" encode --model "$MODEL" --out "$RUN/ref" "$FRAMES/ninja22_062.png" "$FRAMES/ninja22_078.png"
for id in ninja22_062 ninja22_078; do
  "$py" "$ref" compare --reference "$RUN/ref" --native "$RUN/taps" --stem "$id"
done
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$py" scripts/qwen4_vision_scene_probe.py \
  --taps "$RUN/taps" --images "$PREV/images.json" --requests "$PREV/requests" --output "$RUN"
"$RUN/vision" "$MODEL" "$RUN/palms.json" "$RUN/direct" --readout "$RUN/readout.json" > "$RUN/direct.jsonl"
"$RUN/vision" "$MODEL" "$RUN/palms.json" "$RUN/early" --stop-at 22 --readout "$RUN/readout.json" > "$RUN/early.jsonl"
for file in "$RUN"/early/*.layer22.f32; do cmp "$file" "$RUN/taps/${file##*/}"; done
crystal build --release spec/qwen4_vision_metal_spec.cr --link-flags="$link" -o "$RUN/metal_spec"
QWEN4_VISION_MODEL="$MODEL" MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 "$RUN/metal_spec"
"$RUN/click" "$RUN/readout.json" "$RUN/taps" "$RUN/clicks.json" > "$RUN/cached.json"
"$py" scripts/qwen_image21_scene_heads_gallery.py "$RUN/examples.json" "$FRAMES" "$RUN/vision.html"
crystal spec spec/qwen4_vision_click_spec.cr spec/qwen4_vision_weights_spec.cr spec/qwen3vl_vision_spec.cr
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$py" scripts/qwen4_vision_scene_probe.py \
  --taps "$RUN/taps" --images "$PREV/images.json" --requests "$PREV/requests" \
  --blocks 2 3 4 5 6 22 --output "$RUN/fit"
"$py" scripts/qwen4_vision_prefix_bench.py --vision "$RUN/vision" --click "$RUN/click" \
  --model "$MODEL" --fit "$RUN/fit" --taps "$RUN/taps" --output "$RUN/replay"
"$py" scripts/qwen_image21_scene_heads_gallery.py "$RUN/fit/examples.json" "$FRAMES" "$RUN/prefixes.html"
PYTHONPATH=scripts "$py" -m unittest discover -s spec -p 'qwen4_vision*_spec.py'
~~~

### Transfer and occlusion results

The control uses the old rectangular context on the **same** plate and
pose via `plate-decode`. Compare the sword handle to the source in
[30,82) × [19,97), intersected with the silhouette eroded by 2 px (1,174
pixels). Edge F1 matches Canny edges within 2 px. The old square metric
measures RGB MAE against a separately decoded clean plate inside the
ninja crop, excluding a 4 px dilation of the figure and any other layer.
All MAEs are on a 0–255 scale. The source has ten distinct recognized
dictionary words plus the Drug Facts heading.

| VAE / plate | Handle MAE, control → cutout | Edge F1 | Words | Old square MAE |
| --- | ---: | ---: | ---: | ---: |
| Qwen / Slate | 1.46 → 1.43 | 1.000 → 1.000 | 8 → 10 | 60.64 → 0 |
| Qwen / Sand | 1.45 → 1.43 | 1.000 → 1.000 | 7 → 10 | 51.34 → 0 |
| Ideogram / Slate | 12.96 → 1.41 | 0.857 → 0.950 | 10 → 10 | 57.95 → 0 |
| Ideogram / Sand | 12.47 → 1.41 | 0.811 → 0.950 | 9 → 10 | 55.95 → 0 |

The extra placement also retained the heading and all ten control words.
This test cannot certify every letter or the quality of the estimated
silhouette. At the moved pose on each plate, all 208,790 background,
13,750 ninja and 36,100 panel RGB pixels with a single owner throughout
their 3 × 3 neighborhood matched independent native layer decodes exactly.
The other 3,504 pixels straddle a layer boundary. Their mean absolute
difference from hard selection of isolated RGB ranged from 8.09 to
16.53, with a maximum single-channel difference of 84. These values
measure how much the final projection mixes the layers. There is no
photographic reference for this seam.

Two codecs × two backgrounds × ten states gave 40 exact matches with a
separate NumPy packet calculation and 40 byte-identical PNG replays in
fresh processes. In all eight shutter cycles the hidden layer had zero
visible positions and a zeroed export slot. Both the restored packet and
PNG matched the moved pose before cover byte for byte. Extra states test
partial overlap, full occlusion behind the panel and a depth tie.
Changing Slate to Sand and back under a closed shutter also reproduced
the reference for each destination on both objects and both codecs. Exact
return measures additional occlusion loss separately from VAE losses.

On M2 Max, eight cached 512² decodes per VAE (move, two returns and
extra position on each plate) took a median 69.1 ms for Qwen and 49.6 ms
for Ideogram. The first render after selecting the codec took 2.83 s
and 1.58 s respectively. Replacing only the plate took 1.39 s and 1.08 s.
The median cost of assembling a packet alone over 20 poses per codec was
0.40 ms and 0.44 ms. Server times include PNG output for decode requests
and exclude browser and network latency. The first shutter can incur a
separate cache miss.

## Earlier rectangular modes

Without the extended bank, or when selecting one of the earlier modes,
each square includes its original surroundings. The following measurements
use the original neutral background and a different handle metric.

For each VAE the read-only bank stores a neutral plate and two codes per
object. All are little-endian float32 with 64 channels for Qwen and 128 for
Ideogram. Neither code is updated from the visible scene.

* **Direct token copy** uses the isolated 12 × 12 code. Import requires
  its bytes to match the archived video observation.
* **With surrounding tokens** uses a second encode of the same observation
  centered on a fixed neutral 512² input at import. Save its central 20 × 20
  tokens, including four rings around the 12 × 12 core. The other object
  and eventual destination are absent. This changes the encoding of the
  core too. The comparison measures the whole change, not the rings alone.

On every pose, select the frontmost core at each cell. The box wins depth
ties. Copy the owner's token without blending. Only unowned cells receive
context, with weights 1, 0.75, 0.5 and 0.25 from inside out. Give the
plate the remaining nonnegative weight and normalize the sum. Suppress all
rings of a fully covered object. Export either observation or the resulting
scene as float32. No pixel correction follows the native decode.

### Rectangular baseline results

The reference for detail is the original video crop. Handle MAE averages
absolute RGB error on the 0–255 scale in the rectangle [30,82) × [19,97).
Edge F1 allows a two-pixel displacement and includes nearby contours.
Count distinct dictionary words recognized by OCR in both the panel and
the source, with ten eligible words. Check the heading separately. These
measures cannot certify the entire sword or every letter.

| VAE and placement | Handle MAE ↓ | Edge F1 ↑ | Words | Drug Facts |
| --- | ---: | ---: | ---: | --- |
| Qwen isolated | 1.97 | 1.000 | 10/10 | yes |
| Qwen moved, direct | 4.02 | 0.965 | 1/10 | no |
| Qwen moved, context | 2.01 | 1.000 | 8/10 | yes |
| Ideogram isolated | 2.11 | 1.000 | 10/10 | yes |
| Ideogram moved, direct | 23.40 | 0.957 | 9/10 | yes |
| Ideogram moved, context | 6.76 | 0.973 | 10/10 | yes |

A further placement kept the heading and 7/10 words for Qwen, 10/10 for
Ideogram with context. On the main move, background pixels with mean absolute
RGB error above 45 fell from 5,465 to 6 for Qwen and 248 to 0 for Ideogram.
Some colored artifacts remain at other positions. The context choice was
tuned on these observations. Retest on new objects and backgrounds.

For each VAE and assembly mode, check start, move, cover ninja, restore,
cover box, restore and an additional position. All 28 scene codes matched
a separate NumPy calculation for all 1,024 cells. All 28 PNGs matched
offline replay through the same native codec. Each full cover left 0/144
cells visible for the covered object. All eight returns reproduced the
**moved pose immediately before cover** byte for byte in both latents and
PNG. This comparison isolates occlusion loss from placement and VAE loss.

Median server times over the seven contextual states on M2 Max were
0.113 ms and 0.187 ms for assembly alone (Qwen and Ideogram), 2.327 s and
1.200 s for assembly plus one-shot native decode including startup. These
exclude browser and network time. The interactive proxy has a separate path.

## Reproduction

Use the [native Studio build setup](latent_scene_graph.md#reproduction)
with absolute paths for QWEN, GGUF, IDEOGRAM and LAB. Build the codec
and Studio there, and keep the four VAE environment switches from that
setup. VIDEO points to the local registered video archive with `crops/`,
`qwen/z/` and `ideogram/z/`. OUT must be a new directory. No recordings,
weights or derived image data are distributed with the code.

```sh
export CODEC="$LAB/codec"
crystal run examples/qwen_image21_scene_memory_prepare.cr -- "$VIDEO" "$OUT" "$CODEC" "$QWEN" "$IDEOGRAM"
crystal run examples/qwen_image21_scene_cutout_prepare.cr -- "$OUT" "$CODEC" "$QWEN" "$IDEOGRAM"
crystal build --release examples/qwen_image21_scene_cutout_replay.cr --link-flags="$link" -o "$OUT/replay-cli"
export COGNI_IMAGE_SCENE_MEMORY_DIR="$OUT/bank"
export COGNI_IMAGE_SCENE_CODEC="$CODEC"
export COGNI_IMAGE_SCENE_QWEN_DIR="$QWEN" IDEOGRAM46_BF16_MODEL_DIR="$IDEOGRAM"
"$LAB/studio" "$QWEN" "$GGUF" "$OUT/studio-root" 18977
```

In another shell with the same variables, use NumPy, Pillow, OpenCV,
the video evaluation dependencies and the local Chromium test setup.

```sh
set -e
URL=http://127.0.0.1:18977
swiftc -O scripts/qwen_image21_video_ocr.swift -o "$OUT/ocr"
python3 scripts/qwen_image21_scene_cutout_verify.py "$OUT" "$URL"
python3 scripts/qwen_image21_scene_cutout_score.py "$OUT" --ocr "$OUT/ocr"
node --test web/qwen_image21_studio/scene_memory.test.js
node benchmarks/image_studio/scene_lab_cutout.cjs "$URL"
node benchmarks/image_studio/scene_lab_memory.cjs "$URL" "$OUT/browser" --decode
for m in qwen ideogram; do
  weights="$QWEN"
  if [ "$m" = ideogram ]; then weights="$IDEOGRAM"; fi
  for bg in slate sand; do
    src="$OUT/proof/$m/$bg"
    dest="$OUT/replay/$m/$bg"
    "$OUT/replay-cli" "$m" "$weights" "$dest" "$src/"*.slm
    for f in "$src/"*.slm; do
      name="$(basename "$f" .slm).png"
      cmp "$src/$name" "$dest/$name"
    done
  done
done
```

Inspect `comparison.html`, `cutout-score.json`, `proof/verified.json` and
`switch-while-covered.json` in OUT. For the affine study use a new report
directory and the same bank. The verifier also needs SciPy. To check
backward compatibility across versions, point PREVIOUS to the saved
cutout run from the previous build with the same bank and weights.

```sh
set -e
AFFINE="$OUT/affine-study"
mkdir "$AFFINE"
for part in bank layers source; do ln -s "$OUT/$part" "$AFFINE/$part"; done
python3 scripts/qwen_image21_scene_affine_verify.py "$AFFINE" --url "$URL" --previous "${PREVIOUS:-$OUT}"
python3 scripts/qwen_image21_scene_affine_score.py "$AFFINE" --ocr "$OUT/ocr"
node benchmarks/image_studio/scene_lab_affine.cjs "$URL"
for m in qwen ideogram; do
  weights="$QWEN"
  if [ "$m" = ideogram ]; then weights="$IDEOGRAM"; fi
  dest="$AFFINE/replay/$m"
  "$OUT/replay-cli" "$m" "$weights" "$dest" "$AFFINE/affine/$m/"*.slm "$AFFINE/guards/$m/"*.slm
  for f in "$AFFINE/affine/$m/"*.png "$AFFINE/guards/$m/"*.png; do
    cmp "$f" "$dest/$(basename "$f")"
  done
done
```

Inspect `comparison.html`, `affine-score.json`, `timings.json` and
`verified-maps.json` in AFFINE. To exercise the arm control, reuse the
same bank and inspect `comparison.html`, `arm-score.json`, `arm-timings.json`
and `sweep-timings.json` in ARM. Add `--verify-only` to recheck saved
outputs offline. For cold timing start with a fresh Studio process.

```sh
set -e
ARM="$OUT/arm-study"
mkdir "$ARM"
for part in bank layers source; do ln -s "$OUT/$part" "$ARM/$part"; done
python3 scripts/qwen_image21_scene_arm_verify.py "$ARM" --url "$URL" --sweep
crystal run --release examples/qwen_image21_scene_arm_probe.cr -- "$ARM" "$VIDEO/crops" > "$ARM/landmarks.json"
node benchmarks/image_studio/scene_lab_arm.cjs "$URL"
for m in qwen ideogram; do
  weights="$QWEN"
  if [ "$m" = ideogram ]; then weights="$IDEOGRAM"; fi
  dest="$ARM/replay/$m"
  "$OUT/replay-cli" "$m" "$weights" "$dest" "$ARM/arm/$m/"*.slm
  for f in "$ARM/arm/$m/"*.png; do
    cmp "$f" "$dest/$(basename "$f")"
  done
done
```

The older rectangular study uses a separate
output directory to avoid overwriting the report. For that study omit the cutout import
and run the original checks after preparing and serving the original bank.

```sh
set -e
python3 scripts/qwen_image21_scene_memory_verify.py "$OUT" "$URL"
swiftc -O scripts/qwen_image21_video_ocr.swift -o "$OUT/ocr"
python3 scripts/qwen_image21_scene_memory_score.py "$OUT" --ocr "$OUT/ocr"
node --test web/qwen_image21_studio/scene_memory.test.js
node benchmarks/image_studio/scene_lab_memory.cjs "$URL" "$OUT/browser" --decode
for kind in proof raw; do
  for m in qwen ideogram; do
    weights="$QWEN"
    if [ "$m" = ideogram ]; then weights="$IDEOGRAM"; fi
    dest="$OUT/replay/$kind/$m"
    mkdir -p "$dest"
    "$CODEC" decode "$m" "$weights" 512 "$dest" "$OUT/$kind/$m/"*.f32
    for f in "$OUT/$kind/$m/"*.png; do cmp "$f" "$dest/$(basename "$f")"; done
  done
done
```

Inspect `comparison.html`, `score.json` and `proof/verified.json` in OUT.
Repeat after changes to registration, bank preparation, decoder weights,
Metal path, renderer or OCR version. Unset `COGNI_IMAGE_SCENE_MEMORY_DIR`
and restart Studio to disable the memory bank.
