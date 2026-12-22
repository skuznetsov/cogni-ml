# HyNomas block 39 and cross-color motion transfer

A rank-128 projection carried a substantial response to the direction
command. None of the three seeds reproduced the donor's full slide
with one red, plus-marked box and stable appearance.

## Protocol

Can the motion of a blue cube with a white ring steer a red cube with
a white plus, preserving the recipient's print, shading and tabletop?
The [previous whole-state splice](hy_box_i2v_sparse.md) compared two
continuations of one unmarked photo. It could copy the entire scene.
Here both source renders use the same mesh, lens, lights and textured
table. Their input photos differ in paint, symbol and reflected light.
The same text describes both, including a generic white symbol in T0.
Only the direction token changes between the two T1 captions.

For each seed fit a **separate** uncentered basis on the other two
seeds from the unmarked motion-first traces. The previous seeds and
scene informed this experiment. They are not an independent test of
generalization to new scenes. For each training pair compute the
4,320 × 2,048 matrix of right minus left visual states after zero-based
block 39 on Euler step one. Sum the two channel Gram matrices and keep
the leading 128 eigenvectors U (1/16 of the width). The rank was fixed
after inspecting the old spectrum and before sampling the marked clips.
No token is dropped, pooled across locations or moved in time.

| Seed | Original red command | Blue donor command |
|---|---|---|
| 9017 | left | right |
| 35161 | right | left |
| 52489 | right | left |

Let R be the original red visual state and B the blue donor state.
A second first-step pass on blue with the **original red direction**
produces A. All three passes share the seed, T1 noise and schedule.
Each color uses its own T0 cache. Compare the two untouched clips to
three changes to R, only at this boundary on step one of eight.

| Edit | Visual state after block 39 |
|---|---|
| Full replacement | B |
| Paired delta | R + (B − A) |
| Rank 128 | R + ((B − A) U) Uᵀ |

The two deltas remove the shared blue state before addition. This
assumes the effect of changing the direction can be transferred across
appearances. The difference can still contain viewpoint, lighting or
deformation. Compute in FP32, round the new state to BF16 and run
blocks 40–53 with the recipient's live text. Red history, noise and
prompt stay in place, including on all seven remaining unedited steps.
The text stream can respond to the new visual state via joint attention.

An additional first-step control uses a Gaussian QR basis of the same
rank, with the projected difference scaled to the learned projection's
global norm before BF16 rounding. The comparison target is a separate
red pass with the opposite direction. The held-out red target never
supplies values to the edits. Compare the terminal velocity from the trained
output head with the red direction contrast. Check a null suffix for
bit equality. The random and opposite-red controls stop at this step.
They have no decoded trajectories.

## Appearance penalty

The first basis passed 52–58% of the blue direction contrast's squared
norm, but also 47–51% of the contrast between photos with the same
command. A follow-up uses the two marked photos and both commands
on each training seed. Write G(X) = XᵀX over all visual tokens and O
for the opposite-command red state. For each of the two training seeds
form

    M = G(B − A) + G(O − R)
    C = G(A − R) + G(B − O)
    S = M / trace(M) − C / trace(C)

Keep the leading 128 positive eigenvectors of the sum of S and inject
the same projected blue difference into the held-out red state. No
gain adjustment follows the projection. This is a second candidate,
not a controlled ablation of the penalty alone. Training also switches
from unmarked to marked boxes, and the injected norms change. The
test seed is absent from the eigensolve. The markings are familiar.
The retained fraction falls to 23–30% for the same-command photo
contrast and to 37–47% for the blue direction contrast. These are
properties of the internal states, not measurements of displacement.

## Measurement

Measure the 120 native RGB frames before MP4 compression. Per frame,
estimate a similarity transform from the source table with
forward/backward optical flow and RANSAC outside the cube. Transform
the bounding-box center back to the reference table, subtract the
median x of the first eight frames, and measure signed displacement,
path RMSE and half-second velocity RMSE against the **observed** blue
donor. A reversal or a stationary donor cannot establish a clean slide.
The center is above the table plane. Rotation, parallax and silhouette
changes can bias this approximation.

Align each colored bounding box to the source. Compare the white print
with both reference masks and count ambiguous or missing observations.
An expected match requires IoU ≥ 0.55 and a lead ≥ 0.10 over the other
symbol. Also report a shape-only diagnostic after translating the
print to the reference centroid (nearest integer, up to 18 px). Use
one translation for both template scores. This check tolerates a
moving print or a changing viewpoint. It cannot certify either fixed
placement or unchanged orientation.
Compare each edit with the unedited red clip at equal times. Measure
paint RGB error, brightness of the front and top outside the printed
area, table error before and after registration, and mean displacement
of a grid on the table. Screen and registered errors use different
support. Registration excludes the original and current footprints
with padding. Light measurements are image-space proxies and can
change with viewpoint and exposure. They cannot recover the physical
lamps or certify correct cast shadows.

### Checks prompted by the decoded clips

The red/blue detector loses intermediate purple on seed 35161.
Repeat the full track on this low-saturation table using just saturation
≥ 80 and value ≥ 45 in 8-bit HSV. Report this second track under
`silhouette`, including the median red minus blue level of the exposed
front paint. Count visibly blue-dominant frames with a difference below
−80. Both trackers reject an incomplete, oversized or fragmented box.
Use the common observed interval for *each* comparison, and report its
length. Never impute a final displacement from a cropped or doubled box.

A duplicated print can survive when the silhouette tracker abstains.
Count symbol-sized white components surrounded by saturated paint even
on rejected frames. These fixture-specific detections are inspection
flags, not object IDs. Inspect the actual RGB frames for a second box.
The fixed thresholds and the choice of checks reflect these clips.
Neither check is a blind test on new subjects.

## Results on the marked fixtures

Six arms per seed yielded 18 clips of 120 frames at 512 × 288, 24 fps.
The first-step velocity coefficient is the inner product of the edit's
velocity change with the red opposite-command change, divided by the
latter's squared norm. For seeds 9017, 35161 and 52489 respectively,
the unmarked basis gave 0.660, 0.596 and 0.981. The norm-matched random
basis gave 0.099, 0.043 and 0.057. These coefficients measure one
component of a denoiser output. Even 0.981 left an off-axis component
of 0.304 relative to the target change and led to two visible boxes.

Horizontal path RMSE in pixels against the blue donor, measured with
the hue-independent silhouette tracker. Parentheses give the number
of mutually valid frames out of 120.

| Red run | 9017 | 35161 | 52489 |
|---|---:|---:|---:|
| Untouched | 110.62 (120) | 51.70 (87) | 149.21 (120) |
| Full replacement | 75.35 (120) | 12.58 (87) | 136.00 (99) |
| Paired delta | 71.63 (120) | 19.68 (87) | 23.41 (57) |
| Rank 128 | 71.57 (120) | 15.21 (87) | 30.15 (68) |
| Rank 128 with appearance penalty | 71.43 (120) | 18.24 (87) | 31.14 (67) |

The 52489 rows cover different intervals. On the same 68 frames as
rank 128 the untouched error was 60.44 px. Excluding the failed
frames makes each additive edit look better than the complete clip.

- **9017.** The donor ended 136.58 px right of its start. With rank
  128 the recipient turned and ended 8.13 px left, against 73.87 px
  left untouched (medians over the last eight frames). The plus passed
  the fixed-position check on 75/120 frames and the recentered check
  on 111/120. Tracking the print itself gave a small rightward shift
  of 7.53 px. Neither landmark followed the donor.
- **35161.** The donor reached −180.91 px at frame 86 and left the
  frame. Rank 128 reached −146.96 px and returned near the start
  (−5.41 px). Both projections preserved red paint and the expected
  plus on 120/120 frames. Full replacement followed the exit more
  closely but became blue-dominant on 16 frames. The centered plus
  still matched on all 88 complete silhouettes.
- **52489.** Rank 128 initially moved the box left. A second red box
  emerged on the right. Two distinct plus signs were visible on frames
  78–119 inclusive (zero-based, 42 frames). The paired delta and
  appearance-penalized edit showed two prints for 63 and 53 frames
  respectively. No single end position is defensible for these edits.

Across the two projections and three seeds, RGB MAE on fixed table
strips (rows [4, 48) and [266, 284), all 120 frames) ranged from
0.63 to 1.69 levels out of 255 against untouched red. Mean absolute
change in strip-average luma was below 0.27. On paired color-tracked
observations, mean table grid displacement was 0.018–0.189 px.
Brightness MAE was 3.6–12.4 levels on front paint and 10.9–12.9 on
top. This comparison used 120 pairs for 9017 and 35161 and only
69 and 67 pairs for the two projections on 52489. The table stayed
visually close. Box shading changed, with viewpoint as a confound.

The appearance penalty reduced photo contrast in the projected states
without resolving the return or duplication. A follow-up can replace
the recipient's coefficients via R + ((B − R) U) Uᵀ while retaining
the orthogonal complement. Compare to addition on the same examples,
checking for imported blue paint as well as a second object. The
current clips do not establish why duplication occurred. Refresh these
measurements if the photos, captions, model, schedule, basis, decoder
or tracker change.

## Reproduction

Use the pinned environments, native decoder and the unmarked
motion-first baseline B and trace directory T from the
[54-block experiment](hy_box_i2v_layers.md#replay). D is a fresh
output directory. Run GPU jobs serially.

```sh
export PYTHONPATH="$PWD/scripts" PYTORCH_ENABLE_MPS_FALLBACK=0
for color in red blue; do
  mkdir -p "$D/$color"
  /Applications/Blender.app/Contents/MacOS/Blender -b -t 6 --python-exit-code 1 \
    -P scripts/hy_box_i2v_fixture.py -- "$D/$color/cube.png" --marked "$color"
  cp spec/fixtures/hy_box_i2v/marked.json "$D/$color/prompts.json"
  "$TP" scripts/hy_box_i2v_reference.py "$D/$color"
done
"$TP" scripts/hy_box_prompt_encode.py "$D/red"
cp "$D"/red/*.text.{json,npy} "$D/blue/"
"$TP" scripts/hy_box_marked_transfer.py "$D" --fit "$B" "$T"
"$TP" scripts/hy_box_marked_transfer.py "$D"
"$EP" scripts/hy_box_marked_decode.py "$D" \
  "$D"/seed{9017,35161,52489}/{recipient,donor,projected,delta,full39} \
  --decoder build/hy_box_i2v_decode
"$EP" scripts/hy_box_marked_score.py "$D" --seeds 9017 35161 52489
"$TP" scripts/hy_box_marked_contrast.py "$D"
"$EP" scripts/hy_box_marked_decode.py "$D" \
  "$D"/seed{9017,35161,52489}/contrastive --decoder build/hy_box_i2v_decode
"$EP" scripts/hy_box_marked_score.py "$D" --contrastive --seeds 9017 35161 52489
"$EP" -m pytest -q spec/hy_box_marked*_spec.py spec/hy_box_i2v_spec.py
```

Each seed has a per-color `run.json` with all eight step hashes and
a `probe.json` with the block-39 digests or diagnostics. The combined
seed directory holds case metadata, decoder receipts and the scored
`measurements.json`. Use the raw RGB arrays for small-detail comparisons.
