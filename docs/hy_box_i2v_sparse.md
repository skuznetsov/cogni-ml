# Localizing a HyNomas single-cube transfer

## What survived pruning

The smallest combination found by the 9017 search used **156 of 256
block/head pairs, the image FFN outputs of blocks 28 and 29, and 1,013
of 4,320 tokens**. The counts of heads per block from 24 to 39 were
`0 0 7 8 12 12 14 15 0 0 15 16 14 14 15 14`. This is a sufficient
intervention for the 9017 slide and hold. It fails to transfer the
timing on the other two seeds. No universal minimum was established.

The search measured the **first Euler step** with the terminal head.
Smaller is closer to the opposite-caption donor, with 1 for the
untouched recipient. Only the rows explicitly decoded below have
end-to-end motion evidence.

| Intervention | 9017 | 35161 | 52489 |
|---|---:|---:|---:|
| All heads, all tokens | 0.1713 | 1.1046 | 0.3774 |
| All FFNs, all tokens | 1.5837 | 1.7230 | 0.9012 |
| Both, all tokens | 0.0413 | 0.0997 | 0.0354 |
| Pilot 192 / 12 / 1,080 | 0.0910 | 0.2491 | 0.1171 |
| Pruned 156 / 2 / 1,013 | 0.1108 | 0.2794 | 0.1845 |
| Same counts, reversed component ranking | 0.8097 | 0.9721 | 0.4069 |
| Same components, least-changing 1,013 tokens | 0.9929 | 1.0020 | 1.0060 |
| Expanded 224 / 14 / 1,620 | 0.0458 | 0.0942 | 0.0427 |
| Whole visual state after block 39 | 0.0252 | 0.0645 | 0.0181 |

On 9017 the 945-token candidate narrowly missed the screen (0.1231).
The pruned set copies 24,376,832 scalar activations, 8.61% of all
attention and FFN outputs across the 16 blocks. A single block 39
state costs only 8,847,360 scalars. The sparse experiment still runs
both prompts and the full subsequent computation. It does not save
inference time. These interventions test groups jointly. They do not
prove that each retained head is necessary, or that any retained FFN
serves only motion.

Only 146 token indices survived in all three pruned sets. For an
approximate spatial check, intersect each nominal 32 × 32 cell across
its four decoded frames with the union of the two baseline red
silhouettes. Just 380, 304 and 339 selected cells respectively touched
either silhouette. Their selection rates were 33.5%, 33.4% and 31.1%
among touched cells versus 19.9%, 20.8% and 20.9% elsewhere. These
post-hoc image coordinates do not define a token's receptive field.

## Decoded trajectories and appearance

These are 512 × 288 MPS runs with the native Metal decoder. Each
motion cell reports horizontal position RMSE in pixels and signed
velocity RMSE in pixels/s against the donor. The location is relative
to the table. The 9017 block 39 control matched the previous eight
step digests and final NPY bytes, so it reuses that decode.

| Intervention | 9017 | 35161 | 52489 |
|---|---:|---:|---:|
| Pilot | 1.03 / 1.46 | 29.34 / 68.56 | 26.92 / 31.76 |
| Pruned | 0.95 / 1.72 | 24.82 / 58.84 | 28.20 / 31.86 |
| Expanded | 0.68 / 0.94 | 9.91 / 13.01 | 1.27 / 1.46 |
| After block 39 | 0.33 / 0.70 | 4.41 / 7.98 | 0.30 / 0.60 |

On 9017 the pruned edit held at +146.49 px versus +146.27 for
the donor (median of the last eight frames). On 35161 it reached
−175.62 and came back to −77.38 instead of holding at −125.66.
Even the block 39 edit drifted by 8.27 px in the last second,
versus a 0.18 px range for the donor. The 52489 pilot passed the
step-one distance screen at 0.1171 despite a path error of 26.92 px.
The pruned edit turned back at −117.22 rather than −65.77. The full
state reproduced the unwanted reversal too.

The exploratory expansion used 32.81% of the dense intervention volume.
On 35161 its last-second range contracted to 0.29 px, even smaller
than the whole-state edit. It started late, overshot and settled near
−119.05 px, so it still lost on trajectory RMSE. On 52489 it closely
followed the reversal but displaced the table by 4.82 px. Components
and token budgets changed together. The recovery cannot be attributed
to additional heads, MLPs or locations in isolation.

For the next table the reference is the **original recipient** unless
explicitly marked as donor. Color and background errors use 8-bit
channel values. The screen background column uses the whole valid
screen outside the padded boxes. The last column uses the smaller
common support described below, before and after alignment.

| Seed | Edit | Shape IoU | Color MAE | Color vs donor | Screen background MAE | Table drift (px) | Common background MAE |
|---|---|---:|---:|---:|---:|---:|---:|
| 9017 | Pruned | .939 | 12.20 | 1.72 | 2.33 | 0.09 | 2.37 → 2.42 |
| 9017 | Expanded | .938 | 12.28 | 1.56 | 2.33 | 0.09 | 2.37 → 2.42 |
| 9017 | After 39 | .938 | 12.23 | 1.41 | 2.33 | 0.10 | 2.37 → 2.43 |
| 35161 | Pruned | .931 | 8.46 | 3.63 | 2.14 | 0.11 | 2.18 → 2.24 |
| 35161 | Expanded | .946 | 7.95 | 2.83 | 2.06 | 0.11 | 2.09 → 2.16 |
| 35161 | After 39 | .950 | 7.43 | 2.03 | 2.08 | 0.11 | 2.12 → 2.18 |
| 52489 | Pruned | .908 | 17.37 | 4.06 | 10.86 | 5.61 | 10.89 → 5.41 |
| 52489 | Expanded | .920 | 16.10 | 1.37 | 9.71 | 4.82 | 9.76 → 4.78 |
| 52489 | After 39 | .920 | 16.06 | 1.16 | 9.08 | 4.34 | 9.14 → 4.55 |

For scale, the two unedited captions already differ by 12.21, 7.18
and 16.08 in aligned color and 2.36, 2.04 and 8.88 on the screen
background. The edits resemble the donor in color as well as motion.
The shape and color comparisons conflate lighting, viewpoint and
possible appearance changes. A table shift explains part of the large
52489 background error. None of these edits guarantees a fixed
background or independently controllable motion. Keep the changes in
the experiment harness. A useful next counterexample would hold the
camera fixed and change the donor's markings while requiring the
recipient's markings and shading to survive.

## Experiment

Use the [motion-first clips](hy_box_i2v.md) and the [54-block
traces](hy_box_i2v_layers.md). The recipient keeps its prompt. Only
visual activations on the first of eight Euler steps are eligible.
The paired donor uses the opposite prompt at the **same** seed, with
the same T0 cache, noise, reference, and schedule. There is no motion
vector imported from a different noise realization.

| Seed | Recipient | Donor | Role |
|---|---|---|---|
| 9017 | left | right | Select groups and token budget |
| 35161 | right | left | Replay the selected indices |
| 52489 | right | left | Replay the selected indices |

A head denotes a **block and head number**. There are 16 blocks
(24–39 inclusive, zero-based) with 16 visual heads each. Intervene on
the 128 values per head immediately before the image attention output
projection. An FFN site is the entire 2,048-channel image MLP output
before its residual gate. Neither text activations nor history keys and
values are spliced. Changes to the image can affect later text through
the model's own joint attention.

At the first affected block, resume from that recipient's actual
preceding image and text states. Use the donor values at selected sites
and the live hybrid values everywhere else. Run the remaining blocks,
including 40–53. Feed that terminal state back into the first Euler
step, checking the unmodified recipient state and the patched velocity.
Steps 2–8 have no edits. The block 39 control uses the entire visual
state with the recipient's text. The first-step reader uses the trained
terminal head, never a proxy attached to a middle block.

### Search and controls

Rank heads and MLPs separately by the sum of squared paired activation
differences over all tokens and channels on 9017. For a given component
set, rank the 4,320 spatiotemporal tokens by the summed contrast in
that set **on each seed**. Thus the location depends on having both
first-step passes. It is not a universal spatial mask.

Screen component counts on all tokens, then test 270, 540, 1,080,
2,160 and 3,240 tokens at three component budgets. Let R, D and E
denote the recipient, donor and edited clean estimates at step one.
Use `||E-D|| / ||D-R||` as the screening distance. Zero matches the
donor. An untouched recipient scores one. Among trials at or below
0.12 on 9017, minimize the number of copied scalar values,
`128 * tokens * (heads + 16 * FFNs)`. Break ties by distance. The
threshold is a search heuristic with no guarantee for decoded motion.

The second search fixes the pilot token ranking on each seed. Starting
with 192 heads, 12 FFNs and 1,080 tokens, remove FFN groups and then
head groups, in consecutive windows of four blocks and then two. Keep
a deletion only if it stays below the same threshold on 9017. Finally
try smaller token budgets. No new decisions use the other two seeds.
Greedy deletion is order-dependent and cannot certify global minimality.

After inspecting the pilot's final latent trajectories, we added an
exploratory recovery arm for 35161 and 52489. Keep the pilot token
ranking fixed. Scan 192/12, 224/14 and 256/16 component pairs at
1,080–4,320 sites in increments of 540, ordered by scalar cost. Stop
at the first variant within both 0.12 and 1.5 times the dense
component-patch error for that pair. The resulting `wider` selection
is seed-specific. Both pairs chose 224 heads, 14 FFNs and 1,620
tokens. We then ran that same budget on 9017 to complete the table.
This is not an independent generalization test.

For a negative control take the same number of least-changing tokens.
Also reverse the component ranking at equal counts. The latter
control can overlap the chosen set, particularly above half capacity.
For the coarse screen, changing components also recomputes token
ranking. During group removal the token ranking is fixed. Compare the
whole-block control against the previous result on 9017, including all
eight latent hashes.

### Video measurements

Register every decoded frame against the tabletop. Compare horizontal
displacements relative to the median of frames 0–7. Report RMSE over
120 positions and 108 signed velocities (lag 12 frames at 24 fps).
Check the entire trajectory, including the donor's reversal on 52489.
Following a reversing donor is a successful transfer of a defective
slide.

Separately compare the edited clip with its recipient, its donor, and
the two unedited clips against each other. Use the same MP4 preview
encoding for all appearance measurements. Translate segmented red
silhouettes to their centers without scaling or rotating. Measure mask
IoU, color MAE and high-pass grayscale MAE on the eroded shared interior.
Measure background MAE at equal screen coordinates outside both bounding
boxes padded by 20 pixels. Report the fraction with mean channel error
over 10 and the worst frame's mean. Reject ambiguous components,
insufficient tracking and extreme size changes. Neither table
registration nor these compressed-frame comparisons prove pixel identity.
Shadows may extend beyond the padding. This cube does not test identity
retention on a patterned product, a face, or a different scene.

As a separate check, register both clips to the original table using
SIFT and RANSAC. Warp the edit into the recipient view, including its
exclusion mask. Compare screen and registered errors on the same
support, excluding invalid borders, both original padded boxes and
the warped box. Report the mean image displacement of a 9 × 5 grid
of reference points. Homography error, interpolation and encoding can
change the residual. This tests image drift without identifying the
physical camera or separating lighting from texture.

## Reproduction

Use the Python environments, existing decoder build, baseline directory
`B` and layer trace directory `T` from [the previous
experiment](hy_box_i2v_layers.md#replay). Use a new output path
`P`. Run the GPU jobs serially.

```sh
export PYTORCH_ENABLE_MPS_FALLBACK=0 PYTHONPATH="$PWD/scripts"
"$TP" scripts/hy_box_motion_sparse.py "$B" "$T" "$P/runs"
"$TP" scripts/hy_box_motion_sparse.py "$B" "$T" "$P/fine" --prune
"$TP" scripts/hy_box_motion_sparse.py "$B" "$T" "$P/check" --confirm-wide
cmp "$P/runs/seed9017/full39/sample.npy" "$T/confirm/seed9017/flip/sample.npy"
ln -s "$T/confirm/seed9017/flip/decoded" "$P/runs/seed9017/full39/decoded"
"$EP" scripts/hy_box_motion_decode.py "$B" \
  "$P"/{fine,runs}/seed{9017,35161,52489}/sparse \
  "$P"/runs/seed{35161,52489}/full39 "$P"/fine/seed*/wider "$P/check/seed9017/wider" \
  --decoder build/hy_box_i2v_decode
"$EP" scripts/hy_box_motion_appearance.py "$B" \
  "$P"/{fine,runs}/seed{9017,35161,52489}/sparse \
  "$P"/runs/seed{9017,35161,52489}/full39 "$P"/fine/seed*/wider "$P/check/seed9017/wider"
"$EP" scripts/hy_box_motion_appearance.py --check-table "$B" \
  "$P"/{fine,runs}/seed{9017,35161,52489}/sparse \
  "$P"/runs/seed{9017,35161,52489}/full39 "$P"/fine/seed*/wider "$P/check/seed9017/wider"
"$EP" -m pytest -q spec/hy_box_motion*_spec.py spec/hy_box_i2v*_spec.py
```

Read each seed's `search.json`. Take the first selected counts from
`head_order` and `ffn_order`. For a head index j the block is
`24 + j // 16` and head `j % 16`. For an FFN index j the block is
`24 + j`. Token indices use time-major 30 × 9 × 16 order.
For the two adaptive expansions, use the explicit indices in `wider`
instead of the frozen pruned orders. Each `appearance.json` contains
the three pairwise video comparisons. Each `table.json` contains the
per-frame and mean registration checks against the recipient.
