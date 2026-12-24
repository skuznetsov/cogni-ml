# Scene Lab · Joint response to natural bend and pull

## Question

Can a forward model distinguish the effect of a natural bend from that
of an attachment, given a single view? The [previous selector](scene_hypothesis_probe.md)
chose a zero-pull reference first. A wrong bend then biased the signed
readout. Here the two unknowns compete in the same search.

The synthetic renderer adds two curves that start at row 160. Natural
bend d and pull p are their signed horizontal displacements in pixels
at row 191, immediately above the opaque panel. At that row only d + p
is visible. They differ higher up. The critical control reverses p
while keeping d + p fixed. Displacement is a proxy for attachment,
with no force or material stiffness measurements.

## Setup

- Reuse 144 training frames from v69. Half of the matched triples keep
  the lower edge fixed. This makes d and p negatively correlated across
  the set. Add 120 frames on the same training cuts (halter, puff),
  textures (wood, knit) and camera rolls (−4°, +4°). Cross d in
  {−10, 0, 10} with p in {−30, −8, 0, 8, 30} at every waist. Shuffle
  combinations independently across waists. The plan breaks correlation
  in the *additional* set and extends the pull range. The comparison to
  the original set changes coverage and sample count together.
- Verify the isolated upper view matches its v70 training image in every
  pixel. Encode the 120 new images and two replay sentinels natively
  through each frozen VAE. Require byte-identical replay and validate
  archived image, field and manifest digests. No denoising or text prompt.
- Test on the same 48 combined drape and roll scenes as before, with
  wrap/boat, brick/tile and unseen rolls of ±7° or ±8°. Of these,
  36 have one free bodice and 12 have all three attached. Three grids
  (9017, 35161, 52489) reuse the scenes. Fit on the other two grids
  each time. Fit the clean control separately. These are repeated
  observations, not 144 independent scenes.
- Use the known waist anchors and mask. Register a 4 × 6 patch per
  waist in the 32 × 32 packed VAE field. Use the same noise in both
  views (0.65 z + 0.35 ε). Subtract the representation of the masked
  upper view of this very frame from the observed one. The v71
  training-only bases give 96 normalized waist and affinity features
  and 24 linear components per row at +8 and +24 px. Shared noise
  cancels in the linear differences up to roundoff. The nonlinear
  normalized features retain noise dependence.
- A 2 → 64 → 64 → 144 SiLU network takes ((d + p)/16, d/10) and
  predicts the standardized feature difference. Fit with AdamW at
  0.004 for 260 full-batch updates, separately per VAE and fold.
  Weight the squared residuals by the inverse training residual
  covariance with 5% shrinkage toward an isotropic matrix.
- Score 1,533 candidates per waist. Use d = −20…20 by 2 and
  p = −36…36 by 1, a Gaussian bend prior with σ = 8 px and uniform
  pull prior. Fit the likelihood temperature on even training
  assignments from v68 by minimizing the log loss of the nearest
  grid point. Take the two marginal means. Use the smallest absolute
  estimated pull for a forced choice. Calibrate a separate abstention
  threshold on odd assignments. No reference image of the unpulled
  garment is available to this search.
- Controls include standardized Euclidean distance (plain), training
  without the additional frames (uncrossed), a network receiving
  only the sum (endpoint) and direct 144 → 64 → 64 → 2 regression
  on the same augmented data (inverse). The last model predicts
  d/10 and p/10 with the same update count and optimizer. Reuse
  v71 estimates for four historical comparisons. Replay its two-row
  readout on the combined cases and replay each new checkpoint on a
  single case per fold within 0.00002 px.

## Results

Direction counts correct signs among attached waists. Weak is the subset
with |p| ≤ 4 px. Free ranks all three when one is known to be loose.
The All seeds column counts scenes ranked correctly on all three grids.
Gated counts correct choices after abstention. False counts full scenes
where the gate claims a free waist. Pair requires both signs at ±8 px
with zero total displacement at the edge. Triple repeats that test on
a new quintic bend at a nonzero fixed edge and also requires the
zero-pull estimate to be within 2 px.

| VAE | Method | Direction /324 | Weak /111 | Free /108 | All seeds /36 | Gated /108 | False /36 | Pair /36 | Triple /36 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen | Two rows v71 | 207 | 57 | 28 | 3 | 4 | 8 | 19 | 4 |
| Qwen | Single v70 | 244 | 65 | 54 | 6 | 29 | 14 | 15 | 8 |
| Qwen | Offset v70 | 272 | 68 | 69 | 15 | 33 | 14 | 9 | 1 |
| Qwen | Original frames | 260 | 52 | 62 | 16 | 3 | 5 | 0 | 0 |
| Qwen | Edge only | 267 | 57 | 64 | 19 | 4 | 7 | 2 | 0 |
| Qwen | Euclidean | 279 | 67 | 72 | 21 | 0 | 0 | 2 | 0 |
| Qwen | Direct inverse | 278 | 71 | 65 | 13 | 15 | 2 | 13 | 2 |
| Qwen | **Joint forward** | 269 | 58 | 76 | 22 | 13 | 7 | 18 | 3 |
| Ideogram | Two rows v71 | 291 | 79 | 64 | 12 | 16 | 7 | 31 | 6 |
| Ideogram | Single v70 | 291 | 78 | 80 | 19 | 19 | 10 | 33 | 12 |
| Ideogram | Offset v70 | 289 | 76 | 69 | 20 | 28 | 9 | 36 | 20 |
| Ideogram | Original frames | 263 | 50 | 66 | 19 | 8 | 6 | 12 | 0 |
| Ideogram | Edge only | 259 | 46 | 64 | 20 | 0 | 0 | 3 | 0 |
| Ideogram | Euclidean | 265 | 52 | 73 | 23 | 32 | 10 | 25 | 22 |
| Ideogram | Direct inverse | 297 | 84 | 81 | 23 | 24 | 7 | 35 | 17 |
| Ideogram | **Joint forward** | 283 | 70 | 79 | 24 | 45 | 11 | 36 | 21 |

Each cell below gives direction /108 and free ranking /36. The last
column is a separate clean fit without the shared noise.

| VAE | Method | 9017 | 35161 | 52489 | Clean |
|---|---|---:|---:|---:|---:|
| Qwen | Two rows v71 | 66 · 8 | 71 · 11 | 70 · 9 | 79 · 10 |
| Qwen | **Joint forward** | 89 · 25 | 90 · 24 | 90 · 27 | 85 · 24 |
| Qwen | Direct inverse | 91 · 19 | 91 · 25 | 96 · 21 | 92 · 21 |
| Ideogram | Two rows v71 | 97 · 17 | 97 · 22 | 97 · 25 | 100 · 27 |
| Ideogram | **Joint forward** | 94 · 25 | 94 · 26 | 95 · 28 | 94 · 29 |
| Ideogram | Direct inverse | 101 · 25 | 97 · 27 | 99 · 29 | 99 · 24 |

Against v71 the joint method gained 87 and lost 25 signs on Qwen.
It gained 14 and lost 22 on Ideogram. For free ranking the
corresponding wins and losses were 56/8 and 25/10. The ordering
persists across the three noisy folds. Stronger historical comparisons
matter. On these same scenes Qwen's [blank-context control](scene_neutral_probe.md)
already scored 283 signs and 66 free rankings, and the v69 previous
readout scored 270 and 70. Ideogram's v70 single reference scored
291 and 80. The joint estimator has no general lead.

Direct inverse regression on the expanded set outscored the joint
search on Ideogram signs and free ranking. Its two extra free choices
relative to the joint search came from 11 wins and 9 losses. It got
23 of 36 partial scenes right across all three grids, versus 24 for
the joint search. The supported conclusion is that the observation
can carry useful information about pull. The inverse search and its
prior can still discard that information. Neither comparison measures
performance on photographs.

### Reading the uncertainty

The mean correlation of d and p **inside individual fitted posteriors**
was −0.890 on Qwen and −0.817 on Ideogram, across 432 waist observations
each. The pull standard deviations averaged 5.78 and 3.10 px. These are
properties of the score, prior and calibration. They are not physical
correlations or calibrated real-world error bars. On the combined test
the mean absolute errors for bend and pull were 4.62 and 4.99 px on
Qwen, 2.96 and 3.65 px on Ideogram. As a post-hoc check, ranking by
probability of |p| ≤ 2 instead of distance of the mean to zero gave just
73 and 75 correct rankings.

For example, on wrap-brick-04 at seed 9017, the previous two-row
method picked the left waist for Qwen. The new method predicts
+23.0, −20.4 and −6.1 px. It ranks the right waist first, correctly,
but the absolute gate abstains. The true pull there is zero and the
posterior standard deviation is 6.8 px. Across the partial scenes the
Qwen gate abstained 84/108 times, with 13 correct and 11 wrong
selections. The corresponding Ideogram counts were 40, 45 and 23.
When the entire differentiating route was hidden, every method scored
36/108, the expected one-in-three result on identical inputs.

### Can the network write the latent change?

After all decisions, supply the known parameters and compare
f(d,p) − f(d,0) with the difference to a withheld zero-pull image.
The control image removes all pulls, including those of neighbors.
The response model receives only the local d and p. In the standardized
144 features, it was closer to the observed difference than the
sign-reversed prediction in 306/324 Qwen and 324/324 Ideogram cases.
It beat a zero change in 236 and 239. The edge-only model also gets
308 and 323 correct against reversal. This test by itself does not
establish separation of bend and pull.

For a stronger test, lift the last 48 predicted coefficients through
the transposed row bases back to the two unnormalized registered rows
of packed VAE features. Evaluate the full vector, including dimensions
outside the basis. On fixed-edge pairs, compare f(−8,+8) − f(+8,−8)
with the measured positive-minus-negative difference at the one
intervened waist. Only the paired target and the parameters come from
the simulator. Normalize RMSE by the error of predicting zero change.
The floor projects the measured difference itself into the same 48
directions. Report mean ratios and cosines across the three noise grids.

| VAE | Contrast | Relative RMSE | Edge only | Without new frames | Projection floor | Cosine |
|---|---|---:|---:|---:|---:|---:|
| Qwen | Actual vs zero pull | 0.891 | 0.885 | 1.255 | 0.735 | 0.352 |
| Ideogram | Actual vs zero pull | 0.845 | 0.841 | 1.162 | 0.712 | 0.448 |
| Qwen | Fixed edge | 1.011 | 1.000 | 1.078 | 0.788 | 0.196 |
| Ideogram | Fixed edge | 1.051 | 1.000 | 1.170 | 0.798 | 0.273 |

The fixed-edge prediction has positive dot product with the observed
delta in all 36 observations per encoder. The network predicts the same
contrast for every scene in that test. Its small alignment does not
offset its squared length. Both relative errors are above 1. The
endpoint model gives exactly zero on this contrast. On Ideogram the
inverse search gets 36/36 sign pairs but the median response gain is
0.45. On Qwen it orders 32/36 correctly but straddles zero only 18/36
times. Recognizing a change and synthesizing it accurately need
different evidence.

### Decision and next falsifier

Keep the experiment offline. The direction and ranking estimates can
suggest a candidate. The gate does not reliably identify an unconnected
waist, and the recovered vector is inadequate for writing fine changes
into the editor. Next condition a residual predictor on the local
masked-view features and the observed edge. Supervise differences
between matched states with equal endpoints. Hold out a new cut and
bend profile. Require lower fixed-edge error than the zero update
while retaining sign-pair accuracy and checking zero-pull false alarms.

### Verification and reproduction

Reassigning 45 hidden targets among identical upper views and fitting
again changed the target-dependent diagnostic while keeping all new
predictions, thresholds, temperatures and saved posterior grids
unchanged. The audit re-counts decisions from the per-case records,
checks archived records and recomputes the means for 1,152 saved joint
distributions, including clean. A second full run adding the fixed-edge
diagnostic matched every previously saved field.

Use the [v71 archives and environment](scene_hypothesis_probe.md#reproduction),
including the V, W, X, Y, Z directories, native build flags, model paths
and Python with PyTorch. Set LAB to their parent with graph-v69 and
graph-v70 for the archive integration tests. Choose an unused sibling F.
Run from the repository root.

~~~bash
set -eu
export LAB PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/scripts"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
"$py" scripts/scene_forward_fixtures.py "$F" "$X" "$Y"
for k in qwen ideo; do
  model=qwen_image21
  if [ "$k" = ideo ]; then model=ideogram46; fi
  crystal build --release -Dscene_pivot_trace "scripts/${model}_scene_response.cr" --link-flags="$flags" -o "$F/$k-probe"
  "$py" scripts/scene_bodice_probe.py encode "$F" --kind "$k"
done
"$py" scripts/scene_forward_probe.py "$F" "$Z" "$Y" "$X" "$W" "$V"
"$py" scripts/scene_forward_audit.py "$F" "$W" "$X" "$Z"
"$py" scripts/scene_forward_gallery.py "$F" "$W"
for group in scene_forward scene_hypothesis scene_neutral scene_pull scene_drape scene_bodice scene_print scene_dot scene_pivot scene_region scene_fabric; do
  "$py" -m unittest discover -s spec -p "${group}*_spec.py"
done
~~~

Keep the generated gallery, results, audit, native fields and CPU
checkpoints outside git. Preserve relative paths to the v68 images.
Re-encode after renderer, mask, packing or VAE changes. Refit and
recount after changes to the projections, datasets, split, noise,
candidate grid, readout, prior or calibration.
