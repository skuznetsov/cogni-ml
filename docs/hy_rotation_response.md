# Can a local drag identify the pivot of a rigid rotation?

**Decision.** Keep pivot choice reversible in Scene Lab. Both gated
streams retained the center of an imposed rotation in 260/260 trials.
The same control passed before the first transformer block. A single
local drag identified the assigned support on both views of only 1/16
painted and plain pairs for each stream. This rules out the tested
readouts as a reliable automatic selector on this panel.

## Which support wins?

Use the [previous stills and local drags](hy_drag_interaction.md).
The two views of a pair have the same grab and pin locations, with
opposite assigned supports. An independent choice must be right on
**both** views. A tie fails. The gate set before inference required at
least 6/8 pairs on each of the painted and plain panels and improvement
over controls. No layer, sign or region was selected using the scores.

| Complete pairs | Pairs | Attention | FFN | Calibrated attention | Calibrated FFN |
|---|---:|---:|---:|---:|---:|
| Painted | 8 | 1 | 0 | 0 | 0 |
| Same mechanisms, plain | 8 | 0 | 1 | 2 | 0 |
| Near break | 8 | 0 | 0 | 0 | 0 |
| Far break | 8 | 0 | 0 | 0 | 0 |
| Near repeat | 8 | 0 | 0 | 3 | 1 |
| Far repeat | 8 | 2 | 0 | 0 | 0 |
| Earlier striped decoys | 8 | 2 | 0 | 4 | 5 |
| Ninja cutout on synthetic brackets | 2 | 0 | 0 | 0 | 0 |
| Carton cutout on synthetic brackets | 2 | 0 | 0 | 0 | 0 |
| Identical first frames, hidden assignment | 8 | 0 | 0 | 0 | 0 |

Swapping the assigned support left the primary choice unchanged in
15/16 pairs for attention and 14/16 for FFN. In the other two FFN pairs,
one changed correctly and one changed backwards. Individual scores were
9/16 and 7/16 on painted images and 8/16 and 9/16 on plain images,
respectively. Changing just the paint across matched views flipped
1/16 attention and 2/16 FFN decisions, and 2/16 for each calibrated
stream. The weak response to a role change limits the value of this
apparent stability. On mechanism 03, both primary streams picked A on
all four views. A positive result on the older striped decoys alone
would have overstated transfer.

## What was measured

The [probe](../scripts/hy_rotation_probe.py) reused 130 hashed queries
for 138 labeled views. Each uses a single 256 × 256 still, one DCAE-V
slot of 8 × 8 × 32, the same frozen distilled HyNomas at t = 0 in
FP32 on MPS and one initially zero text token. The harness uses no
history, training or prompt. Inference reads the images, latent hashes
and geometry from the input manifest. Answers enter only the evaluation.
The candidate locations and the grab are supplied, so this does not
test detection of the candidate points.

Each query has 13 independent batch items.

* One clean input and four local drags. Add and subtract the negative
  x or y gradient of the encoding at the grab, rescaled to L2 = 0.75.
  All four inputs matched the previous clean-drag variants exactly on
  all 130 queries. Neither post is weakened here.
* Four imposed rotations. Inverse-sample the latent grid about pin A or B
  at ±0.035 radians with bilinear interpolation and clamped boundaries.
* Four imposed translations, ±0.06 cell along each axis with the same
  sampler. All eight imposed motions and all scores use the same 9–18
  non-grab cells within 1.25 cells of the segments joining the pins and
  grab. The region is a geometric approximation. It can include background
  or a fixed part. None of the imposed motions edits the grab.

At every one of 54 blocks, keep the gated attention projection and
the gated FFN increment separately. For each input axis, D is half the
difference of the corresponding positive and negative drag increments.
A positive x translation samples the left neighbor. T contains the two
negative spatial derivatives of the clean increment, centered inside
and one-sided at grid boundaries. R is the signed response to each
imposed rotation per radian, and U to each translation per cell.

The [scorer](../scripts/hy_rotation_score.py) uses coordinates in cell
units. For site q, pin p and grab g, let P(x,y) = (−y,x), with screen y
increasing down. S is diagonal with each actual drag step in cells,
0.75 divided by the corresponding local latent gradient norm.

~~~text
omega_p = P(g − p)^T S / ||g − p||²
J_p(q)  = P(q − p) omega_p
analytic template   = T(q) J_p(q)
calibrated template = R_p(q) omega_p
~~~

The pin stays fixed and a purely radial drag induces zero angular
velocity. Each score is the signed cosine between D and the candidate
template across all common sites, 2048 channels and two drag axes.
Average 54 cosines with equal weight. The higher score wins. The
per-site Gram matrix of T, D, R and U retains all necessary inner
products without storing full activations. The [gallery](../scripts/hy_rotation_gallery.py)
uses a separate ridge estimate of screen motion for arrows only.
A ridge of 0.005 times the local trace stabilizes the two-coordinate
fit. Each block is normalized by its field RMS before averaging.
These arrows do not measure observed physical motion.

## Controls and challenges

**Known rotation.** Give the readout a signed response to one imposed
positive angle, with no grab lever in the score. Compare it with
T(q) P(q − p) for each pin. These are two trials per unique query,
including the decorative pin. Mean cosines across 260 trials were

| Representation | Imposed center | Other center | Correct |
|---|---:|---:|---:|
| Input latent, before HyNomas | 0.9992 | −0.0045 | 260/260 |
| Attention | 0.3615 | −0.0323 | 260/260 |
| FFN | 0.3171 | −0.0152 | 260/260 |

The measurement preserves the sign and origin of a supplied rotation.
Success is possible from the injected geometry alone. The 260 trials
share 130 images and do not establish independent mechanical reasoning.

**Translation.** On all 32 painted and plain views in both streams, the
analytic uniform translation T S scored higher than either rotation.
For attention on paint, mean cosine was 0.0532 for translation and
0.0323 for the better rotation. For FFN it was 0.0449 and 0.0288.
These values are small. Under the calibrated comparison against U S,
the better rotation won 25/32 and 23/32 times, yet the assigned
support still failed the pair gate. Rotating the analytic output
directions by 90° gave attention 0/8 and 0/8, FFN 2/8 and 0/8 on
paint and plain. Feeding uniform translation responses in place of D
gave the same complete-pair counts as the primary rule on those panels.

**Post-hoc challenge.** [Project out translations](../scripts/hy_rotation_translation.py)
from both D and the templates before comparing. Fit the two translation
directions across all common sites and channels, independently per block,
stream and input axis. Use T for analytic templates and U for calibrated
templates. The primary result became 1/8 and 0/8 for attention, 0/8 and
0/8 for FFN. Calibrated scores gave 0/8 and 2/8 for attention, 0/8 and
1/8 for FFN. Neither method solved a mounted pair. This intervention
also discards position information because changing the origin of a
planar rotation adds a uniform velocity. It tests sensitivity to the
shared shift and cannot by itself settle identifiability of the pivot.

**Two original clips.** On the [real first crops](../scripts/hy_pivot_real.py),
A is carton print and B is the ninja's hand. Later motion gives a
less-moving point only. The crops have no labeled physical pivot.

| First crop | Less motion | Primary attention / FFN | Calibrated attention / FFN |
|---|---|---|---|
| IMG_6321, ninja moves | A | B / B | A / A |
| IMG_6322, carton moves | B | B / B | B / B |

After translation removal both calibrated streams matched one of two.
The two raw matches cannot establish transfer. The synthetic bracket
tests above have explicit roles and show the distinction.

## Reproduction

Use the same local weights and cached inputs as the previous experiment.
Set PREV to its output directory, OUT to a new path and LAB to the
scene-response folder. Generated maps and the offline gallery stay
outside the repository.

~~~sh
set -eu
export PYTHONPATH="$PWD/scripts" HY_PIVOT_LAB="$LAB"
mkdir "$OUT"
cp "$PREV/inputs.json" "$PREV/labels.json" "$OUT/"
python3 scripts/hy_rotation_probe.py "$OUT" --smoke
python3 scripts/hy_rotation_probe.py "$OUT"
python3 scripts/hy_rotation_score.py "$OUT"
python3 scripts/hy_rotation_translation.py "$OUT"
python3 scripts/hy_rotation_gallery.py "$OUT"
python3 -m pytest -q -p no:cacheprovider spec/hy_rotation*_spec.py spec/hy_drag*_spec.py spec/hy_contact*_spec.py spec/hy_pivot*_spec.py
for pattern in '*scene_rank*_spec.py' '*scene_response*_spec.py' 'qwen4_drag*_spec.py' 'qwen4_vision*_spec.py'
do
  python3 -m unittest discover -s spec -p "$pattern"
done
~~~

At every block the residual reconstruction was exact. Replay, exchanged
rotation views, reversed drag signs and null drag passed on the repeated
control query. The first attention reference agreed exactly. The first
query at block one differed from CPU dot products by at most 1.53e−7
after normalizing by both vector lengths. A separate CPU reconstruction
of feature vectors from the stored Gram matrices reproduced primary,
perpendicular and calibrated scores within 1e−12. This checks arithmetic
downstream of capture. Tests include coordinate ramps, reversed signs,
known pivots, a direct least-squares projection and corrupted controls.

The experiment used a local derivative at one grab, a coarse grid and
a fixed time. Other prompts, nonlinear trajectories and internal
representations remain open. A useful next test would hold the still
fixed and change the grab location along the same bar. Require one
common center across grabs and the predicted reversal of tangential
motion on opposite sides of that center. Include translations and
compare with a geometry-only baseline on new fixtures.
