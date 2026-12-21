# Does a virtual drag expose a load-bearing contact?

**Decision.** Keep the choice of support reversible in Scene Lab. On the
[previous stills](hy_contact_intervention.md), the interaction was large,
but its size did not reliably indicate which post was assigned to hold
the bar. A stripe reversed both choices on mechanism 03. This result
rejects one proposed readout. It leaves open what other information
HyNomas represents.

## Single-image protocol

The [probe](../scripts/hy_drag_probe.py) reuses 138 cases, 130 unique
hashed inputs from the previous contact and paint panels. Each input is
one 256 × 256 still encoded as one 8 × 8 × 32 DCAE-V slot. Each forward
uses the [pinned distilled HyNomas blocks](../scripts/hy_nomas_scene_response.py)
in FP32 on MPS at t = 0, one initially zero text token, and no history.
Geometry specifies the grab, candidate pins and visible post endpoints.
No training, text prompt, later frames or answers enter the primary
inference. The gate and direction were fixed before seeing these scores.
These are reused fixtures, not a new population.

For each still generate 20 independent batch items.

1. Use clean, weakened A, weakened B, control A and control B. At one
   third and two thirds of a post, move its cell toward the horizontal
   neighbors' mean by L2 = 3. Without a post, use one pin cell and
   vertical neighbors. For a control, rotate the delta by 13 channels
   at the same site and norm. Reject insufficient contrast. Equal
   latent dose does not imply equal projected norm or equal visual effect.
2. In each condition, add and subtract a vector of length 0.75 at the
   grab, separately for x and y. Use the negative central spatial
   difference of the **clean** encoding in each direction. This probes
   sensitivity to a local translation cue. It does not impose a
   trajectory, force, joint or physically broken support.
3. For each of the 54 blocks separately, record the actual gated
   attention and MLP residual updates. Compute the signed response
   D = (update at +drag − update at −drag) / 2 for each axis. Then
   subtract the corresponding clean D. A pure additive response to a
   cut cancels. A reversed drag remains detectable even at equal norm.
4. Exclude both sets of edit cells and the grab for every condition.
   Take RMS over channels, axes and the remaining cells. Divide by the
   corresponding clean drag RMS in that block and stream. Average over
   all 54 blocks, then divide each cut mean by its own control mean.
   The [scorer](../scripts/hy_drag_score.py) picks the larger ratio
   separately for attention and FFN. Ties fail. No layer or sign search.

The same mechanism appears twice, with opposite assigned supports and
fixed grab and pin locations. A pair passes only if each still separately
selects the correct side. The threshold was at least 6/8 complete pairs
on **each** of the painted and plain panels and improvement over both
control-only and previous clean FFN path choices. Neither stream passed.

## Complete pairs

| Panel | Pairs | Attention | FFN | Raw attention / FFN | Control only, attention / FFN |
|---|---:|---:|---:|---:|---:|
| Painted | 8 | 1 | 1 | 2 / 2 | 3 / 3 |
| Same shapes, plain | 8 | 0 | 0 | 2 / 2 | 1 / 0 |
| Near break | 8 | 1 | 2 | 0 / 1 | 0 / 0 |
| Far break | 8 | 3 | 3 | 2 / 3 | 0 / 0 |
| Near repeat | 8 | 2 | 2 | 0 / 0 | 1 / 1 |
| Far repeat | 8 | 0 | 0 | 2 / 1 | 1 / 1 |
| Earlier striped decoys | 8 | 3 | 3 | 4 / 4 | 2 / 3 |
| Ninja with synthetic brackets | 2 | 0 | 0 | 0 / 0 | 0 / 0 |
| Carton with synthetic brackets | 2 | 1 | 1 | 0 / 0 | 0 / 0 |

Across the four ordinary panels attention chose 6/32 complete pairs and
33/64 individual views. FFN chose 7/32 and 32/64. Weakening alone in
the previous experiment achieved 7/32 and 6/32. The previous clean FFN
path got 19/32 ordinary pairs, 1/8 painted and 0/8 plain. Minimum width
got 32/32, 8/8 and 8/8 using the supplied geometry. Width is a strong
shortcut on these schematic posts and has no general load guarantee.

## What changed inside the model?

The [diagnostics](../scripts/hy_drag_controls.py) below describe the
changes without using the answer to choose a layer or candidate.
Each entry is a median over individual post interventions, pooling both
sides. The block ranges are consecutive thirds, numbered from 1. Each
value averages the normalized interaction within that range before
taking the median. A value of 0.40 means that the RMS of the **change**
was 40% of the clean drag RMS. It does not mean 40% less motion.

| Panel and update | Blocks 1–18 | 19–36 | 37–54 | All blocks | All blocks, control |
|---|---:|---:|---:|---:|---:|
| Ordinary, attention | 0.042 | 0.181 | 0.399 | 0.204 | 0.204 |
| Ordinary, FFN | 0.043 | 0.180 | 0.401 | 0.205 | 0.206 |
| Matched colors, attention | 0.054 | 0.215 | 0.480 | 0.251 | 0.238 |
| Matched colors, FFN | 0.054 | 0.214 | 0.485 | 0.251 | 0.242 |

On ordinary bars the median projection of the change onto the clean
response was only −0.029 for attention and −0.030 for FFN. Compute
p = dot(change, D) / dot(D, D) on the common remote region in each
block. With r the block RMS ratio, the fraction of change energy
orthogonal to D is 1 − sum(p²) / sum(r²) across blocks. Its median
was 96.4% and 95.9%. This is feature-space direction. No physical
velocity was decoded.

The largest remote value on the mean map was in an eight-neighbor
cell of the grab for 107/128 cuts in attention and 109/128 in FFN.
Controls also peaked there 114/128 and 113/128 times. As a post-hoc
challenge, excluding that entire neighborhood while retaining the
original clean scale gave both streams 2/8 painted, 1/8 plain and
1/4 mounted pairs. The shortfall survives this change of region.

## Change only the paint

The two streams agreed on 31/32 individual painted or plain choices.
They observe connected updates in the same transformer.
For a paired sensitivity check, exchange **all** drag and edit vectors
between corresponding painted and plain views, always keeping the base
encoding of the selected view. The largest recovered vector discrepancy
was 2.39e-7 from FP32 addition and subtraction. This diagnostic requires
the matched image and cannot be used for one-image prediction.

| What varies across the 16 views | Attention flips | FFN flips |
|---|---:|---:|
| Color and own vectors, primary | 4 | 5 |
| Color only, painted vectors held | 5 | 5 |
| Color only, plain vectors held | 4 | 5 |
| Vector source only, painted base held | 0 | 0 |
| Vector source only, plain base held | 1 | 2 |

In both assignments of mechanism 03, both streams chose the intact
side with the stripe and the decorative side without it. This reversal
persists with each fixed vector source. The paint affects the encoded
scene even when changes in the probe vectors are removed. The test
does not localize the dependency to one component of the model.

## Ninja and carton

The mounts are added to real photo cutouts. With the brackets removed,
each of four unmarked photo pairs uses a byte-identical first image and
opposite hidden assignments. Four bar pairs do the same. All eight
pairs gave identical outputs within the pair, so none could pass.

For the [two original crops](../scripts/hy_pivot_real.py), A is the
carton print and B is the outstretched hand. The reference is which
point later moved less in image coordinates. It does not establish a
mechanical pivot. Numbers are separate cut/control ratios.

| Clip | Less motion | Attention A / B | FFN A / B |
|---|---|---|---|
| IMG_6321 | A | 1.1167 / 1.2030 | 1.1074 / 1.1981 |
| IMG_6322 | B | 0.9533 / 0.9545 | 0.9611 / 0.9448 |

The sole attention match has a gap of only 0.0012. The horizontal
component alone missed both references in both streams. The vertical
component alone matched both. Two clips give no basis for choosing
the vertical axis as a rule.

## Decoder check

To check whether the operation actually changed visible post contrast,
restore the clean grab exactly and decode the clean, two cut and two
control states for each of 16 views. The sample contains the first two
matched poses in both colors, the first near and far bars and the first
mounted ninja and carton poses. Both assignments are included. The
[pinned decoder](../scripts/hy_contact_decode.py) starts each slot with
an empty causal cache and measures the final frame of four. Compare
the centerline of the middle half of the post with the average of
the flanks 19 pixels away in RGB Euclidean distance.

Contrast fell on all 32 targeted edits, including all 16 intact and 16
decorative posts, with a median relative drop of 38.8%. All 32 cuts had
lower contrast than the matched control. Control contrast fell in 14/32
cases, with a median relative increase of 1.2%. The cut has a distinctive
visible effect even though its remote drag interaction is comparable
to the channel control. These reconstructions cannot prove a change in
physical stiffness. They were never fed into the transformer.

## Reproduction and checks

Use the cached outputs of the [previous experiment](hy_contact_intervention.md)
including its transfer panel. Set OLD to its output directory, OUT to
a new directory, and LAB to the scene-response folder. The transformer,
decoder and encoder cache require the same local assets. Keep generated
data outside the repository.

~~~sh
set -eu
export PYTHONPATH="$PWD/scripts" HY_PIVOT_LAB="$LAB"
python3 scripts/hy_drag_probe.py "$OUT" --prepare "$OLD"
python3 scripts/hy_drag_probe.py "$OUT" --smoke
python3 scripts/hy_drag_probe.py "$OUT"
python3 scripts/hy_drag_score.py "$OUT"
python3 scripts/hy_drag_controls.py "$OUT" cross
python3 scripts/hy_drag_controls.py "$OUT" flips
python3 scripts/hy_drag_controls.py "$OUT" geometry
python3 scripts/hy_drag_controls.py "$OUT" decode
python3 scripts/hy_drag_gallery.py "$OUT"
python3 -m pytest -q -p no:cacheprovider spec/hy_drag*_spec.py spec/hy_contact*_spec.py spec/hy_pivot*_spec.py
for pattern in '*scene_rank*_spec.py' '*scene_response*_spec.py' 'qwen4_drag*_spec.py' 'qwen4_vision*_spec.py'
do
  python3 -m unittest discover -s spec -p "$pattern"
done
~~~

The main run and the 32 crossed requests passed independent replay of
the first query, exchange of the two candidates, null weakening and null
drag at each of 54 blocks. Reconstructed residuals were exact. The first
explicit attention calculation matched the adapter with maximum error
zero. The four-query smoke run reproduced the first two blocks of the
full run byte for byte. Offline CPU reconstruction of all 130 maps
matched the primary ratios and paired counts. The 125 tests include
a purely additive intervention, a fixed-magnitude reversal and a
response concentrated on excluded cells.

The [gallery](../scripts/hy_drag_gallery.py) embeds the stills, maps,
per-block profiles and paint crossover verdicts. It opens on the
post-hoc counterexample paint-03-0. Hatching marks cells excluded
from scoring. Each map averages the per-cell RMS across blocks. Score
aggregation takes spatial RMS inside each block before the mean.
Profiles and scores can be reconstructed from the saved maps.

The next discriminating test would compare signed responses at several
untouched points with the **direction** of a rigid rotation around each
candidate. A large reaction near the click is insufficient. Use new
width-misleading fixtures and require a stable choice under recoloring
before promoting any rule.
