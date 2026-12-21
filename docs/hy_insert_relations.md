# Can neighboring HyNomas queries and keys identify a joint?

**Decision.** Keep automatic joint assignment off. The Q-to-K readout
ranked every visible hinge above its matched guide, including the new
insert design. On that design it called every view a hinge. Local Q
and K transferred better with a matched threshold. Simple aligned RGB
already solved this panel. None of these results establishes that the
model recovered a physical constraint.

## Results

Each cell gives **complete pairs / correctly ordered pairs**. Both
counts are out of eight. Only the first requires two independent
correct classifications. Each group uses the same fixed reference
direction and threshold for a given readout.

| Readout | New | Cap | Finish | Insert | Hidden |
|---|---:|---:|---:|---:|---:|
| Q → K · all directed pairs | 4 / 8 | 1 / 8 | 5 / 8 | 0 / 8 | 0 / 0 |
| Q → K · rotary logits | 6 / 8 | 5 / 8 | 5 / 8 | 0 / 8 | 0 / 0 |
| Q → K · drop center | 1 / 7 | 1 / 5 | 0 / 8 | 2 / 8 | 0 / 0 |
| Q ↔ K · arm and base only | 2 / 4 | 1 / 5 | 0 / 8 | 1 / 7 | 0 / 0 |
| Q → K · fixed neighbors | 8 / 8 | 3 / 8 | 8 / 8 | 4 / 8 | 0 / 0 |
| Q ↔ Q | 1 / 8 | 0 / 8 | 2 / 8 | 0 / 7 | 0 / 0 |
| K ↔ K | 1 / 8 | 0 / 8 | 2 / 8 | 0 / 7 | 0 / 0 |
| H ↔ H · pre-projection | 0 / 8 | 1 / 8 | 3 / 8 | 0 / 7 | 0 / 0 |
| Z ↔ Z · encoder | 3 / 7 | 2 / 7 | 6 / 8 | 2 / 7 | 0 / 0 |
| Q · center | 8 / 8 | 3 / 7 | 7 / 8 | 1 / 8 | 0 / 0 |
| K · center | 8 / 8 | 4 / 7 | 8 / 8 | 1 / 8 | 0 / 0 |
| H · center | 8 / 8 | 2 / 7 | 5 / 8 | 2 / 8 | 0 / 0 |
| Z · center | 7 / 7 | 2 / 6 | 1 / 8 | 3 / 7 | 0 / 0 |
| RGB · center crop | 8 / 8 | 8 / 8 | 8 / 8 | 0 / 8 | 0 / 0 |
| RGB · aligned, normalized | 8 / 8 | 8 / 8 | 8 / 8 | 8 / 8 | 0 / 0 |
| RGB · outside insert | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

All eight hidden pairs gave identical scores for both labels under
every readout. The outer RGB control also tied on every visible pair.
The primary readout missed the six-pair minimum on all four visible
conditions. Keeping the same fixed neighbors across images improved
its complete-pair counts on all four. Image-specific neighboring
features contributed nuisance variation under this scoring rule.

For example, layout 2 with the new insert gave the hinge +0.9863 and
the slider +0.9003. Across those eight layouts the lowest hinge score
was below the highest slide score by 0.359. Even moving the threshold
could not give a perfect QK separation. Local Q and K had small
positive separation gaps of 0.023 and 0.013. With the square cap the
local gaps were negative, −0.212 and −0.205. In that condition even
the ordering failed once for each local projection.

### How large is the appearance effect?

Compare the RMS feature displacement under each change at fixed
class to that of swapping the joint on the new chassis. Average
squared changes across layouts, coordinates and blocks before taking
the square root. A value above one means more change than a joint swap.

| Feature | Cap | Finish | Insert |
|---|---:|---:|---:|
| Q → K | 0.37 | 2.41 | 0.81 |
| Rotary logits | 0.40 | 1.98 | 0.87 |
| Center Q | 0.41 | 1.47 | 0.78 |
| Center K | 0.40 | 1.45 | 0.78 |

Finish changed the full vectors most, yet center K kept eight complete
pairs. A small change can hurt more when it points along the decision
direction. Finish combines multiple appearance changes, so this
experiment cannot attribute the effect to paint or lighting alone.

### Exploratory threshold check

After seeing the errors, freeze every direction. For each even layout
take the midpoint between mean hinge and slide scores on the four odd
layouts, and conversely. Each prediction excludes the entire target
layout. Report **original / recalibrated on other new chassis layouts
/ recalibrated on other layouts with the same variant**. Each number
counts complete pairs out of eight.

| Readout | New | Cap | Finish | Insert |
|---|---:|---:|---:|---:|
| Q → K | 4 / 5 / 5 | 1 / 4 / 5 | 5 / 5 / 7 | 0 / 3 / 3 |
| Center Q | 8 / 8 / 8 | 3 / 3 / 4 | 7 / 8 / 8 | 1 / 1 / 8 |
| Center K | 8 / 8 / 8 | 4 / 4 / 4 | 8 / 8 / 8 | 1 / 1 / 8 |
| Center H | 8 / 8 / 8 | 2 / 3 / 4 | 5 / 5 / 7 | 2 / 1 / 6 |
| Raw RGB | 8 / 8 / 8 | 8 / 8 / 8 | 8 / 8 / 8 | 0 / 0 / 8 |

The successful threshold check needs labeled examples of the new
design. It reuses this small panel and leaves the cap failure open.
The next test should cross visible constraints with misleading
decoration, such as a circular trim on guides and parallel decorative
ribs on a bearing. Keep the actual guiding surfaces visible and hold
out complete designs. Compare against aligned RGB again before using
a score to suggest motion in the editor.

### Checks

The DCAE-V repeated still was byte exact. Block residuals, rotary
replay on the first batch and a repeated query agreed exactly on all
54 blocks. A separate float64 CPU implementation reproduced every
primary score to within 5 × 10⁻¹⁶ on the test panel. This checks the
readout arithmetic downstream of capture. Rescoring the two previous
panels reproduced all eight JSON reports byte for byte.

## Matched stills

The [previous probe](hy_qk_connections.md) could often identify the
whole mechanism without sampling the joint. Here each [fixture](../scripts/hy_insert_panel.py)
has a moving bar and a fixed base. Replace a bearing collar with
parallel guides while keeping the same camera, chassis, finish, central
screw and sampling coordinates. The labels describe the intended
function of these schematic inserts. No motion is observed or simulated.

Eight reference layouts have rounded bar ends with bolts. Eight other
layouts have squared, grooved ends and different dimensions and poses.
The viewing angle is an in-plane rotation within the same range for both
sets. The five test conditions reuse those eight layouts.

- **New** uses the reference collar and guides on the new chassis.
- **Cap** puts the same square trim around either central screw.
- **Finish** changes paint, metal, background and light gradient together.
- **Insert** replaces the collar with a split flange and adds shoes to the guides.
- **Hidden** substitutes one opaque plate for both assemblies. Opposite
  labels share the same query and can never be distinguished.

This gives 48 pairs and 88 distinct RGB stills including references.
The test conditions are correlated. All visible pairs differ only in
an annulus around the screw. Every pixel at radius ≤5 or >40 pixels
agrees. The [scorer](../scripts/hy_insert_score.py) checks both bounds,
site equality, expected layout coverage and distinct image hashes.

## What the score measures

The [capture](../scripts/hy_qk_probe.py) uses the same frozen weights
and time as the previous probe. Four copies of one 256 × 256 still
produce one 8 × 8 × 32 DCAE-V slot Z. The transformer sees Z with a
single initially zero text token at t = 0. No history, prompts, labels
or coordinates enter the attention calculation. Five known sites
supply interpolation weights for readout only. They are the center,
two points along the bar and two points down the base.

H is the input to the image projections. Read Q and K after query and
key normalization, before rotary position encoding. Subtract the spatial
channel means over all 64 image tokens and sample bilinearly. Normalize
each of the 16 heads of width 128 separately, or the whole H or Z vector.
The primary feature contains all 20 directed products of Q at one site
and K at a different site, separately for each head and all 54 blocks.
The rotary logit control uses the uncentered rotated projections, divided
after the dot product by √128. It precedes softmax.

For each readout concatenate its coordinates conceptually across blocks.
Let d be mean hinge minus mean slide on the references and m their
midpoint. The signed score of x is the inner product of x − m with d,
divided by the squared length of d. A zero direction scores zero.
No updates to model weights, test centering, per-block sign choices or
head search. The viewer's block chart applies each block's own denominator
for display. The final score uses the common denominator across blocks.

A complete pair requires a positive score on the hinge and a negative
score on the slide, each in isolation. Ordering only requires the first
score to exceed the second. Ties fail both tests. The predeclared bar
for a distinct QK benefit is at least six complete pairs out of eight
on every visible condition and improvement over H and local Q and K.
The two appearances of one chassis are unavailable together during
ordinary single-image editing.

Dropping the center removes its explicit readout. The remaining tokens
can still see the insert through receptive fields, shared interpolation
weights, spatial centering and attention. The arm/base control keeps
only the eight directed edges between those parts. Fixed neighbors
replace each peripheral vector with its reference mean over both classes
before fitting and scoring. The center retains its image-specific vector.

The raw RGB control flattens a 65 × 65 crop around the supplied center.
The aligned control uses the two bar sites to rotate a 72 × 72 crop,
subtracts each channel mean and normalizes the flattened vector. The
outside control measures mean RGB beyond 40 pixels. All use the same
reference-only decision rule.

## Reproduce

Use the local model and Python environment from the previous probe,
with a fresh OUT directory. The standalone HTML embeds all test pairs.
Generated images, weights, arrays and reports stay outside git.

~~~sh
set -eu
export PYTHONPATH="$PWD/scripts" HY_PIVOT_LAB="$LAB"
python3 scripts/hy_insert_panel.py "$OUT"
python3 scripts/hy_pivot_encode.py "$OUT"
python3 scripts/hy_qk_probe.py "$OUT" --inserts
python3 scripts/hy_insert_score.py "$OUT"
python3 scripts/hy_insert_gallery.py "$OUT"
python3 -m pytest -q -p no:cacheprovider spec/hy_insert*_spec.py spec/hy_qk*_spec.py spec/hy_rotation*_spec.py spec/hy_drag*_spec.py spec/hy_contact*_spec.py spec/hy_pivot*_spec.py
for pattern in '*scene_rank*_spec.py' '*scene_response*_spec.py' 'qwen4_drag*_spec.py' 'qwen4_vision*_spec.py'
do
  python3 -m unittest discover -s spec -p "$pattern"
done
~~~
