# Can trim fool HyNomas about a mechanical joint?

**Decision.** Keep automatic joint assignment off. A cosmetic ring
changed the prediction from slide to hinge on four layouts where the
fixed center Q and K readouts had classified the plain slide correctly.
The complementary decorative rails never changed the fixed center
prediction on a hinge. Removing the center from the readout helped.
Neither Q nor K reached the prespecified robustness target on this
panel. These results test particular ways to read frozen features.

## Single-still results

Each cell before the last column gives **complete pairs / ordered pairs**,
both out of eight. A complete pair requires two independently correct
signs. An ordered pair requires only a higher hinge score. The last column
counts layouts with six correct signs. A covered pair always ties and
is excluded from that column.

| References and readout | Plain | Matching | Misleading | Same ring | Same rails | All six |
|---|---:|---:|---:|---:|---:|---:|
| Fixed Q | 4 / 8 | 5 / 8 | 0 / 1 | 1 / 8 | 4 / 8 | 0 |
| Fixed K | 4 / 8 | 5 / 8 | 0 / 1 | 1 / 8 | 4 / 8 | 0 |
| Fixed Q → K | 1 / 7 | 0 / 8 | 0 / 4 | 0 / 8 | 0 / 8 | 0 |
| Fixed rotary logits | 2 / 8 | 1 / 8 | 0 / 6 | 0 / 8 | 1 / 8 | 0 |
| Fixed aligned RGB | 0 / 6 | 0 / 0 | 0 / 8 | 0 / 5 | 0 / 5 | 0 |
| Adapted Q | 7 / 8 | 0 / 8 | 0 / 5 | 0 / 8 | 0 / 7 | 0 |
| Adapted K | 7 / 8 | 0 / 8 | 0 / 6 | 0 / 8 | 0 / 7 | 0 |
| Adapted Q → K | 5 / 8 | 1 / 8 | 1 / 5 | 1 / 8 | 1 / 7 | 1 |
| Adapted rotary logits | 6 / 8 | 1 / 8 | 1 / 6 | 1 / 8 | 1 / 7 | 1 |
| Adapted H | 7 / 8 | 1 / 8 | 0 / 3 | 0 / 8 | 1 / 7 | 0 |
| Adapted Z | 7 / 7 | 2 / 8 | 0 / 3 | 0 / 7 | 1 / 8 | 0 |
| Adapted raw or aligned RGB | 8 / 8 | 8 / 8 | 8 / 8 | 8 / 8 | 8 / 8 | 8 |

The two failure modes differ.

1. **Misleading trim changed the ordering.** With the fixed v36
   references, Q and K each got 12/16 signs correct on plain views,
   13/16 on matching and 8/16 on misleading views. On the last set
   each identified seven hinges and one slide. Both predictions had
   the same sign on each layout. The absolute trim effect exceeded
   the joint effect on 7/8 layouts for each readout. Switching from
   identical trim to conflicting trim cut ordering from 8/8 to 1/8.
   No single change of threshold can fix reversed ordering.
2. **Decorations also shifted the whole score.** Adapting on other
   plain layouts raised center Q and K to 15/16 plain signs. Both then
   labeled all 32 decorated stills as hinges, including the slides with
   matching rails. For instance, adapted K on layout 2 gave the slide
   −0.298 plain, +0.359 with a ring and +0.239 with rails. This is a
   general sensitivity to the face treatment as well as a response to
   a specific visual cue.

The adapted RGB templates can match the exposed outer contours.
The cosmetic pixels were identical within each plain reference pair,
so the raw template assigns them zero weight. This control shows the
task is visually distinguishable within the drawing family. It does
not establish a general visual rule for mechanical constraints.

## What survived outside the center?

After inspecting those failures, concatenate the four peripheral
descriptors in site order, retaining each head and block. Keep the same
projection rule. This omits explicit center sampling. The vectors can
still depend on the center through the encoder, interpolation, spatial
centering and attention.

| Exploratory readout | Plain | Matching | Misleading | Same ring | Same rails | All six |
|---|---:|---:|---:|---:|---:|---:|
| Fixed outer Q | 3 / 7 | 4 / 8 | 2 / 6 | 4 / 8 | 2 / 7 | 2 |
| Fixed outer K | 3 / 7 | 4 / 8 | 3 / 6 | 4 / 7 | 3 / 7 | 3 |
| Adapted outer Q or K | 7 / 8 | 5 / 8 | 5 / 8 | 5 / 8 | 5 / 8 | 5 |

With the four plain reference pairs per fold, both outer readouts got
13/16 misleading signs correct. They recognized all eight hinges and
five slides. The joint effect was larger than the trim effect on every
layout. Good ordering still left three slides on the wrong side of zero.

### Fresh misleading pairs

Freeze both adapted banks and both site choices before rendering a
second set with a different seed offset (31789 in place of 7921).
Reuse the angle ranges, color schedule, drawing family and opposite
parity rule. The 16 new images contain only the two misleading cases
per layout. No image or label from this second set enters a centroid.

| Adapted readout | Hinge | Slide | Individual | Complete | Ordered |
|---|---:|---:|---:|---:|---:|
| Center Q | 8/8 | 0/8 | 8/16 | 0/8 | 6/8 |
| Center K | 8/8 | 0/8 | 8/16 | 0/8 | 6/8 |
| Outer Q | 8/8 | 4/8 | 12/16 | 4/8 | 8/8 |
| Outer K | 8/8 | 4/8 | 12/16 | 4/8 | 8/8 |
| Aligned RGB | 8/8 | 8/8 | 16/16 | 8/8 | 8/8 |

The directional prediction survived. Both peripheral readouts improved
the complete-pair count. They failed on the same four slides (2, 5, 6
and 7). Their errors are correlated. On layout 7 the outer K scores
were +0.518 and +0.300. The slide on layout 7 scored above
the hinge on layout 1 (+0.246) using the same reference fold. A single threshold within that fold
would still fail. These results support an image-dependent ranking cue
within this family. The subset cannot retest the six-image criterion.

**Next falsifier.** Change the outer housing independently of the
running surface. Keep the same contact geometry with a square and a round
housing, then change only that geometry under one housing. Keep the
peripheral sites and references frozen. Check whether individual
class decisions follow the working surfaces across both changes.

### Verification

Both runs repeated a DCAE-V input exactly. The residual and first-batch
rotary checks, plus the repeated query, matched exactly at all 54 blocks.
The first SDPA check reported zero maximum error. Re-rendering the
previous panel reproduced 88 RGB images exactly. The shared fixed
readout reproduced 640 earlier scores exactly. Recomputing the new
panel's center Q, K and directed QK scores independently gave maximum
absolute disagreement below 7 × 10⁻¹⁶. A separate calculation using squared
distances reproduced the 64 Q and K scores on the fresh pairs within
4 × 10⁻¹⁶. All eight opaque pairs tied on all readouts.
The offline gallery includes both panels.

## What the test isolates

A single still must distinguish a bar that pivots from one that slides.
The intended mechanism is defined by the exposed outer contact geometry.
A circular race constrains translation and allows rotation. Two straight
ways constrain rotation and transverse motion. With maintained contact,
each sample at point (x, y) with normal (a, b) contributes one constraint
row (a, b, xb − ya) on planar velocity (vx, vy, ω). The test checks
rank two and the expected free motion for both sets of four contacts.
These are schematic drawings. The motion is stipulated by that ideal
model, with no dynamic simulation or observation of a real moving joint.

Eight previously unused layouts vary bar angle, position, finish and
stand geometry. Within each layout, cross the two mechanisms with three
face treatments. A ring suggests a hinge and parallel ribs suggest a
slide. Both are on the inner face. Both true joints keep their outer
working surfaces visible. Verify the following on the final RGB bytes.

- Varying the trim changes no pixel changed by switching the joint.
  The signed difference between the two joints is identical for all
  three treatments. All four contact witnesses stay visible. Four
  inner witnesses independently check the ring and rail labels.
- The center screw, measurement sites and exterior beyond radius 60
  stay fixed. An opaque cover produces the same image for both labels.

This gives 48 visible stills and eight covers. The 64 labeled cases
include each cover twice. Matching, misleading, fixed ring and fixed
rails regroup the same decorated stills. They are dependent comparisons.
The unit for the robustness target is a layout. Passing requires all
six visible signs correct on at least six of the eight layouts.

## How the signs are read

Reuse the [v36 capture and scoring procedure](hy_insert_relations.md).
Four copies of the single RGB still fill the DCAE-V input. One clean
8 × 8 × 32 slot enters the frozen distilled HyNomas transformer at
t = 0 with one initially zero text token. There is no history, prompt
or update to model weights. Coordinates are used only for measurement.
The mechanism location and bar orientation are supplied. This experiment
does not test finding the joint.

Q and K are sampled at the center after projection and normalization,
before rotary positions, with spatial means subtracted and each head
normalized after interpolation. Use all 54 blocks and 16 heads.
Q → K uses all 20 ordered non-self pairs between the center, two
points on the bar and two on the base. The rotary control uses the
uncentered pre-softmax logits. H, Z and two RGB crops give upstream
and appearance controls.

For each readout, project onto the difference of class means relative
to their midpoint. Divide by the squared length of the difference.
Sum numerators and denominators across blocks before dividing.
Positive predicts hinge, negative predicts slide, zero fails.

- **Fixed** uses the same eight reference pairs as v36.
- **Adapted** recomputes both means only from plain examples in the
  four opposite-parity layouts. This excludes all variants of the
  current layout and every decorated image. The two folds share the
  same drawing style. No heads, thresholds or layers were selected
  from the decorated results.

For each layout the joint effect is the average hinge-minus-slide score
at fixed trim, averaged over ring and rails. The trim effect is the
average ring-minus-rails score at fixed joint, averaged over hinge and
slide. Subtracting the latter from the former gives the misleading
pair's ordering margin. Absolute effect size tests which change moves
that readout more. A positive ordering margin alone cannot classify
one isolated still.

## Reproduce

Use the same local HyNomas checkpoints and Python environment for both
panels. Set PREV to the [v36 panel](hy_insert_relations.md#reproduce)
including its encodings and maps. Use a fresh OUT. Keep model files,
measurements and the self-contained gallery outside git.

~~~sh
set -eu
export PYTHONPATH="$PWD/scripts" HY_PIVOT_LAB="$LAB"
python3 scripts/hy_decoy_panel.py "$OUT"
python3 scripts/hy_pivot_encode.py "$OUT"
python3 scripts/hy_qk_probe.py "$OUT" --inserts
python3 scripts/hy_decoy_score.py "$PREV" "$OUT"
REP="$OUT/replica"
python3 scripts/hy_decoy_panel.py "$REP" --holdout
python3 scripts/hy_pivot_encode.py "$REP"
python3 scripts/hy_qk_probe.py "$REP" --inserts
python3 scripts/hy_decoy_score.py "$OUT" "$REP" --holdout
python3 scripts/hy_decoy_gallery.py "$OUT" --holdout "$REP"
python3 -m pytest -q -p no:cacheprovider spec/hy_decoy*_spec.py spec/hy_insert*_spec.py spec/hy_qk*_spec.py spec/hy_rotation*_spec.py spec/hy_drag*_spec.py spec/hy_contact*_spec.py spec/hy_pivot*_spec.py
for pattern in '*scene_rank*_spec.py' '*scene_response*_spec.py' 'qwen4_drag*_spec.py' 'qwen4_vision*_spec.py'
do
  python3 -m unittest discover -s spec -p "$pattern"
done
~~~
