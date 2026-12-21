# What joint information can a still supply to HyNomas?

**Decision.** Use these vectors as evidence for a reversible suggestion
when the visual style and sites are known. Keep automatic constraint
selection off. The role of a point on an arm transferred poorly across
renderers even when the image family remained recognizable. The next
discriminator is a single chassis with interchangeable pivot and rail
inserts, crossed with decorative caps, paint and camera. Hold out whole
chassis designs and require both joint types to win on matched pairs.

## Support choice

The [previous rotation probe](hy_rotation_response.md) compared responses to
imposed drags. This experiment reads the **unmodified still**. It gives
the evaluator two pin locations, a grab and, where available, the ends
of both posts. It never asks the model to locate the pins.

The first 16 near and far pairs (32 views) provide examples. Each
candidate has five evenly spaced samples along its post. At each
station, block and head, average the unit vector of the assigned
support minus that of its alternative over the examples. Take the dot
product of each new unit vector with that reference direction. Average
over heads and blocks for the pin, or also over stations for the path.
The direction retains its magnitude. No gradients or weight updates
are involved. The sign comes from labeled examples.

Each of the 106 test views is scored independently. A pair succeeds
only when both views select their assigned support, which swaps while
the pin coordinates and grab stay fixed. Ties fail. Painted and plain
are two renderings of the same eight layouts. The 32 main pairs cover
24 layouts.

| Complete pairs | Pairs | Q pin | K pin | Q path | K path | H path | Z path | Visible width |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| New near break | 8 | 7 | 7 | 8 | 8 | 8 | 0 | 8 |
| New far break | 8 | 2 | 2 | 8 | 8 | 8 | 1 | 8 |
| Painted stripe | 8 | 2 | 2 | 8 | 8 | 6 | 2 | 8 |
| Same layouts, plain | 8 | 6 | 6 | 8 | 8 | 8 | 2 | 8 |
| Prior stripe decoys | 8 | 3 | 3 | 7 | 7 | 7 | 0 | 8 |
| Mounted ninja cutouts | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| Mounted carton cutouts | 2 | 0 | 0 | 2 | 2 | 1 | 0 | 0 |

Q and K agreed on all 88 visible-post test views above. The correlation
between their signed path margins was 0.9993. H agreed with Q on 85/88.
The predeclared bar for a distinct projection advantage was at least
6/8 on each main panel and improvement over Z and H. Both paths passed
the absolute bar but tied H on three panels. The simple minimum occupied
width across each schematic post matched the perfect 32/32.

Several checks narrow the interpretation.

- The reference-free rule that favors higher cosine between neighboring
  stations got 9/32 for Q and 8/32 for K. Favoring the larger post-RoPE
  grab-to-pin logit got 1/32, as did the reverse direction.
- At fixed positions, swapping the break on the painted pair changed
  Q by mean cosine distance 0.030 at the pin and 0.203 halfway down.
  K gave 0.029 and 0.197. Repainting alone gave 0.016 and 0.087 for Q,
  0.015 and 0.087 for K. Pin choices flipped on 4/16 recolored views
  for each projection. Full paths never flipped.
- Dropping the pin sample retained 32/32 for both. Neighboring samples
  share tokens on the coarse grid. This ablation removes the explicit
  measurement at the pin, without isolating its receptive field.
  Near-only examples gave 31/32 for each path. Far-only examples
  gave 24/32. One head selected on the reference pairs by leaving
  both views out at once gave 23/32 for Q and 28/32 for K. These
  diagnostic variants do not change the main readout.
- Each of the eight hidden pairs with byte-identical inputs and opposite
  assignments failed as expected. In the two original clips both pin
  readouts selected the ninja hand over the carton print in both crops.
  That matched later relative stillness on IMG_6322 alone. The clips
  provide no joint-type labels.

A post-hoc depth check used the first 6, 27 or 54 entries of the
stored A-minus-B profiles, with no per-layer sign adjustments. On the
32 main pairs, Q paths gave 21, 31 and 32 complete pairs respectively.
K paths gave 18, 31 and 32. This does not measure latency.

## Mechanism families and joint roles

The [second panel](../scripts/hy_qk_types.py) includes 180 stills,
one per mechanism instance. Each of the seesaw, slider and two-link
arm contributes 24 reference cases, 24 new seeds from the same
renderer and 12 scenes from a different generator. The readout
samples the pivot, carriage center or elbow. A second readout samples
the image center independently. XY compares distances to mean
reference locations. The [scorer](../scripts/hy_qk_families.py)
normalizes each reference class mean and compares by cosine,
averaged over heads and blocks. Only reference labels contribute
to the means.

The two revolute families permit an additional check. Compare only
one of the hinge references with the slider reference on a panel
containing the **other** hinge and new sliders. The omitted class
never contributes to either score. Reverse the hinge families and
report both recalls separately. This tests transfer across two
hinge designs. There is only one slider family.

An additional within-frame test was specified after seeing the support
results and before extracting the mechanism features. All 60 arms
contribute three sites each. For this readout the three reference
classes are the ground pivot, mobile elbow and free tip. Each test
point is classified independently, without a one-to-one assignment
constraint. Each complete arm requires three correct answers.
The alternate renderer changes shape, color and proportions and
omits the bright elbow marker. It cannot isolate the effect of the
marker alone.

| Readout | Family, new seeds /72 | Family, alternate /36 | Complete arms, new seeds /24 | Complete arms, alternate /12 |
|---|---:|---:|---:|---:|
| Q | 67 | 24 | 22 | 0 |
| K | 68 | 25 | 22 | 0 |
| H | 61 | 18 | 18 | 0 |
| Z | 49 | 16 | 2 | 1 |
| XY | 25 | 12 | 0 | 0 |

With samples at image center, Q and K still recognized 52 and 53 of
72 families in the original style and 20/36 each in the alternate
style. Some family information is available away from the joint.

Combining the two hinge predictions after the three-way classification
gave Q and K 48/48 revolute cases and 19/24 and 20/24 sliders on new
seeds. In the alternate style both got 24/24 revolute cases, but Q got
5/12 sliders and K got 6/12. Always choosing a hinge would already
score 24/36 in that panel.

| Hinge family omitted | Split | Q hinge | Q slider | K hinge | K slider |
|---|---|---:|---:|---:|---:|
| Two-link arm | New seeds | 14/24 | 24/24 | 17/24 | 24/24 |
| Seesaw | New seeds | 24/24 | 19/24 | 24/24 | 20/24 |
| Two-link arm | Alternate | 10/12 | 7/12 | 10/12 | 7/12 |
| Seesaw | Alternate | 12/12 | 6/12 | 12/12 | 6/12 |

Both Q and K recognized 70/72 arm points in the original style. On
the alternate arms, Q got 7 roots, 2 elbows and 4 tips out of 12 each.
K got 7, 3 and 4. Their per-point accuracy was close to the XY control
(14/36). No whole arm survived for either projection. A separate
float32 CPU recomputation matched every Q, K and H family and arm
decision, with maximum family score error below 2e-8.

After observing this failure, a two-fold diagnostic exchanged examples
0–5 and 6–11 within the alternate arm panel. Six references from the
other half of the alternate style raised complete arms to 3/12 for Q
and 2/12 for K, with 21/36 and 20/36 points. Six original-style
references from the corresponding half gave 1/12 arms and 14/36
points for both. H also got 3/12 arms using alternate references.
This reuses the test panel for diagnosis. The untouched fixed-reference
results above remain primary.

## Measurement

The [capture](../scripts/hy_qk_probe.py) uses one 256 × 256 RGB still,
four identical encoder frames, one 8 × 8 × 32 DCAE-V slot Z, frozen
distilled HyNomas (bac719a8, upstream a31c0fe0bcc4) at t = 0, one initially zero text token and 54 FP32
transformer blocks on MPS. The original 138 support rows use 130 unique
queries. Geometry is used for sampling after the forward computation.
H is the input shared by both image projections. Q and K are read after
their normalization and before rotary position encoding. Center each
channel over the 64 tokens and bilinearly sample the resulting grid.
Normalize each sampled head separately (16 × 128) or the whole vector
for H and Z. The two directional logits instead use uncentered rotated
vectors at both ends, scaled by the square root of head width, before
softmax.

The [support scorer](../scripts/hy_qk_score.py) checks query signatures
including latent bytes, sample geometry and block order. The single-head
diagnostic ranks candidates by complete reference pairs, then individual
hits, then lower block and head indices. The two full path heads selected
were Q (3, 7) and K (6, 1), zero-based. The block residual and rotary
replay checks were exact. A separate CPU implementation reproduced
every Q, K and H pin and path choice with absolute score differences
below 4e-9 on this run. This checks arithmetic downstream of capture.

## Reproduce

Use the original local weights, the previous experiment's input and
label files with their cached stills and latents, and a fresh OUT.
Only the research scripts need Python. Generated frames, block
measurements and the self-contained viewer stay outside git.

~~~sh
set -eu
export PYTHONPATH="$PWD/scripts" HY_PIVOT_LAB="$LAB"
mkdir "$OUT"
cp "$PREV/inputs.json" "$PREV/labels.json" "$OUT/"
python3 scripts/hy_qk_probe.py "$OUT"
python3 scripts/hy_qk_score.py "$OUT"
python3 scripts/hy_qk_types.py "$OUT/types"
python3 scripts/hy_pivot_encode.py "$OUT/types"
python3 scripts/hy_qk_probe.py "$OUT/types" --types
python3 scripts/hy_qk_families.py "$OUT"
python3 scripts/hy_qk_gallery.py "$OUT"
python3 -m pytest -q -p no:cacheprovider spec/hy_qk*_spec.py spec/hy_rotation*_spec.py spec/hy_drag*_spec.py spec/hy_contact*_spec.py spec/hy_pivot*_spec.py
for pattern in '*scene_rank*_spec.py' '*scene_response*_spec.py' 'qwen4_drag*_spec.py' 'qwen4_vision*_spec.py'
do
  python3 -m unittest discover -s spec -p "$pattern"
done
~~~
