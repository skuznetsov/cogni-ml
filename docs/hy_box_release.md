# Where does a one-still edit reach the neighboring box?

**Scene Lab experiment, 2026-12-21.** Moving part of box A produced a
measurable response in the joint and box B. Its size did not reliably
distinguish a rigid bar from simple contact. In the most informative
decoded example the marks on A moved while its attachment stayed put.
Keep automatic coupling off. The experiment leaves open how HyNomas
would respond to a coherent movement of the entire box and attachment.

## What was released

Reuse the [v39 stills, seeds and horizontal motion hypotheses](hy_box_motion.md)
from revision `8d662d7b`. Four matched appearance/seed groups each have
three stills differing only in hardware. The four branches per still are
neutral, push +64 px, pull −32 px and pull −80 px. There is no observed
motion, future target, text instruction, joint label or physics solver.
The chain has 48 px of slack. Under the minimum-displacement assumption,
B should move in all pushes, only the rigid short pull, and both the rigid
and chain long pulls. The actuator must work before that prediction can
be scored.

The frozen MPS diagnostic uses the pinned HyNomas distilled model
`bac719a8`, upstream `a31c0fe0bcc4`, BF16-rounded block weights with
FP32 computation and a 32 px grid pitch. Repeat one 512 × 512 still
four times for DCAE-V compression to one clean history slot. Cache its
K/V. Evaluate one future slot with one initially zero text token. This
simplifies temporal history, segment length and conditioning relative
to normal video inference. The denoiser loop first reproduced the
previous one-step contour output exactly for all 48 rows.

Release the union of the hardware rectangle (rows 4:6, columns 6:10)
and B (rows 5:11, columns 8:13), using half-open ranges. At each
evaluation, prescribe the shifted A contour and stationary context
outside these 36 cells with the current noise fraction. The release
wins every overlap. At the first input initialize the released cells
with (1 − σ) Z + σ noise. Then carry their previous Euler outputs
unchanged between evaluations. Nothing is pasted after the final step.
All links and actions use the same mask and the same per-group noise.

| Run | Input σ values | B marks retained in neutral | Median cosine of neutral B core vs source |
|---|---|---:|---:|
| Full | Eight shifted Euler steps from 1, shift 5 | 0/12 | 0.055 |
| Partial | 0.625, 5/12 | 0/12 | 0.740 |
| One-step anchor | 5/12 | 12/12 | 0.934 |
| Soft | 0.35, 0.175 | 12/12 | 0.962 |
| Soft with wider mask | 0.35, 0.175 | 12/12 | 0.962 |

Soft runs are exploratory follow-ups to neutral failure. Their initial
still bias can favor no motion. The wider mask uses columns 7:15 for B,
53 cells total, covering the +64 and −32 destinations. It releases
part of A's rim and does not cover the complete rigid −80 destination.
Those changes preclude a pure mask-size or step-count interpretation.

## Signal by block

Record the input and both residual states of each block, one-based, in
all evaluations. A pre-hook on `img_norm2` reads the image stream after
the gated attention addition. Block output is the state after the FFN
addition. The metric below is RMS of the difference to the matched
neutral divided by RMS of that neutral in the same area, expressed as a
percentage. It measures feature change, with no conversion to force or
distance. Areas are the joint, B core (6:10, 9:12), background
(1:3, 6:12) and driven area (7:10, 3:7).

**Full release.** At σ = 1 all 109 samples were exactly zero across
branches. The first prediction matched v39's free step. On step 2
attention in block 1 transmitted the first difference. Median post-FFN
B response over the 36 edits peaked per step at 0, 2.06, 4.87, 6.30,
8.36, 8.96, 7.46 and 6.97 percent, usually in blocks 52–54. The
original B was lost even without an edit. These are responses in the
released region, with no identifiable B to track. The twelve decoded
frames for the first appearance showed a multicolored patch replacing
B and the joint even in the three neutral branches.

**Wide soft release.** With the short pull and rigid bar the first
attention changed the joint by 0.574%, B by 0.236% and the background
by 0.171%, starting at zero. The first step's post-FFN B maximum was
16.54% in block 31. On the second step, B already differed at input
because the first step was carried forward. The largest increases in
blocks 23–25 occurred across the FFN additions. The following values
are medians over four appearances for this same short pull on step 2.

| Block | B after attention, rigid | B after FFN, rigid | B after FFN, contact | B after FFN, chain |
|---|---:|---:|---:|---:|
| 25 | 13.57% | 18.42% | 18.63% | 15.51% |
| 44 | 4.81% | 5.45% | 5.45% | 4.98% |
| 54 | 8.97% | 7.65% | 7.64% | 7.85% |

For the rigid case, absolute RMS of the B difference fell from 0.0459
after block 25 to 0.0117 after block 44, then rose to 0.0435 after
block 54. Relative response rebounded at block 53 (9.26%) and fell at
54 as the neutral norm grew. The joint reached 16.30% at block 53,
with background at 3.41%. There is no monotonic disappearance.
Pooling the 12 stills within each action, step 2 B response peaked
at block 25 for each command and had a local low at 44. The analogous
pattern was present with the original soft mask. At block 25 the
chain was below contact in three of four matched groups for *every*
action, and above contact in the fourth group for *every* action.
A lower pooled chain response alone cannot establish sensitivity to
slack being taken up. These are descriptive
layer choices on four groups, with no held-out prediction claim.

## Controls and actual motion

- Search both B mark columns (9 and 11, rows 7:10) over ±3 tokens.
  Require cosine ≥ 0.80 and margin ≥ 0.05 at each site. Check neutral
  against source first, then edits against their own neutral. Search A's
  columns 4 and 6 likewise. Allow either adjacent token for a half-token
  target. A match is a coarse nearest position.
- Both null branches were exactly unchanged. Moving the full B rectangle
  directly and erasing its vacated cells recovered both marks in 12/12
  right shifts and 12/12 left shifts after a separate σ = 0.35 step.
  This shows sensitivity to large translations. It does not test whether
  the model can generate them unaided.
- For each state project the edit difference onto the difference made by
  copying the neutral B core one token left or two tokens right. The
  denominator is the squared template norm. Direct B moves retained
  median projections 0.891 left and 0.791 right in final Z. The wide
  soft short pull had median 0.00154 left and push 0.00021 right.
  Templates change with layer and are not a shared physical coordinate.
  At block 54 the left projection was greater on short pull than push
  in 12/12 stills. The reverse comparison on the right projection held
  in only 6/12. The left contrast was larger with the bar than contact
  in only 1/4 matched groups.
- Wide soft B marks stayed at their neutral token offsets on 36/36
  edits. Both A marks matched the command on 12/12 short pulls and
  0/12 pushes or long pulls. The half-token long pull blurs the
  markings. The push is clipped where the release overrides A.
- Decode one appearance (seed 9017) separately with the original
  FP32 DCAE-V decoder, last image of each single future slot. As in v39,
  strict source print matching failed on all three wide soft neutrals.
  The following checks compare to the decoded neutral of each link.
  They cannot certify the original artwork. In the nine edited pairs
  the estimated horizontal shift was below 0.06 px for either B mark
  and 0.26 px for A's pin after camera correction. These are tracker
  estimates, without calibrated subpixel precision.
- In all three short pulls A's marks moved about 32 px left, but the
  painted width grew from 159 to 189 px. On pushes it shrank to 93 px.
  The long pull left a separate strip by the attachment. An exploratory
  guard requires both marks, the pin following the command and width
  change ≤ 8 px. No edited pair clears it. Scoring B as physically
  correct for staying still on a free short pull would miss this failure.

## Checking the joint path

On both wide soft steps, replace the eight future image states in
the hardware rectangle by the corresponding neutral states immediately
before every block. In a separate run do this for eight table cells
(rows 1:3, columns 6:10). The B core is disjoint from both rectangles.
Leave cached history, text and all other cells alone. Each comparison
uses the same noise, subject and step. This intervention tests whether
a changing local representation is necessary for the observed peak.
It cannot remove hardware information already distributed through the
still or other tokens.

Neutral outputs matched exactly on both steps. For the short pull,
the median paired ratio of clamped to unclamped B response was 1.002,
0.997 and 0.985 at blocks 25, 44 and 54 respectively. The block-25
peak survived, with individual ratios from 0.988 to 1.314. The bar
and contact medians at block 25 were still close (18.3% and 18.6%).

For terminal B, divide the norm of the change caused by clamping by
the norm of the original edit difference, both measured in Z. Compute
each ratio per still before taking the median.

| Command | Joint clamp | Table clamp | Median paired joint / table |
|---|---:|---:|---:|
| Push +64 | 14.7% | 1.65% | 8.23× |
| Pull −32 | 16.7% | 1.32% | 11.38× |
| Pull −80 | 16.8% | 1.96% | 7.30× |

The joint intervention changed B more in all 36 paired edits. These
are magnitudes of changes, not fractions of a force explained. The
joint is closer to B and includes parts of both boxes. The control
matches cell count only. Retain a local influence hypothesis. Next
drive the whole of A including its own attachment, freeing the middle
of the link and B. Reject failed neutrals or deformed drivers before
testing a rigid short pull against contact.

## Reproduction

First generate the v39 captures as described in [the previous experiment](hy_box_motion.md).
Use a new output directory on the same MPS host. The independent audit
reconstructs the commanded input grids and checks exact carry inside
the mask, matched nulls, finite traces and terminal equality.

~~~sh
export PYTHONPATH="$PWD/scripts"
OUT="$(mktemp -d)"
python3 scripts/hy_box_release.py "$PREV" "$OUT"
python3 scripts/hy_box_release.py "$PREV" "$OUT" --followup
python3 scripts/hy_box_release_trace.py "$PREV" "$OUT" --followup
python3 scripts/hy_box_release_decode.py "$OUT/release/sweep" "$OUT/release/full"
for mode in anchor partial soft
do
  python3 scripts/hy_box_release_score.py "$PREV" "$OUT/release/$mode" || exit 1
done
for mode in sweep full
do
  python3 scripts/hy_box_release_score.py "$PREV" "$OUT/release/$mode" --rgb || exit 1
done
python3 scripts/hy_box_release_ablation.py "$PREV" "$OUT"
python3 -m pytest -q -p no:cacheprovider spec/hy_box*_spec.py
~~~

The five main conditions yield 14,715 median rows in `layers.csv` and
180 per-still rows in `terminal.csv`. Each `trace.npz` keeps all four
appearance groups before aggregation. Recheck results on changes to
the source, model, conditioning, release, actuator or measurement.
