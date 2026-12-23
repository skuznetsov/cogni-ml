# Scene Lab — matching the lever center before denoising

## Question

Does the [attention 21 effect](scene_pivot_layers.md) require differences in the
initial center tokens? The original Qwen signed transplant shifted the local
rotation score in the predicted direction on all 16 attached views. Changes
to VAE context were a competing explanation even though the center looked
identical in RGB.

Freeze the original pairs 016–023, neutral conditioning, seed 31415, 512 × 512,
σ = 0.35, shared signed grip, rotation templates, branch indices, native
numerics and original split. No new fitting or site selection. Each of the
eight pairs contributes two dependent directions of transfer. Pairs 020–023
were held out of the original selection but have already been evaluated.
The controls move a detached stand while the attached pivot stays far.
An aligned shift in this control follows the decoy.

## Intervention and checks

1. For each model and scene take the union of complete packed rows touched
   by the original center readout. Qwen has 5–8 rows of 64 channels.
   Ideogram has 8–10 rows of 128 channels, including all four subcells
   of each 2 × 2 pack. The readout still uses the original mask.
2. Within a scene, independently for each VAE, average the four original
   resting center arrays in FP64 and round once to FP32. Copy the same value
   to both pivot positions and both detached views. This avoids choosing
   one side as the reference. The midpoint is synthetic and may itself
   influence sensitivity.
3. Recreate every original sample and verify its archived hash. Add the
   same signed displacement and noise to the clamped inputs. Check zero
   overlap with the grip, byte equality of the resting center rows, noisy
   input rows and initial projected states across the eight signed views.
   Check every exterior byte against the archived sample. Replay the
   first input without instrumentation and restore its original center
   to check the native output against the original archive.
4. Use the unchanged [native branch taps](../scripts/scene_pivot_tap.cr)
   and [signed transplants](../scripts/scene_pivot_trace.py) at Qwen
   attention 21 and FFN 17, Ideogram attention 7 and FFN 26, zero-based.
   The branch midpoint stays with the recipient. Each transfer of the
   signed response requires two native evaluations. Compare the immediate
   and final template gaps, strict sign changes, an alternate T16 readout
   and the fixed-denominator effect. A positive mean or an aligned shift
   does not require crossing zero.
5. For the positive control rerun all 32 original signed attached Qwen
   views, recompute all 32 attention-21 patches, compare each full trace
   and output against the archived hashes, and rescore the archived
   projections using the original T4 templates. The primary test is
   whether 16/16 immediate aligned shifts persist on the clamped inputs.

A failure to recover the positive control would invalidate the comparison.
A loss after clamping could reflect local information or disruption from a
synthetic input. Persistence would show that the original center differences
are dispensable for this particular effect. It would not identify which
remote token supplies the signal.

## Qwen attention 21

**All 16 immediate shifts survive.** The original-center control reproduced
all 32 unpatched and 32 patched traces and native outputs byte for byte.
The mean signed shift on attached levers changed from +0.06803 to +0.06566
(−3.5%). The weakest new shift was +0.02226. All 16 changes also reduced
the distance to the unpatched donor score. On the detached control the
mean went from −0.00146 to +0.00539, with 6/16 aligned shifts in each run.
Averaging the two directions within each scene, the attached effect exceeded
its matched detached control in 8/8 scenes, including 4/4 outside selection.

This survives two readout challenges. The alternate T16 templates give
16/16 attached vs 8/16 detached shifts. Projecting the **change in the
response vector** onto the T4 axis and dividing by the same original
final response norm per recipient also gives 16/16 vs 8/16. The smallest
attached projection is +0.00676. Neither check adds independent examples.

**The shift rarely reverses a decision.** Before the swap the near score
exceeded the far score on all eight attached pairs, but only 3/8 straddled
zero in the expected order, down from 5/8. Both views of 018 and 020 now
favored far. After the swap, only the far recipient of 018 crossed zero
(−0.05668 to +0.00430). This is one of the four selection pairs.

| Readout after swapping attention 21, pairs 020–023 | Aligned shifts | Mean signed shift |
| --- | ---: | ---: |
| Attention 21 | 8/8 | +0.05848 |
| FFN 21 | 8/8 | +0.10518 |
| FFN 25 | 8/8 | +0.05831 |
| Attention 26 | 7/8 | +0.05583 |
| Attention 29 | 6/8 | +0.02372 |
| Native output | 3/8 | +0.00578 |

The corresponding fixed-norm mean projection goes from +0.03061 to
+0.06441 after FFN 21 and +0.00679 at the output. The final change vector
still has a mean relative L2 norm of 0.13312 on these views. Its projection
on the intended axis has weakened. These are readouts of a single
intervention carried through the remaining network.

**Intervention size differs.** The median within-pair ratio of attached
to detached patch norms at attention 21 is 2.26. The saved plus-minus
patch difference for a recipient is the donor's signed response. Therefore
half the L2 distance between those differences for the two views recovers
the size of one branch edit up to FP32 rounding. This estimate matched
the directly measured edit norms to relative tolerance 1e−5. Dividing
each pair's mean signed shift by its own edit size still gives a larger
attached effect on 8/8 pairs with T4 and 7/8 with T16 (exception 022).
This post-hoc ratio does not test the nonlinear network at equal edit size.

## Four frozen sites

The table counts shifts in the direction predicted by the **moving stand**
on T4, out of 16 per condition. On detached scenes this is a distractor.
The last two columns use the native clean output with matched centers.

| Site | Attached immediate, original → matched | Detached immediate, original → matched | Attached final | Detached final |
| --- | ---: | ---: | ---: | ---: |
| Qwen attention 21 | 16 → 16 | 6 → 6 | 11 | 6 |
| Qwen FFN 17 | 11 → 10 | 7 → 8 | 6 | 10 |
| Ideogram attention 7 | 8 → 10 | 8 → 7 | 8 | 8 |
| Ideogram FFN 26 | 2 → 2 | 6 → 6 | 9 | 1 |

No intervention changed the final sign. Qwen favored near throughout
and Ideogram favored far. In Ideogram attention 7 the mean attached
immediate shift rose from +0.00112 to +0.01065. On pairs 020–023
7/8 shifts aligned immediately, falling to 1/8 after FFN 7. The detached
control gave 3/8 immediately. FFN 26 on its own shifted opposite the
target in 14/16 attached views, and in all 16 under fixed normalization.
These results concern the original sites only.

## Scope and checks

Both models passed all 64 input checks each. Replay and restoration
matched exactly. Each model also passed 128 cross-swaps with unchanged
prefix bytes, exact inserted values and two identical self-swaps. An
independent recomputation of all 64 final gaps per model differed by at
most 4.45e−16. Relative L2 error of the final projected response against
the native prediction difference stayed below 7e−6 in both models.

Identical initial center states still produced different signed responses
between views in the first attention branch. On this input, information
from outside the matched rows suffices for the Qwen attention 21 effect.
The effect is specific to this intervention, seed and set of reused
scenes. It does not establish a direct path from the pin, a learned law
of mechanics or control of rendered motion.

Even adjacent tokens with identical RGB tiles can carry context from the
encoder. Using the positive grip, measure the fraction of total squared
near–far input difference in a one-token ring around the matched rows.
Exclude tiles with any changed RGB pixel from the numerator. Median
fractions were 5.21% attached vs 0.26% detached for Qwen and 3.39% vs
0.029% for Ideogram. These are available cues. Their use is untested.

Next, match all unchanged-pixel rows and leave only the support footprint
different, then run the complementary intervention keeping just the
context differences. Include sham swaps and equal-norm branch edits
before attributing a stronger response to actual attachment. Leave
Studio unchanged.

## Reproduce

Use the native build flags, dependencies and model settings from the
[original sweep](scene_pivot_layers.md#reproduction), with its BASE, PREV
and RANK. Set ARCHIVE to that completed sweep with its native samples,
hashes, compact projections, outputs, patches, encodings and decoy PNGs.
Set OUT to a fresh directory and build the same four probe and lens binaries
there. The old raw hidden-state traces are not required.

```sh
set -eu
"$py" scripts/scene_pivot_restore.py "$BASE" "$PREV" "$ARCHIVE" "$OUT/restore" "$OUT/qwen-probe"
for k in qwen ideo; do
  "$py" scripts/scene_pivot_equal.py "$k" "$BASE" "$PREV" "$ARCHIVE" "$OUT" "$OUT/$k-probe" "$OUT/$k-lens"
  "$py" scripts/scene_pivot_trace.py patch "$k" "$BASE" "$PREV" "$OUT" "$OUT/$k-probe"
  "$py" scripts/scene_pivot_layers.py score "$k" "$BASE" "$PREV" "$OUT"
  "$py" scripts/scene_pivot_challenge.py "$k" "$BASE" "$PREV" "$RANK" "$OUT"
done
"$py" scripts/scene_pivot_comparison.py "$ARCHIVE" "$OUT"
```

Inspect `restore/verified.json`, each model's `centers.json`, `profiles.json`,
`patch/verified.json`, `swaps.json`, `challenge.json` and the combined
`comparison.html` and `comparison.csv`. Preserve the compact outputs for
rescoring. Raw traces can be discarded after verification. Re-run from
source if the models, packing, numerical path, fixtures, noise, conditioning,
timestep, gesture, readout, clamp rule or patch sites change.
