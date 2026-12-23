# Scene Lab — isolating the lever support from its encoded context

## Design

The [matched-center experiment](scene_pivot_equal.md) found 16/16 aligned
immediate shifts on attached levers at Qwen attention 21. The median edit
was 2.26 times larger on attached than on detached stands. Two questions
remain. Which spatial input differences suffice? Does the effect survive
a smaller intervention?

Keep pairs 016–023, neutral conditioning, 512 × 512, seed 31415, σ = 0.35,
the signed grip, the center readout and zero-based branch indices fixed.
Each pair supplies two dependent transfers, near to far and far to near.
Pairs 020–023 were outside the original site selection but have been
evaluated before. The detached control retains a fixed far pivot while
a separate stand moves. Alignment in this control follows the distractor.

1. Keep the identical center from the previous experiment, including all
   subcells of each packed token. For each pair and arm separately, mark
   every 16 × 16 pixel tile with any near–far RGB change. This covers both
   stand positions. In the support condition preserve the original latent
   rows on these tiles. In the context condition preserve the complement.
   Equalize the other rows at their resting near–far midpoint, averaging
   in FP64 and rounding to FP32. Add the original signed grip and noise.
2. Check inactive near–far rows byte for byte before and after noising.
   Recombine the two sets of retained rows from disk and compare to the
   original matched-center sample hash. Check projected center equality
   across arms, views, grip signs and the archived reference. Replay the
   first sample without tracing and restore its unsplit input.
3. At each site let `d = ((donor+ − donor−) − (local+ − local−)) / 2`
   on the measured rows of the branch output. Set `t` to the minimum L2
   norm of d across the two arms and two spatial conditions for the same
   model, pair and site. Reciprocal directions have equal magnitude. Add
   `t d / ‖d‖` to the positive recipient and subtract it from the negative
   one. This preserves the local midpoint up to FP32 rounding. No weak
   direction is amplified. Edit strength is matched at the branch, not
   at the VAE input or output, and is specific to each model.
4. With the native frozen output head, measure the change in the near
   minus far rotation score after the selected residual addition. Invert
   the sign for near recipients so a positive shift follows the stand.
   Primary readout uses the original 4 px templates (T4). Check the
   16 px templates (T16), the T4 axis with a fixed denominator and the
   final clean model prediction separately. A sign change requires a
   strict zero crossing. This is one denoiser evaluation per sample.
5. At Qwen attention 21, replay the attached unsplit input. Verify all
   32 original branch traces and outputs against archived hashes and
   transplant at exactly the matched dose. If this also loses 16/16, the
   split alone cannot explain a loss. If both isolated conditions reach
   16/16, the effect does not locate a unique source of information.

## Qwen attention 21

**The attached effect survives reducing the dose on the unsplit input.
Neither isolated input preserves all 16 directions on the primary metric.**

| Attached input | Immediate T4 | Mean aligned shift | 020–023 | Final aligned | Final sign changes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unsplit, original strength | 16/16 | +0.06566 | 8/8 | 11/16 | 0 |
| Unsplit, matched strength | 16/16 | +0.02970 | 8/8 | 10/16 | 0 |
| Support only, matched | 14/16 | +0.02472 | 8/8 | 11/16 | 0 |
| Context only, matched | 10/16 | −0.00258 | 2/8 | 8/16 | 0 |

The matched strengths span 3.737–9.500 in L2, or 32–76% of the original
attached displacement in the same pair. The 32 original unpatched
outputs and full traces reproduced byte for byte. The unsplit matched
control was run only for the attached Qwen attention 21 case.

**Pair 018 accounts for both misses.** With support differences alone,
the unpatched near view already scores below the far view (−0.03515 vs
+0.02735). Both edits move closer to that reversed donor but against
the intended rotation, by −0.00082 and −0.00108 after sign alignment.
At the same dose the context-only shifts are +0.02268 and +0.02154,
and the unsplit shifts are +0.01766 and +0.02220. Changing the T4
denominator to a fixed one preserves the two misses. T16 yields 16/16
for support only, so the failure depends on which rotation template
is used.

**The support contrast is more consistent than the context contrast.**
For support only the detached stand gives 4/16, mean −0.00839. Average
the two signed directions per pair and subtract the matched detached
result. This contrast is positive on 8/8 pairs for T4 and T16, including
4/4 outside the original selection. For context only the detached stand
gives 8/16, mean +0.00271. The T4 contrast favors the attached case on
4/8 pairs, just 1/4 outside selection. Context-only effects vary in
direction, with large negative shifts on 023 (−0.09461 and −0.06874).

The support-only advantage is local to the readout. On 020–023 the
attached shifts go from 8/8 and +0.02425 at attention 21 to 6/8 and
+0.02625 after FFN 21, then 4/8 and +0.00102 at the native output.
The raw scores stay on the same side of zero at the output.

## Both models

Counts of aligned shifts on the original T4 readout, out of 16 in each
cell. Each cell lists **attached / detached**. A larger count on the
detached stand indicates more shifts toward the distractor.

| Frozen site | Support immediate | Context immediate | Support final | Context final |
| --- | ---: | ---: | ---: | ---: |
| Qwen attention 21 | 14 / 4 | 10 / 8 | 11 / 2 | 8 / 8 |
| Qwen FFN 17 | 10 / 7 | 11 / 4 | 12 / 12 | 5 / 4 |
| Ideogram attention 7 | 6 / 11 | 10 / 10 | 9 / 13 | 11 / 9 |
| Ideogram FFN 26 | 1 / 9 | 4 / 9 | 5 / 8 | 6 / 12 |

Ideogram FFN 26 is striking in the opposite direction. With support
differences alone, 15/16 attached shifts oppose the expected motion
(mean −0.04570), compared with 14/16 under T16 and 16/16 on the fixed
axis. All eight attached pair means are negative and below their
detached controls. The unswapped attached scores already have the
opposite near–far ordering on 7/8 pairs. Of 16 swaps, 13 get closer to
the donor score. These are consistent with transferring a reversed
local contrast. For context alone 12/16 oppose the target (mean
−0.00789), and only 5/8 pair means are below the detached control.
No branch intervention in either split or the extra strength control
flipped a final T4 sign. Qwen retained its near preference and Ideogram
its far preference.

## Limits and verification

The footprint covers 23–31 of 1,024 tiles. On attached pairs its median
fraction of squared input difference is 65.21% in Qwen and 89.40% in
Ideogram for the positive grip. Spatial isolation leaves encoded context
inside the support tokens and information about the support elsewhere.
A midpoint can also produce an unusual input. The two arms have distinct
layouts and distinct midpoint backgrounds. Matching branch norm removes
a size difference without matching input energy, feature direction or
local model sensitivity. Counts describe these eight reused scenes and
one seed. They do not establish a law of mechanics, predict rendered
motion or warrant an editor change.

The on-disk audit reconstructed all 128 original signed inputs from the
two partitions. It verified 512 signed cross-interventions and eight
self-transplants, including byte-identical upstream traces, inserted
values and unchanged sham predictions. The largest relative error of
actual FP32 edit length was 2.53e−7 for Qwen and 1.39e−7 or less for
Ideogram. Recomputing final gaps from native outputs gave zero difference.
Relative error of projected final responses stayed below 7.6e−6.
The additional 32 matched-dose control interventions passed the same
prefix, insertion and strength checks.

A discriminating follow-up is to keep the support and progressively
restore adjacent RGB-identical rings with the current dose fixed. Start
with 018 as a failure case and 023 as a counterexample to uniformly
helpful context. Lock a ring width before testing fresh layouts, and
compare against equally sized distant regions and detached stands.

## Reproduction

Use the native build flags, model environment, BASE, PREV, RANK and Python
environment from the [layer sweep](scene_pivot_layers.md#reproduction).
Set ARCHIVE to the [matched-center run](scene_pivot_equal.md#reproduce)
with its linked control encodings, original samples, hashes, projected
velocities and scores. Use a fresh OUT, absolute paths and at least 20 GiB
of scratch space. The baseline raw traces need not be retained.

```sh
set -eu
export PYTHONPATH="$PWD/scripts" PYTHONDONTWRITEBYTECODE=1
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
mkdir -p "$OUT"
for k in qwen ideo; do
  model=qwen_image21
  if [ "$k" = ideo ]; then model=ideogram46; fi
  crystal build --release -Dscene_pivot_trace "scripts/${model}_scene_response.cr" \
    --link-flags="$flags" -o "$OUT/$k-probe"
  crystal build --release "scripts/scene_pivot_lens_${k}.cr" \
    --link-flags="$flags" -o "$OUT/$k-lens"
  "$py" scripts/scene_pivot_split.py prepare "$k" "$BASE" "$PREV" "$ARCHIVE" "$OUT"
  for mode in support context; do
    "$py" scripts/scene_pivot_split.py trace "$k" "$BASE" "$PREV" "$ARCHIVE" "$OUT" --mode "$mode"
  done
  for mode in support context; do
    "$py" scripts/scene_pivot_split.py patch "$k" "$BASE" "$PREV" "$ARCHIVE" "$OUT" --mode "$mode"
    "$py" scripts/scene_pivot_layers.py score "$k" "$BASE" "$PREV" "$OUT/$mode" --lens "$OUT/$k-lens"
    "$py" scripts/scene_pivot_challenge.py "$k" "$BASE" "$PREV" "$RANK" "$OUT/$mode"
  done
  "$py" scripts/scene_pivot_split_audit.py "$k" "$BASE" "$PREV" "$OUT" "$ARCHIVE"
  if [ "$k" = qwen ]; then
    "$py" scripts/scene_pivot_split_control.py "$BASE" "$PREV" "$ARCHIVE" "$OUT"
  fi
done
"$py" scripts/scene_pivot_split_report.py "$ARCHIVE" "$OUT"
```

Run the audit before removing raw `.trace` files. The HTML and CSV can be
rebuilt from the smaller score files, target norms and verification records.
Re-evaluate after changing weights, numerical path, fixtures, spatial
partition, packing, grip, noise, centers, strength rule, sites or readout.
