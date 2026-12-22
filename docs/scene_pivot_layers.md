# Scene Lab — lever responses inside the two frozen image denoisers

## Question and test

Can a displaced pin change the direction implied by a grip at the opposite
end of a lever? Is there a branch where transferring only the gesture
response transfers this choice to the downstream computation?

This extends the [finite grip pilot](scene_pivot_intervention.md). Reuse
its eight synthetic pairs 016–023, 512 × 512, neutral text, noise seed
31415 and a single evaluation at σ = 0.35. No training, video history,
multistep sampling or image displacement measurement. Block indices start
at zero.

- Attached arm: the grip is at −138 and the pin at −64 or +64 in local
  bar coordinates. The center should move in opposite directions.
- Detached arm: the attached pin stays at +64. An extra stand with the
  same shape and paint changes position from (−64, 80) to (+64, 80).
  Both views should favor the far rotation. Check the gap to the fixed
  assembly, separate connected components, pin centers and pixel identity
  in the 40 px grip and 24 px center disks in the [fixture tests](../spec/scene_pivot_decoy_spec.py).
- Use the pilot's identical, shared, norm-matched VAE grip perturbation
  for each view of a pair. Run both signs, with the same noise.
  The selected **whole target rows** must be identical between signs at
  the input, including all four packed Ideogram subcells. The two views
  can differ at the input due to VAE context.

## What was captured

The [native tap](../scripts/scene_pivot_tap.cr) is compiled only with
`-Dscene_pivot_trace`. It runs in the sequential diagnostic probes.
Read the cached Qwen image suffix (32 blocks × 4096 channels) and the
Ideogram image rows following text (34 × 4608). Record the input, then
the projected attention output, the state after the residual addition,
the FFN down projection and the next state. Patching acts before the
corresponding residual operation, leaving native modulation, normalization,
gating and all subsequent blocks in place. The probes run the full image
path while gathering only the center rows. Unpack Ideogram before scoring
the original center mask. A patch still affects complete packed rows.

Two measurements answer different questions.

1. For a projected branch let D = A(+) − A(−). Measure
   `||D_near − D_far|| / (||D_near|| + ||D_far||)`, zero if both vanish.
   Any change, including sensitivity to appearance, can raise this number.
2. Project every post-residual state through that model's actual frozen
   output head at the native timestep. With identical center input across
   signs the center response is
   `R = clean(−) − clean(+) = σ × (velocity(+) − velocity(−))`.
   Compare it with the pilot's common, symmetric ±4 px rotation templates
   T4. The gap is the cosine for the near rotation minus the cosine for
   the far rotation. Floor the response norm at 10% of the unpatched
   final norm to suppress extremely weak intermediate states. Score the
   final output from actual clean predictions. Early head projections
   are diagnostic readouts, not trained velocity predictions at those
   depths.

A pair is **ordered** if the near view scores above the far view. A
**reversal** requires positive then negative, a stronger condition.
The detached control should give two negative values. Count wrong-way
sign reversals separately. Known rotations are a readout check using
the same alternatives, not unseen positive examples.

## Selection and intervention

Before reading the layer scores, reserve 016–019 to select one attention
and one FFN site per model. For each branch take the largest absolute
mean increment in the near-minus-far gap contrast from before to after
its residual addition. The other four pairs and every detached scene
are excluded from selection. The four reserved evaluation pairs are
still reused fixtures from the pilot. Exhaustive layer plots are
descriptive and susceptible to selection effects.

For each selected branch independently, exchange the gesture response
in both directions within the same arm and pair. Keep the recipient
midpoint. Compute in double precision and round to FP32.

```
patched(±) = (recipient(+) + recipient(−)) / 2
             ± (donor(+) − donor(−)) / 2
```

Compare both the immediate readout and the actual downstream output.
For a near recipient the expected shift is negative and for a far
recipient positive. Count how often the gap actually moves closer to
the donor's unpatched gap separately. A biased donor may score in the
wrong direction. Each arm and branch has 8 paired scenes × 2 transfer
directions = 16 scores, each obtained with two signs. These are paired
observations, not 16 independent trials.

## Unpatched results

| Model and boundary | Mean increment, 016–019 / 020–023 | Ordered | Reversal | Reversal, 020–023 | Detached +/− | Detached −/− |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen FFN 17 | +0.085 / +0.075 | 6/8 | 1/8 | 1/4 | 0/8 | 2/8 |
| Qwen attention 21 | +0.051 / +0.021 | 8/8 | 5/8 | 3/4 | 0/8 | 4/8 |
| Qwen final | — | 6/8 | 0/8 | 0/4 | 0/8 | 0/8 |
| Ideogram attention 7 | +0.073 / +0.028 | 4/8 | 2/8 | 1/4 | 3/8 | 4/8 |
| Ideogram FFN 26 | −0.127 / −0.049 | 2/8 | 0/8 | 0/4 | 0/8 | 8/8 |
| Ideogram final | — | 0/8 | 0/8 | 0/4 | 0/8 | 8/8 |

The first attention already responds differently across views, including
the detached arm. Mean raw interaction is 0.071 vs 0.031 for Qwen and
0.092 vs 0.089 for Ideogram. The first nonzero response does not locate
mechanical reasoning.

Qwen's mean contrast rises from +0.079 before FFN 17 to +0.159 after
it and reaches +0.305 after attention 21. Ordering holds in all eight
pairs from attention 21 through FFN 29. Five pairs reverse from attention
21 through FFN 22. By attention 29 none reverse. The final prediction
favors near on every view. With the pilot's other template (one-sided
+16 px endpoint minus still, averaged over the two pin positions), the
attention 21 ordering is still 8/8 but reversals fall to 2/8 real and
1/8 detached. At a 0.05 minimum gap on each side, T4 gives 4/8 real
and T16 gives 0/8.

Ideogram never orders more than six of the eight pairs. The exploratory
5/8 at attention 3 comes with 3/8 false reversals on detached stands
and falls to 0/8 on the real pairs after FFN 3. Attention 7 has one
wrong-way reversal in each arm. FFN 26 drives the real mean contrast
from −0.044 to −0.132. Both arms favor far throughout the final output.

## Swaps

A shift counts as aligned when it goes toward the rotation indicated by
the donor pin position, irrespective of whether it crosses zero. In the
detached arm this uses the extra stand's position, where no corresponding
effect is expected. A sign change compares patched vs unpatched **in one
view at the same depth**, unlike a reversal across two views above.

| Site | Arm | Aligned immediately | Immediate sign changes | Aligned at output | Aligned at output, 020–023 | Output sign changes | Mean signed shift, immediate → final |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen attention 21 | attached | 16/16 | 2/16 | 11/16 | 3/8 | 0/16 | +0.0680 → +0.0172 |
| Qwen attention 21 | detached | 6/16 | 1/16 | 6/16 | 4/8 | 0/16 | −0.0015 → −0.0046 |
| Qwen FFN 17 | attached | 11/16 | 4/16 | 7/16 | 6/8 | 0/16 | +0.0732 → −0.0060 |
| Qwen FFN 17 | detached | 7/16 | 2/16 | 10/16 | 6/8 | 0/16 | −0.0137 → −0.0002 |
| Ideogram attention 7 | attached | 8/16 | 1/16 | 9/16 | 3/8 | 0/16 | +0.0011 → +0.0042 |
| Ideogram attention 7 | detached | 8/16 | 2/16 | 5/16 | 3/8 | 0/16 | +0.0013 → −0.0100 |
| Ideogram FFN 26 | attached | 2/16 | 0/16 | 3/16 | 3/8 | 0/16 | −0.1001 → −0.0080 |
| Ideogram FFN 26 | detached | 6/16 | 0/16 | 7/16 | 3/8 | 0/16 | −0.0058 → −0.0029 |

The Qwen attention 21 effect survives a different readout. T16 still
gives 16/16 aligned shifts immediately on attached levers and 6/16 on
detached stands. A relative shift is much easier than crossing zero.
With T4 just two immediate signs change, both on selection pair 018.
With T16 only two signs change as well. Neither readout flips a final
decision. At the final T4 readout the donor gap actually gets closer in
14/16 detached transfers vs 11/16 attached, illustrating why matching
a donor score alone is insufficient.

On the four evaluation pairs, the mean signed shift after the Qwen
attention 21 transplant increases from +0.063 immediately to +0.115
after FFN 21. All eight shifts point the expected way through attention
26. This drops to six after FFN 26, five after attention 29, and three
at the output (mean +0.001). The drop is gradual and non-monotonic.
FFN 17 by itself has a weaker effect on the output.

To challenge the normalization, also project the difference between the
patched and original response vectors on the difference of the two unit
templates, dividing by the same original **final** norm at all depths.
Use − for near recipients and + for far. For those eight Qwen transfers
the mean goes from +0.037 at attention 21 to +0.077 at FFN 21 and −0.003
at the output. The mean magnitude of the final vector difference is
still 0.119 of the original final norm. The effect persists in the vector
without consistent alignment with the requested mechanical direction.

The two immediate Ideogram attention 7 averages are almost identical.
The FFN 26 transplant moves the final gap closer to the donor in 13/16
attached views but in the physically expected direction in only 3/16.
At the injection site the mean signed shift is negative for both T4
(−0.100) and T16 (−0.060) on attached levers. The observed preference
runs counter to the rotation hypothesis. Nothing in these interventions
establishes a usable direction selector in Ideogram.

## Limits, checks and decision

The detached arm changes the resting center latents less than moving
the real pin, despite equality of the visible center pixels. The median
ratio of the detached to attached between-view center difference norms
is 0.311 for Qwen and 0.176 for Ideogram. The decoy is offset and adds
a second stand. It controls for a visibly irrelevant moving object but
does not match its distance, context or intervention magnitude. The
template and the selection procedure are also privileged. Neither a
nonzero raw interaction nor a successful local shift establishes a
mechanical representation.

The Qwen attention 21 output is a candidate directional signal under
this probe. Do not promote either single-branch transplant to Scene Lab.
Next hold the center's resting latent rows equal across views, retain
the real vs detached support and the original signed grip, and repeat
the intervention at the frozen sites. Check that the original effect
returns with the original rows, then test new orientations and noise.
A loss under equalization would implicate local VAE context. Persistence
would motivate tracing attention from the grip and pin separately.

For each model:

- The original re-encoded still, all 32 archived native predictions,
  uninstrumented replay and both self-transplants match byte for byte.
- All 128 cross-swaps match the original captured rows up to the chosen
  branch, write the expected FP32 rows and change the following state.
  A separate check rebuilt the donor deltas and rescored the 64 paired-sign
  output gaps from the clean predictions.
- Compare the output head with the actual center response at the end of
  every unpatched and patched trajectory. The maximum relative L2 errors
  round to 6.46e−6 for Qwen and 1.83e−6 for Ideogram.

macOS interrupted one eight-block Ideogram submission with
`Impacting Interactivity`. The traced build now uses two blocks per
submission. Before continuing, both self-controls and one cross-swap
per branch reproduced the original outputs byte for byte, including
both cross-swap traces. The combined sweep used the 33 completed jobs and
reran the interrupted job. All checks passed on the combined outputs.
Normal builds keep the original eight-block submissions and do not compile the instrumentation.

## Reproduction

Use the native Apple Silicon toolchain, weights, Metal environment and
bridge object from the [frozen response run](scene_frozen_response.md#reproduce).
Set BASE to that run's pivot directory, including cached conditioning,
stills and per-view NPZs. Set PREV to the complete
[finite pilot output](scene_pivot_intervention.md#reproduction), not the
ranking directory. Set RANK to the original [ranking archive](scene_frozen_ranking.md#reproduction)
with the +16 px endpoints. Use absolute paths and a fresh OUT with several
GiB of scratch space. IDEO points to the original Ideogram VAE and NF4 to
the quantized transformer. Use the same Python environment as the pilot.

```sh
set -eu
export PYTHONPATH="$PWD/scripts" PYTHONDONTWRITEBYTECODE=1
export IDEO NF4 IDEOGRAM46_MODEL_DIR="$NF4"
export QWEN_IMAGE21_MODEL_DIR QWEN_IMAGE21_GGUF
export SDKROOT="$(xcrun --show-sdk-path)"
flags="-fuse-ld=/usr/bin/ld $PWD/build/bridge.o -framework Metal -framework Foundation -lc++"
for pat in 'scene_pivot*_spec.py' '*scene_response*_spec.py' '*scene_rank*_spec.py'; do
  "$py" -m unittest discover -s spec -p "$pat"
done
"$py" scripts/scene_pivot_decoy.py "$OUT/decoy"
for k in qwen ideo; do
  model=qwen_image21
  if [ "$k" = ideo ]; then model=ideogram46; fi
  crystal build --release -Dscene_pivot_trace "scripts/${model}_scene_response.cr" \
    --link-flags="$flags" -o "$OUT/$k-probe"
  crystal build --release "scripts/scene_pivot_lens_${k}.cr" \
    --link-flags="$flags" -o "$OUT/$k-lens"
  for task in encode trace; do
    "$py" scripts/scene_pivot_trace.py "$task" "$k" "$BASE" "$PREV" "$OUT" "$OUT/$k-probe"
  done
  "$py" scripts/scene_pivot_layers.py project "$k" "$BASE" "$PREV" "$OUT" --lens "$OUT/$k-lens"
  "$py" scripts/scene_pivot_layers.py measure "$k" "$BASE" "$PREV" "$OUT"
  "$py" scripts/scene_pivot_trace.py patch "$k" "$BASE" "$PREV" "$OUT" "$OUT/$k-probe"
  "$py" scripts/scene_pivot_layers.py score "$k" "$BASE" "$PREV" "$OUT"
  "$py" scripts/scene_pivot_challenge.py "$k" "$BASE" "$PREV" "$RANK" "$OUT"
done
```

Inspect `profiles.json` for branch interactions and post-residual gap
profiles, `patch/verified.json` for intervention checks, and `swaps.json`
for the full downstream trajectories and the split counts. The optional
CPU-only challenge rechecks the T4 profiles before using the alternate
endpoints and the fixed denominator, writing `challenge.json`. Slot zero is
the input. The readout slots are `2l+1` for attention and `2l+2` for
FFN. The raw trace additionally contains the projected branch before each
residual. Retain compact metrics, signed native outputs and checksums.
Raw trace files can be removed after validation. Reprojection or new
patch sites require regenerating them. Recheck these results if scenes,
packing, models, numerical route, conditioning, seed, timestep, gesture,
selection, masks or direction templates change.
