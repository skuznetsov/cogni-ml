# Opaque latent refinement on a flat plane

The [earlier registration experiments](latent_phase_hybrid.md) compare RGB and
feature losses. An RGB objective can also make a reconstructed opaque scene
partly transparent. The independent native readout below checks both failure
modes, including a small opening in the metal. This is a lab experiment at
192 × 192 with the frozen codecs and predictor from 90e59995. It changes no
Studio behavior.

## Controls and method

Start from a gated prediction of the translation. A is the decoded source.
Only its latent, the predicted latent and the requested offset enter the
solver. The decoder stays frozen. The source and translated foreground
(contrast above .10 against the top strip) plus a one-token halo determine
the active 12 × 12 lattice cells. Every other scalar must match A byte for
byte, including at initialization. Fit RGB and signed image derivatives on
the common domain using [L-BFGS](../scripts/qwen_image21_phase_lbfgs.py)
with ten history pairs and Armijo backtracking. The initial evaluation and
rejected trials count against the budget.

Use 32 evaluations with initial length 1, then restart from the identical
latent for 16 more with initial length .08. Compare an RGB restart to a
restart with extra penalties. Flood-fill the exterior of the foreground in
A, isolate the enclosed regions and derive a 3 × 3 boundary band. Penalize
alpha below 243/255 anywhere, and aligned mean absolute RGB errors above
.035 in the enclosed regions and .030 at the boundary. Rank accepted
iterates first by worst positive violation, then by penalized loss. This
provides a best effort. Only 16 of the 34 bounded solves met every internal
constraint. Inspect the resulting native PNG even if the solver reports a
feasible iterate. Opaque input and an isolated foreground are required.

Freeze outputs before loading destination information. The [independent
audit](../scripts/qwen_image21_phase_integrity.py) compares the native PNG
to B (the native reconstruction of the independently rendered destination),
raw B, and aligned A. The strict detail test requires all three colored
centers within 3 px, no extras, per-color IoU at least .55 and both object
and mark MAE at most .08 against B. The 2 × 26 engraving needs MAE at most
.08 against B and signed gain between .5 and 1.5 against raw B. The opening
test requires an enclosed 4-connected non-gold region of 3–60 pixels at the
known center with background color error at most 30 byte levels. Gold uses
R > 190 and G > 150. The combined check requires detail, engraving, opening
and minimum alpha at least 240/255. On RGB inputs the alpha test is vacuous.

## Qwen results

Thirty moves of **one** marked pendant, +1 through +15 on each axis.
Background MAE uses native A and byte units outside the expanded union of
the two silhouettes. Strip MAE uses B and unit RGB. Hole IoU counts a
failed opening as empty.

| Solver | Detail | Engraving | Opening | Opaque | Combined | Pixels below 240 | Hole IoU | Strip MAE | Background MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RGB 32 | 30 | 17 | 29 | 10 | 7 | 281 | .7974 | .07647 | .3003 |
| RGB 32 + 16 | 30 | 21 | 29 | 12 | 9 | 226 | .8301 | .06985 | .2860 |
| RGB 32 + bounded 16 | 30 | 21 | 30 | 30 | 21 | 0 | .8758 | .07036 | .2883 |

- Development used +4X, +11Y, +9X, +2Y, +10X, +3X, +7X and +12X.
  On the other 22 positions the two restarts passed 8 and 15 times.
  Both passed engraving 15 times. The constrained restart removed all
  98 low-alpha pixels on those positions. Strip MAE rose from .06905 to
  .06987. Across the 30 there were twelve combined gains and zero losses.
  The four extra signed or alternate-placement controls passed 1 and 3 times.
- The lowest alpha improved from 68 to 242 on the main paired restarts.
  The opening passed 30, 30, and 16 times at green thresholds 140, 150,
  and 160. The detector depends on the material. The independent geometry
  mask and raw errors remain necessary.
- All 68 restarts preserved inactive bytes. Native RGB still changed on the
  stationary plane. About .29% of those pixels changed by over five levels
  in at least one channel for the bounded restart. Saving an immutable
  source permits exact zero-pose recovery. These observations give no
  exact compositing guarantee.

## Reproduction

Use the same A latents, gated seeds, codec weights and test rows as in the
earlier experiments. Set ROOT to the test corpus and WEIGHTS to the Qwen
decoder weights. Use new directories. Native decode takes the output
latents from the two restart directories into a common PNG directory.
The audit also needs the source and B PNGs, raw B and masks from the
scoring corpus. The commands below use bash.

```bash
export PYTHONPATH=scripts
keys=(p{01..15}{x,y} minus_x minus_y swap_x swap_y)
python3 scripts/qwen_image21_phase_lbfgs.py "$ROOT" "$ROOT/out/qwen" first qwen "$WEIGHTS" --keys "${keys[@]}"
for mode in rgb bounds; do
  python3 scripts/qwen_image21_phase_lbfgs.py "$ROOT" first "$mode" qwen "$WEIGHTS" \
    --seed rgb --calls 16 --initial .08 --mode "$mode" --keys "${keys[@]}"
done
mkdir png
"$CODEC" decode qwen "$WEIGHTS" 192 png rgb/*.f32 bounds/*.f32
python3 scripts/qwen_image21_phase_integrity.py "$SCORING" qwen png report.json \
  --arms rgb bounds --keys "${keys[@]}"
python3 -m pytest -q spec/qwen_image21_phase_{lbfgs,integrity}_spec.py
```

An archived first solve was reused in this run. A fresh +4X first solve
matched its 32-evaluation latent byte for byte. Both restarts replayed
exactly at +12X and +9Y. All 34 archived first-solve records matched the
new audit on six historical measurements. Re-run after changing the
codec, solver, support, scene or scoring rules.
