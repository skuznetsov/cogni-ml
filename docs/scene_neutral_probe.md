# Scene Lab · Predicting the unloaded waist from the upstream fabric

## Test

Can a single image predict the local VAE response we would observe with
attachment pull removed? In the [previous study](scene_pull_probe.md),
a pair-trained network estimated a scalar horizontal displacement. This
experiment retains that readout, adds a learned reference before it and
keeps the old results for matched comparisons. No change to Studio.

The reference target is a 96-dimensional projection of a waist patch
from an independently encoded counterfactual. It is **not** a full
latent field, a reconstruction of the texture, or a physical stress
tensor. The target renderer keeps the exact background, cut, roll and
three independent natural bends and sets all three attachment offsets
to zero. Signed pull is horizontal displacement at garment row 191,
in pixels. Positive means rightward. The control for a free bodice is
an absent skirt. A connected, aligned route can also have zero pull.

### Isolation

- Each observed frame supplies a full waist view and a second view
  produced by masking the same frame **before** VAE encoding. The
  three known anchors define the waist line. Discard the entire side
  below that line plus a four-pixel interpolation margin, replace with
  gray and rebuild the reflected half from the masked rows. The mask
  needs no skirt, segmentation, displacement, cut name or route label.
- Across 828 observation keys, all interventions at each fixed cut,
  background and roll gave a byte-identical isolated view. There were
  only 39 such views. Both the full and masked passes use frozen native
  encoders. Two archived PNGs per encoder were replayed byte-for-byte
  through the native packed fields. A rerender reproduced the mapping
  and hashes of all 185 PNGs, including 143 distinct zero-pull targets.
- In the combined drape and tilt test there are 45 different inputs
  when grouping by isolated view, anchors and waist index. In 35 groups
  identical inputs have different true natural bends. Even an oracle
  that memorizes the test median for every input has 4.36 px mean
  absolute error over 144 waists. Always predicting zero gives 6.97 px.
  This is an empirical floor for **upstream-only scalar prediction on
  these scenes**. It does not bound estimators using the affected waist.
  For example, wrap/brick cases 00 and 04 share the same top at +7°
  with left natural bends of +9 and −9 px.

### Training and controls

Use the same 144 synthetic training frames in 48 triples and the same
held-out cuts, backgrounds and rolls as before. Train on halter and puff
against wood and knit, test on wrap and boat against brick and tile.
Fit on the two other noise grids for each of 9017, 35161 and 52489.
The clean diagnostic has separate weights. Repeated noise grids are
not additional independent scenes. No test counterfactual enters
fitting, threshold selection or single-frame inference.

At the waist and 32 px upstream, register 6 × 4 packed VAE vectors,
normalize, add local cosine affinities and apply the archived
training-only projection. A 192 → 128 → 97 SiLU network predicts a
96-component correction to the masked waist plus a scalar auxiliary
bend. Fit the difference relative to its training mean with squared
loss, adding 0.02 times the squared bend error in units of 10 px.
AdamW uses 160 full-batch steps at 0.003 on CPU. The signed readout
uses observed features minus the predicted reference. It has the
same loss, architecture and threshold calibration as the previous
anchored model. A stable variant adds matched nuisance consistency.

- **Offset** uses the actual masked waist plus only the training mean
  correction. **Blank** learns the same architecture with a uniform
  gray field, the same anchors and the same noise. **Separate** trains
  and tests with an independent context noise grid (seed + 1000003).
  Otherwise both views use the same 0.65 z + 0.35 ε grid. The previous
  anchored and stable weights must reproduce the older predictions.
- **Paired diagnostic** fits the same signed readout using the true
  zero-pull reference in training and evaluation. It requires a second
  image unavailable to the editor. It is scored separately on the 48
  combined-condition test scenes after the single-frame predictions
  are frozen. It provides no deployable classifier or calibrated gate.
- In the results file, the legacy row named `neutral` is still the
  prior total-bend readout minus estimated pull. The new feature error
  and auxiliary upstream bend are under `diagnostics.*.rest`. The
  paired diagnostic is under `oracle`. Test references and features
  are never loaded by the saved network during single-frame replay.

## Results

**Direction** counts correct signs on all 324 connected waists in the
combined drape and tilt test, including 111 pulls at or below 4 px.
**Loose** forces a first choice among three candidates on 36 partial
scenes × 3 noise grids. **False** counts thresholded false alarms on
12 fully attached scenes × 3 grids. **Pair** requires both signs on
±8 px reversals at a fixed endpoint. **Triple** requires both signs
and a zero within ±2 px on a new bend profile with nonzero common
endpoint. Each intervention column uses 12 groups × 3 grids.

| Encoder | Reference | Direction /324 | Weak /111 | Loose /108 | False /36 | Pair /36 | Triple /36 |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen | Previous anchored | 263 | 71 | 48 | 5 | 11 | 3 |
| Qwen | Previous stable | 260 | 67 | 50 | 12 | 9 | 2 |
| Qwen | Offset | 272 | 68 | 69 | 14 | 9 | 1 |
| Qwen | Blank | 283 | 84 | 66 | 11 | 18 | 3 |
| Qwen | Separate | 227 | 53 | 42 | 9 | 10 | 1 |
| Qwen | Learned | 244 | 65 | 54 | 14 | 15 | 8 |
| Qwen | Learned + consistency | 245 | 56 | 42 | 15 | 16 | 6 |
| Ideogram | Previous anchored | 269 | 56 | 74 | 5 | 32 | 9 |
| Ideogram | Previous stable | 272 | 59 | 73 | 6 | 35 | 16 |
| Ideogram | Offset | 289 | 76 | 69 | 9 | 36 | 20 |
| Ideogram | Blank | 272 | 62 | 59 | 4 | 17 | 5 |
| Ideogram | Separate | 282 | 69 | 70 | 7 | 31 | 12 |
| Ideogram | Learned | 291 | 78 | 80 | 10 | 33 | 12 |
| Ideogram | Learned + consistency | 290 | 77 | 79 | 8 | 34 | 11 |

Previous anchored → learned reference, by held-out noise grid.

| Encoder | Seed | Direction /108 | Loose /36 | Pair /12 |
|---|---:|---:|---:|---:|
| Qwen | 9017 | 91 → 73 | 16 → 16 | 4 → 4 |
| Qwen | 35161 | 83 → 86 | 16 → 18 | 2 → 5 |
| Qwen | 52489 | 89 → 85 | 16 → 20 | 5 → 6 |
| Ideogram | 9017 | 88 → 96 | 25 → 28 | 12 → 11 |
| Ideogram | 35161 | 88 → 95 | 26 → 26 | 10 → 11 |
| Ideogram | 52489 | 93 → 100 | 23 → 26 | 10 → 11 |

### What the controls rule out

1. **A crop of the ordinary field is not a clean reference.** For both
   encoders 12/12 fixed-edge reversals changed tokens sampled 32 px
   upstream from the original VAE field. Their pre-encoding masked
   images were identical. Leakage here includes spatial interpolation
   as well as the encoder receptive field.
2. **Accurate signed readout is possible with the right reference.**
   Given true paired references, Qwen recovered 323/324 signs (110/111
   weak), 106/108 first choices and 0.16 px mean absolute pull on
   free waists. Ideogram recovered 324/324, 111/111, 108/108 and
   0.07 px. Clean paired ranks were 34/36 and 36/36. These measurements
   use the true nuisance bend at test time and the same noise field.
   Rotating the held references within identical masked views changed
   45 of the 48 target frames and reduced this paired rank to 48/108
   on **both** encoders. Retraining under this swap left every single-
   frame prediction and threshold unchanged. The probe repeats the
   control in a temporary directory and fails on any difference.
3. **Better ranking does not establish recovery of the natural bend.**
   Across seeds the mean per-fold projected reference RMSE was 0.829
   for Qwen and 0.979 for Ideogram, compared to 0.679 and 0.942 with
   a constant correction, or 0.528 and 0.915 by leaving the observed
   features unchanged. Mean cosines of predicted and true flattened
   residuals were 0.437 and 0.597. Upstream scalar bend MAE was 10.05
   and 7.14 px, both worse than the 6.97 px zero predictor. On Qwen even
   the blank control beats the learned top on signs and first choices.
   On Ideogram weak signs explain the entire gain over anchored.
   Offset alone recovers 76/111 weak signs and 20/36 strict triples.
4. **No reliable automatic decision.** Qwen's first-choice count
   improved on 13 assignments, declined on 9 and tied on 14 across
   seeds. Ideogram improved on 10, declined on 7 and tied on 19.
   The number correct on all three grids went from 5 to 6/36 and
   21 to 19/36. With the threshold, Qwen made 29 correct and 26 wrong
   choices on partial scenes and declined 53. Ideogram made 19 correct,
   13 wrong and declined 76. Clean first choices fell from 19 to 17/36
   and from 26 to 24/36. With all route information hidden, every
   method scored chance (36/108). Keep the probe offline.

A useful next test is to infer a **set of possible natural bends**
from the isolated top, then compare their predicted waist responses
to the observed deformation at multiple heights. Hold the endpoint
fixed and vary the bend profile. Include an identical-view control
where the system should report ambiguity. Do not force a single bend
when equally plausible explanations imply different attachments.

## Reproduction

Use the directories V, W, X and environment from the
[previous run](scene_pull_probe.md#reproduction), including the
compiled native bridge, model paths and Python with PyTorch 2.6.
Choose a new sibling directory Y. Run from the repository root.

~~~bash
set -eu
"$py" scripts/scene_neutral_fixtures.py "$Y" "$X" "$W"
for k in qwen ideo; do
  model=qwen_image21
  if [ "$k" = ideo ]; then model=ideogram46; fi
  crystal build --release -Dscene_pivot_trace "scripts/${model}_scene_response.cr" --link-flags="$flags" -o "$Y/$k-probe"
  "$py" scripts/scene_bodice_probe.py encode "$Y" --kind "$k"
done
"$py" scripts/scene_neutral_probe.py "$Y" "$X" "$W" "$V"
"$py" scripts/scene_neutral_audit.py "$Y" "$W" "$X"
"$py" scripts/scene_pull_gallery.py "$Y" "$W" "$X"
for group in scene_neutral scene_pull scene_drape scene_bodice scene_print scene_dot scene_pivot scene_region scene_fabric; do
  "$py" -m unittest discover -s spec -p "${group}*_spec.py"
done
~~~

The archive contains the manifests, encodings, CPU checkpoints,
results, independent recount and local gallery. Keep the folders
adjacent for the relative gallery links. Re-encode after changes to
the source frames, mask, VAE or packing. Refit after changes to the
noise, projections, labels, split or training protocol.
