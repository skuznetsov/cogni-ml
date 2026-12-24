# Scene Lab · Selecting a natural drape from two latent rows

## Question and decision

Does a family of possible zero-pull states resolve the ambiguity of
[one predicted reference](scene_neutral_probe.md)? The selector was
sensitive to changes that leave the endpoint fixed. Its choices did
not improve the two main outcomes together on either encoder. Keep
this as an offline experiment. Leave Studio unchanged.

A rightward displacement is positive. "Pull" is horizontal attachment
displacement at garment row 191 in the synthetic renderer. Natural
drape is the independent bend that remains with that displacement
set to zero. Neither variable measures force. Every observation has
three known waist anchors and hides the skirts before VAE encoding.
The probe has no video, segmentation labels or unmasked lower view.

## Why two heights

In the cubic renderer, a unit of pull moves the centerline by 0.074
and 0.619 px at rows 168 and 184. A unit of drape moves it by 0.165
and 0.870 px. For pull −8 and drape +8 the endpoint is unchanged but
the two rows move by 0.73 and 2.00 px. This 2 × 2 displacement matrix
has condition number 30.7. The rows give distinct cues in the renderer,
yet separating their contributions is sensitive to measurement error.
The VAE sees interpolated features with overlapping receptive fields.
It does not supply direct centerline measurements.

## Experiment

- Reuse the archived native Qwen Image 2.1 and Ideogram 4.6 Dev
  frozen fields, packed as 32 × 32 vectors of width 64 and 128.
  Recheck image and field digests, native replay sentinels and the
  prior anchored predictions. No new images or VAE fitting.
- Fit a separate bank, selector and signed readout for each encoder
  and held noise grid. The 144 training frames form 48 matched triples
  on halter/puff, wood/knit. Test on wrap/boat, brick/tile and unseen
  camera rolls. For each of 9017, 35161 and 52489 use the other two
  grids in fitting and calibration. Use 0.65 z + 0.35 ε with the same
  noise for both views. Clean uses a separate fit. Calibration uses
  odd training assignments from the older drape experiment.
- The bank sees two 96-dimensional projections of the **isolated**
  upper fabric, near the waist and 32 px above it. The masked image
  is encoded separately from the same frame. A 192 → 128 → 432 SiLU
  network produces three 144-component coefficients. Combine these
  with 1, d and d²/(1+d²), where d is natural displacement in units of
  10 px. Fit the residual over the masked view with squared loss
  against actual zero-pull training images. The normalization is
  shared within each block. Evaluate 11 states from −20 through +20
  px in steps of 4. Training labels are continuous and reach ±22.
- Each state predicts the prior 96-dimensional waist representation
  plus two 24-dimensional projections of six packed vectors per row.
  Fit the two PCA bases separately on **training** within-triple
  changes at +8 and +24 px from the registered waist. Each hypothesis
  represents one waist, without reconstructing the full garment.
- The selector is a shared 48 → 48 → 1 SiLU network. For each candidate
  it sees only the two observed-minus-proposed row vectors, scaled
  by their training RMS. It learns the signed error in the candidate's
  natural bend. Take the smallest absolute predicted error. No index,
  pose label or true bend is fed to the selector. The signed head uses
  the observed 96-vector minus the chosen reference, with the earlier
  anchored loss. Train it with the bank evaluated at the true training
  drape. This creates a train-to-test mismatch if the selector errs.
  AdamW uses learning rate 0.003, 160 steps for the bank and signed head,
  100 for the selector. All fitting runs on CPU.
- Single-row selectors are refitted on just one 24-vector. Fixed uses
  the central state and reversed takes the negative of the winning
  bend. They all share the exact same bank and signed head. Each
  abstention threshold is calibrated separately. The prior single
  reference and offset methods have their own archived readouts.
- **Exploratory transfer** followed the first negative run. Train two
  auxiliary banks, each excluding one of the two training cuts. On
  the excluded cut supervise the selector with the candidate nearest
  the actual zero-pull 96-vector. The projections still use all training
  cuts. Use the original bank and signed head at evaluation. This changes
  both the bank exposure and selection target. No test example entered
  a fit, but the follow-up shares the initial test set.

## Results

The combined test has 36 scenes with one free bodice and 12 with all
attached. Three grids repeat the same scenes. Direction counts signs
on attached waists, including small displacements up to 4 px. Loose
forces the smallest absolute pull among three when one is free. Gated
counts correct free choices after abstention. False counts false alarms
on fully attached scenes. Pair requires both signs on fixed-edge ±8 px
interventions. Triple also requires the zero estimate within ±2 px on
a new quintic drape profile and nonzero fixed edge.

| Encoder | Method | Direction /324 | Weak /111 | Loose /108 | Gated /108 | False /36 | Pair /36 | Triple /36 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen | Prior offset | 272 | 68 | 69 | 33 | 14 | 9 | 1 |
| Qwen | Prior single | 244 | 65 | 54 | 29 | 14 | 15 | 8 |
| Qwen | Fixed | 261 | 48 | 59 | 0 | 1 | 0 | 0 |
| Qwen | 168 | 224 | 60 | 35 | 7 | 2 | 10 | 2 |
| Qwen | 184 | 185 | 56 | 44 | 2 | 4 | 3 | 0 |
| Qwen | Both | 207 | 57 | 28 | 4 | 8 | 19 | 4 |
| Qwen | Reversed | 243 | 52 | 34 | 0 | 2 | 1 | 0 |
| Qwen | Transfer | 211 | 53 | 37 | 8 | 5 | 22 | 5 |
| Ideogram | Prior offset | 289 | 76 | 69 | 28 | 9 | 36 | 20 |
| Ideogram | Prior single | 291 | 78 | 80 | 19 | 10 | 33 | 12 |
| Ideogram | Fixed | 259 | 46 | 60 | 0 | 0 | 1 | 0 |
| Ideogram | 168 | 269 | 76 | 56 | 10 | 2 | 30 | 6 |
| Ideogram | 184 | 289 | 77 | 67 | 19 | 7 | 24 | 6 |
| Ideogram | Both | 291 | 79 | 64 | 16 | 7 | 31 | 6 |
| Ideogram | Reversed | 241 | 46 | 40 | 0 | 0 | 0 | 0 |
| Ideogram | Transfer | 280 | 78 | 64 | 14 | 2 | 23 | 7 |

Single reference → two rows, retaining the original seeds.

| Encoder | Grid | Direction /108 | Loose /36 |
|---|---:|---:|---:|
| Qwen | 9017 | 73 → 66 | 16 → 8 |
| Qwen | 35161 | 86 → 71 | 18 → 11 |
| Qwen | 52489 | 85 → 70 | 20 → 9 |
| Ideogram | 9017 | 96 → 97 | 28 → 17 |
| Ideogram | 35161 | 95 → 97 | 26 → 22 |
| Ideogram | 52489 | 100 → 97 | 26 → 25 |
| Qwen | Clean | 79 → 79 | 17 → 10 |
| Ideogram | Clean | 94 → 100 | 24 → 27 |

Compared with the prior single reference, the two-row method corrected
29 Qwen signs and lost 66. Ideogram corrected 19 and lost 19. For free
choices the wins and losses were 12 and 38, then 13 and 29. Each pair
uses the same frame and grid for both estimates.

## Where does the selection error grow?

Replay the same saved two-row selector on four populations. Errors
below are mean absolute errors of the chosen natural bend, in pixels,
across the three noisy folds. These are repeated measurements. The
rows isolate the noise-grid change on identical training scenes.
Subsequent rows also change the distribution of pulls and drapes.

| Views | Waist observations | Qwen | Ideogram |
|---|---:|---:|---:|
| Training triples, fitted grids | 2,592 | 2.14 | 1.52 |
| Same triples, held grid | 1,296 | 3.25 | 2.29 |
| Other assignments, training layouts, held grid | 432 | 5.39 | 3.54 |
| Held layouts and assignments, held grid | 432 | 9.72 | 6.52 |

The last two rows use the combined drape and roll condition on the old
training and test designs. The known-layout set overlaps threshold
calibration. Thresholds do not enter bend selection. The large gap
survives a check on the same held grid. Cut, background, camera roll
and displacement ranges change together, so this cannot isolate a
single cause. See `diagnostics.*.shift` in the saved results.

## Is the candidate set itself useful?

After freezing predictions, select the candidate minimizing squared
error to the hidden paired 96-vector for each waist. This diagnostic
needs an unavailable second image. It optimizes feature distance, so it
does not bound the best possible classification. Keep the exact same
signed readout.

| Encoder | Choice | Drape MAE px | Reference RMSE | Direction /324 | Loose /108 |
|---|---|---:|---:|---:|---:|
| Qwen | Fixed | 6.97 | 0.740 | 261 | 59 |
| Qwen | Two rows | 9.72 | 0.934 | 207 | 28 |
| Qwen | Transfer | 8.05 | 0.871 | 211 | 37 |
| Qwen | Hidden paired reference | 3.16 | 0.694 | 279 | 84 |
| Ideogram | Fixed | 6.97 | 1.054 | 259 | 60 |
| Ideogram | Two rows | 6.52 | 1.095 | 291 | 64 |
| Ideogram | Transfer | 6.81 | 1.124 | 280 | 64 |
| Ideogram | Hidden paired reference | 1.76 | 0.820 | 299 | 78 |

Qwen used +20 on 96 of 432 waists, with mean prediction +6.60 px
against actual +0.03. Both extremes together accounted for 109 Qwen
and 75 Ideogram choices. Under hidden-reference selection neither
encoder used an extreme. For example, on wrap-brick-04 at seed 9017,
Qwen chose +8, +16, −20 instead of −9, −5, +5. Predicted pulls were
+5.58, −29.51, +10.75 px, selecting the left bodice. The right one
was free. The single reference got it right.

The fixed-edge test depends on the selected bend. Reversing the
selection drops 19 to 1 and 31 to 0 correct pairs.
But reversed selection beats the primary Qwen method on ordinary signs
and loose choices. A sensitivity to interventions is insufficient for
absolute decisions. The combined test also favors strong pulls. A fixed
reference gets 213/213 strong signs on both encoders and almost never
solves the fixed-edge pair.

Reassigning 45 held references among byte-identical upstream views
and refitting left every single-frame prediction, threshold and both
saved selection tables unchanged. Hidden-reference loose choices fell
from 84 to 50 and 78 to 47. Identical field, masked view, pose and grid
inputs share one evaluation to avoid batch rounding differences.
The late-onset control remains at 36/108 for every method.
Saved checkpoints replay a single case per fold
without any reference target. The older result field named `neutral`
is the older total-bend estimate minus the new pull, not a bank choice.
Use `selection` and `transfer_selection` for actual selected bends.

Next test the forward problem on new layouts. Given a drape hypothesis
and a possible pull, predict the two measured row responses jointly.
Vary them independently in training, including fixed-edge reversals.
Check whether multiple explanations remain indistinguishable before
making a hard attachment choice. A physically aligned attachment can
still look identical to a free one.

## Reproduction

Use the V, W, X and Y archives in the
[previous experiment](scene_neutral_probe.md#reproduction), with frozen
native encodings and the saved v69 projection checkpoints. Choose a new
sibling output directory Z. Run from the repository root.

~~~bash
set -eu
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/scripts"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
"$py" scripts/scene_hypothesis_probe.py "$Z" "$Y" "$X" "$W" "$V"
"$py" scripts/scene_neutral_audit.py "$Z" "$W" "$X"
"$py" scripts/scene_pull_gallery.py "$Z" "$W" "$X" "$Y"
for group in scene_hypothesis scene_neutral scene_pull scene_drape scene_bodice scene_print scene_dot scene_pivot scene_region scene_fabric; do
  "$py" -m unittest discover -s spec -p "${group}*_spec.py"
done
~~~

Keep results, audit, checkpoints and gallery together outside the
repository. Preserve sibling paths for image links. Re-encode following
changes to renderer, mask, packing or VAE. Refit and recount after
changes to grids, projections, calibration, training or splits.
