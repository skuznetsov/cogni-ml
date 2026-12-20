# Transfer to unfamiliar geometry and a controlled quarter-turn

The [absolute-pose experiment](latent_phase_canonical.md) and
[constrained solve](latent_phase_bounds.md) share an evaluation pendant.
To probe transfer, the [Crystal generator](../examples/qwen_image21_phase_transfer.cr)
defines two new outlines, each with its own texture, an opening, three
colored marks and a 2 × 26 engraving with a four-pixel period. Shape and
texture vary together. Two starting centers, (58,65) and (105,107),
cross four movements per pair. The same-phase +3 and +19 X differ by a
full Qwen stride and two Ideogram strides. +19 is outside the calibration
range. +11 Y and (−7,−11) complete the set. The diagonal Student performs
a temporary X and then Y transform. The iterative solvers optimize the
full displacement jointly from the same gated prediction. There is no
denoising, resampling of the output or pixel compositing.

Each input has an independently rendered raw destination. Target pixels,
target latents and masks stay out of optimization. Freeze predictions
before evaluating against native target B, raw B and aligned decoded A.
These are repeated placements of two assets, with no statistical claim
about real products. Objects are unoccluded and the plane has no shadows.

## Translation results

Each row covers 16 translations. The [combined check](latent_phase_bounds.md)
requires the colored details, engraving, opening and opacity together.
Ideogram emits RGB, so only Qwen can fail opacity. The last two columns
measure engraving MAE in unit RGB against the native target and the
independently rendered raw target. Lower is better.

| Codec / arm | Detail | Engraving | Opening | Combined | +3 X | +19 X | +11 Y | Diagonal | Strip vs B | Strip vs raw |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen aligned A | 16 | 16 | 16 | 16 | 4 | 4 | 4 | 4 | .04085 | .07177 |
| Qwen displacement | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | .15223 | .17235 |
| Qwen phase | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | .15215 | .17327 |
| Qwen RGB 32 | 16 | 7 | 16 | 6 | 1 | 1 | 3 | 1 | .06176 | .09174 |
| Qwen RGB 32 + 16 | 16 | 10 | 16 | 9 | 2 | 3 | 3 | 1 | .05559 | .08707 |
| Qwen RGB 32 + bounded 16 | 16 | 10 | 16 | 10 | 2 | 3 | 4 | 1 | .05533 | .08674 |
| Ideogram aligned A | 16 | 13 | 16 | 13 | 4 | 4 | 4 | 1 | .06832 | .10635 |
| Ideogram displacement | 16 | 1 | 12 | 1 | 0 | 0 | 1 | 0 | .10351 | .13850 |
| Ideogram phase | 16 | 1 | 13 | 1 | 0 | 0 | 1 | 0 | .10342 | .13901 |
| Ideogram Adam 32 | 16 | 13 | 16 | 13 | 4 | 4 | 4 | 1 | .06702 | .10676 |

At equal Qwen restart budgets, the bounded variant removes all eight
pixels below alpha 240 and gains one combined pass. Both restarts pass
engraving ten times. On Ideogram, the three Adam failures are exactly
the same three diagonal cases as in the aligned-source control. The
diagonal also changes the signs and lengths of both offsets. These rows
cannot isolate the cause. The two solvers have different budgets and
objectives, so the counts do not rank the codecs.

A strong counterexample to using the pass count as a fidelity guarantee
is raw B itself. Scored against decoded B, raw B passes engraving 15/16
times for Qwen and 0/16 for Ideogram. Native B passes 16/16 on
these fixtures. Relative to the phase Student, the bounded Qwen solve
reduces engraving error against raw B on 16/16 placements and Ideogram
Adam on 14/16. Both reduce object and engraving error against native B
on all 16. Mean stationary background errors against A remain .354 and
.187 byte levels respectively. Background equality is not guaranteed.

## Rotation falsifier

Use one clockwise rotation by 90 degrees with translation (+11,+11).
Transpose and reverse the source only in the loss. Translate the rotated
field to align boundary-centered object coordinates, restrict the loss to
the common domain, and fit the frozen decoder for 32 gradient evaluations
using RGB and signed slopes. Initialize at source A. Only the 40 active
cells on the 12 × 12 packed lattice may change. This combines a rotation,
a translation and a different starting guess. It cannot identify the
effect of rotation alone.

The [rotation audit](../scripts/qwen_image21_phase_rotation.py) verifies
that the raw oracle matches the analytic transform exactly on the overlap.
In an object-aligned window, measure the three color components, the true
opening IoU and luminance carrier amplitude relative to the raw engraving.
The two independent reruns reproduced their solver outputs byte for byte.

| VAE / input | Detected marks | Hole IoU | Amplitude vs raw | Object MAE vs raw |
|---|---:|---:|---:|---:|
| Qwen source only | 2/3 | .000 | .152 | .0442 |
| Qwen with target tokens | 3/3 | .938 | .659 | .0230 |
| Ideogram source only | 2/3 | .000 | .074 | .0629 |
| Ideogram with target tokens | 3/3 | .969 | .684 | .0346 |

Both predictions miss the green component and the opening. For the
post-hoc control, verify the source and prediction digests, require all
40 supported cells to have changed and replace only those cells with
withheld B. Keep the other 104 cells from A. Better solutions exist
within that footprint. The control needs the answer, so it demonstrates
attainability on this case only. It cannot supply an inference algorithm
or recover unseen detail. A promising follow-up is a better initial guess
from a latent transformation learned on paired poses. Compare it to A
at equal gradient budgets on new identities. Keep raw fidelity separate
from matching native B, and use the same opening and opacity guardrails.

## Reproduction

Use a new directory for each result. Set CODEC to the native codec
executable and MODEL, WEIGHTS, PARENT and MODELS as in the absolute-pose
study. Omit --adam for Qwen. Use its emitted gated files to seed the
32-call RGB solve and both 16-call restarts described in the bounds study.

```bash
export REPO="$PWD" PYTHONPATH="$PWD/scripts"
crystal build examples/qwen_image21_phase_transfer.cr -o "$WORK/fixture"
cd "$WORK"
./fixture inputs data
./fixture inputs turn --rotation
mkdir -p "data/z/$MODEL" "turn/z/$MODEL"
"$CODEC" encode "$MODEL" "$WEIGHTS" 192 "data/z/$MODEL" data/frames/*.png
"$CODEC" encode "$MODEL" "$WEIGHTS" 192 "turn/z/$MODEL" turn/frames/*.png
python3 "$REPO/scripts/qwen_image21_phase_replay.py" data "$PARENT" "$MODELS" poses "$MODEL" "$WEIGHTS" --adam
python3 "$REPO/scripts/qwen_image21_phase_rotation.py" infer turn prediction "$MODEL" "$WEIGHTS"
./fixture oracle truth
./fixture oracle rotated --rotation
mkdir native target
"$CODEC" encode "$MODEL" "$WEIGHTS" 192 target rotated/oracle/*.png
python3 "$REPO/scripts/qwen_image21_phase_rotation.py" witness turn prediction target/tr_rotation90_b.f32 control
"$CODEC" decode "$MODEL" "$WEIGHTS" 192 native prediction/*.f32 target/*.f32 control/*.f32
for arm in rotation witness; do
  python3 "$REPO/scripts/qwen_image21_phase_rotation.py" score turn rotated \
    native/tr_rotation90_b.png "native/tr_rotation90_${arm}.png" > "$arm.json"
done
```

For translation scoring, use data/rows.json, truth/masks, truth/oracle
and the native A and B decodes under png/MODEL in a separate scoring
root. Decode the candidate latents to a common directory and invoke the
integrity audit with the exact arm list. Run
`PYTHONPATH=scripts python3 -m pytest -q spec/qwen_image21_phase*_spec.py`
from the repository. Regenerate the fixtures and compare the PNGs, masks
and pose metadata bytewise. The two tested Adam replays (+3 X and a
negative diagonal) reproduced the frozen latents. Re-run after changes to
the generator, codec, support, thresholds, weights or optimization budget.
