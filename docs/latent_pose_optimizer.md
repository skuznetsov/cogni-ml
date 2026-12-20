# Qwen pose transfer with two different optimization variables

On 2026-12-19 we tested whether a benefit from solving **one pose's
latent** transfers to training **shared Student weights**. Our earlier
[Adam run](latent_phase_hybrid.md) passed engraving on 0/30 axial moves
at 32 gradient evaluations and 2/30 at 48. [L-BFGS](latent_phase_bounds.md)
passed 17/30 and 21/30 respectively on that pendant. The current experiment
uses different objects and motions. It changes no Studio defaults.

## Matched weight optimization

We reused the [direct pose experiment](latent_pose_student.md) at 4c1c04ab,
including its 192 × 192 flat backgrounds, known pivots, 64 training designs,
eight validation designs and two held-out schedules. Each schedule has
four motions for each of six new designs and two contrast-reversed twins.
The 64 observations share designs. They are neither independent samples
nor evidence of fidelity on photographs.

[Training](../scripts/qwen_image21_pose_optimize.py) used the same architecture,
normalization, ordered batch of 1,280 pairs and original latent MSE plus
0.75 times the weighted RGB head loss. Both methods accumulated gradients
in groups of 32 and used 40 full objective and gradient evaluations,
counting the initial L-BFGS call and rejected trials. Every fourth call
we scored the current accepted weights on 32 fixed validation pairs.
The lowest validation loss after an update determined the candidate.
We kept the starting point separately.

* Warm start used the epoch 39 weights (SHA-256 prefix 9726d9b9ec3e),
  before decoder fine-tuning. Both first gradients hashed to bcbcb932d01b
  and the initial train and validation losses were .06497142 and .11147071.
* Fresh weights used seed 193. The starting vector and first gradient
  matched across arms (eff2d0b8f0bf and a02f20c48291). Validation began at
  1.54815590. This tests early training only. The original fit used 3,200
  minibatch updates.
* AdamW reset its moments, clipped the gradient norm at 1, used decay
  .002 and cosine learning rates from .0001 to .00001, or .002 to .0001
  for the fresh start. L-BFGS used ten history pairs, normalized initial
  length .1, Armijo coefficient .0001 and step halving.

| Start and method | Updates | Selected call | Validation loss | Fit seconds |
| --- | ---: | ---: | ---: | ---: |
| Warm AdamW | 40 | 28 | .11168828 | 18.21 |
| Warm L-BFGS | 34 | 20 | .11148711 | 18.23 |
| Fresh AdamW | 40 | 40 | .50702983 | 19.77 |
| Fresh L-BFGS | 37 | 40 | .50246501 | 20.33 |
| Warm AdamW on 32 paired targets | 40 | 4 | .11411206 | .58 |
| Warm AdamW on 32 Teacher targets | 40 | 32 | .11176544 | .58 |

Neither warm full-batch fit improved on the starting validation loss.
For distillation we chose training IDs 0–31, one direct destination each
(index modulo four). We replaced only the latent target. The auxiliary
RGB labels, inputs, AdamW settings and validation stayed fixed. This
tests one small distillation budget, with no sweep of optimizer settings.

## Native Metal readout on M2 Max

Use the [same scoring rules](latent_pose_student.md#primary-results-on-m2-max).
Centers require three correct positions within 3 px and no extras.
Strict detail also checks each mark's IoU and the object and mark errors.
Engraving requires signed gain in [.5, 1.5] versus raw B and strip MAE
at most .08 versus independently encoded and decoded B. Object and strip
MAE below use decoded B on a unit scale. The legacy combined gold-color
gate rejected every decoded B, so it cannot establish success here.

| Predictor | Centers / 64 | Strict / 64 | Engraving / 64 | Object MAE | Strip MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Independently decoded B | 64 | 64 | 64 | 0 | 0 |
| Warm start | 1 | 0 | 0 | .05914 | .17733 |
| Warm AdamW | 1 | 0 | 0 | .05925 | .17628 |
| Warm L-BFGS | 1 | 0 | 0 | .05921 | .17726 |
| 32 paired targets | 1 | 0 | 0 | .06075 | .18191 |
| 32 Teacher targets | 2 | 0 | 0 | .05700 | .18053 |
| Prior decoder-tuned Student | 0 | 0 | 0 | .06279 | .13907 |
| Fresh AdamW | 0 | 0 | 0 | .12900 | .17375 |
| Fresh L-BFGS | 0 | 0 | 0 | .12837 | .16914 |

The four new warm candidates took .641–.643 ms per latent prediction
at the median, pooled over 11 timed repeats per pose per arm. Native
full decode plus file I/O took 548–557 ms at the median. These are
separate stages. The predictor's latency does not describe a visible frame.

## What the per-pose Teacher can recover

The [Teacher](../scripts/qwen_image21_pose_teacher.py) starts from the
epoch 39 prediction and optimizes an 8 × 8 × 64 latent patch with 32
L-BFGS evaluations through the frozen MLX decoder. Its objective compares
aligned RGB and signed differences to decoded A with source contrast
weights. It has no destination image, destination latent or detail masks.
The native decoder provides the final independent readout.

| Cases | Teacher strict | Teacher engraving | Distilled strict | Distilled engraving | Teacher median seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32 training labels | 32/32 | 25/32 | 0/32 | 0/32 | 7.04 |
| 8 held-out poses | 8/8 | 7/8 | 0/8 | 0/8 | 8.52 |

The second row is a subset of the primary schedule. For IDs 72–79 we
used destination indices 0, 2, 1, 3, 1, 3, 0, 2 and never trained on
those solves. The median excludes final native PNG output. Object MAE
went from .05905 to .00904 and strip MAE from .17766 to .06181 on these
eight. Only four Teacher results kept every alpha value at least 240/255.
Opening IoU averaged .295 versus .814 for decoded B. Background drift
outside the halo averaged .44 byte levels versus .046 for decoded B.
The 80 inactive tokens stayed byte-exact, which cannot guarantee unchanged
pixels through a global decoder. No arm qualifies for product editing.

## Counterexample to a latent alignment diagnostic

On 16 matched twin comparisons the warm starting Student changed its
normalized patch by .407 times the norm of the independently encoded
target change. Mean cosine was .033 and decoded signed response relative
to raw contrast was .0073. The Teacher also showed near-zero projection
on the two held-out twin comparisons, despite much stronger decoded response.

For a post-hoc diagnostic only, take the normalized Teacher patch difference
d and the independently encoded B difference q. Let p = q (d · q)/(q · q).
Keep the Teacher midpoint and each input's own inactive tokens, and replace
the active difference using [twin_intervention](../scripts/qwen_image21_pose_compare.py).
The diagnostic needs privileged B. It is never an inference input.

| Native signed contrast response vs raw | 72/78 at d0 | 73/79 at d2 | Individual engravings passing / 4 |
| --- | ---: | ---: | ---: |
| Teacher, d | .54318 | .56440 | 3 |
| Remove parallel part, d − p | .54478 | .56598 | 3 |
| Keep only p | −.00488 | .00382 | 0 |
| Identical active patches | −.00026 | −.00009 | 0 |

The original signed projection coefficients were −.01222 and +.01540.
After removal both magnitudes were below 5e−8. These two examples refute
the inference that low projection alone diagnoses missing engraving.
The parallel components were tiny. This experiment does not compare
equal-length directions or identify a universal engraving subspace.

Next test whether a loss on **decoded differences between paired variants**
preserves the signed detail in one pass. First demonstrate that a small
training subset can be fit. Then withhold entire patterns, locations and
designs. Reject a gain that degrades opacity, the opening or the background.
Repeat the controls when changing the codec, preprocessing, solver or score.

## Replay and audit

Use the [v13 reproduction environment](latent_pose_student.md#reproduction).
Set R to its absolute artifact root, V to a fresh absolute output directory,
CODEC to the native executable and QWEN to the frozen VAE weights.
Run from the repo root with PYTHONPATH pointing to scripts.

```bash
set -euo pipefail
export PYTHONPATH="$PWD/scripts"
python3 -m pytest -q -p no:cacheprovider spec/qwen_image21_{phase,pose}*_spec.py
base="$R/qwen/model"
fit=scripts/qwen_image21_pose_optimize.py
audit=scripts/qwen_image21_pose_compare.py
python3 scripts/qwen_image21_pose_teacher.py "$R/train" "$base" "$QWEN" "$V/teachers" --budget 32 --count 32
for method in adamw lbfgs; do
  python3 "$fit" "$R/train" "$base" "$V/$method" "$method" --calls 40
  python3 "$fit" "$R/train" "$base" "$V/cold/$method" "$method" --calls 40 --fresh-seed 193
done
python3 "$fit" "$R/train" "$base" "$V/control" adamw --subset 32
python3 "$fit" "$R/train" "$base" "$V/distill" adamw --subset 32 --teacher "$V/teachers"
for series in primary stress; do
  prior="$R/$series"
  if [[ "$series" == primary && ! -d "$prior/test" ]]; then prior="$R"; fi
  run="$V/$series"
  python3 "$audit" predict "$prior/test" "$run" --repeat 11 \
    --arm "start=$base" --arm "previous=$R/qwen/tuned" \
    --arm "adamw=$V/adamw" --arm "lbfgs=$V/lbfgs" \
    --arm "control=$V/control" --arm "distill=$V/distill"
  mkdir "$run/png"
  ln -s "$prior/qwen/png/"*_{a,b}.png "$run/png/"
  "$CODEC" decode qwen "$QWEN" 192 "$run/png" "$run/z/"*.f32
  python3 "$audit" score "$prior/test" "$run" "$prior/truth"
  python3 "$audit" twins "$prior/test" "$run" "$prior/qwen/target"
done
```

For the fresh runs repeat the prediction and scoring loop under V/cold
with just its two fitted models. For held-out solves call the Teacher's
`solve` directly on the specified source rows. Keep its training CLI
restricted to the training split. The held-out targets for both schedules
already existed in v13. The prediction path uses only source latents,
poses and checkpoints. Replay checks the model, schedule, source and result
hashes before scoring, and verifies zero-motion identity and inactive cells.

Local evidence under scene-response/phase-v14 includes plan.md, per-arm
fit.json, primary and stress manifests, summary.json and latent_twins.json,
cold/, trainprobe/, hold/, intervention/, verify.log and comparison.html.
The archived start and tuned PNGs were reused only after matching all 128
latents bytewise. A repeat reproduced two Teacher solves, all 128 primary
candidate latents including retrained distillation, eight native PNGs and
all 12 post-hoc intervention latents bytewise.
