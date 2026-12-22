# Does a measured VAE displacement reveal a support-dependent rotation?

The [first single-frame probe](scene_frozen_response.md) failed when
only the pin and its support moved. The [candidate ranking test](scene_frozen_ranking.md)
instead scored reconstruction error at a supplied endpoint. Here the
denoiser sees only a localized gesture on the initial latent. The scorer
compares its remote response with two **measured directions** in the same
model's VAE. There is no sequence, adaptation, physics prompt or training.

## Intervention and prediction

Use the same 512 px render pairs 016–023, neutral text, native Qwen Image
2.1 Q4 and Ideogram 4.6 Dev NF4, seed 31415 and sigma 0.35. At fixed grab
position −138 the near pin (−64) lies between grab and center, so center
motion should oppose the gesture. With the far pin (+64), the center
should follow it. The two images in each pair differ outside both the
grip and measurement disks. The encoders can still see the support.

- **Grid grip** reuses the original local spatial derivative and both
  stored native predictions. First change only the readout.
- **VAE grip** rerenders the bar translated along the gesture by +4 and
  −4 px with the support stationary. Average the signed encoding
  difference over the two views. Apply the original 20–40 px radial
  window, then normalize to the arithmetic mean of the two original
  grip L2 norms. Both views get the same vector, including its scale.
  This changes the direction and removes view-specific grip hints.
  The 4 px offset defines a direction, not the displacement realized
  by the norm-matched perturbation.
- For each sign, the denoiser input is
  `x± = (1 − σ)(z ± d) + σ ε`. Inputs coincide at the measured center.
  Each native prediction is `clean = x − σ v`. Keep the previous velocity
  convention `R = clean− − clean+ = σ(v+ − v−)` there. Changing this sign
  exchanges correct and reversed pairs.

Use the original center mask within radius 24 px and the bar half-width
(5–8 Qwen cells, 22–27 Ideogram cells). For each candidate pin m compute
a **shared** template for the two views s of that pair. E is the native
encoder, and the rotation distances are signed arc lengths at the grip.

```
T16(m) = mean_s [E(rotation(s,m,+16)) − E(still(s))]
T4(m)  = mean_s [E(rotation(s,m,+4))  − E(rotation(s,m,−4))]
gap(s) = cosine(R(s), T(near)) − cosine(R(s), T(far))
```

Flatten only the center cells before normalizing. A success requires
`gap(near) > 0 > gap(far)`. Ties fail. A mere decrease in gap is recorded
separately. The primary archived comparison uses T16. The primary fresh
comparison uses T4. Both template banks are privileged diagnostics
constructed from synthetic alternatives. The signed translation is the
only new input to the denoiser. No rotation candidate is supplied to it.

## Results

| Grip | Readout | Qwen pairs | Near picks | Ordered | Ideogram pairs | Near picks | Ordered |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Grid | Gradient | 0/8 | 16/16 | 5/8 | 0/8 | 0/16 | 0/8 |
| Grid | T16 | 0/8 | 16/16 | 5/8 | 0/8 | 0/16 | 2/8 |
| Grid | T4 | 0/8 | 16/16 | 6/8 | 0/8 | 0/16 | 0/8 |
| VAE | Gradient | 0/8 | 16/16 | 3/8 | 0/8 | 0/16 | 0/8 |
| VAE | T16 | 0/8 | 16/16 | 4/8 | 0/8 | 0/16 | 2/8 |
| VAE | T4 | 0/8 | 16/16 | 6/8 | 0/8 | 0/16 | 0/8 |
| Known rotation | T16 | 8/8 | 8/16 | 8/8 | 8/8 | 8/16 | 8/8 |
| Known rotation | T4 | 8/8 | 8/16 | 8/8 | 8/8 | 8/16 | 8/8 |

Ordered counts cases with a larger near score in the near view than
in the far view, even when the two scores have the same sign. For the
gradient diagnostic, the near score is the negative of the original
parallel cosine. Each denoiser row scored 8/16 individual decisions,
zero ties and zero reversed pairs. Reversing the sign globally therefore
cannot repair the paired result.

The new input did change the response. Mean cosine between the old and
new grip vectors was 0.614 for Qwen and 0.653 for Ideogram. The corresponding
mean cosines at the remote center were 0.464 and 0.910. In the primary
fresh comparison the near score fell on moving the pin away in 6/8 Qwen
pairs, without crossing zero. It **rose** in all eight Ideogram pairs,
always remaining negative. For example, on 016 Qwen went from +0.817 to
+0.547 and Ideogram from −1.271 to −1.016. These are differences of two
cosines, not displacement estimates. The ordering is sensitive to
the readout and can reflect the appearance of the pin or encoder context.

The positive controls replace R by the correct single-view rotation
difference. Each such difference contributes to the shared bank.
These are checks that the alternatives can be separated in this metric,
not independent examples of mechanical inference. The 16 stills per
model re-encoded byte for byte. For both models the original positive
control and replay of the new first positive branch matched their
respective first measurements exactly. The original center scores were
reproduced to absolute tolerance 1e-12. A separate check reconstructed
the signed inputs, the mask and all 32 fresh T4 margins from native files.

## Decision

The reversal still failed after changing both the grip and the readout.
Keep this single-step test out of the Scene Lab pivot selector. It says
nothing definitive about a multi-step edit or intermediate attention
and FFN features. There are eight reused synthetic pairs and one noise
draw per model. The sign of the model bias applies only to this velocity
convention. No Studio defaults changed.

Next separate appearance sensitivity from joint sensitivity. Compare
a visible attached support with a visually matched disconnected stand
and a fixed real pin. Trace whether changing the pin reverses the
center preference in any intermediate block and intervene there. Use
new orientations and noise before interpreting a selected block. The
[HyNomas early-step ablation](hy_box_i2v_gain.md) remains open separately.

## Reproduction

Run in the native image worktree with the same models, Metal flags
and two compiled Crystal probes as [the original run](scene_frozen_response.md#reproduce).
Set BASE to its pivot directory (including neutral conditioning,
per-view NPZ and pivot.json for both models). Set RANK to the main
[ranking archive](scene_frozen_ranking.md#reproduction), with all frames,
native endpoint fields and encoding manifests. Use a fresh OUT and
export IDEO and NF4 as the native VAE and packed transformer directories.

```sh
set -eu
export PYTHONPATH="$PWD/scripts" PYTHONDONTWRITEBYTECODE=1
export IDEO NF4 QWEN_IMAGE21_MODEL_DIR QWEN_IMAGE21_GGUF
for pat in '*scene_response*_spec.py' '*scene_rank*_spec.py' 'scene_pivot_intervention_spec.py'; do
  "$py" -m unittest discover -s spec -p "$pat"
done
"$py" scripts/scene_pivot_intervention.py "$BASE" "$RANK" "$OUT" qwen --runner "$QWEN_PROBE"
"$py" scripts/scene_pivot_intervention.py "$BASE" "$RANK" "$OUT" ideo --runner "$IDEO_PROBE"
```

Omit `--runner` to rescore retained fields and clean outputs. The
[runner](../scripts/scene_pivot_intervention.py) checks the stills,
archived grip and original center scores, verifies the endpoint manifest
and synthetic renders, and requires a byte-identical archived control
and a final replay of the first new positive input. The JSON records
both margins for each pair. Regenerate after changes to the fixtures,
latent packing, encoders, quantization, conditioning, noise, kernels,
window, mask or readout. Keep generated data outside Git.
