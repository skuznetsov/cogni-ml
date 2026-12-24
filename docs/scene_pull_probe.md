# Scene Lab · Recovering a neutral bend from one observation

## Question

The [previous probe](scene_drape_probe.md) found a difference between
ordering two deformations and identifying their absolute signs. Can
supervised differences plus a known zero learn a single-frame reference
that transfers to a new bodice? This is an offline diagnostic of **frozen
native VAE fields**. No production editor, image generator, denoising
network, text conditioning or reference image is involved.

The signed target is the horizontal component of a synthetic attachment
route in garment coordinates at the last visible row (191), measured in
pixels. Its sum with the nuisance bend is the observed displacement there.
The inferred neutral bend estimates the nuisance displacement at that row.
It is a scalar per candidate. It does not reconstruct a stress field,
estimate force, or redraw the fabric.

In particular, zero horizontal displacement cannot prove disconnection.
For a halter with an aligned middle route, changing just that route from
attached to loose leaves the entire upper observation byte-identical. A
[regression test](../spec/scene_pull_probe_spec.py) constructs this case.
None of the held-out wrap/boat attached routes has exactly zero horizontal
displacement. The separate hidden-onset control deliberately makes all
assignments observationally identical within a layout.

## Experiment

- [Fixtures](../scripts/scene_pull_fixtures.py) add 48 training triples
  across halter/puff and wood/knit. Each waist gets its own permutation
  of −a, 0, +a with a drawn from 2, 4, 6, 10, 12 and 16 px. In half
  the triples the other bend is fixed. In half it varies oppositely to
  keep the visible endpoint fixed. All three waists can change. Every
  training render uses three routes with independent displacement overrides.
- Hold out both cuts (wrap and boat), both textures (brick and tile),
  and nonzero test roll magnitudes (7° and 8°). Replay the previous
  288 test observations and 72 signed interventions. Change only the
  nuisance profile from cubic to quintic for 48 more matched assignments.
  For another 12 triples on that profile, intervene on one waist at a
  time (−8, 0, +8 px), keeping the endpoint at +5 or −5 px. These new
  triples differ from the old fixed-edge pairs in both profile and
  endpoint. The 48 matched assignments isolate the profile change.
- Encode 230 PNGs per VAE including two archived sentinels. Require
  matching input and field hashes, byte equality on both replay fields
  and the three prior challenge sentinels, and agreement with earlier
  signed regression components within 1e−8 on all old tests.
- For each held-out seed (9017, 35161, 52489), train and calibrate on
  the other two. Use the archived noise convention, 0.65 z + 0.35 ε
  with a shared noise grid per seed. Fit and test clean fields separately.
  The noisy totals are repeated observations of **36 partial, 12 complete
  assignments and 12 reversals per mode**, not independent scene counts.

## Readout

[Training and scoring](../scripts/scene_pull_probe.py) operate on a single
upper-only packed field plus three supplied projected waist points.
The skirts are removed before encoding. Bilinearly register the 6 × 4
windows to the anchor line and concatenate normalized vectors and their
spatial Gram matrix. Fit a 96-direction PCA basis to changes within the
training triples, separately for each VAE and fold. Use only the stored
training mean and scale at inference. The scalar predictor acts on one
waist at a time. VAE tokens themselves may contain wider image context.

Compare the archived signed regression with a linear ridge control on
the new features (mean square loss, penalty 0.1, free intercept) and
three identical 96 → 96 → 48 → 1 SiLU networks. Train in CPU PyTorch
with identical initialization, AdamW, learning rate 0.003, 160 full
batches, displacement units of 10 px. For one waist let e be the three
prediction errors in its training triple.

- **Direct** minimizes mean squared error.
- **Pair only** minimizes the mean squared deviation of e from its
  within-triple mean. This equals the sum of the three squared pairwise
  difference errors divided by nine. An arbitrary shared bias cancels.
- **Anchored** adds the squared prediction at the observed zero member.
  The labels come from the same triples as direct training. The objective
  changes their weighting and coupling. It supplies no extra observations.
- **Stable** is exploratory, added after seeing the Qwen camera error.
  It adds a variance penalty across five views of each of 24 older
  training assignments with even IDs. The training views use different
  drapes and rolls at identical target displacement. No held-out
  assignment enters this loss.

An independent network predicts total bend under direct supervision.
Subtract the predicted pull to estimate neutral bend. Neither the total
nor labels enter signed inference or ranking. Reload each checkpoint and
compare one frame alone against batched output. Store the fitted projections,
heads and operating points in the run directory.

Forced choice selects the smallest absolute prediction. A second decision
requires it to be below a calibrated threshold, otherwise all three are
treated as attached. All new heads use the same 24 odd-ID calibration
assignments from the prior training split with five views each. This split
was reserved when adding the exploratory control. The previous regression
retains its archived out-of-fold absolute threshold. Its training set and
gate are different, so use direct vs anchored for the objective comparison.


## Measurements on 2026-12-23

On ±8 px reversals with the endpoint fixed at zero, **order** counts
predicted positive-treatment values greater than negative-treatment
values. **Signs** requires the predictions to straddle zero. Both use
36 paired measurements. **Loose** is forced rank on 108 partial cases
with independent drape and roll. **Zero MAE** is absolute predicted
pull on those loose tops. **Neutral MAE** is the error in the estimated
drape across all 432 candidates, including attached ones. The flat
neutral prediction has 6.97 px MAE for both VAEs.

| VAE | Method | Order | Signs | Loose | Zero MAE px | Neutral MAE px |
|---|---|---:|---:|---:|---:|---:|
| Qwen | Previous | 14 | 1 | 70 | 6.30 | 5.06 |
| | Linear | 36 | 12 | 56 | 4.52 | 6.06 |
| | Direct | 33 | 12 | 48 | 11.22 | 9.14 |
| | Pair only | 36 | 6 | 36 | 18.82 | 18.57 |
| | Anchored | 33 | 11 | 48 | 10.86 | 8.99 |
| | Stable | 33 | 9 | 50 | 9.61 | 7.15 |
| Ideogram | Previous | 36 | 17 | 62 | 5.21 | 4.04 |
| | Linear | 36 | 29 | 56 | 4.77 | 5.14 |
| | Direct | 36 | 32 | 73 | 3.42 | 3.90 |
| | Pair only | 36 | 10 | 48 | 6.58 | 6.77 |
| | Anchored | 36 | 32 | 74 | 3.65 | 4.01 |
| | Stable | 36 | 35 | 73 | 3.33 | 3.90 |

The primary anchored model by held-out noise seed. Signs are out of 12
fixed-endpoint pairs per seed and loose is out of 36 assignments.

| Seed | Qwen signs | Ideogram signs | Qwen loose | Ideogram loose |
|---|---:|---:|---:|---:|
| 9017 | 4 | 12 | 16 | 25 |
| 35161 | 2 | 10 | 16 | 26 |
| 52489 | 5 | 10 | 16 | 23 |

The same loose candidate was correctly ranked across all three noise
seeds in 5/36 Qwen and 21/36 Ideogram scenes. With rejection enabled,
Qwen accepted 10 correct and 16 wrong and abstained 82 times on partial
cases. Ideogram accepted 13 correct and 10 wrong and abstained 85 times.
Each falsely marked a loose candidate on 5/36 complete controls. The
absolute gate is unsuitable for automatic use. Where the bend starts
entirely behind the panel, all methods rank exactly 36/108 correctly.

### Failure analysis

- On the combined original condition, anchored predictions recovered
  192/213 Qwen and 213/213 Ideogram signs above 4 px, but only 71/111
  and 56/111 at or below 4 px. Across both ranges, 263 and 269 out
  of 324 trail the previous 270 and 286. The improvement on controlled
  Ideogram reversals does not extend to arbitrary small pulls.
- On the unseen quintic profile, loose rank is 48 and 67 out of 108.
  In the new triples, 21/36 Qwen and 35/36 Ideogram predictions are
  strictly increasing. Only 8 and 22 have both signs correct. Requiring
  the neutral estimate of pull also to be within ±2 px leaves **3 and 9**.
  Stable reaches 2 and 16. For example, the Ideogram anchored model on
  seed 9017, wrap/brick, first waist, reports −10.3, −7.1 and −3.1 px
  for −8, 0 and +8. The order survives a large local offset.
- At fixed true pull, changing drape alone, camera roll alone or the
  profile alone changes anchored estimates by mean absolute 4.62, 11.95,
  1.62 px on Qwen and 2.59, 3.39, 0.67 px on Ideogram. Stable reduces
  camera sensitivity to 8.96 and 2.92 px. Camera changes include image
  resampling and sampling the noise grid at different points. With clean
  inputs, camera sensitivity is still 8.04 and 3.03 px for anchored.
  Clean fixed-edge signs are 3/12 and 12/12, loose ranks 19/36 and 26/36.
- Direct training nearly matches anchored on Ideogram and ties it on
  Qwen loose ranking. The change from the archived regression includes
  new training interventions, a new basis and a different predictor.
  There is no evidence here that the pair objective itself is superior.

Keep this offline. A next falsifier is a train-only model of the neutral
appearance conditioned on the upper, undeformed fabric and camera pose.
Measure whether it removes bias on unseen cuts while preserving the
response to weak signed reversals. Include attached-but-aligned and loose
cases with identical views and allow an explicitly ambiguous result.

## Reproduction

Use the [preceding experiment](scene_drape_probe.md#reproduction) with
its V and W directories, weights, compiled bridge, environment, Python
and link flags. This run used PyTorch 2.6.0 on CPU for the readouts.
Choose an unused directory X adjacent to W. Run in the repository root.

~~~bash
set -eu
"$py" scripts/scene_pull_fixtures.py "$X" "$W"
for k in qwen ideo; do
  model=qwen_image21
  if [ "$k" = ideo ]; then model=ideogram46; fi
  crystal build --release -Dscene_pivot_trace "scripts/${model}_scene_response.cr" --link-flags="$flags" -o "$X/$k-probe"
  "$py" scripts/scene_bodice_probe.py encode "$X" --kind "$k"
done
"$py" scripts/scene_pull_probe.py "$X" "$W" "$V"
"$py" scripts/scene_pull_gallery.py "$X" "$W"
for group in scene_pull scene_drape scene_bodice scene_print scene_dot scene_pivot scene_region scene_fabric; do
  "$py" -m unittest discover -s spec -p "${group}*_spec.py"
done
~~~

Keep the packed fields, input PNGs and manifests alongside the fitted
checkpoints, results.json and index.html. Repeat encoding if the VAE,
rendering, packing or native kernel changes. Refit if the inputs,
projection, split, noise protocol, training objective or calibration changes.
