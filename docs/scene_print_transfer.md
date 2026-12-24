# Does the two-pass attention result transfer?

This follow-up freezes the [previous edge probe](scene_print_occluded.md)
and changes the part of each connection that is still visible. The question
is whether subtracting a second score helps recover **all** links when the
number of partners is unknown. A second question is whether any improvement
comes from identifying individual pairs or from deciding which anchors to use.

## Matched interventions

The [renderer](../scripts/scene_print_transfer_fixtures.py) keeps two cuts,
the original six anchors per cut and the original routes. Per family, there
are 12 partial scenes (one loose top) and six complete scenes (three pairs).
Each 512 × 512 image is tested with the same three noise seeds, 9017, 35161
and 52489. The base scenes reproduce the old PNGs. Only the following four
variants count toward the transfer total.

* **Curve** adds a smooth oscillation to the old cubic route. Its amplitude
  parameter is +48 or −58 pixels, mirrored between cuts. The change vanishes
  at the endpoints.
* **Asym** extends the two edges of the opaque panel by different amounts
  that vary with x, up to nine pixels. Layout B mirrors the panel.
* **Decoy** adds short tapered strips of the actual dotted fabric at all
  six candidate anchors, including the empty slot, independent of the
  assignment. They end behind the panel. Existing cloth stays visible.
* **Mixed** combines the three changes. Both variants with decoys require
  more than 300 changed pixels in each visible rim relative to the same
  rendering without strips.

The central rows [192, 320) are opaque before encoding. Widening the
observed panel to [176, 336) reproduces the corresponding wide control
exactly in RGB. All 90 observed frames are distinct. The wide controls
collapse to four images across all five families, one for each cut and
occupancy pattern. Those images can carry information about occupied
slots. Within a group they cannot identify which top owns which skirt.

The old geometric control fits the renderer's cubic law to 16 visible
rows and solved all 12 base partial scenes. It solves 2/12 on curves,
0/12 on asymmetric panels, 1/12 on decoys and 0/12 on mixed scenes.
It expects uninterrupted rows, so a missing row can defeat it. This checks
that the old shortcut breaks, without establishing a limit on vision.

## One score and two scores

The [native driver](../scripts/scene_print_transfer.py) uses the same
neutral conditioning, 0.35 noise fraction and matched noise on both views.
All 256 packed tokens under the common central panel are replaced with
the corresponding blank-panel tokens before noise mixing and checked
for byte equality. The clear images are references for inspection only.

For each of six sites just outside the central panel (y = 176 and 336)
we average four tokens and remove the matched empty-scene activation.
The features are pre-residual attention output projections from all 32
Qwen Image 2.1 or 34 Ideogram 4.6 Dev blocks. The [scorer](../scripts/scene_print_transfer_score.py)
reuses the previous cosine kernel, balanced quadratic ridge probe and
null score. Each fold trains exclusively on nine **base** scenes of the
other cut at the other two seeds. No new family enters the fit or sets
a threshold. This is a supervised readout of frozen networks with given
anchors. It does not localize anchors or generate missing fabric.

One pass scores the nine possible links on the observation. Two passes
subtract the scores of the same links on its wider cover before assignment.
The difference is taken **after** the classifier. The wider forward is
reused only for pixel-identical controls within a model and seed. Both
methods choose freely among 34 partial one-to-one matchings, including
the empty matching. A missing link contributes zero.

Three controls separate the choice of active anchors from the pairing decision.

* Supply the correct active rows and columns in a diagnostic. This leaves
  two possible assignments on a partial scene and six on a complete one.
  Only a strict win counts. The main scores receive no such hints.
* Subtract just the wide score's row mean plus column mean minus grand
  mean. For fixed active rows and columns every permutation loses the
  same sum. This additive correction can change the choice of active
  sets but cannot change their internal pairing preference.
* Apply the same readout to the noisy VAE inputs at the six sites.
  Count both rescued and broken predictions on the same frame and seed.

## Results

Each arrow goes from one pass to score subtraction. **Partial exact**
requires both pairs and the loose top to be correct. **Lone** requires
exactly the right unmatched set. **Full exact** requires all three pairs
in the complete controls. Each family has denominators 36, 36 and 18.
The last row per model pools only the four new families (144, 144, 72).

| Model | Family | Partial exact | Lone | Full exact |
|---|---|---:|---:|---:|
| Qwen | Base replay | 15 → 14 | 17 → 19 | 5 → 12 |
| Qwen | Curve | 12 → 14 | 13 → 14 | 8 → 12 |
| Qwen | Asym | 14 → 12 | 17 → 16 | 10 → 9 |
| Qwen | Decoy | 15 → 0 | 17 → 0 | 7 → 9 |
| Qwen | Mixed | 9 → 0 | 11 → 0 | 5 → 6 |
| **Qwen** | **New** | **50 → 26** | **58 → 30** | **30 → 36** |
| Ideogram | Base replay | 22 → 29 | 23 → 30 | 6 → 14 |
| Ideogram | Curve | 11 → 14 | 13 → 15 | 6 → 12 |
| Ideogram | Asym | 12 → 11 | 17 → 17 | 7 → 6 |
| Ideogram | Decoy | 24 → 13 | 24 → 17 | 6 → 11 |
| Ideogram | Mixed | 9 → 0 | 14 → 0 | 7 → 9 |
| **Ideogram** | **New** | **56 → 38** | **68 → 49** | **26 → 38** |

| Model | New scenes | 9017 | 35161 | 52489 | Rescued | Broken |
|---|---|---:|---:|---:|---:|---:|
| Qwen | Partial /48 per seed | 18 → 10 | 17 → 8 | 15 → 8 | 5 | 29 |
| Qwen | Full /24 per seed | 7 → 11 | 12 → 13 | 11 → 12 | 10 | 4 |
| Ideogram | Partial /48 per seed | 21 → 16 | 19 → 12 | 16 → 10 | 8 | 26 |
| Ideogram | Full /24 per seed | 9 → 12 | 10 → 13 | 7 → 13 | 15 | 3 |

The loss on partial scenes holds on each seed and on each cut. For Qwen
the split by cut is 29 → 21 and 21 → 5 out of 72. For Ideogram it is
27 → 25 and 29 → 13. Ideogram's gain on full scenes is concentrated on
cut B (8 → 8 and 18 → 30 out of 36). Seeds repeat the same geometry and
the interventions repeat the same assignments. These are descriptive
counts from two silhouettes, not independent samples of new garments.

### Is the second pass better at deciding ownership?

Both probes start with zero spurious third links on the new partial scenes.
After subtraction Qwen makes 72, all on the two families with false strips.
Ideogram makes 58 (7 asymmetric, 15 decoy and 36 mixed). On complete
scenes, false gaps fall from 5 to 0 for Qwen and from 32 to 1 for Ideogram.
The shift toward predicting more links helps on complete scenes and fails
when a short visible strip does not continue behind the panel.

| Diagnostic on new scenes | Qwen | Ideogram |
|---|---:|---:|
| Exact when given the count only /144 | 50 → 33 | 63 → 53 |
| Exact with both active sets given /144 | 102 → 110 | 122 → 116 |
| Exact with all three pairs required /72 | 34 → 36 | 43 → 39 |
| Partial exact with additive correction alone /144 | 25 | 40 |
| Full exact with additive correction alone /72 | 34 | 42 |
| Noisy VAE edge readout, partial exact /144 | 11 → 8 | 6 → 13 |

On the original Ideogram scenes, subtracting **only additive terms** also
reaches 29/36 partial exact, up from 22. With both active sets supplied
the old probe gets 35/36 with either method. The original gain can be
reproduced without any change to within-set pairing preferences. On new
partial scenes, 28 of 29 lost Qwen successes and 25 of 26 lost Ideogram
successes have the wrong active sets after subtraction. This identifies
a failure of the readout. It cannot establish what either model understands
about hidden geometry.

The count-only diagnostic was added after seeing the first overmatching
failures. It tests all 18 possible two-link assignments without identifying
the missing top or slot. On mixed scenes it gives 9 → 0 for Qwen and
9 → 3 for Ideogram out of 36. Supplying both active sets gives 25 → 25
and 26 → 26. The missing information includes which sites to trust.

### Exploratory control using the observed VAE

After reviewing the errors, we tested a separate lower-anchor detector.
At each supplied skirt anchor (y = 352 or 384), take the Euclidean norm
over four packed VAE tokens minus the same tokens of the empty panel,
before adding noise. Estimate a single threshold halfway between the
occupied and empty medians from the **other cut's original nine scenes**.
No target-layout label or seed enters the detector. Require exactly the
detected columns, then maximize the original uncentered assignment score
without supplying the loose top. This uses the existing VAE encoding and
a matched blank. In the gallery select **Use VAE skirt detection**.

The detected sets match 90/90 frames per model, including the base family.
The controlled flat background, known anchors, fixed empty column per cut
and unchanged lower skirts make this a particularly easy presence test.
The detector has not been tested on unknown backgrounds or unknown anchors.

| With detected skirt slots | Partial exact /144 | Lone /144 | Full exact /72 | Mixed partial /36 |
|---|---:|---:|---:|---:|
| Qwen | 50 → 51 | 58 → 60 | 34 → 36 | 9 → 8 |
| Ideogram | 63 → 64 | 75 → 80 | 43 → 39 | 9 → 12 |

For example, in mixed_a03 at seed 9017, Ideogram's second pass adds a
third link from T1 to the empty S2 while retaining both real links.
Filtering out S2 restores the correct assignment. The one-pass scores
already solved this example. Across the new partial cases, the second
pass adds only one net success per model after the presence check.
Keep this readout offline. Test new silhouettes with
randomized empty sites, backgrounds and independent false strips before
relying on this exploratory detector.

### Checks

* All six base reruns reproduced the archived native input, output and
  trace hashes and extraction manifests. Fresh encodings matched the
  original 23 fields per model. The old scores were checked within
  0.00002 absolute error and the original assignments matched.
* Of 576 traced forwards, 138 repeat the full calibration, 432 measure
  the new cases and six compare reduced taps to the original trace.
  The 24-row extraction gave identical edge features for the replayed
  control. All 12 untapped first-scene replays matched native outputs.
* A separate enumeration checked all 2,700 free predictions, fixed-set
  diagnostics, the four wide groups and gallery totals. Another pass
  recomputed lower-anchor norms from the 180 encoded scene fields and
  checked 1,080 constrained predictions and the corresponding tables.
  The five related test groups passed 135 tests.

## Reproduce

Use the [native environment and build flags](scene_print_probe.md#reproduce).
D holds the original dress sources and masks from that run. R holds the
[archived occlusion experiment](scene_print_occluded.md#reproduce), including
its encodings, hashes, scores and reports. BASE holds the same neutral
conditioning. U is a new absolute output directory. Allow 65 GiB of scratch
space. Run the native jobs sequentially.

~~~bash
set -eu
export PYTHONPATH="$PWD/scripts" PYTHONDONTWRITEBYTECODE=1
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
mkdir "$U"
"$py" scripts/scene_print_transfer_fixtures.py "$U" --prior "$R" --source "$D"
mkdir "$U/calibration"
cp -R "$R"/{design.json,frames,opaque,clear} "$U/calibration/"
for k in qwen ideo; do
  model=qwen_image21
  if [ "$k" = ideo ]; then model=ideogram46; fi
  crystal build --release -Dscene_pivot_trace "scripts/${model}_scene_response.cr" --link-flags="$flags" -o "$U/$k-probe"
  mkdir "$U/calibration/$k"
  cp -R "$R/$k/encode" "$U/calibration/$k/"
  cp "$U/$k-probe" "$U/calibration/$k-probe"
  for seed in 9017 35161 52489; do
    "$py" scripts/scene_print_occluded.py trace "$U/calibration" --kind "$k" --seed "$seed" --base "$BASE"
    "$py" scripts/scene_print_occluded_score.py extract "$U/calibration" --kind "$k" --seed "$seed"
    for file in hashes.json extraction.json; do
      cmp "$U/calibration/$k/$seed/$file" "$R/$k/$seed/$file"
    done
  done
  "$py" scripts/scene_print_transfer.py encode "$U" --kind "$k"
  for seed in 9017 35161 52489; do
    "$py" scripts/scene_print_transfer.py trace "$U" --kind "$k" --seed "$seed" --base "$BASE"
  done
done
"$py" scripts/scene_print_transfer_score.py "$U" --prior "$R"
"$py" scripts/scene_print_transfer_gallery.py "$U"
for group in scene_print scene_dot scene_pivot scene_region scene_fabric; do
  "$py" -m unittest discover -s spec -p "${group}*_spec.py"
done
~~~

The offline gallery reads the measured predictions and local PNGs. Changing
the displayed image never re-runs or changes a prediction. After scoring,
offline rescoring uses the design files, PNGs, packed VAE fields and
their hashes, native hashes, extraction manifests, per-seed Gram matrices with their hash
records and the previous run's design, extraction manifests, scores and
reports. Recreate raw traces in a fresh directory after changes to weights,
conditioning, kernels, VAE packing, noise, geometry, taps or pooling.
No Studio default or model weight is modified.
