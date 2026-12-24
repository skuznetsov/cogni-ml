# Scene Lab · Directional bend under independent drape and camera roll

## Question and scope

The [loose bodice probe](scene_bodice_probe.md) at `62cc26e7` failed when
every top swayed by the same eight pixels. Does the local VAE field
distinguish a bend towards a fastening from unrelated drape? A stronger
test reverses the bend while keeping the waist endpoint fixed.

This is an offline, supervised synthetic experiment. The frozen native
Qwen Image 2.1 and Ideogram 4.6 Dev encoders see a single 512 × 512 image
each. The lower scene is removed before encoding. No reference background,
denoise, text prompt or skirt enters the probe. Three projected waist
anchors are supplied. The measured quantity is horizontal displacement
in garment coordinates at the last visible row, in pixels. No force or
cloth simulation is involved. The experiment assumes level waists in the
scene and tests in-plane camera roll only.

## Matched observations

- Reuse the original assignment permutations. Train on halter and puff
  cuts with wood and knit, hold out wrap and boat with brick and tile.
  Each of four test layouts contains all nine loose-top × missing-slot
  combinations and three complete controls. The remaining skirts are
  shuffled. Interventions share the same assignment within each pair.
- Compare the original hidden attachment, a shared ±8 px bend, independent
  bends per top, camera roll alone and both perturbations together.
  Training uses independent magnitudes 4, 6, 8, 10 px and roll 4° or 6°.
  Test uses 5, 7, 9 px and 7° or 8°. Signs are randomized, with six rolls
  per direction per layout. Independent draws can coincide.
- For the ambiguity control the route only begins behind the panel.
  Every assignment within a layout then has exactly the same image,
  drape, roll and anchors. Forced selection must give one third.
- At row 191 the directed component is `(skirt_x - waist_x) × h(31/160)`
  for attached tops and zero for loose ones, with `h(u) = u²(3 − 2u)`.
  The nuisance bend follows the faster profile `h((y − 160)/31)`.
  Distinct profiles make the separation possible in principle. Equal
  profiles with equal sums would be observationally indistinguishable.
- In an additional 36 matched pairs, reverse the directed displacement
  of one top at a time. Use one complete assignment per held-out layout,
  each of three candidates, and three probes. For ±3 and ±14 px only
  the route changes. For ±8 px the nuisance term changes oppositely so
  both endpoints coincide. These interventions target visible curvature,
  independent of the original hidden endpoint. They do not score ownership.
- The native packed fields are 32 × 32 × 64 for Qwen and 32 × 32 × 128
  for Ideogram. Reuse 178 archived PNGs and fields, encode 340 new main
  images, 72 interventions and three archived sentinels per VAE. Replayed
  packed fields must agree byte for byte. Both input and latent hashes are
  checked. See [fixtures](../scripts/scene_drape_fixtures.py) and
  [scoring](../scripts/scene_drape_probe.py).

## Readout and controls

Use the line through the outer anchors to orient 6 × 4 local windows,
bilinearly sampled at packed token centers. At zero roll the sampler
matches the previous integer windows. Local vectors and their cosine
Gram matrix have equal weight in a normalized quadratic kernel. Only
the observed field and anchor coordinates enter test feature extraction.
A VAE token can still carry context from outside the sampled region.

The archived classifier is refitted on its original 84 training cases.
The augmented classifier and all displacement regressions train on the
same 240 cases covering five perturbations, without the visible-end
examples. All fits use ridge 0.1 and an unpenalized intercept. The two
classifiers retain the original class weighting. Compare
the estimates of total bend, subtracting the mean total across candidates,
subtracting the mean predicted drape, and subtracting the individual
predicted drape. Each ranks by smallest absolute residual. The last
subtraction is algebraically equivalent to fitting signed displacement
directly because the same linear solve is used for both targets. Its
success alone cannot establish two independently encoded physical factors.

For each of 9017, 35161 and 52489 the field is `0.65 z + 0.35 noise`.
The full noise grid is shared across conditions within a seed. Fit on the
other two seeds. Score clean inputs separately with a clean fit. Three
measurements of the same 36 partial and 12 complete assignments are
paired noise repeats, not 108 independent scenes. Threshold calibration
uses out-of-fold training predictions with both cut and texture held out
and a different noise seed for noisy runs. It equally weights exact
selection on partial cases and rejection on complete cases. The primary
gate requires a gap between the two best scores. A secondary exploratory
gate on absolute minimum pull was added after seeing low Qwen coverage.
It uses the same train-only calibration. Rejection means insufficient
evidence and cannot establish that all garments are attached.

## Held-out results

Forced top-1 hits out of 108 partial observations per row. The first
two columns are classifiers. The other four rank absolute displacement.
“Mean bend” removes the mean total bend across the three tops. “Mean
drape” removes the mean of the three estimated nuisance terms. “Local”
removes the estimated nuisance term for each top separately.

| Encoder and intervention | Archived | Augmented | Total | Mean bend | Mean drape | Local |
|---|---:|---:|---:|---:|---:|---:|
| Qwen · original | 105 | 78 | 87 | 52 | 77 | 81 |
| Qwen · shared | 26 | 80 | 51 | 58 | 58 | 67 |
| Qwen · independent | 41 | 59 | 54 | 66 | 61 | 63 |
| Qwen · roll | 62 | 68 | 85 | 59 | 81 | 78 |
| Qwen · independent + roll | 49 | 66 | 62 | 66 | 62 | 70 |
| Ideogram · original | 108 | 98 | 84 | 63 | 80 | 82 |
| Ideogram · shared | 15 | 99 | 50 | 61 | 81 | 83 |
| Ideogram · independent | 21 | 82 | 55 | 65 | 68 | 85 |
| Ideogram · roll | 76 | 73 | 96 | 55 | 83 | 81 |
| Ideogram · independent + roll | 39 | 70 | 57 | 67 | 58 | 62 |
| Both · no visible route, each | 36 | 36 | 36 | 36 | 36 | 36 |

The combined intervention is the primary comparison. For local
subtraction the counts on 9017, 35161 and 52489 were 24, 24, 22
for Qwen and 18, 22, 22 for Ideogram out of 36 each. Clean local
counts were 23/36 for both, versus 26 and 25 for augmentation alone.
The original undisturbed scenes favor the archived classifier.
No single method dominates.

Mean absolute error against known directed displacement decreased
from 7.88 to 6.43 px for Qwen and 7.06 to 4.97 px for Ideogram on the
combined condition. With camera roll alone the same subtraction
increased error from 3.23 to 4.39 and 1.64 to 3.73 px respectively.
On attached candidates under both perturbations, the sign was correct
for 209/213 and 213/213 large displacements (>4 px), but only 61/111
and 73/111 close alignments (≤4 px). A nearly aligned attachment can
look like a free top. This is also why a better mean displacement
estimate need not improve top-1 accuracy.

### When a loose top is not guaranteed

The primary gate accepted the correct top 15 times for Qwen and 26
times for Ideogram under both perturbations. It selected the wrong
one 3 and 1 times and abstained 90 and 81 times out of 108. It also
flagged a loose top on 10/36 and 6/36 complete controls. Qwen's fitted
gap thresholds varied from 3.02 to 18.08 px between folds, Ideogram's
from 9.12 to 9.99 px. These are unstable decisions for an editor.

The secondary magnitude gate gave only 6 and 9 correct selections,
with 2/36 false positives per encoder. Reducing false positives by
rejecting nearly every example does not resolve the ambiguity.

### Stability within the combined condition

Each cell below contains 27 noisy observations. “Wins” and “losses”
compare local subtraction to the matched augmented classifier by
assignment and seed.

| Encoder and method | Wrap/brick | Wrap/tile | Boat/brick | Boat/tile | Correct on all seeds / 36 |
|---|---:|---:|---:|---:|---:|
| Qwen augmented | 15 | 19 | 16 | 16 | 15 |
| Qwen local | 18 | 16 | 17 | 19 | 13 |
| Ideogram augmented | 18 | 22 | 15 | 15 | 18 |
| Ideogram local | 15 | 18 | 10 | 19 | 16 |

Qwen had 23 wins and 19 losses, Ideogram 17 wins and 25 losses.
Removing the one partial scene where all three independent draws
coincided gave 69/105 and 61/105 local hits. The small Qwen advantage
in aggregate does not extend to consistent selection across seeds.

### Direction reversal at a fixed endpoint

Each row has 12 pairs × 3 noise repeats. “Ordered” means the estimated
pull grew on going from negative to positive. “Both signs” additionally
requires the estimates to straddle zero. Gain is the median predicted
difference divided by the prescribed difference. Spill is the mean
absolute change at the other two waist anchors in pixels.

| Encoder | Prescribed change | Ordered | Both signs | Gain | Spill |
|---|---|---:|---:|---:|---:|
| Qwen | −3 to +3 px | 36 | 7 | 0.771 | 0.241 |
| Qwen | −14 to +14 px | 36 | 30 | 0.774 | 0.985 |
| Qwen | −8 to +8 px, endpoint fixed | 14 | 1 | −0.013 | 0.300 |
| Ideogram | −3 to +3 px | 36 | 26 | 1.140 | 0.122 |
| Ideogram | −14 to +14 px | 36 | 36 | 1.083 | 0.155 |
| Ideogram | −8 to +8 px, endpoint fixed | 36 | 17 | 0.566 | 0.050 |

In all 12 fixed-endpoint pairs, only rows 161–190 changed in the
original scene before roll. The clean fixed-endpoint readout ordered
4/12 Qwen and 12/12 Ideogram pairs, with both signs correct in 0/12
and 6/12 respectively. Ideogram contains a useful comparative curvature
cue on these inputs. The offset is unreliable in an isolated image.
Qwen's current readout is strongly tied to endpoint displacement.
This says nothing about whether other VAE features retain the cue.

Keep this experiment offline. The next discriminator is to learn
differences from matched reversals at multiple offsets on training
layouts, then fix a zero using independent zero-pull examples.
Check absolute direction on unseen profile families with matched
endpoints, including physically ambiguous identical profiles. Score
the single-image test without a paired reference or a known loose count.


## Verification

A second render reproduced the designs and all 518 main and 75
control PNG hashes. Both encoders reproduced all three archived
sentinels byte for byte. Archived top choices and decisions matched
on the original and shared-bend inputs for every seed and clean
run, with candidate scores within 1e-9. Recalculating decisions
from saved scores and thresholds agreed on 16,128 records and
reproduced all six condition totals. Rebuilding results and gallery
reproduced both files byte for byte. The seven test groups below
passed 165 tests. The browser check exercised the matched method
comparison, error filter and magnified reversals including clean input.

## Reproduction

Use a complete [previous run](scene_bodice_probe.md#reproduction) in
`V`, a new output directory `W`, and the same Python, native bridge,
VAE weight directories and Metal environment as that run. Retain the
previous run's PNGs, manifests, results and packed fields. No prior
binary is required. Run in the repository root.

~~~bash
set -eu
export QWEN_IMAGE21_MODEL_DIR IDEO
export PYTHONPATH="$PWD/scripts" PYTHONDONTWRITEBYTECODE=1
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export COGNI_IMAGE_VAE_CONV_CONTIGUOUS=1 COGNI_IMAGE_VAE_IMPLICIT_MMA=1
export COGNI_IMAGE_VAE_IMPLICIT_MMA_WIDE=1
export SDKROOT="$(xcrun --show-sdk-path)"
flags="-fuse-ld=/usr/bin/ld $PWD/build/bridge.o -framework Metal -framework Foundation -lc++"
"$py" scripts/scene_drape_fixtures.py "$W" "$V"
for k in qwen ideo; do
  model=qwen_image21
  if [ "$k" = ideo ]; then model=ideogram46; fi
  crystal build --release -Dscene_pivot_trace "scripts/${model}_scene_response.cr" --link-flags="$flags" -o "$W/$k-probe"
  ln -s "../$k-probe" "$W/challenge/$k-probe"
done
for dir in "$W" "$W/challenge"; do
  for k in qwen ideo; do
    "$py" scripts/scene_bodice_probe.py encode "$dir" --kind "$k"
  done
done
"$py" scripts/scene_drape_probe.py "$W" "$V"
"$py" scripts/scene_drape_gallery.py "$W"
for group in scene_drape scene_bodice scene_print scene_dot scene_pivot scene_region scene_fabric; do
  "$py" -m unittest discover -s spec -p "${group}*_spec.py"
done
~~~

Open `index.html` beside the frames. `results.json` includes signed
estimates, calibration cutoffs, ranking scores, gated decisions, paired
direction measurements and aggregate counts. Regenerate both runs if
the renderer, VAE weights, packing or Metal kernels change. Refit and
rescore after changing the readout, noise, folds or operating point.
