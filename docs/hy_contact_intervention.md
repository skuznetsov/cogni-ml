# Does weakening a visible contact reveal the pivot?

The editor must propose a joint on the first drag. This offline test
continues the [one-still experiment](hy_pivot_still.md). It does not
change Studio or train any weights.

## Decision and protocol

The remote response to weakening a post did **not** identify the intact
post reliably. The user would have to supply two candidate pins, a grab
and, on visible fixtures, the far ends of both posts. Even given this
advantage the test failed. The result concerns this intervention and
readout. It does not establish whether HyNomas learned physical priors.

Use the [pinned local model](../scripts/hy_nomas_scene_response.py) on
MPS. One 256 by 256 still, repeated four times to fill a single DCAE-V
slot, gives 8 by 8 cells of 32 channels. Feed the FP32 distilled
transformer at t=0 with one initially zero text state. No timeline,
motion labels, prompts or future pixels enter the model. The five inputs
are independent batch items. A [separate manifest](../scripts/hy_contact_probe.py)
binds the image and latent hashes, the grab and contact geometry. It
does not pass the answer to the model.

1. Keep the original. Separately move cells one third and two thirds
   along A or B toward the mean of their horizontal neighbors. At each
   fraction use half the smaller of the two available L2 distances for
   **both** candidates. Where there are no posts, perturb only the pin
   token toward vertical neighbors. Reject edits crossing the grab,
   colliding sites, clipped donors and absent contrast.
2. Repeat the two edits after cyclically shifting delta channels by 13.
   These controls preserve position and input norm. The projection
   need not preserve norm, so its output norm is a separate baseline.
3. At every block measure RMS change across channels in the gated
   attention output and gated MLP output. Divide each by the RMS of the
   corresponding clean update over all cells except both edit sites.
   Average over 54 blocks. At the untouched grab, divide that mean by
   its matched control mean. Larger wins. Also record mean total
   variation of attention probabilities across heads, including the
   text key. [Scorer](../scripts/hy_contact_score.py) uses no layer
   search or threshold fitting.
4. Swap the role of the posts without moving the pins or grab. A pair
   counts only if **both** individual choices are right. Ties fail.
   Before reading results we required 6/8 on each replication panel
   and on the new decoys, plus improvement over the matched control.
   Only the diagnostic margin direction uses both images.

## Primary results

Counts are complete pairs. Each of the first five columns has eight
pairs. The last column has four. Near and far describe the position of
the break relative to the pin. The two repeat columns reuse the second
seed set from the earlier experiment. The decoys are new.

| Choice rule | Near | Far | Near repeat | Far repeat | Decoy | Photo mounts |
|---|---:|---:|---:|---:|---:|---:|
| Grab attention, normalized | 1 | 2 | 4 | 0 | 1 | 2 |
| Grab FFN, normalized | 1 | 2 | 3 | 0 | 1 | 2 |
| Attention probability TV, normalized | 1 | 1 | 2 | 0 | 1 | 0 |
| Grab attention, raw | 1 | 1 | 1 | 1 | 1 | 0 |
| Grab FFN, raw | 1 | 1 | 1 | 0 | 1 | 0 |
| Control alone, attention | 2 | 0 | 1 | 1 | 1 | 0 |
| Control alone, FFN | 3 | 0 | 1 | 1 | 0 | 0 |
| Projected norm | 2 | 0 | 1 | 0 | 1 | 0 |
| Centerline color | 8 | 8 | 8 | 8 | 0 | 4 |
| Minimum visible width | 8 | 8 | 8 | 8 | 8 | 2 |

On ordinary bars the normalized scores got 36/64 and 35/64 individual
views respectively. A fixed side gets 32/64 and zero complete pairs.
Across the 128 ordinary post interventions, the median ratio of
raw grab response to response on the edited cells was 0.176 for
attention and 0.129 for FFN. The two normalized methods chose the
same side on 59/64 views. Agreement does not make them independent.
The geometric controls have privileged endpoints and isolated,
contrasting posts. The [decoys](../scripts/hy_contact_fixtures.py) put a
bright stripe on the intact post and a thin decorative filament across
the other gap. Color continuity gets every decoy wrong. Minimum
occupied width along the middle half gets all eight right. This is a
schematic cue, with no guarantee that a narrow part cannot carry load.

## Did the edit visibly weaken anything?

[Decode](../scripts/hy_contact_decode.py) the clean, A and B variants
on both members of the first near, far, decoy, mounted ninja and mounted
carton pairs. Each decode starts with an empty cache. Take the last
of four output frames of the single slot. Compare each edited result
with the clean reconstruction. Across 20 edits the mean absolute
per-channel change in the middle 30% of the targeted post was 29.798
on a 0–255 scale, versus 0.148 on the opposite post. For each post
compare its centerline with the mean of the two flanks 19 pixels away,
averaging RGB Euclidean distance over the middle half. Contrast fell
in 10/10 intact and 10/10 interrupted posts. The sample checks
attenuation only. Some connections remain visible, the edited cell can
contain other features, and the matched controls were not decoded.

## Transfer and identifiability

- The photo cutouts have artificial brackets. Both normalized readouts
  selected the right pin on both variants for 1/2 ninja and 1/2 carton
  poses. The wrong carton pose was wrong in **both** directions.
- Four bar pairs and four unmarked photo pairs deliberately share the
  exact same first input with opposite hidden assignments. All scores
  were identical within each pair. None can resolve that ambiguity.
- On the [original clips](../scripts/hy_pivot_real.py) A is carton print
  and B is the outstretched hand. Only the first crop is input, with
  the midpoint as grab. Later observations define which point moved
  less in the image plane. Both normalized methods chose the hand on
  IMG_6321 and carton on IMG_6322, opposite the less-moving point in
  both cases. Two cases cannot validate a reversed rule. There is no
  annotated mechanical pivot or visible test bracket in these crops.

## Exploratory path test

A second pass measured coherence along each post, including edited
cells. Use the mean of four consecutive similarities between five
bilinearly sampled positions. For FFN, average the spatially centered
cosine matrices of the gated increments across all 54 blocks and
renormalize the sampled features. Use reciprocal attention and centered
DCAE cosine as comparators. Higher original coherence chose 19/32
ordinary pairs for FFN. The larger loss of FFN coherence after weakening
chose only 3/32. Relative to the matched control it chose 4/32.

On the initial eight decoys the larger FFN coherence loss selected the
decorative side in 15/16 images. **Retention** is the opposite sign,
edited minus clean coherence. Selecting higher retention yielded 7/8
complete decoy pairs, 11/32 ordinary pairs and 1/4 photo mounts.
This sign was picked after seeing the decoys. We locked it for an
additional test with seeds 780421–780428. Each mechanism has two
support assignments, each with and without the stripe. The foreground
occupancy masks agree pixel for pixel within all 16 paint comparisons.
Both colors use the same polygon rasterization. A first fixture draft
changed some boundary pixels and was discarded before scoring.

| Fresh matched set | Painted pairs | Plain pairs | Choices changed by paint, out of 16 |
|---|---:|---:|---:|
| Grab attention | 0/8 | 0/8 | 3 |
| Grab FFN | 0/8 | 0/8 | 3 |
| Clean FFN path | 1/8 | 0/8 | 2 |
| FFN retention | 6/8 | 2/8 | 5 |
| DCAE retention | 1/8 | 0/8 | 4 |
| Minimum width | 8/8 | 8/8 | 0 |

FFN retention got 13/16 painted views and 8/16 plain views. On
paint-04-0 and paint-04-1, both correct choices reversed on removing
the stripe. The 6/8 gate on **both** sets failed. This is a color
sensitivity of the whole procedure. Input pixels changed only in the
stripe, but the new encoding can also change the matched edit dose
(median absolute change about 3% across paint comparisons). The test
does not localize a paint detector to the FFN.

Keep automatic pivot selection off. The next discriminating experiment
would apply the same small virtual drag to the clean and weakened latent
and compare the difference in the **drag response**. Fix the dose across
colors, keep the same symmetric controls and include a new panel where
post width is misleading. Success would require choosing both versions
despite changed paint and beating the unedited FFN path and width
controls. Identical evidence with different hidden constraints still
requires a reversible choice in the editor.

## Reproduction and checks

Use the previous panel and its replication with their saved encodings,
plus the local upstream source, distilled weights and DCAE-V decoder
specified in the probe and decoder scripts. Set BASE to that previous
panel, OUT to a new directory, and LAB to the scene-response folder.
Use the same dependencies as the [original test](hy_pivot_still.md).

~~~sh
set -eu
export PYTHONPATH="$PWD/scripts" HY_PIVOT_LAB="$LAB"
python3 scripts/hy_contact_fixtures.py "$OUT"
python3 scripts/hy_pivot_encode.py "$OUT/decoys"
python3 scripts/hy_contact_probe.py "$OUT" --prepare "$BASE"
python3 scripts/hy_contact_probe.py "$OUT"
python3 scripts/hy_contact_score.py "$OUT"
python3 scripts/hy_contact_decode.py "$OUT/decode" --prepare
python3 scripts/hy_contact_decode.py "$OUT/decode" --analyze
T="$OUT/transfer"
python3 scripts/hy_contact_fixtures.py "$T" --transfer
python3 scripts/hy_pivot_encode.py "$T/decoys"
python3 scripts/hy_contact_probe.py "$T" --prepare-transfer
python3 scripts/hy_contact_probe.py "$T"
python3 scripts/hy_contact_score.py "$T"
python3 scripts/hy_contact_gallery.py "$OUT"
python3 -m pytest -q -p no:cacheprovider spec/hy_contact*_spec.py spec/hy_pivot*_spec.py
~~~

Expect 106 cases with 98 unique requests, then 32 new cases.
The inference checks require exactly zero residual error and zero
response to a null edit. The first request replays bitwise and swapping
sites swaps the corresponding maps at every block. Use fixed Metal batch
shapes. An uneven final batch in the initial smoke check
differed by up to 2.36e-7. After padding the checks passed. The first
explicit attention product agreed with SDPA exactly. Two full passes
over all 98 initial inputs reproduced all remote fields, grid indices
and projected norms byte for byte. A separate calculation cross-multiplied
the primary ratios from block sums, and a SciPy interpolation check
reproduced the FFN retention scores from the affinity matrices.

The [local gallery](../scripts/hy_contact_gallery.py) embeds the stills,
selected decoder checks and raw response maps. Compare paired assignments
with the paired-case button. The paint toggle holds the assigned pin
fixed. Keep generated outputs outside Git. Rerun after changes to the
weights, latent scale, spatial sampling, conditioning, interventions,
readout or fixtures.
