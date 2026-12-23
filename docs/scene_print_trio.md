# Scene Lab 64 · Three bodices, moved anchors and a missing skirt

This is an offline test of the [two-dress readouts](scene_print_probe.md#does-a-query-identify-the-owner).
It leaves the Studio editor and model weights unchanged. The main question is
whether the same frozen scores still identify **which** top owns each skirt
when the number of available partners changes.

## Controls and interpretation

[Fixtures](../scripts/scene_print_trio.py) use two 512 × 512 analytical
silhouettes from the preceding study. Each scene repeats one fabric, print
and cut three times. A uses sleeveless tops at x = 96, 240, 400 and y = 144,
with candidate skirts at x = 112, 272, 416 and y = 352. B uses long sleeves
at x = 112, 272, 416 and y = 160, with skirts at x = 80, 224, 400 and y = 384.
The middle skirt is absent in the partial A scenes and the right skirt in B.
We retained both sleeves on a loose bodice. The attachment region changes
while the upper and lower image bands remain byte-identical inside each
layout and occupancy group.

Each layout has all six assignments of two skirts and a null to the three
tops. Each top goes unmatched twice. Three fully paired controls per layout
balance each column per top. Each of the six full permutations occurs once
across the layouts. We reused these 18 images at seeds 9017, 35161 and
52489. The 36 partial and 18 full trials per model share geometry, with
only 12 and 6 distinct scenes. A fixed per-layout choice on the partial
set gives 6/36 exact assignments and 12/36 correct lone tops. The full
controls do not exhaust every permutation within each layout.

### Two kinds of evidence

* The **frozen Q/K** test is deliberately favorable to assignment. It
  supplies the occupied skirt slots, averages the exterior 704 of 1,024
  packed tokens within each matched group, then equalizes corresponding
  rows in the four-token occupied skirt windows after adding common noise.
  One native neutral forward per scene and seed at noise fraction 0.35 saves
  52 spatial rows of post-RoPE Q/K at every block. Qwen Image 2.1 has 32
  blocks × 32 heads and Ideogram 4.6 Dev has 34 × 18. The primary readouts
  are the prior eight selected sites for Qwen and mean bodice minus wall for
  Ideogram. Selection hashes and indices are recorded before tracing.
* The **single-image VAE** test reads each original packed encoding separately.
  It gets three top points and three possible bottom points, with no mask,
  labels, slot count, prompt, group matching, model attention or RGB readout.
  The extractor sees neither the source silhouette nor the routing formula.
  A separate control gives it the exact matched noisy input used by the
  denoiser, which has already used occupancy information.

[Scoring](../scripts/scene_print_trio_score.py) averages the log-sum-exp
of scaled Q·K over four hem keys for each of four query rows. Subtracting
a row mean cancels the unknown softmax normalizer. Maximize the sum over
one-to-one assignments using all supplied columns. With two columns,
the left and right choices are the extrema of the right-minus-left scores.
The median is **forced** to be unmatched. This cannot establish detection
of absence. The matched-mean diagnostic subtracts the average matrix over
the same layout, occupied slots and seed, including the current image.
It needs other scenes. We also run the same subtraction for wall queries.

For the single-image test, project the VAE field onto the direction from
the border mean to the three clicked patches and clip to [0,1]. Qwen uses
a 32 × 32 grid of 64 channels. Ideogram unpacks to 64 × 64 × 32. Sample
41 points along each of nine smooth paths per possible pair. Take the best
geometric mean with a floor of 0.03, cap by endpoint support and subtract
0.5. Maximize total evidence over all 34 partial one-to-one matchings,
including the empty one. A null contributes zero. Break numerical ties in
favor of fewer connections. This is an explicit spatial prior. It knows
that the cloth connects two rows of anchors in roughly vertical order.

A second exploratory tracker optimizes over horizontal velocity at each
8 px step with penalties for speed and changes of slope. It can switch
branches where two strips touch. The [bend stress test](../scripts/scene_print_trio_bends.py)
shifts whole scanlines by up to 40 px between y = 208 and 336, in opposite
directions for A and B, leaving endpoints fixed. We encoded all 18 bent
variants again. Only the VAE readouts were run on the extra variants.

## Results

The frozen readouts found the right lone bodice exactly as often as a
fixed geometric choice. **The visible fabric paths were much more useful
on these shapes.** The same difference persists when the VAE path scorer
takes the exact noisy input of the DiT.

| Readout | Model | Partial exact /36 | Lone top /36 | Full exact /18 | Correct connected pairs /126 |
| --- | --- | ---: | ---: | ---: | ---: |
| Frozen Q/K, occupied slots given | Qwen | 7 | 12 | 8 | 54 |
| Frozen Q/K, occupied slots given | Ideogram | 6 | 12 | 3 | 43 |
| All heads or wall alone, occupied slots given | Each | 6 | 12 | 3 | 42 |
| Frozen Q/K minus group mean | Qwen | 16 | 16 | 11 | 84 |
| Frozen Q/K minus group mean | Ideogram | 1 | 8 | 1 | 22 |
| Wall alone minus group mean | Qwen | 12 | 18 | 8 | 69 |
| Wall alone minus group mean | Ideogram | 23 | 23 | 15 | 102 |
| Paths on matched DiT input | Qwen | 33 | 33 | 16 | 119 |
| Paths on matched DiT input | Ideogram | 36 | 36 | 18 | 126 |
| Paths on independent noisy VAE input | Qwen | 33 | 33 | 17 | 121 |
| Paths on independent noisy VAE input | Ideogram | 36 | 36 | 18 | 126 |

Partial exact requires both pairs and the null. Lone top requires the
exact set of unpaired tops. Neither independent path readout reported
a false missing skirt on any original full control. Over all 162 top
decisions per model Qwen had 33 true nulls, three false nulls and three
missed nulls. Ideogram had 36 true nulls without errors.

| Model and readout | 9017 | 35161 | 52489 |
| --- | ---: | ---: | ---: |
| Qwen frozen | 3, 4, 3 | 2, 4, 3 | 2, 4, 2 |
| Ideogram frozen | 2, 4, 1 | 2, 4, 1 | 2, 4, 1 |
| Qwen noisy VAE paths | 11, 11, 6 | 11, 11, 5 | 11, 11, 6 |
| Ideogram noisy VAE paths | 12, 12, 6 | 12, 12, 6 | 12, 12, 6 |

Triples count exact partial scenes out of 12, lone tops out of 12,
and exact full controls out of 6. All six first-sample replays were
byte-identical to their measured traced counterparts. All 108 native
traces passed extraction checks.

An important counterexample to a specialized ownership interpretation
is the Ideogram wall query. Removing its group mean alone gave **23/36**
partial matches, versus **1/36** when centering the original bodice-minus-wall
score. Queries over an empty wall can access scene information after token
mixing. This diagnostic also consumes other matched images, so it cannot
serve as a single-image detector. No causal head intervention was tested.

For the original raw VAE field with no added noise, Qwen recovered 11/12
partial scenes and 6/6 complete scenes. Ideogram recovered 12/12 and 6/6.
Only one observation per scene counts here. For noisy Qwen, all three
partial failures were B03. The narrow diagonal from the right bodice
passes close to the middle sleeve. The algorithm gave the left skirt to
the loose middle bodice. On seed 35161 it also swapped two full B06 links.

| Extra 40 px bend, noisy paths | Partial exact | Correct lone top | Full exact | False absence on a full scene |
| --- | ---: | ---: | ---: | ---: |
| Qwen | 30/36 | 30/36 | 18/18 | 0/18 |
| Ideogram | 36/36 | 36/36 | 16/18 | 2/18 |

Qwen missed B03 and B05 at all seeds. Ideogram rejected the connected
right-hand strip on B08 at 9017 and 52489. Its score relative to the
null was −0.0099, +0.0073 and −0.0344 in seed order. The strip bows out
and returns while the path templates are monotone. On clean bent inputs
Qwen recovered 10/12 and 6/6, Ideogram 12/12 and 5/6.

The slope tracker failed as a replacement. On the bent variants it
solved 17/36 and 12/36 partial scenes for Qwen and Ideogram. Endpoint
capping and freedom to switch paths left multiple maximizing assignments
in 43/54 bent Ideogram trials and 45/54 original ones. The fixed path
bank had zero ties across all 216 noisy single-image trials. The flexible
tracker's tie-broken labels have limited meaning.

Raw trace, sample, measured output and source hashes were checked.
The first measured sample of each batch was repeated without tracing.
Qwen uses a separate unscored cold warm-up. Its cold output differed
from the measured one at all three seeds, with maximum absolute difference
0.000724, consistent with the earlier [cold-prefix observation](scene_frozen_response.md#verification-and-limits).
The replay comparison is restricted to measured outputs.

### Limits

These tests identify visible connections under a strong geometric prior.
They do not cover finding the anchors, different materials, hidden seams,
unseen photographs or pixel masks. The two layouts co-vary in sleeve style,
depth order and absent skirt position. A good path score does not imply
semantic ownership. The decisive next control is a pair of images with
identical endpoints and similar path support but different ownership at
an occlusion, including an unobservable case where abstention is correct.

## Reproduce

Use the [preceding run's environment](scene_print_probe.md#reproduce),
including the neutral BASE, py, SDKROOT, flags, model paths and Metal
options. D is that run's output, including its fixed head selection.
O must be a fresh absolute directory. Allow 8 GiB of scratch space.

~~~bash
set -eu
export PYTHONPATH="$PWD/scripts" PYTHONDONTWRITEBYTECODE=1
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
mkdir "$O"
"$py" scripts/scene_print_trio.py fixtures "$O" --prior "$D"
"$py" scripts/scene_print_trio_bends.py fixtures "$O"
for k in qwen ideo; do
  model=qwen_image21
  if [ "$k" = ideo ]; then model=ideogram46; fi
  crystal build --release -Dscene_pivot_trace "scripts/${model}_scene_response.cr" --link-flags="$flags" -o "$O/$k-probe"
  "$py" scripts/scene_print_trio.py encode "$O" --kind "$k"
  "$py" scripts/scene_print_trio_bends.py encode "$O" --kind "$k"
  for seed in 9017 35161 52489; do
    "$py" scripts/scene_print_trio.py trace "$O" --kind "$k" --seed "$seed" --base "$BASE"
    "$py" scripts/scene_print_trio_score.py extract "$O" --kind "$k" --seed "$seed"
  done
done
"$py" scripts/scene_print_trio_score.py report "$O"
"$py" scripts/scene_print_trio_bends.py report "$O"
for folder in "$O" "$O/bends"; do
  "$py" scripts/scene_print_trio_gallery.py "$folder"
done
"$py" -m unittest discover -s spec -p 'scene_print_trio*_spec.py'
~~~

The two offline galleries use results.json and PNGs. Rescoring requires
the original packed encodings, design, hashes and compact scores. To change
taps or verify raw native traces again, regenerate them in a fresh directory.
Recheck on any changes to weights, conditioning, noise, head selection,
packing, preprocessing, fixtures or kernels.
