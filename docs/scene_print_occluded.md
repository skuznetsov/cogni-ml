# Can the denoiser recover a hidden connection?

This offline experiment reuses the [three-bodice fixtures](scene_print_trio.md).
The anchors are supplied. The number of connected skirts and the identity
of a loose top are withheld. A single frozen neutral forward is probed per
distinct input and seed. This tests decodability at one noise level. It does
not test generation, implicit 3D mechanics or the accuracy of a mask editor.

## What the models could see

* The opaque panel covers rows [192, 320) of each 512 × 512 scene before
  VAE encoding. The upper and lower 16-pixel ends of the curved connections
  remain visible. There are 12 scenes with a loose top and six with three
  connected skirts, across two cuts. Seeds 9017, 35161 and 52489 vary noise
  on those same scenes. The 36 and 18 outcomes are repeated measurements.
* A wider panel covers [176, 336). Widening the first panel directly produces
  the second image byte for byte in RGB. Hash grouping yields four distinct
  wide-panel images. Within a cut, the six partial assignments have identical
  observations, as do the three complete assignments. We evaluate one forward
  per unique image and expand its prediction to all matching references.
  Even a fixed guess with the correct slots cannot exceed 6/36 partial exact,
  12/36 lone top or 6/18 complete exact. The wider cover removes the cues
  needed to resolve those labels. Forced guesses need not reach the ceilings.
* The [fixture and trace driver](../scripts/scene_print_occluded.py) encodes
  only observed images and one panel over an empty background. It replaces
  all 256 central packed tokens with the blank control at the same positions,
  mixes in common noise at fraction 0.35 and checks byte equality over the
  hidden region. Wider controls also share those 256 central tokens. The
  projection at each hidden probe site is checked against the blank before
  block 0. The visible edge tokens are allowed to differ. Encoding a clear
  image followed by masking would have leaked the hidden route.
* The positive control estimates the center of red cloth in each of the
  16 visible rows immediately below the panel. It inverts the renderer's
  known cubic easing law, allowing a constant lateral offset. It solves
  12/12 partial and 6/6 complete scenes. This establishes identifiability on
  this generator only. The model probes never receive the curve or colors.
  The separate VAE path baseline gives equal, perfect support inside the
  hidden interval for every path and measures the remaining path support.

## Readouts

The [analysis](../scripts/scene_print_occluded_score.py) uses four-token
windows centered under the panel at y = 208 and 304. The wall control uses
y = 16 and 496. Visible edges use y = 176 and 336. Each x is fixed at one
of three given upper or lower anchors. Wall and edge controls use the same
probe capacity and training splits as the hidden readouts.

Each block yields the attention output projection, the residual after
attention, the FFN output projection and the post-FFN residual in that order.
The primary probes use the first and third taps, before residual addition.
They cover all 32 Qwen Image 2.1 blocks or all 34 Ideogram 4.6 Dev blocks.
We average the four tokens per site and subtract the corresponding vector
from the matched empty scene. The edge VAE baseline directly averages the
noisy inputs there. A site's similarity is the mean cosine over layers.
The joint probe averages the attention and FFN similarities. FFN has already
received the attention update. Readability in FFN does not establish an
independent long-range computation.

A single shared binary classifier scores all nine ordered candidate edges.
Its input kernel is (1 + d)² / 4, where d is the mean of the two corresponding
endpoint similarities between candidate edges. Balanced ridge regression
uses targets ±1, a free intercept and regularization 0.1. Each fold trains
on **the other cut and the other two seeds**, nine labeled scenes repeated
twice. For the primary readout the wider covers are test-only. No coordinates, candidate IDs, labels or
occupied slot list are appended to the features. The probe optimizes over
34 one-to-one partial assignments, allowing zero to three pairs with null
score zero. A tie favors fewer pairs. This is supervised readout of frozen
models. It is not a zero-shot model answer.

## Results

Partial exact requires all three assignments to be correct. Lone means
the exact set of unmatched tops. Full exact uses the separate three-skirt
controls. False gap counts full scenes with at least one unmatched top.
Swaps are defined below. Both cuts contribute equally.

| Model | Readout | Partial exact /36 | Lone /36 | Full exact /18 | False gap /18 | Direction /18 | Both /18 |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen | Attention under panel | 8 | 11 | 3 | 9 | 18 | 4 |
| Qwen | FFN under panel | 10 | 14 | 3 | 7 | 14 | 5 |
| Qwen | Mean attention/FFN similarity | 11 | 15 | 3 | 9 | 17 | 5 |
| Qwen | Residual after attention | 4 | 7 | 2 | 9 | 17 | 4 |
| Qwen | Attention outside panel | 15 | 17 | 5 | 3 | 18 | 7 |
| Qwen | Attention on wall | 2 | 5 | 1 | 9 | 8 | 0 |
| Qwen | Noisy VAE at edges | 5 | 8 | 2 | 11 | 18 | 5 |
| Ideogram | Attention under panel | 19 | 23 | 6 | 8 | 18 | 13 |
| Ideogram | FFN under panel | 19 | 25 | 2 | 11 | 17 | 7 |
| Ideogram | Mean attention/FFN similarity | 22 | 26 | 4 | 9 | 18 | 10 |
| Ideogram | Residual after attention | 19 | 23 | 1 | 14 | 18 | 11 |
| Ideogram | Attention outside panel | 22 | 23 | 6 | 10 | 18 | 17 |
| Ideogram | Attention on wall | 6 | 9 | 1 | 12 | 17 | 6 |
| Ideogram | Noisy VAE at edges | 5 | 7 | 0 | 17 | 18 | 12 |

Per-seed counts below give partial exact / lone out of 12 partial scenes
for each seed. Only the link probe uses both sets of anchors at inference.
The additional top-only classifier predicts each top's null label with the
same split and regularization, independently of the other decisions. The
final column gives exact lone sets out of 36 for that separate test.

| Model | Readout | 9017 | 35161 | 52489 | Top only |
|---|---|---:|---:|---:|---:|
| Qwen | Attention under panel | 3 / 4 | 3 / 4 | 2 / 3 | 5 |
| Qwen | FFN under panel | 4 / 4 | 3 / 5 | 3 / 5 | 0 |
| Qwen | Mean attention/FFN similarity | 5 / 5 | 4 / 5 | 2 / 5 | 2 |
| Qwen | Attention outside panel | 6 / 6 | 5 / 5 | 4 / 6 | 0 |
| Ideogram | Attention under panel | 7 / 10 | 7 / 7 | 5 / 6 | 2 |
| Ideogram | FFN under panel | 7 / 8 | 8 / 10 | 4 / 7 | 7 |
| Ideogram | Mean attention/FFN similarity | 10 / 10 | 6 / 8 | 6 / 8 | 4 |
| Ideogram | Attention outside panel | 8 / 9 | 7 / 7 | 7 / 7 | 5 |

The deterministic VAE path control scored 2/12 partial exact, 4/12 lone
and 1/6 complete for each model. Under full cover, the primary hidden
attention, FFN and joint probes all scored 0/36 partial exact and 0/36
exact lone sets. Their unmatched sets were wrong even where a guess with
the correct partner count could have succeeded.

All six traced first-scene outputs matched their untapped replays byte for
byte. The 138 traced observations include a blank panel and four wide
controls per model and seed.

## Two different tests of swapping

Within each partial layout, fix the loose top and swap the two remaining
owners. There are six such pairs across both cuts, repeated at three seeds.
For a scene, take the score of its true two links minus the score of the
other arrangement. **Direction** counts positive sums of the two margins.
This cancels a fixed preference for one assignment. **Both** requires each
margin to be positive. These diagnostics supply the two alternatives and
the loose top. Neither counts a free three-way prediction.

Exploratory follow-up after seeing the Qwen swap result. We widened the
panel on the same observed image. We either subtracted the wider-panel
score before assignment or subtracted the corresponding normalized
features and refit the same probe on those differences. The latter uses
the cosine of concatenated per-layer differences, computed from the Gram
matrix. The renderer's truth is never used to choose the wider image.
Both variants need a second forward on a new scene when using the DiT.

| Model | Site | Score subtraction, exact /36 | Feature subtraction, exact /36 | Feature subtraction, both /18 |
|---|---|---:|---:|---:|
| Qwen | Attention under panel | 10 | 6 | 2 |
| Qwen | FFN under panel | 10 | 8 | 4 |
| Qwen | Attention outside panel | 14 | 1 | 16 |
| Qwen | Noisy VAE at edges | 3 | 0 | 13 |
| Ideogram | Attention under panel | 16 | 16 | 14 |
| Ideogram | FFN under panel | 23 | 16 | 14 |
| Ideogram | Attention outside panel | 29 | 13 | 16 |
| Ideogram | Noisy VAE at edges | 9 | 8 | 17 |

### Interpretation and counterexamples

Ideogram's two-pass **edge score difference** is the strongest exploratory
readout on this fixture family. On seeds 9017, 35161 and 52489 respectively,
it got 10, 9 and 10 of the 12 partial scenes right and identified the lone
top 10/12 each time. Eight scenes were exact on all three seeds. The cut
split was 13/18 and 16/18. Of 18 complete trials, none lost a partner and
14 had all correct links. The same Qwen probe got 14/36 partial exact,
19/36 lone and 12/18 complete with no false gaps. It trailed its one-pass
edge baseline by one partial scene.

Under the panel, subtracting FFN scores yielded 23/36 partial exact and
30/36 lone in Ideogram, but only 6/18 complete. The respective Qwen
figures were 10/36, 16/36 and 5/18. One-pass joint scores were exact on
all three seeds in 4/12 partial scenes for Ideogram and 1/12 for Qwen.
The two-pass result warrants replication on a new fixture family. It does
not establish a general object ownership mechanism.

All 18 swap margins moved in the correct aggregate direction even for
the noisy VAE input in each model. In Ideogram 17/18 moved correctly on
the wall. Moreover subtracting edge features in Qwen resolved both forced
alternatives in 16/18 comparisons while solving just 1/36 free assignments.
A response to the remaining cloth cues can coexist with an unreliable
null decision. Counting only the direction of a change would hide this
failure. Test novel curve families, cuts and asymmetric occluders before
using the contrastive edge score for editing.

## Reproduce

Use the [previous environment and native build flags](scene_print_trio.md#reproduce).
O is the previous fixture directory, BASE holds the same neutral conditioning
and R is a fresh absolute output directory. Budget 30 GiB of temporary space.

~~~bash
set -eu
export PYTHONPATH="$PWD/scripts" PYTHONDONTWRITEBYTECODE=1
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
mkdir "$R"
"$py" scripts/scene_print_occluded.py fixtures "$R" --prior "$O"
for k in qwen ideo; do
  model=qwen_image21
  if [ "$k" = ideo ]; then model=ideogram46; fi
  crystal build --release -Dscene_pivot_trace "scripts/${model}_scene_response.cr" --link-flags="$flags" -o "$R/$k-probe"
  "$py" scripts/scene_print_occluded.py encode "$R" --kind "$k"
  for seed in 9017 35161 52489; do
    "$py" scripts/scene_print_occluded.py trace "$R" --kind "$k" --seed "$seed" --base "$BASE"
    "$py" scripts/scene_print_occluded_score.py extract "$R" --kind "$k" --seed "$seed"
  done
done
"$py" scripts/scene_print_occluded_score.py report "$R"
"$py" scripts/scene_print_occluded_gallery.py "$R"
"$py" -m unittest discover -s spec -p 'scene_print_occluded*_spec.py'
~~~

The offline viewer uses results.json and the three image directories.
Rescoring uses the encoded fields, extraction manifests and hashed cosine
matrices. Regenerate raw traces if changing the conditioning, VAE, weights,
noise schedule, tap semantics, probe geometry or pooling. Recheck transfer
on a new cut and different curves before using this for automatic ownership.
No Studio defaults or model weights change.
