# Scene Lab 63 · Spatial print and object ownership

Offline research on the [same 512 px dress](scene_dot_probe.md). Model weights,
Studio, and production kernel behavior are unchanged. The optional trace builds
add post-RoPE Q/K capture. None of the displayed print edits uses diffusion or
an RGB paste. The attention experiments below test association separately.
They do not provide the displayed masks.

## Print field

Six calibration renders use the same prior dress silhouette, two phases and
three print states. Two unseen synthetic silhouettes have distinct phases,
continuous cloth coordinates and stronger horizontal compression below the
waist. The denser target halves horizontal pitch, retaining the old sites.
The larger target multiplies cloth-space radius by 1.4. The irregular generated
dress shares its outline with calibration. Only its image, prior SAM estimates
and unedited reconstructions are available. It has no measured fabric surface.

A local ridge readout maps 3 × 3 packed neighborhoods to within-cell print
occupancy. Qwen has 32 × 32 × 64 values and Ideogram unpacks to 64 × 64 × 32.
A separate linear readout maps 144 or 128 after-SiLU decoder channels to a
score per spatial location. Both readouts are calibrated on synthetic ink.
The field comparison restricts both to the supplied garment. On the generated
dress, F1 versus a green > 115 proxy was 0.447 / 0.951 for Qwen and
0.722 / 0.927 for Ideogram (packed / decoder). The proxy can miss shadowed
dots. On the two synthetic sources the respective ranges were 0.896–0.907 /
0.999 and 0.944–0.945 / 1.000.

[Geometry](../scripts/scene_print_field.py) fits local ellipses from moments,
matches mutual neighbors within approximate rows and interpolates position,
width and shear with cubic Hermite tangents. The calibrated pitch is six radii.
Compare this to fixed circular dots at straight midpoints using the same
edges, support and writer. Both the 7 × 7 learned update before the final
convolution and the packed-cell writer receive the same proposed field
derived from decoder features. This isolates the write stage. The packed
write is not an end-to-end compressed-only editor.

Mean F1 on **new** print area, averaging the two held-out silhouettes equally.
Subtract the analytic source ink from both prediction and target. Score
decoded green > 115. The skirt score uses y >= 290 only.

| Writer and geometry | Qwen larger | Ideogram larger | Qwen denser | Ideogram denser | Denser skirt Q / I |
|---|---:|---:|---:|---:|---:|
| Packed, curved | .711 | .798 | .653 | .612 | .632 / .583 |
| Late learned update, straight | — | — | .639 | .639 | .557 / .557 |
| Late learned update, curved | .890 | .889 | .802 | .802 | .798 / .798 |
| Local transfer, two inferred masks | .813 | .812 | .732 | .732 | .725 / .725 |

The curved late update recovers 70.8% / 70.7% of added dense pixels vs 57.2%
for straight midpoints. The F1 ordering survives green thresholds 95 and 135.
These cases support local distortion estimates on this print family. The
method cannot reconstruct an arbitrary hidden UV map. The learned pigment
offset can brighten folds or wash out dots on the generated dress.

[Local transfer](../scripts/scene_print_transport.py) instead estimates pitch
from the observed dots and rejects ambiguous gaps. It warps the object's
own decoder features, using nearby substrate features to choose a donor.
Thinning replaces alternating accepted chain members with neighboring
unprinted features. Missed and merged dots, partial edge dots and uncertain
dark pleats remain. Scores for this exploratory arm include the cost of
automatic selection. The sparser arm has no paired geometric target.

| Original, two inferred masks | Decode | Larger | Denser | Sparser |
|---|---:|---:|---:|---:|
| Qwen bright area (px) | 4731 | 8225 | 6889 | 3058 |
| Ideogram bright area (px) | 4651 | 8190 | 6806 | 2990 |
| Qwen accepted islands | 269 | 276 | 413 | 173 |
| Ideogram accepted islands | 268 | 279 | 424 | 172 |

## Boundary checks

The packed arm fits phase-wise ridge occupancy over all cells. The decoder
and RGB arms use class-balanced sampling and the same random-feature ridge
procedure per pixel on different inputs. Calibration uses labeled synthetic
scenes. Prediction takes no target mask, coordinates or target RGB in either
latent arm. A click at (256, 160) retains the four-connected union of cloth
and ink. Edge F1 allows one pixel in each direction. Bag IoU uses the raw
bag class. Original labels are prior SAM estimates, so these numbers measure
agreement. Synthetic labels give known support.

| Input | Original clicked IoU | Original edge F1 | Original bag IoU | Occluding bag scene clicked IoU | Bag pixels included |
|---|---:|---:|---:|---:|---:|
| RGB | .949 | .629 | .437 | .999 | 0 |
| Qwen packed | .987 | .819 | .788 | .980 | 377 |
| Qwen decoder | .974 | .812 | .849 | .979 | 12 |
| Ideogram packed | .984 | .818 | .866 | .983 | 43 |
| Ideogram decoder | .969 | .769 | .750 | .973 | 18 |

All five clicked masks kept 0/5104 pixels of an isolated identical textile
swatch. Connectivity solves that control. It cannot cross a full occlusion.
RGB wins on the high-contrast synthetic scene. The original was generated
with Qwen, and calibration used its silhouette. No universal ranking follows.

On the original, local transfer using the decoder mask alone changed 39 / 22
RGB pixels beyond the SAM outline when enlarging near the neckline, 3 / 0
when adding dots, and zero when thinning. The consensus arm intersects both
inferred click masks and uses the same four-pixel erosion as the single-mask
arm. This was tried after seeing the neckline error. It produced zero changed
exterior RGBA pixels on all 24 comparisons (two models × four scenes × three
actions), including the bag and the detached swatch. SAM is only an evaluation
reference in this arm. A separate guard arm constrains writes with the earlier
SAM mask. The final 3 × 3 convolution needs at least one pixel of inset.
No exact guarantee extends beyond the supplied or estimated support.

All edit checks compare against the same model's native **unedited decode**.
Encoding and decoding alone changes 112,179 / 145,769 exterior RGB pixels
versus the generated input. Modifying only active packed cells still changed
1,000 / 4,454 bag pixels for enlargement and 994 / 4,418 for densification.
These are exact change counts, not perceptual error magnitudes. Unmodified
feature replay reproduces the native control PNG byte for byte.

## Does a query identify the owner?

[Native trace](../scripts/scene_pivot_tap.cr) captures normalized post-RoPE
image Q and K in an opt-in build. The frozen denoiser runs one forward pass
at noise fraction 0.35 with neutral conditioning. There are 32 blocks × 32
heads in Qwen and 34 × 18 in Ideogram. Indices are zero-based. Only selected
spatial rows are saved. For every batch, the first traced sample and an
untraced replay produced byte-identical clean outputs.

Both candidate windows cover 2 × 2 tokens. Their source crops match. Within
each sample, replace corresponding noisy input tokens by their common mean,
then check equality of the four rows byte for byte. Spatial positions and
surrounding tokens can still distinguish the candidates. For each Q row
take the difference of log-sum-exp of scaled attention logits over right
and left keys. The softmax denominator cancels. Average those log odds over
the four Q rows. Aggregates average the resulting scores across sites.
This measures relative preference only. A low-mass pair can have large odds.
Swapping Q or K below means offline rescoring, without changing the forward pass.

### Skirt versus a detached swatch

[Select](../scripts/scene_print_heads.py) one query per head by maximizing
the worst signed margin on 12 calibration scenes. Candidates are the bodice
(256,160), its upper region (256,112) and each minus the center screen.
Freeze the best head and top eight. The test uses the two unseen synthetic
silhouettes and the generated dress, each displaced in both directions behind
a screen. There are three source scenes, not six independent garments.

| Six decisions | Qwen | Ideogram |
|---|---:|---:|
| All heads, same query as winner | 2 | 2 |
| Selected head | 6 | 6 |
| Selected eight | 6 | 6 |
| Selected head, torso removed | 5 | 6 |
| Selected eight, torso removed | 0 | 6 |

Qwen selected block 3 head 24 at the bodice. Ideogram selected block 8
head 5 higher up. Most single-head successes survive removing the owner.
The larger region or its context can solve this task.

### Two copies and two clicks

[Twins](../scripts/scene_print_twins.py) require opposite decisions in one
frame. One torso at x=256 is equidistant from skirts at 128 and 384. The
other is directly above one skirt. Two silhouettes, both bend directions,
clear and screened give eight scenes. Each hit below requires both clicks.

| Eight scenes | Qwen | Ideogram |
|---|---:|---:|
| Bodice, mean over all blocks and heads | 8 | 8 |
| Previous single head | 0 | 2 |
| Previous eight | 2 | 4 |
| Two hops via four possible waist sites, same single head | 2 | 1 |
| Two hops, previous eight | 1 | 2 |

This restricted two-hop readout is a heuristic. It does not test every
multi-layer path. Re-selecting on two clear sleeveless cases gives block 14
head 23 and block 20 head 11 respectively. Both get 4/4 long-sleeved scenes
right within the same layout family.

For the central click alone, swapping Q from the opposite bend at the same
position drops the all-head result to 2/8 on each model. Swapping K yields
6/8. These counts are complementary by design. Even an empty-wall query
at (256,16) scores 6/8 and 8/8. The other torso's position gives away
the layout.

### Fixed endpoints, switched connections

Keep tops at x=192 and 320, skirts at 128 and 384. Change the paths only in
rows 176 through 335. Each silhouette has one straight pair and two crossing
depth orders. Use the straight encoding outside the strip and the same noise
within a triplet. Check all 704 exterior input tokens against the straight
case byte for byte. Repeat with noise seeds 10617 and 10618 after the first
9617 and 9618. Images, endpoints and selected sites stay fixed.

Independent scoring requires both clicks to prefer their own skirt. Joint
scoring assumes exactly one skirt per top and selects the better of the two
bijections. Its crossed-minus-straight score is the left top's rightward log
odds minus the right top's. This cancels any shared preference for one skirt.
For the wall control, query above each top at y=16 and subtract those log
odds from that top's score before comparing. The two promising readouts
were identified after inspecting the first noise draw.

| Readout | Both correct, initial / repeat | Joint, initial / repeat |
|---|---:|---:|
| Qwen all heads | 4 / 4 | 4 / 4 |
| Qwen first eight | 2 / 3 | 6 / 4 |
| Ideogram all heads | 2 / 2 | 2 / 2 |
| Ideogram all heads minus wall | 0 / 0 | 6 / 6 |

Each denominator is six. Qwen's all-head preference is always crossed and
Ideogram's always straight. The first eight Qwen heads fail both straight
cases on repeat. The Ideogram result requires the one-to-one constraint.
After wall subtraction, independent choices never get both clicks right
in the same scene. Re-selecting a single head on the three sleeveless
routes gave 1/3 on long sleeves for each model on the first noise draw.

For the first eight heads, switching from straight to crossed increased
the joint crossing score for every matched change in both models, even
when the decision did not flip. Both Q-only and K-only swaps raised that
score in all eight contrasts per model. The all-head wall score also
shifted in the expected direction throughout. General scene context is
a remaining confound. For Ideogram after subtracting the wall, mean changes
were +0.0853 / +0.0847 across the two draws. Q-only changes were +0.0957 /
+0.0850, K-only +0.0029 / +0.0078, with a non-additive remainder. These
comparisons reuse the straight case and share geometry. They establish
sensitivity to changed routes, without demonstrating a general part detector.
Next test the frozen readout with translated anchors, independent materials,
a third distractor and a missing partner. Require abstention when no pairing
is supported. Do not infer a production mask from these scores.

## Reproduce

Use the [previous experiment's environment](scene_dot_probe.md#reproduce),
including the release Metal bridge, neutral BASE, py, flags, model paths,
wide tile and single-threaded BLAS. Set PRE to the click run (61), N to
the print controls (62), and D to a new absolute output directory. Allow
about 20 GiB for temporary floats, traces and builds.

~~~bash
set -eu
export PYTHONPATH="$PWD/scripts" PYTHONDONTWRITEBYTECODE=1
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
mkdir -p "$D/links"
"$py" scripts/scene_print_probe.py fixtures "$D" "$N" --clicks "$PRE"
crystal build --release scripts/scene_fabric_decode.cr --link-flags="$flags" -o "$D/decode-probe"
crystal build --release scripts/scene_print_features.cr --link-flags="$flags" -o "$D/features"
for k in qwen ideo; do
  model=qwen_image21
  if [ "$k" = ideo ]; then model=ideogram46; fi
  crystal build --release "scripts/${model}_scene_response.cr" --link-flags="$flags" -o "$D/$k-probe"
  crystal build --release -Dscene_pivot_trace "scripts/${model}_scene_response.cr" --link-flags="$flags" -o "$D/links/$k-probe"
  for stage in encode extract; do
    "$py" scripts/scene_print_probe.py "$stage" "$D" "$N" --kind "$k"
  done
  for stage in emit decode; do
    "$py" scripts/scene_print_edit.py "$stage" "$D" "$k"
  done
done
"$py" scripts/scene_print_challenge.py "$D"
"$py" scripts/scene_print_links.py fixtures "$D"
"$py" scripts/scene_print_links.py fixtures "$D" --twins
"$py" scripts/scene_print_links.py fixtures "$D" --cross
for k in qwen ideo; do
  "$py" scripts/scene_print_boundary.py "$D" "$k"
  "$py" scripts/scene_print_transport.py "$D" "$k"
  "$py" scripts/scene_print_transport.py "$D" "$k" --protect
  "$py" scripts/scene_print_transport.py "$D" "$k" --consensus
  "$py" scripts/scene_print_links.py trace "$D" --kind "$k" --base "$BASE"
  "$py" scripts/scene_print_heads.py "$D" "$k"
  "$py" scripts/scene_print_links.py trace "$D" --kind "$k" --base "$BASE" --twins
  "$py" scripts/scene_print_twins.py "$D" "$k"
  "$py" scripts/scene_print_links.py trace "$D" --kind "$k" --base "$BASE" --cross
  "$py" scripts/scene_print_twins.py "$D" "$k" --cross
  "$py" scripts/scene_print_links.py trace "$D" --kind "$k" --base "$BASE" --cross --repeat
  "$py" scripts/scene_print_twins.py "$D" "$k" --cross --repeat
done
"$py" scripts/scene_print_score.py "$D"
"$py" scripts/scene_print_gallery.py "$D"
"$py" -m unittest discover -s spec -p 'scene_print*_spec.py'
~~~

The gallery uses only PNG and JSON after generation. Trace-level rescoring
requires regenerating temporary files. Recheck after changing layouts,
selection, conditioning, noise, weights, token packing or kernel numerics.
