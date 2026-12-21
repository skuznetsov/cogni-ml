# Can a single HyNomas image reveal the pivot?

The editor starts from one still and a grab location. This experiment
follows the [motion ranking test](scene_frozen_ranking.md). It reads
frozen HyNomas activations on MPS. No training, image generation or
change to Studio.

## What counts as evidence

Give two candidate pins to the scorer. Keep the camera, noise, bar, click,
pin positions and colors unchanged within each pair. Swap which post is
interrupted. The continuous post determines the rotation center in the
fixture. The click is halfway along the bar. A method must choose **both**
versions correctly. A fixed preference gets half the images and zero pairs.
Ties earn no credit. The initial screen required at least six out of eight
pairs separately for breaks near the pin and near the rail. This tests
selection given candidate coordinates. Free discovery of joints is harder.

[Inputs](../scripts/hy_pivot_inputs.py) separate a content-addressed
first PNG and grab from paths to evaluation frames, candidates and answers.
The [DCAE](../scripts/hy_pivot_encode.py) fills **one** temporal slot
with four identical copies. Each 256 square image produces 8 by 8 cells.
[The probe](../scripts/hy_pivot_probe.py) uses the distilled HyNomas
weights, BF16 encoder, FP32 image blocks, t=0 and one zero text hidden
token at input. The text state then evolves. The readouts average all 54
blocks. This is a clean-state probe with no previous or generated frames.
No noise schedule or conditioned rollout was tested.

* Attention averages the 16 heads after QK normalization, rotary positions
  and softmax including text, then averages the two image directions.
* FFN compares the gated MLP increments after spatial centering and
  normalization. Neither a weight nor a cosine measures mechanical force.
* For a response map, add and subtract 0.15 times each spatial derivative
  only at the grabbed latent. These four extra inputs are computed from
  the same image. Measure the norm of opposite differences across channels
  and axes separately for the attention and FFN updates and the block
  output. Exclude the injected cell and normalize by the remote mean.
* The direct query favors the pin less associated with the grab or less
  affected by this perturbation. The [path query](../scripts/hy_pivot_score.py)
  additionally needs the foot of each post. It favors stronger mean
  association over four consecutive edges between five equally spaced
  points. The scores negate this association so smaller always wins.
  The color control counts samples differing from the known foot color
  by over 20 RGB units along the centerline. It knows the fixture geometry.
* We also checked **direction** after seeing the initial choices. If
  score(A) minus score(B) increases when support changes from A to B,
  the margin responded in the correct direction. This statistic needs
  both pictures. The editor has only one. A separate single-image
  variant normalizes each interpolated feature vector to unit length
  before measuring path continuity. This reduces dependence on where a
  sample lands between grid cells. We froze both follow-ups before
  encoding the second set of 16 pairs, drawn from the same renderer.

## Results on the synthetic bars

Each cell counts pairs out of eight with **both** choices correct. Near
and remote refer to break position along the post. Seeds 91375–91390
formed the initial visible panel. Seeds 183421–183436 formed the repeat.

| Rule | Near | Remote | New near | New remote |
|---|---:|---:|---:|---:|
| Grab attention | 0 | 0 | 0 | 0 |
| Grab FFN cosine | 0 | 0 | 0 | 0 |
| Attention, FFN or full state response, each | 0 | 0 | 0 | 0 |
| Post path, attention | 0 | 1 | 1 | 0 |
| Post path, FFN | 3 | 4 | 4 | 2 |
| Post path, unit FFN | 4 | 6 | 5 | 4 |
| Post path, unit DCAE | 3 | 6 | 3 | 5 |
| Post path, unit RGB patch means | 6 | 5 | 6 | 7 |
| Known centerline color check | 8 | 8 | 8 | 8 |

The FFN path margin moved in the correct direction for **32/32** pairs,
with or without normalization. For example, for near-00 the raw margin
increased from +0.0850 to +0.1753. Both choices still favored B. With
normalization, the same margins became −0.0304 and +0.0622. Across the
two panels normalization changed 13/32 correct switches to 19/32.
Even unit RGB path features reached 24/32. A positive margin response
shows sensitivity to the visible cue. It does not distinguish a mechanical
constraint from a simple appearance change. No HyNomas selector cleared
the screen on the replication.

## Ninja and carton

- [Masked photographic cutouts](../scripts/hy_pivot_photo.py) from two
  poses of each object had synthetic brackets and explicitly assigned
  rotations. The raw FFN path margin followed the swap four times out of
  four, yet got zero complete pairs. Unit FFN got 0/2 ninja and 1/2 carton.
  Direct attention and direct FFN got zero complete pairs. The known
  centerline color check got 4/4.
- Four more bar pairs with identical visible pins and four unmarked
  cutout pairs have byte-identical inputs with opposite hidden attachments.
  They shared request keys, always produced identical scores within a
  pair and gave zero correct switches. A plausible motion can still be
  generated. A deterministic still-only score cannot recover both answers.
- In two [original video excerpts](../scripts/hy_pivot_real.py) from
  IMG_6321 and IMG_6322 the model saw only the initial crop. The two
  candidate points cover print and a hand. The grab is their midpoint.
  Both direct methods chose the point with less apparent motion in both
  excerpts. So did RGB and DCAE. Subsequent frames were used to label
  and inspect the examples. They do not establish a physical attachment.
- A separate [object membership probe](../scripts/hy_pivot_table.py)
  reused the previous single-still 512 square DCAE source arrays for
  eight tabletop clicks. No trajectory arrays were used. Compare a visible
  token on the clicked object to a token on the other object at equal
  rounded distance in token units. Ignore the grab cell and give ties
  half credit. All clicks were on the target. Four separated views had
  no common radius. The visible shutter area was zero. The two VAE
  renderings use the same layouts, so the comparisons below are correlated.
  Both renderings are read by HyNomas.

| Partially overlapping view | Token comparisons | Attention | FFN | DCAE | RGB |
|---|---:|---:|---:|---:|---:|
| Ninja, Qwen | 38 | 65.8% | 73.7% | 68.4% | 68.4% |
| Ninja, Ideogram | 38 | 68.4% | 78.9% | 65.8% | 76.3% |
| Carton, Qwen | 66 | 40.9% | 57.6% | 56.1% | 90.9% |
| Carton, Ideogram | 66 | 37.9% | 54.5% | 63.6% | 93.9% |

## Decision and next discriminator

Keep this offline. A single grab can suggest related tokens. Choosing the
fixed end remains unresolved. Averaging heads and layers could hide a
specialized signal. The fixture is also too easy for a color check. A
useful next test would construct two virtual perturbations from one still,
suppressing each proposed contact in turn. Measure changes downstream
relative to equal perturbations on a decorative part. Test the frozen
rule on unseen textures with a continuous painted stripe crossing a
mechanical gap and an intact joint with a cosmetic stripe. Discard the
mechanical interpretation if choices follow paint. Keep an editable,
reversible proposal when the attachment is visually ambiguous.

Follow-up with [matched virtual contact edits and paint controls](hy_contact_intervention.md).

## Reproduction

Use the pinned local [HyNomas weights and upstream sources](../scripts/hy_nomas_scene_response.py)
and the existing Scene Lab graph-v9, phase-v20 and graph-v29 artifacts.
Provide LAB (scene-response folder), OUT (fresh output path), HY_REAL_6321
and HY_REAL_6322 (original movie paths), and a Python interpreter with
NumPy, PyTorch MPS, OpenCV, safetensors, Pillow and pytest. FFmpeg
reads the two excerpts. The local run used previously decoded copies
of those exact excerpts via the optional --cache folder with shots.json
and one RGB array per clip. The replication needs only the renderer.

~~~sh
set -eu
export PYTHONPATH="$PWD/scripts" HY_PIVOT_LAB="$LAB"
python3 scripts/hy_pivot_inputs.py "$LAB" "$OUT"
python3 scripts/hy_pivot_inputs.py "$LAB" "$OUT/replication" --replication
for dir in "$OUT" "$OUT/replication"; do
    python3 scripts/hy_pivot_encode.py "$dir"
    python3 scripts/hy_pivot_probe.py "$dir"
    python3 scripts/hy_pivot_score.py "$dir"
    python3 scripts/hy_pivot_gallery.py "$dir"
done
python3 scripts/hy_pivot_table.py "$LAB/graph-v29" "$OUT"
python3 -m pytest -q -p no:cacheprovider spec/hy_pivot_*_spec.py
~~~

Expected 58 cases from 50 unique still requests and 32 new cases from
32 new requests. The first encoding and the first batch of maps replayed
byte for byte. The sum of input and both gated updates reproduced block
output exactly at every tested block. The explicit first attention
product agreed with the adapter (maximum error zero). A separate
interpolation check using SciPy on saved matrices reproduced the click
and path scores and pair counts for both panels. The gallery is local
and embeds the supplied imagery. Keep outputs outside Git. Rerun if
weights, token geometry, activation capture, input conditioning, evidence
split or scoring change.
