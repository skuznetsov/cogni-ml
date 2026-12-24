# Can the upper VAE tokens identify the loose bodice?

This offline experiment follows the [occluded garment transfer test](scene_print_transfer.md).
That experiment detected a *missing lower skirt* against a matching empty
background. Here the question is which of three **upper** pieces is free,
including the possibility that every top is attached. No reference background,
prompt, denoising, attention trace or model update is required. The three
candidate coordinates are supplied. This does not test automatic localization.

## Design

The [renderer](../scripts/scene_bodice_fixtures.py) makes 512 × 512 procedural
scenes. Training uses halter and puff cuts on wood and knit. Testing uses
wrap and boat cuts on brick and ornamental tile. The waist profiles in
the readout windows change with the cuts. All use the same printed fabric.
The opaque panel spans rows 192–319. The provided top centers are 16 px
aligned. Within each cut and background we keep the same centers, texture,
panel and pixels above row 160.

For each of the eight cut and texture combinations, cross all three loose
tops with all three missing skirt positions. Randomize the remaining
bijection and presentation order. Add three complete permutations, balanced
by column. The lower region for a fixed set of skirt slots is byte-identical
for all choices of top. The empty column alone therefore gives 1/3 accuracy
when forced to choose a loose top.

* **Visible** ends the loose piece 10–20 px above the panel across all cuts.
* **Hidden** continues all three tops into the panel. Attached pieces start
  curving toward their lower anchors at row 160. A loose piece hangs straight.
  A connected piece can be almost straight as well.
* **Late** moves the onset of every curve to row 192. For each empty slot
  the three possible loose tops give byte-identical observations. The same
  is true of the three complete permutations within a layout. Even the
  full image cannot resolve those labels.
* **Sway** adds the same smooth sideways displacement to all three waists
  in the hidden scene. It reaches 8 px at row 191, rightward on wrap/tile
  and boat/brick and leftward on the other two combinations. We added this
  test after seeing high forced accuracy on the initial Qwen observations.
  The fit and decision rule stayed fixed. Only the upper view was encoded.

The first two conditions share identical complete controls and a common
fit. Late and sway appear only in the test split. There are 192 main
observations plus 48 late and 48 sway cases. After deduplication, the
two native encoders each process 334 + 20 + 48 images, including the views
described below. Repetitions across seeds and conditions are paired.
There are only four held-out layouts and 36 underlying partial assignments.

## Readout

The [probe](../scripts/scene_bodice_probe.py) evaluates 24 packed tokens
per supplied center, spanning 96 × 64 px at rows 128–191. The packed fields
have 32 × 32 sites with 64 channels for Qwen Image 2.1 and 128 for Ideogram
4.6 Dev. **Upper** replaces the entire lower half before VAE encoding by a
reflection of the observed first 256 rows. It contains no skirt information.
**Full** applies the same calibrated probe to the same token coordinates in
the original scene. **Far** trains a separate control at rows 64–127 of the
upper view. Pixels there are invariant within each layout. VAE receptive
fields can extend beyond these windows. Upper removes the skirts but does
not isolate the top from the other two tops.

At each site normalize each token across channels. Concatenate two vectors
of equal norm, the flattened tokens and their flattened 24 × 24 cosine
similarity matrix. Renormalize and use the quadratic kernel
`(1 + dot)^2 / 4` with the previous balanced ridge solver and a free intercept.
Labels are +1 for a loose candidate and −1 for a connected one. All three
candidates share this classifier. It receives no cut, background, slot ID,
edge condition or answer. Fit on the 84 training observations after removing
duplicate complete controls. Both gap conditions use the same weights.

For each noise seed, fit using the other two seeds on training layouts.
As before, mix the frozen encoding with one common standard normal field
per seed at `0.65 z + 0.35 noise`. The three seeds vary the latent input
after deterministic VAE encoding. A separate clean fit uses clean inputs
throughout. Within training, obtain out-of-fold scores using only the
opposite cut and background and, for noisy inputs, a different seed.
Pick a gap threshold maximizing the mean of exact partial detection and
correct rejection on complete controls. Use midpoints between observed
gaps and prefer the larger threshold in a tie. Report both the best
candidate when one answer is required and the detector's actual decision,
which returns "all attached" if the best two scores are too close.
A small gap can also mean ambiguity. It does not certify a connection.

## Results on held-out cuts and textures

Each cell below is the number of correct choices on 36 partial scenes
per seed. **Forced** picks the highest score, assuming one top is known
to be free. **Detected** permits the all-attached answer. The denominator
is 108 when pooling the three noisy inputs. The same 12 complete scenes
per seed calibrate neither metric. They measure false positives separately.

| VAE | Upper view | 9017 forced / detected | 35161 | 52489 | Forced | Detected |
|---|---|---:|---:|---:|---:|---:|
| Qwen | Visible | 36 / 36 | 36 / 36 | 36 / 35 | 108 | 107 |
| Qwen | Hidden | 36 / 33 | 36 / 29 | 33 / 32 | 105 | 94 |
| Qwen | Sway | 8 / 4 | 7 / 2 | 11 / 5 | 26 | 11 |
| Qwen | Late | 12 / 3 | 12 / 0 | 12 / 3 | 36 | 6 |
| Ideogram | Visible | 36 / 33 | 36 / 36 | 36 / 34 | 108 | 103 |
| Ideogram | Hidden | 36 / 25 | 36 / 31 | 36 / 28 | 108 | 84 |
| Ideogram | Sway | 6 / 0 | 3 / 0 | 6 / 0 | 15 | 0 |
| Ideogram | Late | 12 / 0 | 12 / 0 | 12 / 0 | 36 | 0 |

On the main complete controls Qwen called a loose top **14/36** times
and Ideogram **1/36**. Count these controls only once. On the original
hidden partial scenes all errors after applying the threshold were missed
detections. Qwen rejected 14 and Ideogram rejected 24. On clean upper
inputs both ranked the loose top first on 36/36 hidden and 36/36 visible
cases. With rejection, hidden detection reached 31/36 and 22/36 respectively.
Both detected all 36 visible gaps. False positives were 3/12 and 0/12.

### Which information reached the local window?

| VAE | Condition | Upper forced / detected | Full forced / detected | Far forced / detected |
|---|---|---:|---:|---:|
| Qwen | Visible | 108 / 107 | 108 / 107 | 65 / 59 |
| Qwen | Hidden | 105 / 94 | 105 / 94 | 41 / 32 |
| Ideogram | Visible | 108 / 103 | 108 / 103 | 41 / 29 |
| Ideogram | Hidden | 108 / 84 | 108 / 83 | 38 / 26 |

The forced accuracy near the panel survives removal of the lower half.
Even with identical pixels higher on the top, the encoders respond to
the gap. For each matched partial pair compute
`||z_visible − z_hidden||₂ / ||z_hidden||₂` on clean upper-view patches.
All 36 loose and all 72 connected patches changed in both windows in
each VAE. The table reports medians. These changes measure context in
the encoder. No counterfactual image enters the classifier at inference.

| VAE | Loose, edge | Loose, far | Connected, edge | Connected, far |
|---|---:|---:|---:|---:|
| Qwen | 28.50% | 5.83% | 1.97% | 1.70% |
| Ideogram | 62.48% | 1.41% | 1.47% | 1.36% |

### Failure on a common bend

The 8 px displacement changed the forced choice in 80/108 paired
observations for Qwen and 93/108 for Ideogram. Without added noise the
forced counts also dropped, to 4/36 and 6/36. Both new cuts and both
textures show this failure.

| Sway, upper view | Wrap /54 | Boat /54 | Brick /54 | Tile /54 |
|---|---:|---:|---:|---:|
| Qwen forced correct | 16 | 10 | 11 | 15 |
| Ideogram forced correct | 13 | 2 | 6 | 9 |

After thresholding, Qwen missed 57 loose pieces and selected a wrong one
40 times. Ideogram missed 104 and selected a wrong one four times. With
all three attached the false positives were 17/36 and 0/36. The gallery
opens on a joint failure selected for illustration. On `boat-tile-11`
at seed 9017 both detectors correctly chose the middle piece in the
visible and hidden conditions. With sway both chose the left piece.
Ownership and the missing skirt position stayed fixed.

The late condition bounds what can be recovered. Each group of three
identical images has three different correct labels. Forced choice gives
exactly 12/36 for every seed and the clean input, even in full view.
The apparently correct late detections come from guessing within a group.

### Interpretation and verification

The local tokens support ranking on these layouts without a blank frame.
The common bend breaks that ranking despite unchanged connections. This
implicates a visible shape cue in the trained readout. It leaves open
whether a different readout could extract more from the same VAE.
Treat the result as an offline experiment. It does not establish garment
ownership on photographs or justify automatic attachment in Studio.

Next, test curvature relative to the common drape on unseen layouts,
including independent bends of each top and camera roll. Require the
probe to distinguish insufficient evidence from an all-attached scene.
Keep the byte-identical late groups as an ambiguity control.

A repeated render reproduced the PNG hashes. Recomputing decisions from
candidate scores, train-only thresholds and labels matched all 4,224
recorded decisions across the two encoders, clean and noisy runs, and
available views. Rebuilding the report and gallery reproduced both files
byte for byte. The six test groups below cover the fixtures, candidate
windows, fit boundaries, controls, gallery and related Scene Lab probes.

## Reproduction

Use an absolute path to an empty output directory `V`. Set `py` to Python
with NumPy, Pillow and OpenCV. Set `QWEN_IMAGE21_MODEL_DIR` to the Qwen
components directory and `IDEO` to the Ideogram 4.6 Dev tree with its VAE.
The run used the native Metal bridge on an M2 Max. No transformer weights
or previous output directories are inputs to this test.

~~~bash
set -eu
export QWEN_IMAGE21_MODEL_DIR IDEO
export PYTHONPATH="$PWD/scripts" PYTHONDONTWRITEBYTECODE=1
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export COGNI_IMAGE_VAE_CONV_CONTIGUOUS=1 COGNI_IMAGE_VAE_IMPLICIT_MMA=1
export COGNI_IMAGE_VAE_IMPLICIT_MMA_WIDE=1
export SDKROOT="$(xcrun --show-sdk-path)"
flags="-fuse-ld=/usr/bin/ld $PWD/build/bridge.o -framework Metal -framework Foundation -lc++"
"$py" scripts/scene_bodice_fixtures.py "$V"
"$py" scripts/scene_bodice_fixtures.py "$V/late" --late
"$py" scripts/scene_bodice_fixtures.py "$V/sway" --sway
for k in qwen ideo; do
  model=qwen_image21
  if [ "$k" = ideo ]; then model=ideogram46; fi
  crystal build --release -Dscene_pivot_trace "scripts/${model}_scene_response.cr" --link-flags="$flags" -o "$V/$k-probe"
  ln -s "../$k-probe" "$V/late/$k-probe"
  ln -s "../$k-probe" "$V/sway/$k-probe"
done
for dir in "$V" "$V/late" "$V/sway"; do
  for k in qwen ideo; do
    "$py" scripts/scene_bodice_probe.py encode "$dir" --kind "$k"
  done
done
"$py" scripts/scene_bodice_probe.py report "$V"
"$py" scripts/scene_bodice_gallery.py "$V"
for group in scene_bodice scene_print scene_dot scene_pivot scene_region scene_fabric; do
  "$py" -m unittest discover -s spec -p "${group}*_spec.py"
done
~~~

`results.json` stores per-candidate scores, thresholds, decisions and counts.
Open `index.html` beside the three frame directories. Rescoring uses the
designs, input PNGs, packed float fields and hashes. Repeat encoding after
changing the scene construction, VAE weights, Metal kernels or packing.
Changing the split, noise, readout or threshold invalidates the scores.
