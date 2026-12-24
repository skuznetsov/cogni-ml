# Scene Lab · Dragging real photographs

The fixed-edge clothing experiment is parked. A single readout should
handle a hand, a heavy object, a release and a mechanical hinge. These
examples test whether it can do so on a photograph. The viewer draws
motion vectors over real images. It does not synthesize a second frame or
change the Studio default.

## Trial design

The [case table](../scripts/scene_photo_cases.py) contains 11 photos from
four sequences. There are seven distinct pairs and eight gestures. The
first photo has two separate grips. An observed pair is one plausible
continuation of a scene. A person can make several independent movements
in that time. The measured displacement of the grip is supplied as if a
user had dragged there. Other observed displacements are withheld until
scoring. No prompt, class, reference image, intermediate frames, target
mask or track locations are passed to the readout. No weights were fitted
to these images.

- [Stone throw](https://commons.wikimedia.org/wiki/File:Stone_throw_1_of_3.png),
  RickyBennison, frames 1–3. Move the free hand, then compare the throwing
  wrist while holding a stone and during release.
- [Stone lifting](https://commons.wikimedia.org/wiki/File:Idoia_Etxeberria_Ikutza_-_herri_kirolak_-_02.jpg),
  Jarek Tuszyński, photos 01–04. Change grip, lift the stone and roll it
  onto the shoulder. Both Commons series are cropped and resized under
  [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
- [Middlebury Optical Flow](https://vision.middlebury.edu/flow/data/),
  high-speed camera sequences MiniCooper and DogDance, frames 07 and 14.
  Push the hatch and guide the hand in contact with the dog. These
  sequences have no supplied ground-truth flow. For the dog the grip is
  the visible hand at the contact, with the forepaw partially occluded.

Within each sequence the crop follows an approximate translation of the
background. All coordinates refer to a 512 px square. Tracks were marked
manually before scoring. Centers, elbows and partly occluded landmarks are
approximate. There are 48 mobile-point comparisons including repeated
tracks and 33 anchor checks. Anchors are expected stationary in the aligned
view. Their score is predicted drift, independent of any residual camera
motion. A source for one case can be a later photo in a different case.
Only the current source tensor and click enter each forecast. The unrelated
control uses every source photo from other sequences with the same click
and drag. Each case averages those substitutions first.

## What survived

Mean Euclidean errors in pixels, equally weighted by gesture, lower is
better. Mobile excludes the grip and all stationary anchors. The last column
is mobile error when the source is replaced as described above.

| Readout | Mobile | Anchor drift | Grip error | Other photos |
|---|---:|---:|---:|---:|
| Frozen Vision drag | 71.48 | 4.82 | 79.30 | 68.70 |
| Vision pinned | 59.86 | 8.57 | 0 | 60.39 |
| Vision linear | 70.50 | 5.92 | 71.72 | 68.39 |
| Qwen Image 2.1 VAE graph | 57.38 | 4.97 | 0 | 58.54 |
| Ideogram 4.6 Dev VAE graph | 60.01 | 7.35 | 0 | 58.06 |
| Qwen 4 Vision graph | 57.59 | 6.40 | 0 | 57.94 |
| Distance only | 58.34 | 4.62 | 0 | 58.34 |
| Grid distance only | 58.36 | 3.78 | 0 | 58.36 |
| Stationary | 71.75 | 0 | 91.84 | 71.75 |
| Translate everything | 81.50 | 91.84 | 0 | 81.50 |

The [frozen network](qwen4_drag_fields.md) reads relative features of
Vision block 5. Two drags fall in its original 40–80 px range, five exceed
it and one is shorter. Even on those two in-range gestures its mean mobile
error was 59.05 px versus 59.13 px for zero flow. Removing quadratic terms
alone did little. Spreading the grip residual with a Gaussian fixed the
grip exactly but increased anchor drift. In an additional full-frame
inspection of throw 1, dragging the free hand by (-15, 63) on the grid
gave roughly (0.1, 0.5) at the grip. A sky region (token rows 2–7,
columns 0–15) moved 12.65 px on average. That region was inspected after
seeing the failure. It is a diagnostic, outside the preselected metrics.

The graph readouts use the same eight-neighbor shortest paths over
mean-centered unit vectors, weighted by cosine distance relative to the
frame median, clipped to 0.25–4 times the spatial edge length. The
distance decay is Gaussian with a four-token scale. The grid control
removes the visual costs. Every point samples its containing token.
These are simple readouts of frozen VAE encoders or Vision features.
No image DiT or generative decoder was run. Qwen VAE beat plain distance
on four of eight gestures. Excluding the three lift gestures reverses its
mean advantage from 0.97 px ahead to 0.72 px behind. There is no stable
winner here.

### Where a scalar weight must fail

Even with the observed endpoint available, the best possible prediction
of the form `a * drag` with `0 <= a <= 1` is the projection of the observed
displacement onto that line segment. Allowing each landmark a separate
optimal weight still leaves **40.44 px** mean error. 17 of 48 projections
are negative and another five exceed one. This bound is specific to the
scalar rule and these annotations. It does not constrain the neural
vector readout or imply a physical force law.

| Measured event | Observed | Qwen VAE graph | Ideogram VAE graph |
|---|---:|---:|---:|
| Stone center to wrist while held | 18 px | 13.5 px | 13.8 px |
| Stone center to wrist after release | 138 px | 27.4 px | 17.7 px |
| Free elbow movement | (+21,+36) | (-11,+44) | (-17,+65) |
| Palm movement during shoulder roll | (+19,+116) | (-76,-37) | (-71,-35) |
| Hatch badge movement | (+50,+64) | (+38,+45) | (+37,+45) |

The release gesture is (+164,-25). The rock moves (+261,-104).
Even the best bounded scalar misses it by 125 px. During the lift the
rim moves up-left while the red mark moves up-right. A motion weight
cannot express rotation, sliding contact or independent motion. Test
a vector field with a hard grip, separate contact and release hypotheses
and an explicit gesture time course on *new* photographic sequences.
Keep multiple possibilities when a still and an endpoint are ambiguous.

## Reproduce

Use a fresh absolute OUT, a built Metal bridge, Crystal, Python with
NumPy, SciPy, OpenCV and PyTorch, and the VAE packages from the
[image probes](scene_dot_probe.md#reproduce). Set IDEO and
QWEN_IMAGE21_MODEL_DIR to the Ideogram and Qwen component roots,
MODEL to the Qwen 4 Vision model, and HEAD to the frozen
`relations/motion.pt` from [the drag run](qwen4_drag_fields.md).
The measured head SHA-256 was
`7ee08375b2dd214a19bbd07295f7cc749a25ab803f5a7bf8e42037c4475504b5`.

~~~bash
set -eu
export SDKROOT="$(xcrun --show-sdk-path)"
export PYTHONPATH="$PWD/scripts" PYTHONDONTWRITEBYTECODE=1
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export COGNI_IMAGE_VAE_CONV_CONTIGUOUS=1 COGNI_IMAGE_VAE_IMPLICIT_MMA=1
export COGNI_IMAGE_VAE_IMPLICIT_MMA_WIDE=1
export IDEO QWEN_IMAGE21_MODEL_DIR
mkdir -p "$OUT"
flags="-fuse-ld=/usr/bin/ld $PWD/build/bridge.o -framework Metal -framework Foundation -lc++"
crystal build --release -Dscene_pivot_trace scripts/qwen_image21_scene_response.cr --link-flags="$flags" -o "$OUT/qwen-probe"
crystal build --release -Dscene_pivot_trace scripts/ideogram46_scene_response.cr --link-flags="$flags" -o "$OUT/ideo-probe"
crystal build --release examples/qwen4_vision.cr --link-flags="$flags" -o "$OUT/vision"
probe=scripts/scene_photo_probe.py
"$py" -m unittest discover -s spec -p 'scene_photo*_spec.py'
"$py" "$probe" fetch "$OUT"
"$py" "$probe" prepare "$OUT"
"$py" "$probe" encode "$OUT" --vision-model "$MODEL"
"$py" "$probe" report "$OUT" --weights "$HEAD"
~~~

Only fetch accesses the network. The [input hashes](../scripts/scene_photo_sources.json)
pin the specific source files, including 500 px Commons thumbnails.
A changed asset requires review of the crop and landmarks. Inspect
`metrics.json` for per-point measurements and open `index.html` beside
`frames/` for the offline viewer. Changing the gesture hides the original
scores. Two fresh encodes on the M2 Max yielded byte-identical normalized
frames, VAE fields, Vision taps, metrics and exported coefficients.

### Bring a photo

With a fresh output directory and the same three executables, replace
fetch through report with the following. Input gestures use the original
photo's pixels, starting from the upper left, with y increasing downwards.
The full image is fitted into 512 square with replicated border padding.
Choose coordinates inside the actual image.

~~~bash
"$py" "$probe" prepare "$OUT" --photo "$PHOTO"
"$py" "$probe" encode "$OUT" --vision-model "$MODEL"
"$py" "$probe" inspect "$OUT" --weights "$HEAD" --gesture 502 553 -30 130 --gesture 258 627 102 -42
~~~

Repeat inspect with new grips to reuse the cached encodings. The viewer
has no reference or scores in this mode. All processing stays local.
Recheck the findings after changing source bytes, crops, labels, model
weights, feature order, field sampling or readout geometry.
