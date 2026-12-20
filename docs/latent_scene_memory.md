# Object memory in Scene Lab

Open **Object memory** from Scene Lab or go to `/scene-lab/memory`. Select
Ninja or Box, drag it, cover the selection, then reveal it
or undo the move. The list keeps a fully hidden object selectable. Undo
and Redo restore poses, background and shutter in the current tab. Only
the bank survives a page reload. **Layout proxy** uses 2D images for
interaction. **Decode scene** produces the measured native 512² VAE view.

## Separate cutouts

With the extended bank, **Separate cutouts** is the initial assembly.
Switch between **Slate** (blue grid) and **Sand** (warm wavy grain).
Both plates were created independently of the video. The two registered
observations come from [the tabletop recordings](latent_video_memory.md).
One is a backlit, cropped upper body with an exposed sword handle
(`ninja22_072`). The other is a rectified, opaque Drug Facts face
(`box21_044`). The bottom of the figure is cut off in the observation.
We do not infer a blade, a complete box, other viewpoints, cast shadows
or new lighting.

At import, a connected dark component seeded on the torso supplies the
binary ninja silhouette (14,743 of 36,864 positions). The importer
discards the window and furniture outside it, fills that area with a
constant neutral color and encodes the 192² input once per VAE. The panel
uses its entire area and its code must match the archive. This mask is
specific to this backlit view. The layer bank keeps an independent 12²
code per object, its coverage and a separate 32² code per background.
The destination never enters the stored object code.

The decoder keeps each layer's spatial context through its last
normalization and SiLU activation. A Metal kernel gathers visible feature
vectors into fresh 512² scratch (144 channels for Qwen, 128 for Ideogram).
The last 3 × 3 convolution projects the scene once. No denoising or RGB
compositing follows. The resident renderer caches one codec, one plate
and three foreground slots by exact input bytes. Moving a layer reuses
its immutable features. Switching codec releases the previous renderer.
The box wins depth ties. A shutter covers the selected square in full,
including holes. This allows the panel to be hidden in its entirety.

**Object** exports the selected float32 array. Coverage stays in the bank.
**Scene** exports a replayable visible frame. For poses on the original
16 px grid with no rotation or scaling, the `SLM1` format consists
of four magic bytes, a little-endian uint32 channel count (64 or 128),
HWC float32 arrays for the background, ninja, panel and shutter in that
order, then 512² little-endian uint32 indices into the concatenated
feature planes. Fully hidden slots are zeroed. A partially visible slot
contains its entire code. Keep the bank to edit or reveal a hidden layer.
The exported frame alone cannot restore zeroed slots.

### Affine cutouts

In **Separate cutouts**, drag or use the sliders in 0.25 px increments.
Arrow keys on the canvas move the selection by 1 px, Shift + arrow by
0.25 px. Rotation is clockwise from −180° to 180° and scale ranges from
50% to 150%. Both use the center of the 192² observation. The canvas
clips transformed corners. Each pose reads the original cached features
so a sequence of resamplings cannot accumulate blur. The proxy is immediate.
Use **Decode scene** for the native result. Older servers and rectangular
modes retain 16 px grid placement.

The server advertises `X-Scene-Affine: 1`. Pose x and y stay in token units
and allow fractions. Optional angle and scale default to 0 and 1.
Off-grid or transformed scenes use `SLM2` with the same latent slots as
`SLM1` and two 512² little-endian uint32 maps, back then front. Zero
leaves the previous layer in place. Nonzero entries encode
`(slot << 30) | (coverage << 26) | (v << 13) | u`. Slots 1–3 select
ninja, panel and shutter. Coverage is 1–15, and u and v are clamped
1/32 px coordinates from 0 to 6112. Test complete enclosure by an opaque
square before rasterization. Otherwise coincident antialiased boundaries
can expose a hidden slot, even when one square is rotated by 90°.

Rotating only the feature grid turns the decoder's directional filters
relative to the object. At 90° this gave interior panel RGB MAE of
7.67 for Qwen and 6.16 for Ideogram. The renderer now samples all nine
projection taps in object coordinates in opaque interiors. It uses
Catmull–Rom interpolation of cached activations, falling back to bilinear
at the edge of the stored patch. At seams it blends bilinear feature
samples and uses the scene-space convolution. On the first 11 transformed
poses, cubic sampling reduced mean panel MAE after inverse registration
from 4.76 to 3.70 for Qwen and 5.44 to 4.32 for Ideogram versus object-space
bilinear sampling. Mean handle edge F1 fell from 0.996 to 0.986 and from
0.998 to 0.991 respectively. The choice favors small text.

Results below include three additional poses. The numeric reference is
an independently transformed isolated native decode, with a 4 px erosion
of opaque interiors. OCR counts distinct words from the observed panel
after registering the output back to the original orientation. This adds
a second sampling step. The report includes a resampling control.

| 512² on M2 Max | Qwen | Ideogram |
| --- | ---: | ---: |
| First decode after loading codec | 2.76 s | 1.53 s |
| Warm median, 14 transformed decodes | 66.5 ms | 44.2 ms |
| Median packet assembly alone | 1.04 ms | 1.05 ms |
| Mean handle edge F1 within 2 px | 0.989 | 0.993 |
| Panel words at 1 px and ±90° | 10/10 | 10/10 |
| Panel words at 45° | 8/10 | 10/10 |
| Panel words at 75% scale | 8/10 | 8/10 |

Server decode times include PNG encoding and exclude the browser and
network. The 1 px and ±90° cases had zero interior RGB error on the
handle and panel. Other transforms retained 7–10 and 8–10 words
respectively. These results cover the observed handle and panel only.
They give no guarantee for arbitrary small text or new viewpoints.

Across 15 poses and 10 guard states per codec, all 50 packets passed
independent map and slot checks and all 50 PNGs replayed byte for byte.
All RGBA samples outside nonzero coverage plus the 3 × 3 projection
footprint matched the clean plate. A 50% silhouette alone can exclude
blended edge pixels. Returning to the original pose and removing the
shutter reproduced both packet and PNG. A quarter-turned rear square and
a smaller enclosed square left no rear addresses or code. All 80 earlier
grid files (40 packets and 40 PNGs) matched the saved fixtures.

### Ninja arm control

Select **Ninja** in **Separate cutouts**. Drag the ring over the visible
palm, focus it and press an arrow key, or use the **Palm bend** slider.
One gesture makes one history entry. **Reset arm** keeps the object's
placement. **Decode scene** renders the current pose from cached features.
The ring disappears when the palm is behind another layer. The slider
can still pose the hidden arm and **Reveal** shows the new pose.

Studio advertises `X-Scene-Arm: 1` with the registered cutout bank.
Only `ninja` accepts optional numeric `bend`, from −55° to +35° clockwise.
Zero retains the previous packet path. A bend uses the existing SLM2
addresses and coverage, so the native replay reader needs no new fields.
The elbow (150, 100) and palm (179, 96) are hand-placed in the 192²
observation, with the top left corner at (0, 0). Invert the whole-object
transform first. In the forearm sector, rotate the central ±32° rigidly
and taper the angle to zero at ±115°, preserving radius. Both angular
intervals stay monotone throughout the allowed range. Limit the effect
to a 44 px disk with x ≥ 132 and y < 122 to exclude the body and knee.
The same inverse map locates silhouette and decoder samples. The browser
uses a nearest-neighbor proxy. Native rendering reads the original
post-SiLU features and runs the final projection without denoising.

| 512² on M2 Max, 91 poses at 1° intervals | Qwen | Ideogram |
| --- | ---: | ---: |
| First scene decode after loading codec | 2.74 s | 1.44 s |
| Warm median including PNG | 57.85 ms | 36.92 ms |
| Warm p95 including PNG | 60.38 ms | 38.34 ms |
| Maximum hand centroid error | 0.45 px | 0.52 px |
| Median hand silhouette IoU | 0.925 | 0.920 |
| Minimum IoU, both at −40° | 0.873 | 0.875 |

The timing excludes network and browser work. For each native frame on
Slate, compare the distal silhouette to the rotated 0° observation.
The detector uses summed RGB below 65% of the clean plate within a
24–44 px annulus around the elbow, excluding the knee and upper arm.
The reference has only 159/161 foreground pixels. This checks movement
and gross shape. Individual finger fidelity, unobserved surfaces and new
shadows remain unverified. No automatic landmark detector is involved.

All 182 sweep frames matched the resting RGBA values outside the allowed
region plus the one-pixel projection halo. Forty pose packets passed
ownership checks and replayed byte-exact PNGs, including rotated and
scaled poses, partial overlap, complete cover and reveal. The browser test
also compared the original and bent packets and native PNGs across Undo
and Redo. The prior 100 affine and 80 grid files matched byte for byte.

### Transfer and occlusion results

The control uses the old rectangular context on the **same** plate and
pose via `plate-decode`. Compare the sword handle to the source in
[30,82) × [19,97), intersected with the silhouette eroded by 2 px (1,174
pixels). Edge F1 matches Canny edges within 2 px. The old square metric
measures RGB MAE against a separately decoded clean plate inside the
ninja crop, excluding a 4 px dilation of the figure and any other layer.
All MAEs are on a 0–255 scale. The source has ten distinct recognized
dictionary words plus the Drug Facts heading.

| VAE / plate | Handle MAE, control → cutout | Edge F1 | Words | Old square MAE |
| --- | ---: | ---: | ---: | ---: |
| Qwen / Slate | 1.46 → 1.43 | 1.000 → 1.000 | 8 → 10 | 60.64 → 0 |
| Qwen / Sand | 1.45 → 1.43 | 1.000 → 1.000 | 7 → 10 | 51.34 → 0 |
| Ideogram / Slate | 12.96 → 1.41 | 0.857 → 0.950 | 10 → 10 | 57.95 → 0 |
| Ideogram / Sand | 12.47 → 1.41 | 0.811 → 0.950 | 9 → 10 | 55.95 → 0 |

The extra placement also retained the heading and all ten control words.
This test cannot certify every letter or the quality of the estimated
silhouette. At the moved pose on each plate, all 208,790 background,
13,750 ninja and 36,100 panel RGB pixels with a single owner throughout
their 3 × 3 neighborhood matched independent native layer decodes exactly.
The other 3,504 pixels straddle a layer boundary. Their mean absolute
difference from hard selection of isolated RGB ranged from 8.09 to
16.53, with a maximum single-channel difference of 84. These values
measure how much the final projection mixes the layers. There is no
photographic reference for this seam.

Two codecs × two backgrounds × ten states gave 40 exact matches with a
separate NumPy packet calculation and 40 byte-identical PNG replays in
fresh processes. In all eight shutter cycles the hidden layer had zero
visible positions and a zeroed export slot. Both the restored packet and
PNG matched the moved pose before cover byte for byte. Extra states test
partial overlap, full occlusion behind the panel and a depth tie.
Changing Slate to Sand and back under a closed shutter also reproduced
the reference for each destination on both objects and both codecs. Exact
return measures additional occlusion loss separately from VAE losses.

On M2 Max, eight cached 512² decodes per VAE (move, two returns and
extra position on each plate) took a median 69.1 ms for Qwen and 49.6 ms
for Ideogram. The first render after selecting the codec took 2.83 s
and 1.58 s respectively. Replacing only the plate took 1.39 s and 1.08 s.
The median cost of assembling a packet alone over 20 poses per codec was
0.40 ms and 0.44 ms. Server times include PNG output for decode requests
and exclude browser and network latency. The first shutter can incur a
separate cache miss.

## Earlier rectangular modes

Without the extended bank, or when selecting one of the earlier modes,
each square includes its original surroundings. The following measurements
use the original neutral background and a different handle metric.

For each VAE the read-only bank stores a neutral plate and two codes per
object. All are little-endian float32 with 64 channels for Qwen and 128 for
Ideogram. Neither code is updated from the visible scene.

* **Direct token copy** uses the isolated 12 × 12 code. Import requires
  its bytes to match the archived video observation.
* **With surrounding tokens** uses a second encode of the same observation
  centered on a fixed neutral 512² input at import. Save its central 20 × 20
  tokens, including four rings around the 12 × 12 core. The other object
  and eventual destination are absent. This changes the encoding of the
  core too. The comparison measures the whole change, not the rings alone.

On every pose, select the frontmost core at each cell. The box wins depth
ties. Copy the owner's token without blending. Only unowned cells receive
context, with weights 1, 0.75, 0.5 and 0.25 from inside out. Give the
plate the remaining nonnegative weight and normalize the sum. Suppress all
rings of a fully covered object. Export either observation or the resulting
scene as float32. No pixel correction follows the native decode.

### Rectangular baseline results

The reference for detail is the original video crop. Handle MAE averages
absolute RGB error on the 0–255 scale in the rectangle [30,82) × [19,97).
Edge F1 allows a two-pixel displacement and includes nearby contours.
Count distinct dictionary words recognized by OCR in both the panel and
the source, with ten eligible words. Check the heading separately. These
measures cannot certify the entire sword or every letter.

| VAE and placement | Handle MAE ↓ | Edge F1 ↑ | Words | Drug Facts |
| --- | ---: | ---: | ---: | --- |
| Qwen isolated | 1.97 | 1.000 | 10/10 | yes |
| Qwen moved, direct | 4.02 | 0.965 | 1/10 | no |
| Qwen moved, context | 2.01 | 1.000 | 8/10 | yes |
| Ideogram isolated | 2.11 | 1.000 | 10/10 | yes |
| Ideogram moved, direct | 23.40 | 0.957 | 9/10 | yes |
| Ideogram moved, context | 6.76 | 0.973 | 10/10 | yes |

A further placement kept the heading and 7/10 words for Qwen, 10/10 for
Ideogram with context. On the main move, background pixels with mean absolute
RGB error above 45 fell from 5,465 to 6 for Qwen and 248 to 0 for Ideogram.
Some colored artifacts remain at other positions. The context choice was
tuned on these observations. Retest on new objects and backgrounds.

For each VAE and assembly mode, check start, move, cover ninja, restore,
cover box, restore and an additional position. All 28 scene codes matched
a separate NumPy calculation for all 1,024 cells. All 28 PNGs matched
offline replay through the same native codec. Each full cover left 0/144
cells visible for the covered object. All eight returns reproduced the
**moved pose immediately before cover** byte for byte in both latents and
PNG. This comparison isolates occlusion loss from placement and VAE loss.

Median server times over the seven contextual states on M2 Max were
0.113 ms and 0.187 ms for assembly alone (Qwen and Ideogram), 2.327 s and
1.200 s for assembly plus one-shot native decode including startup. These
exclude browser and network time. The interactive proxy has a separate path.

## Reproduction

Use the [native Studio build setup](latent_scene_graph.md#reproduction)
with absolute paths for QWEN, GGUF, IDEOGRAM and LAB. Build the codec
and Studio there, and keep the four VAE environment switches from that
setup. VIDEO points to the local registered video archive with `crops/`,
`qwen/z/` and `ideogram/z/`. OUT must be a new directory. No recordings,
weights or derived image data are distributed with the code.

```sh
export CODEC="$LAB/codec"
crystal run examples/qwen_image21_scene_memory_prepare.cr -- "$VIDEO" "$OUT" "$CODEC" "$QWEN" "$IDEOGRAM"
crystal run examples/qwen_image21_scene_cutout_prepare.cr -- "$OUT" "$CODEC" "$QWEN" "$IDEOGRAM"
crystal build --release examples/qwen_image21_scene_cutout_replay.cr --link-flags="$link" -o "$OUT/replay-cli"
export COGNI_IMAGE_SCENE_MEMORY_DIR="$OUT/bank"
export COGNI_IMAGE_SCENE_CODEC="$CODEC"
export COGNI_IMAGE_SCENE_QWEN_DIR="$QWEN" IDEOGRAM46_BF16_MODEL_DIR="$IDEOGRAM"
"$LAB/studio" "$QWEN" "$GGUF" "$OUT/studio-root" 18977
```

In another shell with the same variables, use NumPy, Pillow, OpenCV,
the video evaluation dependencies and the local Chromium test setup.

```sh
set -e
URL=http://127.0.0.1:18977
swiftc -O scripts/qwen_image21_video_ocr.swift -o "$OUT/ocr"
python3 scripts/qwen_image21_scene_cutout_verify.py "$OUT" "$URL"
python3 scripts/qwen_image21_scene_cutout_score.py "$OUT" --ocr "$OUT/ocr"
node --test web/qwen_image21_studio/scene_memory.test.js
node benchmarks/image_studio/scene_lab_cutout.cjs "$URL"
node benchmarks/image_studio/scene_lab_memory.cjs "$URL" "$OUT/browser" --decode
for m in qwen ideogram; do
  weights="$QWEN"
  if [ "$m" = ideogram ]; then weights="$IDEOGRAM"; fi
  for bg in slate sand; do
    src="$OUT/proof/$m/$bg"
    dest="$OUT/replay/$m/$bg"
    "$OUT/replay-cli" "$m" "$weights" "$dest" "$src/"*.slm
    for f in "$src/"*.slm; do
      name="$(basename "$f" .slm).png"
      cmp "$src/$name" "$dest/$name"
    done
  done
done
```

Inspect `comparison.html`, `cutout-score.json`, `proof/verified.json` and
`switch-while-covered.json` in OUT. For the affine study use a new report
directory and the same bank. The verifier also needs SciPy. To check
backward compatibility across versions, point PREVIOUS to the saved
cutout run from the previous build with the same bank and weights.

```sh
set -e
AFFINE="$OUT/affine-study"
mkdir "$AFFINE"
for part in bank layers source; do ln -s "$OUT/$part" "$AFFINE/$part"; done
python3 scripts/qwen_image21_scene_affine_verify.py "$AFFINE" --url "$URL" --previous "${PREVIOUS:-$OUT}"
python3 scripts/qwen_image21_scene_affine_score.py "$AFFINE" --ocr "$OUT/ocr"
node benchmarks/image_studio/scene_lab_affine.cjs "$URL"
for m in qwen ideogram; do
  weights="$QWEN"
  if [ "$m" = ideogram ]; then weights="$IDEOGRAM"; fi
  dest="$AFFINE/replay/$m"
  "$OUT/replay-cli" "$m" "$weights" "$dest" "$AFFINE/affine/$m/"*.slm "$AFFINE/guards/$m/"*.slm
  for f in "$AFFINE/affine/$m/"*.png "$AFFINE/guards/$m/"*.png; do
    cmp "$f" "$dest/$(basename "$f")"
  done
done
```

Inspect `comparison.html`, `affine-score.json`, `timings.json` and
`verified-maps.json` in AFFINE. To exercise the arm control, reuse the
same bank and inspect `comparison.html`, `arm-score.json`, `arm-timings.json`
and `sweep-timings.json` in ARM. Add `--verify-only` to recheck saved
outputs offline. For cold timing start with a fresh Studio process.

```sh
set -e
ARM="$OUT/arm-study"
mkdir "$ARM"
for part in bank layers source; do ln -s "$OUT/$part" "$ARM/$part"; done
python3 scripts/qwen_image21_scene_arm_verify.py "$ARM" --url "$URL" --sweep
node benchmarks/image_studio/scene_lab_arm.cjs "$URL"
for m in qwen ideogram; do
  weights="$QWEN"
  if [ "$m" = ideogram ]; then weights="$IDEOGRAM"; fi
  dest="$ARM/replay/$m"
  "$OUT/replay-cli" "$m" "$weights" "$dest" "$ARM/arm/$m/"*.slm
  for f in "$ARM/arm/$m/"*.png; do
    cmp "$f" "$dest/$(basename "$f")"
  done
done
```

The older rectangular study uses a separate
output directory to avoid overwriting the report. For that study omit the cutout import
and run the original checks after preparing and serving the original bank.

```sh
set -e
python3 scripts/qwen_image21_scene_memory_verify.py "$OUT" "$URL"
swiftc -O scripts/qwen_image21_video_ocr.swift -o "$OUT/ocr"
python3 scripts/qwen_image21_scene_memory_score.py "$OUT" --ocr "$OUT/ocr"
node --test web/qwen_image21_studio/scene_memory.test.js
node benchmarks/image_studio/scene_lab_memory.cjs "$URL" "$OUT/browser" --decode
for kind in proof raw; do
  for m in qwen ideogram; do
    weights="$QWEN"
    if [ "$m" = ideogram ]; then weights="$IDEOGRAM"; fi
    dest="$OUT/replay/$kind/$m"
    mkdir -p "$dest"
    "$CODEC" decode "$m" "$weights" 512 "$dest" "$OUT/$kind/$m/"*.f32
    for f in "$OUT/$kind/$m/"*.png; do cmp "$f" "$dest/$(basename "$f")"; done
  done
done
```

Inspect `comparison.html`, `score.json` and `proof/verified.json` in OUT.
Repeat after changes to registration, bank preparation, decoder weights,
Metal path, renderer or OCR version. Unset `COGNI_IMAGE_SCENE_MEMORY_DIR`
and restart Studio to disable the memory bank.
