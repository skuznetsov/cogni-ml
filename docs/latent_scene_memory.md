# Object memory in Scene Lab

Open **Object memory** from Scene Lab or go to `/scene-lab/memory`. Select
Ninja or Box, drag by whole 16 px tokens, cover the selection, then reveal it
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
normalization. A Metal kernel gathers visible feature vectors into fresh
512² scratch (144 channels for Qwen, 128 for Ideogram). Only then does
the original SiLU and 3 × 3 output convolution run. No denoising or RGB
compositing follows. The resident renderer caches one codec, one plate
and three foreground slots by exact input bytes. Moving a layer reuses
its immutable features. Switching codec releases the previous renderer.
The box wins depth ties. A shutter covers the selected square in full,
including holes. This allows the panel to be hidden in its entirety.

**Object** exports the selected float32 array. Coverage stays in the bank.
**Scene** exports a replayable visible frame. Its `SLM1` format consists
of four magic bytes, a little-endian uint32 channel count (64 or 128),
HWC float32 arrays for the background, ninja, panel and shutter in that
order, then 512² little-endian uint32 indices into the concatenated
feature planes. Fully hidden slots are zeroed. A partially visible slot
contains its entire code. Keep the bank to edit or reveal a hidden layer.
The exported frame alone cannot restore zeroed slots.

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
`switch-while-covered.json` in OUT. The older rectangular study uses a separate output directory
to avoid overwriting the report. For that study omit the cutout import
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
