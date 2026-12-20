# Object memory in Scene Lab

Open **Object memory** from Scene Lab or go to `/scene-lab/memory`. Select
Ninja or Box, drag by whole 16 px tokens, cover the selection, then reveal it
or undo the move. The list keeps a fully hidden object selectable. Undo and
Redo restore poses in the current tab. The bank survives a page reload,
the edit history does not. **Layout proxy** is a quick arrangement of
decoded crops. **Decode scene** runs one native VAE on the assembled 512²
latent grid. Only this second view is measured.

## What survives a move

The [two recordings](latent_video_memory.md) provide one registered 192²
observation each. We use the back of the ninja with the exposed sword
handle (`ninja22_072`) and the rectified Drug Facts panel (`box21_044`).
Each includes its original background. There is no foreground segmentation,
view synthesis, shadow transfer, video predictor or denoiser in this mode.
The two views test placement and occlusion independently of those problems.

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

## Results on these observations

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
