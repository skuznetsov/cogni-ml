# From a dot to a dress

This is an offline Scene Lab experiment on one generated 512×512 image. It
separates open-ended recognition from calibrated feature readout and tests
whether changing a branch actually changes a denoiser prediction. Studio
inference and interactive editing are unchanged.

## Clicks and blind captions

The source is a native Qwen Image 2.1 generation, seed 180761, 12 Euler steps.
Its PNG SHA-256 in this run was
`a9a06f5ebe45a15484ee6458de5a28f50470d6b9adb798ad8ddf6280a7304045`.
Only the generator received the scene prompt. The reader was the offline
Qwen2.5-VL-7B checkpoint from the HyNomas environment, using greedy BF16
inference on MPS, at most 80 new tokens and 256 visual tokens. It received a
fresh RGB crop on neutral gray and a general request for a description,
including visible colors and pattern. No filename, PNG text, object name,
answer options, surrounding scene or generation text entered that request.
Each request used fresh language context.

The full answer required dress, red fabric, white dots and a polka dot pattern.
The same eight points were reused during development. Review the verbatim
captions and the mask each point actually selected in `clicks.html`.

| Selection | Full answer | Observed failure |
| --- | ---: | --- |
| One independent SAM 3 click | 2/8 | Six masks covered only 18–34 pixels each |
| Four nearby independent clicks for tiny masks | 5/8 | Two fabric-only answers and one tiny region |
| Shared 8×8 scene grid | 8/8 | Only three distinct final masks, six clicks use proposal 52 |

For a larger mask to qualify it must contain the click and at least 90% of
the child, cover at least 4× the child's area and at most 60% of the frame.
The grid selects the largest such candidate supported by another eligible
mask at IoU ≥0.85. The neighbor arm uses agreement among sites displaced by
3% of frame width or height. All 11 child PNGs matched direct selection
byte for byte in both arms. Minimum IoU of the eight grid selections with
selection 004 was 0.99687. This measures agreement, not ground truth.
Grid candidates use independent point queries on one cached SAM embedding.
The prototype retains the child so an editor could offer both print and
whole-object selection.

The wooden hanger was identified. The clipped handbag triggered a repetitive
answer. The wall was falsely described as a gray dress with red dots, a
plausible consequence of the dress-shaped hole in the mask. The geometric
background warning flags this case and leaves the answer visible. On four
extra anonymous layout-2 controls the reader described both red prints
correctly and degenerated on both blue examples. Do not count these as
correct. The object proposals were tuned on this frame, and the language
model never had to recover exact generation wording.

## Intervention design

- The first direct click covered only 30 pixels. Use the first sufficiently
  large direct mask, 004, for all calibration silhouettes. Use 48 fixed 16×16
  image-token cells spread across the mask with at least 98% coverage each.
- Cross red and blue with dots and stripes. For each layout, use identical
  backgrounds, folds and the exact same RGB multiset inside the silhouette
  for both prints of each color. Color swaps exchange red and blue. Layouts
  0 and 1 calibrate the axes. Layout 2 varies print spacing, phase, shading
  and noise. The generated source is a separate transfer check. No
  generalization across silhouettes is established.
- Both native encoders see the same 13 inputs. Hold neutral text fixed.
  At noise fraction 0.35 mix the encoding with Gaussian noise seeded by
  73177 + layout, using 73180 for the source. Reuse the noise within each
  layout. Capture the input and both sides of every attention and FFN
  residual addition, 32 blocks for Qwen and 34 for Ideogram. Indices start
  at zero. One DiT evaluation estimates a clean image.
- On calibration layouts only, project the residual states through each
  model's frozen output head. Fit both contrasts jointly against the VAE
  encodings. Preselect the largest average positive increment per attribute.
  A second rule maximizes cross-layout cosine consistency of the pooled
  branch contrast, penalizing similarity to the other contrast. For Qwen
  both rules chose attention 0. Its lens increment exceeded two full
  reference contrasts. After that test failed for print, an exploratory
  ranking excluded block zero and selected attention 18. Keep both results.
- For the readout alone, pool each branch over cells and subtract the
  calibration center. The axes are the mean blue-minus-red and
  stripes-minus-dots contrasts, balanced over the other factor. Fit the
  signed coordinates jointly by least squares. The training class centers
  are −0.5 and +0.5. A sign is a two-way decision, never a probability.
  `directions.npz` stores rows, centers and axes for the noisy input and
  selected branches, including an exploratory standard deviation readout.
  For a site use `site{2*layer + is_ffn}_mean_axes` and the matching
  `_center`. Read the corresponding attribute from each site's two rows.
- Swap all 48 branch outputs with the corresponding cells of a donor
  differing in just one attribute. Test all four recipients in both
  directions. Compare with channel-shuffled deltas of matched norm. Fit
  the resulting prediction change jointly on the two clean donor-minus-
  recipient contrasts in those cells. Positive values follow the donor.
  Leakage is the absolute coordinate on the other contrast. Normalization
  is per recipient and per model. A whole branch swap is a stronger
  intervention than a pooled direction. On the generated image, add the
  calibration direction alone to each cell and compare with a shuffled
  vector. Inspect both through frozen native VAE decoders.
- Check byte equality for traced and untraced source predictions, self
  patches, the prefix of every traced patch and the exact inserted payload.
  Require a changed following residual. The last frozen-head projection
  matched the actual prediction exactly on the calibration cells. Per-site
  `effects.json` contains all four transfers, controls and the fraction of
  delta energy outside the selected cells. Outside these cells is not
  synonymous with outside the dress.

## Flow-clock correction

The first Ideogram diagnostic used the historical lever probe convention
`x − 0.35 v` at time 0.35. That increased source latent RMSE from 0.458 to
0.736 and produced a visibly noisy decode. Discard all its site rankings
and effects. The [native schedule](../src/ml/models/ideogram46/flow_match.cr)
advances toward 1, with positive Euler intervals. The new opt-in
`forward-noise-fraction` mode sends time 0.65 and estimates `x + 0.35 v`.
The frozen head receives the same model time. Qwen uses `x − 0.35 v`.
In the corrected run all 13 errors decreased for each model. Source
RMSE fell from 0.458 to 0.253 for Ideogram and from 0.575 to 0.148 for
Qwen. The profiler now rejects even one non-improving input.

The historical `forward` command and the original default lens time remain
available for replay. Earlier Ideogram lever results that rely on interpreting
this diagnostic as a clean endpoint need a separate recheck. This experiment
does not benchmark or change the production scheduler or Studio preview.

## Results

All selected readouts classified all four samples of layout 2 correctly
for their own factor. So did the mean of the noisy VAE input for both
models. As a further control, the mean RGB triplet in the 48 cells got
4/4 for color and 2/4 for print. The exact histogram match applies to
the whole silhouette, so a subset of cells may still leak color statistics.
On the generated source the noisy-input print coordinate was +0.412
for Qwen (wrong) and −0.049 for Ideogram (near the boundary).
Classification alone cannot identify a branch that controls the edit.
The source column below is the coordinate of the generated dress.
The remaining columns summarize four real donor swaps per row. The three
percentages are projections in the 48 cells in units of the corresponding
donor contrast. Wins count target shifts larger than the matched shuffle.
Selective counts target shifts larger than absolute leakage.

| Model and rule | Branch | Factor | Source | Target | Shuffle | Leakage | Wins | Selective |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen, frozen head | Attention 0 | Color | −0.541 | 0.280% | −0.013% | 0.014% | 4/4 | 4/4 |
| Qwen, frozen head | Attention 0 | Print | +0.530 | 0.014% | 0.050% | 0.026% | 0/4 | 0/4 |
| Qwen, exploratory | Attention 18 | Color | −0.567 | 2.325% | −0.013% | 0.062% | 4/4 | 4/4 |
| Qwen, exploratory | Attention 18 | Print | −0.175 | 0.739% | 0.150% | 0.171% | 4/4 | 4/4 |
| Ideogram, frozen head | Attention 0 | Color | −0.639 | 1.761% | 0.032% | 0.122% | 4/4 | 4/4 |
| Ideogram, frozen head | FFN 3 | Print | +0.050 | 0.016% | −0.012% | 0.030% | 4/4 | 0/4 |
| Ideogram, consistency | Attention 3 | Color | −0.837 | 0.043% | 0.007% | 0.007% | 4/4 | 4/4 |
| Ideogram, consistency | Attention 5 | Print | −0.027 | 0.114% | 0.009% | 0.048% | 4/4 | 4/4 |

The first print choices failed to transfer to the generated dress. Qwen
attention 18 read both factors with the expected sign. Ideogram attention
5 barely cleared the boundary for dots. A small shift along the target
contrast after a spatial swap supports a local causal effect in this
setup. It does not establish that a single direction implements the edit.
The four recipients reuse two pairs in opposite directions. The alternate
rules were examined on the same examples and need fresh validation.

For the red-dot recipient alone the decoded RGB projections for color and
print were 1.390% and 1.774% at Qwen attention 18. At Ideogram attention 0
for color and attention 5 for print they were 0.609% and 0.055%. On the
generated dress broadcasting the pooled color axis changed mean blue
minus red by +2.78 and +1.45 eight-bit levels respectively, versus −0.01
and +0.05 for shuffled directions. The pooled print axis changed the
mean absolute channel value by 0.81 and 0.19 levels versus 0.60 and 0.19
for the shuffle. The dress still looks red with white dots. A one-step
readout is insufficient evidence of a usable recoloring or print editor.

All eight self-patches reproduced the source prediction byte for byte.
Rechecking the 40 intervention and shuffle pairs across the four runs gave
a maximum relative norm discrepancy below 4.4e−8. Inspect the raw axes,
per-recipient scores and frozen decodes in `features.html`. The next
transfer test should freeze sites and axes, vary silhouette, background
and print scale, and include a solid garment and a second patterned object.

## Reproduction

Use absolute paths in a fresh OUT. Set py to Python with NumPy, OpenCV and
Pillow, vl to the offline HyNomas oracle Python with PyTorch 2.8 and
Transformers, VL to the local Qwen2.5-VL-7B checkpoint and BASE to the pivot
directory of the [neutral response probe](scene_frozen_response.md#reproduce).
Only `qwen/cond` and `ideo/work/neutral/input.safetensors` are needed there.
Use the Apple Silicon bridge, model paths and quantization settings from
[the layer experiment](scene_pivot_layers.md#reproduction). Build SAM 3's
resident click worker, set SAM3_CLICK_BIN and SAM3_MODEL_BUNDLE and use the
native Qwen Image generator in build/. The reported run used Qwen Q4 and
Ideogram NF4 on M2 Max. Keep several GiB free for temporary traces.

```bash
set -eu
export PYTHONPATH="$PWD/scripts" PYTHONDONTWRITEBYTECODE=1
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export IDEO NF4 IDEOGRAM46_MODEL_DIR="$NF4" QWEN_IMAGE21_MODEL_DIR QWEN_IMAGE21_GGUF
export SDKROOT="$(xcrun --show-sdk-path)"
flags="-fuse-ld=/usr/bin/ld $PWD/build/bridge.o -framework Metal -framework Foundation -lc++"
mkdir -p "$OUT"
prompt="Front-facing catalog photograph of a single bright red short-sleeved knee-length fit-and-flare dress with a regular all-over print of medium white polka dots, on a wooden hanger against a pale warm gray wall. Clearly visible waist seam and softly pleated flared skirt. The entire dress fills the frame. A small separate teal leather handbag hangs on its own hook at the far right, clear gap between the two. Soft daylight, lifelike textile texture, straight-on view."
bash scripts/qwen_image21_generate_native.sh "$QWEN_IMAGE21_MODEL_DIR" "$QWEN_IMAGE21_GGUF" "$OUT/generation" 512 512 180761 "$prompt" 12
unset prompt
echo '[[260,167],[150,134],[356,104],[247,234],[198,327],[286,400],[346,458],[165,90],[487,250],[252,23],[66,335]]' > "$OUT/clicks.json"
for arm in regions parents grid; do
  extra=()
  if [ "$arm" = parents ]; then extra=(--parent); fi
  if [ "$arm" = grid ]; then extra=(--scene-parent); fi
  "$py" scripts/scene_region_click.py --image "$OUT/generation/image.png" \
    --clicks "$OUT/clicks.json" --out "$OUT/$arm" "${extra[@]}"
done
"$py" scripts/scene_fabric_probe.py fixtures "$OUT" --source "$OUT/generation/image.png" --mask "$OUT/regions/masks/004.png"
"$py" - "$OUT" <<'RGB'
from pathlib import Path
import sys
from scene_fabric_review import fit, interior, read
root = Path(sys.argv[1])
info = read(root / "stimuli.json")
means = {n: interior(root / "stimuli" / (n + ".png"), info["rows"]).mean((0, 1, 2))
         for n in info["hashes"]}
print("Mean RGB held-out counts", fit(means)[2]["heldout"])
RGB
"$vl" scripts/scene_region_caption.py --checkpoint "$VL" "$OUT"/regions/crops/*.png > "$OUT/blind.json"
"$vl" scripts/scene_region_caption.py --checkpoint "$VL" "$OUT"/parents/crops/*.png "$OUT"/stimuli/l2-*.png > "$OUT/parent-blind.json"
"$vl" scripts/scene_region_caption.py --checkpoint "$VL" "$OUT"/grid/crops/*.png > "$OUT/grid-blind.json"
crystal build --release scripts/scene_fabric_decode.cr --link-flags="$flags" -o "$OUT/decode"
for k in qwen ideo; do
  model=qwen_image21
  if [ "$k" = ideo ]; then model=ideogram46; fi
  crystal build --release -Dscene_pivot_trace "scripts/${model}_scene_response.cr" --link-flags="$flags" -o "$OUT/$k-probe"
  crystal build --release "scripts/scene_pivot_lens_${k}.cr" --link-flags="$flags" -o "$OUT/$k-lens"
  for stage in trace profile; do
    "$py" scripts/scene_fabric_probe.py "$stage" "$OUT" --kind "$k" --base "$BASE"
  done
  "$py" scripts/scene_fabric_stability.py select "$OUT" "$k"
  for stage in patch score; do
    "$py" scripts/scene_fabric_probe.py "$stage" "$OUT" --kind "$k" --base "$BASE"
  done
done
for stage in select patch score; do
  "$py" scripts/scene_fabric_stability.py "$stage" "$OUT" qwen --noninitial --base "$BASE"
done
for stage in patch score; do
  "$py" scripts/scene_fabric_stability.py "$stage" "$OUT" ideo --base "$BASE"
done
for run in qwen ideo noninitial/qwen stability/ideo; do
  k=${run##*/}
  dir="$OUT/$run"
  model="$QWEN_IMAGE21_MODEL_DIR"
  if [ "$k" = ideo ]; then model="$IDEO"; fi
  "$py" scripts/scene_fabric_review.py archive "$(dirname "$dir")" "$k"
  "$OUT/decode" "$k" "$model" "$dir/decoded" "$dir/trace/photo.clean" "$dir"/trace/l2-*.clean \
    "$dir"/patch/*-mean-photo.clean "$dir"/patch/*-random-photo.clean \
    "$dir"/patch/*-swap-l2-c0-p0.clean "$dir"/patch/*-shuffled-l2-c0-p0.clean
  "$py" scripts/scene_fabric_review.py decoded "$(dirname "$dir")" "$k"
done
"$py" scripts/scene_region_gallery.py "$OUT"
"$py" scripts/scene_fabric_gallery.py "$OUT"
"$py" scripts/scene_region_gallery.py "$OUT"
```

Recheck all conclusions after changing the image, masks, noise, controls,
VAE, conditioning, model clock, checkpoint, quantization, taps or site rule.
The HTML reports and archived axes do not require the multi-GiB trace files.
