# Scene Lab 62 · Fragment captions and four fabric controls

This is an offline experiment on the [previous click scene](scene_fabric_probe.md).
The generation prompt never enters the reader, encoders or denoiser probes.
Studio and production checkpoints are unchanged.

## A clipped bag can still be identified

The right edge cuts through the bag. SAM 3 selection 009 covers 4,458 pixels
including the visible strap, bbox [466, 155, 512, 292) at 512². A binary
mask does not recover the portion beyond the frame. The isolated 54×153
crop yields 10 Qwen2.5-VL-7B visual tokens. Both the old generic question
and a question explicitly allowing fragments trigger repeated
`addCriterion` text. A short noun-phrase query says "Blue fabric with
white stripes". Fluency alone would have accepted the wrong item.

Recheck with the same checkpoint, greedy decoding up to 80 tokens, three
generic questions and 19 anonymous PNGs. The 38 answers are retained
verbatim. The 2× interpolation has 44 tokens and suggests a possible bag.
All four 82×209 controls use the same 21 tokens by count and grid. The
first three have byte-identical selected RGB values in the same positions.

| Exterior or ablation | Fragment query, condensed | Short query |
| --- | --- | --- |
| Neutral gray | Repeated artifact | Teal bag with white stripe |
| Mean exterior RGB | Possibly a bag or clothing | Teal bag, solid color |
| Original surrounding pixels | Teal handbag fragment with strap | Teal handbag, solid color. |
| Replace selected pixels with mean exterior RGB | Irregular pale shape | Unknown |

The last control retains a silhouette in the exterior. It does not erase
all evidence of an object. Actual context switches the hanger to a red
garment. A flat margin preserves the hanger. Two blue controls also loop
at the 256-token cap under longer questions. The short query identifies
the dotted and striped dresses. These are observations on particular
inputs. The root cause of the repetition in the language model is open.

The gallery flags repeated trigrams, the observed artifact and empty text.
It also warns about possible truncation. A mask filling at least 60% of the
frame and touching all four edges is treated as background-like. This
heuristic can also reject a large real object. It prevents the hole in
the wall mask from being presented as a gray dress. Keep the raw output
available for review. No hard-coded object names or source captions are
fed to the model.

## Readout design

Use the original dress mask 004 for two calibration layouts. Test on two
new analytical silhouettes, sleeveless and long sleeved, with changes in
phase, lighting, folds and background. For every layout cross fabric
(red/blue), ink (white/yellow), size (small/large) and density
(sparse/dense). Bit order is fixed throughout. Small dense and large
sparse share a nominal 16% ink coverage, versus 8% for small sparse and
32% for large dense. Rank distance to dot centers per shade bin within
the 48 sampled token cells and separately in their complement. This keeps
the RGB multisets exactly equal in both regions for each matched pair.
It also makes some spots irregular. Size is a nominal footprint, not a
constant measured pixel radius.

Encode all 64 images plus the original generated scene in each native
VAE. Each 16×16 image cell has 64 packed values for Qwen and 128 for
Ideogram. For the denoiser use the same neutral conditioning as in the
lever controls. Mix in 35% noise, sharing seed 84200 + layout across each
set of 16. Use seed 73180 on the original. Qwen estimates the clean
endpoint with x − 0.35v. Ideogram uses t = 0.65 and x + 0.35v. Capture 48
interior cells per image with ≥98% mask occupancy. Keep the previous
sites frozen, Qwen attention 18, Ideogram attention 0 for color and
attention 5 for geometry. Indices start at zero.

For each pooled feature, compute the four mean high-minus-low contrasts
over 16 calibration pairs per factor. Solve all four coordinates jointly
with the SVD pseudoinverse of those rows. The named directions are
balanced contrasts. Singular vectors alone carry no semantic labels.
Use the sign relative to the calibration center as a binary decision.
No threshold is fitted to the test set. Also record pairwise ordering
and a separate fit to channel standard deviations.

## Reverse test

Start both unseen silhouettes at 0001 (red, white, small, dense). Change
one factor at a time. The first edit broadcasts a signed calibration mean
direction. The second predicts each cell's delta with a ridge map trained
on the 16 paired controls for that edit, retaining 32 singular directions
of the centered input and regularizing by 0.001 times its top squared
singular value. The third permutes the local update's channels at equal
norm. Scale by mask occupancy and keep all zero-occupancy cells byte
exact. Only after freezing every prediction load the paired scoring
targets. Apply the same edits to the generated scene for inspection.
It has no paired ground truth or calibrated starting dot size or density.

Score inside the silhouette relative to each VAE's own decoded baseline.
Gain is one minus the ratio of edited to original RGB Euclidean error
against the decoded target. Also record gains against raw target pixels,
joint projections against all four target changes, latent gain on
interior tokens, and exterior RGB changes. A full VAE decode can affect
the background despite unchanged exterior latents. No RGB compositing
or extra denoising is performed on the VAE comparisons.

Separately inject the four calibration mean directions or a matched
channel permutation at the corresponding attention outputs. Test
unchanged self-insertion at each site and layout. Check captured prefix
bytes, payload bytes and a changed following residual for each nonzero
intervention. Measure distance gain on the 48 patched cells of the
one-evaluation clean prediction versus the corresponding unpatched
target prediction. The VAE gallery does not visualize these branch edits.

## Readout results

Each cell reports a count of correct signs on 32 cases, except for the
last column, which reports strict order on eight equal-histogram pairs.
A tie is not a win. The two order tests reuse the same pairs. The
factors are anti-correlated within this subset, so success there alone
cannot establish independent mechanisms.

| Mean over sampled cells | Fabric | Ink | Size | Density | Matched size / density |
| --- | ---: | ---: | ---: | ---: | ---: |
| RGB | 32 | 32 | 24 | 24 | 0 / 0 |
| Qwen packed VAE | 32 | 30 | 27 | 31 | 8 / 8 |
| Qwen noisy input | 32 | 31 | 28 | 28 | 8 / 8 |
| Qwen attention 18 | 32 | 32 | 26 | 32 | 8 / 8 |
| Ideogram packed VAE | 32 | 32 | 26 | 32 | 4 / 8 |
| Ideogram noisy input | 32 | 32 | 24 | 32 | 4 / 8 |
| Ideogram attention 0 | 32 | 31 | 28 | 32 | 8 / 8 |
| Ideogram attention 5 | 32 | 32 | 28 | 32 | 8 / 8 |

RGB has rank three with collinear size and density directions. Its
ordinary single-change pairs can all be ordered by coverage. The model
mean readouts have rank four. The size/density cosine is 0.774 and
0.663 for the two clean encodings and 0.426 and 0.743 for Qwen 18
and Ideogram 5. These are correlated coordinates. At the original
generated scene, Qwen VAE and attention 18 both predict yellow ink on
the visible white dots. Ideogram VAE barely predicts white (−0.069),
attention 0 predicts yellow (+0.729) and attention 5 predicts white
(−0.341). No site was reselected using these outcomes.

Both original encodings match the previous source hashes. All 65 clean
endpoint estimates per model reduce latent RMS error relative to the
corrupted inputs. Replaying the original without capture is bit exact.

## Editing results

Mean percentage reduction in RGB error over the two unseen outlines.
A negative number means deterioration. This is a distance measure, not
the fraction of details recovered.

| Edit | Qwen mean | Qwen local | Qwen shuffle | Ideogram mean | Ideogram local | Ideogram shuffle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fabric blue | 65.2 | 77.8 | 7.9 | 68.0 | 85.2 | −2.7 |
| Ink yellow | 9.5 | 51.8 | −13.1 | 10.2 | 72.4 | −16.7 |
| Larger dots | 4.0 | 21.3 | −2.3 | 4.3 | 39.5 | 2.8 |
| Sparser dots | 12.5 | 34.9 | −9.8 | 11.7 | 36.3 | −7.2 |

The last row fails a spatial check. Suppressing existing dots can lower
error without adding the new ones. On the red/white controls count a
pixel as white when its minimum RGB channel is at least 140. Measure
only pixels changing from plain fabric to white in the analytical masks.
For enlargement the local maps fill 30.3% and 59.9% of this region
versus 99.4% and 99.9% in the decoded targets. For lower density the
maps fill only 0.06% and 0.05% versus 99.7% and 99.9%. Repeating at
thresholds 120 and 160 keeps both density results below 0.2%.
This is an exploratory check added after inspecting the images.

The generated dress turns patchy purple instead of clean blue. The
distant bag and dress have no packed cell in common. Changing the fabric
with the local map still changes 3,043/4,458 bag pixels in Qwen and
4,458/4,458 in Ideogram. Mean absolute RGB changes are 0.51 and 9.97
out of 255 against the unedited decodes. All reported metrics use RGB,
dropping the Qwen alpha channel. The local energy can propagate through
the decoder. This test does not isolate which operation carries it.

## Click replay

Run two short generic questions on the same prior SAM grid masks with
the mean exterior fill and a 36-pixel margin clipped to the frame.
The first question returns “Red polka dot dress” on all eight dress
clicks. Asking explicitly for the base color and the color and shape
of any pattern yields “Red dress with white polka dots.” on all eight,
“Teal Bag” on 009 and “Wooden hanger” on 010. The wall 011 abstains
before inference. All original short answers repeated exactly. Eight
dress clicks share three distinct inputs, with five unique captioned
inputs overall. The second question was designed after inspecting the
first results. Test on other objects before promoting a default.

## Attention controls

The six self-patches were bit exact. All 32 changed and shuffled
activations passed the prefix, injection and next-residual checks.
On both silhouettes the calibrated shift beat its specific shuffle for
all factors, including one density intervention that moved away from
the target less than its shuffle did. Mean clean-latent distance gains
in percent were small.

| Site | Fabric | Ink | Larger dots | Sparser dots |
| --- | ---: | ---: | ---: | ---: |
| Qwen 18 | 1.867 | 0.920 | 0.180 | 0.192 |
| Ideogram 0 for colors, 5 for geometry | 1.435 | 0.105 | 0.019 | 0.011 |

A single permutation per case is a sanity check, not a significance
test. A shift in one attention output on one evaluation is a different
experiment from directly changing the clean VAE representation. No
multi-step edit was tested. Next test a spatial transport of the pattern
with an explicit phase and spacing, checking new, retained and removed
locations separately. Preserve a background-only control on a distant
object through the full decoder.

## Reproduce

Start with a fresh absolute OUT and the prior click experiment as PRE,
including generation, regions, grid and stimuli. Set py, vl, VL, BASE,
SDKROOT, flags and model paths as in the [previous run](scene_fabric_probe.md#reproduction).
Use the same Metal settings, including the wide VAE tile, Qwen Q4,
Ideogram NF4 and the matching VAE packages. Allow about 20 GiB of scratch
space for traces. The experiment runs locally.

```bash
set -eu
export PYTHONPATH="$PWD/scripts" PYTHONDONTWRITEBYTECODE=1
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
mkdir -p "$OUT"
"$vl" scripts/scene_region_recheck.py --checkpoint "$VL" --source "$PRE" --out "$OUT/bag"
"$vl" scripts/scene_region_recheck.py --checkpoint "$VL" --source "$PRE" --out "$OUT/bag" --click-check
"$py" scripts/scene_region_recheck_gallery.py --source "$PRE" --out "$OUT/bag"
"$py" scripts/scene_dot_probe.py fixtures "$OUT" "$PRE"
crystal build --release scripts/scene_fabric_decode.cr --link-flags="$flags" -o "$OUT/decode"
for k in qwen ideo; do
  model=qwen_image21
  if [ "$k" = ideo ]; then model=ideogram46; fi
  crystal build --release -Dscene_pivot_trace "scripts/${model}_scene_response.cr" --link-flags="$flags" -o "$OUT/$k-probe"
  "$py" scripts/scene_dot_probe.py encode "$OUT" "$BASE" "$k"
  "$py" scripts/scene_dot_read.py "$OUT" "$k" encoding
  "$py" scripts/scene_dot_probe.py trace "$OUT" "$BASE" "$k"
  "$py" scripts/scene_dot_read.py "$OUT" "$k" attention
  for stage in emit decode report; do
    "$py" scripts/scene_dot_transfer.py "$OUT" "$k" "$stage"
  done
  "$py" scripts/scene_dot_patch.py "$OUT" "$k" "$BASE"
done
"$py" scripts/scene_dot_gallery.py "$OUT" "$PRE"
for pattern in 'scene_dot*_spec.py' 'scene_region*_spec.py' 'scene_fabric*_spec.py' 'scene_pivot*_spec.py'; do
  "$py" -m unittest discover -s spec -p "$pattern"
done
```

Open OUT/index.html to inspect all 24 combinations. The gallery reads
retained PNGs and JSON only. To rerun interventions regenerate the
temporary traces. Recalibrate after changing the checkpoint, VAE,
conditioning, noise schedule, sites, sampler, pooling or design.
