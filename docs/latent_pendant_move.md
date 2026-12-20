# Moving one pendant through another in VAE space

On 2026-12-20 the native M2 Max decodes showed that foreground priority
substantially reduced the hidden diamond's influence. Ideogram passed
the combined hidden-detail and front-color test in 8/8 placements.
Qwen passed in 2/8. Neither preserved the entire background byte for byte.
This is a controlled experiment following [the shared scene basis](latent_composition_svd.md).
It changes no Studio default.

## Inputs and falsifiers

The [fixture generator](../examples/qwen_image21_composition_pairs.cr)
keeps teal A fixed and moves red B left by 64 pixels, from a 42 px gap
to 22 px overlap. Every scene is opaque and 192 × 192, with no shadows
or reflections. The two depth orders use the same source latents.
A-front (ab) hides the blue diamond on B. B-front (ba) exposes it.

We fit on 32 training designs at two heights (0 and +32 px), each
with and without a 61-pixel blue mark. Test uses four different designs
with changed contours, holes and engraving, two flat and two textured
backgrounds, at two heights (0 and +48 px). The eight test A-front images
match the previous novel and shifted overlap fixtures byte for byte.
The first four anchors recur in training. The eight placements are related,
not independent samples from a population.

Removing only the 85-pixel test diamond leaves exactly the same raw
A-front target and changes exactly 85 pixels in the B-front target.
Each prediction uses one isolated B input, A, the empty plane, two source
silhouettes, positions and the order. The source-only stage never opens
the other twin for that prediction. The full initial frame, joint targets
and diamond mask are evaluation data. No isolated B at its destination
is encoded. There is no denoising or pixel compositing in the move.

The [experiment](../scripts/qwen_image21_pendant_move.py) subtracts the
plane, translates only B's field by four packed cells without wrap and
evaluates four stages. Each VAE and order has a separate fit.

1. Add the translated B residual to A.
2. Use visibility from the silhouettes to weight the object fields.
3. Predict corrections in two 9 × 9 windows centered on the pendants.
   Each uses 32 uncentered SVD modes. Ridge regression (0.03) predicts
   coefficients from normalized object residuals, the plane, subcell
   silhouette coverage and an intercept. Blend the two corrections by
   visible coverage and extend them through one neighboring cell.
4. Apply 16 separate scene-coordinate modes outside that support. This
   head cannot directly write to the inner cells. The decoder can still
   change their pixels through context.

The first policy, **hard**, uses normalized visible areas, returns to the
plane in empty tiles and fits masked residuals. Colored, partially
transparent artifacts at the edges of the t00 Qwen result prompted
**smooth**. It uses A as the background state, mixes B according to
twice the visible coverage plus a one-cell Gaussian blur, with 0.08
regularization in the denominator, and fits uncut residual fields.
These two changes were tested together. **Priority** keeps the smooth
fit procedure and attenuates the rear weight by the squared uncovered
fraction of the foreground in cells containing real overlap, giving the
balance to the front. All policies refit the same ranks. Smooth and
priority were exploratory follow-ups on the same eight placements.

## Does the blue mark leak through?

All RGB errors are mean absolute channel differences in levels from 0
to 255, reported as medians of per-scene measurements. The target is the
native decode of the correct joint encoding unless otherwise indicated.
Use the visible native difference between marked and plain B-front
decodes as the reference signal on the diamond. Its mean absolute value
must exceed 20 in every case. Hidden response is the mean absolute
predicted change when toggling the diamond behind A, divided by that
reference amplitude. Visible gain projects the B-front change onto the
reference difference, divided by its squared norm. Gain can exceed one.

The screen set before primary scoring requires hidden response ≤10%
**and** A-front RGB error ≤5 over the mark. Visible gain must reach
50% as a positive control. Deleting every mark would fail this control.

| VAE | Policy | Hidden response | Front error at mark | Hidden passes | Visible gain | Visible passes |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen | Hard | 15.69% | 14.08 | 0/8 | 88.86% | 8/8 |
| Qwen | Smooth | 16.78% | 15.23 | 0/8 | 82.13% | 8/8 |
| Qwen | Priority | 4.51% | 7.44 | 2/8 | 96.02% | 8/8 |
| Ideogram | Hard | 10.07% | 7.55 | 2/8 | 98.30% | 8/8 |
| Ideogram | Smooth | 13.43% | 10.20 | 2/8 | 95.72% | 8/8 |
| Ideogram | Priority | 1.15% | 2.56 | 8/8 | 100.82% | 8/8 |

Priority cleared the leakage threshold in all 16 hidden cases. The
failed Qwen cases missed the front-color threshold. Only n00 and t00
passed both there. Even on t00, changing the hidden input still changed
the decoded pixels. The median hidden response is not a fraction of
visible area or a guarantee of perfect occlusion.

## Where the background changes

Medians below use both orders, 16 cases per VAE. Object and background
are complementary exact final masks. Vacated pixels were occupied by B
at the start and are empty at the end. Remote pixels lie outside the
union of all occupied packed cells plus an eight-neighbor ring.

| VAE | Priority stage | Frame | Objects | Background | Vacated | Remote |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen | Sum | 8.295 | 53.486 | 2.409 | 0.963 | 0.441 |
| Qwen | Depth | 3.476 | 24.417 | 0.702 | 0.473 | 0.117 |
| Qwen | Object SVD | 1.957 | 11.280 | 0.705 | 1.133 | 0.308 |
| Qwen | Plus global | 1.690 | 11.094 | 0.466 | 0.246 | 0.090 |
| Ideogram | Sum | 6.245 | 42.146 | 1.497 | 1.012 | 0.977 |
| Ideogram | Depth | 3.035 | 14.799 | 1.522 | 1.260 | 1.191 |
| Ideogram | Object SVD | 1.610 | 6.438 | 0.890 | 0.859 | 0.812 |
| Ideogram | Plus global | 1.085 | 6.410 | 0.375 | 0.305 | 0.265 |

The global head improved frame and background error over object SVD
in 32/32 comparisons. Ideogram object error increased for n03 and t03
with A in front, and vacated error increased on t00 in that order.
Priority traded some background fidelity for occlusion. Smooth alone
had final background MAE 0.447 and 0.348 for Qwen and Ideogram.

- Against the original raw plane the final background error was 0.617
  and 0.897. The joint codec round trips gave 0.335 and 1.032.
- Comparing directly to the native **initial** frame outside both
  endpoints and A, only 54.5% and 33.0% of RGBA pixels matched exactly
  in median. MAE was 0.641 and 0.542. Even the joint target decodes
  changed this region (0.275 and 0.472). No comparison was byte-exact.
- In a post-hoc edge check, all 32 maximum background RGB errors were
  one pixel or a diagonal neighbor from the silhouette. Within 3 px,
  median MAE was 7.39 and 2.94, beyond 3 px it was 0.26 and 0.30.
  The worst single-channel errors reached 145 and 109 at the edge,
  versus just 3 and 2 in the vacated region.
- Qwen alpha reached 110 on t02 with B in front despite opaque inputs.
  The corresponding joint VAE round trip already reached 114, so this
  opacity problem also exists in the native reference. Ideogram emits
  RGB and the codec supplies alpha 255. The fixed
  pendant stays in place, but its texture and rim can change.

The next discriminating test is a correction for mixed cells learned
through the frozen decoder with separate visibility, boundary and
opacity losses. Freeze these settings and test fresh offsets, widths
and unseen markings before adopting a policy. This experiment assumes
pre-separated layers, a known plane and depth. It does not establish
single-photo extraction, subcell motion or generalization to other VAEs.

## Reproduce

Use Bash on macOS at the repository root with the Metal bridge built,
QWEN_VAE and IDEOGRAM_VAE pointing to the respective model directories,
and Python with NumPy, SciPy, Pillow and pytest. Use fresh output paths.

```bash
set -euo pipefail
out="$(mktemp -d)"
export COGNI_IMAGE_VAE_CONV_CONTIGUOUS=1 COGNI_IMAGE_VAE_IMPLICIT_MMA=1
export COGNI_IMAGE_VAE_IMPLICIT_MMA_WIDE=1
export VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2
crystal build examples/qwen_image21_composition_pairs.cr \
  --link-flags="-fuse-ld=/usr/bin/ld" -o "$out/pairs"
crystal build --release examples/qwen_image21_relight_codec.cr \
  --link-flags="-fuse-ld=/usr/bin/ld $PWD/build/bridge.o -framework Metal -framework Foundation -lc++" \
  -o "$out/codec"
py=scripts/qwen_image21_pendant_move.py
for split in train test; do
  "$out/pairs" "move_$split" "$out/$split/data"
  for model in qwen ideogram; do
    weights="$QWEN_VAE"
    if [ "$model" = ideogram ]; then weights="$IDEOGRAM_VAE"; fi
    frames="$out/$split/data/frames"
    files=("$frames/"*_{bg,a,b0,b0plain,ab,ba,baplain}.png)
    if [ "$split" = test ]; then files+=("$frames/"*_start.png); fi
    "$out/codec" encode "$model" "$weights" 192 "$out/$split/$model/z" "${files[@]}"
  done
done
for policy in hard smooth priority; do
  root="$out/$policy"
  for split in train test; do
    mkdir -p "$root/$split"
    ln -s "$out/$split/data" "$root/$split/data"
    for model in qwen ideogram; do
      mkdir "$root/$split/$model"
      ln -s "$out/$split/$model/z" "$root/$split/$model/z"
    done
  done
  for model in qwen ideogram; do
    weights="$QWEN_VAE"
    if [ "$model" = ideogram ]; then weights="$IDEOGRAM_VAE"; fi
    python3 "$py" fit "$root" "$model" --variant "$policy"
    python3 "$py" predict "$root" "$model"
    d="$root/test/$model"
    "$out/codec" decode "$model" "$weights" 192 "$d/png" \
      "$d/z/"*_{start,ab,ba,baplain}.f32 "$d/latent/"*.f32
    python3 "$py" score "$root" "$model"
  done
done
python3 -m pytest -q -p no:cacheprovider spec/qwen_image21_{phase,pose,composition,pendant}*_spec.py
```

Local evidence lives in scene-response/phase-v17. Each policy and
model has fit metadata, a locked hash map of 112 predicted tensors
and per-case score.json. The original run reused identical sum and
reference decodes across policies. The final replay refit from scratch
with only the source masks, metadata and four isolated source tensors
per test pair. All 672 predicted tensors matched byte for byte. Restoring
the targets reproduced all prior scores. The 16 native A-front controls
matched the previous latent and PNG bytes. All 48 sampled repeat decodes
matched. A separate byte-domain scorer agreed on frame, mark, background,
vacated areas and final toggle metrics. Retest after changing the codec,
grid, depth assumptions, geometry, training split or masks.
