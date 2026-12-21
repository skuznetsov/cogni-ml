# Click-conditioned motion fields

[Scene Lab](latent_scene_memory.md#native-qwen-4-vision-and-palm-conditioned-localization)
needs a response to a drag even when an object has no named joints. This
offline experiment keeps the Studio rig unchanged. A single network handles
all four motion families. Its input consists of a frozen Qwen 4 Vision block
5 feature map, a point and a drag vector. It gets no class, target mask,
joint coordinates, reference flow or target image at inference.

## What was learned

The [readout](../scripts/qwen4_drag_field.py) is a three-resolution U-Net
with 154,899 trainable parameters. For each source cell it predicts a soft
mobile mask and five two-dimensional response coefficients. One click
caches the gated coefficients (40 KiB in FP32). Each pointer motion evaluates
the basis `[dx, dy, dx²/64, dx·dy/64, dy²/64]` in pixel units. A zero drag
always gives a zero field. Recompute coefficients when the point, source
features or network changes. This local quadratic approximation has no
hard constraint on link lengths, pivot positions or material elasticity.

The [renderer](../scripts/qwen4_drag_scenes.py) gives four gestures per
512 × 512 source. It samples forward vectors on a 32 × 32 grid with 16 px
spacing. Training used 576 sources, validation 72 and testing 96. Each
family contributed three training silhouettes and three different test
silhouettes. Test frames use new poses and colors with the same renderer
and response laws. The designated points are on the object. Each pair
shares a point and varies direction with lengths from 40 to 80 px. Chains
use the tip for all four. The first click on other objects is near a
preferred location, the second pair can use a different click.

- Rigid targets translate with the requested displacement.
- Hinges use angular projection around a visible fixed base.
- Chains use fixed-root FABRIK with 16 iterations or reach saturation.
  Training uses four links and testing uses five.
- Cloth uses smooth radial displacement attenuated at two visible pins.
  This models a pinned sheet without simulating folds or self-contact.

Native Crystal and Metal compute Qwen features through zero-based block 5.
Both variants center and normalize patch vectors per frame. A projects to
24 principal components fitted on training tokens only and adds four local
cosines. B uses 28 neighborhood cosines instead. B was motivated by A's
transfer failure, so the comparison on the shared cases is exploratory.
Both runs used AdamW on MPS, 36 epochs, seed 1926 and batch size 32 pairs.
Selection used only validation mean mobile error plus half the anchor
error and twice the background error, with absent anchors contributing
zero. A selected epoch 34 and B epoch 35. The same criterion chose a 48 px
Gaussian width from 12 candidates. Ground-truth masks supervise training
and define evaluation regions.

## What transferred

The primary number is the mean Euclidean error in pixels over mobile cells
for each gesture, then the mean over gestures. This includes mobile cells
that happen to move very little. Anchor and background drift are reported
separately. All 384 test gestures count, including failures.

| New shapes | A | B | Gaussian | Zero motion | A, other image | A, exact mobile mask |
|---|---:|---:|---:|---:|---:|---:|
| Rigid | 3.98 | 10.94 | 38.83 | 58.59 | 31.18 | 3.49 |
| Hinge | 11.73 | 19.05 | 33.00 | 36.68 | 38.01 | 11.61 |
| Chain | 19.97 | 19.85 | 17.55 | 26.98 | 25.51 | 20.09 |
| Cloth | 4.15 | 5.72 | 16.38 | 33.70 | 16.75 | 4.12 |
| Overall | 9.96 | 13.89 | 26.44 | 38.99 | 27.86 | 9.83 |

Replacing the image with another in the same category preserves the
point and drag. Swapping the two click pairs on the actual frame increases
A's hinge error to 19.43 and cloth error to 16.00. This control is identical
on chains and has little effect on translation. A's average drift was
0.29 px on background cells and 0.71 px on anchors of anchored objects.
Its 95th percentile gesture error was 26.61 px. Even an exact mask did
not rescue chain motion. Check topology, joint constraints and nonlinear
reach saturation separately before using these fields for editing.

### Scene Lab challenge

The optional [transfer reader](../scripts/qwen4_drag_transfer.py) uses
42 correlated VAE renders of 21 arrangements, including overlapping objects.
It tests a hypothetical rigid drag of a **visible** figurine, printed panel
or shutter. SLM1/SLM2 ownership above 50% defines the reference. Four
separated clicks come from cells with at least 90% ownership. Fully hidden
objects are excluded. The 328 gestures cover 82 visible targets from a few
cutouts. They provide no measured physical motion or hidden surface truth.

| Visible target | Gestures | A | B | Gaussian |
|---|---:|---:|---:|---:|
| Figurine | 152 | 55.95 | 45.32 | 33.13 |
| Panel | 160 | 55.83 | 49.71 | 45.23 |
| Shutter | 16 | 55.48 | 23.78 | 46.18 |
| Overall | 328 | 55.87 | 46.41 | 39.67 |

Zero motion scores 56.00. Thresholding the mobile mask at 0.5 gives A
mean intersection over union of 0.8915 on the synthetic test and 0.0003
here. B reaches 0.7867 and 0.2674, with transfer background drift of 1.73 px.
Giving both readouts the true mobile region while retaining their predicted
response gives 55.34 and 41.52 px. Both region assignment and motion need
work. A pure rigid translation using the true mask is exact by construction.
Keep the candidate editable and test multiple similar objects, varied
materials, independent motion and held-out mechanisms before auto-application.

## Timing and replay

Apple M2 Max, PyTorch 2.6.0, NumPy 1.26.4 and OpenCV 4.12.0. The native
load took 756 ms once. The first four frames and 16 readout calls were
warm-ups. The table uses the confirmation run for A. Times are separate
stages, measured in milliseconds. GPU time is included in the first row.

| Stage | N | Minimum | Median | p95 |
|---|---:|---:|---:|---:|
| Native PNG through block 5 | 740 | 52.97 | 56.73 | 62.60 |
| GPU portion | 740 | 38.37 | 38.86 | 43.76 |
| A projection, resident raw tokens | 740 | 2.81 | 3.28 | 3.80 |
| New click and first field, cached features | 384 | 1.585 | 1.877 | 2.303 |
| New drag vector, cached click | 384 | 0.018 | 0.026 | 0.038 |

The last two rows use one PyTorch CPU thread. They exclude file handoff,
VAE rendering, browser work and display latency. B's median projection
was 9.52 ms. Repeating each fit with the same seed on this host reproduced
all selected state tensors and 384 held-out fields byte for byte per model.
There is no determinism claim across software or devices.

From the repository root, set MODEL to the Qwen4-35B-A3B MLX checkpoint,
RUN to a fresh absolute directory and py to the Python executable.
Use the existing Metal bridge build from the native vision instructions.
Allow about 4 GiB of scratch storage. Set TRANSFER only if both manifests
(`stress.json`, `requests.json`), their PNGs and adjacent SLM packets, and
`capture/<id>.layer5.f32` from the same encoder are available.

~~~sh
set -eu
export PYTHONPATH="$PWD/scripts" VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$py" -m unittest discover -s spec -p 'qwen4_drag*_spec.py'
mkdir -p "$RUN/relations"
link="-fuse-ld=/usr/bin/ld $PWD/build/bridge.o -framework Metal -framework Foundation -lc++"
crystal build --release examples/qwen4_vision.cr --link-flags="$link" -o "$RUN/vision"
train=scripts/qwen4_drag_train.py
"$py" "$train" "$RUN" prepare "$RUN/vision" "$MODEL"
for f in images.json labels.npz taps vision.jsonl; do
  ln -s "../$f" "$RUN/relations/$f"
done
"$py" "$train" "$RUN" project
"$py" "$train" "$RUN/relations" project --relations
for out in "$RUN" "$RUN/relations"; do
  "$py" "$train" "$out" fit
  if [ -n "${TRANSFER:-}" ]; then
    "$py" scripts/qwen4_drag_eval.py "$out" --transfer "$TRANSFER"
  else
    "$py" scripts/qwen4_drag_eval.py "$out"
  fi
  "$py" scripts/qwen4_drag_gallery.py "$out/gallery.json" "$out/gallery.html"
done
~~~

Inspect `results.json`, `history.json`, `test-results.npz` and the optional
`transfer-results.npz`. The offline gallery shows the first source per
template and two recorded gestures. Drag on the right to recompute the
predicted vectors from a fixed click. Reference metrics are hidden during
free dragging. Recheck after changing the render laws, feature ordering,
encoder weights, projection, split, teacher, device or runtime.
