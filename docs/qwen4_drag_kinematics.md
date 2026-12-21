# Predicting planar constraints from Qwen 4 Vision tokens

Offline successor to the [graph experiment](qwen4_drag_graph.md) at
`cd3291b8`. Studio rendering, on-disk scene packets and undo are unchanged.
The output is a displacement vector per source patch, in pixels of a 512 × 512
image. The experiment tests a single mechanism selected by a click. It does
not recover a 3D skeleton or a graph of arbitrary assemblies.

## What is learned

The frozen native Crystal/Metal vision prefix stops after block 5. Each of
the 32 × 32 nodes gets the previous 28 PCA/local channels and 28 relative
similarities. PCA stays fixed from the earlier training split. The
[288,841 parameter readout](../scripts/qwen4_drag_kin.py) exchanges
differences across learned undirected patch edges, then mixes values on
a complete graph of 64 coarse nodes. A click conditions this computation.
Before receiving the drag vector, it returns four class scores, soft
stationary/proximal/distal ownership, and six spatial heatmaps.

- Free motion translates the selected mass.
- A hinge rotates around a predicted pivot. Its rotation axis is implicitly
  normal to the image plane. No out-of-plane axis is measured.
- A rail predicts an unordered pair of center limits and a carriage center.
  The two modes are separated along their principal axis. The
  [solver](../scripts/qwen4_drag_kin_solver.py) projects onto the rail and
  clips travel at either end. Reversing the endpoints preserves the answer.
- A two-link arm predicts base, elbow and tip. Analytic inverse kinematics
  keeps link lengths, clamps unreachable requests and selects the elbow
  closest to its old position. The gesture moves the endpoint even when
  the click is near it. The final field blends both link motions by mass.

The network receives no category, source ownership, joint, target frame
or target flow at inference. Those labels enter training and diagnostics.
`BoundDrag` stores the inferred constraint for repeated absolute offsets
from one click. Rebind on click, frame, transform, encoder or checkpoint
changes. Zero drag always returns zero.

## Tests and controls

The original 72 mechanism rasters, four gestures per raster, source masks,
link IDs and reference fields were regenerated and compared exactly with
the saved arrays. With true geometry and ownership, the independent solver
matched all 288 reference fields within 0.000016 px maximum absolute
component error. Evaluation also checks the old 328 Studio gestures and
recomputes mobile error independently from saved fields. The additional
72 mechanisms use indices 1000–1023, unseen during the changes to training.
They test new parameters in the same three families.

The [training renderer](../scripts/qwen4_drag_kin_scenes.py) uses separate
seeds, shapes and materials. The first run used 768 training and 96 validation
sources. It learned the same motion laws used for evaluation, unlike the
previous graph. Mean mobile error fell to 13.94 px but the two-link arm
regressed to 24.26 px. Free motion was selected on 0/328 Studio requests.
The second run added 768 training and 96 validation sources with texture,
stationary clutter, varied pin appearance and paired independent tiles.
The changed mix and increased sample count are confounded. This was a
response to the first evaluation. No Studio image entered the fitting or
checkpoint selection data. There is no new independent Studio capture.

Both runs use AdamW on MPS for 28 epochs with batches of 48 clicks, two
clicks per scene and two random drags per click. The best validation
objective selects each checkpoint. It combines type cross-entropy, balanced
ownership, landmark negative log likelihood, flow error and link loss with
weights 0.6, 1, 0.75, 1 and 0.08. A matched control trains with the same
schedule and initialization but no graph messages. It still has spatial
convolutions. A separate output of the same joint network directly predicts
a quadratic displacement field gated by predicted mobile mass. This tests
using the solver instead of evaluating the direct head on identical tokens
and training data. Neither control establishes a universal architecture
advantage.

## Results on the original requests

All values below are mean endpoint error in source pixels, averaged within
the visible mobile region and then equally over gestures. Lower is better.
The primary seed was 1926. Graph and self-only validation selected epochs
27 and 24 respectively. The previous A and B fields were rechecked against
live checkpoints. B uses relative features only.

| Region | Drags | Old A | Old B | Direct head | GNN + solver | No messages + solver |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All mechanisms | 288 | 32.57 | 33.80 | 14.51 | 3.89 | 2.91 |
| Pivot | 96 | 25.91 | 25.33 | 13.82 | 1.82 | 1.49 |
| Slider | 96 | 51.45 | 54.64 | 8.16 | 2.56 | 0.57 |
| Arm | 96 | 20.35 | 21.43 | 21.54 | 7.29 | 6.67 |
| Ninja | 152 | 55.98 | 45.57 | 21.89 | 29.78 | 3.57 |
| Carton | 160 | 56.04 | 51.22 | 17.53 | 17.45 | 5.98 |
| Shutter | 16 | 54.34 | 29.78 | 35.65 | 40.15 | 21.00 |

The graph improved over A on 70/72 mechanism sources. It recognized
141/144 distinct clicks (282/288 requests, with two deltas per click).
All three mistakes were arms classified as rails. The matched self-only
model recognized all 144 clicks. Geometry is conditional on selecting
the right class. A rail's angle uses the absolute cosine to ignore sign.

| Mean error | Pivot | Rail angle | Carriage | Arm base | Elbow | Tip |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GNN | 1.99 px | 0.765° | 1.24 px | 2.44 px | 4.01 px | 8.14 px |
| No messages | 1.93 px | 0.368° | 0.75 px | 5.06 px | 6.04 px | 9.30 px |

The graph's p95 rail angle was 5.19°. Its p95 arm tip error was 18.84 px
on the 45 correctly typed clicks. Mean mechanism error with privileged
type only was 3.69 px, with true ownership only 2.85 px, and with true type
and landmarks but learned ownership 1.73 px. These interventions are
diagnostics and their effects do not add linearly.

The prior graph reproduced only 19/1,654 moving cell requests whose true
projection against the drag exceeded 4 px. The new graph reproduced
1,604 and the self-only control 1,615 at the same threshold. Mean off-rail
motion fell from 39.45 to 0.28 and 0.22 px. Fixed-anchor drift fell from
3.89 to 1.20 and 0.67 px. Even with the new graph, slider supports moved
3.51 px on average. No hard mask or ground-truth axis was used for prediction.

### Transfer to Studio

The 42 renders are two VAE versions of 21 correlated arrangements.
References move the visible ninja, carton or shutter as one rigid region.
These are hypothetical edit commands. No real joint, grip, hidden surface,
shadow or observed trajectory was scored. The graph chose free motion on
70/152 ninja requests and 120/160 carton requests. The self-only run chose
it on 322/328 requests overall. For the two VAEs separately, the primary
graph scored 30.10/29.47 px on the ninja and 17.98/16.92 px on the carton
(Qwen/Ideogram). The paired control scored 3.66/3.48 and 7.28/4.68 px.

A significant failure survives. On Studio requests the old A nearly
froze the scene and moved neighboring objects by only 0.16 px. The new
graph moved them by 5.03 px, the self-only model by 2.76 px. Predicting
free motion with the graph's existing ownership drops mobile error from
24.27 to 11.83 px but increases neighbor drift to 6.29 px. A perfect type
classifier alone would leave a selection problem. Keep this offline.

## Replication and latency

Changing initialization and shuffle to seed 1927 kept the augmented data,
gestures, objective and validation rule fixed. The extra 72 mechanisms were
held out from both training revisions. This check tests different geometry
and appearance under the same motion laws. Each pair below gives 1926 / 1927
mean mobile endpoint error in px. The old A column uses one fixed checkpoint.

| Set | Drags | Old A | Direct head | GNN + solver | No messages + solver |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original mechanisms | 288 | 32.57 | 14.51 / 16.36 | 3.89 / 3.68 | 2.91 / 2.86 |
| Additional mechanisms | 288 | 32.75 | 15.46 / 16.92 | 4.84 / 4.65 | 3.95 / 3.03 |
| All Studio commands | 328 | 55.93 | 20.43 / 6.07 | 24.27 / 2.53 | 5.59 / 2.20 |
| Ninja | 152 | 55.98 | 21.89 / 4.25 | 29.78 / 0.76 | 3.57 / 1.03 |
| Carton | 160 | 56.04 | 17.53 / 6.80 | 17.45 / 3.77 | 5.98 / 3.45 |
| Shutter | 16 | 54.34 | 35.65 / 15.97 | 40.15 / 6.93 | 21.00 / 0.71 |

In the repeat both learned variants classified all 144 mechanism clicks
correctly and chose free translation for all 328 Studio requests. Neighbor
drift still reached 5.35 px for the graph and 2.30 px without messages.
The repeat supports predicting parameters and solving the motion. It gives
no aggregate advantage to message passing. The ninja result is sensitive
to initialization and shuffle. Next isolate ownership on touching objects
and test visually ambiguous attachments before exposing this in Studio.

The [benchmark](../scripts/qwen4_drag_kin_bench.py) ran on M2 Max with
one CPU thread, batch one, four warmup sources and rotating model order.
For seed 1926 the click includes the first field using cached frame
features. Drag repeats the offset with cached click parameters. Fresh
head includes projection from raw vision tokens, frame preparation and
the first click. Times are in ms. Click lists min / median / p95. The
other two columns give medians.

| Set | Readout | Click | Drag | Fresh head |
| --- | --- | ---: | ---: | ---: |
| Mechanisms | Old A | 1.570 / 1.875 / 2.397 | 0.0173 | 5.514 |
| Mechanisms | GNN + solver | 1.887 / 2.273 / 2.960 | 0.0559 | 15.179 |
| Mechanisms | No messages + solver | 1.867 / 2.161 / 2.942 | 0.0565 | 15.056 |
| Studio | Old A | 1.601 / 1.792 / 2.119 | 0.0169 | 5.246 |
| Studio | GNN + solver | 1.919 / 2.166 / 2.486 | 0.0344 | 14.563 |
| Studio | No messages + solver | 1.807 / 2.035 / 2.347 | 0.0338 | 14.483 |

Median GNN click latency was 2.181 ms on the ninja and 2.147 ms on the
carton, up from 1.787 and 1.799. Repeating an offset gave identical
arrays. Batch-one predictions were checked against batched evaluation
with 0.02 px absolute and 0.0005 relative tolerances. Separately, warm
PNG loading plus the native vision prefix took 57.91 ms median on 1,724
augmented dataset frames. These timings exclude UI, VAE and rendering.

## Reproduction

Use the [prior run directories](qwen4_drag_graph.md#reproduce) RUN, GRAPH
and TRANSFER, the same native vision executable and MODEL, and a new KIN
directory. Keep all images, tensors, weights and galleries outside Git.
The replication uses two fixed initialization and shuffle seeds. Gesture
generation stays fixed across the matched fits.

~~~sh
set -eu
export PYTHONPATH="$PWD/scripts" VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$py" -m unittest discover -s spec -p 'qwen4_drag*_spec.py'
"$py" -m unittest discover -s spec -p 'qwen4_vision*_spec.py'
A="$KIN/crowded"
S="$KIN/seed1927"
"$py" scripts/qwen4_drag_kin_data.py "$RUN" "$GRAPH" "$KIN" "$VISION" "$MODEL"
"$py" scripts/qwen4_drag_kin_data.py "$RUN" "$GRAPH" "$A" "$VISION" "$MODEL" --augment
"$py" scripts/qwen4_drag_kin_train.py "$KIN"
"$py" scripts/qwen4_drag_kin_train.py "$A"
"$py" scripts/qwen4_drag_kin_train.py "$A" --seed 1927 --output "$S"
for run in "$KIN" "$A" "$S"; do
  "$py" scripts/qwen4_drag_kin_eval.py "$RUN" "$GRAPH" "$TRANSFER" "$run"
done
"$py" scripts/qwen4_drag_kin_holdout.py "$RUN" "$GRAPH" "$KIN/replication" \
  --extract "$VISION" "$MODEL" --runs "$KIN" "$A" "$S"
"$py" scripts/qwen4_drag_kin_bench.py "$RUN" "$GRAPH" "$TRANSFER" "$A"
"$py" scripts/qwen4_drag_kin_gallery.py "$A/gallery.json" "$A/gallery.html"
"$py" scripts/qwen4_drag_kin_gallery.py "$S/gallery.json" "$S/gallery.html"
~~~

Each run emits results.json, raw NPZ arrays and independent motion audits.
The gallery compares the same recorded offsets, with a switch for the
self-only control. It samples median, best and worst sources ranked by the
primary graph's mean across four gestures plus examples from each codec.
It displays gestures 0 and 2. Arrows are sampled for readability. All
scored cells contribute to the displayed error.
