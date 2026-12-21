# What a token graph learns about dragging

This is an offline experiment on top of the [drag-field baseline](qwen4_drag_fields.md)
at 5ab2bb3f. It does not change Studio selection, rendering or undo.
The operating question is whether explicitly passing messages helps predict
motion on new mechanisms. Accurate local edges alone would not establish that.

## Training and controls

- The [data job](../scripts/qwen4_drag_graph_data.py) checked all 744 source
  rasters and all five original target arrays against the regenerated corpus.
  The only additional supervision was the part owner at each of 32 × 32
  source cell centers. There were 576 training frames and 72 validation frames,
  four drags each. No test or transfer frame entered fitting or model selection.
- The native Crystal and Metal encoder stops after Qwen 4 Vision block 5.
  A uses the original 24 training PCA features and four neighbor similarities.
  B uses 28 relative similarities. Both read the same frozen tokens. Inputs
  are the source representation, click and drag. No class, owner, joint,
  anchor, target frame or flow is passed to the predictor.
- The [hybrid graph network](../scripts/qwen4_drag_graph.py) has 172,565
  parameters versus 154,899 in the U-Net. A per-frame branch predicts
  right/down edge logits. At full resolution each click-conditioned node
  receives the sum of four weighted neighbor differences divided by four,
  plus a learned update. The same probability is used in each direction.
  At 8 × 8, attention exchanges learned values on a complete 64-node graph.
  The coarse affinities have no physical labels. A convolutional decoder
  returns the same gated, quadratic drag response as the U-Net.
- The original objective is augmented by 0.06 times a balanced edge loss.
  A positive edge connects two mobile cells of the same part. A negative
  crosses into another part, an anchor or background. Cuts between two
  different moving links get an extra half weight. Background-only and
  off-grid pairs do not contribute. The graph describes common membership,
  without explicit hinge types, axes, constraints or invisible connections.
- Every graph run has a separately trained control with the same initialization,
  data order, edge loss and schedule. It zeros local differences and passes
  each coarse node its own value. Ordinary convolutions still share spatial
  information. The edge branch then has no path into the motion prediction.
  Replacing learned edges by ones or turning messages off only after training
  is a different, distribution-shifting intervention.
- Each run used MPS, AdamW, batch 32 paired clicks and 36 epochs. Selection
  minimizes validation mobile error + 0.5 × anchor drift + 2 × background drift.
  Seed 1926 was fixed for the primary comparisons. Two additional paired A
  runs test sensitivity to initialization and data order. The previous U-Net
  predictions were recomputed and checked for exact array equality on the
  synthetic and transfer sets in both representations.

## Witnesses

The four old classes use 96 held-out frames with new silhouettes and the
same laws. The [new mechanisms](../scripts/qwen4_drag_mechanisms.py) add
24 sources per class. A bar rotates about an interior pivot. A carriage is
constrained to a rail with stops. A two-link arm uses analytic endpoint IK
and the nearest initial elbow branch. This last case shares the endpoint
task with training chains. Both IK teachers use an endpoint command even
when a sampled click is near the tip. All are synthetic planar tests.

The 42 distinct Scene Lab renders cover 21 correlated arrangements through
the two VAEs. They provide 38 visible ninja targets, 40 printed carton
panels and four shutters. A target cell has more than 50% visible ownership,
and clicks use at least 90%. The reference moves the visible region as
one rigid piece. This is a counterfactual editing command, with no measured
motion, hidden surface identity, anatomy, camera motion or shadow labels.
The same underlying cutouts recur. Testing another material, capture session
or articulated action requires new evidence.

Motion error is Euclidean endpoint error in source pixels at 512 × 512,
averaged within each moving region and then over gestures. Anchor and
background drift are measured separately. Other-object drift counts the
other visible labeled targets of that frame, where present. Local link
accuracy is the mean of sensitivity and specificity pooled over scored
edges at probability 0.5. The cosine baseline uses a validation threshold
of 0.55. A separate flood test thresholds the **whole** predicted grid
without an object mask. Validation chose thresholds 0.55 for cosine,
0.45 for A and 0.725 for B to maximize click-component IoU against all
visible cells of the clicked part. Even true local links can lose islands
behind anchors or occluders. Moving a whole component rigidly is only a
diagnostic. It can spill onto unsupervised background.

## Results on Apple M2 Max

Primary seed, errors in pixels. The self column uses the retrained A control.
Gaussian uses the prior validation-selected width of 48 px.

| Source | Gestures | U-Net A | Graph A | Self A | U-Net B | Graph B | Gaussian |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Held-out silhouettes | 384 | 9.96 | 10.86 | 10.62 | 13.89 | 12.93 | 26.44 |
| New mechanisms | 288 | 32.16 | 32.57 | 31.71 | 32.80 | 33.80 | 28.71 |
| Interior pivot | 96 | 24.69 | 25.91 | 25.56 | 26.43 | 25.33 | 27.65 |
| Carriage | 96 | 51.99 | 51.45 | 48.45 | 50.56 | 54.64 | 35.73 |
| Two-link arm | 96 | 19.79 | 20.35 | 21.13 | 21.41 | 21.43 | 22.77 |
| Ninja proxy | 152 | 55.95 | 55.98 | 55.74 | 45.32 | 45.57 | 33.13 |
| Carton proxy | 160 | 55.83 | 56.04 | 55.85 | 49.71 | 51.22 | 45.23 |
| All Studio proxies | 328 | 55.87 | 55.93 | 55.80 | 46.41 | 47.56 | 39.67 |

Across seeds 1926, 1927 and 1928, graph A minus self A was +0.86,
+0.80 and +2.02 px on mechanisms (means 33.35 vs 32.12). The graph
also lost on held-out silhouettes for all three pairs. Removing messages
from the already trained graph A worsened the primary mechanism result
to 34.57 px. That shows the fitted network uses them, while retraining
shows no consistent benefit from adding them. Replacing its input with
another source in the same class changed mechanism error only to 32.77,
compared with 10.86 to 27.95 on known laws. Gaussian drifted 2.56 px on
mechanism backgrounds against 0.19 px for graph A, whose anchor drift
was 3.89 px. Doing nothing scored 32.86 px on mechanisms and 56 px on
Studio transfers.

| Source | Balanced links, cosine / A / B | Click IoU, cosine / A / B | IoU with true local links |
| --- | --- | --- | ---: |
| Held-out silhouettes | .808 / .971 / .930 | .525 / .844 / .763 | .936 |
| Mechanisms | .704 / .941 / .844 | .365 / .674 / .600 | .847 |
| Interior pivot | .698 / .952 / .841 | .240 / .464 / .412 | .541 |
| Carriage | .766 / .967 / .918 | .666 / .962 / .875 | 1.000 |
| Two-link arm | .645 / .900 / .812 | .188 / .596 / .513 | 1.000 |
| Ninja proxy | .700 / .601 / .706 | .259 / .048 / .209 | .986 |
| Carton proxy | .709 / .526 / .724 | .080 / .015 / .146 | 1.000 |

The [independent audit](../scripts/qwen4_drag_graph_audit.py) rebuilds
the scored edges from part ownership and checks the saved motion fields.
Three counterexamples determine the decision.

1. A detected only 10/52 and B 16/52 cuts between different mobile links
   on the two-link arm. Most edge decisions involve easier boundaries.
   On the bar, 1,654 cell-gesture pairs required more than 4 px against
   the drag direction. Only 19 A predictions and 97 U-Net A predictions
   crossed the same negative threshold. These are correlated cell counts.
2. Despite high carriage IoU, the mean absolute cross-rail component was
   39.45 px. Projecting A onto a privileged axis inferred from the longest
   **reference** displacement lowered its error to 25.61 px. This probe
   does not predict the axis from visual tokens.
   Across all mechanisms, replacing A's soft gate by true membership still
   scored 32.83 px. An explicit constraint can matter even with good masks.
3. Translating B's entire connected component reduced ninja error to
   13.82 px but moved the background by 30.40 and the other labeled
   objects by 15.33 px. Graph B's ordinary field moved those other objects
   by 2.66 px versus 10.28 for U-Net B. Its near-equal ninja error alone
   would hide this trade-off. For the carton, the B component moved the
   background by 12.97 px. Keep automatic manipulation disabled.

## Latency

The native resident prefix took 54.50 / 55.83 / 58.13 ms (minimum,
median, p95) for PNG input through block 5 on 68 new mechanism frames
after four warmups. Model load was separate. The CPU benchmark alternated
four models on one PyTorch thread. Times below are milliseconds for a
new click and first field on a cached frame, with four warmup sources.
No Studio I/O, display, denoise or VAE rendering was timed.

| Input | U-Net A | Graph A | U-Net B | Graph B |
| --- | --- | --- | --- | --- |
| 288 mechanism requests | 1.51 / 2.49 / 3.73 | 1.60 / 3.09 / 4.18 | 1.58 / 2.55 / 3.95 | 1.66 / 3.05 / 4.07 |
| 328 Studio requests | 1.48 / 1.89 / 3.31 | 1.64 / 2.26 / 3.94 | 1.37 / 2.16 / 3.50 | 1.54 / 2.23 / 3.76 |

For A on mechanisms, median CPU projection, graph preparation and first
field together took 8.04 ms from resident raw tokens versus 6.82 for the
U-Net. A further drag at the cached click took 0.019 ms for either model.
On Studio renders graph A's median click cost was 2.49 ms for ninja and
2.15 for carton. Host load was uncontrolled. Prefix and readout were
timed independently. Invalidate the frame cache on source, transform,
encoder or head changes and invalidate the coefficients on click changes.

Next test a typed part graph with predicted axes and pivots plus a small
constraint solver. Include lookalikes with different attachments, visible
motion cues and an ambiguous case requiring abstention. Require improvement
on new mechanisms, opposite-side motion and neighbor drift before a UI trial.
Repeat these results after changes to the corpus, labels, token order,
representation, checkpoint, solver, hardware or runtime.

## Reproduce

Prepare both prior [baseline runs](qwen4_drag_fields.md) including the
transfer artifacts. Use their paths as RUN, TRANSFER, MODEL and py.
GRAPH is a fresh output directory. Checkpoints and arrays stay outside Git.

~~~sh
set -eu
export PYTHONPATH="$PWD/scripts" VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$py" -m unittest discover -s spec -p 'qwen4_drag*_spec.py'
"$py" scripts/qwen4_drag_graph_data.py "$RUN" "$GRAPH" "$RUN/vision" "$MODEL"
"$py" scripts/qwen4_drag_graph_train.py "$RUN" "$GRAPH"
for seed in 1927 1928; do
  "$py" scripts/qwen4_drag_graph_train.py "$RUN" "$GRAPH" \
    --seed "$seed" --prefix "s${seed}_" --variants graph self
done
"$py" scripts/qwen4_drag_graph_eval.py "$RUN" "$GRAPH" "$TRANSFER" --repeat 1927 1928
"$py" scripts/qwen4_drag_graph_audit.py "$GRAPH/test.npz" "$GRAPH/mechanisms.npz" \
  "$GRAPH/transfer.npz" > "$GRAPH/audit.json"
"$py" scripts/qwen4_drag_graph_gallery.py "$GRAPH/gallery.json" "$GRAPH/gallery.html"
~~~

Inspect results.json for the exact split, seed, drift, timing and baseline
comparisons. The offline gallery shows the first two sources per synthetic
category and first target per codec for each Studio category, with the
first two drags per source. It draws recorded fields on the source images.
The edge overlay uses only scored links. The B component field uses the
entire predicted grid including unscored regions.
