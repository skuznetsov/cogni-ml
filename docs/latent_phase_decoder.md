# Decoder supervision for subtoken motion

Offline continuation of [the 192 px pendant experiment](latent_subtoken_transport.md)
at `21d65fb6`. The same 30 axial offsets (+1 to +15 px on each axis) are
repeated observations of one synthetic object, on a uniform plane under
fixed lighting. Nine other moves are controls. Neither the transfer heads
nor the experimental solver are enabled in Studio.

## Matched training

[Fine-tuning](../scripts/qwen_image21_phase_tune.py) starts from the two
selected heads for each codec. Each axis uses three positive and three
negative pairs from each of the same 72 training identities. The signed
schedule excludes exact native strides. For each arm we run the same 216
AdamW updates per axis with batch 2, seed 1061, LR .00012 decaying to 15%
and weight decay .001. The last step is fixed. No test-based selection.
The validation loss uses one pair of each sign per axis from each of the
eight separate calibration identities. The pendant never enters training.

Both arms minimize standardized latent MSE in the interior plus .05 times
full-frame MSE. The control measures the effect of continuing optimization
with this border term. The decoder arm adds 1.5 times a rendering loss
through the existing frozen MLX VAEs. Unnormalize, undo the Y transpose
and repack the physical 8 px lattice for Ideogram before decoding. The
loss matches raw calibration RGB with separate plane and chroma-weighted
foreground terms, plus signed differences at 1 and 3 px on both axes.
Only the small transport weights are updated. RGB labels never enter the
predictor. There is no diffusion pass, encoder feedback or pixel compositing.

The differentiation preflight compares MLX to a native Metal decode on
calibration frame c000_0 and checks the gradient against a central
finite difference with c000_1 supervision. The MAEs were .000845 for
Qwen and .000932 for Ideogram in unit RGB. Numerical/analytic derivatives
were 1.000035 and .999699. Both decoder objectives fell on calibration
validation, from .491/.494 to .418/.420 for Qwen X/Y and .280/.287 to
.265/.274 for Ideogram. Objective values across arms are not comparable.

## Native held-out evaluation

Both models predict from source tokens and the displacement only. Predictions
are hashed before scoring. All candidates use the same native Crystal/Metal
decoder, [color and engraving thresholds](../scripts/qwen_image21_phase_score.py)
and previously rendered targets. Every decoded true target passes both gates.
RGB MAE is relative to that codec's target round trip. Stripe gain is signed
contrast relative to the original engraving. A smaller error can coincide
with losing the pattern. The mark test requires all three colors, no
spurious components, at most 3 px center error, IoU at least .55 per
color, and mark and object MAE at most .08. The stripe test requires
gain in [.5, 1.5] and stripe MAE at most .08. Counts are out of 30.

| Codec and treatment | Mark MAE | Object MAE | Stripe MAE | Gain | Marks | Engraving | Joint |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen parent | .14352 | .12855 | .18886 | .091 | 0 | 0 | 0 |
| Qwen latent control | .14433 | .12862 | .18719 | .080 | 0 | 0 | 0 |
| Qwen decoder | .12952 | .11575 | .17208 | .029 | 0 | 0 | 0 |
| Ideogram parent | .03783 | .04152 | .12599 | .250 | 29 | 4 | 4 |
| Ideogram latent control | .03848 | .04174 | .12479 | .250 | 30 | 4 | 4 |
| Ideogram decoder | .04119 | .04263 | .11885 | .204 | 30 | 2 | 2 |

Ideogram's control also recovers all three inlays. Its two decoder-arm
successes are the exact 8 px X/Y shifts which bypass the network. Both
previously successful fractional engravings (+7 X, +15 X) fail after
decoder tuning. Qwen reduces spurious color components from 75 to 23 but
matches only 65/90 mark centers versus the parent's 67. This formulation
does not reliably recover fine geometry.

The four color permutations at a fresh position (+5 X and −11 Y) gave
the same mark counts before and after tuning, 0/4 for Qwen and 4/4 for
Ideogram. Neither codec passed the joint check on any of those moves.
Repeating the main prediction with only source tokens and offsets reproduced
all 156 control and decoder outputs byte-for-byte.

## Background

[Background scoring](../scripts/qwen_image21_phase_background.py) excludes the
union of the original and translated silhouettes. The raw images agree
byte-for-byte throughout this region on all 39 cases. The near band is
an eight-pixel binary dilation around the union (four-connected). Far is
the remaining stationary area. Values below are mean absolute RGB errors
in **byte levels**, averaged equally across 30 moves. The last two columns
compare the same stationary area with the decoded source and target. They
separate visible source drift from round-trip reconstruction bias.

| Codec and treatment | Raw source | Near | Far | Decoded source | Decoded target |
|---|---:|---:|---:|---:|---:|
| Qwen target round trip | .208 | .516 | .194 | .060 | 0 |
| Qwen parent | 2.352 | 3.000 | 2.323 | 2.249 | 2.248 |
| Qwen latent control | 1.408 | 2.882 | 1.342 | 1.327 | 1.326 |
| Qwen decoder | 1.107 | 3.242 | 1.012 | 1.151 | 1.142 |
| Ideogram target round trip | .858 | 1.413 | .833 | .167 | 0 |
| Ideogram parent | 1.181 | 1.635 | 1.161 | 1.097 | 1.066 |
| Ideogram latent control | 1.124 | 1.559 | 1.105 | 1.122 | 1.098 |
| Ideogram decoder | 1.118 | 1.514 | 1.100 | 1.410 | 1.407 |

Qwen's raw background average improved in 30/30 moves but its near band
improved in only 8/30. Ideogram's raw average improved slightly while its
drift from the decoded source increased. The decoder arms leave 99.04%
and 99.90% of stationary pixels within eight levels of the raw source in
all channels. Local maxima reach 73 and 46 levels. Neither background is
byte-exact. Even the decoded target shows reconstruction error here.

## Source-only refinement

[Registration](../scripts/qwen_image21_phase_refine.py) is an additional
inference-time experiment, separate from fine-tuning. The frozen source
decode provides visible detail. The exposed upper edge estimates the
plane color. Source contrast above .10 selects active packed cells at
both positions plus a one-cell ring. The support-only control keeps the
original latent outside the ring and uses the tuned prediction inside.
The solver starts there and updates only these tokens for 32 Adam steps
(LR .12 with cosine decay), matching overlapping source and destination
coordinates through the frozen decoder. It uses a color penalty and
signed slopes, without access to the destination image, test masks or
destination latents. The full decoder runs at every step. Exact strides
bypass both operations. Unchanged tokens do not guarantee unchanged pixels.

The last three columns use the same raw-source background masks and
byte units as above. The other errors are in unit RGB.

| Codec and treatment | Mark MAE | Stripe MAE | Gain | Marks | Joint | Background | Near | Far |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen support only | .13000 | .17181 | .026 | 0 | 0 | .537 | 3.458 | .406 |
| Qwen refined | .02877 | .15217 | .289 | 30 | 0 | .710 | 5.887 | .478 |
| Ideogram support only | .04103 | .11902 | .201 | 30 | 2 | .717 | 1.411 | .686 |
| Ideogram refined | .02668 | .07145 | .658 | 30 | 21 | .881 | 1.570 | .850 |

All 30 Qwen moves recovered the three marks after refinement. Only four
passed the contrast limit and none passed stripe MAE. The near band
worsened versus the parent on all 30. Only 62.48% of its pixels stayed
within eight levels in every channel, with a worst channel error of 103.
The +4 X example shows a diffuse lug and a visible halo despite passing
the mark check.

Ideogram passed both checks on 19/28 fractional moves and both exact
moves. Contrast passed on every move. Stripe MAE failed at X+1, +5,
+9, +13 and Y+3, +6, +7, +14, +15. In the near band, 98.96% of pixels
stayed within eight levels, with a worst channel error of 26. Stationary
drift from the decoded source averaged .207 byte levels for Ideogram
and .667 for Qwen. Neither was byte-exact.

The solver selected 34–40 of 144 packed tokens per fractional move.
The excluded tokens were identical to the source bytes on all 58 such
moves. Median elapsed time per non-bypass move was 9.55 s for Qwen and
4.83 s for Ideogram on M2 Max, including prediction and latent writes
but excluding the final native decode. The machine was shared during
these runs. Rendering the same refined
tokens in MLX and native Metal gave mean stripe differences of .00098
and .00204, small compared with the observed stripe errors.

Both native target round trips resolve the pattern on this scene.
The [one-pass student experiment](latent_phase_student.md) tests whether
a predictor can learn the source-aligned corrections within the same support.
Require fractional stripe recovery and stable near-field error on new
objects before using this in an editor.

## Reproduction

Continue in the Bash session from the [parent reproduction](latent_subtoken_transport.md#reproduction),
with `v`, `fit`, `score`, `run_codec`, `QWEN` and `IDEOGRAM` defined.
The MLX Python also needs OpenCV. Use a new lab for each run.

```bash
set -euo pipefail
lab=$(mktemp -d)
echo "$lab"
source_set="$v/phase"
out="$lab/eval"
mkdir "$out"
for m in qwen ideogram; do
  weights=$QWEN
  if [[ $m == ideogram ]]; then weights=$IDEOGRAM; fi
  run_codec decode "$m" "$lab/native/$m" "$v/cal/z/$m/c000_0.f32"
  for method in control tuned; do
    args=()
    if [[ $method == tuned ]]; then args=(--weights "$weights" --native "$lab/native"); fi
    "$fit" scripts/qwen_image21_phase_tune.py "$v/cal" "$v/models" "$lab/$method" "$m" "${args[@]}"
  done
  mkdir -p "$out/z/$m"
  cp "$source_set/z/$m"/*_a.f32 "$out/z/$m/"
done
"$fit" - "$source_set/rows.json" "$out/rows.json" <<'PY'
import json, sys
from pathlib import Path
rows = json.loads(Path(sys.argv[1]).read_text())
Path(sys.argv[2]).write_text(json.dumps([{k: r[k] for k in ("key", "dx", "dy")} for r in rows]))
PY
for m in qwen ideogram; do
  weights=$QWEN
  if [[ $m == ideogram ]]; then weights=$IDEOGRAM; fi
  for method in control tuned; do
    "$fit" scripts/qwen_image21_phase_fit.py predict "$out" "$lab/$method" "$m"
    for f in "$out/out/$m"/*_learned.f32; do mv "$f" "${f%_learned.f32}_$method.f32"; done
  done
  "$fit" scripts/qwen_image21_phase_refine.py "$out" "$lab/tuned" "$m" "$weights" > "$lab/refine-$m.jsonl"
done
shasum -a 256 "$out"/out/*/*.f32 > "$lab/frozen.sha"
cp "$source_set/rows.json" "$out/rows.json"
for dir in frames masks oracle; do ln -s "$source_set/$dir" "$out/$dir"; done
for m in qwen ideogram; do
  run_codec decode "$m" "$out/png/$m" "$out/out/$m"/*_{control,tuned,gated,refined}.f32
  cp "$source_set/png/$m"/*_{a,b,learned,bilinear}.png "$out/png/$m/"
  for metric in score background; do
    "$score" "scripts/qwen_image21_phase_$metric.py" "$out" "$m" \
      --methods bilinear learned control tuned gated refined > "$lab/$metric-$m.json"
  done
  cmp "$out/png/$m/zero_tuned.png" "$out/png/$m/zero_a.png"
done
shasum -a 256 -c "$lab/frozen.sha"
"$fit" - "$lab" <<'PYMETRICS'
import json, sys
from pathlib import Path
from statistics import mean, median
lab = Path(sys.argv[1])
for m in ("qwen", "ideogram"):
    cases = json.loads((lab / f"score-{m}.json").read_text())["cases"]
    bg = json.loads((lab / f"background-{m}.json").read_text())["motion"]
    moves = [r["key"] for r in json.loads((lab / "eval/rows.json").read_text()) if r["group"] in ("x", "y")]
    logs = [json.loads(line) for line in (lab / f"refine-{m}.jsonl").read_text().splitlines()]
    print(m, len(moves), median(r["seconds"] for r in logs if r["key"] in moves and not r.get("bypass")))
    for name, summary in bg.items():
        xs = [cases[k][name] for k in moves]
        passes = [sum(x["passes"][p] for x in xs) for p in ("detail", "engraving", "joint")]
        errors = [mean(x[k] for x in xs) for k in ("marks_rgb_mae", "object_rgb_mae", "engraving_mae", "engraving_gain")]
        levels = [summary["regions"][r]["source_raw"]["rgb_mae"] * 255 for r in ("stationary", "near", "far")]
        print(name, passes, errors, levels)
PYMETRICS
for name in fit tune refine; do "$fit" "spec/qwen_image21_phase_${name}_spec.py"; done
"$fit" spec/qwen_image21_finetune_yale_spec.py
crystal spec spec/qwen_image21_marked_transport_spec.cr
"$score" -m pytest -q spec/qwen_image21_{phase_background,phase_score,phase_probe,marked_score}_spec.py
```

Recheck on codec, parent, training set, renderer, motion, background or
metric changes. The plane assumption and the small support are specific
to these images. No real jewelry, moving shadows, textured backdrops,
diagonal offsets, newly revealed surfaces or rotations were tested.
