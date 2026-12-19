# Predicting subtoken corrections in one pass

This offline experiment starts from the [decoder-tuned heads and registration
solver](latent_phase_decoder.md) at `757308f6`. It uses the same frozen VAEs
and 192 × 192 synthetic pendant. No Studio defaults change.

The [multiscale follow-up](latent_phase_multiscale.md) isolates the effect of
separate interior, contour and background losses.

## Experiment

The [teacher](../scripts/qwen_image21_phase_refine.py) takes 32 Adam steps
through a frozen decoder for each fractional move. Its label is the final
latent minus the initial support-limited prediction. The
[bank](../scripts/qwen_image21_phase_bank.py) uses one unshifted source per
calibration identity, with 40 training examples and eight separate validation
examples per codec. The training subset includes 15 isolated and 25 dense
scenes. Offsets cover both signs and both axes. The 8 px exact shifts for
Ideogram are replaced with fractional training examples. Neither shifted
targets nor any pendant views are training inputs. The frozen parent heads
have already seen the calibration training identities.

The [Student](../scripts/qwen_image21_phase_student.py) receives normalized
source, initial prediction, linear interpolation, two differences and
displacement features. Two depthwise 3 × 3 convolutions and channel mixers
at width 96 predict a packed-space delta. Ideogram processes a 24 × 24 grid
of 32-channel cells and reorders deltas back to 12 × 12 × 128. Qwen uses
12 × 12 × 64. On opening a source, one frozen MLX decode locates foreground
pixels by contrast against the exposed top edge. Each drag rebuilds the
teacher's active cells at both positions plus a one-cell ring. Only those
packed tokens may change. On a fractional move, the parent runs once and
the Student adds one correction. Exact strides bypass the learned path.

The zero-initialized output gives a relative squared error of 1. Each
example's correction error is divided by the teacher's correction energy
over active tokens. Of 120 epochs, select the minimum mean validation error,
requiring improvement over zero. A predeclared [second arm](../scripts/qwen_image21_phase_distill.py)
continues for three epochs using the same 40 pairs. It matches decoded
teacher colors and signed differences with a smooth loss normalized by
the initial discrepancy and adds 0.25 times the latent loss. The decoder
is frozen. Both arms use the same one-pass prediction path at evaluation.

## Evaluation

Freeze outputs before exposing the target images, masks or target poses.
Use the [original color and engraving gates](latent_phase_decoder.md#native-held-out-evaluation)
and [stationary regions](latent_phase_decoder.md#background) unchanged.
There are 30 axial translations of the same object, 1–15 px along X and Y,
and nine separate controls. These offsets are correlated observations.
The [latent audit](../scripts/qwen_image21_phase_student_audit.py) pools
squared errors and energies over fractional moves only. A zero update
still scores 1. The native checks include the exact moves to show where
a passing score can come entirely from bypassing the network.

## Results on the held-out pendant

The selected Qwen and Ideogram checkpoints were epochs 10 and 8, with
validation losses .8454 and .9145. At epoch 120 the same losses were
1.0466 and 1.0179. Under the frozen decoder's validation loss, the primary
scored 1.0137 and 1.0267, worse than leaving the parent alone. Continuing
with rendered supervision improved those values to .9534 and .9354 while
weakening latent agreement to .8702 and .9371.

All methods below use the original native decoder. The parent is the
support-limited prediction without any correction. The two Student arms
differ only in training. Counts are out of 30. MAEs for the marks and
engraving are in unit RGB versus the target round trip. Background errors
are against the raw source, in byte levels, averaged equally across moves.
Near is the eight-pixel band outside the union of both silhouettes.

| Codec and method | Marks | Engraving | Both | Mark MAE | Stripe MAE | Stripe gain | Background | Near | Far |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen parent | 0 | 0 | 0 | .13000 | .17181 | .026 | .537 | 3.458 | .406 |
| Qwen Student | 0 | 0 | 0 | .14713 | .17715 | −.013 | .594 | 4.070 | .438 |
| Qwen Student with rendered loss | 0 | 0 | 0 | .13031 | .17766 | .000 | .484 | 3.402 | .353 |
| Qwen Teacher | 30 | 0 | 0 | .02877 | .15217 | .289 | .710 | 5.887 | .478 |
| Ideogram parent | 30 | 2 | 2 | .04103 | .11902 | .201 | .717 | 1.411 | .686 |
| Ideogram Student | 30 | 2 | 2 | .04036 | .12528 | .212 | .799 | 1.503 | .767 |
| Ideogram Student with rendered loss | 30 | 2 | 2 | .04159 | .12220 | .213 | .695 | 1.351 | .666 |
| Ideogram Teacher | 30 | 21 | 21 | .02668 | .07145 | .658 | .881 | 1.570 | .850 |

Both target round trips passed both checks on all 30 cases. Qwen Student
located 56 of 90 individual mark centers versus 67 for the parent and 90
for Teacher. No move passed the entire mark gate. Its Teacher is itself
an inadequate engraving target. Ideogram Student preserved all 90 centers,
but both successful engravings were at +8 px, where it never ran. Its
Teacher passed on 19 of the other 28. Adding rendered supervision helped
mean background error for both models without gaining a single joint pass.
The primary left 77.03% and 98.22% of near pixels within eight byte levels
of the raw source in all channels. Peak near errors reached 69 and 44 levels.

### Where did the improvement go?

The post-hoc breakdown uses scoring masks only after prediction. An active
16 px packed cell belongs to the object group if it intersects either
silhouette. The ring contains the remaining active cells. Receptive fields
cross those boundaries. These groups describe locations, not independent
semantic channels. Values below are relative squared errors against Teacher.

| Method | All | Object cells | Ring cells | Overall cosine |
|---|---:|---:|---:|---:|
| Qwen Student | .867 | .866 | .867 | .374 |
| Qwen Student with rendered loss | .878 | .886 | .872 | .358 |
| Ideogram Student | .820 | .986 | .675 | .425 |
| Ideogram Student with rendered loss | .901 | 1.011 | .805 | .315 |

For Ideogram the aggregate hides almost no gain on cells touching the
pendant. For Qwen even a similar reduction across both regions failed to
preserve the inlays. Keep this experiment offline. A follow-up should
separate the two regions during training, validate stripe phase and mark
geometry on unseen objects, and improve the Qwen teacher's own stripe
reconstruction before treating it as supervision for fine marks.

No bytes changed outside selected tokens on any fractional move for either
arm. All 78 parent tensors matched the previous experiment. The five Qwen
and nine Ideogram exact cases per arm matched the parent and teacher in
latent and PNG bytes. Ten repetitions matched all 78 primary latent
predictions. Re-decoding all 156 Student outputs through the existing
batch codec reproduced each PNG byte for byte. All six paired Teacher
replays matched the original latents and PNGs. These are repeatability
checks. Neither decoded background is byte-exact.

This result applies to this one pendant and plain background under constant
light. Recheck if the codec, weights, support rule, calibration data,
renderer, offsets or metrics change. There is no evidence here for real
jewelry, textured scenes, occlusions, new views or larger images.

## Timing method

The [benchmark](../scripts/qwen_image21_phase_bench.py) uses the M2 Max.
After four warm-ups, the primary runs once per case with delivery, followed
by three original solver replays and the secondary arm. The
[resident Crystal/Metal worker](../examples/qwen_image21_phase_decode.cr)
acknowledges each completed PNG. Wall time starts before parent prediction
and includes synchronization, the pipe, native decoding and writing the
PNG. It excludes loading weights, preparing source support, any browser
and the later diagnostic latent dumps. The solver retains its original
source decode per move. The synchronized latent-only run replays the
primary ten times in alternating order and rejects any changed output
bytes. Report the median and 95th percentile over fractional moves only.
These are single-machine measurements with no thermal controls.

| Codec | Latent p50 / p95 (ms) | PNG p50 / p95 (ms) | Paired Student PNG (ms) | Paired Teacher PNG (ms) | Paired ratio |
|---|---:|---:|---:|---:|---:|
| Qwen | 1.25 / 1.90 | 218.0 / 272.5 | 217.7 | 9951.9 | 45.7× |
| Ideogram | 1.60 / 2.33 | 154.9 / 181.7 | 153.0 | 6268.2 | 41.0× |

The latent medians use 300 and 280 samples. PNG medians use 30 and 28
deliveries. Paired ratios divide the two medians on +2 X, +7 Y and +14 X.
They compare latency at unequal quality. In the delivery run the native
worker alone took median 206.9 and 146.1 ms, including PNG writing.
The rendered-loss arm took 251.3 and 161.3 ms to PNG in a later block.
Both arms execute the same operations and the blocks were not interleaved.
First source preparation took 127 and 79 ms. The resident decoder reported
ready after 977 and 247 ms from the start of the handshake, before warm-up.

## Reproduction

Continue the Bash session from the [previous run](latent_phase_decoder.md#reproduction).
Keep the previous `lab` and `out` unchanged. Use a fresh directory for every
run. This requires the same Apple Silicon, MLX and Crystal/Metal setup.

```bash
set -euo pipefail
j=$(mktemp -d)
echo "$j"
o="$j/data"
mkdir -p "$o"
export PYTHONPATH="$PWD/scripts"
link="-fuse-ld=/usr/bin/ld $PWD/build/bridge.o -framework Metal -framework Foundation -lc++"
crystal build --release examples/qwen_image21_phase_decode.cr --link-flags="$link" -o "$j/decode"
cp -R "$out/z" "$o/"
"$fit" - "$out/rows.json" "$o/rows.json" <<'PY'
import json, sys
from pathlib import Path
rows = json.loads(Path(sys.argv[1]).read_text())
Path(sys.argv[2]).write_text(json.dumps([{k: r[k] for k in ("key", "dx", "dy")} for r in rows]))
PY
for m in qwen ideogram; do
  weights=$QWEN
  if [[ $m == ideogram ]]; then weights=$IDEOGRAM; fi
  bank="$j/bank/$m"
  "$fit" scripts/qwen_image21_phase_bank.py "$v/cal" "$bank" "$m"
  "$fit" scripts/qwen_image21_phase_refine.py "$bank" "$lab/tuned" "$m" "$weights" > "$bank/teacher.log"
  shasum -a 256 "$bank/out/$m"/*.f32 > "$bank/teacher.sha"
  "$fit" scripts/qwen_image21_phase_student.py "$bank" "$lab/tuned" "$j/models" "$m"
  "$fit" scripts/qwen_image21_phase_distill.py "$bank" "$lab/tuned" "$j/models" "$j/visual" "$m" "$weights"
  shasum -a 256 -c "$bank/teacher.sha" > "$bank/check.log"
done
for m in qwen ideogram; do
  weights=$QWEN
  if [[ $m == ideogram ]]; then weights=$IDEOGRAM; fi
  "$fit" scripts/qwen_image21_phase_bench.py "$o" "$lab/tuned" "$j/models" "$m" "$weights" "$j/decode" \
    --visual "$j/visual" > "$j/bench-$m.json"
done
shasum -a 256 "$o"/out/*/*.f32 "$o"/png/*/*_{student,visual}.png > "$j/frozen.sha"
cp "$out/rows.json" "$o/"
for d in frames masks oracle; do ln -s "$out/$d" "$o/$d"; done
for m in qwen ideogram; do
  for f in "$o/out/$m"/*_gated.f32; do cmp "$f" "$out/out/$m/$(basename "$f")"; done
  for key in p02x p07y p14x; do
    cmp "$o/out/$m/${key}_replay.f32" "$out/out/$m/${key}_refined.f32"
    cmp "$o/png/$m/${key}_replay.png" "$out/png/$m/${key}_refined.png"
  done
  cp "$lab/refine-$m.jsonl" "$o/refine-$m.log"
  cp "$out/out/$m"/*_refined.f32 "$o/out/$m/"
  cp "$out/png/$m"/*.png "$o/png/$m/"
  for metric in score background; do
    "$score" "scripts/qwen_image21_phase_$metric.py" "$o" "$m" \
      --methods gated refined student visual > "$j/$metric-$m.json"
  done
  for arm in student visual; do
    "$score" scripts/qwen_image21_phase_student_audit.py "$o" "$m" --method "$arm" --localize > "$j/$arm-audit-$m.json"
  done
done
shasum -a 256 -c "$j/frozen.sha" > "$j/frozen-check.log"
"$fit" - "$j" <<'PY'
import json, sys
from pathlib import Path
import numpy as np
root = Path(sys.argv[1])
for m in ("qwen", "ideogram"):
    load = lambda k: json.loads((root / f"{k}-{m}.json").read_text())
    bench, audit = load("bench"), load("student-audit")
    keys = {k for k, v in audit["cases"].items() if k.startswith("p") and not v["bypass"]}
    assert all(c["outside_support_student_tokens"] == 0 for c in audit["cases"].values())
    print(m, audit["groups"]["pooled"])
    cases = load("score")["cases"]
    for arm, result in load("background")["motion"].items():
        values = [v[arm] for k, v in cases.items() if k.startswith("p")]
        passed = [sum(x["passes"][p] for x in values) for p in ("detail", "engraving", "joint")]
        errors = [np.mean([x[k] for x in values]) for k in ("marks_rgb_mae", "engraving_mae", "engraving_gain")]
        bg = [result["regions"][r]["source_raw"]["rgb_mae"]*255 for r in ("stationary", "near", "far")]
        print(arm, passed, errors, bg)
    print("latent", np.percentile([r["move_ms"] for r in bench["synchronized"] if r["key"] in keys], [50, 95]))
    for arm in ("student", "visual", "teacher"):
        rows = [r for r in bench["delivered"] if r["key"] in keys and
                ("teacher" if r.get("teacher") else "visual" if r.get("visual") else "student") == arm]
        print(arm, np.median([r["png_ms"] for r in rows]),
              np.median([r["png_ms"] for r in rows if r["key"] in {"p02x", "p07y", "p14x"}]))
PY
"$fit" spec/qwen_image21_phase_student_spec.py
"$score" -m pytest -q spec/qwen_image21_phase_student_audit_spec.py
```
