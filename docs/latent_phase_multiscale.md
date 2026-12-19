# Multiscale latent corrections on the marked pendant

This offline comparison extends the [one-pass Student](latent_phase_student.md)
at `57e9a4ce`. Keep both new checkpoints experimental. The old Student and
both new variants fail the joint detail test on every fractional move.
A sharper-looking boundary alone would give a misleading success signal.

## Matched experiment

The [new network](../scripts/qwen_image21_phase_multi.py) uses the previous
inputs and support. It mixes features at three resolutions. Four learned
subcells per cell double the spatial resolution, a second branch stays on
the physical grid, and a third branch pools 2 × 2 before spatial mixing.
Each branch uses a depthwise 3 × 3 filter. Displacement features modulate
the fusion. Qwen uses 24, 12 and 6 cells per side and Ideogram uses 48,
24 and 12. The zero-initialized head predicts one correction in the
original packed units. Only the support selected from the cached source
and the requested move receives an update. No RGB compositing or
iterative optimization runs during the move.

Both codecs reuse the previous 32-step Teacher banks, the frozen parent
and the split of 40 training and eight validation identities. The six
distinct source tensors in the test including controls have no hash
overlap with either split. Pretrain for 120 epochs with the previous latent
objective and select the minimum validation error. Both minima occurred
at epoch 10, with relative squared error 0.8459 and 0.9141 respectively.
For each codec, start both [fine-tuning arms](../scripts/qwen_image21_phase_regional.py)
from that checkpoint. Use seed 719, the same order of pairs, 80 updates
over four epochs and the final weights. The benchmark checks that both
arms share the starting hash, validation readings, epoch count and seed.

The additional target is the uncompressed calibration source translated
on its known constant plane. Uncovered strips get the known plane color.
This construction is specific to these fixtures. RGB labels and regions
are training supervision only. Through the frozen decoder, measure smooth
absolute color error plus 0.35 times the sum of smooth errors on signed
horizontal and vertical differences. Each anchor belongs to one region.
Normalize each per-image mean by the corresponding frozen parent's error
with a floor of 0.0001. Both variants add 0.15 times the latent Teacher loss.

* **Global** (`multi`) averages the visible error over the full frame.
* **Regional** (`regional`) combines independently normalized interior,
  contour and background errors with weights 0.50, 0.35 and 0.15.
  A 5 × 5 square defines the eroded interior and dilated silhouette.
  Their difference is the contour, and the exterior is the background.
  Minimum region sizes over calibration were 672, 496 and 21,768 pixels.

Validation after fine-tuning is relative to the gated parent. Lower is
better. Compact entries are interior / contour / background.

| Codec | Before | Global | Regional |
|---|---|---|---|
| Qwen | 1.034 / 1.018 / 1.053 | .978 / .949 / .824 | .982 / .946 / .809 |
| Ideogram | 1.006 / 1.015 / .989 | .983 / .982 / .977 | .990 / .987 / 1.102 |

## Native held-out evaluation

Freeze all outputs before exposing target images, masks and poses. The
same synthetic pendant moves 1–15 px horizontally and vertically on a
192 × 192 flat plane. These are 30 correlated views of one object.
Nine other controls stay outside the averages. Apply the [previous gates](latent_phase_decoder.md#native-held-out-evaluation)
unchanged. Mark and stripe MAE use the decoded target at its final pose
on a 0–1 scale. The mark gate also checks object MAE, three centers,
color IoU and extra components. Engraving needs both stripe MAE at most
.08 and signed gain between .5 and 1.5 against the raw pattern.

| Codec | Method | Centers / 90 | Extras | Marks / 30 | Mark MAE | Stripe MAE | Engraving / 30 |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen | Previous | 56 | 17 | 0 | .1471 | .1772 | 0 |
| Qwen | Global | 66 | 24 | 0 | .1249 | .1796 | 0 |
| Qwen | Regional | 66 | 27 | 0 | .1236 | .1789 | 0 |
| Qwen | Teacher | 90 | 0 | 30 | .0288 | .1522 | 0 |
| Ideogram | Previous | 90 | 0 | 30 | .0404 | .1253 | 2 |
| Ideogram | Global | 90 | 0 | 30 | .0483 | .1218 | 2 |
| Ideogram | Regional | 90 | 0 | 30 | .0504 | .1214 | 2 |
| Ideogram | Teacher | 90 | 0 | 30 | .0267 | .0714 | 21 |

Both Ideogram successes are exact 8 px copies (X and Y). Among its 28
learned moves, the Teacher passes 19 engravings and each Student passes
zero. The regional Student has higher mark MAE than the previous Student
on all 28. Qwen improves that error on 29/30, but even the gated parent
without any correction locates 67 centers with 22 extras. The direct
encode/decode of the true destination passes both gates 30/30 per codec.

The [region audit](../scripts/qwen_image21_phase_multi_audit.py) below uses
the **raw** target in RGB levels out of 255, averaged equally over the 30
moves. The destination mask uses blue > .01. Vacated pixels are the old
silhouette minus the new one and can include contour. The last column is
the previous 8 px stationary collar outside both silhouettes versus the
raw source. Lower is better throughout.

| Codec | Method | Interior | Contour | Background | Vacated | Collar |
|---|---|---:|---:|---:|---:|---:|
| Qwen | Previous | 35.94 | 18.71 | .547 | 5.42 | 4.07 |
| Qwen | Global | 31.98 | 16.50 | .375 | 4.77 | 2.77 |
| Qwen | Regional | 32.24 | 16.36 | .377 | 4.80 | 2.79 |
| Ideogram | Previous | 17.02 | 7.01 | .784 | 2.25 | 1.50 |
| Ideogram | Global | 15.42 | 6.83 | .632 | 2.18 | 1.24 |
| Ideogram | Regional | 15.27 | 6.76 | .645 | 2.28 | 1.28 |

Regional beats global on contour error on 19/30 Qwen moves and 19/28
fractional Ideogram moves. Most of the improvement over the previous
Student is already present in the global control. The old-to-global
comparison changes both architecture and supervision. Only global versus
regional isolates the weighting. The uncorrected gated parent's contour
errors are 16.35 and 6.72. A clean background can coexist with failed detail.

### Is the engraving merely displaced?

As a post-hoc diagnostic, fit sine and cosine at the [fixture frequency](../examples/qwen_image21_marked_scenes.cr#L178)
of 1.65 radians per pixel plus constant and linear terms to the luminance
of the two-column, 26-row stripe. Divide the fitted amplitude by that of
the raw target. This removes sensitivity to phase. Also take the best of
25 positions within ±2 px on each axis. This optimistic search can pick
up unrelated edges. It never changes the original gates.

| Codec | Previous | Global | Regional | Regional best nearby | Teacher | Direct VAE |
|---|---:|---:|---:|---:|---:|---:|
| Qwen, 30 fractional | .056 | .096 | .108 | .160 | .315 | .898 |
| Ideogram, 28 fractional | .361 | .268 | .277 | .305 | .651 | .748 |

These are means of per-case ratios. Even with the search, no regional
prediction reaches .5. A synthetic shifted sinusoid retains unit amplitude
under this test. A small displacement alone cannot explain the deficit.
A useful next test would supervise signed fine-scale structure on diverse
calibration patterns, with unseen frequencies, orientations and objects
held back. For Qwen, the current Teacher itself misses every engraving.

## Timing and consistency

The [interleaved benchmark](../scripts/qwen_image21_phase_multi_bench.py)
runs on an M2 Max. Values are p50 / p95 milliseconds on fractional moves.
Ten synchronized passes in alternating order measure parent, support,
Student and return to host. One delivery per case and arm also includes
the pipe, resident Crystal/Metal decoder and PNG write. This excludes
setup, browser and diagnostic dumps. One-time source preparation over
six sources took 102–125 ms for Qwen and 55–79 ms for Ideogram.
Single-session data cannot resolve small differences in PNG latency.

| Codec | Student | Latents (ms) | Through PNG (ms) |
|---|---|---:|---:|
| Qwen | Previous | 1.43 / 2.16 | 230.19 / 265.89 |
| Qwen | Global | 1.61 / 2.40 | 231.87 / 268.60 |
| Qwen | Regional | 1.59 / 2.24 | 232.21 / 292.10 |
| Ideogram | Previous | 2.13 / 7.81 | 171.63 / 184.32 |
| Ideogram | Global | 2.40 / 9.35 | 172.49 / 184.62 |
| Ideogram | Regional | 2.35 / 7.99 | 173.73 / 183.38 |

All 2,340 timed replays matched the original latent bytes for their arm.
The previous Student reproduced all 78 prior latent and PNG pairs.
A separate native batch decode reproduced all 156 new PNGs byte for
byte. Zero and exact-stride moves passed, and no inactive latent token
changed. Decoded background pixels can still differ. No Studio defaults
change. Recheck these results if the bank, VAEs, parent, masks, objective
or scoring rules change.

## Reproduction

Continue the [previous Bash session](latent_phase_student.md#reproduction)
with its two Python interpreters, OpenCV on the MLX side, and the same
model paths. Use a fresh output directory and keep the old bank read-only.

```bash
set -euo pipefail
f=$(mktemp -d)
a="$f/data"
mkdir "$a"
cp -R "$o/z" "$a/"
"$fit" - "$o/rows.json" "$a/rows.json" <<'PY'
import json, sys
from pathlib import Path
rows = json.loads(Path(sys.argv[1]).read_text())
Path(sys.argv[2]).write_text(json.dumps([{k: r[k] for k in ("key", "dx", "dy")} for r in rows]))
PY
for m in qwen ideogram; do
  weights=$QWEN
  if [[ $m == ideogram ]]; then weights=$IDEOGRAM; fi
  bank="$j/bank/$m"
  shasum -a 256 -c "$bank/teacher.sha" > "$f/bank-$m.log"
  "$fit" scripts/qwen_image21_phase_multi.py "$bank" "$lab/tuned" "$f/initial" "$m"
  for arm in regional multi; do
    "$fit" scripts/qwen_image21_phase_regional.py "$bank" "$v/cal" "$lab/tuned" \
      "$f/initial" "$f/$arm" "$m" "$weights" "$arm"
  done
done
shasum -a 256 "$f"/{multi,regional}/*/* > "$f/weights.sha"
for m in qwen ideogram; do
  weights=$QWEN
  if [[ $m == ideogram ]]; then weights=$IDEOGRAM; fi
  "$fit" scripts/qwen_image21_phase_multi_bench.py "$a" "$lab/tuned" "$j/models" \
    "$f/multi" "$f/regional" "$m" "$weights" "$j/decode" > "$f/bench-$m.json"
done
shasum -a 256 "$a"/out/*/*.f32 "$a"/png/*/*_{student,multi,regional}.png > "$f/frozen.sha"
cp "$o/rows.json" "$a/"
for d in frames masks oracle; do ln -s "$o/$d" "$a/$d"; done
for m in qwen ideogram; do
  cp "$o/refine-$m.log" "$a/"
  for p in "$a/out/$m"/*_{gated,student}.f32; do cmp "$p" "$o/out/$m/${p##*/}"; done
  for p in "$a/png/$m"/*_student.png; do cmp "$p" "$o/png/$m/${p##*/}"; done
  cp "$o/out/$m"/*_refined.f32 "$a/out/$m/"
  cp "$o/png/$m"/*_{a,b,gated,refined}.png "$a/png/$m/"
  mkdir -p "$f/recheck/$m"
  run_codec decode "$m" "$f/recheck/$m" "$a/out/$m"/*_{multi,regional}.f32
  for p in "$a/png/$m"/*_{multi,regional}.png; do cmp "$p" "$f/recheck/$m/${p##*/}"; done
  for arm in student multi regional; do
    "$score" scripts/qwen_image21_phase_student_audit.py "$a" "$m" \
      --method "$arm" --localize > "$f/$arm-audit-$m.json"
  done
  "$score" scripts/qwen_image21_phase_multi_audit.py "$a" "$m" --controls > "$f/regions-$m.json"
  for metric in score background; do
    "$score" "scripts/qwen_image21_phase_$metric.py" "$a" "$m" \
      --methods gated student multi regional refined > "$f/$metric-$m.json"
  done
done
shasum -a 256 -c "$f/frozen.sha" "$f/weights.sha" > "$f/checked.log"
"$fit" - "$f" <<'PY'
import json, sys
from pathlib import Path
import numpy as np
for m in ("qwen", "ideogram"):
    def load(name):
        return json.loads((Path(sys.argv[1]) / f"{name}-{m}.json").read_text())
    bench, regions, cases = load("bench"), load("regions"), load("score")["cases"]
    for arm in ("student", "multi", "regional"):
        audit = load(arm + "-audit")["cases"]
        assert all(v["outside_support_student_tokens"] == 0 for v in audit.values())
        keys = [k for k in cases if k.startswith("p")]
        frac = [k for k in keys if not audit[k]["bypass"]]
        assert len(keys) == 30 and len(frac) == (30 if m == "qwen" else 28)
        print(m, arm, regions["sweep"][arm])
        for group in (keys, frac):
            print(len(group), [sum(cases[k][arm]["passes"][p] for k in group)
                               for p in ("detail", "engraving", "joint")])
        for metric in ("center", "nearby_max"):
            print(metric, np.mean([regions["engraving_amplitude"][k][arm][metric] for k in frac]))
        for section, metric in (("synchronized", "move_ms"), ("delivered", "png_ms")):
            rows = [r[metric] for r in bench[section] if r["method"] == arm and r["key"] in frac]
            assert len(rows) == len(frac) * (10 if section == "synchronized" else 1)
            print(metric, np.percentile(rows, [50, 95]))
PY
```
