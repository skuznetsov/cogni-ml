# Can a single latent correction preserve a fine engraved pattern?

Neither fine-tuned Student recovers the engraving on any fractional
move. Qwen's new Teacher reconstructs the periodic signal more accurately,
but a matched continuation with the earlier loss wins the strict RGB test.

This offline experiment continues the [regional multiscale Student](latent_phase_multiscale.md)
at `3b120063`. The test is a 192 × 192 synthetic pendant on a constant
plane. Thirty correlated cases move the same pendant 1–15 pixels along
X and Y. Nine controls exercise zero, larger, negative and cell-aligned
moves. These results do not certify real jewelry, new objects, arbitrary
backgrounds or Studio latency.

## Hypothesis and controls

A magnitude-only objective accepts inverted stripes. A signed error alone
can reward a low-amplitude reconstruction when phase is hard to predict.
The [training filters](../scripts/qwen_image21_phase_frequency.py) measure
both quantities without access to test geometry. They use luminance,
a centered Hann window with 13 taps, and sine/cosine pairs at bins 2–5
of a 12-sample DFT in each direction. Only complete windows participate.
Each bin is weighted by its target energy within the example.

For each pair of candidate and reference coefficient vectors `p, t`,
let `a, b` be their Euclidean lengths after appending 0.001 to both.
The magnitude cost is `sqrt((a-b)² + 1e-6) - 0.001`. The phase cost is
`(||p-t||² - (a-b)²) / (b + 0.01)`. Its numerator equals
`2ab(1-cos θ)` in the augmented space. The Cartesian calculation avoids
undefined angles and gives a directed gradient for a missing pattern.
Uniform targets receive no spectral supervision. The original regional
loss still penalizes artifacts on the background.

The [Qwen Teacher](../scripts/qwen_image21_phase_teacher.py) starts from
the archived 32-step solution, resets Adam and runs 16 more latent updates
with initial rate 0.06. The new objective adds 0.30 times magnitude and
0.25 times phase error to the source-only alignment loss. The target is
the overlapping decoded **source**, clipped to [0, 1], displaced by the
requested amount. Inactive cells keep their source bytes. The matched
`extra` Teacher uses the same restart and budget with the original objective.
The calibration bank covers 40 training and eight validation identities.
The new Teacher reduced its own objective for 39 of 40 training examples
and all eight validation examples. The remaining example stayed in the bank.

All [fine-tuning arms](../scripts/qwen_image21_phase_regional.py) start
from the same regional checkpoint per codec. Four additional epochs use
seed 719, identical minibatches of two, 80 updates and a cosine schedule
from 0.00035 to 0.00004. Use final weights. Calibration labels are shifted
raw calibration images on a known uniform plane. The frozen VAE supplies
gradients during training. The test pendant supplies neither labels nor
inputs to model selection.

| Arm | Training objective | Teacher labels |
|---|---|---|
| regional | Prior checkpoint | Original |
| continued | Four more epochs of the regional loss | Original |
| spectral | Same plus 0.35 magnitude and 0.45 phase | Original |
| guided | Same spectral loss | New Qwen Teacher |

Student terms are per-example ratios to the gated parent's errors with
a 0.0001 floor. The latent label term retains weight 0.15. At inference
the cached source supplies coordinates from its original VAE decode.
The move executes one latent correction. No filter, RGB paste, new
encoding or iterative refinement runs in the Student. Cell-aligned moves
bypass it, including both 8 px Ideogram cases.

### Validation before the pendant test

The validation set contains eight separate calibration identities. The
entries below are errors relative to the same gated parent. Lower is
better. Neither codec improves both spectral terms over matched additional
epochs. The latent correction labels differ in the guided arm, so its
latent loss is not directly comparable with the older target's loss.

| Codec | Arm | Interior | Contour | Background | Magnitude | Phase |
|---|---|---:|---:|---:|---:|---:|
| Qwen | continued | .9880 | .9417 | .7972 | 1.0464 | .9156 |
| Qwen | spectral | .9814 | .9622 | .8400 | 1.0750 | .8318 |
| Qwen | guided | .9809 | .9609 | .8401 | 1.0716 | .8342 |
| Ideogram | continued | .9922 | .9772 | .9543 | 1.0213 | .9503 |
| Ideogram | spectral | .9960 | .9926 | .9370 | .9472 | .9713 |

## How to read the evidence

Use the [unchanged gates](../scripts/qwen_image21_phase_score.py).
Marks require all three centers within 3 px, per-color IoU ≥ 0.55,
no extras and both object and mark MAE ≤ 0.08. Engraving requires MAE
≤ 0.08 against the destination VAE reconstruction plus signed gain in
[0.5, 1.5] against the raw stripe. Both gates must pass in the same case.
The direct VAE reconstruction of the true destination is a diagnostic
control and never drives an edit.

Only after freezing predictions, the [detail audit](../scripts/qwen_image21_phase_detail_audit.py)
fits a constant, linear drift, sine and cosine at the fixture's known
1.65 radians/pixel to the 2 × 26 stripe. It reports amplitude ratio,
absolute wrapped phase error and complex distance `|z-z_raw|/|z_raw|`.
A missing signal has distance one. An inverted, full-strength signal has
distance two. An angle by itself is unreliable when the carrier is weak.
The known carrier frequency and stripe position appear only in scoring.

## Native results on the held-out pendant

The main comparison excludes both exact 8 px Ideogram moves. All three
Ideogram Students pass both checks on those two copies, giving 2/30 joint
passes overall. Qwen's latent stride is 16 px, so every sweep move needs
a prediction. The 9 additional controls stay outside these averages.
Directly encoding and decoding the true destination passes 30/30 for
each codec. This establishes that the fixture is representable.

"Hits" counts centers within tolerance out of three per move. "Extra"
counts unmatched components. "Marks" is the complete mark gate per move.
Every engraving pass also passes the mark gate in this run. MAE is on
the 0–1 RGB scale. Amplitude is relative to the raw pattern. Phase is the
mean absolute error in degrees. Distance combines amplitude and phase.

| Codec and method | Hits | Extra | Marks | Engraving | Stripe MAE | Amplitude | Phase | Distance |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen regional | 66/90 | 27 | 0/30 | 0/30 | .1789 | .108 | 79.1 | .985 |
| Qwen continued | 66/90 | 18 | 0/30 | 0/30 | .1812 | .113 | 76.7 | .985 |
| Qwen spectral | 69/90 | 27 | 0/30 | 0/30 | .1837 | .080 | 72.9 | .986 |
| Qwen guided | 70/90 | 25 | 0/30 | 0/30 | .1836 | .083 | 72.8 | .986 |
| Qwen Teacher 32 | 90/90 | 0 | 30/30 | 0/30 | .1522 | .315 | 9.0 | .691 |
| Qwen Teacher 48 extra | 90/90 | 0 | 30/30 | 2/30 | .1328 | .422 | 7.6 | .585 |
| Qwen Teacher 48 spectral | 90/90 | 0 | 30/30 | 0/30 | .1357 | .513 | 5.3 | .494 |
| Qwen destination | 90/90 | 0 | 30/30 | 30/30 | .0000 | .898 | 5.2 | .140 |
| Ideogram regional | 84/84 | 0 | 28/28 | 0/28 | .1293 | .277 | 64.6 | .907 |
| Ideogram continued | 84/84 | 0 | 28/28 | 0/28 | .1287 | .267 | 64.1 | .894 |
| Ideogram spectral | 84/84 | 0 | 28/28 | 0/28 | .1307 | .298 | 64.7 | .882 |
| Ideogram Teacher 32 | 84/84 | 0 | 28/28 | 19/28 | .0758 | .651 | 6.4 | .362 |
| Ideogram destination | 84/84 | 0 | 28/28 | 28/28 | .0000 | .748 | 7.3 | .295 |

Qwen guided finds four more centers than regional, but the matched
continuation has seven fewer unmatched components than guided. None
of the Qwen Students reaches half the original amplitude on any move.
Ideogram spectral improves distance over continued on 21/28 moves,
yet only 6/28 have lower stripe MAE. Its phase error remains 41.6°
along X and 87.8° along Y. The stripe varies along Y.

The mean error outside a 2 px dilation of the destination against the
raw scene, in byte units, rises from .377 to .394 for Qwen guided
and changes from .614 to .613 for Ideogram spectral. Preserving latent
bytes outside the active cells does not guarantee identical background
pixels after decoding.

### Why the Qwen Teacher result is mixed

With identical optimization budgets, the spectral Teacher improves
complex distance on 29/30 moves over extra. It meets the signed gain
criterion on 16/30 versus 10/30. Its best stripe RGB MAE is .0913,
above the .08 limit. Extra passes both gates at +4 and +13 px along X.
It also has lower object MAE on all 30 moves. The spectral objective
improves the periodic signal at a cost elsewhere in the reconstruction.

A post-hoc channel audit against the decoded destination separates
luminance from color. The table uses the same 52 pixels as the gate.

| Qwen Teacher | Red MAE | Green MAE | Blue MAE | Luma MAE |
|---|---:|---:|---:|---:|
| 32 | .2302 | .1479 | .0785 | .1532 |
| 48 extra | .1979 | .1334 | .0671 | .1376 |
| 48 spectral | .1794 | .1221 | .1056 | .1246 |

At +4 px along X, luma MAE falls from .0702 to .0623 while blue MAE
rises from .0605 to .1121 and RGB MAE rises from .0764 to .0913.
The tests include a color change with identical luminance and carrier.
A next experiment could constrain color in high-energy neighborhoods
and compare against the 48-step extra Teacher at the same budget.
For the Student, test explicit transport of local source features
before predicting the residual. The current supervision alone does
not transfer the Teacher's fine pattern. Keep Studio defaults unchanged.

## Latency and repeatability

The [matched runner](../scripts/qwen_image21_phase_detail_bench.py) rotates
the order within each move. On an M2 Max, the ten synchronized passes
return host-accessible latents from prepared sources. The separate PNG
delivery sample per move includes the parent, Student, pipe, resident
Crystal/Metal VAE and PNG write. Values below are p50 / p95 milliseconds
for fractional moves only. Setup, initial source analysis and UI work
are excluded. Small timing differences should not be interpreted as a
speedup. The forward network is identical in every arm.

| Codec | Arm | Latents | Through PNG |
|---|---|---:|---:|
| Qwen | regional | 1.173 / 1.441 | 223.5 / 251.6 |
| Qwen | continued | 1.168 / 1.414 | 223.8 / 252.5 |
| Qwen | spectral | 1.168 / 1.490 | 224.6 / 247.8 |
| Qwen | guided | 1.170 / 1.448 | 223.3 / 243.2 |
| Ideogram | regional | 1.757 / 2.000 | 132.4 / 149.8 |
| Ideogram | continued | 1.759 / 2.016 | 133.1 / 151.5 |
| Ideogram | spectral | 1.762 / 2.020 | 132.4 / 143.8 |

Qwen's additional 16 Teacher updates took 4.68 / 5.06 seconds with
spectral loss and 4.82 / 5.10 seconds without it. These are separate
sequential runs with an archived starting point. They exclude the first
32 updates and final native PNG. The Teacher does not run at preview time.

All 2,730 synchronized repeats matched the corresponding delivered
latent bytes. A fresh native process reproduced all 195 new Student
PNGs byte for byte. All 78 regional latents and PNGs matched the
previous run. No Student changed a latent outside its parent support.
The new Qwen Teachers also preserved inactive bytes and exact bypasses.
The recorded train, validation and evaluation sources had disjoint
sets of 40, 8 and 6 latent SHA-256 digests per codec.

## Reproduction

Continue the [previous session](latent_phase_multiscale.md#reproduction)
with the same VAE weights, two Python environments and native workers.
Use fresh directories. Save a source-only archive before running any
held-out evaluation. The code below assumes Bash.

```bash
set -euo pipefail
g=$(mktemp -d)
r="$g/data"
mkdir -p "$r" "$g/archive/out/qwen" "$g/bank"
cp -R "$a/z" "$r/"
cp -R "$a/z" "$g/archive/"
cp "$a"/out/qwen/*_{gated,refined}.f32 "$g/archive/out/qwen/"
"$fit" - "$a/rows.json" "$r/rows.json" <<'PY'
import json, sys
from pathlib import Path
rows = json.loads(Path(sys.argv[1]).read_text())
Path(sys.argv[2]).write_text(json.dumps([{k: r[k] for k in ("key","dx","dy")} for r in rows]))
PY
cp "$r/rows.json" "$g/archive/"
cp -R "$j/bank/qwen/z" "$j/bank/qwen/rows.json" "$g/bank/"
"$fit" scripts/qwen_image21_phase_teacher.py "$g/bank" "$j/bank/qwen" "$g/bank" \
  "$QWEN" --detail > "$g/bank/teacher.log"
for m in qwen ideogram; do
  weights=$IDEOGRAM
  arms=(continued spectral)
  if [[ $m == qwen ]]; then weights=$QWEN; arms+=(guided); fi
  for arm in "${arms[@]}"; do
    labels="$j/bank/$m"
    if [[ $arm == guided ]]; then labels="$g/bank"; fi
    "$fit" scripts/qwen_image21_phase_regional.py "$labels" "$v/cal" "$lab/tuned" \
      "$f/regional" "$g/$arm" "$m" "$weights" "$arm"
  done
done
shasum -a 256 "$g"/{continued,spectral,guided}/*/* > "$g/weights.sha"
for h in teacher extra; do
  mkdir "$g/$h"
  flag=""
  if [[ $h == teacher ]]; then flag=--detail; fi
  "$fit" scripts/qwen_image21_phase_teacher.py "$r" "$g/archive" "$g/$h" "$QWEN" \
    $flag > "$g/$h/run.log"
done
for m in qwen ideogram; do
  weights=$QWEN
  if [[ $m == ideogram ]]; then weights=$IDEOGRAM; fi
  "$fit" scripts/qwen_image21_phase_detail_bench.py "$r" "$lab/tuned" "$f/regional" \
    "$g" "$m" "$weights" "$j/decode" > "$g/bench-$m.json"
  for file in "$r/out/$m"/*_{regional,gated}.f32 "$r/png/$m"/*_regional.png; do
    cmp "$file" "$a/${file#"$r/"}"
  done
done
for h in teacher extra; do
  for file in "$g/$h/out/qwen"/*_refined.f32; do
    name=${file##*/}
    cp "$file" "$r/out/qwen/${name%_refined.f32}_$h.f32"
  done
done
shasum -a 256 "$r"/out/*/*.f32 "$r"/png/*/*.png > "$g/frozen.sha"
for m in qwen ideogram; do
  mkdir -p "$g/replay/$m"
  files=("$r/out/$m"/*_{continued,spectral}.f32)
  if [[ $m == qwen ]]; then files+=("$r/out/$m"/*_{guided,teacher,extra}.f32); fi
  run_codec decode "$m" "$g/replay/$m" "${files[@]}"
  for file in "$g/replay/$m"/*.png; do
    case "$file" in
      *_teacher.png|*_extra.png) cp "$file" "$r/png/$m/" ;;
      *) cmp "$file" "$r/png/$m/${file##*/}" ;;
    esac
  done
done
cp "$a/rows.json" "$r/"
for d in frames masks oracle; do ln -s "$a/$d" "$r/$d"; done
for m in qwen ideogram; do
  cp "$a/refine-$m.log" "$r/"
  cp "$a/out/$m"/*_refined.f32 "$r/out/$m/"
  cp "$a/png/$m"/*_{a,b,gated,refined}.png "$r/png/$m/"
  arms=(regional continued spectral)
  if [[ $m == qwen ]]; then arms+=(guided); fi
  for arm in "${arms[@]}"; do
    "$score" scripts/qwen_image21_phase_student_audit.py "$r" "$m" \
      --method "$arm" --localize > "$g/$arm-audit-$m.json"
  done
  arms+=(refined)
  if [[ $m == qwen ]]; then arms+=(extra teacher); fi
  "$score" scripts/qwen_image21_phase_detail_audit.py "$r" "$m" \
    --methods "${arms[@]}" > "$g/details-$m.json"
  "$score" scripts/qwen_image21_phase_multi_audit.py "$r" "$m" \
    --controls --methods b gated "${arms[@]}" > "$g/regions-$m.json"
  for metric in score background; do
    "$score" "scripts/qwen_image21_phase_$metric.py" "$r" "$m" \
      --methods gated "${arms[@]}" > "$g/$metric-$m.json"
  done
done
shasum -a 256 -c "$g/frozen.sha" "$g/weights.sha" > "$g/checked.log"
```
