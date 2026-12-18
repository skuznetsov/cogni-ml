# Metal kernel audit on M2 Max

## Qwen Image reverse Q5_K crossover and cold peaks on December 18

The same release binaries and test selector as the December 17 crossover
ran on M2 Max at `2db3f185` (documentation only since `a026016d`).
A is 32×32 and B is 64×16 for cached Q5_K gate/up. After type B and A
warmups, one resident Studio session reversed every original pair.
Both paths used the Q4 GGUF, Q8 Vec4, 1024×1024 and 12 Euler steps.

| Prompt (seed) | Order | Wall A → B (s) | Denoise A → B (s) | Active MHz A → B |
|---|---|---:|---:|---:|
| type (1729) | BA | 287.290 → 290.818 | 268.912 → 272.325 | 1188.2 → 1166.1 |
| layout (2917) | AB | 287.385 → 287.650 | 269.011 → 269.454 | 1184.2 → 1175.5 |
| materials (4231) | BA | 286.190 → 284.270 | 267.712 → 265.726 | 1193.0 → 1194.3 |
| scene (6043) | AB | 288.276 → 287.624 | 269.726 → 268.886 | 1185.5 → 1180.8 |

Warm mean wall was 287.285 → 287.590 s (+0.11%). All four pairs met
the prior 3% active frequency and 1 °C PMU die bounds. Warm physical
peaks were 17.187 → 17.226 GiB. Across both orders B used 2.50% less
wall time at 1.63% higher mean clocks. Across the six of eight pairs
within bounds B saved 1.744 s per frame (0.59%). Summed GPU seconds ×
active MHz changed by −0.88% on steps 2–12 and +0.03% on step 1 across
both orders. This clock sensitivity check supports a small cached
benefit. Full-request gains varied by order. Keep 32×32 as default.

Four fresh process groups ran type in BA then AB order. The fourth
cold start doubled as the first warmup. OS caches were untouched.
Peak physical footprint across Studio and its two workers reached
27.3514, 27.1662, 27.3895 and 27.3267 GiB in order.
The B minus A difference was +189.6 then −64.2 MiB. All peaks fell
31.7–33.6 s after the final latent write. At 15 ms median spacing each
sampled generation peak was within 1.9 MiB of its OS high-water mark.
Tracked Metal buffers peaked at
28,257,170,000 bytes every time. The earlier 0.46 GiB rise did not recur.

All 13 jobs matched frozen `q-A1` and the prior crossover byte for byte,
including 156 step latents, conditioning, final latents and both PNGs.
Every job selected the intended Q5_K pipeline 352 times without fallback.
Local evidence in `generation-quality/qwen-q5-reverse-cold-SG4MAd/`
includes `REPORT.md`, `frames.csv`, `steps.csv`, `warm-both.csv`,
`cold-pairs.csv` and `verify/audit.json`. Recheck after changes to
the driver, worker, shader, checkpoint or geometry.

## Qwen Image warm Q5_K crossover on December 17

At `a026016d` a benchmark-only selector set the existing Q5_K flag
before each serial Studio request. The same three processes handled
two excluded type warmups (A, B) and all eight measured frames on
M2 Max. A used 32×32 and B used 64×16 for cached gate/up. Both used
the Q4 GGUF, Q8 Vec4, 1024×1024, 12 Euler steps and latent capture.

| Prompt (seed) | Order | Wall A → B (s) | Denoise A → B (s) | Active MHz A → B |
|---|---|---:|---:|---:|
| type (1729) | AB | 304.290 → 297.114 | 285.454 → 278.503 | 1127.5 → 1144.4 |
| layout (2917) | BA | 305.391 → 281.348 | 285.869 → 263.331 | 1118.4 → 1202.9 |
| materials (4231) | AB | 316.182 → 311.676 | 296.406 → 292.306 | 1087.3 → 1091.7 |
| scene (6043) | BA | 341.321 → 315.459 | 320.487 → 295.364 | 1005.1 → 1082.0 |

Mean wall fell from 316.796 to 301.399 s (−4.86%). GPU energy per
frame rose from 8.480 to 8.750 kJ (+3.19%). Both pairs within 3%
active frequency and 1 °C PMU die were A-first (−1.88% wall).
The two B-first pairs averaged +7.59% frequency and −7.72% wall.
The unchanged first step also used 3.94% less GPU time in B.
An exploratory sum of per-step GPU seconds × active MHz changed
by +0.05% on step 1 and −1.02% on steps 2–12. Device-wide clocks
cannot isolate the tile effect. Keep B opt-in.

Sampled peak physical footprint across the three processes was
17.543 → 17.531 GiB. Both maxima were brief scene samples at ~50 ms
cadence. The shared session cannot resolve cold peak differences.
All eight warm requests hit the VAE cache without fallback and
selected the expected path 352 times each. Direct byte checks
matched 48/48 step latents, four final latents, four conditioning
bundles and both PNGs per pair, also against frozen `q-A1`.

Local evidence in `generation-quality/qwen-warm-q5-crossover-DYQvjK/`
includes `PLAN.md`, `selector.diff`, `REPORT.md`, `frames.csv`, `steps.csv`
and `verify/audit.json`. Repeat after worker, shader, driver, shape or
checkpoint changes. The December 18 run above reversed every pair.

## Qwen Image resident Q5_K C64T16 on December 17

The [opt-in worker path](qwen-image21-studio.md#q5_k-accumulator-geometry-on-cached-steps)
uses a distinct Metal pipeline for the input-first MM128 Q5_K gate/up
projection. The shared shader SHA-256 starts with `483118d4020ca462`.
One release worker built from `f770f9ca` plus this change ran both Studio
panels on M2 Max. The 64×16 panel ran first, then 32×32 in fresh
processes. Both used Q8 Vec4, the Q4 GGUF, 1024×1024 text generation
and 12 Euler steps. Times are seconds from submission to completion,
including step capture. Each pair lists stock → candidate.

| Prompt (seed) | Full request | Denoise | Steps 2–12 | VAE decode |
|---|---:|---:|---:|---:|
| type (1729, cold) | 326.885 → 290.051 | 270.874 → 232.375 | 239.440 → 206.970 | 19.551 → 20.286 |
| layout (2917) | 301.750 → 299.247 | 277.981 → 274.331 | 245.766 → 243.476 | 17.225 → 17.212 |
| materials (4231) | 305.627 → 303.462 | 286.395 → 284.536 | 253.036 → 251.538 | 16.565 → 16.216 |
| scene (6043) | 310.131 → 299.052 | 290.856 → 279.958 | 258.649 → 248.565 | 16.572 → 16.395 |

Full wall time fell from 1244.393 to 1191.812 s (−4.23%). Warm means
were 305.836 and 300.587 s (−1.72%). Even the unchanged first step
used 31.22 versus 24.64 GPU seconds on the cold request. One fixed
panel order leaves temperature and clock drift uncontrolled. Keep the
switch off by default.

The [balanced projection replay](../benchmarks/image_studio/q5k_mm128/README.md#accumulator-geometry)
used the worker specialization on the six saved inputs. Gate/up fell from
98.098 to 93.051 ms (−5.14%, 12/12 faster, A/A +0.16%). All 30 candidate
outputs matched the 384 MiB references. The difference extrapolates to
1.78 s over 352 calls at that replay rate.

The sampled peak across Studio, conditioning and generation rose from
26.811 to 27.274 GiB at 50 ms intervals. Both peaks occurred within
two seconds of finishing the cold request. The generation process
physical high-water mark rose from 26.650 to 27.110 GiB. Peak tracked
Metal buffers were identical at 28,257,170,000 bytes. No new staging
buffer was introduced. The physical difference remains unexplained.

Each request encoded 352 projections on the selected Q5_K path and
1,056 Q8 Vec4 projections. Both sets of workers stayed resident with
three warm VAE hits each and no fallback. Direct byte comparisons
between arms and against frozen `q-A1` matched all 48 step latents,
four final latents, four conditioning bundles and both PNG outputs
per prompt. The model-backed spec also switches pipelines in one
process and checks that a 129-row call stays on stock.

Local evidence in `generation-quality/qwen-resident-c64t16-MNfjIj/`
includes `REPORT.md`, `frames.csv`, `steps.csv`, `verify/audit.json`,
`replay/summary.json` and `release.sha256`. Repeat after GPU, worker,
shader, shape or checkpoint changes. The warm crossover above leaves
the cold peak comparison open.

## Qwen Image Q5_K MM128 accumulator geometry on December 17

The [geometry replay](../benchmarks/image_studio/q5k_mm128/README.md#accumulator-geometry)
used the M2 Max input-first kernel at `c7707b90`. The Q4 checkpoint
provided Q5_K gate/up weights. The six saved inputs cover layers 0, 15
and 31 on type step 7 and scene step 12 at 1024×1024. Shapes below
count channels × tokens per SIMD group across both 64-token waves.
Each comparison uses its own matched stock 32×32 timings.

| Assignment | Operand fragments per K8 | Stock ms | Test ms | Time change | Faster groups |
|---|---:|---:|---:|---:|---:|
| 64×16 | 8 + 2 | 83.006 | 79.303 | −4.46% | 24/24 |
| 16×64 | 2 + 8 | 83.028 | 81.695 | −1.61% | 24/24 |
| 8×128 | 1 + 16 | 82.835 | 87.987 | +6.22% | 0/12 |
| 32×32, token index varies first | 4 + 4 | 82.892 | 82.949 | +0.07% | 1/12 |
| 32×32, striped channels | 4 + 4 | 82.799 | 82.864 | +0.08% | 7/12 |
| 32×32, striped tokens | 4 + 4 | 82.898 | 83.670 | +0.93% | 0/12 |
| 32×32, stock A/A | 4 + 4 | 83.147 | 83.181 | +0.04% | 13/24 |

Each arm ran ABBA and BAAB on every input. A second pass retested the
two fastest variants and A/A with scene first and the stock slot swapped.
The 64×16 projection took 4.48% less GPU time initially and 4.44% less
on confirmation. The median absolute A/A change was 0.22% combined.
The winner loads eight weight fragments and two activation fragments.
It uses the same 16 MMA updates per K8 as stock. The tests cannot
separate register allocation, scheduling and shared-memory effects.

All 552 projections matched the 384 MiB FP32 references byte for byte,
including 240 candidate dispatches and 312 stock dispatches. A separate
fault injection shifted the upper wave's weight operand. The checker
rejected byte 6,291,457 in row 64. Local `generation-quality/qwen-q5k-geometry-X0H7Ku/`
contains the group CSV, raw logs, swapped-slot driver and audit.
The replay covers full tiles only. The [resident test](#qwen-image-resident-q5_k-c64t16-on-december-17)
checks the corresponding worker route and full trajectory.

## Qwen Image Q5_K MM128 component replay on December 17

The [component probe](../benchmarks/image_studio/q5k_mm128/README.md)
used the input-first MM128 shader from `685a5b88` on M2 Max. It replayed
Q4 checkpoint gate/up inputs from type step 7 and scene step 12 at
1024×1024, layers 0, 15 and 31. Each comparison covers 12 balanced
ABBA/BAAB groups. Times are means of GPU milliseconds per projection.
Positive deltas mean longer execution.

| Intervention | Stock ms | Test ms | Change | Faster groups |
|---|---:|---:|---:|---:|
| Diagnostic, 8 MMA updates per K8 instead of 16 | 82.913 | 53.877 | −35.02% | 12/12 |
| Diagnostic, 24 MMA updates per K8 | 84.612 | 113.187 | +33.77% | 0/12 |
| Diagnostic, simplified decode using both byte streams | 82.966 | 80.286 | −3.23% | 11/12 |
| Diagnostic, reuse two weight panels throughout K | 84.548 | 73.884 | −12.61% | 12/12 |
| Omit first SIMD barrier | 82.940 | 82.919 | −0.03% | 7/12 |
| Omit middle SIMD barrier | 82.982 | 85.911 | +3.53% | 0/12 |
| Omit last SIMD barrier | 82.903 | 82.824 | −0.09% | 9/12 |
| Omit all three SIMD barriers | 83.026 | 85.990 | +3.57% | 0/12 |
| Add one threadgroup barrier per K32 | 82.975 | 91.696 | +10.51% | 0/12 |
| Interleave lower and upper MMA updates | 82.931 | 83.722 | +0.95% | 0/12 |
| Reconstruct five-bit code before scaling | 82.890 | 83.158 | +0.32% | 1/12 |
| Stage activations early | 85.602 | 88.664 | +3.58% | 0/12 |
| Stage weights early | 85.469 | 86.470 | +1.17% | 0/12 |
| Stage both panels early | 85.446 | 88.452 | +3.52% | 0/12 |
| Visit accumulators by weight fragment | 84.431 | 84.561 | +0.15% | 7/12 |
| Keep only the middle SIMD barrier | 84.041 | 83.983 | −0.07% | 7/12 |

The four diagnostic variants intentionally change results. The two MMA
tests preserve every other 8×8 output fragment. The raw-byte test also
removes metadata reads. The panel reuse test skips almost all weight
reads, decode and staging. Their effects overlap and cannot establish
an additive breakdown or an achievable time reduction. The extra fence
measures the cost of additional synchronization. The shared panels and
output scratch retain their required cross-group barriers.

All 864 exact outputs matched the six saved FP32 references. Another
120 diagnostic outputs passed their separate checks. The two panels
had median absolute A/A changes of 0.20% and 0.25%. Keep the current
K32 schedule. No exact change inside the projection showed an improvement
beyond that variation.

The separate gate/up plus SwiGLU trial kept the existing FP16 rounding
and delayed widening to FP32 until the consumer load. The intermediate
occupied 192 MiB instead of 384 MiB. The forward and swapped-label runs
took 0.12% and 0.08% less time. Across both runs the pair fell from
84.482 to 84.401 ms, winning 44 of 48 groups. The A/A median absolute
change was 0.049%. All 420 chains matched both the saved projection
and the warmed stock activation, including 108 half-buffer chains.
This is a memory candidate. The benchmark allocated both buffers and
cannot establish a worker peak or frame-time reduction.

Local evidence in `generation-quality/qwen-q5k-mm128-i5FlY4/` includes
`REPORT.md`, `groups.csv`, `handoff_both.csv`, `reverse.py` and source
hashes. The parser rejected two exploratory panels after detecting an
in-place reversal of the arm list. Both were rerun with a nonmutating
reversal. Recheck after compiler, schedule, shape, rounding or device changes.

## Qwen Image Q5_K four-channel replay on December 17

The [Q5_K replay](../benchmarks/image_studio/q5k_vec4/README.md) used
the Q4 checkpoint and the input-first MM128 shader from `71f174c6` on
M2 Max. The saved 1024×1024 inputs cover type step 7 and scene step 12
of 12, layers 0, 15 and 31. Stock captures matched the saved Studio
latents at the first and selected steps. Only the weight staging changed.
The 66 MiB packed matrix stays compressed until the threadgroup loads
each K32 panel. The original K8 MMA sequence and stores are unchanged.

| Loaders | Stock ms | Prepacked ms | Change | Matched stock ms | Pack + project ms | Change | A/A median absolute change |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 84.040 | 86.063 | +2.41% | 83.535 | 86.467 | +3.51% | 0.19% |
| 128 | 82.809 | 83.176 | +0.44% | 82.828 | 84.430 | +1.93% | 0.09% |
| 256 | 83.222 | 88.947 | +6.88% | 82.905 | 90.184 | +8.78% | 0.14% |

Each cell reports mean GPU time per projection against controls in the
same balanced groups. The prepacked route won 0 of 72 groups. Including
packing in the same command buffer won 0 of 36. All 630 outputs matched
the six saved FP32 tensors byte for byte, including 252 candidate outputs,
controls and warm-ups. Eighteen of those candidate checks started from
poisoned packed weights. The 18 saved candidate files also passed `cmp`.

Keep the existing Q5_K path. The stock kernel already shares a decoded
panel across 128 rows. This experiment cannot isolate the cost of the
remaining MMA and staging work or predict whole-frame timing. Revisit
if the tile, staging algorithm, device or projection shape changes.
Local evidence in `generation-quality/qwen-q5k-vec4-CgxEiw/` includes
`REPORT.md`, `audit.json`, `groups.csv` and the six cases in `final/`.

## Resident Qwen Image Q8 on December 17

A single release build based on `0cccc1dd` ran the four
[Studio prompts](../benchmarks/image_studio/cases.json) on M2 Max at
1024×1024 and 12 steps with staged attention and the Q4 checkpoint.
The [interleaved route](qwen-image21-studio.md#interleaved-q8-projections-on-cached-steps)
ran first (B), followed by a fresh Studio process with the original layout
(A). The only changed compute setting was `QWEN_IMAGE21_Q8_VEC4`. Each
process kept its conditioning and generation workers through all four
requests. The first request was cold. All three subsequent VAE loads
hit the cache.

| Prompt | A wall s | B wall s | A denoise s | B denoise s | A steps 2–12 s | B steps 2–12 s |
|---|---:|---:|---:|---:|---:|---:|
| type | 360.377 | 295.317 | 302.377 | 233.332 | 270.656 | 207.326 |
| layout | 347.906 | 307.640 | 322.987 | 283.347 | 291.096 | 251.897 |
| materials | 340.771 | 311.840 | 321.445 | 292.205 | 286.393 | 258.973 |
| scene | 339.415 | 306.911 | 319.548 | 287.588 | 286.808 | 254.647 |

Wall time fell from 1388.470 to 1221.707 seconds (12.01%). The cold
request exaggerates the difference. Its unchanged first step took
31.638 seconds on A and 25.726 on B. Across the three warm requests,
wall time fell 9.89%, the first step fell 2.08% and cached steps fell
11.43%, including all packing. Each of the 44 cached steps was faster
on B. These measurements share one run order and GPU conditions can
drift. Keep the route opt-in pending a reversed-order replication.

Each B job recorded 1,056 packed projections (11 steps × 32 layers ×
three projections) and one 17 MiB private Metal allocation. A recorded
none. Both generation workers reached the same lifetime Metal buffer
high-water mark of 28,257,170,000 bytes. The peak simultaneous physical
footprint of Studio, conditioning and generation sampled at about 20 Hz
was 27.305 GiB on A and 27.152 GiB on B. Sampling began after worker
startup and joined B during the first denoise. Darwin's generation-only
lifetime peaks were 27.142 and 26.989 GiB. Treat the small footprint
difference as measurement variation. A half-second process-tree sampler
missed the brief cold peak.

Byte comparisons passed for conditioning, all 48 step latents, four
final latents and all native and served PNGs, both between arms and
against the saved q-A1 controls. No fallback occurred. The serial encoder
test also alternated two distinct matrices and checked both results
against the original pipeline. The updated projection replay on type
step 7 matched 234 outputs across nine inputs, with 36 of 36 balanced
groups favoring the interleaved reads (−23.75% excluding packing).

Local evidence in `generation-quality/qwen-resident-vec4-H8ASu1/`
includes `release.sha256`, `REPORT.md`, `frames.csv`, `steps.csv`,
`verify/audit.json`, the driver and the replay. Recheck byte equality
and memory after shader, cache lifetime, command scheduling, model,
geometry or device changes.

## Qwen Image 2.1 four-channel Q8 replay on December 17

The [replay](../benchmarks/image_studio/q8_vec4/README.md) isolates the Q8_0
4×8 static projectors at `bf94aee6` on M2 Max. Each SIMD lane reads the same
K position in four adjacent output channels. Interleaving the int8 values
and separately grouping the original FP16 scales permits `char4` and `half4`
loads. The K32 loop, multiply order, FP32 accumulators and reductions are
identical in the generated Metal sources.

We replayed stock 1024×1024 Studio inputs from a 12-step schedule. Step 1
rebuilt the prefix. The selected cached step started at its saved incoming
latent. Both stock Euler outputs matched the saved latents in each capture
and all 65 prefix buffers stayed unchanged. Layers 0, 15 and 31 supplied
Q and K before RoPE and the attention output projection. The second test
rebuilt the benchmark, reversed the fixture order and reused those inputs.

| Run and input | Stock GPU ms | Interleaved GPU ms | Time delta | A/A median absolute delta |
|---|---:|---:|---:|---:|
| First, type step 7 | 77.965 | 59.607 | −23.55% | 0.43% |
| First, scene step 12 | 83.508 | 63.913 | −23.46% | 0.17% |
| Repeat, scene step 12 | 66.451 | 50.843 | −23.49% | 0.61% |
| Repeat, type step 7 | 61.624 | 47.378 | −23.12% | 0.75% |

Mean GPU time per projection fell 23.50% and 23.31% respectively. Each
run had 72 balanced four-dispatch groups, all favoring the new layout.
Absolute GPU times varied across runs. Compare within groups. The probe
matched 18 distinct 64 MiB tensors byte for byte across 936 dispatches,
including duplicate controls and warm-ups. Separate file comparisons
passed. The weight and output checks rejected single-bit changes in a
quant, a scale and the final output byte.

The packer took 0.329 ms per 17 MiB matrix on the first panel (median of
warm medians, timed separately). It never expands weights to floating
point. The resident experiment above tests a single reusable buffer.
Retaining 96 packed matrices would cost 1.594 GiB.

Local evidence under `generation-quality/qwen-q8-vec4-q82Qhv/` includes
`REPORT.md`, `loads.diff`, `audit.json`, `groups.csv`, `bytes.csv`, the capture
tool, saved fixtures and `repeat/audit.json`.

## Warmed Studio energy and throughput repeat on December 17

The [paired benchmark](../benchmarks/image_studio/README.md) repeated
staged (A) and direct (B) K/V reads on M2 Max with the native paths at
`b388c04f`. Each of eight fresh Studio instances ran a full warm-up,
then two timed requests. All 24 renders used 1024×1024 and 12 steps.
The type and layout pair ran A then B for Qwen and B then A for Ideogram.
The materials and scene pair reversed the order. Each model used four
distinct prompts per arm. The rates below exclude warm-ups and include
the short gap between consecutive measured requests.

| Model and route | Wall s/frame | GPU J/frame | Frames/h | GPU W | Denoise s | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|
| Qwen Image 2.1 Q4 A | 293.997 | 10869.1 | 12.245 | 36.98 | 273.567 | 17.540 |
| Qwen Image 2.1 Q4 B | 297.464 | 10503.6 | 12.101 | 35.32 | 277.276 | 17.675 |
| Ideogram 4.6 Dev NF4 A | 328.712 | 10436.5 | 10.950 | 31.76 | 306.282 | 10.881 |
| Ideogram 4.6 Dev NF4 B | 307.904 | 10382.0 | 11.690 | 33.72 | 284.739 | 10.875 |

Qwen B took 1.18% longer while using 3.36% less GPU energy on average.
It was slower and used fewer joules on type and layout. Both signs
reversed on materials and scene. The mean of the frame active frequencies
fell from 1247 to 1172 MHz. Clock and order effects limit attribution.
Keep Qwen direct reads opt-in.

Ideogram B cut elapsed time by 5.78–6.78% on every prompt and improved
throughput by 6.75%. Mean active frequency fell from 1235 to 1203 MHz.
Mean GPU power rose by 6.20% and GPU energy per frame changed by −0.52%.
The previous panel measured +1.61% energy. These runs support the existing
direct path inside the ordered gate. A repeatable energy saving remains
unproven.

All eight measured pairs matched byte for byte on conditioning, 96 step
latents, eight final latents and eight served PNGs. All 24 native and
served PNG pairs matched. Worker and Metal traces confirmed the expected
routes without fallback. Peak memory is the maximum sampled process-tree
footprint across the four measured frames. GPU energy is device-wide.
Measured coverage was at least 99.977%. A separate interval sweep over
7,522 samples reproduced the totals within 0.000001 J. Moving both edges
by up to one second changed the energy deltas by under 0.03 percentage
points. This tests integration sensitivity, not hardware accuracy.

The local evidence is under `generation-quality/studio-energy-kob7ur/`
in `report/`, `final-audit.json` and `final-metal.json`. Recheck after
changes to power sampling, hardware, solver, shape, worker residency or
kernel selection. A two-frame block does not establish thermal equilibrium.

## Qwen Image 2.1 direct attention experiment on December 17

The [Ideogram comparison](#ideogram-46-dev-direct-attention-on-december-17)
also ran the four prompts through Qwen with the same release patch, block
order, sizes, seeds and steps. The resident worker reused its VAE. With
the split first pass and uniform cache hits enabled, the control traced
32 masked text, 32 dense and 352 cached image launches per job.
`QWEN_IMAGE21_ATTENTION_DIRECT=1` kept the 32 text launches and used
384 direct image launches. The latter visit each real key in order,
using the existing softmax recurrence without staging K/V.

| Qwen metric | Staged | Direct | Change |
|---|---:|---:|---:|
| Mean denoise GPU commands, s | 296.095 | 298.663 | +0.87% |
| Mean native denoise, s | 298.179 | 300.395 | +0.74% |
| Mean enqueue to terminal, s | 319.913 | 322.071 | +0.67% |
| Max sampled tree footprint, GiB | 17.324 | 17.244 | −0.080 GiB |

The isolated attention probe saved 8–9% on type and layout. In Studio
only layout and materials finished sooner. Type and scene lost time.
All conditioning, 48 step latent pairs, final FP32 latents and both
native and served PNGs matched byte for byte without fallback.
The longest sample gap was 1.485 s. The main panel lacks paired Qwen
power telemetry. A separate type repeat used 7.31% more GPU energy
with direct reads, under different thermal conditions.

A step-7 replay of type started each trial from the saved step-6 state.
The ABBA then BAAB runs preserved the flow, the 65 prefix buffers and
the step-7 latent. Mean GPU time fell from 22.097 to 21.923 s (−0.79%).
Only one of four neighboring pairs met the thermal screen. It saved
3.85%. This small sample does not establish a full-render gain. Keep
direct reads opt-in and recheck on changes to device, model, driver,
shape or command scheduling. See `generation-quality/denoise-both-81u8jP/`
for `attention/q-screen.log`, `metal-steps.csv`, `denoise.csv`,
`repeat-check.log` and `replay/REPLAY.md`.

## Ideogram 4.6 Dev direct attention on December 17

On M2 Max the existing `IDEOGRAM46_ATTENTION_LONG_ORDERED=1` path
now reads K/V directly for 1024×1024 text-only requests with 4,097
through 4,608 joint rows. The original attention mode must be selected.
The kernel groups consecutive query pairs by head, eliminates threadgroup
staging and barriers, and broadcasts the two online softmax updates from
lanes 0 and 1. It preserves key order and all eight reductions per score.
Set `IDEOGRAM46_ATTENTION_LONG_DIRECT=0` to restore staged querypair16.
The outer ordered mode remains opt-in.

The release comparison used `2176503c` plus local
`generation-quality/denoise-both-81u8jP/measured.patch` with SHA-256
`abb9b213af17970909e1db631d36caf7bcf31d83a4adbbbe5ceb3bad29e0c287`.
Both arms used the same binaries, VAE reclaim defaults, NF4 long
projections, W64 and fused gate/up. Each block started a new Studio,
warmed up at 512×512, then ran two 1024×1024 images at 12 Euler steps.
Type 1729 and layout 2917 ran staged then direct. Materials 4231 and
scene 6043 ran in reverse. Only the direct flag changed between arms.
The conditioning worker stayed warm. Denoising and decoding ran in
separate processes.

| Ideogram metric | Staged | Direct | Change |
|---|---:|---:|---:|
| Mean denoise GPU commands, s | 355.396 | 319.599 | −10.07% |
| Mean native denoise, s | 356.284 | 320.492 | −10.05% |
| Mean enqueue to terminal, s | 382.566 | 346.557 | −9.41% |
| Max sampled tree footprint, GiB | 10.879 | 10.897 | +0.018 GiB |
| Estimated GPU energy per frame, Wh | 2.552 | 2.593 | +1.61% |

Each prompt finished sooner, but materials saved only 0.35 s. There
was one measurement per arm per prompt. None of the four pairs passed
every thermal matching tolerance. The mean active GPU clock was 1,070 MHz
in both arms. Mean PMU die temperature fell from 64.8 to 63.6 °C while
mean GPU power during denoising rose from 24.13 to 27.07 W. These are
device-wide estimates. They do not establish an energy saving.

To control for drift, a second test replayed the same first-step layer
inputs from type. Each pair of layers ran ABBA or BAAB. Only the staged
output advanced to the next pair. All 17 boundaries had identical hidden
bytes and lower mean GPU time for direct reads. The sum fell from 28.381
to 26.347 s (−7.17%) at 1,101 versus 1,075 MHz. This test excludes
conditioning, decoder and PNG work.

The Studio audit compared conditioning, all 48 step pairs, final FP32
latents, native PNGs and served PNGs byte for byte. All matched with
no fallback. GPU intervals cover 17 command buffers per step and are
included in denoise time. Footprint sums use complete simultaneous
samples and may miss short peaks. See the local run directory above
for `runner/baseline-env.json`, `RESULTS.md`, `METAL.md`, `audit.json`,
`replay/REPLAY.md`, `THERMAL.md` and `ENERGY.md`. Recheck performance
and parity on other devices, drivers, weights, shapes or schedules.

After the default changed, the rebuilt worker ran without the direct
flag. The 512×512 warm-up skipped the new shader. The 1024×1024 type
job selected it. Both jobs matched both arms on every step, final
latent, conditioning and PNG. This extra type run took 299.42 s and
had no paired control. It is excluded from the means above. See
`promoted/check.json` and `promoted/final.patch` in the same directory.

## Default VAE scratch reclamation on December 16

The follow-up on `6e5ed1b6` compared explicit `COGNI_IMAGE_VAE_RECLAIM=0`
with an unset variable using the same release decoder in each arm.
It replayed the four frozen 1024×1024 final latents per model from the
12-step Studio panel below. Qwen reused a decoder after a 512×512 warm-up.
Ideogram started one file decoder per image. The run order was control
then default for type and layout, reversed for materials and scene.

| Model | Mean decode s, off / default | Maximum decoder process footprint GiB, off / default |
|---|---:|---:|
| Qwen Image 2.1 | 15.539 / 15.616 | 26.307 / 16.164 |
| Ideogram 4.6 Dev | 17.693 / 17.704 | 19.658 / 10.646 |

All eight FP32 pixel pairs and PNG pairs matched byte for byte, including
PNG comparisons with Studio. The default trades a small decode cost for
lower peak memory on these paths. This replay measures the decoder alone.
See `generation-quality/dit-warm-w1ivje/replays/data.csv` and
[scope and rollback](qwen-image21-studio.md).

## Warm Studio VAE scratch on December 16

The cold Qwen path on `ff8f0f85` already reclaimed scratch during
prefetched decodes. A cache hit skipped that collection. In the warm
control, decoder loading rounded to zero while process footprint still
peaked during decode. The [reclamation setting](qwen-image21-studio.md)
reuses the existing collection after the fourth upsample. Ideogram
collects after the last upsample convolution and each of three
full-resolution residual blocks. Only completed synchronous operations
cross these boundaries. The current activation and weights remain live.

The same release executables ran with `COGNI_IMAGE_VAE_RECLAIM=0` (A)
and `1` (B). Each model ran A01, B01, B23, A23 serially. Each block
started a fresh Studio, warmed it at 512×512 and served two measured
1024×1024 images at 12 steps. Warm-up used two steps for Qwen and 12
for Ideogram. The text worker stayed resident within each block.
Qwen used hybrid binding, split first attention, uniform cached attention,
wide VAE, cold overlap off and the same generation worker on both cache
hits. Ideogram used contiguous implicit MMA with wide tiles off. Its
file route launched a new decoder for each request. Neither model used
a worker fallback.

Studio time spans enqueue to the observed terminal status. Decode time
includes collection. Peak is the maximum concurrent process-tree physical
footprint sampled within that request. All 16 peaks occurred during decode.

| Model and seed | Studio s A / B | Denoise s A / B | VAE decode s A / B | Peak GiB A / B |
|---|---:|---:|---:|---:|
| Qwen type 1729 | 277.76 / 320.26 | 254.60 / 297.84 | 19.33 / 19.79 | 27.15 / 16.99 |
| Qwen layout 2917 | 387.54 / 356.51 | 359.32 / 334.04 | 20.46 / 19.99 | 27.30 / 17.13 |
| Qwen materials 4231 | 318.98 / 330.95 | 294.99 / 309.32 | 20.21 / 18.94 | 27.45 / 17.03 |
| Qwen scene 6043 | 339.30 / 354.04 | 309.54 / 331.34 | 20.79 / 18.37 | 27.59 / 17.08 |
| Ideogram type 1729 | 368.49 / 329.51 | 342.92 / 307.68 | 21.83 / 18.28 | 19.87 / 10.83 |
| Ideogram layout 2917 | 342.02 / 339.28 | 311.08 / 317.70 | 18.81 / 17.92 | 19.89 / 10.85 |
| Ideogram materials 4231 | 333.49 / 331.99 | 309.98 / 310.41 | 19.96 / 17.96 | 19.84 / 10.85 |
| Ideogram scene 6043 | 341.76 / 340.36 | 310.29 / 317.76 | 18.77 / 17.96 | 19.85 / 10.86 |

Median sample intervals were 30–35 ms per job. Gaps reached 3.64 s,
so short spikes can be missed. The maximum reported lifetime physical
footprint of a Qwen generation worker fell from 27.417 to 16.988 GiB.
The corresponding Ideogram decoder maximum fell from 19.659 to
10.644 GiB. Tracked Metal allocation peaks fell from 26.511 to 16.371
and from 19.607 to 10.595 GiB respectively. Worker counters span the
worker lifetime. They are separate from the sampled process-tree totals.

Every final FP32 latent, conditioning payload and PNG matched byte for
byte in all eight pairs and against earlier controls. All 48 Qwen step
pairs matched. Ideogram recorded step timings and final latents only.
Separate Ideogram replays of the layout latent matched in float RGB and
PNG with both ordinary and implicit MMA convolutions.

Mean Qwen decode fell from 20.197 to 19.271 s while Studio time rose
from 330.895 to 340.439 s. Denoise alone rose by 13.522 s on average.
Ideogram decode fell from 19.843 to 18.027 s and Studio time from
346.443 to 335.285 s. With one pair per prompt and variation before
decode, these timings do not establish an end-to-end speedup. The initial trial used an explicit opt-in. Repeat after changes to GC, hardware, Metal dispatch,
geometry, checkpoints or worker lifetime. Local evidence is under
`generation-quality/warm-vae-s4HpGd/` in `RESULTS.md`, `timings.csv`,
`audit.json`, `challenge.log` and the per-request logs.

## Overlapping cold VAE reads on December 16

On `ffcf1af1` the first decoder load traversed a file mapped with
`MADV_RANDOM`. On four fresh APFS clones of the VAE on the external SSD,
two plain decoder constructions took 13.102 and 13.095 s. Both incurred
61,788 page-ins above the initial counter. In the middle two trials,
reading the decoder prefix in 1 MiB chunks first cost 1.080 s and left
0.914 and 0.912 s of decoder construction. This isolates the effect of
sequential I/O from the time hidden behind GPU work.

An initial Studio pilot started the read at the beginning of step 12.
All 1.067 s of reading fit inside denoise, yet decoder construction
still took 8.483 s. A 28 s idle delay in isolation retained the pages
and left 0.925 s of decoder construction. Elapsed time alone did not
explain the pilot. The pilot was excluded. Its worker memory probe read
logical writes. We checked the SDK offset for the final probe using
`ri_lifetime_max_phys_footprint`. The audit rejects a peak below any
measured footprint for that worker.

The [opt-in worker](qwen-image21-studio.md) starts reading just before
the final four-layer Metal command of the last target pass. It sorts and
merges the 128 still-image decoder tensors into five file ranges totalling
1,012,281,936 bytes. One CPU thread reuses a 1 MiB buffer. No second
decoder or private copy of all weights is retained. Metal weights are
constructed on the owner thread after DiT release. The read is advisory
and the regular decoder still validates and consumes its own checkpoint.

Prefetch alone failed the memory gate. Across four cold Studio pairs,
mean exposed load fell from 13.082 to 0.936 s, but maximum sampled
footprint went from 27.277 to 27.307 GiB (+31.6 MiB) despite equal
Metal peaks. In an isolated scene replay, 224 buffers remained live
after the fourth upsample. One collection reduced that count to 130
before the last full-resolution residual block. Tracked peak fell
from 26.06 to 15.92 GiB. Both PNGs matched. The revised cold path
includes that collection in the decode timer.

### Cold Studio pairs with scratch reclamation

The same release worker ran with `QWEN_IMAGE21_VAE_OVERLAP=0` (A)
and `1` (B). Both used hybrid DiT binding, split first attention,
uniform cached attention, wide VAE and 12 Euler steps at 1024×1024.
Order was AB, BA, AB, BA. Each request used fresh Studio and worker
processes and separate external SSD clones. All clones started with
zero resident pages for DiT (363,717 pages) and VAE (82,458 pages).
Text encoder storage was shared. Studio time spans enqueue through
terminal polling. VAE load includes the wait for the reader.

| Prompt and seed | Studio s A / B | Denoise s A / B | VAE load s A / B | Decode s A / B | Peak GiB A / B |
|---|---:|---:|---:|---:|---:|
| type 1729 | 316.13 / 338.13 | 260.32 / 298.57 | 13.035 / 0.922 | 19.96 / 17.07 | 27.03 / 16.98 |
| layout 2917 | 341.17 / 332.56 | 299.76 / 310.16 | 12.968 / 0.953 | 20.87 / 17.46 | 27.01 / 17.20 |
| materials 4231 | 349.62 / 330.62 | 293.29 / 291.88 | 12.917 / 0.942 | 19.76 / 17.26 | 27.36 / 17.30 |
| scene 6043 | 333.01 / 321.61 | 295.54 / 299.53 | 12.874 / 0.916 | 19.02 / 16.47 | 27.36 / 16.93 |
| Mean | 334.98 / 330.73 | 287.23 / 300.03 | 12.948 / 0.933 | 19.90 / 17.06 | 27.19 / 17.10 |

All four reads finished before denoise ended. They took 1.068 s on
average with no measurable wait. The process disk read counter reached
its plateau about 2.05 s before decode. Page-ins between the last step
and the memory peak fell from 61,788–61,811 to zero. Sequential access
accounts for most of the 12.015 s reduction in exposed load. Only
1.068 s of actual reading overlapped GPU work.

The sum of step 12, DiT release, VAE load, decode, PNG write and
latent dump fell on every prompt, averaging 58.27 versus 42.70 s.
Full requests saved 4.25 s on average (1.27%). GPU commands in steps
1–11 averaged 259.99 versus 273.49 s before the callback could run.
On type alone those commands took 38.31 s longer in B, which finished
22.00 s later overall. One pair per case cannot establish a stable
whole-request gain. Keep this option off by default.

Peak is the largest sampled sum of Studio, conditioning and generation
physical footprints. The 0.5 s sampler was supplemented by an independent
sampler during the last two steps and decode (median interval 25 ms,
largest gap 111 ms). Samples may miss short peaks and exclude uncharged
system file cache. Maxima fell from 27.36 to 17.30 GiB. The generation
worker lifetime high-water mark fell from 27.19 to 17.13 GiB and tracked
Metal buffers from 26.32 to 16.18 GiB. All three measures fell on every
pair. They overlap and must not be summed.

All 48 post-Euler samples, conditioning, final latents and both native
and served PNGs matched byte for byte. The audit checked the previous
hybrid and frozen references, actual attention dispatch, command counts,
cold starts and absence of fallback. A one-bit mutation, wrong dispatch
and missing overlap markers were rejected.

A separate two-decode replay reused one decoder for scene and materials.
After each request and collection, 128 weight buffers remained.
Both PNGs matched. The cache hit skipped prefetch and early collection,
so the isolated Metal high-water mark rose from 15.92 to 26.06 GiB.
The lower peak in the table applies only to cold requests.

Unset the flag or set it to `0` and restart the worker to roll back.
Recheck after device, storage, model, driver, geometry, memory pressure,
GC or command grouping changes. Local evidence under `generation-quality`
includes `qwen-vae-overlap-wqpNCE` for the prefetch-only trial and
`qwen-vae-reclaim-34Pgif/panel/RESULTS.md` for the final pairs.

## Hybrid DiT binding on December 16

Starting from `a88381ef`, use page-aligned weight views and one layer
of lookahead for the prefix build. After the first Euler update and
before the first cache hit, bind the same live GGUF mapping as one
Metal buffer. The switch checks the owner and constructs the new
wrapper before retiring the views. The layer stack must finish all
commands borrowing those views first. The prefix and samples stay live.

A cheap registration could defer work until the first GPU use. In
an isolated cold scene replay, registering the whole mapping took
0.693 ms and the process read counter stayed at 5,959,155,712 bytes.
Step 2 took 416.8 ms outside measured GPU commands on first use and
78.4 and 77.1 ms on two repeats. The three runs matched on flow,
post-Euler bytes and all 65 prefix buffers. This probe used the
general registration path. The worker uses an owner-checked transition.

The paired Studio run used a single release binary with
`QWEN_IMAGE21_PRESTEP_FAST=0` (A) and `hybrid` (B). Both used split
first attention, uniform cached attention, wide VAE and 12 Euler steps
at 1024×1024 on the M2 Max. Order was AB, BA, AB, BA. Each request
started fresh Studio and worker processes with a separate APFS clone
of the DiT on the external SSD. All eight clones started with zero of
363,717 pages resident. First-latent time starts at the end of DiT
loading. Studio wall includes conditioning through terminal status.

| Prompt and seed | Prestep s A / B | First latent s A / B | Denoise s A / B | Studio s A / B | Peak GiB A / B |
|---|---|---|---|---|---|
| type 1729 | 10.406 / 0.151 | 35.01 / 30.24 | 261.59 / 271.56 | 311.84 / 324.75 | 26.87 / 26.02 |
| layout 2917 | 10.434 / 0.147 | 39.13 / 29.72 | 288.39 / 271.17 | 337.85 / 317.83 | 26.71 / 26.55 |
| materials 4231 | 10.399 / 0.150 | 42.89 / 35.62 | 334.00 / 307.61 | 390.18 / 361.27 | 27.49 / 27.15 |
| scene 6043 | 10.396 / 0.156 | 39.16 / 31.11 | 279.15 / 276.18 | 329.97 / 326.98 | 26.28 / 27.47 |

Mean prestep fell from 10.409 to 0.151 s. Step 1 itself took 2.89 s
longer on average, leaving 7.37 s saved through the first latent
(39.05 to 31.68 s). The switch took 1.011 ms on average, counted
once in denoise between the first two step timers. To check for
deferred work, subtract measured GPU command time from elapsed time.
That difference includes host work, waiting and scheduling.

| Mode | Step 2 ms | Steps 3–12 ms per step | Switch and steps 2–12 outside GPU commands, ms |
|---|---:|---:|---:|
| Whole | 92.63 | 89.94 | 992.01 |
| Hybrid | 145.81 | 88.27 | 1029.50 |
| Windowed throughout, earlier panel | 149.51 | 145.53 | 1604.77 |

The last row is historical. In the paired run, step 2 took longer
on all four hybrid jobs, including 0.944 s more in GPU intervals
on average. Total elapsed time across steps 2–12 averaged 251.70
versus 249.91 s. Mean denoise fell from 290.78 to 281.63 s and Studio
wall from 342.46 to 332.71 s (2.85%). Three jobs finished earlier.
On type, the hybrid spent 14.72 s more in GPU commands across the
cache hits and finished 12.90 s later. On materials it spent 19.17 s
less in those commands. One pair per prompt cannot isolate clock
variation, thermal state or other system activity.

Peak physical footprint sums simultaneous Studio and worker samples
about every 0.5 s. Short peaks may be missed. The Metal buffer peak
reached 26.317 GiB in both arms. All 48 post-Euler pairs, conditioning,
final latents and native and served PNGs matched byte for byte, also
against frozen references. No fallback occurred. The audit rejected
one-bit mutations, incorrect dispatches and invalid switch timing.

Keep [hybrid binding](qwen-image21-studio.md) opt-in pending repeated
full-job gains without regressions. Recheck on changes to storage,
device, driver, memory pressure, weights, geometry or queue scheduling.
See the local `generation-quality/qwen-hybrid-4BLwvr/REPORT.md` for
timing CSVs, the runtime pin and the replay log.

## Cold DiT startup on December 16

On top of `0552b284`, the first BF16 text projection consumed 32 MiB of
weights. Its no-copy Metal buffer covered the entire DiT mapping on the
external SSD. The process read counter advanced from 614,400 to
5,959,131,136 bytes and resident pages rose from 38 to 363,717.
Submission to GPU start took 10.405 s. The projection itself ran for
16.13 ms. With the file already resident the delay fell below 0.5 s.

Binding only the pages of each weight cut projection time to 149 ms
but still took 35.96 s through the first Euler update. The waits moved
into the layer stack. The selected variant submits the next layer on
the same queue before waiting for the current one. It checks every
completion and drains outstanding work before releasing scratch.
On the cold scene replay, process reads by the end of text projection
fell from 5,959 to 68 MB. By the first latent both had read the full
file. Model open through that latent fell from 35.96 to 27.72 s.
With warm weights an ABBA replay averaged 27.86 versus 27.06 s.

The Studio panel used one release binary with explicit
`QWEN_IMAGE21_PRESTEP_FAST=0` (A) and `1` (B), split first attention,
uniform cache hits, wide VAE and 12 Euler steps at 1024×1024.
Each job used fresh processes and a private APFS clone of the same
GGUF with zero resident pages at preflight. Order was AB, BA, AB, BA.
First latent starts at the end of DiT loading. Studio includes
conditioning, denoising, decoding and polling through terminal status.

| Prompt and seed | Prestep s A / B | First latent s A / B | Denoise s A / B | Studio s A / B | Peak GiB A / B |
|---|---|---|---|---|---|
| type 1729 | 10.474 / 0.152 | 44.99 / 32.64 | 313.13 / 296.33 | 372.34 / 350.86 | 27.16 / 26.57 |
| layout 2917 | 10.397 / 0.143 | 40.64 / 32.93 | 293.60 / 293.10 | 344.87 / 345.51 | 25.96 / 27.11 |
| materials 4231 | 10.430 / 0.153 | 39.53 / 31.82 | 279.92 / 288.53 | 329.56 / 338.96 | 27.24 / 26.74 |
| scene 6043 | 10.429 / 0.154 | 39.85 / 31.54 | 288.11 / 289.67 | 336.87 / 338.56 | 26.40 / 27.29 |

Mean preparation fell from 10.433 to 0.151 s. Time through the first
latent fell from 41.25 to 32.23 s. Elapsed time across steps 2–12
rose from 252.39 to 259.63 s, including 6.63 s more in GPU intervals.
Each cache hit still used eight commands and 198 projection dispatches.
Mean denoising took 293.69 versus 291.91 s. Mean Studio time fell
from 345.91 to 343.47 s. Only type was faster overall. Its A job
also spent 4.68 s longer on conditioning and 1.28 s longer writing
the PNG. One pair per prompt cannot separate GPU clock variation,
system load and binding costs.

A separate native replay held scene step 2 and all 65 prefix buffers
fixed. In each block it rebound the weights once, ran a first use, then
repeated without rebinding. Across ABBA then BAAB, all 16 replays
matched the flow and Euler outputs and retained every prefix byte.
On the eight repeats, time outside GPU commands rose from 75.87 to
129.89 ms. The two orders added 53.91 and 54.13 ms, consistent with
about 0.6 s over eleven hits. Repeat GPU time averaged 23.49 versus
22.31 s, reversing the direction of the full-panel GPU difference.
The larger slowdown seen in Studio remains unattributed. An initial
probe using a custom autorelease pool crashed at pool teardown.
Those samples were excluded. The complete replay used the resident
worker's isolated thread and pool helper.

Peak physical footprint sums simultaneous samples of Studio and its
two workers about every 0.5 s. Short peaks may be missed. The worker's
Metal buffer peak matched per pair and reached 26.317 GiB. All 48
post-Euler latent pairs, conditioning, final latents and both native
and served PNGs matched byte for byte, including frozen references.
No fallback occurred. A negative control rejected one flipped bit and
an incorrect dispatch route.

Keep [the switch](qwen-image21-studio.md) opt-in until a repeated
full-job panel shows a consistent gain. The only worker source change
after the explicit A/B was to make the unset switch select A.
Recheck on changes to storage, device, memory pressure, driver,
weights, geometry or command scheduling. The local
`generation-quality/qwen-prestep-oszH8W/REPORT.md` links both timing
CSVs, the source pin and the isolation probes.

## Resident cache hits on December 16

This measurement starts at `ec7da495` and supersedes the historical
lane-state estimate below. A diagnostic replayed the real scene input
for steps 2, 7 and 12 with the original cache, serialized the dispatches
for attribution and matched each recorded post-Euler state. Each step
had 622 dispatches. Use the separate Studio times for end-to-end costs.

| Kernel | Launches per step | Mean GPU ms | Share |
|---|---:|---:|---:|
| Ordered Q16/K16 attention | 32 | 11083 | 50.79% |
| Q8_0 static 4×8 | 96 | 5970 | 27.36% |
| Q5_K input-first 128 | 32 | 2679 | 12.28% |
| Q6_K wide 128 | 64 | 1804 | 8.27% |

On fully visible image queries the new kernel groups work by head,
removes redundant query bounds checks and updates a single online
softmax state per lane. Lanes 0 and 1 broadcast the two queries.
Each query keeps the original four reductions in order, then the
per-key FP32 recurrence and the padded eight-key tail. All 64 timed
64 MiB outputs matched across the four prefix lengths. Median kernel
time fell 12.27–13.41%. Double-buffering K/V took 12.97–14.74% longer.
The four-block Q8 unroll matched bytes but regressed from 61.113 to
64.902 ms in a block-0 projection test. Keep Q8 and Q5_K unchanged.

A warm replay of scene step 7 alternated ABBA then BAAB over 32 layers.
The two blocks reduced mean GPU time by 5.60% and 6.72%. Overall GPU
medians were 22.05 and 20.71 s. Each trial preserved flow output,
the Euler update and all 65 prefix buffers. This replay used the same
shader before the host check was narrowed to square images.

The final release worker ran eight fresh Studio processes with the same
wide VAE and split first step, 1024×1024, 12 Euler steps, one image
per job. The only kernel toggle was
`QWEN_IMAGE21_ATTENTION_CACHED_UNIFORM=0` (A) or `1` (B). Orders
were AB, BA, AB, BA. Cached GPU is the sum over steps 2–12.

| Prompt | Cached GPU s A / B | Denoise s A / B | Studio s A / B | Peak GiB A / B |
|---|---|---|---|---|
| type | 273.24 / 250.06 | 301.23 / 294.15 | 359.38 / 350.52 | 26.94 / 26.66 |
| layout | 282.11 / 245.63 | 324.18 / 286.95 | 378.05 / 339.73 | 27.44 / 26.89 |
| materials | 271.30 / 234.80 | 313.22 / 274.40 | 364.62 / 323.39 | 26.49 / 26.49 |
| scene | 265.32 / 238.56 | 305.43 / 279.08 | 354.61 / 328.03 | 26.62 / 26.93 |

Average cached GPU time fell from 272.99 to 242.26 s (11.26%).
Elapsed time across these steps fell from 273.98 to 243.23 s.
Denoise fell from 311.01 to 283.65 s (8.80%). Studio POST through
terminal status fell from 364.16 to 335.42 s (7.89%). One pair per
prompt limits attribution. For example, Metal startup to first joint
assembly took 0.62 s in the first A job and 10.32–10.45 s in the other
seven, before the first optimized launch. The unchanged first step
averaged 28.94 versus 29.89 GPU seconds. Keep these costs in the totals.
For planning, the same-process replay provides a more conservative
estimate of the cached step improvement.

The physical peak sums simultaneous samples for Studio and both workers
at roughly 0.5 s intervals. Generation Metal buffer peaks matched to the
byte within each pair and reached 26.317 GiB. No request fell back.
Each B job issued 352 uniform launches across 11 cache hits. All 48
post-Euler state pairs and all four conditioning, final latent and PNG
pairs matched directly and against frozen references. With split and
uniform flags unset, a separate scene check built the joint prefix
and compared the first cache hit with the K16 rollback, including all
65 prefix buffers and both saved Euler states.

Use the [Studio switches](qwen-image21-studio.md) to reproduce or
disable this path. Keep the first-step split opt-in. Recheck after
device, compiler, model, cache layout, mask, shape or solver changes.
The cold-start study above covers the pre-step interval. Profile Q8
register pressure without increasing K unrolling. The local
`generation-quality/qwen-cached-jI4uuu/REPORT.md` links the timing
CSVs, dispatch breakdown, worker patch and byte audit.

## Follow-up on the resident path, December 16

Commit `9b3d8ab1` separated the LayerNorm broadcast from the partial sums.
The [resident split option](qwen-image21-studio.md) now admits only the
single unpadded 1024-square cache build. This follow-up uses that repair
and supersedes the earlier prototype's integration status below.

The same native release worker ran eight cold Studio jobs on M2 Max at
1024×1024, 12 Euler steps. A used the joint first pass and B split text
from image queries. Orders were AB, BA, AB, BA. GPU time is the sum of
completed layer-stack command intervals on step zero. Studio wall covers
the generation POST through terminal status, excluding the subsequent
HTTP image fetch. Peak is the largest sampled sum of physical footprints
of Studio, the text worker and the generation worker.

| Prompt | First GPU s A / B | Denoise s A / B | Studio s A / B | Peak GiB A / B |
|---|---|---|---|---|
| type | 33.12 / 27.03 | 287.81 / 287.32 | 350.22 / 343.24 | 27.09 / 27.53 |
| layout | 37.84 / 27.74 | 311.67 / 292.57 | 364.92 / 345.99 | 26.05 / 27.42 |
| materials | 41.74 / 29.52 | 329.08 / 311.79 | 382.53 / 364.77 | 27.12 / 27.06 |
| scene | 45.07 / 30.03 | 341.33 / 326.10 | 394.90 / 378.95 | 27.34 / 26.65 |

Every arm used the wide VAE and the resident generation worker without
fallback. Each A recorded 32 joint and 352 dense launches. Each B
recorded 32 masked text and 384 dense launches. All 48 FP32 post-Euler
pairs, four conditioning payloads, four final latents and four PNG pairs
matched byte for byte, including comparisons against the saved fixed
controls. The generation buffer peak matched exactly within each pair.

A separate diagnostic compared full flow, first Euler state, prefix
output and all 32 pairs of layer K/V buffers in memory on each prompt.
Each fixture used ABBA or BAAB after one shared A/B warm-up. All bytes
matched, and each first Euler state matched the corresponding Studio
dump. The four median GPU reductions ranged from 29.28% to 33.28% in
this isolated first-step probe. These runs exclude VAE and later steps.

In Studio the first-step GPU mean fell from 39.44 to 28.58 s. Mean Studio wall
fell from 373.14 to 358.24 s in this panel. Only one pair ran per prompt.
The earlier fixed-build repeats differed by 5.84–86.76 s within a prompt.
Keep the split opt-in pending replicated full-request gains. Recheck
after changes to hardware, weights, compiler, masking, solver or geometry.
See `generation-quality/qwen-split-studio-2Fdo6b/` for the local logs,
`timings.csv`, `verify_panel.py` and prefix comparison harness.

## Original audit

The sections below describe the earlier revisions and prototype results.
The LayerNorm repair and opt-in split above supersede their open integration
steps. The production default remains the joint first pass.

### Coverage and limits

The source audit covers Qwen4 at `db1a734d`, Inkling 2 there and at
`e931377e`, and Qwen Image 2.1 and Ideogram 4.6 Dev at `207eefea`.
It follows the model dispatch code into shared Metal files, including Qwen3VL,
GEMM and VAE. The inventory has 76 paths, 87 distinct file versions and 461
distinct export names across those revisions. It includes inactive variants
and unrelated exports in shared source files. The five additional Qwen4 branch
tips are listed separately, with nine extra export names across all five.
Only the Qwen Image probes below ran anew on hardware.

The 35 successful pipeline setup names in the Qwen worker logs are present in
the inventory. A pipeline record proves setup only. For selection and counts
use dispatch traces, for cost use device and wall times, and for correctness
compare the consumed buffers. Recheck after changing device, source,
compiler, checkpoint, flags, context, concurrency or thermal regime.

## Qwen Image LayerNorm hazard

In `qwen_image21.metal` lines 208–224, the last barrier publishes a sum in
`partials[0]`. The next reduction reuses that same slot before its first
barrier. A group starting variance can overwrite the mean before another
group loads it. The three affected layer norms call the helper twice at
lines 247/254, 747/754 and 809/816. Each uses 256 threads. See Apple's
[Metal synchronization guidance](https://developer.apple.com/documentation/apple-silicon/porting-your-metal-code-to-apple-silicon).

A standalone probe compared the original helper, a dedicated broadcast slot,
and a read-before-reuse barrier on 32 rows of width 4,096. All 128 normal
repeats agreed. Diagnostic versions inserted a volatile load and delayed
the other groups with a runtime number of relaxed atomic increments.
At 1 and 32 increments the three versions agreed in five trials each.
At 256 and 2,048 increments the original differed from both controls
in 5/5 and 2/2 trials respectively. The controls agreed throughout.
All guard and finite checks passed, and a one-bit mutation was detected.

The separate-slot patch stores the broadcast at `partials[simdgroups]` in
33 floats. The next invocation writes only lower slots before its first
barrier, so the old broadcast remains intact until all readers arrive.
This preserves accumulation order and adds no barrier. The diagnostic
reproduces a hazard under forced scheduling. It does not identify the cause
of an individual full-render discrepancy. Check all three real kernels and
cold and warm full renders with per-step hashes before deploying the patch.

## Warm Studio pacing

Four 1024×1024 prompts ran at 12 Euler steps, with a separate warm-up.
Each scored request used a fresh Studio, resident native worker and cold
wide VAE. Each prompt received two off/70 ms pairs in opposite orders and
one feedback run. The 84 decisions per request follow completed four-layer
groups. Full time includes receipt of the PNG. Clock is weighted by active
DVFM residency during denoise. Heavy is the percentage of denoise time at
that system pressure level. PMU values average die sensors, not GPU junction
readings. Peak is the highest sampled sum of the three core process footprints.

| Policy | Runs | Full s | Denoise s | GPU s | Wait s | MHz | Heavy | PMU °C | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Off | 8 | 418.74 | 366.14 | 354.71 | 0 | 1037 | 58.88% | 63.90 | 27.42 |
| Fixed 70 ms | 8 | 423.27 | 370.57 | 352.75 | 6.32 | 1042 | 55.14% | 63.59 | 27.37 |
| Feedback | 4 | 410.75 | 357.88 | 345.63 | 0.83 | 1072 | 55.28% | 64.75 | 26.83 |

The fixed policy added 1.08% wall time and reduced Heavy by 3.74 percentage
points. In the six pairs starting within 2 °C the time delta was −0.99%
and Heavy fell 1.45 points. This is a small sample with variable clocks.
Feedback tried 35 ms after simultaneous slowdowns in clocks and matched
group time, with a conditional increase to 70 ms. Its scene request began
at 42.71 °C following an aborted preflight and a 236 s gap. Excluding scene,
feedback averaged 422.27 s against 416.01 s off, reversing its apparent gain.
Two inconsistent telemetry readings 25–30 s after B2-scene denoise were
excluded from whole-request hardware summaries only. Denoise coverage
exceeded 99.98% in every scored request.

All 21 jobs used resident generation without worker fallback. The verifier
replayed 1,764 decisions. All 40 within-prompt scored comparisons matched
conditioning including initial noise. Latents and PNGs agreed in 36/40.
All four differences involve the same unpaced repeat, A2-type. It differed
from the frozen control on 2,376 RGBA pixels out of 1,048,576 by at most
one level per channel. No step snapshots were collected in these timed
runs. Keep pacing off until baseline repeatability and the mixed-start
result have been investigated.

## Qwen Image first-step query split

On the first step, the resident path captures a text prefix and sends every
query through a masked four-query tile. The prototype sends just the text
queries through that tile. The 4,096 image queries use the existing ordered
16-query, 16-key dense kernel, which already handles subsequent cached steps.
All K/V rows are visible to the image suffix. Only Q and output offsets change.
Eligibility is restricted to the M2 Max tiled route, 32 heads of width 128,
all keys valid, a text-only prefix of 4–512 tokens and one contiguous image.
The probe aborts out of scope. Production integration would need the existing
fallback for all other cases. No Metal arithmetic was edited.

The probe used the initial sample and conditioning for step one of a 12-step
schedule. Each depth had a warm-up for both arms followed by ABBA or BAAB
per prompt. Times below are medians of two scored trials per arm, in seconds.
GPU time covers all layer-stack commands. Wall time runs from stack evaluation
through the Euler update and stops before diagnostic copies.

| Layers | Prompt | GPU before | GPU split | GPU reduction | Wall before | Wall split |
|---:|---|---:|---:|---:|---:|---:|
| 4 | type | 5.21 | 3.69 | 29.11% | 5.29 | 3.77 |
| 4 | layout | 5.13 | 3.75 | 26.94% | 5.23 | 3.83 |
| 4 | materials | 4.84 | 3.52 | 27.34% | 4.92 | 3.60 |
| 4 | scene | 4.86 | 3.55 | 26.88% | 4.94 | 3.63 |
| 32 | materials | 59.65 | 38.68 | 35.16% | 59.74 | 38.76 |
| 32 | scene | 63.16 | 45.10 | 28.60% | 63.25 | 45.19 |

All twelve adjacent comparisons favored the split. Dispatch traces accounted
for 108 and 480 attention launches including warm-ups. Within each fixture
and depth, full flow output, Euler latents, prefix output and every layer's
prefix K/V matched byte for byte. A corrupted buffer count or query shape
must fail verification. Shape checks cover 509 eligible prefix lengths and
rejection cases. They establish masking and indexing properties only.

The 32-layer materials controls took 46.65 and 72.66 s, so the size of the
speedup remains uncertain. The unpaced Studio panel spent 45.78 of 418.74 s
on average in first-step GPU commands. A 25% reduction there would save
about 11.4 s or 2.7% per frame if everything else held steady. That transfer
has not been measured. The 12-step PNG comparisons above concern pacing only.
Before promotion, repeat complete 12-step Studio renders and inspect all
step hashes, final PNGs, peak memory and out-of-scope routes.

## Local evidence

Artifacts live under `generation-quality/` in the local experiment workspace.

- `metal-audit-zH9YUr/` holds `metal-files.csv`, `metal-entrypoints.csv`,
  the four model reviews, `qwen4-branch-deltas.csv` and `SYNC.md`.
  Rebuild with `python3 inventory.py` at the pinned source revisions.
- `metal-audit-zH9YUr/audit/reduce/` holds the test, logs and
  `broadcast-slot.patch`. Run `python3 verify.py` there to compare the
  source bodies, verify the patch applies and check the controls.
- `metal-audit-zH9YUr/split/` contains `candidate.patch` and the first-step
  captures. Run `python3 shape_check.py` and `python3 confirm.py` there.
- `studio-warm-pacing-4u4vsr/` holds `design.md`, `REPORT.md`, `chart.html`,
  `restart-note.md`, `runs/pairs.csv`, `runs/measurements.csv`,
  `runs/numerical-drift.json` and `runs/verified.json`. The complete audit
  asserts the original checkout and binary hashes. Replaying it on a changed
  checkout fails the source pin by design.

## Prior work and next experiments

Source pins are Qwen4 `db1a734d`, Inkling experimental `e931377e` with shipped comparison
`db1a734d`, and Qwen Image plus Ideogram `207eefea`. Timings below are historical and
workload-scoped.

### Qwen4

- **Profile** — The W2048 replay lists compact IQ4_XS MMA gate/up at 382.73 ms and Q5_K M64 at
  357.51 ms. Refresh the trace before assigning a current cost.
- **Measurement scope** — The replay is from `7ced5c80`, with resident weights, FP16 KV,
  2,048-token prefill, fixed MTP, and three repeats. It reports no occupancy and does not
  decompose scored PP wall time.
- **Current route** — `db1a734d` keeps W32 QSA selection and batches context gathers up to 256
  rows. Bare CLI defaults to 8 tokens, no Metal graph, residency, fast prefill, FP16 KV, or
  MTP (`experiments/qwen4/qwen4_generate.cr#L19-L30`).
- **Next test** — Refresh W2048 timings. If compact IQ4_XS MMA remains costly, isolate one
  scheduling/layout factor inside the exact 2,048-token gate. Inspect route sparsity and
  indirect-grid work before changing it (`src/ml/models/qwen4/metal/moe.cr#L349-L423,
  #L445-L512`).
- **Falsifier** — Require balanced repeats beyond A/A drift, better dispatch and scored-PP
  wall time, bitwise full logits, and identical continuation IDs across dense-to-sparse tails
  and all four pool residues.
- **Counterevidence** — Sorted-union selection was 1.74–2.56× slower. Strict argmax fused into
  Q6_K output projection lost all 48 pairs. Fewer launches alone do not establish a win.
- **Evidence** — `build/bench-results/qwen4-m2-max-kernels.json` at `7ced5c80`.
  `docs/qwen4-prototype.md#L4746-L4890`, `#L5649-L5744` at `db1a734d`. Source gates are
  `src/ml/models/qwen4/metal/attention.cr#L309-L328, #L659-L720`.

### Inkling 2

- **Profile** — At 32K, global attention grew from 390 ms at 6,144 keys to 1,259 ms late.
  Expert projections remained larger at 1,570 of 4,169 late-chunk phase ms.
- **Measurement scope** — This was the three-pass IQ4_NL, FP16-KV fast profile. It isolates
  the growth in global attention. Bandwidth saturation remains unproven.
- **Defaults and enacted** — The server defaults to fast/32K/Metal on Darwin. The generator
  defaults to fast/2K/32 output tokens/FP32 KV. At experimental `e931377e`, full-span GQA3
  Flash selects BQ32/BK16 only for compatible FP16-KV, non-sliding, non-cold-P4, non-decode
  shapes. Shipped comparison is `db1a734d`.
- **Next test** — Test a separate BK32 kernel only behind that gate. It halves tile
  iterations. K/V bytes stay constant and staging grows from 10.25 to 18.5 KiB per threadgroup
  (`src/ml/metal/kernels/inkling2/inkling2_prefill_flash.metal#L4-L10`).
- **Falsifier** — Require lower late-phase and full 8K/32K prefill wall time beyond A/A drift,
  exact same-fast-profile logits, live KV, convolution history, and next IDs, with no resource
  regression.
- **Counterevidence** — Staging two adjacent BK16 tiles preserved parity but lost all four
  late pairs and used more scratch. Prefetch was inconclusive, skipping rescale lost four
  pairs, and packed IQ4 lost two of three.
- **Evidence** — `docs/inkling2-inference.md#L344-L384`. Current route gates at
  `src/ml/models/inkling2/metal/attention.cr#L637-L660, #L976-L985, #L1089-L1107` on
  `e931377e`.

### Qwen Image 2.1

- **Profile** — An older eight-layer profile assigned 49.3% of kernel time to attention. Treat
  it as a historical prioritization signal.
- **Measurement scope** — The 49.3% slice is from `4070a3aa` and does not establish the
  current 1024 hot path. The warm Studio run used explicit launch overrides.
- **Current route** — At `207eefea`, long ordered attention requires outer
  `QWEN_IMAGE21_ATTENTION_TILE=1`, then auto-qualifies with its own flag unset on M2 Max, 32
  heads, a valid dense 4,096-row suffix, and 1–512 prefix rows. Long projections remain a
  separate opt-in and require text-only prefix gates
  (`src/ml/models/qwen_image21/metal/transformer.cr#L891-L935, #L2677-L2690`).
- **Next test** — Recheck the lane-state query-layout variant against the current two-query
  recurrence in `src/ml/metal/kernels/qwen_image21/attention_query16.metal#L140-L184` with a
  dispatch trace. The unversioned historical `lane-qwen.jsonl` showed about 1.05% micro-time
  improvement on a 64 MiB shape with byte-equal outputs. Full transfer would save about 0.52%
  or 28 ms in that historical slice.
- **Falsifier** — Use counterbalanced same-process A/B plus A/A. Require exact block outputs,
  every step latent, cache state, final latent and PNG, with no watchdog or command-memory
  regression.
- **Counterevidence** — Fast MMA is enabled when unset but needs a 1,024-row suffix and at
  most 1,536 total tokens, so it cannot dispatch at 1024. `QUERY16=0` does not disable long
  K16×Q16. Fast 512 routes alter output. Old one-exp/skip/direct variants lost 0.58–16.55%.
- **Evidence** — `generation-quality/1024-render-headroom-cLhbik/summary.json` at `4070a3aa`.
  `generation-quality/1024-ordered-attention-next-r9zdCA/lane-qwen.jsonl` and the warm-up
  worker log.

### Ideogram 4.6 Dev

- **Profile** — Ordered long attention remains the strongest historical end-to-end win. Four
  matched 1024-square renders had byte-identical final latents and PNGs.
- **Measurement scope** — They were 12-step, text-only, no-reference M2 Max renders. Across
  four matched prompts, CSV `denoise_s` averaged 826.70→361.98 s and `denoise_process_wall_s`
  829.54→364.07 s. The latter includes model load and FP32 latent save. Both fell about 56%.
  Wide VAE decode improved alone, but Studio wall was 379.81 versus 380.40 s, so no end-to-end
  VAE gain was shown.
- **Current route** — At `207eefea`, bare defaults use CPU Accelerate BF16 text, shared video
  attention, regular NF4, and non-wide VAE. Querypair16 requires
  `IDEOGRAM46_ATTENTION_LONG_ORDERED=1`, M2 Max, 4,097–4,608 joint rows, and no reference
  image (`src/ml/models/ideogram46/metal/text_to_image_block.cr#L46-L66, #L204-L223`).
- **Next test** — Recheck long NF4 as a one-flag differential behind ordered attention and its
  contiguous/wide/W64/fused gates. The historical A12→B12 replay at base `4070a3aa` saved 8.7%
  denoise with exact outputs. Then refresh querypair16 with kernel-name traces and report
  denoise, VAE decode, and Studio wall separately.
- **Falsifier** — Require exact block and every-step latent parity, identical final PNGs,
  balanced full renders, and wall gains beyond A/A drift.
- **Counterevidence** — Two-lane softmax had exact local parity but regressed in its full
  render. K16 buffering lost 10–11%, split-tail was slower, and long-text GQA regressed at
  2,017 tokens.
- **Evidence** — Ordered attention at
  `generation-quality/ideogram-ordered-attention-1024/REPORT.md` (base `4070a3aa`), long NF4
  at `generation-quality/1024-wide-replay-63mBMp/REPORT.md` (base `4070a3aa` plus recorded
  diff), wide VAE at `generation-quality/studio-wide-vae-1024-uM1cxY/REPORT.md` and
  `source-revision.txt` (`f45d0ebb`). The failed two-lane gate is
  `LANDMARKS.md#L41715-L41729`. Current NF4 gates are
  `src/ml/models/ideogram46/metal/quantized_projection.cr#L55-L95`.

## Studio dispatch checklist

Pin the base commit, weights, prompts, seeds and solver. Use text-only
1024×1024, 12 steps, with preview, checkpoints and references off.
Check the actual worker flags and kernel trace for every comparison.

- **Qwen Image.** A bare environment selects legacy attention.
  The documented launch in `docs/qwen-image21-studio.md` enables
  `QWEN_IMAGE21_ATTENTION_TILE=1`. Under that outer gate, long ordered
  attention is eligible by default on the matching M2 Max shape.
  `QWEN_IMAGE21_ATTENTION_LONG_ORDERED=1` pins that choice.
  To isolate cache hits, keep the first pass fixed and vary only
  `QWEN_IMAGE21_ATTENTION_CACHED_UNIFORM`. Verify kernel counts with
  `QWEN_IMAGE21_ATTENTION_ROUTE_TRACE=1`.
- **Resident generation.** For the benchmark path use
  `COGNI_IMAGE_GPU_RESIDENT_LATENTS=1` and
  `QWEN_IMAGE21_STUDIO_RESIDENT_GENERATION=1` with FP32 Euler.
  Check `src/ml/models/qwen_image21/studio/backend.cr` lines 529–546.
  Hold text, VAE and diagnostic settings constant when isolating the DiT.
- **Long single-image projections.** With the `QWEN_IMAGE21_` prefix,
  set `Q8_REGISTER4`, `Q8_STATIC_SLOTS`, `Q8_STATIC_8_ROWS`, `Q56_WIDE`,
  `Q56_WIDE_128` and `MM128_Q5_INPUT_FIRST` to 1. Compare only
  `LONG_ORDERED_PROJECTIONS=0` vs `1` on the cached route. The batch-two
  defaults differ. See `transformer.cr` lines 290–304, 929–936 and 1217–1242.
- **Ideogram.** Set `IDEOGRAM46_ATTENTION_LONG_ORDERED=1`,
  `IDEOGRAM46_NF4_CONTIGUOUS_FRAGMENTS=1` and `IDEOGRAM46_NF4_WIDE=1`.
  Toggle `IDEOGRAM46_NF4_LONG_PROJECTIONS` in isolation. W64 and fused
  gate/up accept unset flags once their other conditions hold. Pin
  `IDEOGRAM46_NF4_W64=1` and `IDEOGRAM46_NF4_FUSED_GATE_UP=1` to repeat
  the profile. Use the NF4 checkpoint. These flags cannot measure FP8.
- **VAE.** For a width-only A/B pin both `COGNI_IMAGE_VAE_CONV_CONTIGUOUS=1`
  and `COGNI_IMAGE_VAE_IMPLICIT_MMA=1` before toggling
  `COGNI_IMAGE_VAE_IMPLICIT_MMA_WIDE`. Eligible Qwen layers enable these
  by default. Ideogram leaves them off. See `src/ml/nn/gpu_ops.cr`
  lines 547–659 and the model-specific VAE callers.
- **Verification.** Alternate ABBA and BAAB, measure repeat drift, and compare
  conditioning, every step latent, final FP32 latent, raw pixels and PNGs.
  Check edits, references, preview and batch fallback paths separately.
  Count numerical head-row repairs independently of worker failures.

The warm-up launch record in `studio-warm-pacing-4u4vsr/runs/W-type/` contains
both models' switches. Only Qwen ran in that panel. The independent runtime
pin lives in `runs/runtime-pin.json`. A launch flag cannot establish which
kernel ran.
