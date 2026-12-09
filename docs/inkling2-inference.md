# Inkling 2 text inference

The native Crystal engine supports the [Inkling 2 Mini IQ4_NL GGUF](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF)
and the [TML-d24-varloop-research IQ4_NL GGUF](https://huggingface.co/ggml-org/TML-d24-varloop-research-GGUF).
It runs one text sequence at a time. The fixed-depth Metal path reads
quantized weights from the mapped GGUF and keeps intermediate activations,
attention, convolutions, loop controllers, and MoE on the device. It reuses
its GPU workspace across tiles, generated tokens, and core passes.

## Quick start

Build the generator and run a short raw completion. Replace the
path with a local Mini GGUF:

```sh
MODEL=/path/to/Inkling-2-Mini-IQ4_NL.gguf
make build/inkling2_generate
./build/inkling2_generate --model "$MODEL" --raw \
  --prompt 'The capital of France is' --tokens 8
```

The generator defaults to a 2,048-token context, at most 32 new tokens, the
fast profile, and FP32 KV. Without `--raw`, `--prompt` is encoded as one user
message using the checkpoint's supported chat template. Add `--raw` for a
literal completion. The server has its own context and automatic KV defaults;
see the [serving guide](inkling2-serving.md).

For the research checkpoint, `--passes` selects a fixed depth from one to ten
(default three):

```sh
MODEL=/path/to/TML-d24-varloop-research-IQ4_NL.gguf
./build/inkling2_generate --model "$MODEL" --raw \
  --prompt 'The capital of France is' --tokens 8 --passes 10
```

Use `--cpu` to force the CPU backend in a regular build, or build with
`mkdir -p build && crystal build -Dcpu_only --release bin/inkling2_generate -o build/inkling2_generate`.
`--staged-metal` selects token-by-token prefill on the staged Metal backend.
The fixed-depth resident Metal path and the [OpenAI-compatible server](inkling2-serving.md)
use the fast profile on supported three-pass Mini configurations.

## Engine classes

These are the main types behind the generator and server:

| Type | Responsibility |
| --- | --- |
| [`Inkling2Weights`](../src/ml/models/inkling2/weights.cr#L312) | Opens and validates GGUF metadata and tensor inventory, using a mapped GGUF for zero-copy quantized weights. |
| [`Inkling2Tokenizer`](../src/ml/models/inkling2/tokenizer.cr#L11) | Encodes and decodes the native tokenizer, including the checkpoint's supported chat template. |
| [`Inkling2KVCache`](../src/ml/models/inkling2/kv_cache.cr#L2) | Names the FP32, FP16-global, FP16-all, and QBit P4 cache layouts. |
| [`Inkling2Engine`](../src/ml/models/inkling2/engine.cr#L106) | Owns one causal sequence, its per-visit KV and convolution state, prefill, and decode. |
| [`Inkling2GreedyDecode`](../src/ml/models/inkling2/greedy_decode.cr#L5) | Runs target greedy decode and optional n-gram, DSpark, or depth verification where supported. |

The engine's `prefill` and `forward` methods advance a sequence. Call `reset`
before starting an independent sequence. Cache-layout and Metal support constraints
are described in [KV storage and offline snapshots](#fp16-kv-storage).

The Mini checkpoint uses three passes. The research checkpoint defaults to
three and accepts a fixed depth from one to ten. In each case the
prelude and epilogue apply six layers once, and each pass through the core
reuses the middle twelve layers. There are 48 layer visits per token at three
passes and 132 at ten. Each visit has its own KV and convolution history. More
passes also raise the cache cost, especially in the global-attention layers.

Every core pass starts from the prelude's output. The second and subsequent
passes read a message bank formed by the previous pass's completed core blocks
and terminal state. `--trace-loops` reports the relative L2 change between
successive banks after RMS normalization as
`norm(B_current - B_previous) / max(norm(B_previous), 1e-6)`.

The optional research-only `--stop-delta` uses `--passes` as a cap of at
least three. A token exits after two successive changes at or below the
specified positive threshold. If a later token reaches a deeper pass, the
engine runs the missing core passes for earlier tokens in causal order
to populate that pass's KV and convolution state. The epilogue retains
the exit chosen for each earlier token. With tracing enabled,
`backfilled_core_passes` counts this deferred work. Backfilling can defer
compute to a later token, and stored continuations add memory overhead.
The threshold measures movement in the latent and is an experimental policy
for choosing depth.

Thinking Machines Lab reports that the research checkpoint improves through
ten passes on N-Hop Lookup. Its aggregate no-CoT time horizon is roughly flat
past three. [Release evaluation](https://thinkingmachines.ai/news/inkling-2-mini/#no-cot-capabilities)

In a local research IQ4_NL sweep at `47cbfe40`, the same 100 lookup tasks
scored 20, 22, 21, and 23 correct at 3, 4, 5, and 10 passes, respectively.
Always answering A scored 20. An explicit key/value rendering improved
the one-hop pilot. On its held-out set of 40 tasks at 3–6 hops, the four
depths scored 14, 13, 12, and 12 correct. These runs measure sensitivity
to the local prompt formats. The published evaluation uses its own tasks
and inference setup.

## Experimental LoopCD guidance

The generator exposes three opt-in LoopCD modes on three-pass resident Metal.
They contrast pass three with pass two at fixed strength (0.25 by default).
Active guidance uses scalar decode. A strength of zero selects ordinary
inference, including automatic n-gram verification when applicable.

| Mode | Guidance | State updated |
| --- | --- | --- |
| `logits` | `z3 + strength * (z3 - z2)` on the two softcapped output rows | A separate pass-two epilogue keeps its own KV and convolution history. For identical input IDs, the target KV matches ordinary three-pass inference. |
| `hidden` | The same extrapolation on the two unit-RMS terminal states before the epilogue | The final row of each prefill call and each decode input can change the target epilogue KV. |
| `hidden-blocks` | Terminal guidance plus extrapolation on the corresponding nonshared normalized core blocks | The same prediction rows as `hidden`. |

For Q8_0 output weights, the two normalized epilogue rows share a single
two-row projection. The logit combination uses only the unpadded vocabulary
and applies the model softcap once per branch, before combining. Hidden modes
draw their reference from the existing core bank. Group a prompt into a
single prefill call when comparing quality, because each prefill call guides
its final row.

On 30 fresh N-Hop prompts with the research IQ4_NL checkpoint, `logits` at
strength 0.25 corrected one answer (15/30 to 16/30). Both hidden modes produced
the same answers as ordinary three-pass inference. With the original
separate projections, a warmed M2 Max run on a 1022-token prefix and 192
forced decode inputs measured 30.03 tok/s for ordinary scalar greedy decode,
25.55 tok/s for `logits`, and about 30 tok/s for either hidden mode. Broader
quality and free-generation evidence is needed for a preset.

With the paired Q8_0 projection on the same model and M2 Max, median scalar
greedy decode rose from 28.48 to 29.60 tok/s on 81 prompt tokens and from
25.51 to 26.24 tok/s on 1022 prompt tokens, each followed by 48 fixed decode
inputs. The median paired saving was about 1.2 ms per token in both cases.
The 1022-token check matched logits, greedy IDs, and both epilogue histories
bit for bit through the KV ring boundary.

```sh
./build/inkling2_generate --model /path/to/TML-d24-varloop-research-IQ4_NL.gguf \
  --passes 3 --loopcd logits --loopcd-strength 0.25 --prompt 'Your prompt'
```

This preset is a cogni-ml experiment inspired by [LoopCD](https://arxiv.org/html/2610.02185v1).
Its reference pass and fixed weighting are part of the experimental setup.

## Metal throughput on Apple M2 Max

### Tuned native prefill

Warmed cogni-ml runs used the research IQ4_NL GGUF, three passes, and
FP32 KV. Prefill time includes returning the final full logit row to the
CPU. Each rate is the median for one arm of a paired benchmark on a quiet
host.

| Prompt tokens | Prefill tiles | Attention | MoE route mode | Cogni-ml prefill (tok/s) | Quiet intervals |
| ---: | --- | --- | ---: | ---: | ---: |
| 188 | 128 + 60 | `scores` | 16 | 250.35 | 3 |
| 188 | 128 + 60 | `scores` | 32 | 249.03 | 3 |
| 188 | 128 + 60 | `ordered` | 32 | 208.17 | 4 |
| 1,022 | 512 + 510 | `ordered` | 32 | 391.35 | 4 |

The `scores` rows come from the MoE route-width sweep for `8fd1ae66`.
The `ordered` rows come from the batched FP32 controller fusion A/B for
`5a76103c`. On the 188-token fixture, `ordered` uses the packed
attention kernel on the first tile and falls back to `scores` for the
60-token tail.

### Shared Q8_0 prefill projections

A same-binary A/B over `b49fe64a` isolated shared Q and gate staging
on the same M2 Max and research GGUF at three passes. Each row uses
four quiet, alternating pairs. The change is the median of the
within-pair speed ratios.

| Prompt tokens | Prefill tiles | Attention | MoE route mode | Separate (tok/s) | Shared (tok/s) | Paired change |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 188 | 5 × 32 + 28 | `scores` | 16 | 130.50 | 132.81 | +1.75% |
| 188 | 128 + 60 | `scores` | 16 | 202.63 | 202.59 | −0.09% |
| 1,022 | 512 + 510 | `ordered` | 32 | 385.59 | 388.11 | +0.61% |

Full logits and live KV match bitwise through 48 forced decode inputs
after each prefill, including the 1,024-token boundary. Scratch capacity
stays constant and warming the shared path adds one pipeline-cache key.

### M64 expert tiles

On the same M2 Max and research IQ4_NL GGUF at three passes, an
ordered-attention A/B compared the M16/M32 buckets with an additional
M64 bucket. Each row uses four quiet, alternating pairs. The change
is the median of the within-pair speed ratios.

| Prompt tokens | Prefill tiles | M16/M32 (tok/s) | M16/M32/M64 (tok/s) | Paired change | Pair range |
| ---: | --- | ---: | ---: | ---: | --- |
| 188 | 128 + 60 | 203.09 | 203.82 | +0.66% | −0.35% to +1.86% |
| 1,022 | 512 + 510 | 373.63 | 403.66 | +7.66% | +6.36% to +9.41% |

The wide fixture improved in all four pairs. Full FP32 logits and
live KV matched bitwise through 48 forced decode inputs on both
fixtures, including the 1,024-token boundary on the wide fixture.
Scratch capacity stayed constant and warming M64 added five Metal
pipeline keys.

The M64 bucket also handles expert remainders of 33–63 routes.
Repeating the last valid activation row for unused rows keeps the
MMA loop uniform. The scatter writes exactly the routes in the descriptor.

On the research IQ4_NL GGUF with a 1,024-token Python prefix, three
passes, and a 1,024-row outer tile, this reduced the expert tile count
from 11,580 to 9,528. Across three quiet alternating pairs on the M2 Max,
median prefill rose from 462.76 to 476.42 tok/s. The median paired gain
was 2.95% and the median paired wall-time saving was 63.45 ms.
All five completed 8,192-token pairs also improved, with a median paired
gain of 2.57% under background load. The 1,024- and 8,192-token captures
matched full logits, live KV, convolution histories and expert order
bitwise. The native candidate used the same 37 Metal pipelines and
561 MiB of resident scratch as the baseline.

### Tiled FP32 loop controllers

On Apple Silicon, the rank-64 gain/forget pair uses an eight-row,
32-channel tile for prefill batches of 16 through 1,024 rows. Four SIMD
groups share the rank tile and preserve the original FP32 dot-product
and reduction order. The reduced gain and forget values feed a row-major
epilogue that updates adjacent channels in parallel.

The three-pass research IQ4_NL A/B ran on a quiet M2 Max. The default
32-token mode used regular attention and MoE route mode 16. The wider
tiles used ordered attention and MoE route mode 64. Each row reports
four warmed, alternating pairs from one power state. The change is
the median of the within-pair speed ratios.

| Prefill tiles | Power | Four-row pair (tok/s) | Tiled pair (tok/s) | Paired change | Pair range |
| --- | --- | ---: | ---: | ---: | --- |
| 5 × 32 + 28 | AC | 126.10 | 128.35 | +1.63% | +1.54% to +2.32% |
| 128 + 60 | Battery | 201.41 | 204.89 | +1.80% | +0.58% to +2.62% |
| 512 + 510 | Battery | 415.78 | 431.54 | +3.77% | +3.46% to +4.13% |
| 512 + 510 | AC | 414.21 | 433.00 | +4.54% | +3.61% to +6.57% |

Each run matched all 49 full FP32 logit rows and all live KV at
the checked positions through 48 forced decode inputs. The long fixture
crosses the 1,024-token boundary. Warming the tiled controller adds one
pipeline-cache key and uses the same resident scratch allocation.

### Explicit 1,024-row prefill

With the research IQ4_NL GGUF, three passes, ordered attention, and M64
expert tiles, a warmed A/B on the M2 Max compared two outer tiles of
512 + 510 rows with one outer tile of 1,022 rows. Both used attention
spans of 512 + 510 rows. The four quiet, alternating pairs ran on AC
power and included the final full logit readback in prefill time.

| Outer prefill tiles | Prefill (tok/s) | Warmed scratch (MiB) | Metal pipeline cache entries |
| --- | ---: | ---: | ---: |
| 512 + 510 | 440.89 | 314.22 | 35 |
| 1,022 | 475.21 | 559.51 | 35 |

The median paired gain was 7.78% (range 7.63% to 8.05%). All 49 full
FP32 logit rows matched bitwise through 48 forced decode inputs.
The live K/V and raw convolution histories matched at sequence lengths
1,022, 1,023, 1,024, 1,025, and 1,070.

### Ordered sliding attention on long prompts

On the M2 Max with three passes, research IQ4_NL, an outer tile of
1,024, and M64 expert tiles, the quiet 4,096-token A/B pair improved
from 208.68 to 307.53 tok/s (+47.37%). Both warmed scratch arenas
allocated 561 MiB. The warmed Metal pipeline cache went from 37 to
36 entries because the long sliding spans kept using ordered attention.

At 8,192 tokens, GPU timestamp profiles measured 17.81 to 2.76 s for
sliding attention after the first outer tile. Global attention took
28.25 s in the wrapped-path profile. A separate uninstrumented
8,192-token pair took 56.49 and 39.68 s, with sampled background CPU
spikes. This pair gives a diagnostic wall-time comparison.

At 1,022, 4,096, and 8,192 tokens, the full final FP32 logit row, live
K/V at all 48 visits, and raw convolution histories matched bitwise
between the two builds. The long prompt repeats a fixed 1,022-token prefix.
Four quiet follow-up pairs on the 1,022-token control had a median change
of +0.24% (range −0.32% to +1.03%).

### Ordered global attention on long prompts

On the same research IQ4_NL checkpoint and M2 Max, three passes with
1,024-row outer tiles and M64 expert tiles ran at a median of 177.15
tok/s before global panels and 383.82 tok/s with global panels on
the fixed 8,192-token prompt. The three alternating pairs exceeded
the background CPU threshold and are diagnostic. Full final FP32
logits, all 106,496 live K/V rows across the 48 visits, and the raw
convolution histories matched bitwise. Warmed scratch remained at
561 MiB and the warmed pipeline cache had 36 versus 37 entries.
The candidate reached 400.45 tok/s in a quiet follow-up arm. The
corresponding baseline arm exceeded the background CPU threshold.

Three quiet 1,022-token control pairs had a median change of +0.04%
(range −0.87% to +0.14%) and full bitwise state parity.

In separate GPU timestamp runs, global attention on this prompt took
28.25 s before the change and 3.79 s with the panels. The new path
spent 1.32 s on QK and 2.47 s on softmax and PV.

At 16,384 tokens, the global path completed the same prefill protocol
in 50.51 s (324.37 tok/s, diagnostic). The 1,024-row outer tile used
561 MiB of warmed scratch and 37 warmed pipelines.
After a shared 15,360-token prefix, using the regular attention shader
for the global visits of the last 1,024 rows gave bitwise-identical
final logits, live K/V, and convolution histories. The full regular
global reference exceeded its 450 s time limit.

### Fast prefill profile

Isolated benchmark snapshots on the M2 Max used the research IQ4_NL GGUF,
three passes, and fixed Python token IDs. The fast stack uses FP32 MMA for
the loop controllers, the standard SIMT router, vector half Flash with
inline relative bias, and half staging for grouped MoE. These runs used
FP32 accumulation and FP32 KV. The timer includes the final full logit
readback.

| Prompt tokens | Benchmark configuration | Prefill (tok/s) | Quiet pairs |
| ---: | --- | ---: | ---: |
| 1,024 | Fast stack, 1,024-row outer limit | 589.50 | 3 |
| 8,192 | 2,048-row outer tiles, M64 K32 ping-pong, half SiTU, paged scratch | 651.64 | 2 |
| 8,192 | Same compute schedule, growable scratch | 643.55 | 1 |

The 1,024-token ordered reference reached 487.48 tok/s in the first campaign.
The 8,192-token paged and growable scratch arms measured 644.20 and
643.55 tok/s in one qualified pair from a later campaign. The growable
arena retained 482 MiB at 2,048 rows. Its growth replay held 724 MiB
during buffer replacement. These counts cover scratch buffers.

The CLI and server use the 2,048-row compute schedule and the growable
arena in the fast profile. Select `--profile ordered` to use the FP32
reference path.

Against ordered FP32, the original fast stack matched 62 of 64
teacher-forced greedy predictions, changed mean NLL by +0.01120, and
scored 22/100 versus 20/100 on the local N-Hop set. Within the fast stack,
the 2,048-row schedule and scratch reuse matched the reference bitwise
on final logits, live KV, and convolution histories.

Wide GQA3 limited to global Flash also matched the growable fast
reference bitwise on those outputs at 8,192 tokens. Expert IDs and
order matched at all 393,216 route rows. Background CPU load
prevented a qualifying timing pair for this candidate.

The local reproducibility reports are in the Inkling benchmark workspace
under `fast-prefill-stack-20261125.vYu44dHy`,
`prefill-ping-outer-20261125.cVXxiD7X`,
`scratch-rewind-grow-20261125.4rGLaYCt`, and
`flash-gqa3-global-20261125.StGHpUZT`.

#### Scaling to 32,768 tokens

On the M2 Max, the three-pass IQ4_NL fast path with FP16 K/V processed
the same Crystal source prefix at 648 tok/s for 2,048 tokens,
606–608 tok/s for 8,192, and 544 tok/s for 32,768. These warmed Release
measurements used the normal command schedule with timing instrumentation
disabled. The two 32,768-token runs took 60.26 and 60.27 s.

A diagnostic phase capture measured three 2,048-row chunks. The phase
totals exclude host time. Logits, sampled live state, and the IDs from
16 subsequent scalar steps matched between the profiled and normal paths.

| Keys before chunk | Sum of GPU phases | Global attention | Routed expert projections |
| ---: | ---: | ---: | ---: |
| 0 | 2,768 ms | 67 ms | 1,490 ms |
| 6,144 | 3,354 ms | 390 ms | 1,600 ms |
| 30,720 | 4,169 ms | 1,259 ms | 1,570 ms |

Global attention accounts for the increase between the middle and late
chunks. An ablation staging two consecutive 16-key prefix tiles at once
preserved reduction order and parity. It increased static scratch from
10.25 to 17 KiB, and the late chunk took 3,947 ms at the median against
3,912 ms with one tile. It lost all four wall-time pairs.
The same late-chunk profile put global attention at 1,215 ms against
1,180 ms with one tile.

Prefetching the next KV tile into registers kept the original threadgroup
allocation and preserved the same parity checks. The global-attention
phase was 1,300 ms against 1,388 ms in one diagnostic pair. The wall-time
comparison split two pairs each, with a median of 4,568 ms against
4,588 ms. The phase result did not establish a repeatable prefill gain.

Skipping accumulator rescaling when every lane had a scale of one also
preserved parity and kept the original scratch allocation. It lost all
four late-chunk pairs, with a median of 3,930 ms against 3,913 ms.
The diagnostic global-attention phase took 1,198 ms against 1,181 ms.

Loading four packed IQ4_NL bytes together in the M64 gate/up path also
preserved parity. It lost two of the three pairs after the initial Metal
warmup. In the phase capture, the affected gate/up dispatches took 835 ms
against 814 ms with separate byte loads. The default loader stays in place.

### FP16 KV storage

The server's automatic KV layout is `fp16-all` only on the supported
three-pass resident Metal fast profile. On other profiles it uses FP32 KV.
The standalone generator defaults to FP32. Set `--kv-cache` or
`INKLING2_KV_CACHE` to select `fp32`, `fp16-global` (global visits only), or
`fp16-all` (global and sliding visits). The CLI flag takes precedence over
the environment variable. Restart the process to switch modes. Explicit FP16
layouts require the supported fast Metal profile and fail if it is
unavailable; use `fp32` for the broadest fallback. Attention accumulation and
convolution histories stay FP32. Each packed visit rounds its prepared K/V
before any local attention read or cache write, including rows in a speculative
block. QBit P4 is an explicit opt-in and does not silently fall back to FP16;
see [QBit P4 KV storage](#experimental-qbit-p4-kv-storage).

Fast global Flash stages FP16 K/V once per group of three query heads
on full 512-row spans whose last query sees 16,384 to 32,768 keys,
inclusive. Prefill tails of 2 to 63 rows at these positions use causal
Flash with a partial query tile.

The storage check compares packed visits with FP32 visits rounded through
half at the same point. It covers the 63/64-row Flash threshold, the commit
between attention spans, cache growth, ring wrap, and block rewind followed
by scalar replay. On the research IQ4_NL checkpoint, both packed layouts
matched their rounded references bitwise on the fixed 1,022- and
8,192-token Python prefixes and 48 forced decode steps.

After 8,192 prompt tokens and 48 scalar decode steps, the target KV
allocation was 896 MiB in FP32, 608 MiB with `fp16-global`, and 448 MiB
with `fp16-all`. These figures cover KV buffers with the speculative
rollback reserve disabled. Prefill scratch was 482 MiB in all three runs.
See `fp16-kv-20261126.Tn68Hoc3/REPORT.md` in the local benchmark workspace.

### Experimental QBit P4 KV storage

QBit P4 is not the default for either executable. Opt in with
`--kv-cache qbit-p4` or `INKLING2_KV_CACHE=qbit-p4`. It requires Apple Silicon
Metal, the fixed three-pass resident fast profile, and scalar decode. It
disables automatic n-gram verification and rejects explicit n-gram, DSpark,
LoopCD, loop tracing, adaptive-depth options, and the in-memory
`--prefix-cache-step` cache. Unsupported combinations fail rather than
silently selecting FP16. For a manual FP16 alternative, use
`--kv-cache fp16-all` on the supported profile, or `--kv-cache fp32` for the
broadest fallback.

Each request prefills in FP16. Packing is used when the prompt is longer than
1,024 tokens and the requested completion has at least two tokens. The GPU
packs global KV rows older than the most recent 1,024 prompt rows into four-bit
storage before output. Sliding visits, the recent global rows, and generated
rows stay in FP16. QBit P4 changes K/V rounding and can change model output.
For a cold prompt longer than 32,768 tokens, the default schedule uses
512-row prefill tiles; an explicit `--prefill-tile` overrides that schedule.
Global Flash processes each tile in spans of up to 256 rows and stages K/V
once for each group of three query heads.

### Offline QBit P4 prefix snapshots

An offline snapshot is an operator-created local archive for one exact token
prefix. Export requires Apple Silicon Metal, QBit P4, the fixed three-pass
fast profile, more than 1,024 prompt tokens, room for two more rows, and a new
destination directory. The archive is bound to the exact GGUF bytes, context,
and prefill tile. Save and serve with the same model, context, and tile. The
server selects QBit P4 when `--prefix-snapshot` is used without another KV
selection; explicitly selected non-QBit layouts are rejected. A generator
`--prompt` uses the default one-user chat template unless `--raw` is supplied.
For multi-message chats, export the exact formatted token IDs with
`--token-ids-file`; there is no HTTP route for submitting token IDs to the
chat endpoint.

```sh
MODEL=/path/to/Inkling-2-Mini-IQ4_NL.gguf
PROMPT_TEXT="$(python3 -c 'import random; r=random.Random(7); print(" ".join(f"{r.getrandbits(32):08x}" for _ in range(2048)))')"
PREFIX=/path/to/new-session.snapshot
make build/inkling2_generate
make build/inkling2_serve
./build/inkling2_generate --model "$MODEL" \
  --kv-cache qbit-p4 --context 32768 \
  --prompt "$PROMPT_TEXT" --tokens 0 --save-prefix-snapshot "$PREFIX"
./build/inkling2_serve --model "$MODEL" \
  --context 32768 \
  --prefix-snapshot "$PREFIX"
```

The snapshot selects QBit P4. Requests whose token sequence starts with the
exact saved IDs restore the saved state and report the restored prompt
position in `usage.prompt_tokens_details.cached_tokens`. An exact-length hit
restores the saved logits; a miss follows ordinary QBit P4 prefill and omits
the `cached_tokens` field. Use `--no-prefix-snapshot-batch-suffix` for scalar
replay from the saved position. Batched and scalar suffix prefill can produce
different logits, and cold prefill of the combined prefix and suffix may
differ because batching changes the suffix prefill and packing boundary.

The archive includes prompt IDs, logits, packed global KV, sliding KV and
convolution history. Use a trusted local directory on a dedicated endpoint.
The writer requires a new directory. The versioned manifest records the
model digest, layout and a checksum for each component. Startup with a snapshot
reads the full GGUF to verify its digest. Keep the server running across harness
requests to amortize startup.
A failed hit aborts the request. A streamed request can close before its
terminal SSE event. Snapshot files are managed explicitly by the operator.
Rebuild the snapshot when its format or serving profile changes. Removing
`--prefix-snapshot` returns the server to normal KV layout selection.

By default, the server retains the verified restored baseline state on the
GPU, looks back 64 tokens from the prompt end for a suffix checkpoint, and
batches retained suffix prefill. Set `--prefix-snapshot-lookback 0` to disable lookback while
keeping retention. Set `--no-prefix-snapshot-batch-suffix` for scalar suffix
replay. Retention is required for lookback and batch suffix; both options are
unavailable with `--no-retain-prefix-snapshot`. Batching uses 5–64 row tiles
and falls back to scalar for shorter tails; decode remains scalar. The two
suffix modes can produce different logits.

The worker initially reserves up to 512 continuation rows within the context
when retention is enabled. With lookback enabled, it grows capacity as
matching requests need more prompt-plus-output space, up to the context limit.
The retained baseline and mutable state consume GPU memory. Reused cached-token
counts can include a
committed continuation longer than the archived prefix. Emitted tokens that
have not yet been forwarded must still be supplied in the next prompt. A
non-matching request or failed execution makes the next matching request
reload the archive. Replacing files on disk does not replace the in-memory
image; restart to load a changed archive. Set `--no-retain-prefix-snapshot`
to validate and reload from disk on each hit.

### Experimental prompt-prefix snapshots

Prefix snapshots are opt-in with `--prefix-cache-step N`. Supported steps are
512, 1,024, and 2,048 tokens. The cache uses fixed three-pass fast resident
Metal with the configured KV layout. The pilot uses `INKLING2_KV_CACHE=fp16-all`.
The engine rejects custom prefill tiles, LoopCD, and depth speculation while
prefix caching is enabled.
Use `--prefill-tile N` only with caching off to run a cold control at a chosen
tile size.

Each model instance may keep two GPU snapshots for its current token lineage.
Snapshots share one linear global-KV allocation. A snapshot is reusable only
for the matching token prefix; a divergent lineage invalidates affected
snapshots before any write, and a cache miss clears the lineage before cold
evaluation. The next request rebuilds the prompt from position zero after a
failed forward pass. Restoring a snapshot copies sliding KV, convolution state,
and any saved DSpark state and restores the logits at the snapshot endpoint.
With FP16-all KV and the four-row verifier reserve, two snapshots require
about 340 MiB for target state and endpoint logits. DSpark adds its staged taps
and may also need a copy of its projected context ring. Use the pilot on a
dedicated local endpoint for a single trusted client.

```sh
INKLING2_KV_CACHE=fp16-all ./build/inkling2_serve \
  --model /path/to/Inkling-2-Mini-IQ4_NL.gguf --prefix-cache-step 1024

# Cold same-tile control for parity, with prefix caching off:
INKLING2_KV_CACHE=fp16-all ./build/inkling2_serve \
  --model /path/to/Inkling-2-Mini-IQ4_NL.gguf --prefill-tile 1024
```

Cache-enabled requests expose `usage.prompt_tokens_details.cached_tokens`,
including zero on a miss. For streaming requests, send
`"stream_options": {"include_usage": true}` to receive usage before `[DONE]`.

The FP16-all Metal spec compares all logit bits and the next verified/scalar
step with a cold request using the same tile size. It covers divergent suffixes
after a ring wrap and exact full-prompt hits. The 1,024-token step passed with
n-gram verification and with DSpark under Metal API and Shader Validation.
The 512-token step also passed with DSpark, exercising partial draft captures.
The 2,048-token step passed with n-gram verification.

On the Apple M2 Max with the release IQ4_NL checkpoint and FP16-all KV, six
paired Crystal Ball HTTP replays restored 1,024 tokens and reached the first
visible SSE content 1.42–1.90 s earlier than a miss. Relative to cache-off
2,048-row prefill, the three scenario medians improved by 1.32–1.59 s.
Visible response hashes, completion counts, and finish reasons matched in
all three configurations. See
`external-http-prefix-ttft-20261128/REPORT.md` in the local benchmark archive.

A live Crystal Ball edit completed through the same endpoint with cached-token
counts of 0, 1,024, 1,024, and 2,048. Replaying its second request with SSE
reduced time to first visible text from 3.26 s to 1.75 s, with the same
215 completion tokens and visible response hash.

### Comparison with llama.cpp

The November 23, 2026 comparison used cogni-ml `872baf18` and llama.cpp
`e6d624b9` with the same research IQ4_NL GGUF, three passes, FP32 KV,
the same prompt and 48 forced decode IDs, and the same prefill tile
boundaries. Flash Attention was disabled in llama.cpp. Cogni-ml used
`INKLING2_PREFILL_ATTENTION=ordered` and `INKLING2_MOE_PREFILL_ROUTES=32`
with explicit prefill tiles. CLI defaults for this historical comparison
were a 32-token tile, `regular` attention, and 16 expert routes per tile.

Both engines returned one full-vocabulary logit row at the end of
prefill and one after each scalar decode step. Wall time excludes model
load, warmup, and token selection. Prefill rates count prompt tokens and
decode rates count the 48 forced inputs, including the step across the
1,024-token sliding-window boundary on the long fixture.

| Prompt + decode | Prefill tiles | Cogni-ml prefill (tok/s) | llama.cpp prefill (tok/s) | Cogni-ml scalar (tok/s) | llama.cpp scalar (tok/s) |
| --- | --- | ---: | ---: | ---: | ---: |
| 188 + 48 | 128 + 60 | 199.77 (1) | 242.03 (3) | 28.46 (1) | 26.84 (1) |
| 1,022 + 48 | 512 + 510 | 351.62\* | 332.18\* | 25.88 (1) | 25.35 (3) |

Parentheses give the number of quiet intervals out of three warmed
repeats for each phase. Rates are medians of those intervals. The
quiet-host check requires three GPU utilization readings at or below
30% before each phase, then sampled background CPU below one core
total and half a core per process, with gaps below one second.
The asterisk marks the long prefill medians over all three repeats
per engine. Background load left one quiet cogni-ml interval and zero
quiet llama.cpp intervals there, so those prefill rates are diagnostic.
The top-ranked IDs agreed at 47 of 49 positions for the 188-token
N-Hop fixture and 49 of 49 for the 1,022-token fixture.

In a separate warmed run at the same cogni-ml revision, `block4` processed
40.23 tok/s after an 81-token prose prompt and 37.54 tok/s after the
1,022-token prompt. Each rate is the median of three quiet baseline
intervals over 48 decode rows. The benchmark supplies every input ID
in advance, includes greedy top-1 scans, and excludes prefill.
In actual generation, n-gram throughput depends on draft availability
and acceptance.

### Greedy readout on Metal

Resident Metal greedy decode reduces the output projection to one token
ID per row on the GPU. It applies the FP32 softcap before filtering
nonfinite scores and breaks ties by lowest token ID. The n-gram verifier
uses the same reduction for four rows. Use `forward` and `decode_block4`
to read full logit vectors.

On the same research checkpoint and M2 Max at three passes, a warmed
same-binary A/B isolated the GPU reduction with the separate FFN tail.
The timer covers 48 decode rows, including selection, after prefill.

| Prompt + decode | Decode | Quiet pairs | CPU top-1 (tok/s) | GPU top-1 (tok/s) | Paired change |
| --- | --- | ---: | ---: | ---: | ---: |
| 81 + 48 prose | Scalar | 3 | 28.75 | 28.99 | +0.83% |
| 81 + 48 prose | Block4 | 4 | 39.28 | 39.82 | +0.72% |
| 1,022 + 48 | Scalar | 1 | 25.76 | 26.23 | +1.82% |
| 1,022 + 48 | Block4 | 1 | 36.05 | 37.00 | +2.64% |

Arm rates are medians. The change is the median of the within-pair
ratios. The long-context figures are single qualified pairs. The
block4 input is a known continuation with all four rows accepted.
Selected IDs and live KV matched on both fixtures. The rollback
checks also matched live FFN history and the first full FP32 logit row
after replay across the 1,024-token boundary.

### Scalar decode RMS-concat grouping

On Apple Silicon, each eligible scalar attention controller dispatches
three independent RMS-concat threadgroups together before the existing
FP32 projection triplet. Each group keeps the original FP32 reduction
order. This saves 48 dispatches per decoded token on the three-pass
research checkpoint.

A same-binary quiet M2 Max A/B timed 48 forced scalar decode inputs
with full logit readout after prefill. Rates are arm medians over four
alternating pairs per fixture. The change uses the within-pair ratios.

| Prompt + decode | Separate (tok/s) | Grouped (tok/s) | Paired change |
| --- | ---: | ---: | ---: |
| 81 + 48 prose | 29.33 | 29.63 | +1.02% |
| 1,022 + 48 | 26.45 | 26.73 | +1.07% |

Full FP32 logits, live KV, and convolution history matched bitwise
on both fixtures, including the sliding-window boundary and block4
rollback and replay after keeping one through four tokens.


### Scalar K/V convolution and history commit

On Apple Silicon, scalar K/V convolution with more than one tap uses one
dispatch for both convolutions and their raw-history writes. Each thread
reads the old taps for its channel before replacing the current ring slot.
The three-pass research checkpoint saves 144 dispatches per decoded token.

A same-binary M2 Max A/B on AC power timed scalar decode over 48 forced
inputs with full logit readout after prefill. The table uses the pairs
that qualified for the quiet-host gate in three alternating schedules.
Rates are arm medians. The change is the median of the within-pair ratios.

| Prompt + decode | Quiet pairs | Separate (tok/s) | Fused (tok/s) | Paired change |
| --- | ---: | ---: | ---: | ---: |
| 81 + 48 prose | 3 | 29.17 | 29.78 | +1.94% |
| 1,022 + 48 | 9 | 26.34 | 26.65 | +1.19% |

Full FP32 logits, live KV, and raw convolution histories matched bitwise.
The checks covered the 1,024-token boundary and block4 rollback and replay
after keeping one through four tokens.

### Register-resident scalar depth mix

On Apple Silicon, the scalar weighted RMS, Q/K/V RMS triplet, and
controller RMS-concat paths retain the width-2,304 input and two to four
bank rows in registers through softmax and the final RMS. The per-thread
FP32 summation order, SIMD reductions, and bank append are identical to
the generic kernels. Other widths and smaller banks use the generic path.

A same-binary Release A/B on M2 Max used the IQ4_NL checkpoint, fixed
three passes, FP16 KV, and 64 greedy advances after prefill. Each prompt
had four alternating measured pairs after warmup, with stage timing disabled.

| Prompt | Generic (tok/s) | Registers (tok/s) | Paired wins | Median saving (ms/token) |
| --- | ---: | ---: | ---: | ---: |
| 2,048 Crystal code | 37.165 | 38.405 | 4/4 | 0.703 |
| 305 prose | 39.426 | 40.434 | 4/4 | 0.641 |

All 65 token IDs matched for both prompts. Full FP32 logits on the
2,048-token prompt and 12 subsequent decode steps matched bitwise with
Metal API and GPU validation. The resident math specs also check bank
writes, weighted RMS, and raw controller mixtures.

### Direct MoE for two-row verification

Fast resident blocks use the existing direct expert projections for two
rows when both projections use IQ4_NL or Q8_0, as they do for four rows.
This uses the ordered route IDs directly and skips the route buckets.

In a same-binary Release A/B with the IQ4_NL checkpoint, fixed three
passes, and FP16 KV, the verifier received the known greedy continuation.
The timing covers 32 fully accepted pairs per run, with stage timing
disabled.

| Prompt | Grouped (ms/pair) | Direct (ms/pair) | Scalar (ms/token) | Paired wins |
| --- | ---: | ---: | ---: | ---: |
| 2,048 Crystal code | 56.008 | 46.497 | 26.072 | 4/4 |
| 305 prose | 52.454 | 43.894 | 24.659 | 4/4 |

The two paths returned the same 65 IDs on both prompts. With a free
draft, the measured verifier needs about 78% acceptance to break even with
scalar decode. The generation policy retains its existing width and
fallback rules.

Under Metal API and GPU validation, the previous and direct MoE paths
matched bitwise for full FP32 logits and live KV and convolution history
on both prompts. The comparison covered 16 advances for each of full
acceptance, forced rejection, mixed acceptance and rejection, scalar
decode, and EOS in the verifier. Rejection and EOS retained the same
history as scalar decode. The 48 resident math, linear, and attention
specs passed, including an exact two-row check for both expert formats.

### Fused depth mix for two-row verification

The two-row verifier uses the same depth mix, RMS, and controller feature
reductions as scalar decode. Each token gets its own threadgroup per query.
The bank is laid out by depth slot, token row, and channel. Each token
writes its own normalized bank row, and later projections consume the
results in the existing order.

With 32 accepted pairs per run and the same Release settings as above,
the median target step took 44.165 ms instead of 45.400 ms on Crystal code
and 42.689 ms instead of 44.110 ms on prose. The fused path won three of
four alternating pairs on code and four of four on prose. Both prompts
kept all 65 token IDs. This measures target verification with a known
continuation. Native DSpark also pays draft and rejected-token costs.

On both prompts, full-model checks matched the previous path bitwise for
logits, live KV, and convolution history across scalar decode, accepted
pairs, rejected pairs, mixed acceptance, and a forced EOS. The 49 resident
math, linear, and attention specs passed with Metal API and GPU validation
enabled.

### Controller down projections for two-row verification

The two-row Metal verifier projects the prepared Q/K/V controller features
in one dispatch. Each SIMD group computes two token rows for one output
channel. It loads eight lane strides of operands before accumulating them
in the existing FP32 order. The single FFN controller projection uses the
same kernel. The gain and forget projections keep their existing paths.

On the M2 Max, the same Release binary ran four alternating baseline and
candidate pairs per prompt with three fixed passes and FP16 K/V. Median
target time for two accepted rows fell from 45.172 to 40.455 ms on
2,048 tokens of Crystal and from 41.669 to 37.309 ms on prose. The
candidate won all eight pairs and kept all 65 token IDs per run. This
test uses a known draft continuation.

With a real DSpark draft on the same Crystal prompt, forced two-row
verification rose from 33.27 to 36.08 tok/s over two paired runs after
warm-up. Each run accepted 27 of 34 drafts and matched all 65 token IDs.
Scalar greedy reached 37.34 tok/s. The adaptive policy reached approximately
35.5 tok/s with either kernel and attempted at most three rounds per run.

With Metal API and GPU validation, both prompts matched the baseline
bitwise for logits, live K/V, and convolution history across scalar
decode, accepted pairs, rejected pairs, mixed acceptance, and a forced EOS.
The 49 resident specs passed, including a two-row projection with a
partial input tile and odd output width.

### Candidate rows in the DSpark draft

The final draft layer runs its query, attention output, and MLP projections
for the one to three rows consumed by the Markov head. The first two layers
still evaluate all eight rows, and every layer provides all eight block
keys and values. The final queries use their original RoPE positions and
the original committed context window. Fixed-width BF16 projections keep
the existing FP32 accumulation order.

On M2 Max, four warmed Release pairs on 2,048 tokens of Crystal compared
the compact and full draft in the same process with three fixed passes
and FP16 K/V. The median per-run mean draft time fell from 7.80 to
6.85 ms and forced W2 rose from 36.93 to 37.79 tok/s. All four pairs
improved. Each run accepted 27 of 34 proposals and reproduced all 65
target IDs. On 305 tokens of prose, draft time fell from 6.77 to
5.92 ms and forced W2 rose from 27.65 to 27.98 tok/s, also improving all
four pairs. Each run accepted 10 of 51 proposals and reproduced all 65
target IDs. Scalar greedy measured 39.21 tok/s on Crystal and 40.24 tok/s
on prose in this panel.

With Metal API and GPU validation, the compact and full drafts matched
bitwise on every candidate state across 232 W2, W3, and W4 rounds. The
draft proposals and emitted target IDs matched at all three widths on
both prompts.
The 49 resident math, linear, and attention specs passed with both
Metal validators enabled.

### Paired outputs in eight-row DSpark projections

The eight-row BF16 projection uses four SIMD groups per threadgroup, with
each group evaluating two output channels from the same activation loads.
Each channel retains its lane-local FP32 accumulation and SIMD reduction
order. Partial draft blocks and the tiled prefill projection keep their
existing dispatches.

On M2 Max, four warmed Release pairs on 2,048 Crystal tokens with three
fixed passes and FP16 K/V reduced median per-run mean draft time from
7.05 to 6.16 ms. Forced W2 rose from 38.28 to 38.62 tok/s, improving all
four pairs. Every run accepted 27 of 34 proposals and matched all 65
target IDs. Scalar greedy measured 39.35 tok/s in the same panel.

On 305 prose tokens, the median draft also improved in both panels
(5.96 to 5.14 ms and 5.94 to 5.06 ms). End-to-end forced W2 was mixed
(28.46 to 28.07 tok/s and 28.06 to 28.51 tok/s, with two unchanged-kernel
control pairs in the second panel). The verifier accepted 10 of 51
proposals on this prompt.

With Metal API and GPU validation, the original and paired kernels
produced bitwise identical candidate states in 232 rounds on the Crystal
and prose prompts at W2, W3, and W4. All six runs matched the 65 target IDs.
The 49 resident math, linear, and attention specs passed under both
validators, including the odd output width and partial input block.

### Ordered value loading in DSpark attention

The draft attention value reduction walks the chronological context as
two contiguous ring spans at most, followed by the draft block. Loading
four values before the dependent additions exposes independent memory
reads and preserves the original FP32 sum order. The scalar tail of each
span skips loads beyond that span. The kernel uses the same buffers and
threadgroup grid.

On M2 Max, an isolated safe-math comparison at position 2,050 reduced
eight-query-row attention from 0.336 to 0.202 ms and one-query-row
attention from 0.237 to 0.093 ms. All outputs matched bitwise at positions
0, 305, 1,023, and 2,050, including the wrapped context.

In four warmed same-process Release pairs with three fixed passes and
FP16 target K/V, forced W2 on 2,048 Crystal tokens rose from 38.62 to
39.26 tok/s, winning all four pairs. The median per-run mean draft time
after the first round fell from 5.96 to 5.18 ms. Scalar greedy ranged
from 38.06 to 39.03 tok/s across five anchors in that panel. On 305 prose
tokens, the steady draft fell from 5.09 to 4.82 ms and forced W2 rose
from 28.49 to 28.72 tok/s (three of four pairs). Scalar greedy measured
41.08 to 41.17 tok/s. Each arm reproduced all 65 target IDs on both
prompts. Each code run accepted 27 of 34 proposals and each prose run
accepted 10 of 51.

With Metal API and GPU validation, all 70 candidate-state comparisons
across W2, W3, and W4 were bitwise identical. Each width reproduced the
25 target IDs on both prompts. The Crystal prompt exercised the wrapped
context and the prose prompt exercised the short context. All 49 resident
math, linear, and attention specs passed with both validators enabled.

### Adaptive DSpark verification width

The optional drafter starts with two target rows after its two scalar
calibration steps. Six consecutive fully accepted pairs with no outstanding
drafting debt allow a four-row trial. The drafter stays at four rows while
each wide round pays for itself, returns to pairs after an unprofitable wide
round, and retains the per-request budget for falling back to scalar decode.

Same-binary Release runs on M2 Max used three fixed passes and FP16 K/V.
Generation includes the first draft's context setup and excludes prefill.
All 33 timed runs reproduced the scalar token IDs.

| Prompt | Prompt tokens | Output tokens | Scalar tok/s | Previous DSpark tok/s | Adaptive DSpark tok/s | DSpark TG pairs won |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Crystal | 2,048 | 33 | 29.87 | 26.85 | 27.27 | 2/2 |
| Crystal | 2,048 | 65 | 32.58 | 30.96 | 32.59 | 2/2 |
| Python | 104 | 129 | 39.71 | 39.88 | 41.52 | 4/4 |
| Crystal suffix | 224 | 129 | 38.15 | 35.34 | 38.72 | 2/2 |
| Prose | 305 | 65 | 38.21 | 35.74 | 36.56 | 2/2 |

The shortest Crystal continuation still favors scalar and its end-to-end
time grew slightly with the adaptive policy (5.27 to 5.31 s). The 65-token
Crystal continuation improved from 5.78 to 5.71 s end to end. The Python
fixture exercised the wide path. On prose, draft acceptance was zero and
scalar was faster. The Crystal suffix comes from the 2,048-token prompt.

Metal API and GPU validation passed 44 request boundary checks and 51
specs, including cached-prefix recovery across a ring wrap.

### Fused depth mix for four verifier rows

Four-row decode blocks reuse the narrow depth-mix kernels for the attention
and FFN inputs, controller features, and output normalization. Each row keeps
its own bank slots and feature offsets. The dispatch gate covers full
four-row decode blocks, including the target path used by DSpark and n-gram
verification.

Same-binary Release A/B measurements on M2 Max used three fixed passes,
FP16 K/V, and forced four-row DSpark. After warming both arms, each prompt
ran four alternating pairs. The timer covers 128 generation advances after
prefill, and all runs reproduced the same 129 scalar greedy IDs.

| Prompt | Prompt tokens | Separate depth mix (tok/s) | Fused depth mix (tok/s) | Pairs won |
| --- | ---: | ---: | ---: | ---: |
| Crystal suffix | 224 | 43.46 | 45.02 | 4/4 |
| Python | 107 | 49.55 | 50.84 | 4/4 |

Under Metal API and GPU validation, crafted blocks compared full logits and
live KV and convolution state between the paths. They exercised all four
committed lengths and an EOS in the third row, then checked the next scalar
step. These results apply to warmed, forced W4 generation. The adaptive
policy may spend most of a response at W2.

### Shared IQ4_NL expert weights for four verifier rows

The direct resident decode path builds one GPU route plan for four rows
with eight experts per row when the gate/up and down projections are both
IQ4_NL and can share a dispatch grid. Each pair of routes for the same
expert shares the weight unpack in both projections. Unpaired routes use
the original FP32 dot product. The kernels write to the original route
slots, preserving the accumulation order of the weighted sum. The plan
uses 216 bytes from the existing scratch arena.

The first prototype searched for matching expert IDs inside each output
threadgroup. It slowed the case where all 32 routes use different experts.
The separate route plan keeps that case within measurement noise across
16 real model layers and lets both projections use the same pairs.

Same-binary Release A/B measurements on M2 Max used three fixed passes,
FP16 K/V, and forced four-row DSpark where four target rows were available.
After warming both arms, each prompt ran four balanced pairs. Generation
timed 128 advances after prefill. All runs matched the 129 scalar greedy IDs.

| Prompt | Prompt tokens | Direct (tok/s) | Paired (tok/s) | Pairs won |
| --- | ---: | ---: | ---: | ---: |
| Crystal suffix | 224 | 44.94 | 45.42 | 4/4 |
| Python | 107 | 50.68 | 51.67 | 4/4 |

The same prompts ran four pairs with adaptive DSpark. The policy used four
rows in 3 of 65 rounds on Crystal and 1 of 66 on Python. The paired path won
2 of 4 runs on each prompt, so these runs did not establish an adaptive
throughput gain. Both arms produced the same scalar greedy IDs.

All 55 specs passed with Metal API and GPU validation. Crafted blocks
checked committed prefix lengths one through four and EOS inside the block.
They compared the live KV and convolution state, the full logits where
requested, and the next scalar step. Kernel probes also covered all-single,
all-paired, and mixed route lists, including triple and quadruple expert
occurrences.

### Fused convolutions for two verifier rows

The resident two-row verifier computes K and V convolution in one dispatch,
adds the FFN residual in the convolution kernel, and runs the static attention
output convolution directly after the Q8_0 output projection. Each channel
consumes both output rows before updating its history with the raw inputs.
The verifier still uses the existing speculative commit and rewind paths.

Same-binary Release A/B on M2 Max used three fixed passes and FP16 K/V.
After warming both arms, each prompt ran four balanced pairs. Generation
timed 128 advances after prefill and every run matched 129 scalar greedy IDs.

| Prompt | Prompt tokens | Verifier | Separate (tok/s) | Fused (tok/s) | Pairs won |
| --- | ---: | --- | ---: | ---: | ---: |
| Crystal suffix | 224 | Forced W2 | 44.79 | 46.11 | 4/4 |
| Python | 107 | Forced W2 | 35.81 | 37.81 | 4/4 |

Adaptive DSpark matched the same IDs on the 2,048-token Crystal prompt and
107-token Python prompt. In one measured pair per prompt the adaptive policy
chose different verifier schedules. Among the three pairs per prompt with
identical schedules, the fused path won all three on Crystal and one on
Python. Those results do not establish a general adaptive gain.

All 55 focused specs passed under both Metal validators. Real-checkpoint
checks matched full logits, live convolution history, KV, and the next
scalar step after committing one or both rows and after early EOS. The checks used a one-token prefix and a 1,026-token prefix
that crossed the 1,028-row sliding KV ring during verification.

A separate output-head experiment with two output channels per SIMD group
showed no repeatable gain. Extending the GPU expert route plan to W2 also
had mixed results and stayed experimental.

### Three-pass decode follow-up

On the IQ4_NL Crystal workload, the diagnostic single-command-buffer profile
measured 28.5–29.8 ms at one row, 40.2–41.0 ms at two rows, and 57.4–58.1 ms
at four rows. Attention projections used 4.44, 5.34, and 6.74 ms. Routed
gate/up and down together used 7.83, 14.27, and 24.93 ms. The apparent layer
setup cost includes timestamp boundaries. Attention input mixing and
controller projections are the larger measured pieces of actual setup work.

Preloading more Q8 attention projection blocks preserved the established
arithmetic order. It won all eight forced W2 pairs on Crystal and prose.
In the complete adaptive policy on Crystal it moved the median from 40.90
to 41.01 tok/s and won two of four pairs. Python and the repetitive sensor
log also split their pairs. Full logits, sampled live state, and the next
scalar result matched across acceptance, rejection, and early EOS under
both Metal validators. Keep the established projection schedule.

The adaptive policy pays different costs per emitted token depending on
the workload. The diagnostic runs use the real draft and retain the scalar
greedy IDs. Rollback takes under 0.004 ms per emitted token in this sample.

| Prompt | Policy rounds | Draft per emitted token | Target per emitted token |
| --- | --- | ---: | ---: |
| Crystal source | W2 | 2.96 ms | 21.46 ms |
| Python code | W2 | 2.63 ms | 19.82 ms |
| Prose | W2 | 4.86 ms | 35.05 ms |
| Repetitive sensor log | W2 | 2.74 ms | 19.61 ms |

The prose sample emitted one token in each of its measured initial W2
rounds. Forced W4 was cheaper per emitted token for Python and the sensor
log, while the adaptive sample rarely had enough evidence to stay at W4.
An offline replay of the scalar IDs found that accepting a lone historical
match would introduce earlier misses on Crystal and the sensor log. The
history proposer still requires corroborating occurrences.

The history verifier retains measured savings up to the cost of one
scalar step. After a history block that commits fewer than three rows,
it keeps looking only when the block leaves a positive balance. The neural
draft uses its existing width and fallback policy. This changes when history
is consulted and preserves the target verification and committed-prefix rules.

On Crystal source, the policy verified three additional full history
blocks after a two-row match, reduced neural draft rounds from 48 to 42,
and raised the median from 40.74 to 42.18 tok/s in four out of four warmed
Release pairs. All 97 output IDs matched in each arm. Two other Crystal
source windows, Rust, Python, and prose offered no history blocks. The
repetitive sensor log accepted the same eight full history blocks.
Forcing a wrong first proposal after the two-row match exhausted the
credit. History then stopped and all 97 output IDs still matched greedy.

## Fixed-depth Metal execution contract

Scalar decode submits one Metal command buffer per token. Prefill evaluates a
bounded tile of consecutive tokens together at every layer visit and reads
one logit row for the whole prompt. The same per-visit KV and convolution
histories continue into decode. Each new query reads old history and the
causal part of its tile before the tile can overwrite the sliding cache.
Intermediate buffers stay on the GPU across the prelude, repeated core,
and epilogue. With fixed depth, the CPU submits the work and reads token
IDs or the requested logit rows.

The resident Metal reference profile accepts explicit tile sizes from 1 through
128 and the wider sizes 256, 512, and 1,024. Its default is 32 and it uses
float32 staging. The explicit wide modes keep final tiles of
fewer than 16 rows at the same boundary as the 128-row mode.

With `--prefill-tile 1024`, projections, convolutions, and expert routing
can use the full tile. Attention works in spans of up to 512 rows and
commits KV after each span. This bounds the ordered attention score panel
to 48 MiB on the research checkpoint (512 rows, 24 heads, and 1,024 keys
for packed attention, or 32 rows, 24 heads, and 16,384 keys for global
attention). The sliding K/V panel covers the union of the span's
windows, up to 1,535 keys or about 12 MiB for K and V together.

Select `--prefill-tile auto` or pass `auto_prefill_tile: true` to
`Inkling2Engine.new` to use up to 128 rows on a fresh sequence. The same
cap applies to short appends. When the engine already has a live prefix and
one `prefill` call appends at least 512 tokens, that call uses tiles of up to
512 rows. The CLI prefills one fresh sequence. Use consecutive `prefill`
calls on the same engine to exercise the wider KV append path. Automatic
sizing requires resident Metal and is mutually exclusive with an explicit
tile in the engine constructor.

Tiles from 16 through 1,024 rows use grouped expert GEMM on Apple Silicon
when at most 256 experts are present. The GPU groups routes by expert for
the IQ4_NL and Q8_0 gate/up and down GEMMs. Gate/up applies SiTU in its
epilogue. The down output returns to the original token and routing rank
for the weighted sum. The tile height is a runtime dispatch parameter.
The Metal pipeline cache keys kernels by function name. Wider tiles grow
the reusable scratch buffers as needed.

Set `INKLING2_MOE_PREFILL_ROUTES=32` to try two expert tile widths in the
grouped path. The GPU router sends tiles with up to 16 routes to the M16
GEMMs and denser tiles to the M32 GEMMs. It writes the dispatch sizes from
the map counts. Both widths keep FP32 staging and accumulation. The mode
adds one routing pipeline and four GEMM pipelines to the warmed cache.
On an M2 Max with the research IQ4_NL GGUF at three passes, appending a
512-token tile after a 510-token prefix improved from 225.0 to 232.5
tokens/s in two quiet A/B pairs. Logits and KV matched bitwise.
`INKLING2_MOE_PREFILL_ROUTES=16` is the default.

Set `INKLING2_MOE_PREFILL_ROUTES=64` for the optional wide-prefill
mode. It batches full sets of 64 routes per expert with one shared
FP32 weight tile and uses the M16/M32 GEMMs for the tail. Prefill
tiles with fewer than 64 tokens keep the smaller route widths.

Set `INKLING2_MOE_PREFILL_ROUTES=16_indirect` to launch the M16 gate/up
and down GEMMs using the actual tile count. The routing kernel writes both
Metal dispatch grids into GPU scratch and reuses the existing FP32 M16
GEMMs. Warming this mode after direct M16 adds one routing pipeline.

The resident path fuses Q/K/V/R preparation. Eligible Q8_0 attention
projections share a dispatch in scalar decode and block4 verification.
The scalar kernel preloads pairs of K32 blocks and accumulates them in
the original FP32 order. On a three-pass M2 Max run at 1022+48, the
grouped projection intervals fell from 4.68 to 4.43 ms per token.
On Apple Silicon, prefill tiles with 16 to 1,024 rows can run compatible
Q8_0 Q and gate projections in one dispatch with a shared 32-by-32 FP32
input tile. Each projection keeps its own FP32 accumulation order and
output buffer binding. Eligible F32 loop controllers compute gain,
forget, and their epilogue together in scalar decode and prefill.
Scalar IQ4_NL MoE fuses gate/up with SiTU and reuses activation loads.

Decode attention with more than 64 visible keys partitions the key
range and combines the softmax partials before applying the output gate.
The optimized split-K kernel computes scores once per partition and reuses
them for PV. Its sliding-window loop walks contiguous spans of the KV ring
in logical order, preserving the FP32 summation order across wrap.
On Apple Silicon, scalar decode uses eight SIMD groups for scores and
exponentials when the largest partition holds at least 128 keys within
the active score cache limit and the model has 128 head channels and
16 relative channels. Each PV channel accumulates in ascending key order
and the merge visits partitions in order.
On the supported fast profile, the parallel kernel caches up to 4,096
scores per partition. Global attention uses four partitions through
16,384 visible keys and adds partitions as the context grows. On Apple
Silicon, fast block verification uses eight SIMD groups for cached
scores on global attention once a block reaches 16,384 visible keys.
At 32,768 visible keys and above, fast scalar global attention on Apple
Silicon shares FP16 K/V loads across three query heads per KV head when
the model has 128 head channels and 16 relative channels. Separate score
and value dispatches preserve the split-K boundaries, FP32 reduction
order and merge. Their temporary storage uses three FP32 values per key
and KV head plus three per partition and KV head for the maxima and up
to one padded key per partition.

Set `INKLING2_PREFILL_ATTENTION=scores` to cache FP32 scores during
multirow resident prefill. Set it to `shared_kv` to share each K/V load
across two adjacent query rows and their three query heads per KV head.
The default `regular` mode is the reference for bitwise comparisons.
The experimental kernels require 128 head channels, 16 relative channels,
and at most 1,024 visible keys in every query row of the tile. The shared
kernel also requires three query heads per KV head. Other shapes and
decode use the existing attention dispatch.

The prefill kernels keep the zero-logit sink and the reference FP32
accumulation order. Both modes size their threadgroup score storage at
dispatch.

Set `INKLING2_PREFILL_ATTENTION=ordered` to batch queries in FP32.
QK keeps the lane-local additions and SIMD reduction of `scores`. One
kernel computes softmax and PV, starting with the zero-logit sink and
visiting keys in ascending order. The ordered paths require a vector-aligned
gate, 128 head channels, 16 relative channels, and up to 24 query heads
and eight KV heads.

Spans of 64–512 rows with up to 1,024 visible keys per query pack K and V
in chronological order. Global spans of 32–512 rows with 1,025–16,384
visible keys and three query heads per KV head use panels of up to 32
queries. They read K and V directly from the prefix cache and the active
span. The QK kernel shares key loads across the three heads and skips
the relative term on key tiles wholly outside the relative extent.
Each panel reuses the same score scratch. Each span commits K and V once.
Other spans use `scores` when eligible and regular attention otherwise.

The fixed-depth resident Metal engine also exposes
`decode_block4(StaticArray[id0, id1, id2, id3])` for forced continuations.
It evaluates all four input IDs in one command, returns the unpadded
next-token logits after each input, and advances the sequence by four.
Each row uses the decode reduction order. Grouped routes share packed
weight loads for tokens routed to the same expert. Four-row Mini fast
blocks use direct matvec for IQ4_NL and Q8_0 expert weights. Eligible Q8_0
projections reuse activation reads across rows. The attention output
projection can apply its static convolution and commit raw history in the
same kernel.
Compare the returned logits and retained F32 KV with four `forward` calls
from the same prefix to test the block path independently of prefill
arithmetic.

The staged backend remains available for adaptive depth, traces, and
checkpoint layouts outside the resident kernel bounds. Backend selection
occurs before the sequence starts. Validate resident execution against
the staged backend with the same forced IDs, including a cache wrap and
a continuation after prefill. The real-checkpoint gate compares every
logit and each visit's retained KV with 3 and 10 passes.

## Four-token Metal verification

The verifier takes three-line token fixtures. The header holds
`prompt_tokens vocab_size decode_steps` in that order. The next line holds
the prompt IDs, and the last line holds the forced inputs followed by the
next known token. Use the same prefix and forced inputs for both decode
paths.

```sh
make build/inkling2_verify_bench
./build/inkling2_verify_bench --model /path/to/research-IQ4_NL.gguf \
  --case /path/to/lookup-3.txt --case /path/to/lookup-10.txt \
  --mode verify --scenario all
./build/inkling2_verify_bench --model /path/to/research-IQ4_NL.gguf \
  --case /path/to/lookup-3.txt --passes 3 --mode bench --pairs 2
```

The default corpus scenario uses the fixture as supplied. The other two
scenarios cross the 64-key attention split and the 1,024-token sliding
window. The verifier compares raw float32 logit bytes at every output row
and after one follow-up scalar step. It checks the position and raw K/V
bytes at every layer visit after prefill, the first block, and the final
block. A differing byte makes the command fail.

Timing uses fixed prefill tiles of up to 128 tokens and resets to the same
prefix before each lane. Each timed lane copies all logit rows. Warmup and
prefill are outside the timer. The JSONL reports elapsed time and Metal
submissions for both lane orders. This timing measures blocks with four
known inputs. Speculative generation also depends on how many rows it
can commit per block.

## Greedy n-gram verification

The Metal generator and server use n-gram verification for greedy generation by
default. See the [native DSpark option](inkling2-serving.md#greedy-decode-and-dspark) for
checkpoint-based drafting on three-pass Metal.
Use `--no-ngram` to select scalar decode. The decoder looks for a matching
suffix of six to eight token IDs in its history. When the match supplies
three candidate IDs, it verifies them in one block with the exact pending
token. It commits the matching prefix and takes the next ID from the target
model.

Sliding KV and convolution histories reserve up to four extra physical rows.
The logical attention window is unchanged. After a mismatch the decoder
shortens the logical prefix, and later steps overwrite rejected rows. This
requires no GPU cache copy or replay. The decoder takes a scalar step
whenever it finds fewer than three candidates. If verification commits
fewer than three rows, the rest of the completion uses scalar decode.

On the research IQ4_NL checkpoint at 3 and 10 passes, two repeating
continuations accepted all 24 proposed tokens over eight blocks each.
The story and six-hop lookup continuations produced no drafts.
Greedy output matched scalar decode in these cases and on a mixed
counter-record continuation with partial acceptance. In an earlier
three-pass M2 Max comparison at `7dc3116c`, the six-fixture mixed workload
rose from 26.12 to 28.14 committed decode tok/s (+7.75%) with n-gram drafting.
The five fixtures with matched prefill and decode brackets gained 0.89%
in combined throughput. Timings included rejected verification rows,
rewinds, and scalar fallback. This result depends on repeat frequency.

## Greedy 3→10 depth speculation

The experimental `inkling2_generate --depth-speculation --passes 10`
path targets the variable-loop research checkpoint on resident Metal.
It drafts up to three candidate IDs after the exact pending token. For
each of the four inputs it saves the prelude state and third-pass message
bank on the GPU, then feeds passes 4–10 with a single exact decode tile.
The research layout uses a 144 KiB private Metal buffer for the four-row
checkpoint. The draft epilogue has its own KV and convolution histories,
which are populated during prefill and scalar fallback. At a mismatch
or EOS, each history retains the prefix accepted by the target. The four
reserved ring rows preserve the previous live prefix while the verifier
runs. The flag is exclusive with n-gram drafting and requires fixed depth.

The parity gate compares the raw bytes of all four float32 logit rows
against serial depth 10. It hashes each visit's live KV bytes and positions
against serial depth 10 for the target and serial depth 3 for the draft
epilogue. It repeats the logit and KV checks after the next scalar row for
each possible commit length. The 62-token prefix crosses the 64-key
attention dispatch boundary. The 1,026-token prefix crosses the 1,028-row
physical ring during the block while keeping a 1,024-token logical window.

Timing measures natural greedy completions and counts committed rows
of decode. Wall time includes draft, verification, rollback, replay, and
scalar tails. Each pair starts from the same prefix and checks the exact
generated token IDs. Prefill and decode are timed separately.

```sh
make build/inkling2_depth_bench
./build/inkling2_depth_bench --model /path/to/research-IQ4_NL.gguf \
  --case /path/to/four-row-fixture.txt --mode verify --scenario physical_wrap
./build/inkling2_depth_bench --model /path/to/research-IQ4_NL.gguf \
  --case /path/to/lookup-10.txt --case /path/to/story-10.txt --mode bench --pairs 4
```

On the M2 Max with research IQ4_NL weights and prefill tiles of up to
128 tokens, the original `47cbfe40` runs produced the following decode
results after warmup.
Both intervals of each retained pair had sampled background CPU below
one full core, with samples less than one second apart. The speedup is
the median of the paired ratios.

| Prompt | Prompt tokens | Committed decode rows | Discarded / verified rows | Pairs | Serial 10, tok/s | 3→10, tok/s | Decode speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Repeated sentence | 211 | 32 | 0 / 32 | 2 | 6.80 | 8.87 | 1.30× |
| Repeated logs | 272 | 32 | 0 / 32 | 2 | 6.37 | 8.53 | 1.34× |
| Counter records | 187 | 32 | 0 / 32 | 2 | 6.81 | 7.93 | 1.16× |
| Six-hop lookup | 188 | 16 | 0 / 16 | 2 | 6.98 | 9.14 | 1.31× |
| Short story | 46 | 16 | 2 / 16 | 1 | 6.91 | 7.77 | 1.12× |

The story pair ran speculation first. Background CPU spikes excluded its
serial-first pairs. The other four prompts each had a retained pair in
each order. All generated IDs matched serial depth 10. Prefill timing
varied with order. For the six-hop case, the combined prefill and decode
ratios were 0.89× with the serial lane first and 1.18× with speculation
first.

## Checkpoints used for verification

| Checkpoint | Hugging Face revision | SHA-256 |
| --- | --- | --- |
| Inkling-2-Mini-IQ4_NL.gguf | `db61c5b492a6a034d986328d28274af0a439aa6c` | `cbdf3fa9dc50a4124977980f37da4f1fa764b0cfe800d275cd43d26ce2a81af4` |
| TML-d24-varloop-research-IQ4_NL.gguf | `618c48f1e3c54094333e3e652a92b1d99c52e34d` | `e9f70a167e54794bebce2d456b2118730b74fa7c35e23cb1abd4378f66b17bb2` |

The GGUF layout uses IQ4_NL for the early routed experts, Q8_0 for dense
projections and the last four layers' experts, and F32 for the loop controllers
and router. The loader checks loop metadata and tensor layout and extents
before decode.

## Historical Metal baselines

### Staged Metal MoE

On an Apple M2 Max with the research checkpoint, the Metal MoE path matched
the native engine at `9fdba2dd` on all 256 top-ranked tokens. The comparison
replayed the same token histories and checked all 200,058 float32 logits at
each sampled position. The largest absolute logit difference was `6.99e-5`.

Both builds warmed the first 16 prompt tokens and reset the sequence before
timing prefill and 31 decode steps separately. The table gives the median of
three runs per depth for the 46-token story prompt and one run per depth for
the 188-token six-hop lookup prompt. The host had background CPU load during
these runs.

| Prompt tokens | Passes | Prefill before → after (tok/s) | Decode before → after (tok/s) |
| --- | ---: | ---: | ---: |
| 46 | 3 | 6.78 → 6.55 | 5.32 → 5.15 |
| 46 | 10 | 1.77 → 2.10 | 1.63 → 1.85 |
| 188 | 3 | 4.13 → 5.27 | 3.49 → 3.81 |
| 188 | 10 | 1.33 → 1.55 | 1.16 → 1.24 |

A separate eight-token decode trace counted 337 → 241 synchronous Metal
submissions per token at 3 passes and 1,093 → 829 at 10 passes. In an
adaptive smoke test with a 10-pass limit and Δ = 0.15, the engine backfilled
16 passes and generated `Paris.`.

### Initial resident Metal parity

The resident path matched the staged engine at all 68 output positions
across the 46-token story and 188-token six-hop lookup prefixes, with 3 and
10 passes on the research checkpoint. Each run compared all 200,058 logits
at the end of prefill and after each of 16 identical decode steps. The
maximum absolute logit difference was `1.01e-4`. Cache row counts and
positions agreed at every layer visit after prefill and after decode. The
largest absolute differences were `5.70e-4` for K and `5.20e-4` for V.
The focused Metal specs also check an overflowing sliding window, continued
decode after prefill, and cache reuse after reset.

### Matched prefill tiles and Q8_0 projections

A repeat on the 188-token six-hop prefix used six matching Metal tiles
of 32, 32, 32, 32, 32, and 28 tokens in both engines. At 3 and 10 passes
the original resident path achieved 59.90 and 20.82 tok/s, and the
pinned llama.cpp reference achieved 127.96 and 39.87 tok/s. Giving
llama.cpp a single 188-token batch raised its throughput by about 2.1×.

The M2 Max GPU profile at 3 passes attributed 46% of the GPU command
time to MoE, 43% to attention projections, and 5.5% to attention and KV
work. This diagnostic split compute encoders at stage boundaries.

On Apple Silicon, Q8_0 projections with at least 16 input rows use
SIMD matrix multiplication. Each threadgroup stages dequantized weight
blocks and activations in float32 and accumulates a 32-by-32 output tile
in float32. In an interleaved A/B run on a busy host, median prefill
time fell from 4.97 to 3.59 seconds at 3 passes and from 11.78 to
9.28 seconds at 10 passes. Across both depths the largest absolute
logit difference was `8.48e-5` and the largest absolute K or V
difference was `7.43e-4`. All 34 top-ranked tokens matched, as did
all cache row counts and positions after prefill and forced decode.

The final matched-tile comparison reached 82.88 and 30.29 tok/s for
cogni-ml at 3 and 10 passes. The local llama.cpp checkout at
`e6d624b9` reached 141.11 and 48.25 tok/s. Its 10-pass graph required
increasing the node reserve from 22,528 to 44,032 in the benchmark build.

### Grouped expert GEMM

The initial grouped kernels bucketed routes on the GPU for 16–32-token
prefill tiles with up to 256 experts. The IQ4_NL and Q8_0 gate/up and down
GEMMs shared the route map and each dequantized weight tile across up to
16 routes for one expert.

On the same 188-token research-checkpoint case and six tiles, an interleaved
A/B comparison on the M2 Max gave the following medians of three timed runs
per path. The comparison kept the Q8_0 projection path active on both sides.

| Passes | Per-route matvec (tok/s) | Grouped GEMM (tok/s) | Throughput gain |
| ---: | ---: | ---: | ---: |
| 3 | 80.42 | 92.95 | 15.6% |
| 10 | 29.98 | 33.92 | 13.1% |

All 17 top-ranked tokens at each depth matched across 200,058 logits per
position. Cache row counts and positions matched at every layer visit
after prefill and after the 16 forced decode steps. At 3 passes, maximum
absolute differences were `1.00e-4` for logits, `4.79e-4` for K and
`3.34e-4` for V. At 10 passes, they were `6.72e-4`, `3.65e-3` and
`4.75e-3`, respectively.

## Verification

On Apple M2 Max, the CLI completed `The capital of France is` with `Paris.`.
For fixed depth, the full-vocabulary comparison below used English and Russian
prefixes for Mini and the English prefix for the research checkpoint. It
included continuation tokens and used float32 attention caches.

| Checkpoint and depth | Matching top-ranked token | Highest per-position logit RMSE |
| --- | ---: | ---: |
| Mini, 3 passes | 20 / 20 | 6.18 × 10⁻⁶ |
| Research, 10 passes | 8 / 8 | 5.10 × 10⁻⁶ |

The reference was
[llama.cpp at `29b52d39`](https://github.com/ggml-org/llama.cpp/tree/29b52d398b294509746ec0a3f28948a3107c0213).
Its 10-pass run used a larger graph allocation to fit 132 layer visits.

In the adaptive example above, the six evaluated positions exited after
4, 4, 6, 6, 9, and 7 passes. Each reported delta matched the corresponding
fixed-depth trace. Including 16 deferred passes, the core ran 52 times
compared with 60 for fixed depth. At a threshold of 0.08, the last two
positions reached the cap and deferred work brought the total back to 60.

The Metal check for `872baf18` compared the block4 output fusion with
the unfused path on 1,022 prompt tokens and 48 forced decode steps at
three passes. With Metal API Validation enabled, all 49 full-vocabulary
logit rows and live KV at 13 checkpoints matched bitwise across 48
layer visits. The check included retaining one through four rows of a
block, rollback across the physical ring boundary, and the next scalar step.

Run the focused CPU and Metal specs from the repository root.

```sh
crystal spec -Dcpu_only spec/inkling2_*_spec.cr
make build/bridge.o
MTL_DEBUG_LAYER=1 crystal spec spec/inkling2_*_spec.cr \
  --link-flags="-fuse-ld=/usr/bin/ld $PWD/build/bridge.o -framework Metal -framework Foundation -lc++"
```
