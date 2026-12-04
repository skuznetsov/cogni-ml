# Qwen4-35B-A3B text prototype

The native Crystal and Metal CLI runs the 40 base text blocks on Apple Silicon.
It accepts one raw prompt and emits a greedy continuation. The default context
is 128 positions. Set `--context` to opt into up to 2,056 positions, including
generated tokens fed back to produce the next token. The supported checkpoint is
[Unsloth UD-IQ4_XS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/85a51187d937d87d799be9a10fa30732ee31432c/UD-IQ4_XS)
at revision `85a51187d937d87d799be9a10fa30732ee31432c`.

## Build and run

```sh
make build/bridge.o
crystal build --release experiments/qwen4/qwen4_generate.cr -o build/qwen4-generate \
  --link-flags="$PWD/build/bridge.o -framework Metal -framework Foundation -lc++ -fuse-ld=/usr/bin/ld"

shard=path/to/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS
build/qwen4-generate \
  --backbone "$shard-00001-of-00002.gguf" --ple "$shard-00002-of-00002.gguf" \
  --prompt 'The capital of France is' --tokens 8 --trace
```

The CLI emits continuation bytes on stdout and reports token IDs on stderr with
`--trace`. The files use about 29.8 GiB of disk space together. Keep the shards
in place while the CLI is running. On a device with sufficient Metal memory,
`--resident-weights` uses one no-copy Metal buffer for the backbone.

## Memory and scope

Metal runs matrix-vector projections and the routed and shared experts. Crystal
keeps the attention cache, recurrent state, hyper-connections, PLE history, and
token selection. Quantized backbone matrices share one read-only file mapping
per session. By default Metal wraps only the active layer's file ranges, with a
640 MiB layer limit on the total window sizes. The resident option wraps the
whole 19.1 GiB backbone and requires it to fit the device's maximum buffer size
and half of its recommended working set after current allocations. PLE reads
only the selected compressed rows from its separate shard. One token uses
16 rows, or 1,152 compressed bytes before read coalescing. macOS can retain file
pages between requests.

This CLI is a single-session text prototype. Multimodal input, MTP,
concurrent sequences, and chat templates are outside this scope. The reference for
the layer order and tensor layout is
[llama.cpp qwen4exp](https://github.com/ggml-org/llama.cpp/blob/74e7f44650e264c311e777cd894e24f9847dc050/src/models/qwen4exp.cpp).

## Checkpoint validation

On an Apple M2 Max with 64 GiB, the CLI matched the reference byte for byte and
by prompt and generated token ID with one-token batches, greedy sampling, and
MTP disabled. The table shows one end-to-end run per case.

| Prompt and mode | Generated token IDs | Wall time | System CPU | Max RSS |
| --- | --- | ---: | ---: | ---: |
| `The capital of France is`, original `d0bcd600` | `11751 13 561 6511 314 9338 369 524` | 35.91 s | 26.91 s | 211 MiB |
| `The capital of France is`, windowed | `11751 13 561 6511 314 9338 369 524` | 20.61 s | 10.31 s | 209 MiB |
| `The capital of France is`, resident | `11751 13 561 6511 314 9338 369 524` | 9.65 s | 3.21 s | 211 MiB |
| `Столица Франции —`, windowed | `198528 16467 1892 170634 22346 172466 200500 200998` | 11.25 s | 5.13 s | 211 MiB |
| 122 copies of ` one` followed by ` The capital of France is`, resident | `11751 13` | 30.72 s | 4.86 s | 231 MiB |

The last case fills all 128 context slots with 127 prompt tokens and the first
generated token fed back. System swap usage was unchanged across the windowed
and resident runs. Process RSS from `/usr/bin/time -l` covers only part of
system-wide file-cache and Metal memory usage. The 32 GiB target still needs a
run on a machine with that capacity.

### Sparse QSA

The pinned checkpoint keeps up to 512 complete QSA groups of four positions
each plus the incomplete tail. The first pruning occurs at 2,052 positions
when 513 complete groups compete. On the M2 Max, the instrumented native run
with resident weights matched all 2,052 input IDs, the four generated IDs
`11751 13 561 6511`, and the continuation bytes. It took 639.49 seconds.

At the first pruning position, the Crystal selector reproduced all ten QSA
layer selections when fed the queries and pooled keys captured from llama.cpp
with both one-token and 128-token prefill chunks. Layer 3 discarded zero-based
group 458 in every run. With independently computed inputs, the native run's
masks matched four of ten layers against the one-token reference and six of ten
against the 128-token reference. The two reference runs themselves selected
different masks in six layers. Setting the reference KV cache to F32 with
128-token chunks still matched six of ten native masks.

In a separate end-to-end control with a test-only budget of eight positions,
the decoders dropped the same group in each of the ten QSA layers at position
12 and matched all four output IDs and continuation bytes. The release CLI
also matched the reference IDs and output bytes in windowed mode with 129
prompt tokens and one generated token fed back into a 130-position context.

Use the following input and weight mode to reproduce the long run with the CLI.

```sh
prompt="$(python3 - <<'PY'
words = 'one and two in red with blue from Paris through London over water near land before time after night under light'.split()
prefix = ' '.join(words[i % len(words)] for i in range(2047))
print(' ' + prefix + ' The capital of France is', end='')
PY
)"
build/qwen4-generate \
  --backbone "$shard-00001-of-00002.gguf" --ple "$shard-00002-of-00002.gguf" \
  --prompt "$prompt" --context 2056 --tokens 4 --trace --resident-weights
```

### Experimental Metal layer graph

The opt-in layer graph keeps mHC, recurrent and attention state, PLE
transforms, and MoE activations on Metal. It retains the same 2,056-position
context limit and the CPU-orchestrated path for rollback. The resident graph
submits one command buffer per text layer. The windowed graph submits the
router with the first half of the layer, then copies its selected experts into
a reusable packed arena and submits the second half. The output head submits
separately when logits are requested. PLE reads the same indexed compressed
rows as the existing decoder.

Enable the graph with `--metal-graph`. It uses read-only mmap expert
staging in windowed mode by default. Add `--staging-pread` to copy selected
experts into the same Metal arena with positioned reads. For this checkpoint,
one arena holds approximately 13 MiB. Process RSS in mmap mode includes the
expert pages read into that arena.

On the M2 Max, the graph matched all prompt IDs, generated IDs, and output
bytes from the reference cases above for the 8-token English continuation
in both weight modes and with pread staging, for the 8-token Russian
continuation in windowed mode, and for the 128-position resident case.
The English run submitted 488 Metal commands with resident weights and 968
with windowed weights across 12 evaluated positions and 8 output heads.
The profiled resident decode had a median of 46.8 ms across seven feedback
steps. This interval excludes the first registration of the resident buffer.
The shared staging buffer bounds Metal expert memory. System memory
pressure on a physical 32 GiB Mac is unmeasured.

### Initial Metal prefill chunks (`24b250db`)

`--prefill-batch N` originally grouped up to four prompt positions into each layer's
command sequence. Each layer processes those positions in causal order.
The windowed graph originally packed the selected experts separately for
each position between its router and expert commands.

On the M2 Max, chunk sizes one and four produced bitwise-identical logits
at the last prompt position and the first feedback position on the
128-position case in resident, windowed mmap, and windowed pread modes.
A separate five-token English prompt exercised a one-position final chunk
in windowed mmap mode and matched all eight reference output IDs and bytes.

| Weight mode, 128 positions | Metal submissions, chunk 1 → 4 | Profiled interval, chunk 1 → 4 |
| --- | ---: | ---: |
| Resident | 5,122 → 1,322 | 9.93 s → 9.05 s |
| Windowed mmap | 10,242 → 2,642 | 18.62 s → 12.18 s |

The interval spans the first Metal submission through the final wait,
including the host time between them. The runs are single samples.
Sampled Metal allocations with windowed weights peaked at 487 MiB
with chunk size one and 526 MiB with chunk size four. These allocation
samples include the output projection and exclude the OS file cache.

The 2,052-token sparse prompt above also matched all input IDs, four output
IDs, and continuation bytes with resident chunk size four. It crossed the
first real QSA pruning threshold and used 20,644 Metal submissions.
The full profiled run took 126.50 seconds.

The same prompt matched in windowed mmap mode with chunk size four.
The allocation-instrumented windowed run took 182.43 seconds on the
64 GiB M2 Max. Sampled Metal allocations peaked at 613 MiB and maximum
process RSS was 8.62 GiB, including file-backed pages. System swap usage
was unchanged across the run.

### Throughput and MTP verification

The graph keeps the existing 2,056-position bound. A
resident step or prompt chunk encodes all text layers and the requested
head in one command. Windowed mode retains the two-command layer boundary.
The comparison oracle is the same checkpoint and graph at `24b250db`.
Count completed submissions and compare logits and continuation bytes
before comparing warmed feedback time.

The first resident comparison dropped from 488 to 12 completed commands
over five prompt positions and seven feedback steps. Generated IDs and
bytes matched the reference. At 127 prompt positions and one feedback
step (chunk width 4), 33 commands completed and both full FP32 logit
digests matched the old graph. The equivalent windowed short run still
completed 968 commands and matched the continuation byte for byte.
An instrumented resident A/B/B/A run on M2 Max measured median warmed
feedback time of 45.14 ms before the change and 37.36 ms after it (14
steps per build). First-use weight registration was excluded.

### Multi-token prefill

With `--metal-graph`, `--prefill-batch` accepts 1 to 64 positions and
defaults to 1. GDN recurrence, QSA cache writes and selections, and PLE
history still advance in causal order. The output head reads the last
prompt position. Generated tokens still advance one position at a time.
In windowed mode the router runs first. Each layer then copies every
selected expert at most once, remaps the routes into the compact arena,
and keeps the original per-token expert order for the weighted sum.

Dense F32, BF16, Q8_0 and Q5_K projections use a 32-by-32 FP32 SIMD
matrix tile starting at 16 positions where the shape fits. The tile
follows the Inkling 2 SIMD matrix layout and uses 8 KiB of static
threadgroup memory. Narrow Q8_0 and BF16 projections use a four-position
SIMD tile. Q6_K uses a direct tile for two to four positions at input
width 256. The full-vocabulary Q6_K output head keeps the existing GEMV.
The shared FFN and the router use the same dense dispatch policy.

On the 127-position reference prompt, an A/B/B/A comparison of the previous
windowed chunk-4 graph and the new chunk-32 graph measured prefill times of
10.99, 3.31, 3.30, and 9.94 s. At the prompt boundary and after one feedback
token, both 248,320-element logit vectors were bitwise identical for resident
widths 1, 2, and 4. Compared with width 1, all logits were finite and the
maximum absolute error across both vectors was 1.30e-5 for width 16 with
`pread` and 2.39e-5 for widths 32 and 64 with mmap. The greedy IDs were
identical across these runs. All 43 Qwen4 specs passed on M2 Max, and the
five batch projection and MoE examples also passed with Metal shader
validation enabled.

A separate experiment grouped the routed expert projections in four-route
tiles. On the 127-token windowed prompt with chunk width 32, matched A/B/B/A
runs measured 2.33 s of aggregate GPU time with direct expert kernels and
3.72 s with grouped projections. The windowed graph uses compact staging
with the direct expert kernels.

On the 64 GiB M2 Max, the 2,052-token sparse reference prompt and four-token
continuation took 83.23 s wall time with windowed mmap and chunk size 32
(5,444 completed Metal commands, 82.37 s from the first submission to the
last wait). The earlier chunk-4 run took 182.43 s on the same system in a
separate measurement. All 2,052 input IDs, four output IDs, and continuation
bytes matched llama.cpp across the QSA pruning boundary. Peak process RSS
was 8.69 GiB, including file-backed pages. System swap was unchanged.
In a separate parity-matched repetition that sampled Metal allocations on
weight view acquisition, peak sampled Metal allocations were 983 MiB.
Use `--metal-graph --prefill-batch 32` to reproduce the new windowed run.
System memory pressure on a physical 32 GiB Mac remains unmeasured.

### Native MTP feasibility

The same backbone contains a single next-token prediction block at
`blk.40` and 30 associated tensors. The draft takes the previous target
block's 8,192-component residual and the current token embedding. It has
its own QSA and routed/shared MoE and reuses the checkpoint's token
embedding and output projection. Its three routed expert matrices are
Q5_K. The 40 base text blocks use IQ4_XS gate/up and Q4_K down experts in
the supported checkpoint. The bundled draft remains outside the Crystal
inference path. The pinned llama.cpp reference can use it independently.

MTP draft discovery and measurement precede speculative state mutation.
The evidence for integration is strict greedy parity and elapsed time per
committed output token against the fast scalar baseline. It includes draft,
verification, and the measured cost of handling rejected candidates.

A resident verification probe scored every position in fixed-width chunks on
24 forced continuation tokens after the 127-position prefix. Greedy IDs
matched width 1 at every position for widths 2, 3, and 4. A/B/B/A compared
full logits and a GPU top-1 reduction. The pooled width-1 median was 40.35 ms.
The fastest pooled median per width was 61.00, 80.45, and 101.29 ms for
widths 2, 3, and 4, respectively. These runs time the graph and output
head through GPU completion. CPU argmax in the full-logit probe follows
the timer.

A separate llama.cpp run measured the native draft on three target-generated
continuations (English, Russian, and Rust). At each of eight starts per
continuation, the draft was caught up to the true target prefix and fed its
own prediction until the first mismatch, up to three proposals. The proposal
median was 2.61 ms, excluding catch-up. This sampled 24 overlapping starts
on three prompts. Counts below refer to a contiguous accepted prefix.

| Continuation | At least one | At least two | At least three |
| --- | ---: | ---: | ---: |
| English | 4/8 | 2/8 | 0/8 |
| Russian | 4/8 | 0/8 | 0/8 |
| Rust | 7/8 | 2/8 | 0/8 |

For a target verification width of K with K−1 draft proposals, the sample
implies 1.625, 1.792, and 1.792 committed tokens per verification for K of
2, 3, and 4, including the token supplied by the target. Combining the two
benchmarks gives estimates of 39.14, 47.82, and 60.91 ms per committed token,
before any draft catch-up, state restoration, or integration overhead. At
the observed acceptance, a 15% TG gain requires a width-2 verification time
of at most 54.4 ms even with zero additional overhead. These estimates
leave native MTP outside the generation path. A live greedy run with state
restoration would be needed to establish end-to-end MTP speed.
