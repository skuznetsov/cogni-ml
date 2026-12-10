# Qwen4-35B-A3B text prototype

The native Crystal and Metal CLI runs the 40 base text blocks on Apple Silicon.
It accepts one raw prompt and emits a greedy continuation. The default context
is 128 positions. Set `--context` to include both prompt positions and
generated tokens fed back to produce the next token. The greedy Metal graph
supports up to 262,144 positions and requires `--kv-f16` above 32,768.
The other paths remain limited to 2,056 positions. Use `--prompt-file` for
prompts that exceed the command-line argument limit. The supported checkpoint is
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
`--resident-weights` uses one no-copy Metal buffer for the backbone. Add
`--metal-graph --resident-weights --prefill-batch 32 --mtp` to the example
to use native greedy speculative decoding with one proposal per round.
The windowed prefill configuration is `--metal-graph --prefill-batch 32`.
For faster resident prefill, add
`--metal-graph --resident-weights --prefill-batch 512 --fast-prefill`
to use matrix QSA and batched PLE projections on chunks of at least
32 tokens, plus mixed-half routed MoE from 129 tokens. Use
`--prefill-batch 1024` for larger resident chunks. Mixed-half prefill can
change continuation IDs. Both fast prefill widths support native greedy MTP.

Add `--kv-f16` to store the target QSA keys and values in FP16 in either
Metal graph mode. Pool scores and raw and pooled index keys use FP32.
The separate MTP draft uses its existing FP32 cache. The target's matrix
prefill kernel reads the FP16 cache directly and skips the packing pass.
FP32 is the default. FP16 rounding can change continuation IDs.

## Memory and scope

Metal runs matrix-vector projections and the routed and shared experts. Crystal
keeps the attention cache, recurrent state, hyper-connections, PLE history, and
token selection. Quantized backbone matrices share one read-only file mapping
per session. By default Metal wraps only the active layer's file ranges, with a
640 MiB layer limit on the total window sizes. The resident option wraps the
whole 19.1 GiB backbone and requires it to fit the device's maximum buffer size
and half of its recommended working set after current allocations. PLE copies
only the selected compressed rows from a read-only mapping of its separate
shard. One token uses 16 rows, or 1,152 compressed bytes. macOS can retain
the accessed file pages between requests.

This CLI is a single-session text prototype. Multimodal input,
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
staging in windowed mode by default. Add `--staging-pread` to read selected
experts into the same Metal arena and to read PLE rows with positioned I/O.
For this checkpoint, one arena holds approximately 13 MiB. Process RSS in mmap
mode includes the expert and PLE file pages accessed by the process.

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
defaults to 1. GDN recurrence, QSA masking and selections, and PLE
history follow causal order. The output head reads the last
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

### Metal stage profile

The UD-IQ4_XS graph at `9c459244` was measured on the 64 GiB M2 Max.
Metal compute-pass boundary counters timed mHC, GDN, QSA, MoE, PLE and the
output head. The windowed router and the host-side expert pack were
measured separately. The pack interval includes remapping and binding
the compact staging views. The sampled path adds compute encoders
within the existing command buffers and resolves counters after the
existing wait. The control keeps one compute encoder per command.

#### Resident verification

The width-1 and width-2 probes score every position of the same 24 forced
tokens after the 127-position prefix with the same GPU top-1 reduction.
An A/B/B/A run reverses the width order in the second half. The table
uses pooled medians in milliseconds per command, omitting the first
command of each width in each run (46 width-1 and 22 width-2 commands
per mode). Each command covers all 40 layers and the head. Greedy IDs
and the digest of the winning FP32 scores match exactly across runs and
widths. Router work is included in resident MoE.

| Metric | Width 1 | Width 2 | Width-2 increment |
| --- | ---: | ---: | ---: |
| Control wall | 40.32 | 64.33 | 24.01 |
| Control GPU | 36.55 | 58.49 | 21.94 |
| Sampled GPU | 37.88 | 59.87 | 22.00 |
| mHC | 8.16 | 10.38 | 2.21 |
| GDN | 9.35 | 17.10 | 7.75 |
| QSA | 7.15 | 12.50 | 5.35 |
| MoE | 10.83 | 16.52 | 5.69 |
| Output head | 1.21 | 1.89 | 0.68 |
| PLE | 0.26 | 0.51 | 0.25 |

Sampling increased the median wall time by 4.4% and 4.2% for widths 1 and 2.
Median unassigned sampled GPU time was about 0.9 ms at both widths. Stage
medians are computed independently and their rounded values need not sum
exactly to the command median. GDN, MoE and QSA account for about 86% of the
increase in GPU time. The control width-2 wall median was 64.33 ms in this
probe. It would take about 10 ms of savings to reach the prior 54.4 ms MTP
gate on the observed acceptance sample. Recompute the gate against the
contemporaneous scalar baseline after any optimization.

A finer repeat splits the GDN and QSA intervals into input/output
projections and the remaining causal work. It preserves the 24 IDs and
score digest. The incremental GDN cost includes 5.45 ms of causal work
and 2.30 ms of projections. The QSA increase includes 4.29 ms of causal
work and 0.97 ms of projections. These are paired-width medians from
one sampled run, in milliseconds per command.

| Work | Width 1 | Width 2 |
| --- | ---: | ---: |
| GDN projections | 3.88 | 6.19 |
| GDN causal | 5.64 | 11.10 |
| QSA projections | 2.06 | 3.03 |
| QSA causal | 5.27 | 9.56 |

#### Windowed prefill

The 2,052-position reference uses windowed mmap staging and chunks of 32.
Positions below are zero-based chunk starts. Absolute times are in
milliseconds per chunk. GPU stages use hardware counters and the host
expert pack uses a CPU clock. PLE is about 8 ms per full chunk. The head
runs on the four-position tail. The tail crosses the QSA pruning threshold.

| Position / width | Control GPU | Sampled GPU | mHC | GDN | QSA | Router | MoE | Head | Host expert pack |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 / 32 | 564.87 | 567.59 | 61.23 | 215.54 | 95.51 | 5.64 | 181.83 | 0 | 148.09 |
| 512 / 32 | 837.30 | 838.44 | 61.76 | 217.30 | 363.34 | 5.65 | 182.27 | 0 | 68.73 |
| 1,024 / 32 | 1,121.66 | 1,119.91 | 61.71 | 215.11 | 646.97 | 5.78 | 182.44 | 0 | 76.20 |
| 2,016 / 32 | 1,704.23 | 1,713.96 | 61.20 | 214.83 | 1,242.46 | 5.77 | 181.80 | 0 | 90.19 |
| 2,048 / 4 | 251.82 | 315.95 | 12.08 | 32.03 | 177.03 | 2.09 | 25.78 | 1.25 | 51.49 |

All eight measured full chunks used 80 commands and the tail used 81 in
both runs. Sampled and control GPU times were within 1.1% for each paired
full chunk. The sampled tail had a 64.7 ms gap between the stage sum and
the command total, so its phase timings are useful only for attribution.
Prefill wall time was 84.44 s in the control and 84.29 s with sampling.
The sequential runs had different mmap cache warmth, as evident in the
first measured host pack interval. The four full FP32 logit digests
matched bitwise between runs and the greedy output IDs were the same four
as in llama.cpp. System swap usage was unchanged during both runs.

The finer run reproduced the four full FP32 digests and all command counts.
The projection/causal split below gives milliseconds per chunk. Its late
full-chunk GPU times were up to 6.7% higher than in the coarse sample,
which limits the precision of the split. At position 2,016, the coarse
profile assigns 72% of total GPU time to QSA. The separate run attributes
1,281 ms to causal QSA work and about 10 ms to the corresponding
projections. GDN causal work stays near 174 ms per full chunk.

| Position / width | GDN projections | GDN causal | QSA projections | QSA causal |
| --- | ---: | ---: | ---: | ---: |
| 32 / 32 | 42.46 | 173.47 | 9.77 | 86.07 |
| 512 / 32 | 42.37 | 173.07 | 9.89 | 352.17 |
| 1,024 / 32 | 42.85 | 174.86 | 10.06 | 648.48 |
| 2,016 / 32 | 43.26 | 174.28 | 10.19 | 1,280.69 |
| 2,048 / 4 | 10.27 | 22.07 | 4.21 | 171.79 |

These profiles prioritize a causal tiled attention kernel for long
prefill. The existing context kernel reduces each query/key dot across
a 512-thread group and repeats the reduction for every selected key.
For the first test, use a shared K/V tile on dense-prefix rows and retain
the sparse row path at the pruning boundary. Compare matched windowed
prefill runs and check end-to-end continuation parity through that
boundary. For width-2 verification, test a fused two-row GDN core that
preserves both intermediate states, then measure width-2 causal QSA
and MoE savings against the updated scalar baseline.

### Register-resident GDN

For 128-column state and a four-tap convolution, a Metal SIMD group now
holds one FP32 state row in registers for the duration of a chunk. Lanes
load adjacent columns, the group reduces the two dot products, and each
row is written back once after the causal scan. Time steps within a row
still run in order. The convolution carries its three history samples
across the chunk, and Q/K normalization and RMS/sigmoid gating each
dispatch across all positions. The Q/K head mapping remains tiled.
The chunk path supports widths 1–64, with four causal dispatches per
layer regardless of width. The previous kernels cover other shapes and
wider calls. At width 32, the block uses about 0.97 MiB more transient
QKV workspace, shared across layers. Persistent state has the same size.

On the 64 GiB M2 Max with UD-IQ4_XS, an A/B/B/A resident run compared
the graph at `505f351b` with the new GDN path after the same 127-token
prefix. It forced the same 24 positions at both widths, reversed the
width order for the second half, and omitted the first command of each
width in each run. Each command includes all layers and the output
head.

| Scored positions per command | Previous wall | Register GDN wall | Previous GPU | Register GDN GPU |
| --- | ---: | ---: | ---: | ---: |
| 1 | 41.19 ms | 34.84 ms | 37.48 ms | 31.32 ms |
| 2 | 66.29 ms | 55.55 ms | 59.38 ms | 48.66 ms |

The 24 greedy IDs matched across variants and widths. SIMD summation
changes FP32 rounding and the winning-score digest. With the new kernel,
the score digest matched across the two widths.

The recurrent Metal spec checks widths 1, 2, 32, then 1 on a synthetic
block with the checkpoint's head geometry. The outputs and both parts
of persistent state matched one-token GPU calls exactly. Against the
CPU reference, maximum absolute differences were 5.25e-6 for output
and 1.49e-8 for state. Guards around a nonzero-offset workspace view
were unchanged. The spec also passed with Metal GPU validation enabled.
The windowed CLI with `--prefill-batch 64` matched all 127 input IDs and
both generated IDs of the short English reference.

A separate A/B/B/A windowed prefill profile used mmap staging and
32-position chunks. At positions 32 and 64, GDN (including projections)
went from 217–218 ms to about 46 ms per chunk. The summed command-buffer
GPU time fell from 574–590 ms to 399–417 ms per chunk. A separate pair
of unprofiled runs across the 2,052-position QSA reference measured
82.28 s before and 70.96 s after the change. File-cache warmth can
affect these single wall-time samples. Both runs preserved the four
reference IDs through the sparse transition. Across all four FP32
logit vectors, the largest absolute difference was 0.00288 and the
smallest top-1 margin was 1.055. Swap usage did not change in either
run. These timings and memory observations are for the 64 GiB host.

Using the earlier draft cost of 2.61 ms and 1.625 committed tokens per
width-2 verification, the new timings imply 35.79 ms per committed
token before catch-up and rollback. The scalar baseline is 34.84 ms.
For a 15% gain at that acceptance, width-2 verification must be at most
46.62 ms even with zero additional overhead. The GDN kernel does not
save intermediate recurrent states for speculative rollback.

### Tiled dense QSA

For 256-wide heads with 8:1 GQA, the graph prepares all dense rows in
one dispatch. Each Flash attention threadgroup shares FP32 K/V tiles
across four query rows and eight query heads. It uses 16 KiB of static
threadgroup memory and computes the dot products and online softmax in
FP32. At widths one to three, a separate kernel splits the key slots
across eight SIMD groups and merges their partial softmax results.
At width 32 the batched Q/gate buffers add about 0.97 MiB of transient
workspace shared across layers. Persistent KV and index cache sizes
are unchanged.

Causality uses cache slots. RoPE continues to use absolute positions,
which can have gaps between calls. A batch can contain both dense
and sparse rows. Every completed pool is written before the existing
selector runs on the first sparse row, at cache length 2,052 for this
checkpoint. Other head shapes use the generic context kernel.

With Metal GPU validation enabled, a direct comparison against a Float64
causal-softmax reference covered every output channel at widths 1, 2, 3,
4, 5, and 32. The largest absolute error was 1.43e-6. A negative control
that admitted one future key in the tiled kernel failed at width 4 on the
first query row. The checked-in Metal spec covers gapped RoPE positions,
a partially filled query tile, and the dense-to-sparse crossing for both
kernels. It passed with Metal validation and failed with that same causal
mask mutation. All 45 Qwen4 specs passed on the production shaders.

On the 64 GiB M2 Max with UD-IQ4_XS, a resident A/B/B/A run compared
`fb85f908` and tiled QSA on the same 24 forced positions after a
127-token prefix. It reversed the width order for the second half and
omitted the first command for each width in each run. Each command
includes all layers and the output head. All 24 greedy IDs matched
between variants and widths.

| Scored positions per command | Previous wall median | Tiled QSA wall median | Previous GPU median | Tiled QSA GPU median |
| --- | ---: | ---: | ---: | ---: |
| 1 | 35.16 ms | 32.96 ms | 31.46 ms | 29.17 ms |
| 2 | 54.02 ms | 47.44 ms | 48.18 ms | 41.58 ms |

A windowed mmap run at width 32 on the 2,052-position reference prompt
measured 33.58 s of prefill, compared with 77.39 s in a separate sampled
control. That wall time can vary with file-cache warmth. At position
2,016, the QSA stage including projections fell from 1,241.82 to
43.89 ms, and the whole chunk fell from 1,545.26 to 347.79 ms of GPU
time. At position 2,048, the final chunk includes three dense rows and
the first sparse row. Its QSA stage fell from 176.27 to 54.85 ms.
Both variants produced the four reference greedy IDs. The 248,320
logits per step were finite, with a maximum absolute difference of
0.635 across the four steps and a minimum top-1 margin of 1.018 for the
tiled path. A separate run stopped before the first sparse row, at length
2,051. It matched the greedy ID with a maximum logit difference of 0.377.
At chunk position 1,920, the sampled staged-expert count already differed
(2,050 versus 2,043, summed across layers). Independently, the release
CLI matched all 2,052 prompt IDs, four generated IDs and continuation
bytes at width 32, as well as the 127-token reference and its two-token
continuation at width 64. Swap usage was unchanged in both sampled
long runs and both CLI runs.

Using the earlier draft cost of 2.61 ms and 1.625 committed tokens per
width-2 verification, the current timings imply 30.80 ms per committed
token before catch-up and rollback, about 7% faster than the 32.96 ms
scalar baseline. At that acceptance, a 15% gain requires width-2
verification of at most 43.97 ms with zero additional overhead.
These timings are for the 64 GiB host.

#### Query reuse in short dense attention

The short shader holds each lane's eight query values in registers across the
key scan. A synthetic M2 Max A/B/B/A test at the checkpoint's 8:1 GQA geometry
compared every output bit at widths 1, 2, and 3 and prefix lengths 1, 7, 128,
512, and 2,048. At a prefix length of 2,048, per-dispatch medians went from
163 to 148 µs at width 1 and from 178 to 162 µs at width 2. All outputs matched.
At length 128 the savings were under 1 µs per dispatch. All 45 Qwen4 specs
passed with Metal API and shader validation enabled. On UD-IQ4_XS, the 24
forced positions after a 127-token prefix also matched the original greedy
IDs and their FP32 top-1 score digests at widths 1 and 2.

### Parallel expert staging

Windowed mmap batches of at least 16 positions copy the gate, up, and
down expert matrices concurrently. The three copies read the same
validated expert list and write disjoint ranges of the existing Metal
arena. Both workers join before the next Metal command can read that
arena. Narrow batches and the positional-read backend keep the serial
copy path.

An A/B/B/A test on the 64 GiB M2 Max used the UD-IQ4_XS checkpoint, a
2,052-position prompt crossing the QSA cutoff, and width 32. The copy
medians use the same seven sampled chunks in each run, at positions
128 through 2,016. GPU timings and file-cache warmth varied between
runs, so the CPU stage is the direct measure of this change.

| Run | CPU staging per sampled chunk | Prefill |
| --- | ---: | ---: |
| Serial A1 | 93.69 ms | 39.88 s |
| Parallel B1 | 62.27 ms | 30.90 s |
| Parallel B2 | 60.40 ms | 31.30 s |
| Serial A2 | 113.73 ms | 38.75 s |

An additional run through the checked-in staging path measured
61.36 ms for the same sampled stage and 30.39 s of prefill. The four
generated IDs and the SHA-256 digests of all FP32 logits at each
generation step matched across all five runs. The release CLI
independently matched the reference prompt IDs, generated IDs and text
at length 2,052 with mmap and at length 127 with positional reads.
All 45 Qwen4 specs passed with Metal validation enabled. Swap usage
was unchanged in the five sampled runs on this host.

### Grouped routed down projection

Windowed mmap batches of 16 positions or more group the staged down projection
by compact expert ID. Each dispatch group processes up to four source routes
and writes to their original route indexes. The gate and up projections still
use direct matvecs. The routing probabilities and combine order stay fixed.
The descriptors fit into the staging control buffer with at most 24 bytes per
route. Resident weights, narrow batches, and positional reads use direct down
projection.

A/B/B/A runs on the same 64 GiB M2 Max and the 2,052-position width-32 reference
prompt measured the grouped-down optimization on top of parallel staging.

| Run | Prefill | Sum of GPU command intervals |
| --- | ---: | ---: |
| Direct A1 | 30.20 s | 21.66 s |
| Grouped B1 | 27.90 s | 19.41 s |
| Grouped B2 | 28.01 s | 19.40 s |
| Direct A2 | 30.75 s | 21.67 s |

The median prefill time fell by 8.3%. All four runs produced identical
greedy IDs and matching SHA-256 digests for the full FP32 logit vector
at each of the four generation steps. Grouping gate and up as well in a
separate replay of actual routes increased their combined GPU time. The
integrated path measured 27.81 s of prefill and reproduced all four full
logit digests of the direct control. The release CLI matched all 2,052
prompt IDs, four generated IDs and decoded bytes against the pinned
reference, with no swap growth on this host. All 45 Qwen4 specs passed
with Metal API and shader validation enabled, including bitwise parity
for groups of one through four routes.

### Width-2 verification follow-up

The resident probe on 24 forced tokens after the 127-position prefix
attributed the width-2 host increase primarily to PLE positional reads.
Sample medians were 2.02 ms at width 1 and 3.76 ms at width 2 for PLE,
0.80 and 0.87 ms for command encoding, and 0.06 and 0.10 ms for a
probe-only logit copy. With warm file pages in the same A/B/B/A sequence,
the positional reads fell to 0.03 and 0.08 ms and the corresponding
combined wall times were 29.96 and 42.09 ms. A CPU-only PLE mmap trial
gave similar warm wall times. Concurrent reads shortened the isolated
PLE stage on this trace without a repeatable full-pass improvement.

The experimental paired Q6_K output head preserved the 24 greedy IDs
and their FP32 top-1 scores. Its sampled width-2 head stage fell from
1.89 to 1.70 ms, within the measured run-to-run variation for the full
verification pass. The checked-in output path is used for the rest of
the tests here.

Across 480 observed width-2 route pairs, 1,779 of 7,680 expert visits
shared an expert with the other row. A paired IQ4_XS/Q4_K matvec kept
bitwise parity in 11 synthetic route fixtures, with additional checks
against dense dequantized references. At the checkpoint's matrix
shapes and all 256 experts, gate, up and down took 266.35 ms for the
candidate and 136.55 ms for the existing kernels over those 480 pairs.
The current kernels remain in the model path.

An experimental width-2 mHC up projection combined the Q6_K matvec,
sigmoid and stream mix. The 24-position real-checkpoint probe preserved
the greedy IDs and FP32 top-1 scores. Two additional CLI snapshots of
248,320 logits each matched bit-for-bit. The sampled mHC stage changed
from 10.31 to 10.08 ms at width 2, with no repeatable full-command
benefit in these tests. The isolated width-1 fusion regressed.

#### K=2 state and draft measurements

A resident target prototype keeps the GDN convolution and recurrent
state after the first row in the live bank and writes the second row
to an alternate bank. Acceptance swaps the bank pointers. Rejection
keeps the first-row bank, rewinds the QSA cursor and restores the
two PLE predecessors. The rejected PLE ring slot is overwritten on
the next append. This requires 62.81 MiB of additional GDN storage
across the 30 recurrent layers of this checkpoint.

The real-checkpoint probe alternated acceptance with deliberate rejection
after a 127-position prefix and separately after a 2,050-position
prefix. The first rejected row of the second run reached the QSA
cutoff at position 2,052 in one-based counting. All 7,449,600
committed FP32 logits matched the scalar run bit-for-bit. A control
that skipped PLE predecessor restoration failed the greedy-ID check.
The short all-accepted A/B/B/A timing showed overlapping width-2 wall
medians of 46.37–46.38 ms with the original state and 46.38–46.77 ms
with two banks under the measured PLE I/O conditions.

The pinned llama.cpp reference used a persistent draft KV cache. After
acceptance, it caught up the accepted token and generated the next
proposal in one two-row command. After rejection it used one row.
The target stream and hidden rows in this probe came from a prior greedy
run. The short panel used six continuations of 16 tokens each. Every draft
ID at a visited position matched an independently recreated context.
The longer panel used six other continuations of 64 tokens each.
Repeated runs agreed on the draft decisions.

| Reference panel | Draft rounds | Accepted proposals | Committed tokens per round |
| --- | ---: | ---: | ---: |
| Six 16-token continuations | 60 | 36 | 1.600 |
| Six 64-token continuations | 206 | 178 | 1.864 |

In the short panel, pooled draft medians after the first proposal
were 2.37 ms for one row and 2.63 ms for two rows, including the CPU
argmax. Combining the observed short-panel schedule and mean draft
cost with the warm forced-target timings gives an estimated 6% gain.
The same calculation with the long panel gives 25%. These estimates
exclude live coupling to the Crystal verifier.

The Crystal replay timed target verification, GPU argmax and state
commit on the longer panel. The draft IDs were recorded by llama.cpp in
advance and the draft costs were added from those measurements. The two
runs reversed width order. Both Crystal paths produced the same IDs on
each matching prefix and the same first differing ID when the llama.cpp
reference diverged. The three code prefixes that reached at least 32
positions comprised 161 tokens and gave an estimated aggregate throughput
gain of 26–29% in the two run orders.

| Continuation | Matching prefix | Estimated throughput gain |
| --- | ---: | ---: |
| Crystal | 64/64 | 24–42% |
| TypeScript | 62/64 | 15–26% |
| Python | 35/64 | 30–35% |
| English dialogue | 7/64 | 14–17% |
| Rust | 2/64 | Insufficient coverage |
| Russian explanation | 0/64 | Insufficient coverage |

The draft and the Crystal target were measured separately on the 64 GiB
M2 Max. This replay supports testing a live resident MTP path on code.
General-purpose throughput and memory usage on a physical 32 GiB Mac
remain unmeasured.


### Native greedy MTP

The resident Metal CLI verifies one native `blk.40` proposal with two
target rows. The draft receives the previous target residual and maintains
its own QSA cache. After acceptance the next draft call catches up the
accepted token and scores the next proposal. Prompt seeding fills the draft
cache without evaluating its experts or vocabulary head. The target writes
GDN state for both candidate outcomes during verification. On rejection it
retains the first-row state, discards the last QSA position, and restores
the PLE token history. The two GDN state buffers remain on Metal.

This is an opt-in greedy mode for the resident UD-IQ4_XS checkpoint. It
uses the same context limit as the base CLI. With generation limited to
one or two outputs, the decoder uses the ordinary greedy path because a
speculative round is unnecessary.

On the 64 GiB M2 Max, an A/B/B/A run used fresh resident sessions, width-32
prefill, and 64 generated tokens per prompt. Both MTP runs matched all 192
greedy IDs from the ordinary decoder. The generation interval measures the
63 tokens after the first output and includes draft, verification, and
state commit. The first-output interval includes initial Metal registration
and draft-cache seeding.

| Prompt | Greedy generation | Greedy MTP generation | Gain | Total greedy → MTP |
| --- | ---: | ---: | ---: | ---: |
| Crystal code | 30.70 tok/s | 39.09 tok/s | 27.3% | 7.13 → 7.03 s |
| English dialogue | 30.63 tok/s | 35.51 tok/s | 16.0% | 7.06 → 7.23 s |
| Russian explanation | 30.18 tok/s | 34.43 tok/s | 14.1% | 7.25 → 7.48 s |

The same run checked single-token generation and early stop after two
emissions, then resumed the ordinary decoder and matched the third output.
Peak Metal allocations were 19.25 GiB including the resident backbone.
Swap usage stayed at its pre-run level.

At the first sparse QSA cutoff, both decoders matched all six output IDs
from a 2,050-token prompt and used 2,055 target positions. In that pair the
first-output interval was 25.90 s for ordinary greedy and 29.52 s with MTP.
Peak Metal allocations with MTP were 19.34 GiB and swap usage stayed flat.
QSA pool replacement, recurrent state after mixed accept/reject sequences,
and the Q5_K routed projection were also covered by the 46 Qwen4 specs
run with Metal API and shader validation.
The release CLI independently matched the five prompt IDs, twelve output
IDs, and 56 output bytes in resident greedy, resident MTP, and windowed
greedy modes. It rejected MTP flags in windowed mode before loading weights.

### Matrix tiles for Q6_K mHC up projections

The UD-IQ4_XS backbone has 80 Q6_K mHC up matrices with 256 inputs
and 8,192 outputs. At batch widths of at least 16, the dense projection
decodes the packed weights into the existing FP32 SIMD-group matrix tile.
Scalar decode and two- through four-row verification keep their established
Q6_K kernels.

On a 64 GiB M2 Max, a resident A/B/B/A with width 32 processed the same
2,052-token prompt in 25.70 s before and 24.48 s after (arm medians).
The first 32 positions were timed separately so that the remaining 2,020
excluded initial weight registration. This interval fell from 21.45 s
to 20.05 s (94.2 to 100.7 tok/s). The four greedy IDs agreed in all four
runs and on one windowed candidate run. The logits differ in FP32 due to
the changed reduction path. Peak resident Metal allocation was 19.27 GiB
in both arms. The Q6_K GEMV parity spec covers widths 16, 33, and 64 with
partial output tiles and a multi-block input.

### Windowed staging worker lifetime

Wide mmap batches reuse two Crystal execution contexts for the gate and up
copies. The caller copies the down weights into a separate arena range, then
collects both worker results before the GPU consumes the packed weights.
Small batches and positional reads still use the inline copy path.

The earlier per-layer native thread creation accumulated Darwin POSIX
semaphore descriptors. A width-32, 2,052-token control reached the runner's
1,000-entry limit and was stopped. With reusable workers, the same prompt
finished in 25.60 s on the 64 GiB M2 Max. All 12 descriptor samples reported
17 open descriptors, including four POSIX semaphores. The four generated
IDs and all four logit digests matched the original Q6_K matrix run.
Peak tracked Metal allocation was 982 MiB and system swap stayed flat.

### Resident width 128

The first wide greedy prefill path accepted up to 128 tokens per chunk,
matching the original PLE gather limit. MTP supports up to 64 tokens
per chunk.

On the 64 GiB M2 Max, resident width 64 and width 128 processed the same
2,052-token sparse-boundary prompt in 21.31 s and 20.15 s respectively
(A/B/B/A arm medians, including the first chunk). With the first chunk
and its initialization excluded, throughput was 118.7 and 128.3 tok/s.
All four generated IDs and their full FP32 logit digests agreed in both
modes. Width 128 added 12.3 MiB of peak tracked Metal allocations. Swap
usage stayed at its pre-run level.

### GPU route grouping for resident MoE down

At widths of at least 16, the resident router's selected IDs stay on the
GPU. The grouping kernel emits one descriptor per one to four routes
for an expert, then writes the grid for an indirect Q4_K dispatch. The
projection decodes a weight once per descriptor and writes back to the
original route rows. The scalar dot-product accumulation order is
preserved. Windowed staging continues to use its compact descriptors.

The full 2,052-token run at width 128 kept all four greedy IDs and
FP32 logit digests exact. In a same-process control on the 64 GiB M2 Max,
the 384-token suffix of a 512-token prompt took 2.93 s with direct down
and 2.45 s with GPU grouping (arm medians, excluding the first 128).
The FP32 logit digest matched in six interleaved runs. In the initial
2,052-token A/B/B/A prototype, the grouped arm processed the 1,924-token
suffix at 150–152 tok/s, compared with 108–129 tok/s on the direct arm.
The full tracked path independently replayed that prompt with the same
IDs and logit digests. The Metal-validated MoE spec covers one- through
four-route groups and compares resident and compact paths bit for bit.

An experimental four-route IQ4_XS gate/up projection preserved the
logits but took 19.15–19.39 s for the same suffix. The grouped Q4_K
down path alone took 13.31–16.19 s in that comparison. An isolated
FP32 MMA Q4_K probe using actual width-32 route IDs and synthetic
weights ranged from neutral to faster than grouped4, with its largest
gain on the most concentrated expert distribution.

An isolated IQ4_XS gate/up MMA prototype reused the existing groups
of up to four routes. On one resident width-128 pair with the real GGUF
and the same 2,052-token prompt, prefill took 21.422 s with direct gate/up
and 21.295 s with MMA. The 1,924-token suffix took 12.86 s and 12.80 s.
All four continuation IDs matched and the FP32 logit digests changed.
This pair leaves the throughput gain unresolved. Larger expert tiles
and fused gate/up remain separate experiments.

### Resident width-128 stage profile

On the 64 GiB M2 Max, the median of the 15 warm full-width chunks in
the 2,052-token sparse-boundary prompt was 830.66 ms wall and 820.15 ms
GPU with one serial compute encoder per chunk. A diagnostic run used
Metal timestamp counters around the real batched graph stages. Its
median command GPU time was 820.40 ms. The ordinary, sampled and
route-capture runs all matched the four reference continuation IDs
and all four FP32 logit digests.

| Stage | Position 128 (ms) | Position 1,024 (ms) | Position 1,920 (ms) |
| --- | ---: | ---: | ---: |
| Routed gate/up and SwiGLU | 342.60 | 343.06 | 342.45 |
| Routed down, including grouping | 177.62 | 177.29 | 178.12 |
| GDN, including projections | 135.47 | 135.40 | 135.31 |
| QSA, including projections | 38.19 | 61.91 | 88.09 |
| mHC | 50.53 | 50.39 | 50.40 |
| PLE | 31.22 | 30.53 | 32.10 |
| Shared experts and combine | 14.28 | 14.35 | 14.20 |
| Router | 6.08 | 6.04 | 6.14 |

Routed gate/up and down accounted for 63% of GPU time at position
1,024. On this repeated-text prompt, width 128 averaged 16.59 routes
per active expert across 640 chunk/layer pairs. Including tail padding,
M16/M32 would fill 62.9%/42.7% of their tile rows. Four actual width-512
chunks with the same kernels filled 84.5%/71.7%. All 655,360 selected
route IDs in those chunks matched the concatenated width-128 captures.

### Resident width 512

Resident greedy decoding accepts an opt-in `--prefill-batch 512`.
The checkpoint gathers PLE in reads covering at most 128 tokens
each and carries both predecessor IDs across read boundaries. The
windowed prefill and native MTP draft still have caps of 128 and 64.

In a same-process width 128/512/512/128 trial on the 64 GiB M2 Max,
the common 1,540-token suffix starting at position 512 took
11.38/10.05/10.31/10.68 s (arm medians 139.6 and 151.3 tok/s).
Full prefill, including the first chunk, took
19.63/20.50/18.55/21.04 s. The wider arm used 74.0 MiB more
tracked Metal allocations (19,822.5 versus 19,748.5 MiB).
All four reference continuation IDs and full FP32 logit digests
matched. The public generate CLI also matched the reference prompt
IDs and continuation bytes at width 512.

### Wide resident expert projection probes

The following isolated probes used the same two-shard UD-IQ4_XS checkpoint
and width-512 resident graph on the 64 GiB M2 Max. The times are medians
over warm full-width chunks within each arm. Routed gate/up, routed down,
route grouping, shared experts, and reduction are included in the MoE
stage. These are directional paired probes.

| Prompt | Routed down arm | Command GPU (ms) | MoE GPU (ms) | Matching greedy IDs | Max logit delta |
| --- | --- | ---: | ---: | ---: | ---: |
| 2,052-token sparse-boundary | Existing grouped4 | 3,136.45 | 2,162.55 | 4/4 | 0 |
| 2,052-token sparse-boundary | Mixed-half MMA M16 | 2,709.42 | 1,717.17 | 4/4 | 2.39132 |
| 2,052-token sparse-boundary | Mixed-half MMA M32 | 2,699.42 | 1,717.03 | 4/4 | 2.39132 |
| 2,052-token sparse-boundary | Existing grouped4, exact-grouping trial | 3,083.50 | 2,097.34 | 4/4 | 0 |
| 2,052-token sparse-boundary | Exact grouped8 | 3,591.76 | 2,605.25 | 4/4 | 0 |
| 1,536-token Crystal code | Existing grouped4 | 3,072.14 | 2,111.57 | 16/16 | 0 |
| 1,536-token Crystal code | FP32-operand MMA M16 | 2,763.21 | 1,801.74 | 16/16 | 0.04551 |

The mixed-half M16 and M32 down arms produced identical output logit
digests to each other. Both differed from the existing FP32 reduction.
The FP32-operand MMA also changes the reduction order. Exact grouped8
matched all four full FP32 digests and added 508 ms of command GPU
time per warm chunk in its paired probe. The production graph retains
the grouped4 down kernel.

A fused mixed-half IQ4_XS gate/up kernel shares each staged activation
across gate and up, accumulates in FP32, then writes only the SwiGLU
result. The combined arm also uses mixed-half Q4_K down. On the
1,536-token Crystal prompt, all five arms matched the sixteen greedy IDs.

| Crystal code arm | Warm chunk wall (ms) | Command GPU (ms) | MoE GPU (ms) | Max logit delta |
| --- | ---: | ---: | ---: | ---: |
| Existing kernels | 3,654.18 | 3,074.93 | 2,113.68 | 0 |
| Fused gate/up M16 | 2,849.64 | 2,254.65 | 1,291.17 | 1.90703 |
| Fused gate/up M32 | 2,786.93 | 2,203.62 | 1,240.99 | 1.90703 |
| Fused gate/up and down M16 | 2,489.20 | 1,897.13 | 934.80 | 1.90998 |
| Fused gate/up and down M32 | 2,482.09 | 1,895.90 | 933.27 | 1.90998 |

With one serial encoder per chunk, the 2,052-token sparse-boundary
prompt took 9.51/5.29/5.29/9.55 s on the 1,540-token suffix in an
existing/M32/M32/existing trial (median 161.7 versus 291.2 tok/s).
Full prefill took 18.35/12.44/12.21/17.47 s in the same order.
Each arm reproduced the four reference greedy IDs. The two M32 arms
were bit-identical to one another and the maximum logit delta versus
the existing graph was 1.06218.

A single layer with real checkpoint weights and captured width-512
routes matched the direct gated result to relative L2 error 0.000414
on synthetic inputs, including single-route tiles. The longer
full-graph check exposed a difference. Scored at every position
against the reference prefix on the Crystal prompt, mixed-half M32
matched 126 of 128 argmax IDs. The first change was ID 309 to 670 at
position 31 of the continuation. Switching both projections to FP32
operands produced the same two argmax changes on the reference prefixes.
It cut warm command GPU time from 3,112 to 2,083 ms in that paired run.
The mixed-half M32 path is available with `--fast-prefill`. It is
opt-in because the change in projection arithmetic can affect decoding.
FP32 operands were a diagnostic arm.

### Wide resident MoE quality

The two argmax changes in the fixed-prefix greedy comparison were both
top-two swaps. The baseline's winner-minus-runner-up logit margins at
positions 31 (309 vs 670) and 32 (413 vs 554) were 0.02485 and 0.02087.
The mixed-half margins for the same pairs were -0.05689 and -0.07155,
and the FP32-operand MMA margins were -0.01204 and -0.01053.

A separate teacher-forced comparison used the first 1,536 tokens of
`src/ml/models/qwen4/metal/decoder.cr` as a prompt and scored the next
128 source tokens. Each arm received the same token IDs at every step.
NLL uses full-vocabulary log-sum-exp in FP64, in nats per token. The
baseline logit captures matched bitwise across repeats of each test.

| Operands | Mean NLL (source targets) | Mean NLL (baseline greedy targets) | Correct source predictions |
| --- | ---: | ---: | ---: |
| Existing projections | 0.377905 | 0.117148 | 110/128 |
| FP32 MMA | 0.377907 | 0.117458 | 110/128 |
| Mixed-half MMA | 0.377954 | 0.126160 | 110/128 |

The mixed-half change was +0.000050 nats per source token
(1.000050× perplexity). The largest absolute change for an individual
source token was 0.321 nats. This covers one source continuation.

The FP64 expert oracle independently decoded the checkpoint's packed
weights for layer 12, expert 18, and multiplied them by 33 synthetic
activation rows. FP32-operand MMA relative L2 error was
8.18e-7 for gate, 7.99e-7 for up, and 4.10e-7 for down. Single-route
tails in both the M16 and M32 layouts had errors of the same order.
The wide MoE spec compares all 512 output rows against repeated
CPU-checked scalar routes and checks write bounds.

With Metal API and shader validation enabled, the public CLI with
`--fast-prefill` reproduced the sparse-boundary fixture's 2,052 prompt
IDs, four continuation IDs, and continuation bytes.

### Matrix QSA for wide resident prefill

The resident fast path uses the existing d256 Flash kernel with eight
query rows per tile and eight query heads per KV head. It packs the dense
prefix's K/V as FP16 in a shared layer workspace, with FP32 accumulation.
The sparse selector and subsequent decode keep using the original FP32
cache. At the current context cap, the temporary K/V requires at most
4.02 MiB in the reusable workspace.

With mixed-half MoE active in all four A/B/B/A arms, matrix QSA reduced
wall time for the 1,536 positions after the first 512-token chunk from
5.168 to 4.843 s (297 to 317 tokens/s) on the 64 GiB M2 Max. The four
continuation IDs matched in every arm at 2,052 prompt positions. Logits
were deterministic within each path and differed across paths. The
observed peak Metal allocation was 19.36 GiB in each arm.

The attention regression under Metal API and shader validation checks
511 dense rows and one sparse row in the same batch. It compares the
dense outputs with a numerical tolerance and the sparse output bitwise.
The real checkpoint also reproduced the four continuation IDs under
shader validation with the first sparse row inside a full-width batch.
The shared Qwen3.5 kernel produced bitwise identical outputs to its
previous source in 40 comparisons covering GQA4 and GQA6.

On the same 128 teacher-forced Crystal source targets used for the MoE
check, with mixed-half MoE active in both arms, mean NLL was 0.377954
with the FP32 QSA path and 0.370951 with matrix QSA. Both argmax changes
were top-two swaps, and the largest individual source NLL change was
0.411 nats. The comparison covers a single source continuation.

### Batched PLE projections for wide resident prefill

On full fast-prefill chunks, PLE projects keys and values in FP32
matrix tiles of up to 32 tokens. The gate, normalization, and dilated
convolution advance the history in token order. Projection scratch is
reused across tiles.

A stage comparison at width 512 measured 123–125 ms with scalar
projections and 37–40 ms with batched projections. A separate FP64
reference with actual BF16 weights and 32 synthetic input rows found
maximum absolute errors of 1.42e-7 for keys and 1.13e-6 for values over
the first 128 output channels. The Metal spec spans a 32+17 row split
and three consecutive causal calls.

With mixed-half MoE and matrix QSA in both arms, mean NLL over the same
128 source targets was 0.370951 with scalar PLE and 0.368093 with
batched PLE. Both arms predicted 112 targets correctly. All four next
token changes were top-two swaps for the fixed prefixes used in the test.
With Metal API and shader validation, the public fast-prefill CLI
matched all 2,052 prompt IDs, four output IDs, and continuation bytes
in the sparse-boundary fixture.

### Dense projection experiments at width 512

The mixed-half dense projection experiment changed the matrix operands
to FP16 with FP32 accumulators. It applied to full 512-token projections
in F32, BF16, Q8_0, and Q6_K. Both arms used mixed-half MoE, matrix QSA,
and batched PLE. On the 64 GiB M2 Max, the A/B/B/A arm means for the
1,536 positions after the first chunk were 4.638 s with FP32 operands
and 4.538 s with FP16 operands (331.2 and 338.5 tokens/s). The four
continuation IDs agreed; logits matched across repeats of each arm
and differed across precision paths. The small change in throughput
and the change in arithmetic favor retaining the FP32 projections.

At width 512, with real checkpoint weights and synthetic input rows,
isolated projection latencies were 2.386 vs 2.227 ms for Q8_0 GDN
`blk.0.ssm_out.weight` and 3.288 vs 2.913 ms for BF16
`blk.1.ple_key.weight`. Normalized RMS output changes were 2.84e-4
and 2.02e-4 respectively. The latter operator test used 512 input rows
directly, whereas the PLE graph projects in tiles of 32.

A separate FP32 experiment widened the output tile from 32 to 64
columns. The four continuation logit vectors matched bitwise in both
A/B/B/A blocks. The three warm chunks took 12.546/11.310/10.799/8.930 s
and 7.132/4.943/4.846/4.654 s respectively. Baseline drift within each
block was larger than the difference between the candidate and the
nearest control. These runs leave the 64-column speedup unestablished;
the active kernel keeps the 32-column tile.

### Vectorized Q5_K matrix loads

Each thread loads eight consecutive Q5_K codes in two groups of four.
The codes fit within one 32-value group and reuse its scale and minimum.
The FP32 matrix tile and accumulation order are unchanged.

A resident A/B/B/A followed by B/A/A/B on the 64 GiB M2 Max used a
1,536-token Crystal source prompt at width 512. Excluding the first
chunk in each request, the median GDN stage fell from 504.65 to
253.45 ms and chunk wall time fell from 1,787.82 to 1,512.76 ms
(286.4 to 338.5 tokens/s). Final prompt logits matched bit for bit
in all eight trials. The Release CLI with fast prefill and MTP
matched all 128 previous fast-prefill greedy output IDs under
Metal API validation. Windowed Release at width 128 matched all
1,536 prompt IDs and the first eight windowed reference output IDs
under the same validation.

### Fast prefill for partial chunks

Matrix QSA and batched PLE start at 32 tokens. The initial routed MoE
matrix threshold was 80 tokens, before vectorizing direct IQ4_XS.
In a warmed comparison on the 64 GiB M2 Max,
enabling MoE MMA at width 32 increased chunk time from 241 to 270 ms
on Crystal source and from 246 to 306 ms on prose with matrix QSA
and batched PLE active in both arms.

The final thresholds gave these resident chunk medians in a separate
A/B/B/A and B/A/A/B run. The first trial per arm warmed the same
decoder and was excluded.

| Input | Tokens | Existing (ms) | Fast prefill (ms) |
| --- | ---: | ---: | ---: |
| Crystal source | 32 | 247.3 | 241.3 |
| Prose | 32 | 252.3 | 255.4 |
| Crystal source | 79 | 495.4 | 527.2 |
| Prose | 79 | 498.0 | 500.5 |
| Crystal source | 80 | 501.9 | 451.5 |
| Prose | 80 | 505.9 | 458.1 |
| Crystal source | 88 | 545.8 | 497.5 |
| Prose | 88 | 552.4 | 483.9 |

The mean source-token NLL changed by less than 0.0001 nats per token
on each of the two 32-target teacher-forced continuations from
56-token prose and 64-token Crystal source prefixes. The QSA spec
exercises both width 32 and width 512 across the dense-to-sparse
boundary and checks that the final sparse row matches bitwise.
The MoE spec checks output error and write bounds at widths 81 and 512.
With Metal API and shader validation, Release greedy and native MTP
matched all continuation IDs on 88-token prose, 600-token Crystal
source with an 88-token final chunk, and the 2,050-token prompt whose
continuation crosses the sparse cutoff.

### Optional FP16 target QSA cache

At context 2,056, FP16 removes 40.2 MiB of persistent K/V across the ten
target QSA layers. The Metal device allocation increase at resident
decoder initialization was 257.2 MiB with FP32 and 217.1 MiB with FP16.

With Metal API and shader validation, at context 2,056 the seven
continuation IDs after the 2,050-token sparse-boundary prompt matched
across FP32 greedy, FP16 greedy and FP16 native MTP. With windowed mmap
and pread staging at width 128, the 2,052-token reference fixture matched
all prompt and continuation IDs and output bytes with FP16. Both runs
used an M2 Max with 64 GiB and had zero additional swapouts. Physical
32 GiB validation remains outstanding.

On the same checkpoint with resident width-512 fast prefill, the
teacher-forced NLL was 0.928083 / 0.928618 nats per token for FP32 /
FP16 over 128 Crystal source targets, and 2.323063 / 2.322993 over
32 prose targets. Both arms predicted 99/128 and 14/32 source targets,
respectively.

The Release timing used the same resident UD-IQ4_XS checkpoint and
width-512 fast prefill on the M2 Max. It alternated warmed FP32 and FP16
in ABBA and BAAB order, with four measurements per precision and fixture.
The table reports medians. TG covers the 63 decode intervals after the
first generated token.

| Prompt | TTFT FP32 / FP16 (s) | TG FP32 / FP16 (tok/s) | Matching output IDs |
| --- | ---: | ---: | ---: |
| Crystal, 1,536 tokens | 6.013 / 6.007 | 29.29 / 29.38 | 64/64 |
| Prose, 88 tokens | 0.623 / 0.627 | 29.71 / 29.61 | 64/64 |

The measured improvement is in memory. Native FP16 storage had no
material effect on TTFT or TG in these runs.

### Vectorized expert projections for decode

IQ4_XS gate/up and Q4_K down use packed loads and four output rows per
SIMD group for one- and two-token calls. They reuse input fragments
across rows. The Q4_K path reads each packed payload word once for
both adjacent sub-blocks. Both decode kernels accumulate in FP32
with a different reduction order from the original one-row kernels.

On an M2 Max with 64 GiB, a Release run used resident UD-IQ4_XS,
width-512 fast prefill, and FP32 K/V. Each mode alternated the original
and vectorized kernels in ABBA and BAAB order using the same checkpoint.
TG is the median of four measurements per arm and excludes the first
output token. Each continuation contained 64 tokens.

| Prompt | Greedy original / vector (tok/s) | MTP original / vector (tok/s) |
| --- | ---: | ---: |
| Crystal, 1,536 tokens | 30.06 / 32.17 | 37.27 / 42.18 |
| Prose, 88 tokens | 31.39 / 34.32 | 35.96 / 40.92 |

All 64 continuation IDs per prompt agreed across both arms and both
decode modes. Teacher-forced NLL changed by less than 0.000001 nats
per token across 128 Crystal source targets and 32 prose targets.
The 50 Qwen4 specs passed with Metal API and GPU shader
validation. Projection tests use four-byte-aligned views, partial
output groups, and out-of-range expert IDs. The MoE test still compares
full and compact routing bitwise at the same token width and checks
the cross-width result within FP32 tolerance.

An isolated Metal timing replayed 480 captured two-token route records
against synthetic tensors with the checkpoint dimensions. In A/B/B/A
order, the mean GPU time for the two IQ4_XS projections dropped from
78.71 to 32.40 ms, and the Q4_K projection from 65.43 to 34.79 ms. The
two IQ4_XS projections reused the same synthetic weight buffer.

The seven continuation IDs at the sparse QSA cutoff matched the original
greedy trace in both resident modes, and stopping MTP after two tokens
then resuming greedy reproduced the next ID. On the 64 GiB machine,
windowed mmap at width 128 matched the 2,052 prompt IDs, all four
continuation IDs, and output bytes against the reference with zero
additional swapouts.

### Vectorized Q8_0 dense projections for narrow batches

Qwen4 uses packed Q8_0 loads and four output rows per SIMD group for
batches of one through 15 tokens. The kernel can reuse packed weights
across four token rows, and reuse input fragments across four output
rows. Both ordinary greedy and two-token MTP verification reach this
path. The matrix path for batches of 16 or more tokens retains its
existing selection rules.

On the 64 GiB M2 Max, a Release build alternated the prior and vectorized
paths in ABBA and BAAB order for each decode mode, starting from the
vectorized expert baseline. Both arms used resident UD-IQ4_XS, width-512
fast prefill, and FP32 K/V. TG is the median of four measurements per arm
and excludes the first token of each 64-token continuation.

| Prompt | Greedy prior / vector (tok/s) | MTP prior / vector (tok/s) |
| --- | ---: | ---: |
| Crystal, 1,536 tokens | 32.00 / 35.38 | 41.18 / 45.85 |
| Prose, 88 tokens | 33.92 / 36.57 | 37.89 / 43.36 |

All 64 continuation IDs per prompt matched across the four combinations.
Teacher-forced NLL changed by less than 0.000001 nats per token on 128
Crystal source targets and 32 prose targets. The CPU projection test
compares against a Float64 dot product, including unaligned packed
blocks, four-byte-offset views, and partial output groups.
All 51 Qwen4 specs passed under Metal API and GPU Validation. Greedy
and MTP also produced the same seven IDs on a 79-token source prompt
and across the sparse QSA cutoff, with a matching next ID after early
stop and greedy resume in both cases.

A separate 88-token prose comparison at prefill width 15 kept the
vectorized decode path in both arms and used the wider vectorized kernel
for chunks of 15 and 13 only in the candidate. After excluding the
initial cold sample, median time to the first token was 1.079 s across
three baseline samples and 0.984 s across four candidate samples. All
two-token continuations agreed.

### Vectorized expert projections during prefill

Direct IQ4_XS gate and up projections use the four-output-row kernel
through width 128, including the compact windows in staged prefill.
Direct Q4_K uses it through width 15. Grouped Q4_K down at width 16
and above and the fused matrix expert path keep their existing dispatch.

Matched Release runs on the 64 GiB M2 Max changed only the expert
dispatch thresholds and used warm medians. On the 2,052-token windowed
fixture (width 128, mmap staging, ABBA), IQ4_XS prefill fell from
14.25 s to 10.61 s, or 144 to 193 tok/s. Short resident prefill with
the regular graph (ABBA and BAAB) fell from 537 to 386 ms on 79
Crystal tokens and from 586 to 408 ms on 88 prose tokens. An isolated
Q4_K comparison on 15 prose tokens fell from 148 to 123 ms with the
same IQ4_XS path in both arms. All four generated IDs agreed in every
run for each fixture.

The Release CLI with both vectorized changes matched all 2,052 prompt
IDs, four continuation IDs, and the continuation bytes with both mmap
and pread staging. Neither run added swapouts on the 64 GiB machine.
The physical 32 GiB memory probe remains open. The 51 Qwen4 specs
passed with Metal API and GPU Validation enabled, including CPU
projection comparisons on both sides of the new dispatch cutoffs.

### Routed MoE crossover after IQ4_XS vectorization

Fast prefill selects routed MoE MMA from 129 tokens. A same-process
Release comparison on the 64 GiB M2 Max switched only the routed MoE
path, leaving matrix QSA and batched PLE enabled in both arms. Each
fixture used two warm samples per arm in ABBA or BAAB order.

| Input chunk | Direct (ms) | MMA (ms) |
| --- | ---: | ---: |
| Prose, 88 tokens | 375 | 482 |
| Crystal, 88 tokens | 373 | 550 |
| Crystal, 128 tokens | 573 | 622 |
| Crystal, 129 tokens | 756 | 639 |
| Crystal, 512 tokens | 2,914 | 1,533 |
| Crystal tail, 88 tokens after 512 | 386 | 629 |
| Crystal tail, 128 tokens after 512 | 527 | 620 |

The direct path lost its IQ4_XS NR4 kernel at width 129, and MMA won at
all tested widths from 129 through 512. All 14 fixtures agreed on the
next-token ID. Switching from MMA to direct changed teacher-forced
mean NLL from 2.37504 to 2.38423 on eight prose targets and from
0.85483 to 0.84853 on 128 Crystal targets. Top-1 counts on those targets
were unchanged. All 51 Qwen4 specs passed with Metal API and GPU
Validation. Under the same validation, greedy and MTP emitted the
same six IDs on both the 88-token prose prompt and the 600-token
Crystal prompt with a partial final chunk. Both early-stop runs ended
after two tokens.

### Register-resident mHC normalization

The 2,048-channel Metal path keeps eight activation values per thread
in registers across the max and squared-sum reductions. It uses two
threadgroup barriers and preserves the generic reduction order. Other
widths and unsupported SIMD layouts use the generic kernel.

On the 64 GiB M2 Max, Release A/B replay used identical forced Crystal
tokens after a 1,408-token prefix. The arms alternated in ABBA and BAAB
order and swapped positions on replay. After eight warmup steps, 56
matched steps per width gave the following wall times.

| Target step | Generic median (ms) | Register median (ms) | Median paired savings (ms) |
| --- | ---: | ---: | ---: |
| Greedy, one token | 27.72 | 27.26 | 0.58 |
| MTP target verify, two tokens | 38.02 | 37.18 | 0.88 |

Verify timing includes target state capture, greedy readback and
committing the two forced positions. The full-model runs matched all
48 continuation IDs per prompt in greedy and MTP, with no reproducible
prefill gain. Teacher-forced logits matched bitwise on 32 prose targets
and 128 Crystal targets. The kernel matched the generic FP32 output
bitwise across 24,576 values, including signed, zero and large finite
inputs at nonzero offsets, and agreed with a Float64 oracle within
2.80e-7 absolute error. The 51 Qwen4 specs passed with Metal API and GPU
Validation.

### Narrow Q5_K projection experiments

The existing narrow Q5_K GEMV interleaves four quant blocks within a
SIMD group and accumulates raw codes before applying their scales.
Three candidate kernels reused loaded weights across token positions
while calculating two or four output rows per SIMD group. The last
candidate also interleaved four quant blocks, as the existing GEMV does.

The table gives median Release MTP generation throughput from two warm
samples per arm in the same 64 GiB M2 Max process. The prompts were
199 Crystal tokens and 88 prose tokens. The candidates produced the
same 32 continuation IDs as their respective control arms.

| Candidate | Crystal control / candidate (tok/s) | Prose control / candidate (tok/s) |
| --- | ---: | ---: |
| Packed, two rows | 45.86 / 43.04 | 50.05 / 46.91 |
| Paired sub-blocks, four rows | 47.22 / 45.87 | 53.12 / 49.47 |
| Interleaved blocks, four rows | 48.02 / 46.64 | 52.88 / 50.91 |

The control is specific to each trial. Both row counts were exercised
in each trial. Neither row count improved end-to-end MTP on these prompts,
so the existing Q5_K dispatch remains in use.

The first two candidates passed a GPU comparison against a Float64 oracle
with Metal API and GPU Validation at widths 1, 2, 3, 4, 5 and 15. Maximum
absolute error was 2.90e-5. The interleaved candidate passed the same
fixture with validation disabled, and produced a NaN at width 2 on the
same three-block input with GPU Validation enabled.

### 64-channel routed Q4_K down projection

Resident fast prefill uses a 64-output, 32-route tile for the Q4_K down
projection on pipelines that support a 256-thread group with SIMD width
32. It reuses one half-precision activation fragment across four
output fragments, decodes Q4_K in four-byte vectors and keeps FP32
matrix accumulators in registers across input tiles. Static threadgroup
memory is 14 KiB. The 8-output pipeline remains available for smaller
supported threadgroups. The change uses the existing 32-route descriptors.

A same-process Release comparison on the 64 GiB M2 Max with
UD-IQ4_XS switched only the down projection. Each arm had two warm
samples in A/B/B/A or B/A/A/B order on the same Crystal code prompt.
Host prefill time includes PLE reads and excludes model loading, the
warm-up, and the four continuation IDs generated after each sample.

| Prompt tokens | 8-output median (ms) | 64-output median (ms) | 8 / 64 output (tok/s) |
| ---: | ---: | ---: | ---: |
| 512 | 1,476.7 | 1,244.5 | 346.7 / 411.4 |
| 641 (512 + 129) | 2,112.5 | 1,866.1 | 303.4 / 343.5 |
| 1,536 | 4,973.8 | 3,847.8 | 308.8 / 399.2 |

All four logit digests and continuation IDs matched within each prompt.
On captured width-512 routes from two layers, an isolated comparison
with synthetic Q4_K weights also matched every output under Metal API
and GPU Validation, including a 2,051-channel ragged output. All 51
Qwen4 specs passed with both validation layers enabled.
With the same validation settings, fast-prefill greedy and MTP matched
all six generated IDs after the 641-token prompt and all seven IDs
after the 2,050-token prompt that crosses the QSA sparse boundary.
The latter IDs also matched the previous fast-prefill build.

The crossover recheck used the 64-output MMA kernel. Direct and MMA
differed by about 1–2% at width 128 on the Crystal prompt and its tail after
512 positions. Direct remained faster at width 88 on both Crystal
positions. The prose width-88 samples overlapped. MMA remained faster
at width 129 (544.8 vs 786.5 ms on Crystal), so the dispatch threshold
remains 129. The next-token ID agreed in all seven recheck cases.

A separate A/B/B/A timestamp profile measured a warmed 512-token chunk
at position 1,536. It timed each stage in its own encoder in a single
command buffer, with the same prefix and bitwise-identical sampled
logits in all four runs. Median down time fell from 294.5 to 126.8 ms
and total GPU time fell from 1,256.7 to 1,088.9 ms. Fused IQ4_XS gate/up
was the largest remaining stage at 365.6 ms, followed by GDN at
255.9 ms and QSA at 134.7 ms.

### 64-channel routed IQ4_XS gate/up projection

The resident fast-prefill graph uses a 64-output by 32-route fused tile
where the pipeline supports SIMD32 and 256 threads. Each staging thread
reads a 32-bit IQ4_XS quant word per projection and expands its eight
weights with one scale calculation. Half MMA operands and FP32
accumulation match the 16-channel kernel. The two FP32 result planes
reuse the operand staging memory after the final K-slice barrier. A
static assertion caps threadgroup storage at 16 KiB. The 16-channel
kernel remains the capability fallback. The MoE dispatch threshold
and the decode and windowed paths are unchanged.

A same-process A/B/B/A timestamp profile used a warmed 512-token chunk
at position 1,536 after a Crystal-code prefix on the 64 GiB M2 Max
(UD-IQ4_XS). The sole toggle was the gate/up layout. All four runs
matched the sampled FP32 logit digest. Medians across each pair:

| Layout | Gate/up GPU | Command buffer GPU | Chunk wall | Chunk throughput |
| --- | ---: | ---: | ---: | ---: |
| 16-channel | 358.32 ms | 1,072.54 ms | 1,095.31 ms | 467.5 tok/s |
| 64-channel | 184.70 ms | 898.42 ms | 918.33 ms | 557.5 tok/s |

GDN including projections was the largest remaining stage at 251.24 ms.
In separate full-graph probes at 512 tokens, the 16-channel vector
unpack and the 32-channel tile improved throughput from 412 to 465
and from 411 to 487 tok/s in their respective paired comparisons.
These probes shared the same continuation IDs and bitwise logits.

Full prefill replay warmed both arms on the 1,536-token Crystal fixture
before sampling. Each tested length matched bitwise logits and all four
continuation IDs. The 512- and 641-token samples showed separated timing
ranges. The two 1,536-token ranges overlapped.

| Crystal prompt | 16-channel median | 64-channel median |
| --- | ---: | ---: |
| 512 tokens | 409.9 tok/s | 500.5 tok/s |
| 641 tokens | 359.4 tok/s | 439.5 tok/s |
| 1,536 tokens | 376.2 tok/s | 415.8 tok/s |

All 51 Qwen4 specs passed with Metal API and GPU Validation enabled.
The isolated gate/up comparison also matched every FP32 element at 512
and 515 output channels, using synthetic IQ4_XS weights and two captured
route distributions. With the same validation settings, the
integrated fast-prefill graph
reproduced the previous build's six continuation IDs after 641 tokens
and seven IDs across the sparse QSA boundary after 2,050 tokens, in
both greedy and native MTP.

### Paired target decode stage profile

A Release probe built against `1026118a` measured resident target decode
on the 64 GiB M2 Max with UD-IQ4_XS and FP32 KV. The later W64 gate/up
tile applies only to wide prefill. W1 used the same Q6_K GPU top-1 head
as W2. Each sample replayed its prefix. W2 generated a real native MTP
candidate before timing target verification. Each instrumented target
step used one command buffer and one timestamped encoder per measured
pass.

There were eight adjacent W1/W2 pairs at position 127 and four at
position 1,536 on the Crystal code fixture, with both ABBA and BAAB
orders. The columns show arm medians and medians of the adjacent-pair
differences, in milliseconds.

| Time | W1 at 127 | W2 at 127 | Paired delta | W1 at 1,536 | W2 at 1,536 | Paired delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Target wall | 30.14 | 37.81 | 7.89 | 33.55 | 42.50 | 7.97 |
| Command buffer GPU | 26.56 | 34.52 | 8.27 | 27.85 | 36.23 | 8.86 |
| MoE total | 8.67 | 11.16 | 2.60 | 8.85 | 11.24 | 2.54 |
| Routed gate, up, SwiGLU and down | 4.04 | 6.36 | 2.34 | 4.14 | 6.41 | 2.33 |
| mHC | 6.08 | 8.44 | 2.47 | 6.15 | 8.43 | 2.41 |
| GDN including projections | 4.04 | 5.86 | 1.84 | 4.08 | 5.82 | 1.79 |
| QSA including projections | 3.78 | 4.37 | 0.63 | 5.08 | 6.36 | 1.30 |
| Q6_K top-1 head | 1.28 | 1.99 | 0.72 | 1.28 | 1.99 | 0.70 |

The routed Q4_K down projection alone added 1.32 and 1.33 ms in the
two contexts. The mHC aggregate needs a projection-level breakdown
before it can identify a kernel to change. The scored draft step took
2.42 and 2.59 ms outside the target timer. These instrumented samples
describe target verification cost. End-to-end MTP speed depends on
acceptance and the full generation loop.

All samples replayed the same candidate and target IDs within each
fixture. W1 and W2 agreed on the first target output at both positions.
The ordinary full-logits W1 path plus CPU argmax reproduced that ID
in a separate calibration at each position.

### Separate mHC decode stage timings

A Release counter probe at `99cda1a4` split the attention and FFN mHC
passes on the 64 GiB M2 Max with resident UD-IQ4_XS. Both widths use the
GPU top-1 head at position 127. Each arm has four samples from ABBA
and BAAB blocks, with a real MTP proposal for W2. Each named mHC stage
is visited 80 times in one target command buffer. The mHC inside the
final head stays in the head timing.

| Building block | W1 GPU (ms) | W2 GPU (ms) | Median paired W2 − W1 (ms) |
| --- | ---: | ---: | ---: |
| Normalize | 0.74 | 0.77 | 0.03 |
| Down/inject projection | 3.48 | 3.99 | 0.50 |
| Prepare down output | 0.37 | 0.41 | 0.04 |
| Up projection | 1.13 | 3.04 | 1.91 |
| Mix streams | 0.37 | 0.43 | 0.06 |
| Combine sublayer output | 0.36 | 0.40 | 0.04 |

The down/inject projection was the largest mHC stage at both widths.
The up projection accounted for 1.91 ms of the 2.56 ms paired increase
inside split mHC. The grouped counter control measured 6.05 ms for W1,
8.28 ms for W2, and a 2.36 ms median paired increase. The split and
grouped probes reproduced the same W1 output ID (13) and W2 outputs
(13, 561). The additional encoders perturb absolute timings, so use
unprofiled Release replay to evaluate a replacement kernel.

### Two-token Q6_K projection for MTP verification

The Metal dense projection now uses a fixed two-token kernel when the
input is one Q6_K block per output channel. The mHC up projections use
this shape during target verification. The kernel decodes each weight
once and accumulates into two token rows. It preserves the former even
SIMD lanes and reduction order while removing the multi-block loop and
the four-slot token masks. The single-token GEMV and other batch
widths keep their existing dispatch.

An uninstrumented Release replay used 56 matched two-token positions
after a 1,408-token Crystal prefix on the same M2 Max. The arms switched
in ABBA and BAAB order, then replayed the same positions with the arms
reversed. The W1 negative controls had paired deltas of −0.04 ms and
+0.16 ms in the corresponding runs.

| W2 candidate | Control median (ms) | Candidate median (ms) | Median paired savings (ms) |
| --- | ---: | ---: | ---: |
| Existing GEMV with separate token rows | 38.28 | 37.53 | 0.93 |
| Fixed two-token projection | 37.45 | 36.28 | 1.72 |

The two comparisons have separate controls. All verified top IDs
matched, and the fixed two-token kernel was faster in each of the seven
paired block medians. A second 56-position replay using the production
dispatch reproduced the result (38.15 to 36.44 ms, 1.75 ms median paired
savings). Across 63 Crystal and 15 prose verify steps,
the complete output logit vectors for the second position matched
bitwise. In the native MTP Release panel (four samples per arm),
generation rose from 45.95 to 47.21 tok/s on 1,536 Crystal prompt
tokens and from 44.58 to 47.20 tok/s on 88 prose prompt tokens.
Crystal improved in all four adjacent pairs. Prose improved in three
of four, with a wider spread. All 48 continuation IDs matched on both
prompts in every run. These generation samples are timed after the
first output, with resident weights and fast prefill. All 51 Qwen4
spec examples passed with Metal API and GPU Validation, including a
35-output projection that exercises a partial output group.

### Partitioned Q8_0 mHC down/inject for decode

The narrow Q8_0 projection for 8,192 inputs and 260 outputs divides
each four-row dot product across four SIMD groups for one or two token
rows. The groups read disjoint 64-block ranges and merge their sums
after one threadgroup barrier. The launch grows from 17 to 65
threadgroups and each lane's block loop drops from 64 to 16
iterations. Other shapes and wider prefill use their existing dispatch.

A resident Release replay after a 1,408-token Crystal prefix compared
the stock dispatch with the former kernel on the same 64 GiB M2 Max.
It used 56 matched positions per width, after discarding eight warm-up
positions, and reversed the arms on a second replay.

| Target step | Former median (ms) | Partitioned median (ms) | Median paired savings (ms) |
| --- | ---: | ---: | ---: |
| Greedy, one token | 28.89 | 26.53 | 2.25 |
| Verify, two tokens | 35.77 | 33.14 | 2.53 |

Every one of the seven paired block medians improved at both widths.
Increasing threadgroup count alone with identical arithmetic made
verify-2 slower by 0.96 ms, and a two-row, two-SIMD tile recovered 1.14 ms.
Those controls used the same replay protocol with their own baselines.

Partitioning changes FP32 accumulation order. Full-reference argmax
agreed for all 236 scored positions across one- and two-token runs on
Crystal code and prose. The largest absolute full-logit difference
was 7.63e-5, and the highest fixture-level RMS error was 1.77e-6.
The maximum absolute change in mean teacher-forced NLL was
3.3e-7 nat/token. The fixed-shape Float64 oracle covers both optimized
widths and the three-token fallback with offset buffers and canaries.
All 51 Qwen4 specifications passed under Metal API and GPU Validation.

| Resident generation panel | Former (tok/s) | Partitioned (tok/s) |
| --- | ---: | ---: |
| Crystal code, greedy | 36.76 | 39.26 |
| Crystal code, MTP | 48.36 | 52.00 |
| Prose, greedy | 38.77 | 40.87 |
| Prose, MTP | 48.70 | 50.39 |

The panel used 1,536 Crystal prompt tokens and 88 prose prompt tokens
with the same mixed-half prefill. Four runs per arm for each prompt
and decode mode measured the 47 tokens after the first output. All 48
outputs matched in every run. One of four adjacent MTP prose pairs
favored the former kernel. The panel ran before selecting the final
dispatch, with the same partition arithmetic. With the stock dispatch
and both Metal validation layers enabled, resident greedy and MTP also
matched the prior seven-token digest after the 2,050-token prompt,
through target position 2,055.

### Batched PLE gate and convolution

Fast resident prefill processes up to 32 PLE positions per projection tile.
The gate and RMS normalization run across the tile. Convolution reads older
positions from the persistent ring and current positions from the normalized
tile. After convolution, the newest ring-sized suffix is committed with one
write per slot. The key-projection workspace holds the normalized tile after
the gate consumes it. A 32-position tile uses 992 KiB more PLE scratch than
the previous path for the 8,192-channel checkpoint. A single position keeps
the direct ring update, including decode and MTP verification.

The production Release dispatch was compared with the previous PLE encoder
on the same resident 1,536-token Crystal prompt. Each of eight ordered runs
used three 512-token chunks. Excluding the first pair with cold model mapping,
the PLE stage median decreased from 38.70 to 7.52 ms. The full instrumented
GPU command median decreased from 997.96 to 968.73 ms, with all nine warm
matched chunks faster. The complete uninstrumented prefill timing varied
more than the GPU-stage saving, so these measurements do not establish a
whole-prompt throughput gain.

Full FP32 logit digests matched across the 24 profiled chunks. In the
uninstrumented panel, the prefill and next two decode rows also matched
bitwise on 512- and 1,536-token Crystal prompts and an 88-token prose
prompt in all eight runs per prompt length. The PLE CPU oracle exercises a
ring wrap within a tile, a three-position call after an earlier batch,
and a 33-position call that ends in the scalar path. All 51 Qwen4
specifications passed with Metal API and GPU Validation.

### Read ahead the next PLE chunk during fast prefill

Resident fast prefill overlaps the positional reads for the next compressed
PLE chunk with target execution and, when enabled, draft seeding for the
current chunk. The first chunk reads synchronously. One worker alternates two
packed buffers and submits only one read at a time. A 512-token session uses
576 KiB of additional host storage. The n-gram predecessors travel with the
read request and are committed in prompt order. The worker is joined on exit,
including when either read or GPU execution raises.

On the 64 GiB M2 Max, a Release panel used an identical 1,536-token Crystal
prompt in four sessions per arm, alternating ABBA and BAAB. Median complete
prefill fell from 9.59 s to 7.99 s (160 to 192 tokens/s). This includes first
use of the resident backbone in each session. Three of the four adjacent
pairs favored read-ahead. Full FP32 digests matched for both the final
prefill row and the next decode row across all eight sessions. In a separate
instrumented probe with the same prompt, median PLE wait on the main thread
fell from 1.67 s to 0.55 s. The benefit depends on storage and page-cache state.

With Metal API and GPU Validation, an incremental prefill at nonzero
position spanning a 512+88 split matched all four FP32 digests. Draft seeding
matched twelve MTP output IDs. An injected read failure propagated to the
caller and the failed session refused another token. The 2,050-token sparse
fixture matched all seven continuation IDs in greedy and MTP.

### Paired F32 expert routers for narrow decode

For one or two token rows with resident expert weights, one dispatch
projects both the routed scores and the scalar shared-expert gate. The
shared gate occupies the final SIMD group. Each row retains the existing
FP32 dot product order. Compact staging and wider batches keep the
previous dispatch.

| Resident target step | Separate median (ms) | Paired median (ms) | Median paired savings (ms) |
| --- | ---: | ---: | ---: |
| Greedy, one token | 26.49 | 25.22 | 1.16 |
| Verify, two tokens | 32.85 | 31.74 | 1.07 |

The M2 Max Release replay compared 56 matched post-warm-up positions
per width after a 1,408-token Crystal prefix. Both arm orders and all
seven block medians per width favored the paired kernel. Across the
same two widths, all 236 full teacher-forced FP32 logit rows matched
bitwise on Crystal code and prose. All 51 Qwen4 specifications passed
with Metal API and GPU Validation.

In a separate resident fast-prefill panel, greedy generation rose from
38.21 to 39.81 tok/s on 1,536 Crystal tokens and from 39.18 to 41.19 tok/s
on 88 prose tokens. Every adjacent greedy pair improved. The MTP medians
were 51.14 versus 51.37 tok/s on code and 50.99 versus 49.40 tok/s on
prose, with mixed adjacent pairs. The forced verify-2 savings did not
translate into a consistent whole-generation MTP gain in this panel.
Every run produced the same 48 output IDs for its prompt. The rates time
the 47 tokens after the first output, with four runs per arm. Greedy and
MTP also matched the existing seven-token digest at the sparse QSA
boundary with Metal API and GPU Validation.

### Exclude selected experts in the local top-k candidate list

The router now removes the winning expert from its lane's candidate list
in each top-k round. This replaces the per-candidate scan of every earlier
winner. Invalid lanes and removed candidates use negative infinity. Valid
softmax probabilities include zero, so underflowed scores still participate
in the existing lowest-ID tie break.

In a paired resident Release replay on the M2 Max, the one-token median
fell from 25.33 to 24.69 ms, with 0.51 ms median paired savings and all
seven paired blocks faster. The two-token median fell from 31.91 to
31.45 ms, with 0.49 ms median paired savings. One of the two replay
orders favored the previous kernel at width two. Across nine matched warm
512-token chunks, the router stage fell from 7.26 to 6.49 ms and whole
GPU time stayed within 0.5 ms by paired median.

The new spec checks ties and zero probabilities on a partial expert group
with the first selected expert in its last round. All 52 Qwen4 specs passed
under Metal API and GPU Validation. All 236 teacher-forced decode logit rows
and 24 profiled prefill logit rows matched bitwise.

### Skip empty MoE matrix fragments and stage Q4_K nibble pairs

The resident W64 MoE kernels omit matrix operations and result stores for
8-route fragments with no live routes. All threads still stage operands and
reach the same threadgroup barriers. The Q4_K down projection stages K64
at a time so one vector load supplies both 32-value halves. It preserves
the original K order in the accumulation and reuses the staging allocation
for output after the last operand barrier. Static threadgroup storage is
12 KiB for down and 16 KiB for gate/up.

On the 64 GiB M2 Max, a profiled Release replay of the third 512-token
chunk of a 1,536-token Crystal prompt gave the following medians (two
runs per arm). The full FP32 logit digest was identical in every arm.

| W64 routed MoE | GPU (ms) | Gate/up (ms) | Down (ms) |
| --- | ---: | ---: | ---: |
| Previous W64 | 991.45 | 255.41 | 176.75 |
| Skip empty fragments | 913.15 | 211.53 | 150.33 |
| Skip and stage K64 | 895.45 | 211.68 | 134.83 |

In a separate paired trial, unpacking both Q4_K nibbles from one vector
load reduced the down stage from 135.37 to 133.24 ms. The replay sampled
different thermal and cache conditions from the first panel, so compare
only the arms within each trial.

The two route-map checks used real W512 routing from layers 12 and 31,
515 output channels, deterministic Q4_K test weights, and both Metal
API and GPU Validation. Singleton and partial route tiles matched the
previous kernel bitwise and left the output guards intact. All 52 Qwen4
specifications passed under both validation layers.

An uninstrumented same-process Release A/B used the same 1,536-token
prompt with `--fast-prefill --mtp`. The harness observed 120 gate and 120
down dispatches per run for the selected arm. After one warm-up per arm,
median time to the first token fell from 3.486 s to 3.024 s (441 to 508
prompt tokens/s, including draft seeding). Three of four adjacent pairs
improved. All runs generated the same 64 IDs, and generation after the
first ID stayed at 54.6–54.7 tok/s by arm median. The 2,050-token sparse
boundary fixture matched the previous seven output IDs with and
without MTP under both validation layers.

### Vector activation staging in wide MoE prefill

The W64 IQ4_XS gate/up and Q4_K down kernels resolve route IDs before the
K loop and pack four activations per lane load. They stage rows through
the final active eight-route fragment, zero-fill the last fragment's
padding, and leave fully skipped fragments uninitialized. Q4_K down
also limits the epilogue loop to live routes. The weight layout, operand
precision, and MMA order are unchanged.

On the same late W512 Crystal-code chunk, three timestamped runs per
arm had bitwise-identical logits. Median GPU time fell from 934.32 to
865.99 ms, including 221.78 to 178.63 ms for gate/up and 137.57 to
111.82 ms for down.

A separate Release A/B used the complete 1,536-token prompt with
`--fast-prefill --mtp`, one warm-up per arm, and four adjacent pairs.
GPU time through the first output went from 2.783 to 2.564 s by arm
median and improved in all four pairs. Median time to first output,
including draft seeding, fell from 3.112 to 2.985 s (494 to 515 prompt
tokens/s), with three of four adjacent pairs improving. All runs
generated the same 64 IDs. Two captured route maps with 515 output
channels matched the previous Q4_K kernel bitwise and preserved both
output guards under Metal API and GPU Validation.

### Blocked dense Q5_K matrix projection

A 128-thread group computes 64 output channels for 32 tokens, loading
contiguous 8×8 fragments from a 12 KiB FP32 operand tile. It decodes 16
adjacent Q5_K weights per lane into registers before the staging barrier
and writes complete result tiles directly to the output. The dispatcher
uses this kernel for 512 tokens and an output width divisible by 64;
other shapes use the existing kernels.

Release operator trials used the real Q5_K `blk.0.attn_qkv_gate.weight`
matrix (2,048 inputs, 12,288 outputs) at width 512 on the 64 GiB M2 Max.
Each arm had 12 interleaved samples. The FP32 blocked layout reduced
median GPU time from 5.131 to 3.682 ms with identical output. In a
separate trial the same layout with half operands reached 3.337 ms
against 5.065 ms for its W32 FP32 control. Its relative RMS error was
0.000283 against the control, and the 1,536-token Crystal fixture
changed its greedy continuation under MTP. The branch uses FP32.

In a same-process A/B of the full 1,536-token Crystal prompt with
`--fast-prefill --mtp`, each optimized run used 90 blocked projections.
After one warm-up per arm, command-buffer GPU time through the first
output fell from 2.598 to 2.401 s by arm median and improved in all four
adjacent pairs. Wall time through first output was mixed (two pairs each
way), so the panel does not establish an end-to-end speedup. All runs
generated the same 64 IDs. The ordinary greedy path produced the same
FP32 prefill logit digest in both arms.

The 52 Qwen4 specs passed in Release with Metal API and GPU Validation.
In a validation run on the 2,050-token fixture, greedy and native MTP
matched all seven reference continuation IDs across the QSA cutoff.

A second same-process panel reversed warm-up order and measured the
three PLE gathers separately. All six paired GPU comparisons favored
the blocked kernel, with arm medians of 2.514 and 2.378 s. Wall medians
were 2.662 and 2.754 s, with three pairs faster and three slower. The
synchronous gather for the first 512 rows varied from 27 to 557 ms.
Subtracting measured GPU time and this first gather from elapsed time
left 71–98 ms across the 12 measured runs. The two later gathers use
the existing read-ahead worker. The panel indicates that the first
gather dominates run-to-run wall variation in this workload.

The same FP32 layout also produced identical outputs in exploratory
operator trials at width 512 for Q8_0 `blk.0.ssm_out.weight`, Q6_K
`blk.0.hc_attn_up.weight`, and the first 512 output channels of BF16
`blk.11.indexer.q_proj.weight`. Interleaved arm medians were 1.954 to
1.462 ms, 0.681 to 0.452 ms, and 0.683 to 0.539 ms, respectively.
These operators were evaluated in isolation with the original Q5_K-only
dispatcher.

### Blocked FP32 projection for aligned batches

The 64-channel by 32-token layout now serves Q5_K, Q8_0, Q6_K, BF16 and
F32. The compiler specializes weight decoding per format. It uses the
blocked kernel when the input width and token count are multiples of
32 and the output width is a multiple of 64. The general matrix kernel
handles partial tiles. The short-batch kernels keep their previous
dispatch.

Paired Release measurements on the 64 GiB M2 Max used the same
UD-IQ4_XS weights and a 1,536-token Crystal prompt. Each control run
kept the original Q5_K-only W512 selection. The first run of each arm
was a warm-up.

| Mode | Pairs | GPU median through first output | Wall median through first output |
| --- | ---: | ---: | ---: |
| Resident W512, fast prefill + MTP | 4 | 2.379 → 2.230 s | 2.516 → 2.609 s |
| Windowed W128, mmap staging | 2 | 6.360 → 6.054 s | 8.540 → 8.291 s |

Every pair reduced GPU time. Resident wall time improved in two pairs
and regressed in two. Windowed wall time improved in both measured
pairs. All resident MTP arms generated the same 64 IDs. Separate
resident greedy arms and the windowed arms matched their respective
controls bitwise on the first-output logits. The windowed arms also
matched all four continuation IDs.

The 52 Release Qwen4 specs passed under Metal API and GPU Validation.
On the 2,050-token sparse-boundary fixture, greedy and native MTP
matched all seven reference IDs under the same validation.

### Batched native MTP draft

The single MTP block encodes one command buffer per prefill chunk. Each
draft row consumes the corresponding target residual, so unscored rows
populate only the attention K/V and index-key caches. Completed pools are
built at their original positions. During decode, a two-row catch-up
shares one command buffer and evaluates the draft FFN and greedy head for
the final row.

The resident CLI accepts `--fast-prefill --mtp --prefill-batch 512`. The
target uses the same prefill kernels as fast-prefill greedy. Draft
cache seeding partitions each captured target chunk into batches of at
most 64, carrying the last target residual across both draft and target
chunk boundaries. Compare generated IDs against greedy with the same
fast-prefill setting.

On a 2,050-token prompt at width 32, batching reduces the draft prefill
from 2,050 command buffers to 65. The attention regression fixture
exercises cache-only seeding on both sides of the sparse cutoff and
verifies exact sparse continuation after replacing a rejected proposal's
pooled index key.

On the 64 GiB M2 Max, batching alone reduced first-output time from
26.48–26.55 s to 25.79–25.87 s in the 2,050-token case. In an interleaved
1,024-token A/B/B/A trial, cache-only seeding then reduced the time
inside the draft prefill calls from 217 to 146 ms (arm medians). The
full first-output times overlapped. The final graph reproduced all six
ordinary greedy IDs after the 2,050-token prompt and finished at target
position 2,055. Its peak tracked allocation was 19.35 GiB, 10.4 MiB
above the original scalar-draft MTP arm.

In a single paired Crystal code run, generation of the 63 tokens after
the first output took 2.09 s with ordinary greedy and 1.57 s with MTP
(30.2 and 40.1 tok/s). All 64 IDs agreed. Single-token generation,
stopping after two outputs, and resuming the greedy decoder also matched
the ordinary greedy output.

### Deeper MTP acceptance and verification cost

A resident UD-IQ4_XS Release replay at `94b3348b` timed width 1–4 on
64 matched starts per width after a 1,408-token Crystal prefix on an M2
Max. All scored IDs matched across widths. The wall medians were 23.30,
29.70, 43.41, and 67.13 ms. Width 2 used the transactional verifier.
Widths 3 and 4 only ran the target on the supplied tokens and took no
snapshots for partial acceptance or rollback. Even dividing the full
width by these observed times gives 67.3, 69.1, and 59.6 tok/s at
widths 2–4 before charging for the draft.

A separate blk.40 probe replayed 16 overlapping starts per fixture with
fixed target tokens and teacher-forced target residuals. It recursively
fed the draft's own residual along each accepted prefix.

| Fixture | First accepted | First two accepted | All three accepted |
| --- | ---: | ---: | ---: |
| Crystal | 16/16 | 11/16 | 2/16 |
| English | 13/16 | 8/16 | 6/16 |
| Russian | 11/16 | 1/16 | 0/16 |

The Crystal fixture implies 2.00, 2.69, and 2.81 output tokens per round
with one, two, and three proposals. The sampled windows overlap. The
live first proposal disagreed with the stored llama.cpp top-1 on four
of 27 available anchors (two English and two Russian). One disagreement
changed the acceptance result. These figures describe the fixed replay,
not live independent generation or cross-engine parity.

### QSA width-four switch and fresh decode profile

A Release profile at `4f7917ef` used ABBA and BAAB at position 1,536 of
the resident UD-IQ4_XS Crystal fixture. W1 scored with the GPU greedy
head. W2 used the real blk.40 candidate and the transactional verifier.
The command-buffer GPU medians over four samples per arm were 23.48
and 30.28 ms. The paired median difference was 6.73 ms. The largest
stage increments were GDN (1.79 ms), routed-expert down (1.32 ms),
QSA (1.21 ms), and routed gate and up combined (0.95 ms). The scored
draft added 2.60 ms wall on a separately measured interval. W1 selected
ID 7320 and W2 verified the pair [7320, 14116] throughout.

A separate Release replay changed only the width-four QSA kernel, from
the production shared-KV tile to the short per-head kernel with a
four-row limit. The replay used 16 matched starts after a 1,408-token
Crystal prefix, two measured cycles per arm after warm-up, and
scored only the last row with the normal full-logit head.

| Target path | GPU median (ms) | Wall median (ms) |
| --- | ---: | ---: |
| W3 stock | 36.22 | 39.52 |
| W4 stock | 61.00 | 66.54 |
| W4 short QSA | 43.48 | 48.38 |

For the two width-four arms, the median paired GPU reduction was
17.54 ms. The remaining paired difference versus W3 was 7.07 ms.
The two width-four arms agreed at all 16 scored positions and with W3
followed by a single target step at those positions. This replay
excludes draft, scoring of intermediate rows, and partial verification
rollback. The result isolates the production QSA switch as a major
cost at width four and leaves the native verifier at width two.

### Split KV tiles for short QSA decode

For the 16-query-head, two-KV-head, d256 shape, dense batches of one
to three prepared rows switch kernels at a cached prefix of 1,280.
Each of the two KV heads is split into 24 partitions per query row.
The eight query heads share the K/V tile within each partition, and a
second dispatch merges the FP32 softmax partials and applies the gate.
The existing sparse selection and context path handles sparse rows.
The partials need at most 1.14 MiB of attention workspace, shared with
the scratch for packing half K/V during matrix prefill.

Release resident UD-IQ4_XS replays on the M2 Max measured 56 matched
starts per width after warm-up. Each arm used the same prefill kernel.
The table reports the median paired wall reduction for one target
step. The scored target IDs agreed at all sampled starts.

| K/V cache | Crystal prefix | W1 reduction (ms) | W2 reduction (ms) |
| --- | ---: | ---: | ---: |
| FP32 | 1,280 | 1.03 | 1.63 |
| FP16 | 1,408 | 1.02 | 1.44 |

A separate live fast-prefill MTP panel on the 1,536-token Crystal
prompt gave 57.1 and 61.8 tok/s after the first output. Each median
uses three measured runs after warming both arms. All 64 output IDs
agreed with the fixture. The split changes the reduction order. On a
fixed-token FP32 replay after a 1,408-token prefix, the largest logit
delta was 5.54e-5 and the mean NLL shifted by less than 4e-8 nat per
scored token across 127 W1 and 63 W2 outputs. All scored top IDs
agreed. The 54 Release Qwen4 specs and the seven-ID greedy and MTP
sparse-boundary fixture passed under Metal API and GPU Validation.

### Mapped PLE gathers

The dedicated PLE shard uses the GGUF reader's read-only private mapping
with `MADV_RANDOM`. When the mapping is unavailable, the gather uses the
existing page-coalesced positional reads. In the windowed Metal CLI,
`--staging-pread` explicitly uses positioned reads for the PLE shard and
the expert arena. On Apple Silicon, a full 512-token mapped gather sorts
the row indices by file offset and splits them across the caller and
three isolated workers. The workers write to disjoint destination rows
and all finish before the gather returns. Smaller gathers copy rows
serially from the mapping, including single-token decode and verify-2.

A Release probe on the 64 GiB M2 Max sampled two 512-token chunks of
Crystal code, with two independent first-touch trials per backend for
each chunk. Each trial used a fresh APFS clone of the PLE shard.
`mincore` reported zero resident pages of the 5,210–5,541 addressed
16 KiB pages before each run. The probe timed a second gather against
the same clone immediately afterwards. All compressed row bytes and both
predecessor IDs agreed between backends.

| Gather backend | First touch (ms) | Repeat (ms) |
| --- | ---: | ---: |
| Page-coalesced pread | 558–599 | 19.1–28.6 |
| Serial mmap | 524–572 | 0.27–0.31 |
| Four-reader mmap | 152–166 | 0.63–0.68 |

These are host gather timings. The probe measured file page residency.
It did not flush the storage device's internal caches.

All 54 Release Qwen4 specs passed with Metal API and GPU Validation,
and resident fast prefill with MTP matched the 1,536 prompt IDs and all
64 continuation IDs on the Crystal fixture. The windowed W128 probe
matched 2,052 prompt IDs, four generated IDs, and output bytes for both
CLI backends. On this 64 GiB host the mmap-first run observed peak
process RSS of 8.78 GiB with mmap and 322 MiB with pread. Neither run
increased system swapouts. The CLI switch changes both PLE and expert
reads in this probe.

### Skip index queries in dense QSA

QSA omits the index-query projection when every row is within the
completed-pool limit. Index keys are still projected and cached. A
batch containing a sparse row retains the full index-query projection
and its original kernel selection.

A warmed, same-process ABBA panel on the M2 Max compared Release
resident fast prefill on 1,536 Crystal source tokens and 88 prose
tokens. The two measured runs per arm gave median greedy TTFT of
2,194 to 2,180 ms on Crystal and 359 to 356 ms on prose. With MTP,
Crystal TTFT moved from 2,310 to 2,301 ms and decode was flat at
57.4 tok/s. All 32 continuation IDs matched in each fixture and mode.
A separate A/B replay matched the full FP32 greedy logit digest on
all 32 outputs of both fixtures.

The regression spec checks that W32 and W512 dense prefixes omit the
projection and that mixed batches request it. All 54 Release specs
passed with Metal API and GPU Validation, and the 2,050-token boundary
fixture matched all seven continuation IDs in greedy and MTP under
the same validation layers.

### Decode fusion and draft-head probes

On the M2 Max 64 GiB resident Crystal fixture, a scored MTP draft
spent median 13–19 µs on host input preparation and 2.31–2.53 ms
encoding and waiting for the draft command. These intervals start
inside the draft graph and exclude the target residual capture.
A separate GPU timestamp panel put the head stage, including its
mHC preparation, at 1.25 ms of the 2.08–2.25 ms draft command.

A Release operator probe used the actual Q6_K vocabulary weights
and fixed synthetic inputs. The current greedy head took 1.20 ms for
one row and 1.87 ms for two. Changing packed loads, row tiles and
SIMD group counts produced best medians of 1.18 and 1.84 ms across
nine measured samples per arm. All tested layouts agreed on the
winning ID and FP32 score. The output projection remains unchanged.

A two-arm Release panel also fused routed IQ4_XS gate, up and SwiGLU
at widths 1 and 2. After one warm-up per arm, each arm had four
observations ordered in ABBA and BAAB blocks. All 64 continuation IDs
matched for each prompt and decode mode. The table reports median
generation rate after the first output.

| Prompt | Greedy (tok/s) | MTP (tok/s) |
| --- | ---: | ---: |
| Crystal, 1,536 tokens | 48.21 → 48.69 | 62.70 → 62.56 |
| Prose, 88 tokens | 49.31 → 50.01 | 59.66 → 59.06 |

The greedy gain was small and the MTP pair directions were mixed.
The prototype retains its existing routed projections for decode.

### Blocked half operands for routed gate and up

The resident W64 gate/up kernel stages IQ4_XS words into contiguous
8×8 half fragments. It fetches and unpacks the next K slice before
the scratch reuse barrier. The FP32 MMA sequence, SwiGLU epilogue,
dispatch, and 16 KiB static threadgroup allocation are preserved.

An isolated Release operator trial used real layer 12 weights, 4,096
captured routes from a 512-token chunk, and fixed synthetic input.
The two ABBA cycles gave median GPU time of 3.55 to 3.22 ms.
All outputs matched bitwise. A separate descriptor with route counts
32 and 1 and 515 output channels preserved its output sentinels
and produced the same bits as the prior layout.

Two Release panels on the M2 Max 64 GiB used the same 1,536-token
Crystal fixture and resident fast prefill, with one warm-up per arm
and four measured pairs in each panel.

| Panel | Base | Blocked | Pairs favoring blocked |
| --- | ---: | ---: | ---: |
| Wall to first output | 2,457 ms | 2,403 ms | 3/4 |
| Prefill command-buffer GPU time | 2,448 ms | 2,405 ms | 3/4 |
| Wall to first output in the GPU timing panel | 2,477 ms | 2,434 ms | 3/4 |

The first panel matched all 16 continuation IDs and their complete
FP32 logit digest. The second matched all four continuation IDs.
The observed prefill change is small relative to the timing spread
in individual pairs.

All 54 Release Qwen4 specs passed under Metal API and GPU Validation.
The installed kernel repeated the 515-channel tail and W512 operator
parity checks under both layers. The 2,050-token sparse-boundary fixture
agreed on all seven greedy and MTP continuation IDs.

### Blocked routed Q4_K down probe

The 8×8 operand layout and register-first dequantization were also
tested on the W64 Q4_K down projection. On real layer 12 expert
weights and 4,096 captured routes from a 512-token chunk, median
GPU time across two ABBA blocks grew from 1.949 to 2.069 ms. The
isolated result matched bitwise, including a 2,051-channel tail
with route counts 32 and 1 and preserved output sentinels.

A resident Release run on the same 1,536-token Crystal fixture
held the new gate/up layout fixed and changed only down. After
warming both arms, the candidate was slower in all four pairs.
Median prefill GPU time grew from 2,117 to 2,147 ms, and median
wall time to first output grew from 2,151 to 2,178 ms. All 16
continuation IDs and complete FP32 logits agreed. The resident
path keeps the prior Q4_K down layout.

### Fused mHC residual and normalization probe

A Release probe combined the attention residual update and the following
mHC RMSNorm in one Metal kernel. The kernel still wrote the residual for
the FFN combine, and kept the existing 2,048-wide reduction order.
An isolated check at widths 1, 2, 32, 128, and 512 matched both FP32
outputs bitwise for two activation scales. At width 512 the isolated
median fell from 361 to 258 µs at the smaller scale.

A same-process resident fast-prefill panel on the 64 GiB M2 Max used the
1,536-token Crystal fixture, one warm-up per arm, and four measured pairs.
Median prefill GPU time was 2,114.8 vs 2,112.9 ms. Median time to first
output was 2,150.7 vs 2,152.8 ms, with one pair favoring fusion. All
16 continuation IDs and their FP32 logit digest agreed. A separate MTP
panel with 64 outputs each on the Crystal and 88-token prose fixtures
matched every output ID. Crystal decode took 1,003.7 vs 1,028.4 ms by
arm median, with all four pairs slower for the candidate. Prose decode
took 1,086.0 vs 1,063.4 ms, with two pairs each way. These panels keep
the existing separate residual and normalization kernels.

### Blocked Q8_0 projection for mHC down/inject

The Q8_0 mHC projection from 8,192 inputs to 260 outputs shares the
64-channel FP32 matrix layout for batches divisible by 32. Four
complete tiles write directly to the output. The last tile reuses
threadgroup operand scratch and writes just the four remaining
channels. The decoder still uses its narrow kernels for generation.

On the 64 GiB M2 Max, an operator probe with the layer 0 mHC weights
matched all 133,120 FP32 outputs at width 512. At width 32 it matched all
8,320 outputs with four-byte view offsets under Metal API and GPU
Validation. Both probes preserved the output guards. The measured
static threadgroup allocation is 12 KiB without shader instrumentation.

A same-process Release panel on a 1,536-token Crystal prompt used
resident fast prefill, one warm-up per arm, and four measured pairs.
Median GPU time fell from 2,116.0 to 2,101.3 ms, and median time to first
output fell from 2,145.8 to 2,130.1 ms. All four pairs improved on both
measures. All 16 continuation IDs and their FP32 logit digest agreed.

The same prompt in the windowed mmap graph at width 128 had two
measured pairs after warm-up. Arm medians went from 5,980.1 to 5,913.4 ms
on GPU and from 8,116.0 to 8,034.6 ms to first output. Both pairs improved,
and all four continuation IDs and their FP32 logit digest agreed.

All 54 Release Qwen4 specs passed with Metal API and GPU Validation,
including the offset-view Float64 oracle for the 260-channel projection.
Both resident greedy and native MTP matched the existing seven-token
reference across the sparse QSA boundary with validation enabled.

### Blocked prefix for partial dense projection batches

For a batch of at least 384 rows whose output width is divisible by 64,
the dense projection keeps the blocked FP32 kernel on the full 32-row
tiles and uses the general matrix kernel for the last 16–47 rows. The
caller validates both complete buffer ranges before either dispatch.

An M2 Max Release panel using resident fast prefill matched full FP32
logit digests for all eight continuation steps. Across four measured
pairs per prompt, median time to first output fell from 786.8 to 736.1 ms
for 503 Crystal tokens and from 1,486.8 to 1,439.9 ms for 1,000 tokens.
Two more pairs at each of widths 385, 411, and 511 saved 34–48 ms by
arm median and matched all four continuation logit digests. The 88-token
prose prompt was 15 ms slower with the split in the probe and stays on
the original short-batch path.

All 54 Release Qwen4 specs passed under Metal API and GPU Validation,
including output guards and the 385- and 511-row comparisons against
repeated GEMV for each supported dense format. The production dispatch
under both Metal validation layers also matched the baseline continuation
IDs and logit digests on the 503-, 1,000-, and 88-token prompts.

### Windowed width 128

An opt-in `--prefill-batch 128` uses the existing windowed arena, whose
expert capacity already covers all 256 experts per layer at width 32.
On the 64 GiB M2 Max, a same-process 64/128/128/64 comparison on the
2,052-token sparse-boundary prompt took 20.59/17.98/16.89/19.62 s for
prefill. The arm medians were 20.10 and 17.43 s (102.1 and 117.7 tok/s).
All four continuation IDs and all four FP32 logit digests agreed across
the runs. The normal CLI with Metal API and GPU validation also matched
all prompt IDs, continuation IDs, and generated bytes against the
llama.cpp fixture.

Separate process runs measured 988.5 MiB and 1,000.8 MiB of peak tracked
Metal allocations at widths 64 and 128. The width-128 `--staging-pread`
smoke test matched all IDs and logit digests, with the same peak and
26.72 s of prefill in one run. Physical 32 GiB memory pressure and swap
remain unmeasured.

Run the existing sparse-boundary fixture on the target Mac with both
staging modes. The probe checks the 2,052 prompt IDs, four generated IDs,
and continuation bytes. It records hardware memory, peak process RSS,
process wall time, and sampled system memory pressure and swap. Process
wall time includes startup and decode. The system swap counters include
all processes on the host.

```sh
python3 -B scripts/qwen4_windowed_memory_probe.py build/qwen4-generate \
  "$shard" build/qwen4-windowed-memory-mmap-first
python3 -B scripts/qwen4_windowed_memory_probe.py build/qwen4-generate \
  "$shard" build/qwen4-windowed-memory-pread-first --first pread
```

Each fresh output directory contains `summary.json`, per-mode pressure
and swap samples, and the CLI traces. The probe uses the `run_safe.sh`
system pressure guard. It measures RSS without using it as a stop
condition because the mmap mode can fault in clean file-backed pages.

### Cached dense weights in the windowed graph

Add `--cache-dense-weights` to the windowed Metal graph to retain dense
Metal views across layers and tokens. The cache is demand-filled, holds
at most 2.25 GiB of views, and checks each addition against half of Metal's
recommended working-set size. Views that exceed either budget continue
to use the normal layer lifetime. Expert reads still use the bounded
staging arena. The option works with both mmap and `--staging-pread`.

A same-process Release comparison on the 64 GiB M2 Max at width 128 used
three measured runs per arm, with 32 generated tokens per run. Decode
rates exclude the first token. The four measured columns below are arm
medians.

| Prompt | Windowed TTFT | Cached TTFT | Windowed TG | Cached TG |
| --- | ---: | ---: | ---: | ---: |
| 512 Crystal tokens | 2.585 s | 2.459 s | 10.39 tok/s | 18.40 tok/s |
| 88 prose tokens | 544 ms | 527 ms | 10.69 tok/s | 18.76 tok/s |

All continuation IDs and logit digests matched within each prompt.
The cache held 2,019 MiB of views. Metal reported about 1,002 MiB
allocated at the end of the default runs and 2,618 MiB in the cached
runs. The cache test also checks reuse, bounds, and release at close
under Metal API and GPU Validation.
Both staging modes also reproduced the 2,052 prompt IDs, four
continuation IDs, and expected bytes under both Metal validation layers.
On the 64 GiB host each run stayed at normal pressure, with at least 69%
reported free and zero additional swapouts. Peak process RSS was 8.86 GiB
with mmap and 413 MiB with pread.

### Resident fast prefill at width 1024

The resident fast-prefill graph accepts `--prefill-batch 1024` with
`--fast-prefill`, including when native MTP is enabled. The draft still
seeds at most 64 positions per command. The other resident and windowed
batch limits retain their existing values. Packed PLE uses the parallel
mapped gather from width 512 upward, while positional reads still use
subchunks of at most 128 tokens.

On the 64 GiB M2 Max, a Release ABBA/BAAB comparison used the same
warmed decoder at graph capacity 1,024 in both arms. On the alternate
1,536-token Crystal prompt, width 1,024 brought median prefill wall time
from 2,146.3 to 2,010.4 ms (715.6 to 764.0 tokens/s) and summed GPU
command time from 2,112.4 to 1,980.6 ms. The wider chunk won all four pairs
and reproduced the full FP32 logit buffer bitwise in each pair.
These timings exclude model initialization.

Under Metal API and GPU Validation, the Release CLI reproduced the
same input IDs, continuation IDs, and generated bytes with width 512
greedy, width 1,024 greedy, and width 1,024 MTP. The fixtures covered
1,536 Crystal prompt tokens with 16 continuation tokens and a
2,050-token prompt with seven continuation tokens across the sparse
QSA cutoff. All 54 Qwen4 specs passed under both validators.

### Width 1024 on the engine-comparison fixture

A second same-process Release ABBA/BAAB panel at `25d4e02d` used the
1,536-token `code` fixture from `build/qwen4-engine-bench/fixtures.json`.
It differs from the alternate Crystal fixture at 973 positions. Both
arms used the same warmed resident graph at capacity 1,024 on the 64 GiB
M2 Max with UD-IQ4_XS. Width 1,024 improved wall time in all four pairs.
All eight final FP32 logit buffers had the same SHA-256 digest and
selected token 829. The wall intervals start after decoder initialization.

| Prefill width | Median wall | Median summed GPU commands | Wall throughput |
| --- | ---: | ---: | ---: |
| 512 | 2,149.6 ms | 2,113.3 ms | 714.5 tok/s |
| 1,024 | 2,018.3 ms | 1,982.6 ms | 761.0 tok/s |

The earlier llama.cpp and Ollama Release runs recorded about 869 and
871 tok/s, respectively, with FP16 KV and no MTP. llama.cpp received the
exact IDs. Ollama received the same raw text and reported 1,536 tokens.
Those process runs use their own timing boundaries.
The llama.cpp FP32-KV run recorded about 858 tok/s prefill and 47.2 tok/s
in generation after the first output. The FP16-KV run recorded about
58.0 tok/s in that same generation interval.

Two timestamped replays of the 1,024 + 512 split produced the same
final FP32 logit digest as the production command path. The table sums
each stage across both chunks and reports the median across the two
replays. The summed command time was 1,993.1–1,993.6 ms with tracing.

| Stage | W1024 (ms) | W512 suffix (ms) | Total (ms) |
| --- | ---: | ---: | ---: |
| Routed MoE gate/up and down | 434.1 | 263.1 | 697.2 |
| GDN input and output projections | 284.1 | 147.6 | 431.7 |
| QSA including projections | 184.3 | 107.6 | 291.9 |
| mHC | 158.1 | 90.8 | 248.9 |
| GDN recurrent update | 83.6 | 41.6 | 125.2 |

Raw runs are in `build/qwen4-neon-w1024-profile/widths-canonical.log`
and `build/qwen4-neon-w1024-profile/stages.log`. The recurrence accounts
for about 6% of measured PP GPU time on this fixture. The routed MoE
projections are the largest measured stage.

### Three-position MTP target replay

A Release replay at `25d4e02d` used the same engine-comparison fixture
with 16 starts at positions 1,408–1,453, repeated across four width
orders. All three widths scored their rows with the GPU greedy head.
W2 used the transactional verifier. W3 used a scratch graph with a
three-row head and the ordinary batched target path. It did not capture
target residuals, stage rollback state, or run the draft. All scored
IDs agreed across widths on the teacher-forced inputs.

| Target width | Matched samples | Median wall |
| --- | ---: | ---: |
| 1 | 64 | 21.28 ms |
| 2 | 64 | 27.63 ms |
| 3 | 64 | 39.48 ms |

The associated single traced W1 and W2 steps at position 1,536 selected
ID 7320 and verified IDs [7320, 14116], respectively. GDN input
projections and routed MoE down had the largest observed stage increases
(+1.50 and +1.33 ms). These are individual stage observations. The
multi-start wall replay is the control for overall cost.

At the earlier Crystal replay's 2.6875 outputs per round and 2.6 ms
per draft step, the observed W3 target cost implies about 60 tok/s
before rollback and capture costs. A rate of 75 tok/s under the same
assumptions needs a W3 target of about 30.6 ms minus any additional
transaction costs. The replay estimates an economic threshold for a
follow-up W3 kernel. The acceptance estimate comes from a separate set
of overlapping starts and cannot establish live speed or acceptance.
The raw width observations are in
`build/qwen4-neon-w1024-profile/verify-cost.log`.

### Half operands in blocked dense prefill

A scratch Release variant rounded both operands of the aligned 64×32
dense tile to FP16 and kept FP32 accumulators. It covered Q5_K, Q8_0,
Q6_K, BF16, and F32. The 260-output Q8_0 mHC projection and general
matrix tail kept their FP32 paths. Threadgroup operand storage for an
aligned tile fell from 12 to 6 KiB.

A warm same-decoder ABBA/BAAB panel used the engine-comparison Crystal
fixture at width 1,024. All four pairs improved by 76–87 ms wall and
85–88 ms of summed GPU time. Each precision mode produced its own
reproducible full logit digest. The next token was 829 in both modes.
The final full-vocabulary logit RMS difference was 0.114, with a
maximum absolute difference of 0.623.

| Dense tile operands | Median wall | Median summed GPU commands | Wall throughput |
| --- | ---: | ---: | ---: |
| FP32 | 2,011.6 ms | 1,980.1 ms | 763.6 tok/s |
| FP16 | 1,928.9 ms | 1,893.4 ms | 796.3 tok/s |

Raw timing pairs and logit differences are in
`build/qwen4-half-w1024/paired-run.log`.

A separate Release quality probe used 1,408-token prefixes followed by
128 fixed source tokens each. It measured the NLL of each known token
before feeding that token to the next scalar step. All score vectors
were finite. Top-1 source-token hit counts stayed at 99, 110, and 70 in
the three fixtures, respectively. The two precision paths selected a
different top-1 ID at five of the 384 positions.

| Fixture | FP32 mean NLL | FP16 mean NLL | Changed top-1 | Largest baseline margin on a change |
| --- | ---: | ---: | ---: | ---: |
| Engine Crystal | 0.928083 | 0.945345 | 1 | 0.13349 |
| Alternate Crystal | 0.651170 | 0.654338 | 0 | — |
| English technical prose | 2.130682 | 2.119846 | 4 | 0.29054 |

The prose fixture used the repository README at `25d4e02d`. The
teacher-forced results cover these source slices and do not measure
free-running output quality. Warm PP throughput increased by 4.3%,
and mean NLL on the engine fixture increased by 0.0173 nats per token. The production graph
retains FP32 dense operands. See
`build/qwen4-neon-w1024-profile/half-quality.log`.

### Resident fast prefill at width 1536

The resident fast-prefill graph also accepts `--prefill-batch 1536`.
This processes the 1,536-token engine-comparison prompt in one target
chunk, removing the separate sweep of model weights for the 512-token
suffix. Native MTP still seeds the draft in chunks of at most 64
positions. The default prefill widths and windowed limits retain their
existing values.

A Release ABBA/BAAB comparison used the same warmed decoder at capacity
1,536 in both arms on the 64 GiB M2 Max with UD-IQ4_XS. Width 1,536
was faster in all four pairs. All eight final FP32 logit buffers matched
bitwise and selected token 829. Wall time excludes model initialization.

| Prefill width | Median wall | Median summed GPU commands | Wall throughput |
| --- | ---: | ---: | ---: |
| 1,024 | 2,008.4 ms | 1,980.3 ms | 764.8 tok/s |
| 1,536 | 1,888.7 ms | 1,860.5 ms | 813.3 tok/s |

A separate graph-capacity comparison reported 99.1 MiB more Metal
allocation after prefill at capacity 1,536 than at capacity 1,024.
The timing comparison deliberately holds capacity fixed. Raw runs are in
`build/qwen4-resident-1536/paired.log` and
`build/qwen4-neon-w1024-profile/widths-canonical.log`.

Under Metal API and GPU Validation, the Release CLI reproduced the
same prompt IDs, continuation IDs, and output bytes with W1024 greedy,
W1536 greedy, and W1536 MTP. The fixtures covered 1,536 Crystal prompt
tokens with 16 continuation tokens and 2,050 prompt tokens with seven
continuation tokens across the sparse QSA cutoff. All 54 Qwen4 specs
passed under both validators, including W1536 PLE byte and history
parity, routed MoE output checks, and W1537 dispatch rejection.

A later W1536 panel compared the same graph with and without 482
timestamped compute passes. All four final logit digests matched the
public prefill. GPU command time was 2,220–2,259 ms with a single
encoder and 2,313–2,323 ms with timestamps. The single-encoder times
were also higher than in the original performance panel, so the stage
profile is used to rank the remaining work.

| W1536 stage | Share of timestamped GPU command time |
| --- | ---: |
| Routed MoE gate/up and down | 32.6% |
| GDN input and output projections | 23.0% |
| QSA including projections | 15.3% |
| mHC | 12.6% |
| GDN recurrent update | 6.8% |

An earlier trace-only W1024/W1536 panel reached the same stage order
despite higher command times. See `build/qwen4-resident-1536/stages.log`
and `build/qwen4-resident-1536/trace-control.log`.

A later repeat of the original Release timing panel without timestamps
recorded 742.4 tok/s at W1024 and 755.7 tok/s at W1536 (+1.8%). W1536
won all four pairs by 8–285 ms wall, with the same bitwise logit match.
Both the size of the gain and the absolute rate varied across panels.
See `build/qwen4-resident-1536/paired-late.log`.

### Partitioned Q8_0 mHC down at width 3

A Release scratch probe enabled the existing split-K mHC down/inject
layout for three rows of the 8,192×260 Q8_0 projection. Four SIMD groups
shared each three-row tile, and a threadgroup reduction merged their K
partitions. The probe changed dispatch only for W3.

Each variant ran in four fresh processes in ABBA/BAAB order with the
same UD-IQ4_XS checkpoint and the engine Crystal fixture. Each process
measured 16 starts at each width after a 1,408-token prefix. All measured
IDs agreed with the 48-position scalar tape produced by the first
control run. The probe compared IDs and did not read full logits.

| Target width | Stock median | W3 split median |
| --- | ---: | ---: |
| 1 | 20.28 ms | 20.42 ms |
| 2, transactional | 26.53 ms | 26.57 ms |
| 3, no transaction | 38.34 ms | 35.40 ms |

All four matched process pairs saved 2.04–3.76 ms at W3. Using the
separate Crystal estimate of 2.6875 outputs per round and two 2.6 ms draft
steps, 35.40 ms of target time implies about 66 tok/s before capture
and transaction costs. The 75 tok/s estimate still requires about 4.8 ms
less target time even before those costs. The production MTP path retains
its two-position target. Raw runs are under
`build/qwen4-w3-narrow/results/w3-mhc3-20261205-124134`.

### Parallel MoE route tiles for resident prefill

The resident MMA path counts route matches in four contiguous segments
per expert, then emits the 32-route descriptors in expert order using
exclusive tile and route offsets. Each descriptor retains the original
token-major route order. Both projections still scatter by original
route index, and the weighted combine still sums in router rank order.
The two dispatches reuse the graph workspace and indirect grids, with
4 KiB for the segment counts. The direct and compact-window paths use
their existing entry points.

On the 64 GiB M2 Max, a Release panel reused one W1536 resident graph
and the canonical 1,536-token Crystal prompt. Each arm warmed up before
measurement. ABBA and BAAB switched only the route-tile builder. The
median warm prefill wall time went from 1,884.66 to 1,831.80 ms
(815.0 to 838.5 tok/s). All four adjacent pairs saved 49–58 ms. Median
GPU command time fell from 1,861.23 to 1,808.31 ms. The complete final
logits matched bitwise in all four pairs. These wall times cover prompt
prefill on an open decoder. See `build/qwen4-route-tiles/paired.log`.

A separate timestamp trace measured 96.38 to 4.73 ms for the 40 route
builds. Timestamp instrumentation changes the total command time, so the
wall claim uses the uninstrumented panel. The standalone descriptor check
compared all routes, tail padding, and both indirect grids against a CPU
reference for empty input, a single expert, sparse experts, tile edges,
and synthetic widths 129, 512 and 1536. The guarded Metal workspace spec
also covers widths 128, 129, 512, 1024 and 1536 at a four-byte offset.

All 54 Qwen4 specs passed in Release with Metal API and GPU validation.
With both validators enabled, W1024 greedy, W1536 greedy, and W1536 MTP
reproduced the previous generated IDs and bytes on both Crystal and the
sparse QSA cutoff prompt. Evidence is under `build/qwen4-route-tiles/`.

### Fixed three-token Q6_K mHC up probe

Both Release arms held the measured W3 mHC-down split fixed. The candidate
specialized only the 256-to-8192 Q6_K mHC up projection for three token
rows and one weight block per output. The generic W3 kernel already shares
weight decoding across those rows. The specialization removes the block
loop and token predicates while keeping the same SIMD reduction.

An isolated comparison under Metal API and GPU validation matched every
output bit at 8,191 and 8,192 channels with four-byte offsets and preserved
both output guards. On the Crystal fixture, the ABBA and BAAB panels used
16 recorded starts in each process. All predicted IDs at widths 1, 2 and 3
matched the scalar tape. The W2 target was transactional. The W3 probe
was target-only and omitted draft, capture and rollback.

The pooled W3 median was 35.66 ms for the control and 35.55 ms for the
specialization. The four paired changes were +0.56, -0.40, -1.07 and
-0.29 ms. The 0.11 ms pooled difference leaves roughly 4.9 ms to the
30.6 ms target-only budget. The specialization stays out of the decoder.
See `build/qwen4-w3-q6k/results/matched-q6k3-20261205-130958/` and
`build/qwen4-w3-q6k/projection-validation.log`.

### Precomputed GDN coefficients for wide prefill

For register-scan batches of at least 512 tokens, one Metal dispatch
transforms the projected beta/alpha scratch in place to beta/decay.
The scan reads one prepared pair per token and value head, reusing
it across the 128 state rows. The state update and SIMD reduction
order are preserved. The projection overwrites the scratch for
each layer. There is no extra workspace or persistent state.
Smaller chunks and the transactional W2 scan use the inline
coefficient calculation.

On the 64 GiB M2 Max with UD-IQ4_XS, each Release ABBA/BAAB panel
reused a single resident graph. The prompt was the first 512 tokens
or all 1,536 tokens of the canonical Crystal fixture. Each arm warmed
up before timing. All measured final logits matched bitwise. Wall
time covers prompt prefill on an open decoder.

| Prompt width | Inline wall | Prepared wall | Inline GPU | Prepared GPU |
| --- | ---: | ---: | ---: | ---: |
| 512 | 692.68 ms | 685.64 ms | 677.53 ms | 669.19 ms |
| 1,536 | 1,835.11 ms | 1,806.65 ms | 1,810.70 ms | 1,781.56 ms |

All four pairs at each width favored prepared coefficients. The
W1536 wall rate went from 837.0 to 850.2 tok/s. Matched wall savings
were 1–10 ms at W512 and 24–32 ms at W1536. The 512-token threshold
is the smallest width timed in these panels. See
`build/qwen4-gdn-decay/production-512.log` and
`build/qwen4-gdn-decay/production-1536.log`.

All 54 Qwen4 specs passed with Metal API and GPU Validation. The
mixed-chunk recurrent spec now exercises the prepared W512 path
between transactional chunks, compares every output and the final
state against the scalar Metal scan, checks against the CPU reference,
and protects both ends of a nonzero-offset workspace.

With both Metal validators enabled, W1024 greedy, W1536 greedy,
and W1536 MTP matched the pre-change input IDs, output IDs and
continuation bytes for the 1,536-token Crystal prompt and the
2,050-token prompt that crosses the sparse QSA cutoff during
generation. See `build/qwen4-gdn-decay/cli-validation.log`.

A separate NumPy oracle evaluated the block form of the gated delta
recurrence using direct products of the intervening decay coefficients.
This avoids dividing cumulative decays when they underflow or contain
a zero. Across widths 1, 2, 32 and 64, sequence lengths 1 to 141, and
tests with a zero decay, underflow or aligned keys, the FP64 block and
sequential forms agreed within 1.4e-15 for both outputs and carried
state. The FP32 block outputs differed from the sequential FP64
reference by at most 7.9e-7 on the same synthetic inputs. The probe
tested the arithmetic on CPU. It gives no Metal timing or model-quality
result. See `build/qwen4-wy-oracle/compare.py`.

### F32 router weight sharing at widths two and three

A Release probe shared each F32 weight load between two or three input
rows of the resident routed and shared gate projection. W1 kept the
existing kernel. At W3 the candidate also replaced the separate routed
and shared projections with one dispatch.

An isolated run under Metal API and GPU Validation matched the routed
and shared logits bitwise and preserved both output guards for ten
cases, including widths two and three, input dimensions 1, 71 and
2,048, expert counts 1 through 256, and four-byte buffer offsets.
The matched full-model ABBA/BAAB runs used a 1,408-token prefix of
the canonical Crystal fixture and 16 timed starts in each process.
Every target ID at widths 1, 2 and 3 matched the scalar tape. W2 used
the target transaction. W3 excluded the draft and transaction.

| Target width | Stock pooled median | Probe pooled median | Paired probe minus stock |
| --- | ---: | ---: | --- |
| 1 | 21.43 ms | 21.81 ms | -0.14, -0.81, +2.00, +0.08 ms |
| 2 | 27.89 ms | 27.63 ms | +0.74, +1.33, -1.19, -0.92 ms |
| 3 | 38.95 ms | 38.60 ms | +0.65, -1.57, -1.02, -0.85 ms |

W2 had two slower and two faster pairs. The W3 pooled change was
0.36 ms and the control W1 varied by 2.00 ms in one pair. The probe
stays out of the decoder. The target-only runs did not measure complete
MTP throughput. See `build/qwen4-router-share/operator-validation.log`
and `build/qwen4-router-share/results/paired-20261205-132711/`.

### Resident fast prefill at width 2048

The resident Metal graph accepts `--fast-prefill --prefill-batch 2048`.
For prompts of at least 2,048 tokens, the first 2,048 positions fit in
one target chunk. W512, W1024 and W1536 are still accepted, and the
draft seed retains its limit of 64 positions per chunk. The decoder's
total context limit remains 2,056 positions.

A Release ABBA/BAAB panel on the 64 GiB M2 Max used one warmed resident
graph at capacity 2,048, the same UD-IQ4_XS checkpoint and the first
2,048 tokens of the checked-in Crystal decoder at `77d9ed18`. Each arm
ran one excluded warmup. All eight final FP32 logit buffers matched
bitwise. W2048 saved 113–140 ms wall in each of the four pairs.

| Target chunks | Median prefill wall | Median summed GPU commands | Wall throughput |
| --- | ---: | ---: | ---: |
| 1,536 + 512 | 2,514.2 ms | 2,478.7 ms | 814.6 tok/s |
| 2,048 | 2,375.8 ms | 2,343.4 ms | 862.0 tok/s |

See `build/qwen4-w2048/fixture.json` and `build/qwen4-w2048/paired.log`.

In a separate capacity comparison at context 2,056, width 2,048 added
99.1 MiB of Metal allocation at decoder initialization and 98.8 MiB
after prefill, measured relative to each decoder's pre-open reading.
See `build/qwen4-w2048/capacity.log`.

Under both Metal validators, the Release CLI matched the W1536 greedy
input IDs, continuation IDs and bytes with W2048 greedy and W2048 MTP.
The two fixtures exercised 2,048 code tokens plus nine generated tokens
and 2,050 prompt tokens plus seven generated tokens, including the
sparse QSA boundary. The 2,050-token fixture also matched the saved
reference continuation. All 54 Qwen4 specs passed under the same
validators. The PLE and MoE cases include width 2,048, and the MoE
workspace and direct expert projection reject width 2,049. See
`build/qwen4-w2048/cli-validation.log` and
`build/qwen4-w2048/specs-validation.log`.

### Batched QSA pool preparation

Dense prefill and cache-only batches prepare newly completed index
pools in one dispatch when two or more complete. Each threadgroup
computes one pool. It keeps the original FP32 RMS summation order.
The first pool reads its start position from the recorded history
because it can start before the batch at a nonconsecutive RoPE
position. The later pool starts are inside the contiguous batch.
The sparse row path still prepares its own pool before scoring.

One W2048 chunk on UD-IQ4_XS completes 512 pools per attention
layer. Across ten layers the number of pool dispatches drops from
10,240 to ten. A same-process Release ABBA/BAAB panel used the same
W2048 Crystal fixture and one warmed graph for both arms. All eight
final FP32 logit buffers matched bitwise, and the current Metal
allocation after prefill was identical. The paired wall savings were
114–281 ms.

| W2048 pool preparation | Median prefill wall | Median GPU command | Wall throughput |
| --- | ---: | ---: | ---: |
| Per pool | 2,506.7 ms | 2,476.1 ms | 817.0 tok/s |
| Batched | 2,327.3 ms | 2,300.0 ms | 880.0 tok/s |

A separate same-process ABBA/BAAB panel compared both changes together.
On the same fixture, W1536 + W512 with per-pool preparation took a
median 2,510.6 ms (815.7 tok/s), and W2048 with batched preparation
took 2,199.0 ms (931.3 tok/s). Each pair saved 310–313 ms. The harness
asserted ten batch pool dispatches on the W2048 arm and zero on
the control. All paired final FP32 logits were bitwise identical.
See `build/qwen4-w2048-pool/combined.log`.

An isolated check under Metal API and GPU Validation compared every
pooled key bitwise against the two-dispatch reference. Cases included
513 pools in one dispatch, a partial prefix with a gap in its RoPE
positions, head widths 1, 128, 257, and 512, and guards around the
output. The QSA specs exercise dense and cache-only batches completing
two pools before the next sparse row with both FP32 and FP16 KV.
All 54 Release Qwen4 specs passed with both validators. The Release
CLI produced identical continuation IDs and bytes before and after
batching for both W2048 greedy and W2048 MTP, on the 2,048-token code
fixture and the 2,050-token sparse-boundary fixture.
See `build/qwen4-w2048-pool/paired.log`,
`build/qwen4-w2048-pool/pool_operator.log`,
`build/qwen4-w2048-pool/specs-validation.log`, and
`build/qwen4-w2048-pool/cli-validation.log`.

### Register SwiGLU and narrow Q5_K probes

A 256-thread W64 IQ4_XS gate/up variant computed SwiGLU in registers
instead of staging the accumulator matrices in threadgroup memory. The
isolated operator went from 3.171 to 2.793 ms and matched the reference
bitwise. The W2048 full-model panel also matched all final logit bits,
but wall deltas were +1,139, -79, +139, and +236 ms in a session with
substantial timing variation. The integrated kernel stays as it was.
The isolated 128-thread gate/up and Q4_K down variants were 2.6% and
19.6% slower respectively. See
`build/qwen4-gate-occupancy/full_model_2048.log`.

The one-output-row Q5_K candidate shared dequantization across
two or three rows of activations. Metal API and GPU Validation
checked 24,576 W2 and 36,864 W3 results bitwise on the real
`blk.0.attn_qkv_gate.weight` matrix (K=2048, N=12288). The target-only
Release panel on `77d9ed18` matched the scalar ID tape. Each candidate
process recorded 510 calls on each width, and the control recorded
zero. W2 was slower in three of four pairs and W3 was slower in all
four. The W1 control median was 20.68 versus 20.57 ms. The candidate
stays out of the decoder.

| Verify width | Control median wall | Candidate median wall |
| --- | ---: | ---: |
| 2 | 27.27 ms | 28.01 ms |
| 3 | 36.87 ms | 49.59 ms |

See `build/qwen4-q5k-token-share/real-weight-validation.log` and
`build/qwen4-q5k-token-share/results/q5k-share-20261205-135539/`.

### Wider FP32 dense tiles for W2048

At width 2,048, aligned F32, BF16, Q8_0, Q5_K and Q6_K projections
can dispatch 64-channel by 64-token tiles. Two sets of four SIMD
groups share the decoded K32 weight tile. Each group keeps the
same 32-channel by 16-token accumulator layout and reduction order
as the 32-token tile. The 64-token tile uses 16 KiB of static
threadgroup scratch and requires 256 threads. Unaligned output
channels, shorter batches and devices that cannot run the larger
group use the existing tile. Both versions use the same graph
workspace.

Release ABBA/BAAB on the 64 GiB M2 Max used one open resident graph
per fixture with UD-IQ4_XS. Both arms processed one warm W2048 chunk.
All eight complete final logit buffers per fixture matched bitwise.

| W2048 fixture | 32-token tile wall | 64-token tile wall | Wall throughput | Matched wall savings |
| --- | ---: | ---: | ---: | ---: |
| Crystal source | 2,201.01 ms | 2,166.81 ms | 930.5 to 945.2 tok/s | 28–43 ms |
| Repeated prose | 2,209.94 ms | 2,141.75 ms | 926.7 to 956.2 tok/s | 35–95 ms |

In the Crystal timestamp trace the GDN input projections fell from
440.8 to 409.7 ms and mHC from 310.2 to 302.6 ms. A prototype that
wrote operand scratch before the previous K iteration finished
reading it failed repeatability. The integrated kernel keeps the
barrier before those writes. A later formulation using a conditional
initialization of the decoded weights matched logits but regressed
GPU time by 48–55 ms in its four Crystal pairs. The timings above
apply to the final implementation.

See `build/qwen4-moe-m64/dense-production-else.log`,
`build/qwen4-moe-m64/dense-final-holdout.log` and
`build/qwen4-moe-m64/stages_dense_production.log`.

All 54 Release Qwen4 specs passed with Metal API and GPU Validation.
The guarded dense-projection spec exercises width 2,048 and K512
for all five formats. Under both validators the Release CLI matched
the reference input IDs, continuation IDs and continuation bytes
with greedy and MTP, on both the 2,048-token source prompt and
the 2,050-token prompt crossing the sparse QSA boundary.
See `build/qwen4-moe-m64/dense-specs-validation.log` and
`build/qwen4-moe-m64/dense-cli-validation.log`.

### Mixed MoE tiles and mHC tail probes at W2048

In the Crystal fixture, 75% of the token-to-expert routes occupy complete
64-route tiles when the remaining routes retain 32-route tiles.
Across 40 layers the descriptor count drops from 25,854 to 18,209.
Under both Metal validators the mixed route emitter matched the
CPU descriptor oracle for those layers and seven synthetic cases
with guard words. The full-model candidate also matched the final
FP32 logits bitwise in its validated and timed runs.

The same-process Release Crystal panel observed 16–25 ms wall
savings in four pairs with 64-route tiles for both routed
projections. The repeated-prose holdout saved 28.42, 31.66, 18.94,
and 0.18 ms in four matched pairs, with identical final logit bits.
The separate timestamp trace measured 316.34 to
284.70 ms for down and 450.59 to 465.19 ms for gate/up. Using
64 routes for down while keeping 32-route gate/up work changed its
dispatch schedule as well. That variant saved 25–47 ms in three
Crystal pairs and lost 70 ms in the fourth. The scratch layout was
sized for W2048 and would exceed its arena at small route counts.
Neither of these prototype dispatches entered the runtime.
See `build/qwen4-moe-m64/route-validation.log`,
`build/qwen4-moe-m64/paired.log`, `build/qwen4-moe-m64/moe-holdout.log`,
`build/qwen4-moe-m64/stages.log` and
`build/qwen4-moe-m64/panel_split-paired.log`.

Two mHC down probes used the installed wide dense tiles
for the other projections. A 64-token tile with a compact store for
the final four channels added 4–17 ms wall in four Crystal pairs.
Keeping the 32-token tile and skipping MMA for padded output channels
added 3–9 ms in four pairs. Both matched all final logit bits.
The mHC down projection keeps its existing kernel.
See `build/qwen4-moe-m64/mhc-tail-paired.log` and
`build/qwen4-moe-m64/mhc-skip-paired.log`.

### Repack full MoE down tiles at W2048

Gate/up consumes its original 32-route descriptors. The down path
copies pairs of full descriptors for the same expert into 64-route
tiles and forwards the remaining 32-route descriptors. Both down
kernels keep the original K64 and FP32 accumulation order. The
64-route kernel uses 16 KiB of static threadgroup memory and 256
threads. It is selected only for fast-prefill width 2,048 with
eight routes per token on the 256-thread layout.

Each expert leaves at most two 32-route descriptors. The number of
64-route descriptors is at most `2048 * 8 / 64`. These capacities
and two indirect grids add 137,240 bytes to the reusable W2048 MoE
workspace. An empty partition dispatches a single zero-count tile.

Release ABBA/BAAB on the 64 GiB M2 Max held the wide dense tiles
fixed and compared the down dispatches within each open resident
graph. All eight final logit buffers matched bitwise per fixture.

| W2048 fixture | Original down wall | Repacked down wall | Wall throughput | Matched wall savings |
| --- | ---: | ---: | ---: | ---: |
| Crystal source | 2,164.77 ms | 2,135.25 ms | 946.1 to 959.1 tok/s | 26–35 ms |
| Repeated prose | 2,213.37 ms | 2,151.27 ms | 925.3 to 952.0 tok/s | 20–71 ms |

The GPU-time savings were 29–32 ms in the Crystal pairs and
20–71 ms in the repeated-prose pairs. See
`build/qwen4-moe-m64/repack-final-crystal.log` and
`build/qwen4-moe-m64/repack-final-holdout.log`.

A separate Crystal ABBA/BAAB panel compared both changes together
against the original dense and down dispatches. Median wall time
fell from 2,313.43 to 2,240.20 ms (885.3 to 914.2 tok/s), with
63–112 ms wall savings in every pair and bitwise-identical final
logits across all eight runs. See
`build/qwen4-moe-m64/combined-final-crystal.log`.

The descriptor oracle compared both partitions and their indirect
grids against CPU output for 40 real layers and seven synthetic
route lists, including empty partitions and guard words. This
oracle and all 54 Release Qwen4 specs passed with Metal API and
GPU Validation. See `build/qwen4-moe-m64/repack-final-route-validation.log`
and `build/qwen4-moe-m64/repack-final-specs.log`.

The native Release CLI matched every reference input and output token
ID and every continuation byte in both greedy and MTP runs on the
2,048-token Crystal fixture and the 2,050-token fixture that crosses
the sparse QSA boundary during generation. Both Metal validators were
enabled. See `build/qwen4-moe-m64/repack-final-cli.log`.

### Select 64-token dense tiles at W1536

The resident dispatcher selects the existing 64×64 FP32 dense kernels
for W1536 and W2048. It retains the dimension and pipeline limits from
W2048, including the fallback to the 32-token tile on smaller pipelines.

Release ABBA/BAAB on the 64 GiB M2 Max held the W2048 MoE changes fixed.
The code prompt used the exact 1,536 IDs from the cross-engine report.
The prose holdout used the first 1,536 IDs of the repeated-prose fixture.
A W1024 probe processed the same 1,536-token prompts as W1024 + W512 and
changed the tile only on the first chunk. Results cover full prefill
through scoring the first token. All final FP32 logit hashes agreed
within each fixture across both widths and both tile layouts.

| Fixture and chunk split | 32-token tile wall PP (tok/s) | 64-token tile wall PP (tok/s) | Matched wall savings |
| --- | ---: | ---: | ---: |
| Canonical Crystal, 1536 | 806.5 | 843.8 | 2–88 ms |
| Repeated prose, 1536 | 674.3 | 694.8 | 14–130 ms |
| Canonical Crystal, 1024 + 512 | 818.0 | 833.4 | 16–36 ms |
| Repeated prose, 1024 + 512 | 638.6 | 631.7 | −99 to +56 ms |

W1024 retains its 32-token tile. The prose holdout had mixed paired
directions for that width. The cross-engine report timed streamed output
on different engine builds. Its historical throughput is a reference
point for the canonical fixture.
See `build/qwen4-audit-followup/dense-1536.log`,
`dense-1536-prose.log`, `dense-1024.log` and `dense-1024-prose.log`
in the same directory.

All 54 Release Qwen4 specs passed with Metal API and GPU Validation.
The guarded projection spec covers W1536 at K512 for all five formats.
With the same validators, the native CLI matched baseline greedy input
IDs, continuation IDs, and bytes for both greedy and MTP. The checks
covered the canonical prompt with 64 outputs and the 2,050-token prompt
with seven outputs across the sparse QSA cutoff.
See `build/qwen4-audit-followup/specs.log` and `validate-w1536.log`.

### Register SwiGLU replay after the W2048 down repack

A separate ABBA/BAAB replay at `0b0d6cb4` compared the earlier
register SwiGLU prototype against the resident gate/up kernel, with
64-route down repacking active in both arms. Final logits matched
bitwise. Crystal saved 9.8–12.9 ms GPU time across four matched pairs
(951.7 to 958.8 tok/s wall). The repeated-prose pairs ranged from
86.4 ms slower to 33.6 ms faster on GPU, with both arms slowing over
the panel. The runtime retains its installed gate/up epilogue.
See `build/qwen4-audit-followup/gate-crystal.log` and
`gate-prose.log` in the same directory.

### W1 and W2 target profiles on the canonical Crystal fixture

This Release replay starts at position 1,536 of the 64 GiB M2 Max
resident UD-IQ4_XS fixture. Both target paths use the GPU greedy head.
W2 runs the transactional verifier on a real blk.40 candidate.
All samples selected 7320 for W1 and verified [7320, 14116] for W2.
The prefix logit digest also matched the W1536 panel.

| Scope | W1 (ms) | W2 (ms) |
| --- | ---: | ---: |
| Target wall, four uninstrumented samples per width | 21.46 | 29.47 |
| Target command GPU, same samples | 19.86 | 26.26 |
| Target command GPU with stage counters, two samples per width | 23.52 | 28.97 |
| Scored draft wall, four uninstrumented W2 samples | | 2.62 |

The stage counters split each recorded MoE and GDN substage into an
encoder. Their absolute times include the instrumentation overhead.
The largest traced W2 increments were GDN input projections
(+1.49 ms), routed MoE down (+1.29 ms), routed gate and up
(+0.96 ms combined), and the two-row greedy head (+0.71 ms).
The recurrent GDN update added 0.08 ms and QSA added 0.27 ms.
A traced W1 calibration with the ordinary full-logit head selected
the same ID and used 23.40 ms of command GPU time.

The target replays omit residual capture, verifier disposition and
draft catch-up. The separate draft interval times one scored row
after the native seed path. These are fixed-start measurements.
See `build/qwen4-audit-followup/decode-stages-final.log`.

### Matched W2048 Crystal prefill against llama.cpp

Release builds of cogni-ml at `0275d923` and llama.cpp b13000
(`8b8de44c2`) used the same split UD-IQ4_XS GGUF and the exact
2,048 Crystal token IDs from `build/qwen4-w2048/fixture.json` on
the 64 GiB M2 Max. Each run generated one greedy token. Each arm
excluded loading and one warm-up, then measured three full prompts
with no prefix reuse. The llama.cpp request used raw token IDs and
reported `prompt_n=2048` in each run.

| Release configuration | Prompt IDs / TTFT (tok/s), median [range] | Median TTFT (s) | Engine PP (tok/s) |
| --- | ---: | ---: | ---: |
| cogni-ml resident fast W2048, FP32 KV | 948.87 [947.09–952.34] | 2.158 | 948.87 |
| llama.cpp batch/ubatch 2048, FP16 KV | 895.10 [881.97–910.77] | 2.288 | 895.58 |
| llama.cpp batch/ubatch 2048, FP32 KV | 889.83 [879.65–902.43] | 2.302 | 890.19 |
| llama.cpp batch/ubatch 512, FP32 KV | 829.76 [804.26–842.70] | 2.468 | 830.07 |

Cogni-ml timed the in-process decoder. Llama.cpp TTFT included
localhost HTTP streaming, with separately recorded engine prompt time
in the last column. Every arm returned first ID 198. The run order
was serial by engine and configuration. This panel measures warm
prefill on one prompt. It gives no steady generation rate at W2048.
See `build/qwen4-audit-followup/current-greedy-2048.log` and
`llama-exact-2048-*.jsonl` in the same directory.

### Matched Crystal and prose generation

The same builds used the original 1,536-ID Crystal and 88-ID English
prose fixtures from `build/qwen4-engine-bench/fixtures.json`. The
cogni-ml run used resident fast prefill with batch 1536. Each arm ran
a warm-up per prompt and three timed repetitions with fresh inference
state. TG divides the 127 generated IDs after the first by the
elapsed time from first to last ID. PP uses prompt IDs / TTFT, and
total wall time ends at the 128th ID.

| Configuration | Crystal PP (tok/s) | Crystal TG (tok/s) | Crystal total (s) | Prose PP (tok/s) | Prose TG (tok/s) | Prose total (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cogni-ml greedy | 927.17 | 45.25 | 4.463 | 250.02 | 47.02 | 3.053 |
| cogni-ml native MTP | 865.98 | 63.19 | 3.773 | 247.12 | 57.13 | 2.583 |
| llama.cpp greedy, batch/ubatch 512, FP16 KV | 870.03 | 55.27 | 4.065 | 438.65 | 56.53 | 2.446 |
| llama.cpp greedy, batch/ubatch 512, FP32 KV | 865.52 | 46.38 | 4.516 | 436.27 | 56.48 | 2.450 |

Greedy and MTP matched all 128 continuation IDs within cogni-ml on
both prompts. Both llama.cpp arms first diverged from cogni-ml at
continuation token 19 on Crystal and token 44 on prose (one-based).
The TG runs therefore share prompt IDs, output length and sampling
mode, with later decode positions conditioned on each engine's own
continuation. Llama.cpp ran without speculation. For the same
warm workloads the installed cogni-ml MTP path cut total wall time
by roughly 15% relative to cogni-ml greedy on both prompts.
See `build/qwen4-audit-followup/current-{greedy,mtp}-1536.log`
and `llama-exact-1536-*.jsonl` in the same directory.

### Split-K router for resident greedy and native MTP

For one- and two-row batches the fused routed and shared logit projection
uses one 128-thread group per expert row. The four SIMD groups split the
input channels and use packed four-float loads. The two-row variant reuses
each loaded weight vector for both input rows. The projection feeds the
existing top-k selector. The FP32 summation order changes.

A Release ABBA/BAAB panel on the 64 GiB M2 Max used resident UD-IQ4_XS,
fast prefill with batch 1536, one warmup per arm and 64 generated IDs per
case. TG excludes the first generated ID. The panel was run separately
for greedy and native MTP.

| Fixture | Mode | Previous TG (tok/s) | Split-K TG (tok/s) | Pairs faster |
| --- | --- | ---: | ---: | ---: |
| Crystal, 1536 prompt IDs | Greedy | 45.63 | 46.74 | 3/4 |
| English prose, 88 prompt IDs | Greedy | 46.53 | 48.08 | 4/4 |
| Crystal, 1536 prompt IDs | MTP | 61.79 | 62.74 | 4/4 |
| English prose, 88 prompt IDs | MTP | 58.36 | 59.46 | 4/4 |

The 64-ID continuations matched for every arm. The CPU-reference MoE
spec covers separate token rows and a partial expert count using
nonzero offset views. The narrow router has separate W1 and W2
entry points. See `build/qwen4-neon-router-split/router-{greedy,mtp}.log`.

All 54 focused Release specs passed with Metal API and GPU Validation.
The same validation passed for the canonical W1536 fixture and for a
W1536 + W514 prompt crossing the sparse QSA cutoff during generation.
Greedy and MTP matched the baseline input IDs, output IDs and continuation
bytes on both fixtures. See `build/qwen4-neon-router-split/validation.log`.

### Blocked dense projection crossover on partial batches

The partial-batch threshold for blocked dense projections is 352 rows.
Between the previous threshold of 384 and the new one, 352 rows
already took the full-tile path. The changed dispatch covers 353–383
rows. Full tiles, including W2048, keep the same dispatch.

In a warm Release ABBA/BAAB sweep on the M2 Max, the blocked prefix
saved 23.5–35.2 ms per prompt in all 32 pairs across 353, 367, 369 and
383 input IDs on Crystal and prose fixtures. Median PP on the
383-ID Crystal prompt went from 589.0 to 557.9 ms. Prompt-final
logits matched bitwise in all 64 samples. The same projection
choice at 79 and 88 IDs was slower in the short-batch sweep.

The final dispatcher reproduced the 64 sweep digests in eight
full-graph Release replays with Metal API and GPU Validation enabled.
The projection spec additionally covers 351 and 353 rows against
its CPU reference. All 54 focused specs passed. See
`build/qwen4-neon-router-split/pp-band.log` and
`build/qwen4-neon-router-split/pp-band-parity.log`.

### Native draft shortlist and n-gram proposal replay

A fixed-trace replay sampled every live blk.40 proposal on four
128-ID continuations after the split-K router change. Prompt lengths
were 1536 for Crystal, 88 for English prose, 51 for Rust and 29
for Russian. A separate full Q6_K draft head agreed with the native
greedy head at every sampled position. The four native MTP
continuations matched a separate target-greedy run for all 512 IDs.

| Fixture | Scored proposals | Full head top-1 | Full head top-2 coverage | History only | History + first 4096 IDs | History + first 8192 IDs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Crystal | 66 | 61 | 65 | 61 | 61 | 61 |
| English prose | 75 | 51 | 58 | 34 | 44 | 49 |
| Rust | 64 | 63 | 64 | 45 | 56 | 59 |
| Russian | 71 | 55 | 62 | 22 | 27 | 29 |

The shortlist columns count target matches from the highest scoring
token in each subset. The leading ID spans are a heuristic for
common tokens. A corpus-frequency shortlist was outside this replay.
A global heuristic shortlist would lose 32 accepted proposals out of
276 even at the larger cutoff. On the Russian fixture the shortlist
would need a roughly 21% reduction in total time per round to break
even under the fixed-round model. The independently measured full
scored draft alone costs 2.62 ms of a roughly 32 ms target-plus-draft
round on Crystal.

The replay also ran the existing n-gram lookup on the already emitted
history plus the full-head draft token. With minimum n-gram length 6,
the draft token and first extension matched together on 20 of 22
Crystal attempts and 3 of 3 Rust attempts. There were zero attempts
on the two other fixtures. Matching contiguous extensions totalled
62 and 8 tokens, respectively, counting up to four extra tokens per
start. Starts can overlap, and those counts describe the existing
native schedule. They do not measure output throughput on a new
schedule.

The first extension is enough for a targeted W3 follow-up. It needs
an accepted-prefix verifier across GDN, QSA and PLE, and a paired
wall-time comparison on prompts outside this replay. Top-2 coverage
measures availability of the correct first proposal. A branching
verifier would have additional work and branch state. See
`build/qwen4-neon-router-split/oracle{,-greedy,-summary}.log`.

### Streamed narrow Q5_K projection replay

A second narrow Q5_K candidate reused dequantized weights across
activation rows and streamed the activation values instead of
holding a full block per row in registers. In the resident MTP
ABBA/BAAB panel it preserved all 64 output IDs on both fixtures and
was slower in all eight pairs. Median decode rate fell from 61.93
to 51.53 tok/s on Crystal and from 58.93 to 49.05 tok/s on prose.
The candidate stays out of the decoder. See
`build/qwen4-neon-router-split/q5-mtp.log`.

### GPU-resident target residuals for native MTP

The draft consumes the target graph's final residual directly in Metal.
Only the final residual at a target chunk boundary is copied, within
the draft command buffer. This removes the full shared capture arena
(64 MiB at W2048), host Float32 arrays, and their upload for the draft.
Embedding lookup and the full-vocabulary Q6_K draft head are unchanged.

A release ABBA/BAAB panel ran 96 output tokens per fixture, after one
warmup, on M2 Max with UD-IQ4_XS and W1536 fast prefill. All 96 IDs
matched on both fixtures in all eight runs. Median draft seed time
went from 92.31 to 75.72 ms on 1,536-token Crystal and from 8.94 to
4.52 ms on 88-token prose. One Crystal pair went in the other direction.
Median decode rates were 64.41 vs 64.18 and 57.63 vs 57.86 tok/s,
respectively. This panel did not establish a steady-state TG gain.
See `build/qwen4-resident-residual/comparison.log`.

Metal API and shader validation also matched the previous native MTP
outputs byte for byte on the 1,536-token Crystal fixture, the
2,050-token QSA cutoff fixture, and a 10-token prompt split into five
two-row chunks to exercise repeated carry-buffer reuse.

### Native MTP with one verified n-gram extension

A width-three prototype added one n-gram proposal when the current
native draft completed a matching suffix of length 6–8. The target
verified all emitted IDs, and the longest accepted input prefix
determined the live GDN bank, QSA cache cursor, and previous token IDs
for PLE. A third GDN bank added 62.81 MiB on first use. Width three
required an 11-row PLE ring: with ten rows, speculative position p+2
overwrites p−8, which the replacement at p+1 can still read after a
reject-both round. The ten-row negative control failed that regression
test and the 11-row case passed.

On M2 Max with UD-IQ4_XS and resident W1536 fast prefill, a release
ABBA/BAAB panel matched all 96 IDs per fixture across Crystal, prose,
Rust, and Russian. Crystal attempted W3 in 14 rounds per run. It
accepted both proposals 12 times and just the first twice. The other
three fixtures never enabled W3 in this continuation. Median Crystal
generation was 63.30 tok/s at native W2 and 63.39 tok/s with the extension.
A second ABBA with full generation warmup and 192 matched Crystal IDs
had 22 W3 rounds per run, of which 18 accepted both proposals. The
medians were 65.16 and 64.59 tok/s, with W3 behind in both matched pairs.

The 55 focused specs passed with Metal API and shader validation.
A forced-proposal replay on the 2,050-token QSA fixture exercised
all three prefix lengths and callback stops after two and three
outputs. Every checked prefix matched the reference IDs and
position. The acceptance counts from the earlier offline trace
predicted proposal coverage but did not predict wall-clock gain.
Keep native W2 in the decoder. Revisit W3 after measuring a lower
width-three verifier cost. The prototype patch and logs are in
`build/qwen4-mtp-ngram/`.

### Shared Q8_0 gate/up and SwiGLU in narrow decode

For the 2,048 × 512 Q8_0 shared expert at W1 and W2, one operator
reuses each activation load across gate and up, applies SwiGLU, and
writes the input for the existing down projection. Its 128-threadgroup
grid replaces two 32-threadgroup projection grids and the activation
dispatch. Each dot product keeps the original lane assignment and
reduction order. Wider batches and the Q5_K draft expert keep their
existing dispatch paths.

The isolated release comparison used the checked-in SwiGLU and real
operator dimensions with synthetic Q8_0 weights. Both widths matched
every output bit. Median GPU time for gate/up and SwiGLU was 77.4 to
31.5 µs at W1 and 89.4 to 39.0 µs at W2. These timings are for a single
host dispatch sequence per sample, with 16 samples per arm.

The resident W1536 fast-prefill ABBA/BAAB model panel matched all
96 continuation IDs on both fixtures, and the greedy panel matched
the logit digest across the entire continuation.

| Fixture | Greedy tok/s, base → fused | MTP tok/s, base → fused |
|---|---:|---:|
| 1,536-token Crystal | 45.31 → 46.83 | 62.97 → 64.54 |
| 88-token prose | 46.81 → 47.90 | 57.94 → 58.44 |

Crystal improved in both modes in all four matched pairs. Prose
improved in three of four greedy pairs and four of four MTP pairs.
See `build/qwen4-shared-fusion-next/{operator-release,comparison}.log`.

With Metal API and shader validation, the 2,050-token fixture passed
all seven reference output IDs in resident W2048 greedy and MTP.
The windowed W128 comparison matched all 16 prose IDs and the
continuation logit digest. All 54 focused specs passed. See
`build/qwen4-shared-fusion-next/{final-specs,final-validation}.log`.

### GPU Q5_K token lookup for the MTP draft

The resident draft reads rows from the existing 2,048-wide Q5_K
token embedding and applies embedding RMSNorm in one Metal threadgroup
per token. Each dispatch carries up to 64 validated IDs inline.
Other embedding formats keep the host lookup. With Metal API and
shader validation, the new operator matched the previous host
dequantization plus GPU normalization bit for bit at W1, W2, W3, and
W64, including nontrivial scales, minima, and row offsets.

A separate resident W1536 release ABBA/BAAB panel matched all 96
continuation IDs per fixture on Crystal, prose, Rust, and Russian.
Crystal median draft seed time fell from 91.57 to 63.03 ms, with a
15.80–30.30 ms saving in every matched pair. The prose median fell
from 5.87 to 4.91 ms. Generation and prefill rates varied across
the panel in both arms, so it does not establish a steady TG gain
or an isolated end-to-end TTFT gain. See
`build/qwen4-mtp-embedding/{operator,comparison}.log`.

The integrated Metal validation run also passed the 54 focused specs
and matched all seven reference IDs for native MTP on the 2,050-token
QSA fixture with W2048 prefill. See
`build/qwen4-shared-fusion-next/{final-specs,final-validation}.log`.

### Paired QSA projections and a narrow mHC epilogue

For one or two token rows, the Q8_0 QSA key and value projections
share the input loads and keep separate FP32 accumulators and outputs.
One 128-thread group covers four output channels of both projections.
The paired kernel preserves the per-lane dot and reduction order. Its
dispatch checks the tensor type, shape, and SIMD geometry.

For the Q8_0 8,192-by-260 mHC down-plus-injection projection, the four
split-K partitions retain the existing FP32 reduction. The final writer
divides all channels by four, applies SiLU to the 256 rank channels, and
writes the four scaled injection channels to their own view. The
projection and the epilogue use one dispatch. Wider batches and other
tensor formats use the general projection path.

The isolated Release operators matched every output bit at W1 and W2.
Metal API and GPU Validation also passed the operator comparison.
Median paired K/V time was 69.3 → 26.9 µs at W1 and 81.4 → 33.5 µs
at W2. Split-K plus mHC preparation took 14.5 → 11.6 µs at W1
and 15.6 → 13.4 µs at W2 in the same run. See
`build/qwen4-narrow-epilogues/operators-{release,validation}.log`.

The individual-arm Release ABBA/BAAB panel used one warmup per arm,
resident UD-IQ4_XS, W1536 fast prefill, and 96 generated IDs on the
64 GiB M2 Max. All continuation IDs and greedy logit digests matched.
Each row describes four matched pairs for a single change.

| Fixture | Mode | Paired K/V (tok/s) | mHC epilogue (tok/s) |
| --- | --- | ---: | ---: |
| Crystal, 1536 prompt IDs | Greedy | 47.52 → 48.15 | 48.16 → 49.05 |
| English prose, 88 prompt IDs | Greedy | 48.79 → 49.22 | 49.05 → 49.33 |
| Crystal, 1536 prompt IDs | Native MTP | 59.40 → 60.35 | 62.05 → 62.96 |
| English prose, 88 prompt IDs | Native MTP | 55.76 → 55.81 | 57.17 → 57.59 |

See `build/qwen4-narrow-epilogues/initial-{summary,greedy,mtp}.log`.
The baseline varies across blocks. Compare each candidate to its
adjacent control.

With K/V and mHC enabled together, the Crystal fixture used 1,536
prompt IDs and 128 generated IDs per run. Release wall timing covers
the 127 IDs after the first, with GPU timestamps and logit hashing
disabled during the timing panel.

| Mode | Baseline tok/s | Paired K/V and mHC tok/s | Pairs won |
| --- | ---: | ---: | ---: |
| Greedy | 46.78 | 47.67 | 4/4 |
| Native MTP | 63.78 | 65.36 | 2/4 |

All 128 IDs matched across both arms and both decode modes. The MTP
median moved up, with substantial variation between pairs. The
historical Ollama median on this prompt was 66.61 tok/s from the
same GGUF and output length, measured through its streaming server
in a separate session. See
`build/qwen4-narrow-epilogues/final-{summary,greedy,mtp}.log` and
`build/qwen4-engine-bench/ollama-1-w512-f16.jsonl`.

A separate FP32/FP16/FP16/FP32 KV panel on the same Crystal fixture
matched all 128 IDs in each of eight runs. Native MTP medians were
63.06 tok/s with FP32 and 60.48 tok/s with FP16. FP32 samples also
varied from 60.91 to 66.26 tok/s across the two blocks. This run
offers no TG reason to change the KV default. See
`build/qwen4-narrow-epilogues/kv-format-summary.log`.

With both Metal validators enabled, resident W2048 prefill on the
2,050-ID sparse cutoff fixture matched all seven reference IDs in
greedy and MTP. Windowed W128 on the 88-ID prose fixture matched all
16 continuation IDs and the greedy logit digest. The Release CLI
built successfully and all 54 focused specs passed under validation.
See `build/qwen4-narrow-epilogues/final-{validation,specs}.log`.

### Shared MoE down-plus-combine experiment

The NR4 shared down projection fused the routed sum, shared sigmoid
and final output. A first epilogue assigned every row of a SIMD group
to lane zero. It increased isolated W2 time from 42.1 to 59.2 µs.
Distributing the rows across the first four lanes per token cut
isolated W2 time from 38.3 to 31.7 µs in a separate matched run.
Both forms gave bitwise-identical outputs.

The 128-ID full-model panel matched continuation IDs and greedy
logit digests. On Crystal the distributed epilogue fell from 45.23
to 44.24 tok/s in greedy and won one of four greedy pairs.
Native MTP was 55.12 → 55.51 tok/s and won two of four pairs.
The experiment stays in
`build/qwen4-narrow-epilogues/rejected-moe.patch`, with the runs in
`operators-lanes.log` and `combined-{summary,greedy,mtp}.log`
in the same directory.

### Narrow Q5_K Mini-MMA experiment

Two FP32 Mini-MMA kernels shared weight dequantization across two or
three input rows by padding the input to one eight-row MMA fragment.
The operator test used eight real 2,048-by-12,288 Q5_K GDN input
projections from UD-IQ4_XS (132 MiB in total), a different deterministic
input per layer and row, and the production `simd_mv_q5k_f32` as the
control. Every arm traversed all eight layers in the same order, using
one command buffer per projection. This measures the operator under
rotation and does not reproduce the full decoder's command schedule.

Metal API and GPU Validation passed. Both Mini-MMA layouts agreed with
the control within `6.68e-6` maximum absolute error across 491,520
outputs per layout. The maximum absolute error across 360 sampled FP64
dot products was `4.74e-6`.

The Release measurement used three processes, each with four A/A
control pairs at each width and eight matched pairs per candidate.
Candidate minus control is the median paired difference in the sum of
the eight projection GPU intervals. Negative values favor Mini-MMA.

| Verify width | N×M×K tile | Paired delta (ms) | Candidate wins |
| --- | --- | ---: | ---: |
| 2 | 64×8×32 | +1.212 | 0/24 |
| 2 | 32×8×64 | +1.867 | 0/24 |
| 3 | 64×8×32 | −0.004 | 15/24 |
| 3 | 32×8×64 | +0.197 | 0/24 |

The A/A absolute delta was 0.041 ms median at W2 and 0.003 ms at W3,
with occasional deviations up to 0.386 and 0.223 ms, respectively.
Neither layout advanced to a full-model test. W2 regressed across
both run orders and W3 offered no actionable gain. The benchmark
source, validation, and timings are in
`build/qwen4-q5k-mini-mma-54ac7e75/`.

### Resident MoE bindings during MTP

Each target advance used to validate and bind eight MoE tensors per
layer before encoding. The resident graph now keeps the resulting views
per layer after the first successful bind. The views borrow the existing
backbone buffer. The staged graph still binds weights within the active
layer window.

An isolated Release A/B changed only the resident target MoE binding.
Both arms used the same model, width-1536 prefill and native MTP. The
1,536-token Crystal prompt and 88-token prose prompt each generated 96
IDs per run. Every output ID matched. Across ABBA and BAAB the cache
reduced generation wall time outside command waits by 24.6–41.5 ms in
all eight adjacent pairs (median 36.2 ms). The largest A/A difference for
that interval was 4.9 ms across four control pairs. Total generation wall
time fell in six of eight pairs (median 46.9 ms), with GPU time changing by
up to 104.1 ms between runs. The outside-wait interval is the primary
measurement of this host-side change. The benchmark logs are under
`build/qwen4-tg-prebind/`.

With the cache installed, Metal API and GPU validation passed all 54
Qwen4 specs. Resident greedy and MTP matched the seven expected IDs
across the QSA sparse boundary. The windowed width-128 smoke matched the
previous logit digest and all 16 output IDs.

### Host time after resident MoE binding reuse

Two warm Release runs of the 1,536-token Crystal prompt with 128
generated IDs attributed 68.1–69.5 ms of generation to the host portion
of `MappedWeights#encode` across draft and target. The 132 command
buffers added 61.6–64.7 ms inside submission and wait outside their GPU
timestamps. The measured PLE gather, PLE dequantization and target token
embedding together took 2.3–2.4 ms. The profiling toggle preserved all
output IDs. These runs characterize warm decode on this checkpoint,
without measuring cold PLE reads. See `build/qwen4-tg-prebind/host-1.log`.

### Encode the resident target while the MTP draft runs

The W2 round submits the scored draft command, then encodes the target
while the GPU runs the draft. The candidate ID determines the target's
embedding and PLE inputs. The host waits for the draft and fills those
inputs before submitting the target. This order also protects the
target residual rows that the draft borrows. The round still submits two
commands and uses the same Metal buffers. If target preparation fails,
the target command is discarded, the submitted draft is drained, and
the decoder rejects further generation on that session.
The result applies to serialized decoder calls, including close.

On the 64 GiB M2 Max with AC power, a single Release binary compared
serial and overlapping scheduling on the same resident UD-IQ4_XS
checkpoint. Each arm generated 64 IDs after fast W1536 prefill. The
wall-time series disabled both Metal validators and timeline capture.
All continuations matched across the A/A, ABBA, and BAAB blocks.

| Fixture | Serial TG | Overlapped TG | Paired TG wall savings, median [range] |
| --- | ---: | ---: | ---: |
| 1,536-token Crystal source | 68.73 tok/s | 69.95 tok/s | 16.91 ms [11.75–23.59] |
| 88-token prose | 65.52 tok/s | 66.51 tok/s | 9.56 ms [9.00–19.46] |

Overlap won all eight pairs. The largest absolute A/A wall difference
was 8.23 ms on Crystal and 1.24 ms on prose. The boundary of the TG
interval is the first and last emitted tokens, so the rate counts 63
tokens. See `build/qwen4-mtp-overlap/wall-aa.log`, `wall-abba.log`, and
`wall-baab.log` in the same directory.

A separate Release ABBA trace measured the cumulative host interval
from completion of the draft wait to the start of target submission.
The median dropped from 25.92 to 1.66 ms on Crystal over 34 pairs of
commands, and from 18.69 to 4.07 ms on prose over 36 pairs. The
instrumented GPU intervals varied between runs. See
`build/qwen4-mtp-overlap/timeline-abba.log` for the trace.

Under Metal API and GPU validation, the 54 Qwen4 specs passed and the
serial and overlapping paths emitted the same 24 IDs per fixture. A
stop after the second emitted token matched the serial path. An
injected failure before reading the GPU candidate completed exactly the
submitted draft command and rejected subsequent use of the decoder.
See `build/qwen4-mtp-overlap/specs.log`, `timeline-validation.log`,
`early-stop.log`, and `fault.log`.

The 2,050-token sparse-boundary fixture matched the seven expected
continuation IDs in greedy, serial MTP, and overlapped MTP. Release
used W2048 prefill. The full validation run used W512 because the
instrumented W2048 MTP baseline hit Metal's interactivity watchdog
before it emitted a result. See `boundary-wide-summary.log` and
`boundary-w512-summary.log` in the same directory.
Windowed W128 also matched its previous logit digest and all 16
continuation IDs under both validators. See `windowed-greedy.log`.

### Four-state-row scan at W2048

The prepared GDN delta scan now assigns four adjacent value-state rows
to each SIMD group on full 2,048-token chunks. The four rows share the
query, key, beta, and decay loads. Each row keeps its own FP32 state
and its original reduction order. The 64-thread dispatch uses two
32-lane SIMD groups per threadgroup. The existing dispatch handles
other widths, speculative verification, and devices without the
required SIMD geometry. The optimization reuses the same buffers.

On the M2 Max connected to AC power, synthetic W2048 geometry sweeps
put the original scan near 4.5 ms per layer and the selected geometry
near 3.46 ms. In the warmed full-model UD-IQ4_XS comparison on the
2,048-token fixture, the medians of the four paired runs were 2,142.32
and 2,114.38 ms wall (956.0 and 968.6 tokens/s), and 2,112.42 and
2,085.48 ms GPU. All four pairs improved in both measures. The
largest A/A difference was 3.55 ms wall and 0.92 ms GPU. All runs
matched the full logit digest and emitted ID 198. See
`build/qwen4-wy-gpu/exact-geometry.log` and
`build/qwen4-wy-gpu/production-canonical.log`.

Both Metal validators passed the 54 Qwen4 specs and an isolated
comparison of the production W2048 kernel against the one-row scan.
The isolated test compared all output values and all state values
bitwise, using a nonzero initial state and the real convolution
offset. See `build/qwen4-wy-gpu/specs.log` and
`build/qwen4-wy-gpu/exact-production-validation.log`.

A second 2,048-token fixture improved in all four wall/GPU pairs and
matched its full logit digest. The 2,050-token fixture used the new
scan on its full chunk and matched the old scan's logits and all seven
continuation IDs across the QSA sparse cutoff. See
`build/qwen4-wy-gpu/production-holdout.log` and
`build/qwen4-wy-gpu/production-sparse.log`.

### W2048 FP32 WY prototype

The isolated Release probe used 32-token chunks, 16 query/key heads,
and 32 value/state heads of width 128. It prepared the triangular
factors and formed W and U in parallel across chunks and heads. A
persistent FP32 MMA kernel applied the chunks in order, retained the
state in SIMD matrices, and wrote the final state once. Decay
transport used products over each interval and required no prefix
division. At W2048, the factor and W/U buffers used 88.5 MiB combined.

| Variant | Scan reference | Full WY | Factor preparation | W/U | State and output |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial factors and persistent state | 4.45 ms | 17.14 ms | 5.90 ms | 0.59 ms | 10.55 ms |
| SIMD matrix factors and persistent state | 3.45 ms | 13.02 ms | 1.94 ms | 0.58 ms | 10.45 ms |
| SIMD matrix factors and shared W/Q tiles, eight SIMD groups | 3.45 ms | 12.99 ms | 1.93 ms | 0.58 ms | 10.22 ms |

Times are M2 Max GPU medians for one synthetic W2048 layer with a
nonzero initial state and normal decay. Full-pass ABBA and isolated
stage timestamps come from separate commands. The first row used the
original scan, and the other rows used the four-state-row scan. Shared
W/Q tiles with one, two, and four SIMD groups took 35.13, 16.19,
and 14.31 ms end to end, respectively. The 18-case correctness sweep
covered W32, W64, and W2048, zero and nonzero initial state, and normal,
zero, and near-unit decay. The largest absolute differences against the
scan were 1.05e-7 for output and 1.73e-6 for final state. Both paths were
bitwise repeatable in the A/A test.

The runtime uses the four-state-row scan. The measured 32-token WY
geometry spends more time applying the state and output matrices alone
than the complete scan takes. See `build/qwen4-wy-gpu/wy-v1.log`,
`wy-fast.log`, `wy-tiled-1.log`, `wy-tiled-2.log`, `wy-tiled-4.log`, and
`wy-tiled-8-full.log` in the same directory.

## Long-context QSA

The raw FP32 index projection is retained for the last two compression groups
per layer. Completed groups keep their normalized FP32 keys. Prefill pools
read the projected batch directly and read older members of the first pool
from the raw tail before appending to it. Pool membership follows the cache
slot and pooled RoPE still uses the first token's original position.

On Qwen4 the raw tail is eight rows per layer, or 40 KiB over ten layers.
This replaces 1.25 GiB of raw-key capacity at 256 Ki positions. The tail also
preserves the raw rows needed to rebuild a pool after up to two speculative
rows are discarded. The Metal attention fixtures exercise FP16 and FP32 KV,
a batched prefix longer than the tail, and rejection across a pool boundary.
This change preserves the existing 2,056-position decoder limit.

### Batched sparse QSA through 8,192 positions

Greedy Metal sessions configured above 2,056 positions use a tiled sparse
QSA path. It keeps the full prefill width for the weight projections and
processes sparse attention in groups of up to 32 causal queries. It skips
the dense path as soon as the number of completed pools exceeds top-k.
CPU reference and native MTP sessions retain the 2,056-position limit.

Each query scores only its completed index pools in FP32 with the same
head and dimension accumulation order as the scalar selector. A radix
threshold replaces quadratic ranking. Equal scores prefer lower pool IDs
and selected pools are emitted in sequence order followed by the incomplete
group. Sparse attention shares each gathered KV tile among the eight query
heads and merges split softmax accumulators. The merge changes rounding
order relative to the sequential attention kernel. The score and selected-ID
scratch are bounded by 32 queries even when model prefill uses W2048.

On a 64 GiB M2 Max, all 55 Qwen4 specs passed under Metal API and GPU
validation. The selector test checks exact IDs across multiple tiles,
signed-zero ties and future-pool exclusion. The attention fixture compares
every output row against independently computed CPU and legacy Metal
outputs for both FP16 and FP32 KV. It crosses the cutoff mid-batch and
runs two full sparse tiles followed by a tail.

Release runs used the original UD-IQ4_XS model, resident weights, FP16 KV
and W2048 fast prefill. Against llama.cpp `7258196bf3df` with the same
tokenized Crystal source, greedy continuations matched on all eight
available IDs for 4,096 input tokens and on the seven IDs returned by both
engines for 8,185 input tokens. cogni-ml generated its eighth token at the
8,192-position boundary. These runs establish a correctness checkpoint.
Index scoring still scans all available pools per query, and KV remains
in Metal memory.

### Exact four-way radix selection

The legacy quadratic selector rejects long sparse output requests before
updating the cache. The batched selector uses four radix buckets per pass,
with SIMD reductions for the histogram and SIMD prefix sums to emit selected
IDs in sequence order. It preserves the lower-ID tie break and the causal
tail. The Metal path checks the SIMD width before updating the cache.

An isolated paired Release benchmark on the M2 Max used 65,536 FP32 pooled
keys (262,144 positions). Median times below are per layer. The fixture
compared the selected token lists on every row against the binary radix
kernel and checked the first and last rows against a CPU sort.

| Query rows | Score | Binary selection | Four-way selection | KV context, before merge |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1.12 ms | 3.72 ms | 1.62 ms | 0.08 ms |
| 32 | 31.51 ms | 4.09 ms | 1.83 ms | 1.02 ms |

At W32, scoring is the largest measured operator. At W1, selection still
takes longer than scoring. The operator benchmark uses synthetic keys and
does not extend the full-model context limit beyond 8,192 positions.

All 57 Qwen4 specs passed under Metal API and GPU validation, including
signed-zero cutoff ties spanning tiles and a 65,536-pool selector fixture.
The same Release GGUF checks reproduced all eight common greedy continuation
IDs at 4,096 input positions and all seven at 8,185 positions.

### Exact tiled index scoring

The native four-head, 128-dimensional index scorer shares 16 pooled keys
among 16 causal query rows. It transposes a padded FP32 key tile in
threadgroup memory and computes four head dot products in parallel. Each
head keeps its original accumulation order, and the final ReLU, head sum,
and scale are unchanged. Other index shapes use the generic sparse scorer.

Synthetic paired Release medians on the M2 Max, per QSA layer:

| Positions | Query rows | Generic | Tiled |
| ---: | ---: | ---: | ---: |
| 32,768 | 1 | 0.414 ms | 0.083 ms |
| 32,768 | 32 | 4.622 ms | 0.144 ms |
| 262,144 | 1 | 1.732 ms | 0.247 ms |
| 262,144 | 32 | 31.264 ms | 0.846 ms |

The score buffers, including untouched future pools, matched bit for bit.
All 58 Qwen4 specs passed under Metal API and GPU validation. The tiled
score spec includes partial query and key tiles with a changing causal
pool count. With the same UD-IQ4_XS weights, W2048, and FP16 KV, the old
and new scorers emitted identical IDs and bytes for the 4,096- and
8,185-token code prompts and the 8,144-token retrieval prompt. This
benchmark measures scoring in isolation. It leaves the cost of exact
selection and gathered attention in the full sparse path.

### Greedy Metal through 32,768 positions

The greedy Metal graph admits up to 32,768 positions. In a Release run
on the 64 GiB M2 Max with resident UD-IQ4_XS weights, W2048 prefill, and
FP16 KV, the tokenizer matched llama.cpp on all 32,721 prompt IDs. The
model evaluated the final context position and emitted all 48 requested
IDs. Both engines recovered `Q4-LARK-7319` from position 16,359. They
matched for the first 39 generated IDs and diverged after reproducing the
answer. The standalone Cogni CLI took 61.71 s including startup and
finished with a maximum process RSS of 517 MiB. RSS does not include all
Metal allocations. An instrumented run measured 20.22 GiB allocated by
Metal immediately after prefill.

A second boundary run used 32,761 tokens from the Qwen4 Crystal sources
and eight generated tokens. Cogni and llama.cpp matched on every input
and output ID. Both used W2048 and FP16 KV. The standalone Cogni process
took 48.59 s, while the llama.cpp request to a loaded server took
38.62 s. The elapsed times include different startup costs.

The 32,769-position request and 32,768-position requests without the
Metal graph or with MTP were rejected by the CLI. At 32,768 positions,
the ten FP16 K/V caches use 640 MiB and their FP32 pooled index keys use
40 MiB, excluding the raw-key ring and per-layer workspace. These
measurements apply to the resident run on the 64 GiB machine.

An earlier 8,144-token retrieval fixture also recovered the answer in
both engines. At the first divergence (output token 15), the best and
runner-up IDs were `25` and `13` in Cogni, separated by 1.804 logits, and
`9707` and `13` in llama.cpp, separated by 1.220 logits as derived from
log probabilities. The two winning IDs were separated by 2.505 logits
in Cogni and 1.228 in llama.cpp. The original and tiled scorers emitted
the same continuation in Cogni. The source of the cross-engine logit
difference is undetermined.

### Parallel exact sparse selection for long single queries

The W1 sparse path uses four byte-radix passes from 6,144 completed
pools (24,576 positions at the checkpoint's compression ratio). Each pass
builds independent histograms over 1,024-pool tiles. A reduction chooses
the next byte of the cutoff and retains the rank within its bin. The final
count and scatter passes resolve ties by earlier pool ID and emit selected
tokens in causal order, followed by the unfinished pool. Shorter W1
queries and multirow tiles keep the existing selector.

The radix scratch is reused by the gathered-attention pass. It needs
64 KiB plus 8 bytes at 256K positions. In a Release A/B on the M2 Max,
the old and new selectors used the same input scores and compared every
output ID with CPU sorting. The ranges are medians for three score
distributions (continuous scores, repeated scores, and signed-zero ties).
The test includes partial final tiles and unfinished pools.

| Positions | Previous W1 | Parallel W1 |
| ---: | ---: | ---: |
| 24,576 | 0.160–0.172 ms | 0.088–0.109 ms |
| 32,766 | 0.206–0.222 ms | 0.082–0.112 ms |
| 131,073 | 0.775–0.832 ms | 0.108–0.132 ms |
| 262,143 | 1.534–1.618 ms | 0.145–0.157 ms |

These times measure selection for a single layer. The 128K and 256K
cases use synthetic scores. The earlier screening run was near parity at 16K
and slower at 8K, so the threshold leaves both ranges on the existing
path. In the resident UD-IQ4_XS retrieval run at the 32,768-position
limit, all 32,721 prompt IDs, all 48 generated IDs, and all 209 output
bytes matched the previous Cogni build. It again recovered
`Q4-LARK-7319`. The Qwen4 suite passed all 59 examples with Metal API
and Shader Validation enabled.

Repeating the synthetic comparison in fresh ascending and descending
size sweeps exposed a first-block timing effect. At 24,576 positions,
the continuous-score case took 0.509/0.247 ms (old/new) when run first
and 0.170/0.088 ms when run last. At 32,766 positions the sweeps agreed
at 0.206–0.222 ms old and 0.082–0.112 ms new. Every selected token ID
still matched CPU sorting. The table combines medians from both size
orders, using only the sweep where each boundary size ran last. These
are standalone command measurements.
The 6,144-pool dispatch threshold remains in place.

### Long-context diagnostics

The 8,144-token retrieval probe forced the same first 14 continuation
IDs in two builds of `6da10e95`. Both used resident weights, W2048 fast
prefill, and FP16 attention K/V. The second build rounded raw and pooled
index keys to FP16 at the storage boundaries, including the batched
input to pooling. Both built the same 8,144 prompt IDs and selected token
`25` at output position 15. Its logit advantage over llama.cpp's `9707`
increased from 2.5054 to 3.7059. This rules out index-cache storage
precision alone as a sufficient explanation for llama.cpp's choice on
this prefix. The probe measures final logits. Per-layer pool-set
overlap remains unmeasured.

A Release timing run at `a5f490f0` used the 32,721-token retrieval
fixture, resident UD-IQ4_XS, W2048 fast prefill, and FP16 K/V. All 48
greedy continuation IDs matched the saved Cogni result. Prefill through
the first logits took 48.258 s, including the first command's wait. The
16 command buffers reported 45.382 s of total GPU time. The entire
process took 50.17 s. The last full W2048 chunk (base position 28,672)
took 2.963 s wall and 2.936 s GPU, or 691 tok/s wall. The final partial
chunk of 2,001 rows took 3.084 s wall and 3.056 s GPU. These are internal
Cogni intervals on the 64 GiB M2 Max. The partial chunk uses different
dense, GDN delta, and MoE down kernels because their wide paths have
exact-width gates. This timing leaves their individual costs unresolved.

A separate timestamped replay used the same FP16 K/V, prompt, and
W2048 chunk at base position 28,672. It split the sparse attention at
block 3 across Metal compute encoders, with 64 samples per phase in one
command buffer. All 48 continuation IDs matched the uninstrumented run.

| Block 3 sparse attention phase | GPU time over 64 tiles |
| --- | ---: |
| Prepare and store cache rows | 13.261 ms |
| Score index pools | 6.787 ms |
| Select pools | 13.489 ms |
| Read selected K/V, run attention, and merge | 61.125 ms |

Attention over selected K/V took 64.6% of the four measured phases.
The instrumented command reported 2.897 s GPU time, compared with
2.936 s in the uninstrumented run. The phase timings include the
separate compute passes and describe this one layer and prompt.

### Greedy capacity at 128K and 256K

A Release capacity build based on `973eb88d` ran the native UD-IQ4_XS
checkpoint on a 64 GiB M2 Max with resident weights, W2048 fast prefill,
FP16 K/V, FP32 index pools, and up to 48 new tokens. Prompts were supplied
as files; both contained one marked record among repeated filler records.

| Context capacity | Prompt IDs | Generated IDs | Whole process | Peak process footprint |
| ---: | ---: | ---: | ---: | ---: |
| 131,072 | 128,678 | 46 | 221.17 s | 3.34 GiB |
| 262,144 | 259,318 | 48 | 553.45 s | 6.00 GiB |

Both outputs contained `Q4-LARK-7319` on its own line. At 128K the
model emitted a stop token. At 256K the code appeared inside the
thinking section and the token budget ended at its closing marker.
This establishes single-record retrieval on these fixtures. Process
footprint comes from `/usr/bin/time -l` and does not include total
Metal allocations. The command reported zero process swaps in both runs.
Raw fixtures, output, and timings are in `build/qwen4-long-context/`.

### Greedy session snapshots

The Metal CLI accepts `--save-session FILE` at the prompt boundary and
`--load-session FILE` in a fresh process. Use the same Qwen4 checkpoint,
context capacity, prefill width, and graph settings. A load can also
append a separately tokenized prompt suffix through `--prompt-file`.
The format stores the position, PLE token history, exact next-token
logits, used K/V and pooled index keys, raw index-key ring, recurrent
and convolution state, and the active PLE convolution rows. MTP
sessions have their own draft state and are outside this format.

Version 2 checks the layout version, the two opened shards' size and
nanosecond modification time, the decoder configuration, and payload
length. It reads no checkpoint or payload checksum. A shard replacement
or timestamp change may require regenerating the cache. Same-size
payload corruption can remain undetected. If loading fails, discard
the cache and replay the original session. If GPU state may have been
partially loaded, the decoder rejects further use.

A synced temporary file is published under an unused filename. Private
buffers stream through a reusable 16 MiB Shared buffer. Publication has
not been qualified for sudden power loss. A cache layout change requires
a format version bump.

Use `--session-journal DIR` to checkpoint a greedy session after prefill
and again after generation. Start with a new directory path and a prompt,
or resume an existing journal with an optional prompt suffix. The journal
consumes the last emitted non-stop token so resuming starts at the next
token. Reserve one more position than for the single-file CLI. An existing
version 2 snapshot can seed a new journal via `--load-session FILE`.

Each checkpoint publishes an immutable segment named by the previous
committed position. It appends K/V rows and completed index pools, plus
the current logits and recurrent state. Restore checks segment continuity,
loads the K/V and pools from each segment, and loads the mutable state
from the last one. A failed append leaves the earlier segments available.
Keep the directory together. The format retains roughly 64 MiB of mutable
state per checkpoint on disk, so it is intended for prefill and generation
boundaries. Restore still loads all K/V into Metal storage. If a journal
cannot be loaded, discard it and replay the original session.

On the M2 Max, a Release run imported the 128,678-token FP16 snapshot
below. In that process, two full saves of the extended session wrote
2.67 GiB each in 1,411.1 and 1,799.9 ms. The journal wrote its initial
2.67 GiB in 1,168.9 ms, then appended three prefill tokens in 47.5 ms
and one decode token in 39.3 ms. Each append wrote about 64 MiB, including
the new state. Restoring the journal took 621.7 ms and reproduced the
current logits and all five subsequent logit arrays bit for bit. These
are phase timings from one run, excluding model startup and inference.
The 2,057-position fixture also matched bit for bit under both Metal
validators across the sparse cutoff. It rejected a missing middle segment
and a truncated final segment. A separate CLI run in two fresh processes
reproduced the eight IDs and output bytes of one uninterrupted process.
Raw logs are in `build/qwen4-journal/run.DOdwbE6x/`.

On the 128K fixture above, the 128,678-token prefill produced a
2.7 GiB snapshot. Loading a version 2 snapshot in a fresh process and
running generation took 6.43 s combined. All 46 IDs and all 136 output
bytes matched the earlier no-snapshot run. This includes model startup
and generation. The earlier hash-based prototype took 21.72 s for the
same operation in a separate run, not a paired timing series. Raw logs
are in `build/qwen4-snapshot/niah128-v2.7eyPp7sw/`.

At 256K, a Release replay at `4b501604` used 259,318 prompt IDs and
a 128-token generation budget. The model emitted `Q4-LARK-7319`
after its thinking section and stopped after 58 IDs. Saving and
generating took 470.17 s including startup and prefill. A fresh
process loaded the 5,709,982,792-byte snapshot and reproduced all
58 generated IDs and 206 continuation bytes in 12.60 s including
startup and generation. Both processes reported zero process swaps.
This is a single-record retrieval fixture. Logs are in
`build/qwen4-snapshot/niah256-v2.xGhUeSyZ/`.

At 4,097 tokens under both Metal validators, version 2 restored the
initial logits and all eight subsequent logit arrays bit for bit.
Zeroing K/V, pooled index keys, PLE history, or GDN state independently
changed all eight arrays. Zeroing the raw index ring changed the newly
completed pool in all ten layers. Removing the last byte was rejected
and the partly restored decoder rejected further use.

The 128K continuation trace contains 45 decode steps across ten QSA
layers. Median adjacent-step Jaccard overlap was 0.479. A simulated
256 MiB LRU keyed by layer and pool had a cold first step with 5,120
misses. Across the following steps it hit 87.8%, with 551 median misses
and 1,114 p95 misses per step. At 8 KiB per pool, p95 corresponds to
8.70 MiB, before filesystem page rounding or read coalescing. Increasing
the simulated LRU to 512 MiB did not improve this trace. This experiment
measures selected IDs and simulated cache occupancy. The CLI restores
K/V to Metal storage and does not issue per-pool SSD reads. A read-only
replay of the trace on freshly packed 8 KiB FP16 pools with `F_NOCACHE`
measured 11.89 ms median and 27.05 ms p95 at 16 read workers. The cold
first step took 88 ms. Packing was sequential; the replay coalesced
adjacent extents per layer and excluded Metal upload. The numbers are
specific to one trace, the immediately written file, and the Python
reader. Keep sequential restore as the session path for this context
range. See `build/qwen4-snapshot/niah128.6zKSXcPj/` for the raw trace
and replay logs.

### Causal SSD prefetch replay

A Release trace at `54935644` recorded the selected pools and FP32
index scores at all ten QSA layers for 45 and 57 greedy decode steps
after restoring the 128,678- and 259,318-token retrieval sessions. The
restored runs reproduced all 46 and 58 generated IDs respectively.
Each replay used the same 256 MiB LRU simulated over actual demands.
Only completed pools already present on disk required an SSD read.

The candidate predictors use the previous token's near-cutoff pools
in the same layer, the current token's selection from the preceding
QSA layer, or the two signals together. They spend the read budget on
pools outside the LRU. The combined predictor prioritizes near-cutoff
pools that the preceding layer selected. On the held-out ends of the
two traces (23 and 29 decode steps), a 16-pool budget across each
request predicted 4.2% and 3.6% of required SSD misses. A 64-pool
budget predicted 11.3% and 11.1%, at roughly 154% and 140% extra
logical read volume. These figures describe prediction quality for
two continuations of a single retrieval prompt pattern.

The replays read the packed 8 KiB FP16 pools from the internal SSD
with eight workers and `F_NOCACHE`. The demand-only control, the causal
predictors, a random-read control, and an oracle share the same
demand schedule. The oracle sees the exact misses early and bounds
what the synthetic lead can hide. Predictions do not alter the
set of K/V pools required by attention. The replay precomputes
prediction and cache lookup, excludes Metal stages, and models the
lead time on the host. The result cannot establish an end-to-end
prefill or generation speedup.

The table reports the median across passes of the per-token p50 and
p95 residual I/O delay, summed across ten layer deadlines. The matched
passes used a 3.7 ms lead per request and a native monotonic spin timer
after the initial sleep-based passes showed timer drift. The table's
median cumulative timer overshoot stayed below 0.05 ms per token in all
cases. Residual delay includes draining any outstanding speculative reads
before continuing to the following layer. At each length, the retained
series had five demand-only passes, four combined 64-pool passes, two
passes each for the combined 16-pool and random controls, and one oracle
pass. Order varied across passes.

| Context | Reader | p50 / p95 residual (ms/token) | Extra logical read volume |
| --- | --- | ---: | ---: |
| 128K | Demand only | 3.50 / 5.60 | 0% |
| 128K | Combined, 16 pools | 3.54 / 5.60 | 37% |
| 128K | Combined, 64 pools | 3.67 / 5.44 | 154% |
| 128K | Random, 64 pools | 4.35 / 6.00 | 165% |
| 128K | Oracle, one pass | 0.46 / 0.77 | 0% |
| 256K | Demand only | 13.75 / 27.35 | 0% |
| 256K | Combined, 16 pools | 13.52 / 26.38 | 34% |
| 256K | Combined, 64 pools | 12.81 / 25.90 | 140% |
| 256K | Random, 64 pools | 14.58 / 27.82 | 151% |
| 256K | Oracle, one pass | 2.05 / 9.02 | 0% |

At 128K neither causal budget improved the median. At 256K the
64-pool plan saved 0.94 ms at p50 and 1.45 ms at p95 over demand-only
I/O while issuing 2.40x total logical read volume. It made 11.1% of the
required misses ready by the deadline. Its per-pass p50 ranged from
12.55 to 13.00 ms, versus 13.37 to 13.96 ms for demand-only I/O. At
16 workers, the demand-only
median fell to 11.90 ms and the 64-pool prefetch median to 11.25 ms.
An 8 ms lead at eight workers saved 0.70 ms at p50 with the causal
predictor. The oracle with the same lead reduced p50 to 0.54 ms in
one pass, showing the potential of more accurate early selection.
Today the Qwen4 selector feeds attention inside one Metal encoder.
Exact SSD reads would add a selector-to-staging dependency. Keep
incremental persistence and resident decode as the current path. Logs
and the scratch harness are in `build/qwen4-ssd-prefetch/`.

### SSD reads for a late W2048 prefill chunk

A Release probe at `abe0cf79` on the M2 Max restored a 128,678-token
retrieval session, warmed one token, and encoded a 2,048-token Crystal
suffix with FP16 K/V. The probe recorded each row's 512 complete pool
IDs in all ten QSA layers. The captured IDs were unique and causal
per row, and each selected pool contained all four of its token IDs.
The trace and uninstrumented control matched the last prefill logits
and four subsequent teacher-forced logit vectors bitwise. The resident
control took 3,056 ms wall and 2,826 ms in one Metal command buffer.

The selected historical pools occupied 1,164 MiB of a 2,513 MiB packed
FP16 snapshot. The I/O replay excluded the current chunk and the
incomplete prefix pool. It used eight workers with `F_NOCACHE`,
reads up to 1 MiB, and a 256 MiB reuse budget within each layer.
The coalesced variants read through gaps of up to three pools. The
figures are medians of four passes with reversed ordering.

| I/O plan | Read volume (MiB) | Read calls | Read time (ms) |
| --- | ---: | ---: | ---: |
| W256 groups, exact extents | 1,164 | 89,196 | 3,919 |
| W256 groups, coalesced | 1,393 | 43,076 | 2,108 |
| W512 groups, coalesced | 1,437 | 30,191 | 1,603 |
| W2048 groups, coalesced | 1,534 | 14,266 | 857 |
| Full historical K/V, layer order | 2,513 | 2,520 | 387 |

The replay checked extent coverage and verified every read byte against
the packed source in a separate pass. For this fixture the sequential
plan read 2.16x as many bytes as exact W256 and took 9.9% as long.
Its read offsets are known before the layer's query scores exist.
At Claude's suggestion, a native `pread` reader replayed the exact
and full-history tapes with reusable scratch and worker caps of 8, 32,
and 64. It cut the exact W256 time to 2,631–2,888 ms. Full-history
reads stayed at 389–391 ms, at least 6.7x faster than exact W256.
This rules out the Python harness as the main cause of the gap.

In a separate ABBA test, an independent reader scanned an APFS clone
with `F_NOCACHE` during the resident chunk. It finished the ten layers
in 406–414 ms, with individual reads of one layer taking 39–44 ms.
The reader-on Metal times were 2,840–2,877 ms, versus 2,839–2,842 ms
for the reader-off controls. All four logit dumps matched the reference.
The GPU still used its resident K/V. In a separate timestamp run,
the three GDN layers between successive QSA layers took 152.3–153.3 ms
as a group across all nine gaps. The five logit vectors matched the
resident reference bitwise. The measured GDN work alone exceeded the
longest observed 44 ms layer read by more than 108 ms. This made a
single reusable layer buffer a candidate for the integrated run below.

That buffer would hold about 251 MiB of historical K/V at this position
before tail and index storage. The attention kernel binds separate K and
V planes, so refill should use the native Q4SS planes. The replay tape
interleaves K and V by pool. Keep each layer's new K/V across refill for
the next chunk and incremental snapshot writes. An integrated test
should compare startup latency, PP, peak allocations, and continuation
logits after a second chunk against full restore. Inject a short read
to check that waiters complete and tentative session state is rejected.
The I/O measurements cover this chunk and SSD. The harness, pool tape,
and logs are under `build/qwen4-ssd-prefill/`.

For W1 decode, the existing held-out traces also measure the candidates
that can be certified before the last two byte-radix passes. Comparing
the upper 16 bits of order-preserving FP32 score keys with the final
cutoff prefix identified 8,296 of 8,902 simulated SSD misses at 128K
and 11,474 of 12,265 at 256K. Equal-prefix scores still depend on the
remaining passes. The whole exact selector on synthetic W1 inputs
takes 0.108–0.157 ms per layer at these sizes. An early handoff can
overlap at most that much selector time before paying for an added
scatter and notification. Coverage alone therefore gives little
reason to split the decoder at that boundary. No early I/O was issued
in this analysis.

### Integrated SSD K/V prefill handoff

An experimental overlay at `c87e3278` ran both paths on the M2 Max
with the same UD-IQ4_XS weights, a 128,678-token Q4SS v2 session, FP16
K/V, and the FP32 sparse index. It appended two distinct 2,048-token
Crystal chunks and advanced one teacher-forced token. The streamed
path read the original K/V planes directly into one 264 MiB Shared
Metal buffer, reused it across the ten QSA layers, and retained new
K/V in 80 MiB of per-layer suffix storage. One layer's `pread` ran
while the preceding GDN group was in flight. Each QSA command was
submitted after its exact read succeeded.

| Release ABBA measurement | Resident restore | SSD layer buffer |
| --- | ---: | ---: |
| Restore call, excluding model open | 490–492 ms | 36–38 ms |
| First W2048 wall time in process | 5.94–6.48 s | 7.12–9.37 s |
| Second W2048 wall time | 2.827–2.830 s | 2.859–2.861 s |
| Second W2048 throughput | 724 tok/s | 716 tok/s |
| Maximum sampled Metal allocations | 22.33 GiB | 20.09 GiB |
| Next teacher-forced token wall time | 21.8–22.0 ms | 87.6–387.4 ms |

The second chunk read 2,513 MiB of historical K/V in each streamed
arm. Native and Metal timestamps overlapped for 72 of 75 ms and 370
of 373 ms of cumulative read time, respectively. The 75 ms result is
consistent with the OS serving data cached by the preceding buffered
restore. `F_NOCACHE` can still hit already cached pages. The streamed
graph submitted 20 commands per chunk versus one for resident.

At Claude's suggestion, two more Release streamed arms each used a
fresh APFS clone to avoid that cached snapshot. The second chunk took
2.851 and 2.862 s wall despite 402 ms of cumulative read time in both
runs. About 399 ms (99%) of each read total overlapped GPU execution.
System-wide drive read counters advanced by 11.15 and 10.95 GB over the
whole runs. Both arms matched the original resident logits at all four
checkpoints. The first suffix took 6.05–6.56 s and the W1 step took
415–420 ms. The first chunk includes first use of the resident weight
mapping and file I/O. The smaller restore time did not give a consistent
end-to-end gain to the first suffix across these runs.

All four Release arms matched the 248,320 FP32 logits bitwise at all
four checkpoints: after restore, after each W2048 chunk, and after the
teacher-forced token. An injected short read during the second chunk
at QSA layer 7 returned an I/O error, preserved the last committed
position (130,726), rejected decoder reuse, and produced no logit
output. With Metal API and GPU Validation enabled, both paths matched
the Release reference and the short-read case again rejected reuse.
The overlay and logs are in `build/qwen4-ssd-stream/`.

For this fixture, streaming is a capacity tradeoff for wide prefill:
it saved 2.24 GiB at about 1% wall-time cost on the second chunk. The
allocation figures are maxima of samples through both chunks and the
W1 step while streaming stays active. The same full-history reads made
W1 substantially slower. Restoring all K/V before decode may give back
the prefill memory saving. The probe used a read-only base snapshot and
kept its suffix in RAM. It did not measure journal appends or a selective
SSD-backed decode cache.

### Sparse K/V sharing experiment

For a 32K selection trace, a union of eight adjacent queries reduced
nominal selected K/V reads by 2.5–2.7x on code and 3.2–3.4x on the retrieval
prompt. A four-row Metal prototype merged sorted pool lists, attached a
four-bit membership mask, and shared K/V tiles. On those real pool lists
with synthetic Q/K/V tensors, decoded membership and causality matched,
and maximum attention output error was below `1.8e-8`. Including the
list merge and output reduction, it took 1.74–2.56x the baseline GPU time
on the M2 Max. This rejects that layout for the production path.

### Native MTP after the sparse cutoff

The resident Metal draft now uses the tiled sparse attention block for
long contexts. It uses the selected KV format above 2,056 positions
and retains its original FP32 cache for the short mode. Contexts above
32,768 positions require FP16 K/V in both graphs. The draft seed still
runs in batches of at most 64, independent of the target prefill width.

| Fixture | Prompt IDs | Matching greedy and MTP output IDs | Matching output bytes |
| --- | ---: | ---: | ---: |
| NIAH, both Metal validators | 8,144 | 48/48 | 202 |
| Crystal source, Release | 32,761 | 8/8 | 38 |
| NIAH, Release | 128,678 | 46/46 | 136 |

Each comparison also matched all prompt IDs. At 128K both modes
returned the needle on its own line and emitted the same stop token.
The complete MTP run took 282.79 s; the earlier greedy run took
221.17 s. These are independent whole-process runs, including the
additional draft prefill in the MTP run. They do not isolate generation
throughput. Evidence is in `build/qwen4-long-mtp/`.

### QBit P4 snapshot experiment

An offline probe round-tripped the populated K/V from the same 128K
snapshot through the Inkling 2 P4 codec in blocks of 128 values. It left
the FP32 index and the stored next-token logits unchanged and rebuilt
an ordinary FP16 snapshot for loading. The packed sizes below are
projections, including the state left uncompressed.

| Snapshot state | Projected bytes | Matching greedy IDs by position | Needle on its own line |
| --- | ---: | ---: | --- |
| FP16 baseline | 2,867,256,392 | 46/46 | Yes |
| K and V in P4 | 973,116,232 | 1/46 | No |
| V in P4, K in FP16 | 1,920,186,312 | 29/46 | No |

Both P4 variants output the literal needle in surrounding prose and
exhausted the 48-token budget. The V-only variant began an isolated
answer and ran out before completing it. This layout did not preserve
the exact continuation or the response format of the fixture. The
engine keeps FP16 session snapshots. The probe does not measure a
GPU-native P4 decoder, other block layouts, or multi-needle retrieval.
Artifacts are in `build/qwen4-long-p4/probe.w62pFz3p/`.

### Grouped sparse selection for long prefill

Full 32-query sparse tiles with at least 8,192 pools use four byte-wise
radix passes. Each pass builds per-query histograms over 1,024-pool
tiles, then computes a cutoff byte per query. Count and scatter passes
emit selected pools in ascending pool order. Equal scores favor the
lower pool ID, and each row keeps its own causal cutoff and incomplete
tail. The existing paths cover smaller or incomplete tiles and single
queries. At 256K the grouped selector can use up to 2,113,796 bytes of
the reused attention workspace. The scratch layout supports a
four-byte-aligned base by rounding the `uint2` totals region up to
eight bytes.

On the M2 Max, isolated W32 selection measured 0.690 to 0.291 ms at
32K, 1.207 to 0.264 ms at 128K, and 2.316 to 0.370 ms at 256K. At 8K
the grouped dispatch was slower (0.163 to 0.290 ms), so the existing
selector remains in use there.

An integrated Release replay restored the same 128,678-ID snapshot and
appended the same W2048 code suffix in each process. In ABBA order the
full prefill command took 3,540.4 / 3,132.4 / 3,126.9 / 3,539.5 ms on
the GPU. The host-inclusive range was 8.12–10.78 s and did not show a
consistent speedup. At layer 3, a separate stage profile measured
53.29 to 12.30 ms for selection across 64 tiles, with scoring at about
27.2 ms and gathered attention at about 60.9 ms in both arms. All
248,320 final logits matched bit for bit in the replay. The suite
includes comparisons against the existing selector at 32K and 256K
with signed-zero ties, causal tails, output canaries, and a four-byte
scratch offset. Logs are in `build/qwen4-batched-select/`.

A separate timing probe measured one cold grouped replay at 12,090 ms
wall, of which 12,041 ms was inside submit and wait and 3,127 ms was
GPU execution. After one W1 advance on the same restored fixture, the
warm control and grouped runs each replayed the same W2048 suffix from
the same position. Wall time was 3,607 and 3,193 ms, with 3,534 and
3,122 ms on the GPU. Their final logits were bitwise identical.
Inputs took 28–33 ms in all three runs. The warm-up advanced the
position by one and the single comparison localizes the cold delay to
submit and wait without distinguishing initial Metal buffer mapping
from file paging. See `build/qwen4-batched-select/host-*.log`.

### Decode dispatch probes

A strict GPU argmax prototype preserves lowest-ID ties and rejects a
non-finite value anywhere in the logits. Two Release timing runs each
restored the 128K snapshot, warmed both paths, and fed the same 24
recorded input IDs through one decoder. Every predicted ID matched.
The mean paired saving was 0.42 ms per step in ABBA order and 0.39 ms
with alternating ABBA and BAAB blocks. One of the eight blocks
regressed, and the CPU control group means spanned about 0.95 ms
within each run. That prototype preceded the wider paired probe and
snapshot integration checks below. Logs are in
`build/qwen4-strict-greedy/runs/steady-*.log`.

A separate private-buffer projection probe at layers 3 and 11 used a
concurrent encoder for independent QSA projections and compared the
outputs bit for bit against serial dispatch. It passed on W1 and W2.
Across the four layer and width combinations, stage wall latency
improved by 1.19–1.26x over nine alternating repetitions per
combination. The stage probe excludes the cost of splitting and
rejoining the decoder's serial encoder and does not cover the full
decoder's hazard graph. See `build/qwen4-concurrent-stage/README.md`.

### Direct greedy scan of Shared logits

The greedy generator scans the completed Shared Metal logits buffer
directly on subsequent decode steps. It retains the existing FP32
projection, lowest-ID ties and rejection of non-finite logits. The
public full-logits path still returns an owned array, and checkpoints
still see the current logits after a direct greedy step. The direct
scan avoids one 993,280-byte allocation and copy per generated step.

A warmed Release probe on the 128K snapshot forced the same 36 token
IDs in each arm, covering all six orders of copied CPU, strict GPU
reduction, and direct Shared CPU. All 216 predictions matched across
the three arms. The direct scan beat the copied control in six of six
orders, by a median 0.166 ms per step. Strict GPU reduction saved a
median 0.337 ms in the same probe but regressed in one order. The
initial generator change used the smaller direct scan. The per-order control means ranged from
21.17 to 25.07 ms, so this measures a small local improvement.

With Metal API and GPU validation enabled, the Qwen4 suite passed
64 examples. A separate code replay across the sparse cutoff checked
two direct advances, then compared the saved and next logits bit for
bit against the full-logits route, including the CPU scan's tie and
non-finite cases. Logs are in `build/qwen4-strict-greedy/runs/three-*.log`
and `build/qwen4-strict-greedy/direct.5V0mBqXt/`.

### Pipelined snapshot restore

Restore overlaps sequential snapshot reads with Private Metal buffer
uploads using two reusable 16 MiB Shared staging buffers. Each slot
waits before reuse, and the restore waits for both before returning.
Error cleanup drains outstanding uploads before releasing staging.
The v2 format and its existing metadata and length checks still
apply. The additional staging allocation is bounded to 16 MiB.

On the M2 Max, four pairs at each context compared fresh Release
processes with alternating ABBA and BAAB order. Median restore time
was 441.7 to 376.6 ms at 128K and 879.5 to 764.2 ms at 256K. The
paired median savings were 66.1 and 117.9 ms, with eight wins in
eight pairs and identical restored logits. An earlier synchronous
64 MiB staging experiment used fewer uploads but gave no consistent
restore speedup, so it was discarded.

The first token comes from the snapshot's saved logits. Their greedy
scan took about 0.3 ms after restore. A separate CLI first-byte ABBA
smoke test showed a mixed result at 128K and a paired median 166 ms
saving at 256K (two pairs each). The first new model command can
still spend several seconds in submit and wait in a fresh process.
This is a separate cost from snapshot restore, and the timing does
not isolate initial Metal mapping from file paging.

With Metal API and GPU validation enabled, the suite passed 65
examples, including a transfer larger than two staging slots with
truncated and extended payload checks. The 128K and 256K v2 fixtures
also matched both the restored logits and first new logits bitwise.
Logs are in `build/qwen4-restore-timing/`.

### GPU reduction of resident long-context greedy logits

The first implementation enabled a two-stage Metal reduction for resident
graph contexts above 2,056 positions. It follows the ordinary FP32
vocabulary projection in the same encoder. The host reads the ID and a
validity word. The reduction retains lowest-ID ties, including signed
zero, and checks every logit for NaN or infinity. Checkpoints and the
full-logits API retain the FP32 projection. The short-context extension
below enables the same reduction for all resident graphs. Windowed
greedy continues to scan the Shared logits on the host.

The follow-up Release probe at 128K used six orders of contiguous
12-step blocks. Each arm fed the same 36 recorded input IDs per order,
with two timing warm-up steps per block. The three arms agreed on all
216 predictions. Median time was 22.39 ms per step for direct Shared
CPU and 21.53 ms for strict GPU reduction. The median paired saving was
0.90 ms per step, with five wins and one 0.009 ms loss. This compares
warmed decode steps after restoring the same snapshot. Logs are in
`build/qwen4-strict-greedy/runs/blocks-*.log`.

The Metal-validated suite passed 66 examples. An 8,192-context parity
check used a 2,051-ID Crystal prefix and advanced across the first
sparse position. The strict GPU IDs agreed with the full FP32 host
control. A fresh process loaded the candidate snapshot and matched
the saved and first new arrays of 248,320 FP32 logits bit for bit.
This fixture covers the sparse transition and saved-logits behavior;
the performance comparison above is specific to the 128K fixture.
See `build/qwen4-strict-greedy/production/cutoff-panel.log`.

### Three-record retrieval and session replay

Both Release retrieval prompts place three unique codes among repeated
log entries, at roughly 10%, 47% and 79% of the records. The requested
output order differs from the order of the records. With resident
UD-IQ4_XS weights, W2048 prefill, FP16 K/V and FP32 index keys, both
128K and 256K returned all three codes in the requested order. At
128K the first run used 128,629 prompt IDs and a 128-ID output cap;
it reached that cap before finishing the third code in the final list.
At 256K the run used 259,266 prompt IDs and stopped after 40 output
IDs. Its last three nonempty lines were the exact requested codes,
with an additional introductory line. This fixture establishes retrieval
on these two lengths and separately records response-format adherence.

The production strict-greedy decoder also loaded the original
single-record v2 snapshots in fresh processes and reproduced all 46
continuation IDs at 128K and 58 at 256K. The output bytes matched in
both cases. These are separate fixtures from the three-record run.

A fresh 128K run with a 320-ID output budget stopped after 138 IDs.
Its last three nonempty lines matched all three requested codes, with
preceding explanation. Restoring the actual three-record snapshot in
a separate process produced the same 138 IDs and identical output
bytes. The complete run took 208.40 s and the restored run 8.12 s,
both with first-use costs included. See
`build/qwen4-multi-needle/verify-production.log`.

A separate 256K run saved the three-record prompt in a 5.3 GiB
snapshot. The restored process reproduced all 40 IDs and the output
bytes. The full run including snapshot write took 468.17 s, and
restore plus generation took 5.61 s. Each length has one measured
three-record replay. See
`build/qwen4-multi-needle/verify-256-replay.log`.

### First new step after a fresh-process restore

A separate timing panel compared synchronous and overlapped uploads in
fresh processes on each of the two existing snapshots. The raw run order
was A/B/B/A twice per length. Pairing it in the recorded order gives
median restore savings of 38 ms at 128K and 42 ms at 256K, with matching
restored and next logits. This panel differs from the restore-only alternating-order panel above.

The first new step took 4.93–10.18 s at 128K and 9.35–9.92 s at 256K,
with 21.7–27.4 ms of GPU execution across both lengths. The pending
interval before GPU execution accounted for nearly all of the difference.
Its overlap with the Metal command's reported kernel interval locates
the delay but does not distinguish residency, paging, and driver work.
The panel does not establish a repeatable first-step speedup.
See `build/qwen4-restore-timing/first-step-corrected.log`.

A diagnostic command then read one 32-bit word through the same full
resident no-copy buffer before the model step. With one control and
one probe per length, the small command spent 7.68 s pending at 128K
and 6.66 s at 256K, followed by about 0.012 ms of GPU execution in
both cases. The first real model command still spent 4.93 s and
6.34 s pending, respectively, compared with 9.53 s and 6.83 s
without the diagnostic command. In the probe runs, the system-wide
page-in counter increased predominantly during the one-word command.
The experiment establishes a cold cost on the first GPU use of the
full resource. It neither attributes the entire model-step delay to
wiring nor shows a speedup from pre-touching. Both restored and next
logit arrays matched bit for bit. See `build/qwen4-restore-timing/backbone-panel.log`.

### Concurrent QSA projections in the full graph

An isolated Release build switched the independent Q, paired K/V and
index-key projections from the graph's serial encoder to a concurrent
encoder segment. The segment closes before the graph consumes the
projections. The candidate and control used the same executable.
At 1,536 Crystal source prompt IDs and 32 generated IDs, all eight runs
per mode matched the prompt IDs, generated IDs and output bytes.

| Mode | A/B/B/A process wall change | B/A/A/B process wall change |
| --- | ---: | ---: |
| Greedy W1 | -13.8% | +7.2% |
| MTP W2 | -3.5% | -12.7% |

Process wall time includes first-use weight mapping, prefill and decode.
The full-process logs do not attribute these deltas to decode. The W1
sign changed with run order. W2 favored the candidate in each order
mean, with a 4.75 s candidate and control times ranging from 6.43 to
8.21 s across the full panel. Timing summaries and traces are in
`build/qwen4-qsa-integrated/runs/20261206-065313/`.

A second panel recorded command boundaries on the same fixture.
With exact IDs and output bytes in all runs, the paired median
change in target GPU time was -3.96 ms across 31 W1 target commands
and -4.55 ms across 18 W2 target commands. From first target commit
to last target wait, the paired median change was +0.64 ms for W1
and -11.29 ms for W2. The latter includes intervening draft commands
but starts after the first draft and excludes output emission. See
`build/qwen4-qsa-integrated/profile-summary.log` and the matching
raw profile runs.

The uninstrumented W2 build then ran the same prompt for 128 output
IDs in ABBA and BAAB order, followed by two serial A/A pairs. All
twelve runs reproduced the IDs and bytes. From first to last output
bytes, the medians were 1.788 s serial and 1.784 s concurrent. The
paired median saving was 8.7 ms with two wins in four pairs, while
the two A/A pairs differed by 17.0 and 100.6 ms. This supersedes an
earlier streaming panel whose final run timed out behind the 256K
replay's GPU lease. The repeatable target-GPU improvement did not
establish a decode-wall benefit. The opt-in candidate stays in the
benchmark mirror. See `build/qwen4-qsa-integrated/stream-panel-aa.log`.

### Gathered K/V experiments on the late W2048 chunk

Four candidates retained the FP32 attention arithmetic and were
compared on the same resident FP16-K/V snapshot around 128K. A
single replay per variant tested a 16-entry tile, FP32 staging, and
an online-softmax rescale shortcut. All final logits matched bit for
bit. Layer 3 gathered-attention time was 60.97 ms for the control and
60.41, 64.75, and 63.26 ms respectively. Full-command GPU time was
3,245.70 ms for the control and 3,267.79, 3,412.50, and 3,369.09 ms
respectively.

A vector-load candidate staged the same eight entries using aligned
`half4` loads. In the warmed full-command ABBA panel, GPU times were
3,293.02 / 3,036.25 / 3,474.88 / 3,146.88 ms. All four arrays of
248,320 logits were identical. This produced one pair win and one
loss. The current gathered implementation remains the production path.
See `build/qwen4-sparse-tile16/` for the replay and stage logs.

### Resident prefill and speculative decode baselines

At `e59a79c8`, four warmed Release runs on an AC-powered M2 Max
processed the same 2,048 Crystal token IDs at a median of 955.6
tokens/s. Reaching 1,000 tokens/s on this fixture requires saving
95 ms from the 2,143 ms median. A separate stage profile measured
the largest stages at 450–457 ms for routed gate/up, 409–415 ms for
GDN input projections, and 317–323 ms for routed down. In an isolated
projection probe on the real first-layer Q5_K weights, narrowing the
output tile from 64 to 32 channels kept all 25,165,824 output values
bitwise identical and was slower in all eight pairs. The medians were
13.66 ms for N64 and 14.71 ms for N32.
Doubling the token tile from 64 to 128 on the same projection also
matched bitwise. It lost three of four pairs (13.72 versus 14.69 ms
median) and required 24 KiB of threadgroup memory, above the 16 KiB
budget for validated production kernels.

The native MTP acceptance panel generated 128 tokens on 1,536-token
Crystal source and 88-token prose fixtures. The first token came from
prefill. In two repeats per fixture, Crystal accepted 61 candidates
in 66 rounds and prose accepted 51 in 75. The median wall times for
the 127 subsequent outputs were 1.761 and 1.982 s (72.1 and 64.1
tokens/s). At the same outputs per round, 100 tokens/s requires an
average round of 19.24 ms on Crystal and 16.93 ms on prose.

The target-only replay measured 64 fixed-prefix samples per width.
W2 used the transactional verifier. W3 and W4 used a widened ordinary
batch and scored each row without speculative state management. All
rows reproduced the fixed greedy sequence. These figures measure the
tested dispatches without running the draft model.

| Target width | Median wall time |
| --- | ---: |
| 1 | 17.92 ms |
| 2 | 24.57 ms |
| 3 | 37.72 ms |
| 4 | 64.54 ms |

Raw logs are in `build/qwen4-target-1000-100/`.

### Skip unused last-layer work during resident prefill

An intermediate resident fast-prefill chunk advances all layer caches
but exposes no output activations. On its last layer, the graph now
populates attention keys, values, and index pools without computing
attention outputs, then skips the stateless FFN half-layer. The guard
requires a wide chunk with no requested logits, greedy head, or MTP
residual capture.

On an AC-powered M2 Max with UD-IQ4_XS, the warmed Release test used
6,145 Crystal tokens, W2048, and FP16 KV. Median prompt processing time
went from 7.807 to 7.620 s (787 to 806 tokens/s). The change won three of
four adjacent A/B pairs, with a median paired saving of 183 ms wall and
190 ms GPU. The last intermediate sparse chunk saved 109–120 ms GPU
in all four pairs. The unchanged final chunk varied by at most 1.3 ms
GPU within a pair. One pair lost 216 ms overall as the first two chunks
slowed. The adjacent A/A differed by 2.7 ms wall and 0.3 ms GPU.

Digests of all logits for the first four output positions matched in
every W2048 run on the 2,048-, 4,097-, and 6,145-token fixtures. Both
Metal validators passed 66 specs and a separate exact-logit W512 test
at 513 and 2,561 tokens, including an intermediate sparse chunk.
See `build/qwen4-target-1000-100/tail-ab-chunks.log` and
`tail-validation.log` in the same directory.

### Resident W2 and W2048 kernel probes

At `992f1999`, a matched resident UD-IQ4_XS target replay on the M2 Max
used Crystal source positions 1,408–1,423. The uninstrumented
command GPU medians were 18.02 ms at W1 and 24.15 ms at verify W2
(16 samples each). The timestamp-per-stage replay adds encoder
boundaries. Its medians locate the extra work, without estimating
end-to-end generation throughput.

| Stage | W1 GPU | W2 GPU | Increase |
| --- | ---: | ---: | ---: |
| GDN Q5_K input | 1.85 ms | 3.31 ms | 1.46 ms |
| Routed down | 1.62 ms | 2.95 ms | 1.33 ms |
| Routed gate and up | 2.25 ms | 3.25 ms | 1.00 ms |
| Greedy head including mHC mix | 1.27 ms | 1.99 ms | 0.72 ms |
| QSA | 3.39 ms | 3.87 ms | 0.48 ms |
| PLE | 0.26 ms | 0.51 ms | 0.25 ms |

- **W2 routed down.** An NR4 probe decoded Q4_K once for routes with
  the same expert and kept independent accumulators. It matched stock
  bits on 11 fixtures covering 0–8 shared experts, duplicate IDs and an
  invalid ID. On 480 captured route pairs with 1,779 matching pairs
  of expert IDs across 7,680 route slots and synthetic packed weights
  at model shape,
  it lost all eight pairs (34.77 vs 40.74 ms median aggregate GPU time).
  Supplying a precomputed route map outside the timed region still
  lost all eight pairs (34.90 vs 36.20 ms). The precomputed test gives
  the kernel the map without charging for its production.
- **W2 short QSA.** Sharing one staged K/V tile between two query rows
  while preserving their independent split boundaries matched partials
  bitwise across five positions and both K/V formats. At position 2,049
  it took about 92 vs 73 microseconds with FP32 K/V and 81 vs 63
  microseconds with FP16 K/V. This layout halves the number of
  workgroups and gives each one two sets of accumulators.
- **W2048 GDN scan.** Four alternative workgroup layouts matched the
  outputs and final recurrent state bitwise on synthetic inputs with a
  nonzero initial state. The current four rows per SIMD group and two
  groups per threadgroup took 3.45 ms per layer. The closest layout
  took 3.51 ms, and the remaining layouts took 4.19–6.12 ms.
- **W2 PLE.** Using the existing batched PLE path for verification
  preserved all 96 continuation IDs per run on code and prose. A
  Release wall-time panel favored the change in four of four code
  pairs (18.9 ms median saving per continuation) and two of four
  prose pairs. The repeated command-timeline panel won two of four
  pairs on each fixture. Its median GPU savings were 2.5 ms on code
  and 1.3 ms on prose, within the respective A/A differences of
  32.6 and 3.2 ms. This experiment checked IDs, not logit parity.

The production kernels are unchanged. See `build/qwen4-next-levers/`
for the GPU stage replay, isolated kernels and wall/timeline panels.

### All-lane dense decode for W2048 prefill

The 64-token FP32 blocked projection now has all 256 threads decode
eight weights each per K32 stage. Previously the first 128 threads
decoded sixteen each. The layout in threadgroup memory and the order of
the FP32 MMA operations are the same. The 32-token tile still uses
128 threads and sixteen weights per thread, including the masked
output-channel path.

Neon's proposal won all four adjacent Release pairs on the resident
Crystal W2048 fixture on an Apple M2 Max. Median prefill time fell
from 2.1085 to 2.0890 s (971.3 to 980.4 tokens/s), with GPU time down
from 2.0820 to 2.0620 s. These are within-session, warmed measurements
on UD-IQ4_XS. All four output IDs agreed in every run. A separate
original-versus-all-lane comparison matched the prefill logit digest
and all four continuation IDs at 2,048, 4,097, and 6,145 prompt tokens
with the same FP32 KV format. The latter two fixtures cross the sparse
QSA boundary. The 66 Release specs passed with Metal API and GPU
Validation enabled.

Two real W2048 route captures (layers 12 and 29) also constrained the
MoE changes suggested by Neon and Claude. A separate gate/up pass and
a narrower fused 8 KiB tile both lost in the Release replay. Double
buffering an M64×N32 gate/up tile lost about 0.24 ms per layer to its
single-buffer counterpart, and both lost to the stock gate/up kernel.
Predecoding the weights to FP16 lost with preprocessing included.
FP16 activation and SwiGLU scratch with the conversion charged saved
about 0.45 ms per layer in the replay with M32 down tiles and 0.40 ms
with both M64 and M32 down tiles. These probes used the model's weights
and captured route IDs with synthetic activations.

Logs are under `build/qwen4-pp-split-gate/`, including
`dense-lanes-panel.log`, `dense-long-parity.log`,
`pingpong-{0,1}-layer-{12,29}.log` and `half-io-m64-layer-{12,29}.log`.

### Compact routed MoE operands for W2048

The resident W2048 fast-prefill path stores routed gate/up activation inputs
and SwiGLU outputs in FP16. The existing MMA kernels already round both
operands to FP16 at their respective loads. Rounding the stored operands
at the same boundaries preserves FP32 accumulation and the GGUF weights.
Gate/up evaluates SwiGLU directly from the FP32 accumulator fragments,
which removes the shared-memory store and reload of both result matrices.
The gate/up threadgroup allocation drops from 16 KiB to 10 KiB.

The compact path uses 16 MiB of SwiGLU output and 8 MiB of packed input
inside the existing 32 MiB gate workspace. It is selected for the resident
W2048 wide gate with both M32 and M64 down tiles at the model's 2048/512
hidden and expert widths. The narrower and staged paths keep their
existing layouts.

On M2 Max with UD-IQ4_XS, a warmed same-binary Crystal-code panel
(`compact-prod-ab.log`) improved from 962.9 to 981.4 prompt tok/s (median
2.127 to 2.087 s wall). All four adjacent pairs improved on both wall and
GPU time. The median paired wall saving was 19.9 ms. A scratch prototype
on the same fixture measured 990.1 tok/s wall and 1,003.5 tok/s for the
GPU interval alone. Two later holdout panels ran at substantially lower
throughput, with one Crystal panel split 2/4 on wall, so the exact speedup
varies with run conditions.

Output IDs and full-logit digests matched across all measured Release
pairs. A separate run with Metal API and GPU validation enabled reproduced
the previous full-logit digest and all four generated IDs at each of
2,048, 4,097 and 6,145 prompt tokens. The 66 Qwen4 specs also passed with
both validators. The logs are under `build/qwen4-pp-split-gate/`,
including `compact-prod-validation.log` and `compact-specs-validation.log`.

The mHC down M64 and masked-tail experiment preserved the output bits but
did not show a repeatable GPU gain. The narrow paired Q6_K output head
likewise preserved the tested generation IDs, but its isolated kernel
gain did not carry through the full MTP decode panel.

### W2048 embedding rows from the backbone mapping

Resident fast prefill reads each W2048 token embedding directly from the
existing read-only GGUF mapping. It uses the same dequantizer and retains the
original file-read path for the other widths and modes. PLE gathering is
unchanged.

A same-binary Release comparison on Crystal W2048
(`build/qwen4-pp-split-gate/mapped-embed-ab.log`) reduced median input
preparation from 21.33 to 16.23 ms, with three of four adjacent pairs faster
and a median paired saving of 5.05 ms. The median wall interval outside the
GPU fell from 26.76 to 21.50 ms. GPU times varied enough between pairs that
this panel does not establish a change in end-to-end throughput.

The full-logit digest and all four output IDs matched under Metal API and
GPU validation (`mapped-embed-validation.log`). The 66 Qwen4 specs passed
with both validators (`mapped-embed-specs.log`), including mapped row reads
at a nonzero tensor offset and rejection of reads past the tensor or after
the mapping closes.

### Parallel W2048 input preparation

The resident fast-prefill path decodes mapped Q5_K token embeddings and
packed IQ4_NL PLE into the existing shared Metal buffers. Four CPU workers
each own a disjoint range of token rows, including the replicated embedding
streams. All workers finish before submission, including on errors. The
existing path covers narrower batches and other embedding formats, and PLE
gathering retains its mmap, positional-read and read-ahead behavior.

On the warmed Crystal W2048 fixture, a same-binary Release panel with eight
adjacent pairs reduced median unpacking and placement from 11.09 to
1.78 ms (8/8 pairs). Median time outside the GPU decreased from 16.38 to
8.29 ms (8/8). Complete prefill moved from 990.15 to 993.07 tokens/s
(5/8 pairs, 3.20 ms median paired wall saving). GPU variation was larger
than the host gain in some pairs. The production panel stayed below
1,000 tokens/s. All 16 runs matched the full-logit digest and four
continuation IDs. See `build/qwen4-pp-split-gate/direct-input-prod-ab.log`.

Metal API and GPU validation reproduced the previous full-logit digests
and continuation IDs at 2,048, 4,097 and 6,145 prompt tokens. Native MTP
with capture enabled reproduced all four output IDs on the 2,048-token
fixture. The Qwen4 and dequantization specs ran with both validators:
70 passed and two optional libggml comparisons were pending. See
`direct-input-prod-validation.log`, `direct-input-prod-mtp.log` and
`direct-input-prod-specs.log` in the same directory.

An isolated warm PLE gather probe recorded the Boehm collection count
around each call. Of 40 repeats, 34 without a collection took 2.37 ms
median and six with a collection took 3.58 ms. The initial gather took
8.16 ms without a collection. This measures warm allocation overhead
separately from the first access in that process (`ple-gc-probe.log`).

### Decode mapped PLE rows directly for W2048

A resident W2048 chunk with mapped PLE and no outstanding read-ahead
decodes IQ4_NL rows directly into the existing shared Metal buffers.
The four input workers compute row IDs without allocating a temporary
array per token. Each worker uses the two preceding tokens from the
chunk or the decoder's history. The packed input path still handles
read-ahead and checkpoints opened with positional PLE reads.

On the warmed Crystal W2048 fixture, the same-binary Release panel
(`build/qwen4-pp-split-gate/mapped-ple-ab.log`) moved median host input
preparation from 4.90 to 4.17 ms. Seven of eight adjacent pairs improved,
with a median paired saving of 1.26 ms. All 16 runs matched the full
logit digest and four continuation IDs. GPU time drifted from roughly
2.05 to 2.43 seconds across the panel, and wall time improved in four of
eight pairs. This establishes a host-side saving.

### Run only the final row's routed experts for W2048 output

When a resident fast-prefill chunk of 2,048 tokens requests logits for
its final row, the last layer executes routed MoE only for that row's
experts. Attention, recurrent state and PLE still process the entire
chunk. The route planner retains each selected expert's complete route
list to preserve its tile shape, arithmetic and route order. The last
MoE and mHC combines write only the row consumed by the output head.
The path is disabled while capturing streams for MTP, during
verification, and for windowed weights.

On M2 Max with UD-IQ4_XS, a warmed same-binary Release panel on
Crystal W2048 improved median complete prefill from 999.9 to 1,008.0
tokens/s (2.0483 to 2.0317 s). All four pairs improved, with a median
paired wall saving of 16.7 ms. All eight runs matched the full-logit
digest and four continuation IDs (`final-route-ab.log`). This panel was
measured before adding the guard for an empty expert grid.

Metal API and GPU validation covered a second W2048 prompt from the NIAH
fixture and a Crystal run that starts with the optimized W2048 prefix,
then crosses the sparse QSA boundary at a total of 4,097 prompt tokens.
Both reproduced the reference full-logit digest and four continuation
IDs. The focused specs also check that the earlier output rows remain
untouched and that NaN routing produces a valid empty tile. The Qwen4
and dequantization suites reported 70 passing examples and two optional
libggml comparisons pending. Logs are under
`build/qwen4-pp-split-gate/` (`final-route-holdout.log`,
`final-route-validation.log` and `final-route-specs.log`).

### Parallel QSA preparation for decode

For one- and two-row inputs, each query, key and index-query head now
gets one SIMD group. Lane zero retains the scalar RMS sum, and the
group distributes the elementwise RoPE, norm and gate work across its
lanes. The same dispatch supports FP32 and FP16 K/V. Wider rows use the
existing preparation kernel.

A same-binary Release panel on AC power used the 1,536-ID Crystal and
88-ID prose fixtures, resident UD-IQ4_XS and 64 output IDs per run.
The timings cover the 63 outputs after the first token. GPU time
improved in all 16 pairs, and wall time improved in 15. Every run
returned the same continuation IDs as its control.

| Mode and fixture | Wall rate, tok/s, control → parallel | GPU time per output, ms, control → parallel |
| --- | ---: | ---: |
| Greedy, Crystal | 53.1 → 54.7 | 17.281 → 16.559 |
| Greedy, prose | 52.8 → 56.7 | 16.984 → 16.167 |
| MTP, Crystal | 68.7 → 73.6 | 14.130 → 13.272 |
| MTP, prose | 65.3 → 70.7 | 14.998 → 13.840 |

A separate mHC down/inject probe measured one output row per threadgroup,
up from 65 to 260 groups per projection. The new layout improved an
isolated 80-projection replay by about 0.15–0.22 ms at W1/W2. Across
the full decode it lost three of four Crystal greedy pairs and split
the Crystal MTP pairs 2–2, so the production layout stays at four rows.
The paired logs are `mhc-greedy.log` and `mhc-mtp.log` in the same
directory as the QSA results.

A separate FP32 greedy replay matched every bit of the logits at each
of 24 output positions per fixture. The 2,050-ID Crystal replay with
seven outputs crossed into sparse QSA. Both KV formats matched all
greedy logits against their respective controls. FP16 MTP matched all
seven greedy IDs. These cutoff runs and the focused Qwen4 and
dequantization specs used Metal API and GPU validation. The specs
reported 72 examples, zero failures and two optional libggml
comparisons pending. Evidence is under `build/qwen4-tg-sprint/`
(`greedy-preflight.log`, `mtp-preflight.log`, `exact-f32.log`,
`cutoff-f32.log`, `cutoff-f16.log`, `cutoff-mtp-f16.log`
and `production-specs.log`).

### Measure the three-row verifier before enabling another proposal

A Release probe at `900873c9` widened the split mHC down and MoE
router, paired QSA K/V, and fused shared-expert gate/up paths to three
rows. The first replay caught missing input rows in the three-row mHC
specialization. The corrected path loads and accumulates all three
rows before applying the existing mHC epilogue.

An ABBA/BAAB panel used identical Crystal continuations and resident
UD-IQ4_XS. The widened W3 target took 31.971 ms against 37.493 ms with
the existing W3 fallbacks. All 128 paired samples improved and every
output ID across both arms and all three widths matched the same
48-position scalar tape. The W1 control moved from 17.875 to 17.924 ms
and the transactional W2 control from 23.951 to 24.025 ms.

W3 measured the target alone. Drafting, acceptance and speculative
state snapshots were outside its timed scope. Three outputs on every
round would yield about 94 tok/s at this target time before accounting
for those costs. Native MTP continues to use W2. The scratch sources,
runner and paired logs are under `build/qwen4-w3-lift/`, with the
summary in `results/gate-fixed-abba/summary.log`.

A CPU replay using the known next token as the first proposal found
60 possible n-gram extensions across 190 Crystal continuation starts,
of which 53 matched the following token. The short Crystal fixture
matched two of six proposed extensions across 62 starts. The other
six tapes, including prose, Rust and Python, offered no extensions.
This estimates coverage when the first proposal is correct. It omits
real MTP acceptance and the effect of accepted prefixes on scheduling
(`results/gate-fixed-abba/oracle-ngram.log`).

### Q6_K mHC up row-pair probe

A one-block Q6_K probe assigned two output channels to each SIMD group
and put both channels' partials back on the original even lanes before
the reduction. The scratch dispatch admitted only 256 inputs, 8,192
outputs and one or two tokens. With both Metal validators enabled, all
80 real up projections and output guards matched the shared scalar
GEMV at W1 and the existing two-token kernel at W2. The isolated W2
replay improved from 1.275 to 1.007 ms over 80 projections.

In full-model Release ABBA/BAAB, greedy improved from 56.09 to 56.65
tok/s on Crystal (4/4 wall wins) and from 58.04 to 58.39 on prose
(2/4). MTP went from 74.55 to 74.02 on Crystal (2/4) and from 71.03
to 69.97 on prose (1/4). All 32 continuations matched their controls.
The observed greedy gain was fixture-dependent and did not justify
dispatching an additional production kernel. The source and validator
log are in `build/qwen4-mhc-up-lift/` (`validation-real-w1.log`).
The full-model logs are `up-rowpair-greedy.log` and
`up-rowpair-mtp-retry.log` in `build/qwen4-tg-sprint/`.

### Narrow QSA, GDN and Q5_K decode follow-up

Same-binary Release comparisons at `60369fe2` used resident UD-IQ4_XS
on an M2 Max on AC power, with the 1,536-ID Crystal and 88-ID prose
fixtures. Paired timings exclude the first output token. Every
continuation matched its control on the two fixtures.

- **QSA.** Updating the short-path online softmax with one exponential
  preserved the full FP32 greedy logit tape under both Metal
  validators, covering 12 outputs per fixture. The Release greedy panel split
  2–2 on both fixtures. Sharing K/V across two query rows lost
  0.180 ms per output in the Crystal MTP median and won one of two
  pairs. The short prose fixture did not dispatch the shared K/V
  kernel.
- **GDN preparation.** A fused convolution, SiLU and Q/K norm also
  prepared beta and decay in the same dispatch. The first MTP panel
  favored it in seven of eight wall pairs, with median savings of
  0.370 ms per output on Crystal and 0.227 ms on prose. The 56-output
  holdout favored it in one of four wall pairs on each fixture.
  Holdout greedy wall changes also differed by fixture.
- **GDN beta/alpha projection.** Splitting the 64 outputs across
  64 SIMD groups saved 0.127 ms in isolated replays across the 30
  real Q8_0 matrices at both W1 and W2. It won all 16 timed pairs
  per width, while the A/A median deltas were within 0.010 ms.
  In the 48-output full-model MTP holdout it lost seven of eight
  GPU pairs. The kernel replay establishes a local benefit.
- **GDN state rows.** Combining fused preparation with two rows per
  SIMD group won the first four MTP wall pairs. In a separate
  42-output panel with both orders and three A/A pairs per fixture,
  median wall savings were -0.055 ms on Crystal (4/8 wins) and
  +0.052 ms on prose (5/8). A/A differences reached 0.468 and
  0.819 ms per output, respectively. Four rows per SIMD group also
  lost the initial MTP comparison. The two- and four-row variants
  matched the greedy logit digest in a 12-output prose replay.
  All variants matched the first six greedy IDs in the verified
  MTP boundary replay starting with 2,050 prompt IDs. These
  correctness replays used Metal API and GPU validation.
- **GDN Q5_K input projection.** In a Release replay of eight real
  matrices (132 MiB), staging the activation and the two
  row/token-pair variants won 0/6, 1/6 and 2/6 W2 GPU pairs,
  respectively. A/A extrapolated to the full 30 layers differed
  by 0.011 ms at the median. W1–W3, an odd W2 output width and the
  output guards matched the baseline in the operator validator.

Production dispatches are unchanged. Full-model panels and validator
logs are in `build/qwen4-tg-sprint/` (`next-exact.log`,
`next-greedy.log`, `next-mtp-screen.log`, `next-decay-mtp.log`,
`next-decay-holdout-{greedy,mtp}.log`,
`next-rows-confirm-{greedy,mtp}.log`, `next-rows-exact.log`,
`next-rows-mtp-cutoff.log` and `next-delta2-holdout-mtp.log`).
The standalone beta replay is in
`build/qwen4-tg-next/beta-probe-timing.log`, and the Q5_K replay is
in `build/qwen4-q5k-output-pair/timing.log`.

### Pair the sparse QSA context dispatches

Sparse prefill now prepares and selects pools in chronological 32-row
tiles, then gathers K/V and merges attention for two complete tiles at
once. The tiles share score and selector scratch and keep separate query,
gate and selected-ID rows. The gather uses the starting slot captured
before either tile updates the cache. Both widths use the same four K
partitions per row. A final incomplete tile retains its previous
partition count. On the tested model, the aggregation adds at most
2.27 MiB to the shared attention workspace.

A same-binary Release ABBA replay restored the same 128,678-token
snapshot, ran one untimed token, and appended the same 2,048 Crystal
code tokens in resident UD-IQ4_XS mode with FP16 K/V. Median prefill
wall time fell from 3,105.0 to 3,060.0 ms (659.6 to 669.3 tok/s),
with both pairs faster and identical final FP32 logits. In a separate
layer-3 profile, halving the gather/merge pairs from 64 to 32 reduced
that stage from 61.0 to 56.8 ms. Score and selection timings were
unchanged within 0.1 ms.

The W32 diagnostic that read a single hot location for all selected
K/V rows took 54.9 ms in that layer's gather and merge stage. The
diagnostic changes attention values and downstream activations. It
measures sensitivity to that particular substitution and cannot
predict the hit rate or speed of a production K/V cache.

The Qwen4 spec run under Metal API and GPU validation passed all 66
examples, including a batched transition from dense to sparse across
two full selector tiles and a short tail in both K/V precisions.
Separate model replays started at each of the four pool residues.
For every residue, the last prefill logits and four subsequent
teacher-forced one-token logit vectors matched bitwise.
A second ABBA panel started at position 32,762 on a Crystal code
prefix. Median wall time fell from 2,870.4 to 2,831.8 ms on a suffix of the same
length. Both pairs improved and all five logit vectors matched
bitwise. These measurements cover resident FP16 K/V on the M2 Max.

Replay sources and raw logs are in `build/qwen4-exact-pp-next/`
(`w64-full-summary.log`, `w64-stage-summary.log`,
`w64-continuation-summary.log`, `w64-32k-summary.log` and
`w64-production-specs.log`).

### Gather up to eight sparse QSA tiles per dispatch

Full sparse groups now gather and merge 256 rows at once. Remaining
rows use groups of 64 or a selector tile of up to 32. Causal cache preparation
and pool selection still advance in 32-row tiles, and each complete tile
uses four gather partitions. The additional shared attention workspace
is bounded by 13.60 MiB for the real model relative to the 64-row path.

Same-binary Release replays on the M2 Max used 2,048 Crystal code tokens
after one untimed row, resident UD-IQ4_XS weights and FP16 K/V. Each arm
restored the same prefix snapshot. At position 128,679 the mirrored
64/128/256 panel gave median wall times of 3,055.1, 3,015.1 and 2,998.4 ms.
At position 32,762 the 64/256 ABBA gave 2,816.4 and 2,757.5 ms. Both
pairs at each prefix favored 256 over 64. The final logits and four
successive teacher-forced logit rows matched bitwise in all arms.

An independent layer-3 replay at position 128,679 measured gather
and merge at 56.71 ms (32 pairs) for 64 rows and 50.58 ms (eight pairs)
for 256. A screening variant that computed eight scores ahead of the
ordered softmax update matched logits but increased stage time from
56.85 to 58.80 ms at width 64.

All 66 Qwen4 examples passed under Metal API and GPU validation. The
dense-to-sparse regression covers a 256-row group, a 64-row group and
a two-row tail against CPU and rowwise Metal references in both K/V
precisions.

Raw output for these replays is in `build/qwen4-sparse-ilp/`
(`confirm128k.log`, `confirm32k.log`, `scale.log`, `screen.log` and
`w256-production-specs.log`).

### Share sparse QSA query loads across two pools

At 8,192 completed pools or more, a full 32-row tile with four
128-dimensional index heads runs two independent pool scores per
thread. This halves the threadgroup width for the same 16-by-16 tile
and shares query loads. The dot products and head reduction still use
the original FP32 order. Each pool has its own causal store guard.
The threadgroup footprint is 8.5 KiB and workspace size is unchanged.
Other shapes, partial selector tiles and W1 keep their original scorer.

On the M2 Max, an isolated W32 replay lowered scoring from 0.357 to
0.301 ms with 32,768 pools and from 1.344 to 1.087 ms with 131,072.
The same change slowed W1 in both cases. In a whole-model, same-binary
ABBA with 256-row gather groups, the W2048 suffix at position 128,679
used 2,956.9 versus 2,911.8 ms of GPU time. Median wall time was
3,003.2 versus 2,979.2 ms, and one of two adjacent wall pairs improved.
At position 32,762, median GPU time was 2,712.6 versus 2,702.4 ms and
wall time was 2,757.3 versus 2,745.9 ms, with both wall pairs faster.
Final logits matched bitwise in every timing arm. The 32K timing
panel also compared four teacher-forced continuation rows bitwise.
The production scorer matched all five logit vectors from the
original 128K replay. All 66 Qwen4 specs passed both Metal validators,
including a direct comparison of scores and invalid-cell sentinels
across the three kernels.

Widening gather groups from 256 to 512 or 1,024 saved less than 1.4 ms
per layer in a single-arm screen while using about 18 or 54 MiB more
shared workspace. A SIMD-parallel prefix-maximum and exponential
probe preserved the checked logits but increased the isolated stage
from 50.6 to 66.6 ms. Neither variant is enabled.

Raw full-model outputs are in `build/qwen4-sparse-ilp/`
(`register128k.log`, `register32k.log`, `scan-size128k.log`,
`register-production128k.log`, `register-production-specs.log`).

### Reuse SIMD query preparation for full sparse tiles

Full 32-row sparse selector tiles now use the existing SIMD prepare
kernel. A lane keeps the original FP32 accumulation order for the
normalization factor, while lanes distribute the elementwise
normalization and RoPE. Pool construction still precedes the raw-key
tail write. No workspace is added, and dense prefill, the width-one
decode path and partial sparse tiles retain their dispatch choices.
The scalar kernel remains available as the SIMD-width fallback.

In an isolated layer profile at 128K, sparse prepare took 13.0 ms with
the scalar kernel and 2.9 ms with the SIMD kernel. In a held-out
full-model ABBA at position 32,762, enabling only SIMD prepare cut
median W2048 time from 2,742.7 to 2,641.1 ms, with both pairs faster.
The separate 128K prepare-only panel contained a GPU-time outlier.

In a same-binary combined ABBA at position 128,680, W256 context
groups, two-pool scoring and SIMD prepare together cut median W2048
time from 3,064.9 to 2,847.4 ms (668.2 to 719.3 tok/s) versus the
previous W64 path. GPU time fell from 3,017.6 to 2,806.2 ms, with
both pairs faster. These rates cover the warmed 2,048-token suffix on
the M2 Max with UD-IQ4_XS and FP16 K/V. The final and four
teacher-forced continuation logit vectors matched bitwise in every
arm. Additional matched pairs at positions 32,764 and 32,765 give
full-tile replay coverage of all four pool-start residues across the
32K and 128K panels.

The production gate passed all 66 Qwen4 specs with Metal API and
GPU Validation, including the mixed dense-to-sparse fixture with a
partial tail in both K/V formats. A separate 128K production replay
matched all five logit vectors from the pre-change reference bitwise.

Raw outputs are in `build/qwen4-sparse-ilp/` (`prep-score128k.log`,
`prepare128k.log`, `prepare32k.log`, `combined128k.log`,
`prepare-residue-3.log`, `prepare-residue-4.log`,
`prepare-production-specs.log`, `prepare-production128k.log`).

### Sparse scorer and MTP follow-up probes

A four-pool scorer kept the exact score order and causal sentinels but
lost to the two-pool kernel on the isolated W32 path. At 128K positions
the median increased from 0.3510 to 0.4704 ms. At 256K it increased
from 0.6942 to 0.9345 ms. A 35-row holdout at 128K also lost, from
0.4416 to 0.5764 ms. The scratch kernel and replay logs are under
`build/qwen4-score-fourpool/`.

An uninstrumented Release target oracle exercised W2 commit and
rollback at positions 2,046 and 2,058 (pool-start residue two). After
each transaction, all four full greedy logit vectors matched a W1
continuation bitwise, for 16 matching vectors across dense and sparse
QSA. The rollback replay reuses the rejected slot for the same token
to check cache recovery on that tape.
Wider verification, different rejected proposals, and generation
throughput are outside this check. See
`build/qwen4-width-gate/rollback-release-fast.log`.

### Pair narrow resident IQ4_XS gate and up dispatches

The W1/W2 resident MoE path dispatches the two routed IQ4_XS
projections as adjacent planes of one grid. The workgroups use the
same NR4 math and write to separate views. This removes one dispatch
and its scheduling dependency per eligible layer. Each plane still
loads its own weights and activations. Compact staging and wider
batches keep their existing paths.

On an M2 Max, an isolated A/B over four real layers and 480 route
pairs improved all eight samples at each width. A warmed Release
panel on UD-IQ4_XS used two prompts, 128 generated IDs per sample,
and ABBA/BAAB ordering. Wall-clock rates use the 127 tokens after
the first token.

| Prompt | Greedy, tok/s | Native MTP, tok/s |
| --- | ---: | ---: |
| Crystal, 1,536 tokens | 54.89 → 55.96 | 67.83 → 71.16 |
| Prose, 88 tokens | 56.65 → 58.26 | 59.99 → 61.82 |

All 16 matched wall-clock pairs improved and their generated IDs
matched exactly. A separate 12-token greedy A/B matched full
logits bitwise for both prompts. Under Metal API and GPU Validation,
all 67 Qwen4 specs passed, and seven output IDs matched with MTP
crossing the sparse QSA boundary using FP16 KV. A separate
transactional replay at positions 2,046 and 2,058 confirmed that
rejecting a different proposal restores all ten modified QSA pool
rows and the next four full logit vectors bitwise.

The teacher-forced Release target probe starting at position 1,408
measured wall medians of 17.16, 23.43, 38.03, and 65.00 ms at W1–W4.
W2 used the transactional verifier. W3/W4 used ordinary widened
forward passes. Forcing split QSA in a separate W4 probe reduced
65.03 to 44.55 ms with identical IDs, equivalent to about 89.8
tok/s at full acceptance before draft and transaction costs.

On the same machine with the same two prompts, oMLX 0.8.5
(`8b153658`, MLX 0.32.5) ran a different checkpoint, oQ4e-mtp.
Warm averages at fixed draft depths 1, 2, and 3 were 98.90/85.95,
98.97/80.08, and 86.21/72.01 tok/s (Crystal/prose). The adaptive
policy averaged 95.68/85.15. The output bytes matched across these
oMLX settings. Traces put most of the round in the target, and
shortlist and copy-path ablations had smaller or prompt-dependent
effects. The depth comparison gives a reason to prioritize cheaper
W1/W2 target work over wider speculation on this tape.

A fresh stage profile on 16 replay positions with the pair enabled
attributed the largest W2 increases to the GDN input projection
(1.94 → 3.32 ms), routed down (1.63 → 2.96 ms), routed gate/up
(1.73 → 2.56 ms), and the head (1.29 → 1.99 ms). The complete mHC
category rose from 3.50 to 3.92 ms. These are medians from a
timestamp-encoder replay and help rank candidates. With counters
disabled the target GPU medians were 16.95 and 22.22 ms at W1/W2.

Raw evidence is in `build/qwen4-tg-sprint/` (`paired-tg-greedy.log`,
`paired-tg-mtp.log`, `paired-logits.log`, `paired-cutoff.log`) and
`build/qwen4-width-gate/` (`iq4-pair.log`, `paired-specs.log`,
`reject-pool.log`, `width-tg.log`, `qsa-w4-fixed.log`,
`stage-paired.log`, `omlx-depth.log`, `omlx-ablation.log`, `omlx-moe-ablation.log`).

A follow-up W2 Q4_K down probe supplied precomputed partner indices
for the 1,779 shared expert pairs in the 480-route-pair tape. It
reused each matched expert's packed NR4 weights across both input
rows. Four real layers were interleaved, and all 786,432 compared
values matched bitwise. With partner discovery already outside the
timed region, the candidate lost all eight adjacent A/B pairs
(34.93 → 37.12 ms GPU across the tape). This version is not enabled.
The scratch kernel, harness and results are under
`build/qwen4-width-gate/` (`q4_shared.metal`, `q4_shared.cr`,
`q4-shared.log`).

### Narrow Q4_K routed down load scheduling

An isolated Release probe on the M2 Max compared the stock NR4
kernel against an aligned 128-bit header load and a K=512
specialization that issues the packed loads for both Q4_K blocks
before accumulating either block. Each arm replayed 480 route
samples interleaved across four UD-IQ4_XS layers, with recorded
expert IDs and synthetic FP32 inputs. The probe used freshly
allocated shared weight buffers. Speedups are medians of eight
adjacent stock/candidate GPU-time ratios per width, balanced across
both orders.

| Variant | W1 | W2 |
| --- | ---: | ---: |
| Vector header only | 1.015× (5/8) | 0.991× (3/8) |
| Early packed loads | 1.100× (8/8) | 1.110× (8/8) |
| Early packed loads and vector headers | 1.116× (8/8) | 1.102× (8/8) |

All three variants matched the stock output bitwise on 4,718,592
compared values each across W1 and W2 with Metal API and GPU
Validation. The oracle also rejected a seeded wrong-block nibble
load. The adjacent A/A pairs varied by up to 2.8% after excluding
the first W1 pair containing the cold dispatch.

A same-binary full-model Release A/B then switched only the
resident K=512 W1/W2 routed down dispatch to early packed loads.
The panel generated 128 IDs on each prompt per run, with paired
ABBA/BAAB ordering and timing counters disabled.

| Mode and prompt | Stock → candidate, tok/s | Paired median gain | Faster pairs |
| --- | ---: | ---: | ---: |
| Greedy, Crystal | 55.35 → 55.76 | 0.33% | 2/4 |
| Greedy, prose | 56.71 → 57.59 | 1.17% | 4/4 |
| Native MTP, Crystal | 73.45 → 74.30 | 1.10% | 4/4 |
| Native MTP, prose | 65.00 → 65.72 | 1.33% | 4/4 |

Generated IDs matched in every arm. A separate greedy A/B also
matched hashes of all 12 full logit vectors per prompt with both
Metal validators enabled. Neither early-load variant cleared the
original 1.15× isolated promotion gate.

The probe and its logs are in `build/qwen4-q4-down-loads/`
(`release-ab.log`, `combined-ab.log`, `validation.log`,
`combined-validation.log` and `seeded-defect.log`). The full-model
logs are in `build/qwen4-tg-sprint/` (`q4-down-payload-greedy.log`,
`q4-down-payload-mtp.log` and `q4-down-payload-exact.log`).

### Enable early packed loads for resident routed down

The production Q4_K kernel issues the payload loads for both blocks
before accumulating either one. The dispatch is limited to
resident W1/W2 routed down projections from 512 to 2,048 channels,
using the existing 4-byte buffer alignment. Other shapes and
compact staging use their existing kernels. The specialization
adds no buffers and preserves the order of FP32 accumulation.

The integrated kernel won 8/8 Release pairs at both widths.
Median adjacent-pair speedups were 1.077× for W1 and 1.096× for
W2. Both Metal validators passed 4,718,592 bitwise comparisons
against the previous kernel. The focused Qwen4 suite passed 68/68
examples, including a 4-byte-offset W2 projection with repeated
and invalid expert IDs checked against the compact path and CPU.

The same-binary full-model Release A/B confirmed that the dispatch
was reached in both arms. The baseline arm substituted the previous
kernel at that dispatch. Each timed run generated 128 IDs.

| Mode and prompt | Baseline → integrated, tok/s | Paired median gain | Faster pairs |
| --- | ---: | ---: | ---: |
| Greedy, Crystal | 55.80 → 56.83 | 1.59% | 3/4 |
| Greedy, prose | 57.70 → 58.46 | 0.82% | 2/4 |
| Native MTP, Crystal | 70.75 → 73.34 | 3.86% | 4/4 |
| Native MTP, prose | 63.43 → 64.08 | 0.89% | 4/4 |

Every sequence matched, and 12 full greedy logit vectors per prompt
matched bitwise under Metal API and GPU Validation. The MTP gain
had the same sign in the earlier experiment and the integrated
A/B on both prompts. The greedy prose pairs were mixed.

The integrated logs are in `build/qwen4-q4-down-loads/`
(`production-release-ab.log`, `production-validation.log`, and
`production-specs.log`) and `build/qwen4-tg-sprint/`
(`q4-down-integrated-{greedy,mtp,exact}.log`).

### Fill both lane parities for W2 Q6_K mHC up

A Release probe on the 80 backbone Q6_K mHC up tensors tested 16-bit
payload loads and the number of output channels per SIMD group separately.
Two channels per group with byte loads improved W2 from 1.273 to 1.005 ms
across the 80 projections. Changing just the loads from bytes to 16-bit
words added 0.044 ms on W1 and 0.018 ms on W2 (median paired deltas,
12/12 slower on both widths). Four channels with 16-bit loads lost another
0.055 ms on W1 and 0.052 ms on W2, also in 12/12 pairs. All variants
matched 655,360 W1 and 1,310,720 W2 outputs bitwise under both Metal
validators. The oracle rejected an injected wrong result at the last
output. Its output guards remained intact in the unmodified runs.

The first full-model probe used the byte-load row pair only at W2.
It reduced target GPU time in 4/4 pairs on each prompt. Its wall-time
deltas were within the variability of the A/A blocks. This limits the
claim from the first probe to the target GPU stage.

The integrated path is restricted to W2, Q6_K, and 256 input by 8,192
output channels. Odd lanes compute the second output channel and
shuffle its partial sums onto the even lanes before reduction. Both
channels therefore use the same FP32 lane placement and reduction
order as the previous one-channel kernel. The integrated version
also omits the probe's W1 branches. It adds no buffers or weight
formats. The W1 path and other W2 shapes keep their existing dispatch.

On the same 80 tensors, the integrated kernel ran in 0.801 ms versus
1.275 ms for the previous kernel (1.59×, 12/12 pairs). The stock A/A
median absolute delta was 0.003 ms. Both Metal validators passed all
1,310,720 bitwise comparisons against the previous kernel, including
output guards. The focused Qwen4 spec suite covers the dispatch shape
with an offset output and guards.

The shared partial-dot helper was also checked through the fallback
one-channel kernel. It matched 1,310,720 outputs bitwise and moved the
paired median by 0.029 ms in its favor on the same 80 tensors. The
first integrated 64-output A/B against the original kernel reduced
median paired target GPU time per MTP round by 0.455 ms on Crystal
and 0.411 ms on prose (4/4 pairs each). The baseline arm in that
panel bypassed the batch entry validation, so use the matched
dispatch panel for end-to-end comparisons.

The matched Release panel used the same host validation and dispatch
code for both arms, changing only the pipeline and rows per group.
It ran four balanced A/B blocks and two A/A blocks per prompt, with
resident weights and native MTP. Each of the 24 runs per prompt
produced the same 64 token IDs and used the same number of verification
rounds.

| Prompt | Target GPU savings per round, paired median | Target A/A absolute median | TG, median of block means | TG gain, paired median | TG A/A absolute median |
| --- | ---: | ---: | ---: | ---: | ---: |
| Crystal, 1,536 prompt tokens | 0.939 ms | 0.196 ms | 68.60 → 71.58 tok/s | 2.54 tok/s | 1.51 tok/s |
| Prose, 88 prompt tokens | 0.872 ms | 0.292 ms | 66.71 → 68.60 tok/s | 2.48 tok/s | 3.31 tok/s |

Both metrics improved in every A/B block. Target GPU time improved in
both full-model panels. The prose TG gain in the matched panel was
within its A/A variability. The QSA cutoff check used a 2,050-token
prompt and crossed into sparse attention during MTP. All seven output
IDs matched with Metal API and GPU Validation enabled. The Qwen4 suite
passed all 68 examples with the same validation settings.

The logs are in `build/qwen4-mhc-ushort/` (`release.log`,
`integrated-{isolated,validation,specs,cutoff}.log`, and
`matched-full-w2.log`).

### Narrow MoE down and combine scheduling

At 51684b04, a Release probe replayed 480 recorded route pairs against
four resident UD-IQ4_XS layers with synthetic FP32 inputs. The control
used the K=512 routed Q4_K kernel, the shared Q8_0 projection, and the
ordered MoE combine. Two variants fused the three dispatches into one.
The nine-SIMD-group layout dedicated one group to each routed expert
and one to the shared projection for each four output channels. The
five-group layout ran two routed ranks per group. Both retained the
stock FP32 reduction and accumulation order.

The nine-group variant reduced W1 GPU time by 2.69% and 4.81% in two
balanced panels (8/8 and 7/8 pairs). It increased W2 time by 4.32%
and 4.35% (0/8 wins in both panels). The five-group layout lost all
eight pairs at each width, adding 28.98% at W1 and 20.91% at W2.
Neither fusion variant was integrated.

A separate probe kept the stock kernels and overlapped only the
independent down projections in a concurrent encoder. It used a
barrier before combine and another before reusing the workspace.
Across two balanced panels it won 16/16 pairs at each width.
Paired median GPU savings were 6.88% and 6.25% at W1 and 5.04%
and 4.70% at W2. Simple extrapolation to 40 layers gives about
0.12 ms per W1 step and 0.15 ms per W2 round. The experiment
does not measure decoder wall time or the cost of introducing
concurrent encoder segments in the complete graph. One W2 A/A
pair varied by 2.81 ms across the tape, exceeding the paired saving
on that tape. The W2 result repeated with held-out A/A variation
at or below 0.23 ms.

Each candidate matched 294,912 final floats bitwise with output
bounds checks, Metal API Validation, and Metal GPU Validation.
The oracle flagged an injected wrong final output. Benchmarks
used no per-dispatch timestamps. The source and logs are in
`build/qwen4-fused-down.8Mm0Qfhq/` (`probe.cr`, `stage.metal`,
`release.log`, `release-five.log`, `validation-five.log`,
`seeded-defect.log`, `concurrent.cr`, `concurrent-*.log`).

### Resident narrow MoE branch scheduling in the full graph

A Release probe at fb34af0f compared serial dispatch with two target
schedules on a 38-core M2 Max using resident UD-IQ4_XS. Both schedules
overlap the router and shared gate/up. The early schedule pairs shared
down with routed top-k. The late schedule pairs it with routed down.
Each schedule opens one concurrent encoder segment per layer, puts
buffer barriers between dependent dispatches, and resumes serial
encoding before the ordered combine. All three arms use the same
encoder wrapper in the scratch build. The draft graph is unchanged.

Each width and prompt ran 24 Release trials, with four matched pairs
per candidate and four A/A pairs. Each run returned the same 64 IDs
within its width and prompt. The table shows paired median candidate
minus serial latency. GPU time is per target step for W1 and per
target round for MTP. Wall time is per emitted token after the first.

| Prompt and mode | Early GPU | Early wall | Late GPU | Late wall | A/A absolute median GPU / wall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Crystal 1,536, greedy | +0.106 ms | +1.006 ms | +0.178 ms | +0.446 ms | 0.216 / 0.632 ms |
| Prose 88, greedy | -0.041 ms | +0.270 ms | +0.105 ms | +0.555 ms | 0.293 / 0.320 ms |
| Crystal 1,536, native MTP | -0.451 ms | +0.003 ms | -0.218 ms | +0.102 ms | 0.188 / 0.110 ms |
| Prose 88, native MTP | -0.167 ms | +0.283 ms | +0.290 ms | +0.203 ms | 0.194 / 0.142 ms |

Early improved target GPU time in all four Crystal MTP pairs. Its
wall time improved in two of those pairs and slowed in three of
four prose pairs. Late slowed every greedy pair across both prompts.
Neither schedule was integrated. The full-graph comparison measures
GPU scheduling and encoder transitions together.

The same logs show a separate host-side opportunity in scalar decode.
Across the 16 serial observations per prompt, median command-buffer
GPU time was 91.2% of greedy generation wall time on Crystal and
91.1% on prose. The respective wall-minus-GPU gaps were 1.58 and
1.56 ms per emitted token. In native MTP both ratios were 97.7%
and the remaining gaps were 0.30 and 0.31 ms per emitted token.
The ratios sum command-buffer durations and divide by generation
wall time. They do not measure shader occupancy or attribute the gap
to a specific host operation.

A three-arm control on the previous 480-route, four-layer tape
compared serial dispatch, a concurrent encoder adding a barrier
between every kernel, and a concurrent encoder overlapping both
down projections. Against serial, the barrier-only arm added
0.58 ms at W1 and 0.32 ms at W2 per tape. The overlap arm saved
1.72 ms at W1 and 1.40 ms at W2, eight wins in eight pairs at
each width. Median absolute A/A differences were 0.16 and 0.35 ms.
Both arms matched 294,912 final floats bitwise per arm with both
Metal validators enabled. The tape supports a local overlap gain
under these conditions.

Both validators also passed the full graph probe. The three arms
had identical full greedy logit digests across 12 generated tokens
on each prompt, matched all 32 MTP IDs per prompt, and matched all
seven output IDs after a 2,050-token prefix crossing the QSA cutoff.
Source and logs are in `build/qwen4-moe-overlap.wBzeekWV/` under
`snapshot/`, `summary.log`, `release-*.log`, `validation-*.log`,
and `barrier-*`.

### GPU reduction of short resident greedy logits

A Release A/B at 11baceb2 compared the direct Shared-buffer CPU scan
against the existing strict GPU reduction on an M2 Max with resident
UD-IQ4_XS, a context limit of 2,056 and fast prefill width 1,536.
Each trial generated 64 IDs and measured the 63 steps after the first
token. Each prompt ran 12 matched GPU-vs-CPU pairs and six A/A pairs.
Every arm produced the same 64 IDs per prompt. The measured candidate
ran 63 GPU reductions per trial and added no command buffers.

| Prompt | CPU scan wall/token | GPU reduction wall/token | Paired median saved | GPU wins |
| --- | ---: | ---: | ---: | ---: |
| Crystal 1,536 | 16.89 ms | 16.21 ms | 0.683 ms | 12/12 |
| Prose 88 | 16.45 ms | 15.78 ms | 0.683 ms | 11/12 |

Paired GPU time increased by 0.065 and 0.054 ms/token, respectively.
The paired wall-minus-GPU gap fell by 0.716 and 0.737 ms/token.
The A/A median absolute wall differences were 0.232 and 0.244 ms/token.
Median summed command-buffer GPU time as a share of wall time rose
from 91.2% to 95.4% on Crystal and from 90.8% to 94.9% on prose.
The host reads two 32-bit words per step in place of scanning 248,320
FP32 logits. The first-token path and the full-logits API keep their
existing behavior. The next step still needs the token ID on the host
for embedding and PLE input preparation.

With both Metal validators enabled, all 68 examples passed. The Release
CLI matched all 12 generated IDs per prompt against both validated A/B
arms, including the first token.

Logs and the A/B harness are in `build/qwen4-short-gpu-greedy.cDhwvSwZ/`.

### Select native MTP by measured decode cost

`qwen4-generate --mtp=auto` uses the native one-block draft on eligible
resident Metal graphs with a request budget of at least 32 output tokens.
Smaller requests and runs with session persistence use the greedy path
without draft seeding. Bare `--mtp` continues to select fixed W2
verification.

Auto times three W1 steps against the current prompt and uses their
median as its reference. The draft consumes each corresponding prefix
row without scoring. During W2, the comparison uses round wall time
divided by actual output count, excluding the output callback. Two
consecutive eight-round windows more than 5% slower per output than W1
trigger a one-way switch after committing the verified prefix. Draft
seeding and calibration still cost time on requests that start probing.

The old and refreshed Unsloth GGUF shards carry the same single-draft
metadata. With `--trace`, the CLI reports the route and a fingerprint
of the first 4 KiB of the draft's EH projection. The fingerprint
distinguishes these weight samples for diagnostics. Runtime selection
uses the measured cost. No filename or fingerprint is required for a
checkpoint to qualify.

The reference stays fixed for the request. Changes in context length or
GPU performance can affect the comparison, and a later increase in
draft acceptance cannot re-enable MTP after a switch.

Release checks on the M2 Max used the same 1,536-token Crystal and
92-token prose fixtures with 128 generated tokens. The two MTP modes
were interleaved in A/B/B/A order, reversed for the refreshed shard.
Generation speed after the first token, in tokens/s:

| Unsloth weights | Prompt | Greedy | Fixed MTP | Auto |
| --- | --- | ---: | ---: | ---: |
| Prior | Crystal | 55.56 | 80.56 | 79.58 |
| Refreshed | Crystal | 58.17 | 76.79 | 76.40 |
| Prior | Prose | 54.22 | 65.88 | 70.44 |
| Refreshed | Prose | 59.45 | 67.84 | 67.34 |

The table uses a single greedy reference and the median of two runs
per MTP mode. All 2,048 generated IDs across fixed and auto runs
matched the corresponding greedy reference. Auto kept W2 on the
128-token runs. The eight-token runs matched greedy without preparing a
draft. This panel checks policy behavior and parity on these fixtures.
The short series and single greedy reference limit conclusions about
the speed difference between weight revisions.

With Metal API and GPU validation enabled, a test harness injected
one wrong proposal and one correct proposal in separate runs near the
sparse-QSA boundary. It forced the handoff to W1 at positions 2,054
and 2,055, respectively. Each run matched all 48 greedy IDs. An early
stop during calibration also returned the expected three-token prefix.

The Release measurements and handoff logs are in
`build/qwen4-mtp-auto/`.

### Shared embedding work in the draft EH projection

The upstream Qwen4 MTP embedding contribution is shared by all four
hyperconnection streams. With the GGUF Q5_K EH matrix, the first eight
blocks of each row carry the embedding and the next eight carry the
stream hidden state. A Release prototype computed the embedding dot
product once per token and output row. It reused each decoded hidden
weight across the four hidden-state dot products for that token and
skipped input concatenation.

On an M2 Max, 12 matched GPU-timestamp pairs per width used the refreshed
Unsloth EH tensor and fixed FP32 activations. The full input preparation
and projection took 0.082/0.156 ms at draft width 1/2 on the baseline and
0.085/0.183 ms on the candidate. The candidate won 4/12 and 0/12 pairs.
Its largest difference against the baseline was 2.98e-7. Its largest
difference against FP64 on sampled rows was 1.27e-7. In full Release
runs on Crystal and prose, all 1,024 generated IDs matched the refreshed
checkpoint's greedy reference. Startup variation made the full-run
timings inconclusive. The isolated regression and the small absolute
cost of EH leave the existing runtime projection in place. Metal API
and GPU validation passed the isolated projection at both widths. The
patch, isolated probe and logs are under `build/qwen4-native-mtp/`.

### Two native proposals on the greedy trajectory

`experiments/qwen4/qwen4_mtp_depth_probe.cr` rolls the same draft block
forward a second time using its own four-stream residual before the head.
This follows the depth-two input dependency in the T-Head SGLang
implementation at `2265782a8ee1a22755b10cd6286080b148cd4d01`. The probe
discards the trial attention row and verifies recovery against a run
that makes only the first proposal. The target generates in W1
throughout. For each fixture the probe emits 96 greedy IDs and scores
94 starts with two future target IDs. Replay follows each width's
accepted prefixes over those same 94 anchors.

| Weights | Prompt | Neither | First only | Both | W2 outputs/round | W3 outputs/round |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Prior | Crystal 1,536 | 12 | 29 | 53 | 1.918 | 2.474 |
| Refreshed | Crystal 1,536 | 11 | 18 | 65 | 1.880 | 2.474 |
| Prior | Prose 92 | 33 | 41 | 20 | 1.649 | 1.918 |
| Refreshed | Prose 92 | 36 | 25 | 33 | 1.649 | 1.958 |
| Prior | Math 41 | 13 | 33 | 48 | 1.880 | 2.186 |
| Refreshed | Math 41 | 15 | 12 | 67 | 1.808 | 2.474 |

The first-proposal control matched all 564 IDs after trial-row
rollback. All 576 target IDs matched the control. The 384 Crystal and
prose target IDs also matched the frozen greedy references in
`build/qwen4-mtp-auto/panel.jsonl`. The second draft step with rollback
cost 2.08–2.14 ms in median wall time across these fixtures. With both
Metal validators enabled, the 2,050-token cutoff fixture crossed the
sparse-QSA boundary, matching all 16 greedy and 14 first-proposal IDs
against the control. All 72 Qwen4 specs passed under the same validators.
This replay measures agreement and proposal cost. It excludes target W3 execution,
state transactions and draft catch-up after accepting two proposals.

At 2.474 outputs per round, refreshed Crystal would need a full W3
round under 32.2 ms to exceed the measured 76.79 tok/s fixed W2.
Subtracting the two standalone draft steps gives about 27.9 ms
for the W3 target and remaining overhead. Even the historical widened
W3 target alone took 31.97 ms. W2 stays in production. Revisit depth two
when a transactional W3 measurement meets the budget on the same
fixtures.

The six Release traces are in `build/qwen4-native-mtp/depth.jsonl`.
The probe takes the GGUF backbone and PLE paths, a JSON object mapping
fixture names to prompt IDs, a fixture label and an output count. The
panel used the frozen `build/qwen4-mtp-1207/prompts.json` for Crystal
and prose and the probe's built-in math prompt.

## Stream the first MTP token before final draft seeding

The target's final prefill chunk already determines the first greedy ID.
Emit it while retaining the captured target residuals. On continuation,
blk.40 consumes those residuals before verification begins. If the caller
stops on the first ID, the decoder skips seeding the final prompt chunk.
This applies to fixed MTP and to auto mode when it starts an MTP probe.

An A/B/B/A Release panel with the refreshed UD-IQ4_XS checkpoint matched
all 128 greedy IDs on every arm for both prompts. Medians were measured
from output callbacks. Steady TG excludes the first-to-second interval.

| Prompt | First-to-second gap before → after | Steady TG before → after |
| --- | ---: | ---: |
| Crystal 1,536 | 26.74 → 82.80 ms | 77.41 → 77.85 tok/s |
| Prose 92 | 26.19 → 29.51 ms | 69.58 → 68.79 tok/s |

The extra 56.1 ms on Crystal and 3.3 ms on prose estimate how much draft
work moved past the first callback. Seconds of model paging variation
dominated absolute TTFT in this panel. Total generation work with a
continuing callback stays the same. Throughput measured from the first
callback includes the deferred seed and can consequently read lower.
Raw results are in `build/qwen4-w2-ple/first-release.jsonl`.

With both Metal validators enabled, a 2,050-token prompt followed by
16 outputs matched the greedy continuation through the sparse QSA
boundary. Auto MTP cancellation on the same prompt emitted the correct
first ID and left the draft at 1,536 while the target stopped at 2,050.
All 72 Qwen4 specs passed under both validators. The cutoff and
cancellation traces are `first-cutoff.jsonl` and `first-cancel.jsonl`
in the same directory.

The narrow target PLE and output mHC experiments preserved the tested
greedy IDs, with no repeatable end-to-end gain across both prompts.
Skipping the unscored first attention output in the draft's W2 catch-up
preserved the proposal trace and saved 23–33 µs of draft GPU time.
Forcing the existing FP32 matrix kernel for the draft's narrow EH
projection added GPU time at W1 and W2. The production kernels stay
on the existing paths. Raw panels and trial patches are in
`build/qwen4-w2-ple`.

## Decode both Q4_K scale and minimum bytes together

The resident routed-down kernel for the 512-to-2,048 projection
decodes the metadata for both adjacent 32-value sub-blocks in
parallel. The low sub-blocks use six-bit fields. The high sub-blocks
combine four bits from the last header word with two bits from
the earlier words. The packed operations leave the FP32 dot
products and their accumulation order unchanged. The generic and
compact kernels retain the independent per-sub-block decoder.

The isolated Release panel interleaved eight real model layers,
varying the routed expert and FP32 activation. Its W2 tape shares
four of eight experts between tokens. Twelve order-balanced
pairs per width produced the following median stock/candidate
GPU-time ratios.

| Candidate | W1 | W2 |
| --- | ---: | ---: |
| Interleave four rows of packed Q4_K weights | 0.967× (2/12) | 0.996× (3/12) |
| IQ4_XS paired gate/up constant lookup table | 0.911× (0/12) | 0.885× (0/12) |
| IQ4_XS paired gate/up SIMD shuffle lookup | 0.326× (0/12) | 0.277× (0/12) |
| Decode Q4_K metadata in pairs | 1.350× (12/12) | 1.307× (12/12) |

The Q4_K interleave keeps the byte count. In the stock layout each
SIMD group already loads one contiguous 32-word region per row and
block. In separate timing controls, replacing the Q4_K payload load
with data-dependent synthetic values ran at 0.955× at W2. Replacing
the scale decode with a simpler expression that depends on all three
header words ran at 1.399×. Those controls can also affect register
liveness and instruction scheduling. The exact metadata candidate
matched all 2,359,296 Release outputs and all 786,432 outputs checked
with Metal API and GPU validation, including invalid expert IDs.
The Release A/A median differences were 0.56% at W1 and 0.37% at W2.

The full Release panel used the refreshed Unsloth UD-IQ4_XS
checkpoint with FP16 KV and the same-binary dispatch switch.
It measured the interval from the second output callback to the
last, excluding the deferred draft seed. The comparison retained
every timed arm, including the first negative prose pair. The
MTP order `BABABBAAABBABAAB` includes six adjacent mixed pairs
and two same-arm controls per prompt. The greatest absolute
same-arm change was 2.32% on Crystal and 1.03% on prose. Thus the
isolated A/B establishes the kernel win, and the full panel
estimates the smaller end-to-end effect at its measured noise level.

| Prompt and mode | Baseline → candidate, median tok/s | Median paired gain | Paired wins |
| --- | ---: | ---: | ---: |
| Crystal 1,536, greedy | 59.51 → 60.85 | +1.27% | 3/4 |
| Prose 92, greedy | 61.09 → 62.27 | +2.06% | 4/4 |
| Crystal 1,536, fixed MTP | 77.21 → 79.13 | +1.76% | 5/6 |
| Prose 92, fixed MTP | 68.28 → 70.34 | +2.25% | 5/6 |

The greedy order was `ABBABAAB`. Every timed run matched all 128
tokens of the corresponding baseline greedy continuation. The raw
panels, isolated kernel probes and test scripts are under
`build/qwen4-q4-decode/`.

With Metal API and GPU validation, all 72 Qwen4 specs passed.
The routed-down spec compares the independent compact decoder
and the paired decoder over 512 boundary header combinations per
expert, plus its original randomized blocks. A/B also matched
hashes of 12 full FP32 logit vectors per prompt in greedy mode,
and all 16 continuation IDs on a 2,050-token prompt that crossed the
sparse QSA cutoff in fixed MTP mode.

## Reuse the packed bytes of adjacent Q5_K sub-blocks

The routed expert kernel reads the high-bit byte once per lane and
reuses each low-bit byte for its two adjacent sub-blocks. The lane
still visits the same input elements in the same order. Each weight
uses the original FP32 scale and minimum expression, and the SIMD
reduction is unchanged. The dispatch shape and buffer layout stay
unchanged.

The isolated Release probe used the actual refreshed blk.40 Q5_K
expert tensors. Gate and up project 2,048 to 512 and down projects
512 to 2,048. Each step routes one token to eight experts, with
non-overlapping expert sets on adjacent steps. Each timing samples
32 steps. The three projections together took 197.52 → 145.38 µs
per step, a 1.355× median paired speedup with 12/12 wins. The A/A
median absolute difference was 0.23%. A two-output-row variant with
the same byte reuse took 145.64 µs in its own panel and adds no clear
gain. A control that omitted the input loads took 123.93 µs and
changed the arithmetic, so it serves only as a timing comparison.
The exact variants each matched all 786,432 Release outputs and
294,912 outputs under Metal API and GPU validation bitwise,
including the invalid-route NaN case.

The full Release smoke test used fixed MTP, FP16 KV and a same-binary
`ABBA` switch with 64 outputs per run. All four pairs won, with
paired changes of +0.36% and +1.67% on Crystal and +1.31% and +1.02%
on prose. All generated IDs matched the corresponding greedy
control. This short panel can catch a regression and its size
cannot isolate a roughly 52 µs saving in a full MTP round. Raw
results are under `build/qwen4-draft-q5/`.

All 72 Qwen4 specs passed under Metal API and GPU validation. On the
2,050-token cutoff prompt, greedy and both MTP arms produced the same
16 continuation IDs through position 2,065 under the same validators.
An independent integer check matched every lane mapping and all
524,288 packed-byte and high-bit combinations.

## Pack narrow GDN Q5_K weight loads

The W1/W2 2,048-to-12,288 GDN input projection loads the Q5_K
payload as three eight-byte words per lane and block, then extracts the
same codes in the original FP32 accumulation order. Dispatch requires an
eight-byte-aligned mapped tensor. The 176-byte block stride, offsets of
the high and low payloads, and lane offsets all preserve this alignment.
The scalar entry point and wider projection paths remain available.

Each Release probe interleaves eight real GDN tensors, totaling 132 MiB.
On a holdout set for the final dispatch implementation, the original and
packed W1 GPU medians were 455.0 and 441.6 µs (24/24 paired wins).
At W2 the scalar wrapper and packed implementation took 851.8 and
823.0 µs (21/24 wins). Median paired savings were 13.1 and 30.8 µs
per eight layers. An A/B/A control comparing the factored scalar wrapper
to the original had a −1.0 µs median paired difference within 10.9 µs
A/A variation. The output checks included all rows of both tokens.

Keeping both queries in one threadgroup without sharing the unpacked
weights did not improve the stock W2 kernel (−0.09 µs paired saving,
12/24 wins). The full-coverage control that shifts the second query's
rows by half the matrix was 43.0 µs slower than the co-located candidate.
This counts both colocation and traversal effects. A deliberate
half-grid arm left exactly half the output words unwritten and was
caught by the sentinel check. Aliasing all rows to a single physical
row made the stock geometry slower, so it is not a useful arithmetic
floor. Additional vector input loads did not improve the packed payload
result reproducibly. Raw probes are under `build/qwen4-w2-gdn/`.

On M2 Max with the updated Unsloth UD-IQ4_XS checkpoint, Release
A/B/B/A panels used the same binary, FP16 KV, and 128 output tokens per
run. Steady TG excludes the first inter-token gap.

| Prompt | Mode | Scalar tok/s | Packed tok/s | Paired wins |
| --- | --- | ---: | ---: | ---: |
| Crystal (1,536 tokens) | greedy | 61.30 | 61.63 | 2/2 |
| Prose (92 tokens) | greedy | 61.12 | 62.01 | 1/2 |
| Crystal (1,536 tokens) | MTP | 78.62 | 79.27 | 2/2 |
| Prose (92 tokens) | MTP | 70.19 | 70.83 | 2/2 |

All 128 continuation IDs agreed with scalar greedy in every timed run.
The full-model differences are small, and the paired operator probe is
stronger evidence for the speedup. Metal API and GPU validation passed
all 72 Qwen4 specs and the separate packed operator probe.
The 12 full FP32 logit vectors per prompt matched bitwise. Both MTP
arms matched all 16 greedy IDs on the 2,050-token prompt through the
sparse-QSA cutoff under the same validators.

A split-half W2 kernel shared unpacked codes between tokens and
preserved every compared output bit. Its byte-load version saved
50.1 µs per eight layers against the original scalar kernel in
24/24 pairs. Direct comparisons with the packed production kernel
changed sign with run order. A holdout set showed a 78.9 µs benefit
with 18/24 wins in one order, within its 97.0 µs A/A variation, and
roughly 5 µs in the reverse order. Using packed loads inside the
split-half kernel was 28.7 µs slower than the production kernel
(1/24 wins). The split-half experiments stay out of production.

A follow-up on eight different layers (138,412,032 bytes) swapped the
packed and scalar W2 kernels between the baseline and middle slots.
The packed kernel saved 25.8 and 26.8 µs in the two orders, winning
43/48 pairs in total. Scalar against itself showed a 1.0 µs signed
median difference. See `build/qwen4-w2-gdn/prod-reverse.jsonl`.

## Paired IQ4_XS codebook for narrow routed projections

Each byte in an IQ4_XS weight block encodes two signed codebook entries.
The resident paired gate/up kernel now looks up both entries together
in a 256-entry threadgroup table. The entries are exactly representable
in `half2`; the kernel converts them back to FP32 before the existing
multiply, accumulation and reduction sequence. The table costs 1 KiB
per threadgroup and is initialized by the existing 128 threads before
the existing barrier. Wider and compact routes still use the 16-entry
FP32 codebook in the single-projection kernel.

On an eight-layer M2 Max Release holdout, with four of the eight expert
routes shared between the two W2 tokens, the paired projection kernel
ran 1.185× faster at W1 and 1.133× at W2 (12/12 wins each).
Median absolute A/A variation was 0.95% and 0.33%, respectively.
All 1,179,648 output words matched, including invalid-expert NaNs.
An earlier panel also found the 256-entry FP32 pair table flat or slower
and the signed-byte pair table 12% slower at W2. See
`build/qwen4-iq4-pairlookup/{production,half,float,char}.jsonl`.

In the full-model same-binary Release A/B/B/A on the updated Unsloth
UD-IQ4_XS checkpoint, each arm generated 128 tokens with FP16 KV.
Steady TG excludes the first inter-token gap.

| Prompt | Mode | Previous tok/s | Pair table tok/s | Paired wins |
| --- | --- | ---: | ---: | ---: |
| Crystal (1,536 tokens) | greedy | 61.31 | 62.00 | 2/2 |
| Prose (92 tokens) | greedy | 62.97 | 63.96 | 2/2 |
| Crystal (1,536 tokens) | MTP | 79.61 | 79.84 | 2/2 |
| Prose (92 tokens) | MTP | 71.12 | 71.95 | 2/2 |

Every arm matched the 128 baseline greedy IDs. The Crystal MTP change
was only 0.29% on the median. The larger repeatable effect was in the
projection probe. A W8 probe of the single-projection kernel matched
3,145,728 words bitwise and measured a 1.005× speed ratio.
See `build/qwen4-iq4-pairlookup/{model-greedy,model-mtp,unpaired-w8}.jsonl`.

Under Metal API and GPU validation, both arms produced identical
full-logit digests for 12 FP32 vectors per prompt. Both MTP arms
matched 16/16 greedy IDs across the sparse-QSA cutoff. All 72 Qwen4
specs passed with both validators enabled.

Sharing the decoded scale between adjacent SIMD lanes preserved all
1,179,648 output words but increased time by 22% at W1 and 21% at W2
(0/12 wins per width). See `build/qwen4-iq4-pairlookup/share-scale.jsonl`.

A separate Q6_K output-head probe used all 417,177,600 bytes of the
deployed matrix and checked 1,489,920 row scores bitwise, tile winners,
and the final argmax. Using packed four-byte weight loads at two-byte
alignment cost 0.161 ms at W2 (0/12 wins against the 1.867 ms baseline).
Changing the tile height only shifted time by a few microseconds.
See `build/qwen4-q6-head/panel.jsonl`.

Reusing the input fragment across six output rows per SIMD group in
the W2 head saved 0.149 ms (1.869 to 1.721 ms, 12/12 paired wins,
0.003 ms absolute median A/A variation). Every tile winner's score
bits and ID and both final winners matched for all three input pairs.
This result is operator-only. See `build/qwen4-q6-head/xreuse.jsonl`.

### Input reuse across Q6_K MTP head rows

The native draft and target verifier share the Qwen4 greedy-head
implementation. Each SIMD group loads an input fragment once and uses it
for six output rows, preserving each row's accumulation order. The
shared entry point used by other models retains one row at a time.

On M2 Max in Release, the deployed 417,177,600-byte vocabulary matrix
saved 0.037 ms at W1 and 0.150 ms at W2, with 12/12 matched wins and
median absolute A/A differences under 0.002 ms. Each tile winner's ID
and score bits matched for three independent activations at both widths.
In the full Crystal MTP graph, rotating four configurations across 63
identical rounds saved a paired median of 0.165 ms of combined draft
and target GPU time with the head change alone (48/63 rounds).
With both Q5_K kernels held at the experimental NR2 setting, the head
saved 0.180 ms (48/63).

In a Release A/B panel on 1,536 Crystal tokens and 92 prose tokens,
the head won 4/4 wall-clock pairs per prompt. Median steady MTP
throughput rose from 80.53 to 81.67 tok/s on Crystal and from 71.21
to 72.54 tok/s on prose. Including the first generation gap and its
draft preparation, those medians were 77.04 to 78.15 and 70.63 to
71.94 tok/s. All 128 generated IDs per run matched the respective
greedy reference.
The 73-example Qwen4 spec suite passed with Metal API and GPU Validation.

The full-graph comparison rejected the two-output-row Q5_K GDN
projection. It added 0.052–0.054 ms of combined GPU time per MTP round
with either head, despite isolated gains. The combined experiment also
lost all four Crystal greedy wall-clock pairs. The accepted Q5_K
projection remains the packed one-output-row kernel. In the combined
experiment, 12 full FP32 output vectors per prompt agreed bitwise, and
MTP matched 16 greedy IDs through the sparse QSA cutoff under both Metal
validators.

Raw runs are in `build/qwen4-row-reuse/` (`head-prod.jsonl`,
`q5-prod.jsonl`, `timeline-mtp.jsonl`, `model-headwall.jsonl`,
`model-logits.jsonl`, `model-cutoff.jsonl`, `production-specs.log`).

### Parallel final reduction for strict greedy

Resident greedy still writes the full FP32 logits. Its final GPU
reduction now scans the tile partials with one 256-thread group. The
SIMD reductions preserve the lowest ID among tied scores and propagate
the flag for any non-finite logit. The first reduction pass is unchanged.

On M2 Max with 248,320 logits, the two reduction passes took 87.75 us
with the serial final pass and 17.96 us with the parallel final pass.
The paired median saving was 69.8 us (24/24 wins, 0.21 us A/A median
absolute variation). All 180 isolated checks passed with both Metal
validators, including partial tiles, ties, NaN and both infinities.

In the Release Crystal greedy run, the two alternating orders over the
same 117 eligible token steps had median GPU savings of 25 and 151 us.
The pooled paired median was 116 us (77/117 faster). The separately run
all-serial and all-parallel arms gave a paired GPU median of 107 us.
All 128 generated IDs matched in every run. There was one homogeneous
wall-clock pair, which measured 59.36 to 59.88 tok/s.
With both validators enabled, the production MTP head matched all 16
serial-final greedy IDs from a 2,050-token prompt across the sparse
QSA cutoff.

See `build/qwen4-row-reuse/strict-simd.jsonl`, `strict-simd-validated.jsonl`,
`strict-model-greedy.jsonl`, `production-cutoff.jsonl` and
`production-specs.log`.

### Reuse the batched QSA pool kernel during W1 decode

W1 now closes a QSA index pool with the same kernel as wider batches.
The dispatch reads the newest projected key and the preceding raw keys
from the tail ring before cache preparation can overwrite the ring.
The pool mean, FP32 RMS accumulation, and RoPE position are preserved.
This removes one dispatch per QSA layer on every fourth decode step and
removes the intermediate pool-mean workspace.

On M2 Max, ten isolated old mean and norm/RoPE sequences took 330 us,
compared with 116 us for the batched kernel (median saving of 214 us,
28/28 paired wins). The Release Crystal runs used 1,536- and
1,537-token prompts to shift the closing phase. Across eight comparisons,
the median GPU cost of closing a pool above the two neighboring
non-closing steps fell by 169–339 us. The four separate whole-run
wall-clock pairs split 2/4, so the improvement is established at the
GPU stage and the change in total tok/s is within run-to-run variation.
Every run preserved all 128 continuation IDs against its reference.

An isolated parity test compared pooled keys and attention outputs
bitwise after ring wrap and after rejecting and replaying a pool-closing
row. It covered FP32 and FP16 KV with per-row and batched sparse routes
under Metal API and GPU validation. At the dense-to-sparse QSA cutoff,
the A/B probe matched all 16 sets of FP32 logits bitwise, and the final
Release build matched all 16 greedy and MTP IDs against the baseline.
All 73 Qwen4 specs passed with both Metal validators enabled.

See `build/qwen4-w1-pool/summary.log`, `code-1536.jsonl`,
`code-1537.jsonl`, `isolated.log`, `parity.log`, `cutoff-logits.jsonl`,
`production-cutoff.jsonl`, and `production-specs.log`.

### Specialize the BF16 QSA indexer projection for W2

The BF16 2,048-to-128 projection uses two FP32 accumulators per lane
for a two-token batch. The fixed shape removes the runtime token loop
and uses aligned 16-bit loads. It keeps the general BF16 kernel's column
order, SIMD reduction, and 32 threadgroups. Other shapes keep their
existing dispatch.

On M2 Max, an isolated Release probe on 11 real UD-IQ4_XS indexer
tensors measured a median of 33.18 to 10.84 us per dispatch, with 32/32
paired wins. The A/A median difference was 0.02 us. All 11,264 outputs
matched the general kernel bitwise across six probe variants. Changing
only the threadgroup geometry was slower.

The full Release MTP panel used Unsloth `400b9113` UD-IQ4_XS, FP16 KV,
and fast prefill. The arms reused a warmed weight mapping and created
fresh decoder state. Steady TG went from 80.67 to 81.57 tok/s on the
1,536-token Crystal prompt and from 71.25 to 71.82 tok/s on the 92-token
prose prompt. Paired medians were +1.25% and +1.08%, with three wins in
four pairs on each prompt. All 128 continuation IDs per run matched.
TTFT varied within the controls. Full wall time was flat on Crystal
and the paired median on prose fell by 0.90%.

Under Metal API and GPU validation, the A/B matched all 16 continuation
IDs and every speculative round record on Crystal, prose, and at the
dense-to-sparse QSA cutoff. A separate selection trace showed 103
binding calls for the corresponding W2 kernel in each arm: 100 for
target verification and three for draft catch-up. The projection spec
checks the fixed shape bitwise against two separate BF16 GEMVs.

See `build/qwen4-w2-indexer-bf16/summary.log`, `micro.jsonl`,
`shared-ab.jsonl`, `shared-validation.jsonl`, `selection-summary.log`,
and `production-specs-retry.log`.

### Increase Q8_0 GDN beta/alpha occupancy at W1 and W2

For the 2,048-to-64 projection, use one output row per SIMD group
and launch two SIMD groups per threadgroup. This increases the grid
from four to 32 threadgroups and preserves the per-lane dot products
and SIMD reduction. The generic Q8_0 kernel is used for wider batches.

An isolated Release replay on 30 real UD-IQ4_XS GDN tensors on M2 Max
measured 8.86 to 3.57 us on W1 and 12.38 to 4.76 us on W2. Each width
won all 16 pairs against the generic path, with A/A paired median
differences of 0.01 and 0.05 us. All 7,680 W1 and 15,360 W2 output values
matched the reference bitwise across the seven tested variants. Offset
views and output canaries were included.

Against the preceding BF16-indexer baseline, a Release panel with the
same warmed weights and fresh decoder state measured the following
paired median steady-generation changes:

| Prompt | Greedy | MTP |
| --- | ---: | ---: |
| Crystal, 1,536 input tokens | +2.14% (3/4) | +0.06% (3/4) |
| Prose, 92 input tokens | +0.49% (1/2) | +1.42% (2/2) |

All 128 continuation IDs in each Release arm matched its reference.
The Crystal MTP and prose greedy changes were within run-to-run
variation. End-to-end time was mixed on Crystal.

A separate full-model crossover alternated the kernel every decode
round. Complementary runs used the opposite kernel at the same input
position. Only target command buffers were GPU-timed, with identical
prefill, continuation IDs and MTP decisions. This checks that the
local gain survives the graph, where the earlier 64-SIMD-group
variant lost seven of eight GPU pairs.

| Prompt | W1 target GPU saving | W2 target GPU saving |
| --- | ---: | ---: |
| Crystal | 0.193 ms (2/2 pairs) | 0.157 ms (2/2 pairs) |
| Prose | 0.172 ms (1 pair) | 0.174 ms (1 pair) |

The largest absolute Crystal A/A pair median was 0.020 ms. W1 pairs
compared 95 positions each, and W2 pairs compared 50 Crystal or 57
prose positions. The crossover supports a target GPU gain at both
widths. End-to-end Crystal MTP remains within the timing variation.
Both Metal validators passed the 73-example suite, the W1/W2 bitwise
NR4 comparison with offset views, and the paired continuation checks
on Crystal, prose and across the QSA cutoff.

See `build/qwen4-beta-alpha-probe/summary.log`, `model-summary.log`,
`shared-ab.jsonl`, `crossover-summary.log`, `shared-validation.jsonl`,
and `production-specs.log`.

### Narrow Q5_K arithmetic ablation

The packed Q5_K GDN input projection was timed against three
diagnostic approximations and an exact bitmask rewrite. The Release
probe rotated eight real matrices (132 MiB of weights) and balanced
16 adjacent pair orders per variant. The table extrapolates measured
paired medians to the 30 GDN layers.

| Probe variant | W1 isolated saving across 30 layers | W2 isolated saving across 30 layers |
| --- | ---: | ---: |
| Omit activation sums | 0.018 ms | 0.088 ms |
| Omit high-bit contribution | 0.035 ms | 0.125 ms |
| Substitute for scale/min decoding | 0.051 ms | 0.168 ms |
| Exact bitmask rewrite | <0.001 ms | 0.010 ms |

The approximations intentionally change the projected values. Their
savings measure these particular ablations, including compiler
effects, and cannot be added or treated as gains for an exact kernel.
The exact rewrite matched the stock kernel on 393,216 W1 and 786,432
W2 compared values, including offset views, and won only 9/16 pairs
at each width. Keep the existing packed projection. See
`build/qwen4-q5k-knockouts/summary.log`, `w1.jsonl`, and `w2.jsonl`.

### Narrow Q5_K working-set ablation

Two Release probes retained the packed projection's launch grid and
arithmetic while changing the addresses it loads. Both rotated eight
real GDN matrices from the Unsloth UD-IQ4_XS checkpoint on an M2 Max
on AC power. The weight probe compared the 132 MiB working set with
22 KiB of weights by masking the row index. A full-size matrix tiled
with the same two rows separated address reuse from differences in
weight values. The activation probe kept the real weights and pointed
both slots at the same input row. Runtime masks kept each comparison
on the same diagnostic pipeline.

| Diagnostic | Paired W2 minus W1, full addresses | Paired W2 minus W1, reused addresses | Median paired reduction of the gap |
| --- | ---: | ---: | ---: |
| Real weights vs. two rows per layer, 24 panels | 47.435 us | 47.602 us | -0.333 us |
| Tiled weights vs. the same two rows, 24 panels | 47.370 us | 47.602 us | -0.365 us |
| Distinct input addresses vs. one input row, 20 panels | 47.660 us | 47.839 us | -0.160 us |

The stock gaps in the two runs were 47.242 and 47.724 us. The
absolute A/A paired median gap differences were at most 0.195 us.
Both Metal validators passed the output canaries and all 884,736
bitwise comparisons per control, including stock vs. unmasked and
equal-value full vs. compact addresses.

The roughly 47 us width penalty survives both forms of address reuse.
This rules out working-set size as its principal driver under this
repeated-dispatch probe. It does not separate execution throughput,
occupancy or on-chip load cost, and it does not measure DRAM traffic
in the full decoder. Keep the existing packed path. See
`build/qwen4-q5k-working-set/summary.log` and
`build/qwen4-q5k-input-reuse/summary.log` with their adjacent validation
and timing logs.

### Batch the BF16 PLE projections during MTP verification

Use the existing batched PLE convolution for two-row verification when
both projections are BF16 and have the measured 2,048-to-8,192 and
2,048-to-2,048 shapes. The fixed-width BF16 projection used by the QSA
indexer now also handles these two outputs. Each SIMD group loads a
weight once for both accumulators and retains the scalar column order
and SIMD reduction. The batched convolution reads prior rows from
the history ring and new rows directly, then leaves both rows in the
same ring slots as the two scalar calls.

On M2 Max with the Unsloth UD-IQ4_XS checkpoint, a Release crossover
alternated the candidate by verification round and compared the same
positions in complementary runs. Each pair had identical continuation
IDs and MTP proposals and acceptance decisions. These are paired
medians of GPU time for the full W2 target command, excluding the
draft and host overhead.

| Prompt | A/A difference | Existing generic BF16 batch savings | Fixed-width BF16 batch savings |
| --- | ---: | ---: | ---: |
| Crystal, 1,536 input tokens | 0.027 ms | -0.083, +0.048 ms | +0.199, +0.291 ms |
| Prose, 92 input tokens | 0.028 ms | +0.110, +0.050 ms | +0.368, +0.271 ms |

The fixed-width probe compared 50 Crystal or 57 prose positions per
pair. The generic batch probe did not consistently improve Crystal
and its separate A/A magnitudes were 0.037 and 0.014 ms. The paired
BF16 spec compares all three output shapes bitwise against two scalar
GEMVs with output canaries. The PLE specs also compare W2 and the following W1
rows bitwise against scalar PLE across a history ring wrap. The production
BF16 fixture reaches the first W1 read of the wrapped slot. All 74
Qwen4 specs passed under Metal API and GPU Validation. See
`build/qwen4-ple-exact/qwen4-specs-wrap.log`.

Under the same validators, full-model MTP matched the first 96 stock
continuation IDs on each of the Crystal, prose and 2,050-token QSA
cutoff prompts. All three stock runs included rejected proposals.
On the cutoff prompt, production MTP and greedy matched all 128
continuation IDs while crossing into sparse QSA.

With command-buffer timing disabled, three paired 96-token Release
runs per prompt gave median TG of 77.42 to 78.39 tok/s on Crystal
(paired gains +1.90%, +1.25%, -0.30%) and 73.32 to 73.96 tok/s on
prose (+0.04%, +1.56%, +1.20%). The A/A controls were -0.04% and
+0.13%. All eight pairs matched both continuation IDs and MTP decisions.
See `build/qwen4-w2-ple-release/summary.log` and `release.jsonl`.

See `build/qwen4-w2-ple/crossover-summary.log` and
`build/qwen4-w2-ple-pair/crossover-summary.log` with their adjacent
JSONL records, `production-specs.log` and `production-validation.log`.

A separate crossover batched the unmerged output-head mHC projection
at W2. Crystal saved 0.008 and 0.012 ms, against an A/A difference of
-0.003 ms. Prose saved 0.144 and 0.039 ms, against an A/A difference
of 0.050 ms. Generated IDs and verification decisions matched in all
four pairs. The measurements do not establish an end-to-end gain
for this change. See `build/qwen4-w2-head-mix/crossover-summary.log`.

### Narrow decode geometry and router selector ablations

These experiments used the 1,536-token Crystal and 92-token prose
fixtures on M2 Max with the Unsloth UD-IQ4_XS checkpoint. Each
crossover paired identical target positions with alternating enabled
and disabled dispatches. All pairs matched continuation IDs and MTP
proposals and acceptance decisions.

- **mHC down/inject.** Two output rows per threadgroup instead of four
  saved 0.093–0.148 ms on W1 across the four crossover pairs. Crystal
  W2 changed by -0.048 and +0.096 ms in the savings convention.
  With GPU timing disabled, the median paired greedy throughput gain
  across four pairs was +0.275% on Crystal and -2.166% on prose.
  A/A changes were -0.006% and +0.418%. The two negative prose
  pairs included the two fastest stock runs, making the prose result
  sensitive to the spread between runs. The four-row path remains
  the default. See `build/qwen4-mhc-down-r2/crossover-summary.log`
  and `build/qwen4-mhc-down-r2/release-summary.log`.
- **Router lane selector.** Computing four even/odd probability
  maxima in parallel before the existing SIMD reductions retained the
  probability and expert-ID comparison order. Crystal W2 savings
  were -0.088 and -0.012 ms, and prose savings were -0.062 and
  -0.173 ms. A/A differences were +0.011 and +0.050 ms. W1 did not
  show a repeatable improvement. Keep the existing lane scan.
  See `build/qwen4-moeroute-lane-pairs/crossover-summary.log`.
- **Aligned 4,096-to-2,048 Q8_0.** Specializing the existing NR4
  projection for full row and input-block tiles covers 30 GDN output
  projections and 10 QSA output projections. W2 saved 0.111 and
  0.124 ms on Crystal and 0.102 and 0.131 ms on prose. The respective
  A/A differences were -0.023 and -0.001 ms. W1 was mixed.
  In six W2-only A/B pairs per fixture with GPU timing disabled,
  median MTP throughput changed by -0.094% on Crystal (2/6 faster)
  and +0.400% on prose (5/6 faster). A/A changes reached 2.64% in
  magnitude. A second position-matched crossover used monotonic
  host time from the start of the draft/target round through target
  state resolution, with GPU timing disabled. On prose, both pairs
  saved 0.110–0.115 ms against A/A differences of 0.022–0.031 ms.
  Crystal saved +0.013 and +0.138 ms against A/A differences of
  +0.073 and +0.245 ms. Crystal therefore remains unresolved at the
  end-to-end level in that panel. The first evaluation kept the general
  NR4 dispatch in production. See
  `build/qwen4-q8-gdn-out-fixed/crossover-summary.log`,
  `build/qwen4-q8-gdn-out-fixed/release-summary.log`, and
  `build/qwen4-q8-w2-round-wall/round-wall-summary.log`.
- **GDN dispatch calibration.** Inserting one empty SIMD-group
  dispatch between convolution and Q/K normalization in each of the
  30 GDN blocks on W2 changed full-target GPU time by the equivalent
  of +0.045 and -0.018 ms saved on Crystal and -0.042 and -0.079 ms on
  prose. The corresponding A/A differences were -0.041 and +0.002 ms.
  The Crystal effect is mixed, and the largest measured penalty on
  prose was 0.079 ms for the 30 extra dispatches. This isolates the
  cost of adding dispatches at those boundaries. A fusion that also
  removes data movement would require a separate measurement.
  See `build/qwen4-gdn-dispatch-calibration/crossover-summary.log`.

### Full-tile Q8_0 output projections on W2

The aligned NR4 kernel fixes the width to two rows of activations and
the projection shape to 4,096 inputs and 2,048 outputs. Each output tile
and every four-block group is complete, so the kernel can omit bounds
clamps while keeping the FP32 accumulation and reduction order.

A follow-up tested an analogous 512-to-2,048 Q8_0 `shared_down` variant.
Run pairs were the units of comparison. On its own it did not give a
repeatable full-target GPU gain on W1 or W2. With both shapes enabled,
the paired W2 GPU savings against the general kernel were 0.225–0.248
ms on Crystal and 0.254–0.270 ms on prose. To isolate the contribution
of `shared_down`, the next crossover kept the 4,096-input shape enabled
in both arms. Adding the 512-input shape changed the paired W2 savings
by -0.045 and +0.360 ms on Crystal, and +0.174 and -1.039 ms on prose.
The A/A differences were +0.049 and -0.026 ms. The 512-input shape
stayed on the general kernel. The arms matched all continuation IDs
and MTP proposals and acceptance decisions.

The follow-up Release A/B enabled only the 4,096-input specialization
and kept GPU timing off in both A/B and A/A. Median paired generation
throughput increased 0.58% on Crystal and 1.54% on prose, with four of
six positive pairs per fixture. A/A throughput differences ranged
from -0.98% to +2.20% on Crystal and -0.97% to +0.05% on prose. Median
paired end-to-end time changed by +13 ms on Crystal and -26 ms on
prose. The Crystal change lies within the large A/A spread, so this
panel does not resolve a Crystal end-to-end gain. The earlier
position-matched full-target GPU savings of 0.102–0.131 ms supported
selecting the specialization for W2. All other widths use their
existing paths.

Metal API and GPU validation passed all 74 Qwen4 specs. The production
dispatch matched generic NR4 bitwise with offset views and output
canaries, and was checked against an independent Float64 reference.
The full model matched 128 IDs per case on Crystal and prose with MTP,
and on the 2,050-token sparse QSA boundary fixture with MTP and greedy.

See the four crossover summaries, `release-output-summary.log`,
`production-specs.log`, `validation/production-summary.log`, and
the adjacent JSONL records in `build/qwen4-q8-aligned-decode/`.

### Fused IQ4_XS gate/up and SwiGLU on resident W2

The fused path arranges two SIMD groups for gate rows and two for up
rows in a 128-thread group. It shares the half2 IQ4_XS lookup, saves the
matching dot products to threadgroup memory, and writes the FP32 SwiGLU
result directly to the gate buffer. That removes the standalone SwiGLU
dispatch and the write/read of the up result for each of the 40 layers.
The encoder guards resident W2, token-row input and full eight-channel
tiles. The dot order and SwiGLU expression match the separately
dispatched operations.

The experiment used the updated Unsloth UD-IQ4_XS weights on an M2 Max
on AC power, resident FP16 KV and fast prefill at batch 1,536. The
Crystal and prose prompts had 1,536 and 92 IDs. The Release harness used
monotonic host time from immediately before draft submission through
target verification, accept/reject state resolution and output emission.
GPU timings and validators were disabled for the timing runs. The
crossover alternated the variant by round inside one process and
reversed the assignment in a second run. The comparison matched
proposal ID, position and acceptance before pairing times, omitted the
first W2 round, and checked all 128 output IDs against greedy.

Each crossover estimate averages the two phase medians. This removes
a constant offset between complementary runs from the estimate. The
position-matched comparisons saved 0.234 and 0.279 ms on Crystal and
0.261 and 0.306 ms on prose per complete W2 round. The A/A estimates
ranged from a 0.048 ms loss to a 0.014 ms saving. These comparisons
matched 3,072 output IDs against greedy.

The GDN alternatives varied the SIMD grouping, packed Q5_K loop bounds
and token-to-lane assignment. None established a repeatable gain. Several
pairs showed run offsets above 0.3 ms, and the phase-balanced changes
ranged from a 0.081 ms loss to a 0.067 ms saving. Eight rows per SIMD
group for routed Q4_K down saved 0.003 ms on Crystal and lost 0.033 ms
on prose, with a large run offset in the prose pair. The follow-up
matched a further 1,536 output IDs.

See `crossover-balanced-summary.log` and `followup-balanced-summary.log`
in `build/qwen4-w2-gdn-moe/`.

A separate Release run with each arm enabled for the full continuation
reversed the A/B order on both fixtures. Median generation throughput
across the two runs per arm was 80.55 to 82.49 tokens/s on Crystal and
74.47 to 74.77 tokens/s on prose. Each pair favored fusion, with more
spread on Crystal than in the interleaved crossover. All 1,024 output
IDs matched greedy, and the draft proposals and target acceptance
decisions matched across arms. See `final-release-summary.log` in
the same build directory. The Release spec suite passed 75/75 under
Metal API and GPU Validation.
The 2,050-token fixture matched all 128 IDs across the sparse QSA
boundary with both validators enabled. A separate eight-example suite
compiled the pre-change paired kernel from `ee1eeb4a` as an independent
reference. The fused gate matched it bitwise on valid routes, including
repeated and last-expert IDs, and preserved NaNs for invalid routes and
the output canaries. See `final-cutoff-summary.log` and
`old-pair-oracle.log`.

A separate GDN prototype dispatched the 12,288-output Q5_K QKV/gate
projection and the 64-output Q8_0 beta/alpha projection in one grid.
Both halves reused the existing inner kernels. The balanced savings
were 0.011 ms on Crystal and 0.079 ms on prose. The prose pair had a
0.899 ms run offset. Reversing and rerunning it reduced the offset to
0.050 ms and yielded a 0.066 ms saving, close to the 0.056 ms A/A
control from the same series. The combined grid stayed experimental.
All 768 output IDs matched greedy. See `grid-summary.log` and
`grid-repeat-summary.log`.

### Selective expert deduplication in resident W2 gate/up

The candidate uses the existing fused IQ4_XS gate/up and SwiGLU dispatch.
When both rows select an expert, the first route owns both results. It
reuses the decoded weight fragments in two separate FP32 dot products
and writes each result to its original route slot. Singleton routes keep
the stock dot product and the second occurrence skips its threadgroup.
The experiment leaves Q4_K down on the stock path.

The same-binary Release crossover used the refreshed Unsloth UD-IQ4_XS
checkpoint, resident FP16 KV, and an M2 Max on AC power. It timed the
full native MTP round on the host from before the draft through target
verification, state resolution and output emission. GPU timestamps and
Metal validators were off in the timing panel. The pair assignments
alternated by W2 round and reversed on the repeat. Each estimate
averages the two phase medians at matching positions after dropping the
first W2 round. Positive differences below mean the candidate took longer.

| Prompt | Candidate minus stock (ms) | Stock versus stock (ms, signed) | Stock IDs/round | Stock wall (ms/round) | Wall budget for 100 tok/s (ms/round) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Crystal, 1,536 IDs | +0.430, +0.357 | +0.029, +0.012 | 1.879 | 21.779 | 18.788 |
| Prose, 92 IDs | +0.400, +0.418 | -0.012, -0.045 | 1.610 | 20.877 | 16.104 |

All 2,048 generated IDs in the timed panel matched greedy. Candidate
proposals and acceptance decisions matched within every pair. Two
separate all-candidate runs matched another 256 greedy IDs.
The candidate slowed down all four comparisons, exceeding the largest
phase-balanced A/A difference of 0.045 ms. The stock gate/up remains in
use. This rejects the dual-dot implementation under these workloads.
The panel does not measure physical memory traffic or identify which
resource caused the slowdown. Two focused operator examples under Metal
API and GPU validation also passed. They covered matched, unmatched,
and repeated routes, invalid IDs, and output canaries.

At the observed acceptance rates, 100 tok/s needs 2.991 ms less per
Crystal round and 4.773 ms less per prose round. At 100% W2 acceptance,
the full round still needs to fit in 20 ms. The native depth-two replay
above puts the corresponding W3 budgets at 24.74 and 19.58 ms, while
the historical W3 target alone took 31.97 ms. At that historical cost,
raising draft acceptance alone cannot meet the goal. A CPU replay of a
standalone suffix draft on the same greedy output tapes used the latest
prior match in the prompt or emitted history. With a four-token suffix
and up to two proposed IDs, it attempted seven speculative rounds on
Crystal and none on prose. This excludes only this history-only policy as a route
to 100 tok/s on these fixtures.

See `build/qwen4-w2-dedup/crossover-summary.log`, `crossover.jsonl`,
`smoke.jsonl`, `spec-validation.log`, and `history-replay.log`.

### Fused residual and normalization in the prose W2 verifier

The resident W2 prototype fused mHC residual addition into the next
2,048-wide normalization. The kernel wrote both the original FP32
residual and the normalized output. It removed 78 dispatches per verify
round across the attention-to-FFN and FFN-to-next-layer boundaries. It
used separate operations across PLE and at the final head boundary.

The same-binary Release crossover at `044783f2` used the 92-ID prose
fixture, refreshed Unsloth UD-IQ4_XS, resident FP16 KV and the M2 Max
on AC. It measured wall time from before draft submission through
target verification, state resolution and output emission. GPU
timestamps and Metal validators were disabled. Each comparison used
77 matched W2 positions and reversed assignments in the paired run.
Positive numbers in this table mean the candidate took longer.

| Phase-balanced estimate | Difference (ms/round) |
| --- | ---: |
| Stock versus stock | +0.039, -0.031 |
| Fused versus stock | +0.025, +0.067, +0.031, +0.047 |

All 1,536 timed output IDs and 128 more with fusion enabled at every
W2 verification matched greedy. Draft proposals and acceptance decisions
also matched. A separate operator example checked FP32 bit patterns
for both outputs and checked offset-view canaries under both Metal
validators. The full-round experiment yielded no improvement, so the
fusion stayed experimental. Stock averaged 20.934 ms at 1.610 IDs per
round (76.93 tok/s). At the same acceptance, 100 tok/s would require
16.104 ms per round, a saving of 4.830 ms.

See `build/qwen4-w2-verify-prose/crossover-summary.log`, `crossover.jsonl`,
and `parity.log`.

A separate draft-head trace recorded the winning logit and existing
vocabulary tile maxima for 256 generated IDs on each of the prose
and Crystal fixtures. Both traces matched greedy. The test fitted a
threshold on the first 81 complete prose rounds and applied it to the
next 81 and to 134 complete Crystal rounds. The scores were the
winning logit's margin over the best other tile and its softmax over
tile maxima. The latter uses one value per tile and is not a calibrated
probability. The offline test credited 5.1 ms saved by a W1 target and
debited the baseline cost of one output ID whenever it skipped a hit.

| Draft score | Prose fit (ms/round) | Prose holdout (ms/round) | Crystal holdout (ms/round) |
| --- | ---: | ---: | ---: |
| Other-tile margin | +0.428 | +0.337 | +0.017 |
| Softmax over tile maxima | +0.457 | +0.749 | -0.145 |

Positive numbers are modeled savings. The second rule skipped 17
holdout prose rounds, including two hits. It skipped three Crystal
rounds, all hits. With 70 rejections in 162 complete prose rounds,
a perfect rejection oracle could save 2.204 ms per recorded round
under the same model. These are fixed-tape estimates, not measured
throughput. They omit anchor changes, score extraction costs and lost
host overlap. The current target encoder advances host-side attention
and recurrent state during encoding. Selecting W1 after observing the
draft would require choosing before encoding or making encoding
transactional. This trace does not justify a live gate for either score.

See `build/qwen4-w2-verify-prose/confidence-summary.log` and
`confidence.jsonl`.

### Omit sparse index maintenance in dense-only MTP targets

The target can skip index K projection, pool completion and raw index
tail copies when its fixed capacity cannot complete more pools than
the dense allowance. On this checkpoint that means a context limit of
at most 2,051. The comparison uses each layer's compression ratio
and top-k instead of hard-coding that limit. Target graphs that can
reach sparse attention and the separate draft graph keep the index.
The decoder already excludes MTP graphs from session snapshots and
journals. The attention block also rejects direct transfer if it has
omitted the index.

The same-binary Release experiment used refreshed Unsloth UD-IQ4_XS
with resident FP16 KV on an M2 Max on AC. It timed the full MTP round
from before the draft through target verification, state resolution
and output emission. GPU timestamps and both Metal validators were
disabled during the timed runs. The comparison matched round positions
and excluded the first W2 round. Candidate and stock ran in both
orders. The model, draft decisions and number of accepted IDs matched
across arms.

On 92-ID prose, all four pairs favored the candidate by median
position-paired savings of 0.260 to 0.468 ms. The median across pairs
was 0.381 ms. Across these four pairs the full round averaged 20.920
to 20.544 ms (76.98 to 78.39 tok/s at 1.610 IDs per round). The two
stock-versus-stock controls drifted by 1.093 and 0.286 ms between whole
runs. The four candidate pairs had the same sign in both orders.
All 1,536 timed MTP IDs matched greedy, including the controls.

The holdout used 1,536 Crystal-code prompt IDs and the same 128-ID
output length. The first two opposite-order candidate pairs saved
0.316 and -0.072 ms. Two more pairs in the opposite order saved 0.748
and 0.025 ms. The median was 0.171 ms and the stock control moved by
0.101 ms. All 1,280 timed MTP IDs matched greedy. The four pairs show
no repeatable regression on code, with a smaller and noisier estimate
than on prose.

See `build/qwen4-w2-target-prose/prose-summary.log`, `code-summary.log`
and `code-replication-summary.log` for the timed panel.

The Release Qwen4 suite passed all 76 examples with Metal API and GPU
validation. A focused rollback fixture checks bitwise outputs and zero
index-K projections below the first sparse row, and three projections
at the first sparse row. Dropping the capacity guard in an isolated
build made the same fixture fail with zero projections instead of
three. Full-model validation matched greedy on all 28 IDs across the
prose run and the 2,050-input run that crosses the QSA cutoff. See
`build/qwen4-w2-target-prose/spec-validation.log`, `guard-mutation.log`
and `validation-summary.log`.

A 100 tok/s result on the same prose trace would need 16.104 ms per
round. The index skip recovers 0.376 ms of the 4.816 ms gap in the
mean and gives no saving at sparse-capable context limits.

### Fuse the Q6_K mHC up projection with W2 stream mixing

The mapped target verifier uses one threadgroup per two adjacent output
channels. Its four SIMD groups compute the gates for the four mHC streams
on both token rows. After one threadgroup barrier, four lanes combine
the streams in the original FP32 order. The per-gate reduction, sigmoid
and ordered sum stay the same. The fused path is limited to W2, width
2,048, rank 256 and four streams with Q6_K up weights. The original
projection and mix still handle the other cases. The fused path avoids
materializing the gate matrix and a separate mix dispatch at both mHC
sites in each target layer. An earlier W2 up/mix fusion did not show a
repeatable full-command benefit. This variant uses the paired-row Q6_K
reduction as its baseline and tests the full round at matching positions.

The Release experiment at `565f2eee` used refreshed Unsloth UD-IQ4_XS
on an M2 Max on AC, resident FP16 KV and fast prefill. The experiment
timed the full MTP round, from before the draft through target
verification, state resolution and output emission. Both Metal
validators and GPU timings were disabled. Each A/B pair alternated the
fused and stock path on matched W2 positions in opposite phases. The
analysis excluded the first round and checked proposal and acceptance
parity before comparing latencies.

| Prompt | Median paired saving | A/B range | A/A range | Timed IDs matching greedy |
| --- | ---: | ---: | ---: | ---: |
| Prose, 92 IDs | 0.233 ms | +0.159 to +0.309 ms | -0.028 to +0.018 ms | 1,536/1,536 |
| Crystal, 1,536 IDs | 0.283 ms | +0.184 to +0.370 ms | +0.014 to +0.016 ms | 1,536/1,536 |

On prose, the pooled means across the four A/B pairs were 20.693 to
20.459 ms per round, or 77.82 to 78.71 tok/s at 1.610 IDs per round.
The corresponding budget at 100 tok/s is 16.104 ms, leaving 4.355 ms
per round. All four Crystal pairs favored the fusion after phase
balancing. One Crystal pair had a 0.533 ms whole-run offset, larger
than its phase-balanced effect. The other three pairs also favored
the fusion. Logs are in `build/qwen4-w2-mhc-up-mix/`, including
`prose-summary.log`, `prose-means.log`, and `code-summary.log`.

The Release Qwen4 suite passed all 77 examples under Metal API and GPU
Validation. The focused operator example compared all 4,096 FP32 outputs
bitwise with the stock projection and mix at nonzero buffer offsets,
checked output canaries, and rejected output aliasing. Reversing the
fused stream order in an isolated build made the bitwise assertion fail
(`order-mutation.log`). The production dispatches matched greedy on all 128 prose IDs and all 16 IDs from the
2,050-input replay crossing the sparse QSA cutoff, with both validators
enabled. See `spec-validation.log` and `production-validation-summary.log`.

A separate Release panel enabled fusion on every W2 target round in
each candidate run and reversed the order between whole-run pairs. All four adjacent whole-run pairs
favored fusion, saving 0.204 to 0.480 ms per round. The pooled means
were 20.875 to 20.558 ms (77.15 to 78.33 tok/s), with all 1,024
output IDs matching greedy. See `all-on-summary.log`.

### Match W1 greedy and W2 verification on prose positions

On the 92-ID prose prompt, match a real MTP target command to the greedy
command at the same anchor position. Both consume the same committed
prefix. The W2 command also consumes the actual draft proposal, including
the 31 rejected proposals out of 79 positions. Reverse the order of W1 and
W2 runs and compare only matched positions. Both MTP replays emitted the same
128 IDs as greedy. The target command uses the native verifier, including
rollback snapshots and the W2 output head.

| Order | Positions | W1 median GPU time | W2 median GPU time | Median paired W2 minus W1 |
| --- | ---: | ---: | ---: | ---: |
| W1 then W2 | 79 | 14.209 ms | 18.068 ms | 3.621 ms |
| W2 then W1 | 79 | 14.552 ms | 17.499 ms | 3.046 ms |

A separate split-encoder diagnostic checked 12 of the positions. Its
largest paired GPU-time increases were the GDN Q5_K input projection
(1.402 ms), routed Q4_K down (0.935 ms), the vocabulary projection
(0.570 ms), and routed IQ4_XS gate/up/activation (0.457 ms). Splitting
the encoder changes execution and timing. Use these figures to rank
candidates. The isolated Q5_K reuse and routed-down dedup probes in
earlier sections did not produce a reproducible full-round gain on this
configuration. See `build/qwen4-w2-refresh/diag/matched.log`.

### Fuse the W2 MoE sum with the FFN mHC residual scatter

The mapped verifier computes the ordered routed sum and shared contribution
once per token and channel. The result stays in a register through four
mHC residual updates. The fused path is restricted to resident W2 target
verification at width 2,048 with four streams. The scheduler and draft
depth stay the same, and routed experts still consume the same weights.

For the Release measurements at `b7fb3468` the same instrumented host binary
timed the complete MTP round, from before draft through target verification,
state resolution and output emission. GPU timestamps and Metal validation
were disabled. The test used refreshed Unsloth UD-IQ4_XS, resident FP16 KV,
fast prefill and an M2 Max on AC. The comparison omitted the first round and
matched positions, proposals and acceptance.

On prose, the four opposite-phase A/B pairs saved 0.086 to 0.165 ms
per round by the phase-balanced estimator (median 0.121 ms). The two
stock controls measured -0.017 and -0.007 ms. Two pairs had whole-run
offsets above 0.3 ms. An independent recomputation using adjacent rounds
within each run and balancing the two phases found a 0.115 ms median
saving, with every A/B pair ahead of both controls. All 1,536 IDs matched
greedy. With fusion enabled on every W2 round, three of four adjacent
whole-run pairs improved and the fourth moved by -0.009 ms. The pooled
full round averaged 20.623 to 20.426 ms (78.09 to 78.84 tok/s at 1.610
IDs per round). All 1,024 IDs matched greedy.

Dropping the fastest pair reduces the whole-run saving to 0.101 ms.
At the observed acceptance rate, 100 tok/s requires 16.104 ms per round,
about 4.32 ms below the measured all-fused mean.

The Crystal holdout (1,536 input IDs and 128 generated IDs) matched
greedy on all 1,280 output IDs. Its phase-balanced differences ranged
from a 0.040 ms loss to a 0.122 ms gain. Run offsets exceeded 0.3 ms
and the A/A control moved by -0.163 ms. This panel found no repeatable
slowdown. It does not establish a precise code speedup. Logs are in
`build/qwen4-w2-refresh/candidate/{prose,all-on,code}-summary.log`.

All 78 Release specs passed under Metal API and GPU Validation. The
direct MoE dispatch fixture compared 16,384 FP32 output words bitwise
against the stock MoE and mHC dispatches, checked canaries, and rejected
unsupported shapes and overlapping writable views. Shifting the host
inject binding by one Float32 in an isolated build made all 16,384
words differ and the parity assertion fail. Final full-model validation
matched greedy on 128/128 prose IDs and 16/16 IDs across the sparse QSA
cutoff. See `spec-validation.log`, `host-mutation.log`, and
`production-validation-summary.log` in the same directory.

### Skip continuation scoring after a verified W2 rejection

The resident MTP verifier needs the second vocabulary row only when the
target's first row accepts the draft proposal. A prepass scores the
proposal's Q6_K tile with the same FP32 projection code. During the main
vocabulary dispatch, any first-row tile with a strictly higher score can
publish rejection. Second-row SIMD groups that observe it skip their dot
products and still publish a tile result. Ties leave the flag unset.
Late observations cost extra work and leave the result unchanged.

The reduction always computes the first-row winner. If it accepts the
proposal despite a rejection flag, the host replays the stock one-row
projection on the retained second hidden row before emitting the next ID.
The flag and proposal score are initialized before each certified
submission. Ordinary greedy and draft scoring use their existing kernels.

At `4f7108e7`, four alternative routed Q4_K down geometries fell at or
below the A/A control on matched prose rounds. Fusing the post-attention
residual combine with FFN normalization also lost in the four
phase-balanced pairs. The oracle that skipped the second vocabulary row
on known rejections saved a median 0.508 ms on those rounds. The actual
certificate followed that result: median 0.515 ms on rejected rounds,
and the four mixed-phase prose pairs saved 0.099–0.266 ms per full round
against A/A offsets of +0.010/+0.039 ms in the same estimator.

The always-on prototype timed the complete native MTP round in Release
with GPU timestamps and validation disabled. It used the refreshed
Unsloth UD-IQ4_XS on M2 Max, fast prefill and resident FP16 KV. The
first round was removed from each sample and adjacent pairs matched by
position, proposal and acceptance. On 92-ID prose all four pairs
improved by 0.112–0.206 ms, for a pooled 20.720 to 20.568 ms per round
(77.72 to 78.30 tok/s). At 1.610 IDs per round the 100 tok/s budget
is 16.104 ms, a remaining difference of 4.464 ms for this panel.
The Crystal whole-run estimator did not resolve the effect. One pair
included a 49.78 ms candidate round versus 20.37 ms in stock. Discarding
that round and the preceding outlier changes the -0.471 ms pair to
+0.021 ms. The median reject-versus-accept differential was 0.454–0.670
ms on Crystal and 0.385–0.580 ms on prose. Crystal rejects 8 of the 66
timed proposals, so the expected overall gain is smaller than the
+0.281 to +0.349 ms measured in its other pairs. All 2,048 timed output
IDs matched greedy across the two prompts.

A second panel using the final integration paired the same positions
with alternating run order. Prose moved from 20.807 to 20.777 ms per
round (77.64 to 77.75 tok/s), with two wins and two losses. Crystal
moved from 21.687 to 21.550 ms (86.63 to 87.18 tok/s), with three wins
and one loss. Relative to accepted rounds, rejected rounds improved
in all eight pairs by 0.240–0.694 ms. The release-to-release magnitude
is within run-to-run variation on prose. The conditioned effect
isolates the work removed on a verified rejection. This panel matched
greedy on all 2,048 output IDs. At its observed prose acceptance, 100
tok/s permits 16.154 ms for a round, leaving a 4.623 ms gap.

All 78 Release specs passed with Metal API and GPU Validation. Full
generation matched greedy on 128 prose IDs and 16 IDs across the QSA
cutoff. The focused operator spec also passed under both validators,
including ties, clearing the rejection flag and scoring the retained
second row. An isolated Release build forced the rejection flag even
when the proposal won. The production recovery path replayed the head
114 times and matched all 272 greedy IDs across prose, Crystal and the
sparse cutoff.

Raw evidence: `build/qwen4-w2-geometry/screen.txt`,
`build/qwen4-w2-attn-norm/{prose,oracle}-summary.log`, and
`build/qwen4-w2-head-reject/{prose-summary.log,by-acceptance.log,all-panel.jsonl}`.
Final runs are in `build/qwen4-head-validation/{panel,current,injected}/`.

### Narrow draft vocabulary at fixed W2 target verification

The draft Q6_K head scores 248,320 rows. The existing one-row projection
can score a contiguous prefix by reducing its row count. The target keeps
the full vocabulary and its verification certificate. The experiment
changes proposals and acceptance while preserving greedy output through
the target's normal acceptance and rollback paths.

At `34a13f18`, the scratch Release driver measured complete MTP rounds by
host clock, from before draft submission through target verification,
state resolution and output emission. It used refreshed Unsloth UD-IQ4_XS,
resident FP16 KV and fast prefill on M2 Max on AC, with GPU timestamps and
both Metal validators off. Each run generated 128 IDs. The round estimator
drops the first proposal. The wall throughput estimator runs from the
second output ID to the last.

The 92-ID English prose prompt used two separate full/short/short/full
crossovers. The 16,384-row head saved 1.050–1.144 ms per round, with 47/79
proposals accepted versus 48/78 for the full head. The 65,536-row head saved
0.498–1.195 ms per round, with 48/78 accepted in every run. It moved the
pooled mean from 20.073 to 19.227 ms and wall throughput from 80.47 to
84.02 tok/s. At the measured 1.615 IDs per round, 100 tok/s permits
16.154 ms, leaving 3.073 ms. The initial screen's 1.389 ms difference is
larger than the earlier isolated draft head cost. The crossover is the
better estimate of the round effect.

A second English prose prompt kept 45/79 accepts at 65,536 rows and
generated 82.44 tok/s. The two bracketing controls measured 67.53 and
77.40 tok/s, limiting the precision of this one observation. On Crystal,
the 16,384-row head slowed generation from 88.23 to 79.82 tok/s, while
one 65,536-row run reached 91.54 tok/s. On Russian prose, 47/78 accepts
fell to 36/89 at 65,536 rows and 29/96 at 16,384 rows. All 3,200 output
IDs across the screen and crossover matched greedy. These workloads
rule out a fixed vocabulary prefix as a default.

The tokenizer coverage check counted original draft IDs at the same
positions. On Russian prose, the first 16,384 rows covered 17 of 47
accepted proposals. Adding input IDs raised coverage to 23. Adding
Cyrillic rows covered all 47 at 34,898 rows. On Crystal, adding input IDs
to the same prefix raised coverage from 48 to 58 of 58. These oracle
counts measure membership of known proposals.

The Russian prototype copied those 34,898 sorted Q6_K rows once into
a 58,628,640-byte shared Metal buffer and mapped the compact argmax
back to an original vocabulary ID before target submission. Across
the two run orders, the full round averaged 20.168 to 19.364 ms and
wall throughput moved from 79.35 to 82.58 tok/s. Both compact runs
retained the original draft proposal at all 79 recorded rounds and
the timed 47/78 acceptance. All 512 IDs in the compact panel matched
greedy. The repeat driver hit the resident Metal budget guard on
opening a session after a compact run. The final control ran in a
fresh process, so this small panel establishes direction and output
parity for the tested Russian prompt. Cold TTFT ranged from 9.3 to
12.2 seconds and includes model mapping. It does not isolate the
compact buffer setup cost or characterize repeated-session resource
use. The production draft head remains full vocabulary.

Reproduce and inspect using
`build/qwen4-w2-draft-prefix/{crossover.cr,run.zsh,prompts-holdout.json}`
and the raw `screen.jsonl`, `panel.jsonl`, `compact.jsonl`, and
`compact-reverse.jsonl` in that directory. `summarize.py` and
`check_compact.py` check output and proposal traces and report the full
round and wall estimators.

### Assemble complete Q5_K codes in the W2 GDN projection

On the matched prose anchors in
`build/qwen4-w2-refresh/diag/matched.log`, the GDN input projection
had the largest measured W1-to-W2 increment. The split-encoder
diagnostic attributed 1.402 ms to these 30 Q5_K projections and
0.935 ms to routed Q4_K down. The extra time establishes priorities
for a probe. It does not establish recoverable savings.

At `2fcf5c13`, a scratch kernel combined each Q5_K code's low nibble
and high bit before the dot product. It keeps the packed loads,
dispatch geometry, scales and minimum correction. Four FP32
accumulators replace the eight that sum the planes separately, which
changes the order of floating-point operations. The integer decoding
check matched all 524,288 lane, nibble and high-bit cases.

Only the target's W2 GDN input projections took the alternate kernel.
Both arms used the experimental 65,536-row draft. Release runs on
M2 Max on AC used the refreshed Unsloth UD-IQ4_XS checkpoint,
resident FP16 KV, fast prefill, 92 prose input IDs and 128 output IDs.
The host clock covered the full MTP round from before draft submission
through verification, state resolution and emission. GPU timestamps
and Metal validators were disabled in the timing panel.

The alternating-round crossover paired identical positions, proposals
and acceptance, with the first proposal excluded from time estimates.
The four phase-balanced A/B pairs added 0.418 to 0.524 ms per round.
The two A/A pairs reported apparent savings of 0.028 and 0.283 ms.
All 1,536 timed output IDs matched greedy. With Metal API and GPU
Validation enabled, both arms also matched all 256 output IDs.

With the candidate enabled for the whole generation, three of four
pairs slowed. The pooled round averaged 19.685 to 20.098 ms and
median steady generation moved from 82.18 to 80.04 tok/s. The four
position-paired median changes were +0.671, +0.602, -0.090 and
+0.465 ms. All 1,024 output IDs matched greedy and all proposal traces
matched across arms. Both arms accepted 48 of 78 timed proposals,
which permits 16.154 ms per round to reach 100 tok/s. This panel's
stock margin to that budget was 3.531 ms. The faster prior panel's
stock margin was 3.073 ms.

Keep the production packed projection. The Release measurements
reject this change in accumulation order as a throughput improvement
on the tested prose workload. They leave the cause of the kernel
slowdown and the performance of other W2 layouts open. Source and
raw traces are in `build/qwen4-w2-q5k-fullcode/`. Run
`python3 check_codes.py`, `python3 cross.py cross.jsonl` and
`python3 all_on.py all-on.jsonl validation.jsonl` there to check
the integer mapping and compare the recorded outputs and rounds.

### Fold W2 mHC normalization into the down projection

The split-encoder profile attributed 0.760 ms to the target's 80 mHC
normalization dispatches on the matched prose positions. To measure the
cost without GPU timestamps, a crossover either repeated each exact
normalization or omitted it while replaying the same positions and
decisions. Repeating it added 0.467 and 0.578 ms per round and retained
all native proposals, acceptances and output IDs. Omission saved 0.425
and 0.348 ms. It changed 96–110 native decisions per run, so the
omission result only estimates a timing bound on the recorded tape.
A/A apparent savings were -0.004 and -0.060 ms.

For Q8_0 down/inject W2, each SIMD group already owns one of the four
2,048-channel streams. The scratch fusion accumulates squared inputs
alongside the dot products, applies the reciprocal RMS to each partial,
and distributes the normalized stream writes across 64 of the 65
threadgroups. This reorders FP32 operations. Two safeguards used the
same exponent-bit test and recomputed the dot products over max-scaled
inputs on the slow path. One repeats the original loop, and one uses a
separate non-inlined dot loop.

Release tests started from `abaf2f73` on the M2 Max on AC, using the
refreshed Unsloth UD-IQ4_XS model, resident FP16 KV, fast prefill, 92
English prose input IDs, 128 output IDs and the same experimental
65,536-row draft prefix in every MTP arm. The full host round covers
draft through verification, state resolution and emission. Timings
exclude the first proposal and run with GPU timestamps and Metal
validators disabled. Positive crossover numbers mean saved time.

| Candidate | Matched crossover savings (ms/round) | Whole-generation steady tok/s |
| --- | ---: | ---: |
| Raw-square fold | +0.506 / +0.521 | 82.14 to 85.37 |
| Guard with repeated loop | -0.158 / -0.212 | 83.46 to 80.75 |
| Guard with separate dot loop | -0.704 / -0.667 | 82.34 to 78.84 |
| Concurrent encoder with a buffer barrier after every dispatch | -0.369 / -0.349 | — |

The A/A median ranged from -0.029 to +0.024 ms across these three
panels. The four native crossover arms each matched all 512 output
IDs against greedy. All three whole-generation panels also matched all
1,536 output IDs and kept the native proposals and acceptance trace.
There were 48 accepts in 78 timed rounds, yielding a 16.154 ms round
budget at 100 tok/s. The fastest whole-generation stock control in
these panels averaged 19.370 ms per round, leaving 3.216 ms.

An adversarial stream with amplitude near 1e19 exposed a maximum raw
normalized-output error of 2.5224. With Metal API and GPU Validation,
the repeated-loop guard tested amplitudes 1, 1e19 and 1e37. Its
maximum normalized-output error was 2.4e-7 and its maximum prepared
output error was 3.21e-4 versus the stock GPU sequence on the
synthetic weights. Keep the stock normalization and serial encoder.
The concurrent control measured a barrier after every dispatch. It
does not measure overlap in a schedule that batches independent
dispatches between barriers.

The scratch sources and logs are under
`build/qwen4-w2-mhc-norm-gate/`. Inspect `cross-summary.log`,
`fold-summary.log`, `guard-summary.log`, `cold-summary.log`,
`full-summary.log`, `range.log` and `range-raw.log`. Replay the ID
checks using `python3 summarize.py cross.jsonl fold.jsonl
guard-cross.jsonl cold-cross.jsonl` and
`python3 check_full.py fold-all.jsonl guard.jsonl cold.jsonl`.

### Separate the W2 mHC fold's hot loop from its overflow replay

Variant U uses compile-time raw and max-scaled loop bodies for the W2
Q8_0 down/inject projection. The ordinary loop accumulates squared
inputs with the dot products. If either slot in a stream reaches
`2^126` in its sum of squares, the SIMD group replays the weights
with each slot's own scaling before multiplying by gamma. The ordinary
loop contains no division in safe-mode Metal AIR. The fold changes
FP32 rounding relative to the stock normalization and projection
sequence.

Under Metal API and GPU Validation, U passed six W2 pairs in both
slot orders. These cover ordinary inputs, dense `1e19`, dense `1e37`
against zero, dense `3e38` against ordinary and tiny inputs, and a
single `3e38` outlier against tiny inputs. The normalized, prepared and
injection outputs were finite. Maximum absolute errors against the
stock GPU sequence were `3.58e-7`, `9.87e-32` and `1.23e-4`,
respectively. The raw-square control failed on the first `1e19`
ordering. In the tested GGUF all 655,360 gamma values in the target's
80 normalization tensors were finite and had magnitude at most 14.
At the cutoff, Cauchy–Schwarz gives an absolute partial dot bound of
`4.90e28` for this gamma range and finite Q8_0 block scales.

The Release panel used source `818683a1` and the preceding experiment's
hardware, model, prompt and draft prefix. Wall time spans the complete
MTP round. GPU timestamps and Metal validators were disabled for timing.
On matching prose positions the counterbalanced orders yielded these
phase-adjusted medians.

| Comparison | Savings in the two orders (ms/round) |
| --- | ---: |
| U versus stock | +0.577 / +0.549 |
| Raw fold versus stock | +0.583 / +0.557 |
| U versus raw fold in the same binary | -0.002 / -0.007 |

The stock and raw A/A medians were +0.063 and +0.011 ms. Across four
whole-generation runs per arm, stock averaged 19.991 ms per measured
round and U averaged 19.216 ms. Median steady throughput rose from
80.60 to 83.83 tok/s. All four ordinal stock/U comparisons favored U.
At 48 accepts across 78 timed proposals, 100 tok/s requires 16.154 ms
per round, leaving 3.062 ms against U's measured average.

The timed crossover and whole-generation panels matched all 3,584
emitted IDs against greedy and retained native proposals and acceptance
decisions. The second prose prompt and the 1,536-token Crystal prompt
added 512 matching IDs and unchanged native traces, with one run per
arm on each prompt. These are checkpoint-specific results for the W2
verification shape. Keep U as an experimental candidate while the FP32
reordering has this validation scope.

Sources and raw results are in `build/qwen4-w2-mhc-u/`. Inspect
`range.log`, `range-raw.log`, `gamma.log`, `cross-summary.log`,
`full-summary.log` and `holdout-summary.log`. Replay the recorded
comparisons with `python3 summarize.py cross.jsonl` and
`python3 check_full.py full.jsonl holdout.jsonl`.
