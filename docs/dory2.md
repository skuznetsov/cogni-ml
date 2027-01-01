# Dory 2.0 4B on Apple Silicon

Experimental, batch one. The quality reference is the NVIDIA [BF16 GGUF](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF/tree/a08b6fd522cfca5b2a5d63cb075073da944125c9)
(SHA-256 `9cbc59e3100d768affe4372fb0cc5cbc2ed28c3e19529171aadd254f344ccd17`),
[configuration and tokenizer](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/tree/d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be)
and [reference graph](https://github.com/shan18/llama.cpp/blob/c7a2009584dce855eb7dece379010e89f1ceb521/src/models/dory2.cpp).
Keep all large files outside git. Recheck on any source, shader, compiler, hardware,
checkpoint or tokenizer change. Roll back by selecting the prior stage commit.

## First native path and acceptance criteria

1. Fail closed on malformed tensor tables or incompatible metadata. Distinguish
   physical weights from logical visits for L=1..4. Require per-loop FP16 KV,
   disjoint GDP matrices and histories. Start at L=2 with a 4096 token budget.
2. Check nonzero GDP history, grouped heads, decay once and all three updates
   against an independent scalar implementation. Check real intermediate tensors
   before treating greedy agreement as evidence. No CPU model arithmetic in the CLI.
3. Compare teacher-forced FP32 vectors on identical ID streams, starting with
   1,42,123,456,789. Use max absolute error and L2(error)/L2(reference).
   Reject nonfinite values. Starting budgets for cross-engine comparison are
   relative L2 <= 0.005 for the first GDP residual and <= 0.03 for final logits,
   max absolute logit error <= 0.5 and identical greedy IDs on the short probe.
   These are screening thresholds for FP32 accumulation order, FP16 attention
   and compounding errors through up to 124 residual layers. Report top-five
   overlap, top-two margin and first disagreement even inside the numeric budget.
   Investigate failures at the earliest differing boundary. Require exact IDs,
   prompt bytes and deterministic reset/replay within the same execution path.
4. Measure speed only on matched loop counts, precision, prompts, decode steps
   and warmups. Keep trace copies out of timing. No claim about quality on a
   benchmark or 256K context follows from short traces.

The standard session uses per-loop KV and one request at a time. A change
of L starts a new session. See [native Q4_K_M](#native-q4_k_m-on-m2-max)
for the alternative checkpoint, precision checks and matched benchmarks.

## Checkpoint inspection

Run from the repository root on the experimental branch.

```sh
export DORY2_GGUF=/opt/mldata_ssd/models/dory2/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf
shasum -a 256 "$DORY2_GGUF"
crystal run examples/dory2_inspect.cr -- --model "$DORY2_GGUF" --tensors
crystal spec spec/dory2_inspector_spec.cr spec/gguf_bf16_spec.cr
```

The pinned 8,243,634,912-byte file has data offset 7,917,024 and 774 tensors
(468 BF16 matrices and 306 FP32 tensors). The vocabulary size comes from
`tokenizer.ggml.tokens`. The file has no `dory2.vocab_size` field.
The inspector can also describe the last-loop layout for planning.

| L | Physical | Logical | GDP histories and matrices | Per-loop KV slots | FP16 KV at 4096 |
|--:|--:|--:|--:|--:|--:|
| 1 | 52 | 52 | 23 | 6 | 96 MiB |
| 2 | 52 | 76 | 34 | 9 | 144 MiB |
| 3 | 52 | 100 | 45 | 12 | 192 MiB |
| 4 | 52 | 124 | 56 | 15 | 240 MiB |

## Native generation

Build on an arm64 Mac with Crystal and Xcode command-line tools.
The build links the existing Metal bridge, Foundation and libc++. All model
arithmetic and greedy selection run on Metal. The CPU loads metadata, tokenizes,
encodes commands and reads the selected IDs. Use one process at a time.

```sh
scripts/build_dory2.sh
scripts/run_safe.sh build/dory2 120 16384 --model "$DORY2_GGUF" \
  --loops 2 --ctx 4096 --greedy --chat --no-thinking --tokens 16 --print-ids \
  --prompt 'What is the capital of France? Answer in one word.'
scripts/run_safe.sh build/dory2 120 16384 --model "$DORY2_GGUF" \
  --loops 1 --ids 1,42,123,456,789 --tokens 5 --print-ids
```

Use raw `--prompt` for completion, `--chat` for one user turn, or
`--messages FILE` for a JSON array of text messages with `role` and `content`.
For long prompts, `--prompt-file FILE` reads text verbatim and `--ids-file FILE`
reads comma-separated token IDs without passing the contents through argv.
Thinking is enabled by the template unless `--no-thinking` is passed. The
tokenizer adds no automatic BOS/EOS. Generation stops on 2 or 11, including
the stop ID in diagnostics and excluding it from displayed text. A token
limit may cut a UTF-8 sequence short, so the CLI replaces incomplete bytes on
display. Full IDs remain available. Sampling and tool calls are unsupported.

For Q4_K_M, `--queued` enables [queued greedy](#queued-greedy-on-metal).
The GPU consumes the selected ID directly for the next step while the
host checks the previous result. This uses an additional state bank.
Add [`--paged-p8`](#queued-decode-with-paged-p8-kv) to compress a
long prompt after prefill. With either queued mode, `--no-sparse-down`
skips the additional sparse FFN weight cache.

For an L=2 Q4_K_M checkpoint, `--lut8 FILE` enables an experimental
[per-matrix FFN bundle](dory2_activation_quant.md#per-matrix-lut8-selection-at-the-ffn-output).
The file must match the exact base GGUF. The loader also accepts
[joint LUT8 up and Q4_K/Q6_K down corrections](dory2_activation_quant.md#joint-lut8-up-and-native-down-fitting).
Omit the flag for the native path.

Use `--ngram` for [adaptive greedy drafting](#adaptive-n-gram-drafting)
on repetitive completions. It uses the same model, prompt settings and loop
count as ordinary greedy generation. The CLI reports verification blocks,
proposed and accepted extra IDs, and rollbacks on stderr. This flag is
incompatible with the teacher-forced `--bench` mode.

Use `--first-pass` to try [drafting from the first target loop](#first-pass-drafting)
at L=2..4. It reuses work in the verifier and falls back to ordinary greedy
when speculation costs too much. This experiment can slow generation.

Weights are read-only, page-aligned windows of a single mmap, each at most
1 GiB. Sessions may share weights on one thread. Close sessions before weights.
One session owns its KV, GDP history and state, scratch and precomputed
modulation vectors for each (iteration, L). Reset zeros history and GDP and
hides stale KV rows until they are overwritten. Prefill synchronizes between
chunks. Trace copies are opt-in, valid only for the last traced
single-token step. The CLI skips the vocabulary projection on intermediate
prompt tokens. The Metal session defaults to 4096 positions. Set
`--ctx 262144` for the full [model capacity](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/blob/d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be/config.json).
The budget includes every prompt and continuation token fed to the model.
Each full attention query can read all earlier
keys in the session, including keys from previous prefill commands.
There is no 2048-key selection budget. At L=2 the nine per-loop KV slots
use 36 KiB per position in total. Each slot stores two FP16 vectors
per KV head (8 heads × 128 channels), or 4096 bytes per token. At 256K
the cache alone uses 6, 9, 12 or 15 GiB for L=1, 2, 3 or 4. The session
checks the combined allocation against Metal's remaining recommended
working set. Budget separately for weights, GDP state and temporary buffers.

The optimized Q4_K_M path takes up to 2048 tokens per chunk. Use
`--chunk N` to set a limit from 1 to 2048. BF16 and strict mode default
to 256 and cap commands at 1024. Above 256, commands round down to whole
256-token blocks. The fast Q4_K_M default can also absorb a final block
aligned to 64 tokens. These chunk settings apply through position 4096.
Use `--chunk 1024` for the previous short Q4_K_M schedule with less scratch.
Beyond 4096 positions, the scheduler limits new chunks to 256 rows and
halves that limit to bound the number of query/key pairs per head to
32 Mi (4 Mi in strict mode). Each multi-row prefill attention visit ends
a command buffer. Starting at offset 4096, each fast prefill grid covers
at most 32 queries. Sixteen workgroups per head scan contiguous key
spans and merge FP32 softmax statistics. They reuse a 6.19 MiB slice of
the GDP workspace. Shorter tails use the split decode kernel. Long strict
serial dispatches cover at most 1 Mi pairs per head.
These limits bound work submitted to the display GPU. A query always
retains its entire causal prefix.
Each embedding dispatch takes at most 1024 IDs. Row-wise arithmetic and
RMSNorm each use a single dispatch per operation. Each attention layer appends
the chunk to KV together and limits each query to its own position. GDP reads
the previous convolution history before replacing it. One SIMD group holds
eight FP32 state rows of a value head through all three updates of every
token in order. Other supported shapes can use one row per group. Five
dispatches cover the chunk, including the history update. The one-token path
retains the original fused GDP kernel.

BF16 prefill uses [blocked matrix multiplication](../src/ml/metal/kernels/dory2/prefill.metal).
The layout adapts [Qwen4's BF16 kernel](../src/ml/metal/kernels/qwen4/batch_matrix_blocked.metal).
Inkling 2 Mini's resident projections informed the use of shared inputs and
multi-row tiles. All weights stay in the original GGUF. The kernel expands
BF16 weights into FP32 registers and keeps FP32 activations and accumulators.
Each threadgroup stages 32 elements of the reduction dimension as 8×8
fragments, transposing the weights during staging. Padding lanes read an
in-bounds row selected before the inner loop. Only valid cells are stored.
A single dispatch routes groups to the six GDP projections, including the
96- and 288-channel tails, with no packed copy of the weights.

The tile size in channels × tokens is 16×8 for up to eight tokens and
16×16 for up to sixteen. Longer prompts use 32×32 or 64×32 according to
the [dispatcher](../src/ml/models/dory2/metal/ops.cr). Narrow projections
can still use the original eight-row reduction. A single token always uses
GEMV. For bitwise comparisons, pass `--strict-prefill` or construct the
session with `strict_prefill: true` to keep the single-token reduction
order and serial attention during both prefill and decode. The default
GEMM changes FP32 summation order.

## Full attention through 256K

The [Metal kernels](../src/ml/metal/kernels/dory2/decoder.metal) combine
softmax statistics from at most 256 consecutive keys at a time on the long
serial and split paths. The [prefill kernel](../src/ml/metal/kernels/dory2/attention_prefill.metal)
folds 64 tiles at a time into FP32 accumulators for both weighted values
and probability mass, rescaling them to the running maximum. Accumulating
only the mass in blocks failed a uniform-attention test at 256K. With
every V equal to 0.50048828125 the maximum error was 0.000457764 before
the numerator fix and 5.96e-8 afterwards. With the 16-way key split
the constant case was exact. The
[long attention spec](../spec/dory2_long_attention_spec.cr) also checks
distant markers against Float64, causal tails, grouped heads, FP16 writes,
guard regions and invalid positions. All 850,944 output values met
`1e-4 + 2e-4 * abs(reference)`, with maximum error 2.09e-5 or less.

Set `DORY2_Q4_GGUF` to the [local checkpoint](#native-q4_k_m-on-m2-max)
and `DORY_IDS` to the comma-separated
[3968-ID code fixture](#word-unpacking-for-q4_k-and-q6_k-prefill).
Its compact JSON SHA-256 is
`9cb3ed856ad0183d5ec5b19b00640f8a5ecb233b158e3f7d82046b6f010f4b40`. Build the bridge with `scripts/build_dory2.sh`
first. Keep the diagnostic executables and token files outside git.

```sh
link="$PWD/build/bridge.o -framework Metal -framework Foundation -lc++ -fuse-ld=/usr/bin/ld"
for probe in profile_attention replay_context replay_qbit replay_logits; do
  scripts/run_safe.sh "$(command -v crystal)" 300 10000 build \
    "scripts/dory2_reference/$probe.cr" --release --link-flags "$link" -o "build/$probe"
done
for phase in pp tg; do
  python3 -B scripts/dory2_reference/bench_attention.py \
    --binary build/profile_attention --model "$DORY2_Q4_GGUF" \
    --phase "$phase" --rows 128 --reps 3 --min-mhz 1370 --max-gpu-pct 12
done
scripts/run_safe.sh build/replay_context 4200 24000 "$DORY2_Q4_GGUF" "$DORY_IDS" 262144
for mode in kv k v; do
  scripts/run_safe.sh build/replay_qbit 180 16000 "$DORY2_Q4_GGUF" "$DORY_IDS" 1024 128 0 greedy "$mode"
done
scripts/run_safe.sh build/replay_logits 180 20000 "$DORY2_Q4_GGUF" "$DORY_IDS" \
  52b8f72521a33dac04c896e93a3a112a4a9945af20b2cf8a2984b6b9a65105f2 262144
```

The profiler uses deterministic dense inputs and one private FP16 cache.
Each invocation runs the production KV append and causal attention for
24 query heads, 8 KV heads and 128 channels, including the split merge
when applicable. PP evaluates the last 128 queries, TG the final query.
Each measured command repeats the same operation for roughly one second.
Setup, compilation, clock sampling overhead on the host, projections,
GDP, FFN and the vocabulary head are outside the GPU interval.
The profiler checks guards, finite outputs and a stable output checksum.
Only the independent numerical checks above establish accuracy.

### Isolated attention profile on M2 Max

The original profile at `74f39099` gives the lowest GPU time per visit
from three eligible repetitions for each shape. Each repetition required three fresh device
utilization readings at or below 12% and an active clock of at least
1370 MHz during measurement. GPU busy time rounded to 100.0% for each
winner. PP128 denotes 128 queries ending at the listed length. TG1
denotes one query including its own KV. Times include the KV write
and any merge. These are isolated measurements on dense synthetic data.

| Positions | PP128 ms | Rep | MHz | TG1 ms | Rep | MHz |
|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 1.440955 | 1 | 1384.5 | 0.095870 | 1 | 1398.0 |
| 16,384 | 6.336459 | 1 | 1383.8 | 0.393359 | 3 | 1398.0 |
| 65,536 | 24.280262 | 1 | 1383.1 | 1.548607 | 3 | 1398.0 |
| 131,072 | 48.836429 | 2 | 1383.2 | 3.088144 | 1 | 1398.0 |
| 262,144 | 97.537625 | 2 | 1385.6 | 6.139123 | 1 | 1398.0 |

At 262,144 positions the nine attention visits in a two-loop decode
would cost about 55.25 ms per token if each matched the microprofile.
This extrapolation excludes other layers and any contention. A busy GPU
does not establish SIMD occupancy. The continuous context fill below
ran at variable clocks, so it contributes no throughput samples.

### Shared KV reads for grouped query attention

For a single decode query with at least 16,384 visible keys,
[the grouped kernel](../src/ml/metal/kernels/dory2/attention_gqa.metal)
maps one SIMD group to a KV head, a partition and a 256-key block.
The group loads each half4 of K and V once for three queries. Each query
retains its own FP32 maximum, denominator and weighted value. The next
dispatch folds the blocks in their original order within each of the
16 partitions, then uses the existing 16-way merge. The same workspace
serves successive layers and prefill. At 256K the 64 block planes plus
one fold plane use 13,178,880 bytes of scratch per session. The KV cache
remains FP16. Multi-row verification keeps its original reduction.

For split prefill starting at position 32,768 or later, twelve SIMD
groups cooperate on the same staged tile of 16 keys and values. Each
set of four handles 32 queries for one of the three heads. Pipelines
limited to fewer than 384 threads per group retain the four-group path.
The key split, causal masks, partial layout and FP32 math are unchanged.

The following comparison uses the same isolated measurement as above
on M2 Max. For each shape the fastest eligible sample from three
repetitions wins. The active clock floor is 1370 MHz. Each sample starts
after three device utilization readings at or below 12%. GPU busy time
rounded to 100% for all winners. Values are
GPU milliseconds per attention visit, including the append and merges.
The 131,072-position control comes from the preceding profile. Other
controls were measured again with the `74f39099` binary.

| Query rows | Positions | Control ms | Rep | MHz | Grouped ms | Rep | MHz | Speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 16,384 | 0.392558 | 3 | 1398.0 | 0.295692 | 2 | 1398.0 | 1.33× |
| 1 | 65,536 | 1.543939 | 1 | 1398.0 | 0.942451 | 2 | 1398.0 | 1.64× |
| 1 | 131,072 | 3.088144 | 1 | 1398.0 | 1.820597 | 1 | 1398.0 | 1.70× |
| 1 | 262,144 | 6.136128 | 1 | 1398.0 | 3.478862 | 2 | 1398.0 | 1.76× |
| 128 | 65,536 | 24.079500 | 1 | 1398.0 | 23.227349 | 3 | 1398.0 | 1.04× |
| 128 | 131,072 | 48.836429 | 2 | 1383.2 | 46.102545 | 2 | 1398.0 | 1.06× |
| 128 | 262,144 | 96.502500 | 2 | 1398.0 | 90.868875 | 3 | 1398.0 | 1.06× |

Two scratch variants isolate the decode effect at 262,144 positions.
Sharing K and V with only 16 groups per KV head took 13.214422 ms
(rep 3, 1398.0 MHz). Distributing 256-key blocks while issuing separate
loads for every query head took 3.464869 ms (rep 3, 1374.2 MHz).
This supports parallelism across blocks as the main cause of the speedup.
It does not establish a separate speed gain from sharing the loads or
a threefold reduction in DRAM traffic.

A byte comparison against `74f39099` used all 3072 output channels on
23 single-query lengths and 14 lengths with 128 queries each. All
matched, including the two dispatch boundaries and 262,144 positions.
The [long attention test](../spec/dory2_long_attention_spec.cr) also
compares the 16 folded partials and the final output bit for bit between
a one-row decode and the first row of a two-row verification at 16,383,
16,384, 16,385, 16,400, 20,495 and 20,496 keys. A workspace one float
short of the 256K requirement must fail before KV append.

For a full-model replay, the last argument to
[`replay_logits`](../scripts/dory2_reference/replay_logits.cr) cycles the
fixture to the requested prefix length and feeds back 128 greedy tokens.
Both 16,384 and 33,041 input tokens reproduced the respective control
digest over all 129 full FP32 rows (16,908,288 logits per prefix),
including the prompt head. The latter exercises grouped prefill, a
17-token tail and grouped decode. Omitting the last argument keeps the
original fixed continuation and its published digest.

```sh
scripts/run_safe.sh build/replay_logits 220 24000 "$DORY2_Q4_GGUF" "$DORY_IDS" \
  43e050c503a112b29039b4e85fc76288e78c3d18497c0e80242f3eb6b5907771 262144 16384
scripts/run_safe.sh build/replay_logits 300 24000 "$DORY2_Q4_GGUF" "$DORY_IDS" \
  72f4df75f5c79866299da7ed0c0b2b231e009450aa48e575ee24eeaab6eec8ed 262144 33041
```

For wall time on the same 33,041-token input, save the full-model
checkpoint at the prompt head, restore it before each repetition and
call `append([token])` 128 times, feeding back greedy IDs. Check each ID
against the untimed trajectory. Exclude prefix fill, checkpoint work and
full logit readback. Use L=2, Q4_K_M, capacity 262,144 and no queuing
or drafting. Each side had one eligible run out of three at the
1370 MHz floor. The other four runs were excluded.

| M2 Max, serial decode | Rep | Active MHz | GPU busy | Wall ms/token | Tokens/s |
|---|---:|---:|---:|---:|---:|
| `74f39099` | 1 | 1394.5 | 97.7% | 21.08465 | 47.43 |
| Grouped | 1 | 1386.4 | 96.8% | 19.16454 | 52.18 |

This is a 10.0% throughput gain on this prompt. It gives no full-model
throughput estimate at 256K. Recheck times and digests when the device,
model, compiler, kernel, chunking or fixture changes.

### End-to-end context checks

At `74f39099` the M2 Max L=2 Q4_K_M session filled all 262,144 positions
continuously, using the 3968-ID code stream cyclically. The diagnostic
submitted 256 IDs at a time, pausing 65 ms between appends. It saved the
incremental FP16 cache and GDP state every 8192 tokens for a separate
numerical check. No restart was needed. At each boundary below, the
runner saved the state before the last 32 IDs, appended those IDs in
one batch, restored the prefix, then fed the same IDs individually.
It compared all 131,072 final logits against the individual path and
continued from that path. The acceptance limits were identical top-1,
maximum absolute error at most 0.02 and relative L2 at most 0.0005.

| Position | Top-1 on both paths | Max absolute error | Relative L2 |
|---:|---:|---:|---:|
| 16,384 | 4275 | 3.0041e-5 | 2.4746e-6 |
| 65,536 | 8851 | 3.1471e-5 | 3.1823e-6 |
| 131,072 | 1051 | 3.8147e-5 | 2.7966e-6 |
| 262,144 | 1010 | 3.1233e-5 | 1.5028e-6 |

Every sampled logit was finite and the GPU argmax matched a host scan.
Appending past 262,144 left position and logits untouched. Reset replayed
the first 32-token result bit for bit. The two short regression fixtures
also reproduced all 46,792,704 previous FP32 logits bit for bit across
357 rows with the capacity set to 262,144. These are consistency checks
on this checkpoint. Repeated code does not test retrieval in a natural
256K document or establish BF16 equivalence at that length.

For a separate check on the saved dense KV, replay the last 32 rows of
slots 0 and 8, using each row's stored K as a surrogate query for its
three grouped heads. For zero-based query head h, scale K by
`0.125 + (h % 3) / 32 + floor(h / 3) / 256`. Compare the final 24 × 128
outputs of both the 32-query and one-query kernels against a two-pass
Float64 softmax over all 262,144 positions. The largest absolute error
across the four comparisons was 3.49e-7 or less, and the largest relative
L2 was below 9.70e-8. The probe used a private diagnostic copy of the
cache. The routine replay command above does not save model state to disk.

### QBit P4 KV quality check

At its default precision the [replay probe](../scripts/dory2_reference/replay_qbit.cr) uses the
[Inkling 2 Mini codec](../src/ml/models/inkling2/metal/cold_p4_codec.cr)
on the cold prefix of all nine KV slots. Each 128-channel vector occupies
72 bytes in P4 and 256 bytes in FP16. The CPU round trip writes reconstructed
FP16 values back into the original KV allocation. It measures the numerical
effect without claiming any resident memory or speed savings. For the
3968-token prompt, keeping the last 1024 rows exact would reduce encoded
prompt KV from 146,276,352 to 68,272,128 bytes before indexing or staging.

Each L=2 run first replays intact FP16 KV from a checkpoint and requires
bitwise agreement. `cycle` forces the first 128 prompt IDs. `greedy`
records 128 successive input IDs selected with intact KV, then reuses
those IDs for the control and P4 passes. The cold interval is fixed at
the end of the prompt. All subsequent KV writes stay FP16.

| Forced inputs | P4 arrays | First FP16 rows | Last FP16 rows | Relative logit L2 | Greedy changes |
|---|---|---:|---:|---:|---:|
| Prompt cycle | K,V | 0 | 1024 | 0.46308 | 0/128 |
| Prompt cycle | K,V | 256 | 1024 | 0.41678 | 1/128 |
| Intact greedy trajectory | K,V | 0 | 1024 | 0.52713 | 2/128 |
| Intact greedy trajectory | K | 0 | 1024 | 0.54028 | 2/128 |
| Intact greedy trajectory | V | 0 | 1024 | 0.13027 | 1/128 |
| Intact greedy control | None | 0 | 3968 | 0 | 0/8 |

Packing only K or only V would use 107,274,240 bytes for this prompt.
For both K-only and joint compression the first greedy disagreement
was at zero-based step 72 (1054 versus 1053). With V alone it was at
step 80 (2744 versus 54288). This rejects all three tested P4 policies
for exact generation on this checkpoint. Production keeps FP16 KV.

### QBit P6 and P8 KV quality checks

The same replay accepts a final precision argument. P4 retains the
Inkling codec and its original half conversion. P6 and P8 use the
[Qwen Gaussian codec](../src/ml/models/qwen35/qbit/gaussian_codec.cr)
and round the decoded values to the nearest FP16 value, ties to even.
P6 reconstructs the conditional mean of the Gaussian interval represented
by the six retained bits. P8 keeps the full Lloyd–Max code and looks up
its BF16-rounded level. Both encode with the original Float32 decision
boundaries.
Each group of 128 channels has its own Float32 mean and standard
deviation. With these eight bytes included, a vector takes 104 bytes
at P6 or 136 at P8. In these CPU reconstruction modes the session
still allocates and reads the full FP16 cache.

```sh
for precision in p6 p8; do
  for mode in kv k v; do
    scripts/run_safe.sh build/replay_qbit 220 16000 "$DORY2_Q4_GGUF" "$DORY_IDS" \
      1024 128 0 greedy "$mode" "$precision"
  done
done
```

On the same 3968-ID fixture, the probe encoded rows 0 through 2943
inclusive in all nine slots, leaving the final 1024 prompt rows exact.
Each run first verified all 16,777,216 logits against an intact FP16
checkpoint replay bit for bit. The table shows the effect of changing
only the specified arrays. Bytes include the untouched prompt rows and
arrays, excluding any index and staging.

| Precision | Arrays | Hypothetical prompt bytes | Relative logit L2 | Greedy changes |
|---|---|---:|---:|---:|
| P6 | K,V | 81,838,080 | 0.50914 | 1/128 |
| P6 | K | 114,057,216 | 0.49708 | 1/128 |
| P6 | V | 114,057,216 | 0.08715 | 1/128 |
| P8 | K,V | 95,404,032 | 0.20271 | 1/128 |
| P8 | K | 120,840,192 | 0.19342 | 1/128 |
| P8 | V | 120,840,192 | 0.06794 | 1/128 |

All six policies changed token 2744 to 54288 at zero-based step 80.
The eight-step P8 control with all prompt rows hot reproduced all
1,048,576 logits bit for bit. The continuations were forced along the
intact greedy trajectory, so the mismatch count measures decisions
at matched histories. A free-running continuation could diverge further.
None of the six configurations qualifies for exact generation.

For a longer check, cycle the 3968 IDs to a 16,384-token input file.
Use the same joint K,V command with that file to reconstruct the first
15,360 rows and leave the last 1024 intact. Both FP16 controls matched
bit for bit over 128 steps. The intact prompt KV takes 603,979,776 bytes.

| Precision | Hypothetical prompt bytes | Relative logit L2 | Greedy changes | First change (zero-based) |
|---|---:|---:|---:|---|
| P6 | 267,780,096 | 0.57300 | 1/128 | Step 38, 1737 to 1058 |
| P8 | 338,558,976 | 0.43801 | 0/128 | None |

P8 still changed 16,777,213 of 16,777,216 logits in this longer replay.
The matching greedy choices on this input do not remove the shorter
counterexample.

A separate CPU check used the first 2944 rows of a saved 4096-token
capture (the code fixture followed by its first 128 IDs). It examined
27,131,904 K components and as many V components across nine slots.
For each 128-channel vector, count values whose absolute standardized
magnitude exceeds the largest reconstruction level of the codec.
Divide the squared reconstruction error on that subset by the squared
error over all components, after FP16 rounding.

| Precision | Maximum level | K outside | Share of K error | V outside | Share of V error |
|---|---:|---:|---:|---:|---:|
| P6 | 3.13622 | 1.434% | 97.41% | 0.719% | 70.39% |
| P8 | 3.93750 | 0.872% | 98.92% | 0.218% | 81.61% |

The optional `p6-tail` and `p8-tail` arguments apply the same codec
and then restore the original FP16 value for each component outside
the reconstruction range. Standardization uses the moments stored by
the codec. The packed byte estimate adds a two-byte count per compressed
head and three bytes per exception (channel index and FP16 value).
It excludes padding and lookup tables. The probe simulates these
exceptions during CPU reconstruction and never allocates a compressed
GPU cache.

```sh
for precision in p6-tail p8-tail; do
  scripts/run_safe.sh build/replay_qbit 220 16000 "$DORY2_Q4_GGUF" "$DORY_IDS" \
    1024 128 0 greedy kv "$precision"
done
```

| Precision | Prompt IDs | Hypothetical prompt bytes | Relative logit L2 | Greedy changes |
|---|---:|---:|---:|---:|
| P6-tail | 3,968 | 84,438,603 | 0.020576 | 1/128 |
| P8-tail | 3,968 | 97,139,103 | 0.012850 | 0/128 |
| P6-tail | 16,384 | 281,295,705 | 0.015428 | 0/128 |
| P8-tail | 16,384 | 347,842,530 | 0.008889 | 0/128 |

Keeping those values in FP16 left the P6 disagreement at step 80 on
the short fixture. P8 with exceptions preserved all 256 decisions across
these two related replays. At 16,384 tokens its projected prompt KV size
is 42.4% below FP16, including the hot rows. The FP32 logits still differ.
Both inputs use the same underlying text. These data establish neither
general quality parity nor a measured memory or speed gain on Metal.
Production attention continues to use FP16 throughout.

### Free generation with Gaussian P6 KV

The [quality harness](../scripts/dory2_reference/p6_quality.py) freezes
30 [exact-answer tasks](../scripts/dory2_reference/p6_tasks.py) and eight
[prose tasks](../scripts/dory2_reference/p6_prose.py) before inference.
Half are in Russian and half in English. The short suite spans 1,588 to
3,864 tokens including the chat template. The 8K length probe repeats the
fifth case of each exact-answer family with extra archive rows before the
question. Both suites put the source facts in the cold prefix.

The [native runner](../scripts/dory2_reference/p6_free.cr) opens a fresh
two-loop session per prompt. It prefills up to the final chat token, then
converts rows before the last 1,024 prompt positions in the P6 arm. K and V
use all nine slots, without tail exceptions or sink protection. The final
chat token is consumed after conversion in all arms so that P6 can affect
the first answer token. Each arm follows its own greedy choices with no
drafting, checking the complete finite logits and argmax at every step.
All generated rows stay FP16. The reference codec reconstructs FP16 before
Metal attention. These runs measure quality, with no resident GPU memory
or throughput claim.

The paired pilot on 2026-12-31 used an M2 Max and one greedy no-thinking
continuation per prompt and arm. Original BF16 weights used FP16 KV.
Only the two Q4_K_M arms isolate the cold-cache intervention. Each run
started after three fresh GPU utilization samples at or below 10%.
All 114 primary responses reached a stop token.

The three arms passed the **same 19 of 30** exact-answer cases. Each
passed all five lookups, five joins and five JSON extractions, plus four
of five arithmetic cases. All missed every register update and Python
trace. Waiving answer formatting would rescue none. P6 changed three
answers from the FP16 KV control, all wrong on both sides. For instance,
the last Python trace changed from 90 to 94 with 111 expected. These
floor and ceiling effects limit the sensitivity of the pilot.

For the eight prose tasks, two same-lineage model readers saw the
source, question, rubric and response without the arm name. They disagreed
on three of 24 whole-answer verdicts. A blind source check settled those
and the field differences. It also caught a shared miss on the free fare.
A public notice issued after confirmation passed the timing requirement
without repeating the adjective “plain-language”. The distinction between
a pre-approved repairer and any agreed repairs was material. No sentence
count or stylistic difference alone failed a response.

| Measure | BF16 + FP16 KV | Q4_K_M + FP16 KV | Q4_K_M + P6 KV |
|---|---:|---:|---:|
| Exact answers | 19/30 | 19/30 | 19/30 |
| Complete prose answers | 2/8 | 2/8 | 1/8 |
| All tasks | 21/38 | 21/38 | 20/38 |
| Prose content checks, scored separately | 20/32 | 21/32 | 17/32 |

A fix means the first configuration failed and the second passed.
An introduced error is the reverse. The 32 checks are correlated within
eight tasks and do not enlarge the sample of 38.

| Transition | Fixed | Introduced | Both correct | Both wrong |
|---|---:|---:|---:|---:|
| Q4_K_M FP16 KV to P6 KV | 1 | 2 | 19 | 16 |
| BF16 FP16 KV to Q4_K_M P6 KV | 0 | 1 | 20 | 17 |
| BF16 FP16 KV to Q4_K_M FP16 KV | 1 | 1 | 20 | 16 |
| Q4_K_M FP16 KV to P6 KV, content checks | 2 | 6 | 15 | 9 |
| BF16 FP16 KV to Q4_K_M P6 KV, content checks | 2 | 5 | 15 | 10 |

With fixed weights, P6 changed 11 texts. Eight stayed wrong. The three
whole-answer changes were all omissions. P6 recovered the free shuttle
fare, dropped the separate collection of a confirmatory sample, and left
out coordinator approval and continuing registration for extra guest
nights. It also restored the approved pickup list in a still-incomplete
school summary, while losing S12 and firmware details in the port report.
Using the two raw reviews instead gives 0 fixes and 1 or 2 introduced
errors against Q4_K_M FP16 KV. The net direction is stable here, but the
count is sensitive to grading and the pilot cannot establish parity or
a general loss rate.

The six repeats at 8,200–8,228 prompt tokens produced the same three
passes and three failures in every arm, with zero fixes and zero
introduced errors. Only BF16 JSON whitespace changed from the shorter
version within any arm. Count these separately. A previously inspected
3,968-token code continuation was also held out. BF16 and P6 reproduced
all 129 expected IDs including `samples.each_with_index`. The FP16 KV
control with Q4_K_M weights missed the dot again. That selected example
would inflate the fix count if pooled with the new tasks.

Refresh after changes to the prompts, tokenizer, weights, codec, Metal
path or scoring rules. Keep FP16 KV as the default. Longer generative
contexts and a resident P6 kernel still need their own comparisons.

Use the local BF16 and Q4_K_M GGUFs, Python 3.10+ with `tokenizers`
(0.22.1 here), the published tokenizer JSON in `DORY2_TOKENIZER` and a
fresh output directory in `RUN`. Build the bridge as above. Run each
arm separately on an idle GPU. The runner takes the shared Metal process lease.

```sh
s=scripts/dory2_reference
link="$PWD/build/bridge.o -framework Metal -framework Foundation -lc++ -fuse-ld=/usr/bin/ld"
scripts/run_safe.sh "$(command -v crystal)" 300 10000 build "$s/p6_free.cr" \
  --release --link-flags "$link" -o build/p6_free
python3 -B -m unittest discover -s "$s" -p 'p6_*test.py'
python3 -B "$s/p6_quality.py" prepare "$RUN" "$DORY2_TOKENIZER"
for arm in bf16 fp16 p6; do
  model="$DORY2_Q4_GGUF"
  if [ "$arm" = bf16 ]; then model="$DORY2_GGUF"; fi
  scripts/run_safe.sh build/p6_free 600 22000 "$model" "$arm" \
    "$RUN/inputs.jsonl" "$RUN/$arm.jsonl" || exit 1
done
python3 -B "$s/p6_quality.py" blind "$RUN" "$DORY2_TOKENIZER"
```

Inspect `review.json` without the raw outputs. Grade against the source
and the frozen rubric, accepting paraphrases. Repeated texts within each
task share a key. Map every key in `GRADES` to an object such as
`{"correct":false,"fields":[true,true,false,true],"reason":"Missing free fare"}`.
Use the four ordered content checks in the review packet. Score whole
answers against the complete rubric and keep the check counts separate.

```sh
python3 -B "$s/p6_quality.py" score "$RUN" "$DORY2_TOKENIZER" --verdicts "$GRADES"
```

Use `prepare-8k` in a separate directory for the six repeats,
then run the three arms and `score` without a review. The scorer checks
input and tokenizer digests, the prompt hash for each row, arm metadata,
cold bytes, sequence length and stop placement. It requires the requested
format and a terminal stop for exact answers. JSON key order and outer
whitespace do not matter. Reordered lists, duplicate fields and extra
alternatives fail.

### P6-Tail and position-zero protection in free generation

The same runner accepts two more Q4_K_M arms. Both use the original
Gaussian P6 mean, scale and codes on each 128-channel K or V head.
The `tail` arm restores the original FP16 value when its absolute
standardized magnitude exceeds the outermost P6 reconstruction level.
Values inside the range still incur rounding error. The `sink` arm also
keeps position zero in FP16 in every slot. Neither arm changes the
last 1,024 prompt rows or compresses generated tokens. A cold head
accounts for 104 payload bytes, a two-byte exception count and three
bytes per exception. The scorer checks that total against a direct count
from the codec and excludes the protected row from compressed bytes.
The experiment still reconstructs into FP16 before Metal attention.

Use `prepare` for the original 38 and `prepare-fresh` in another directory
for 16 [exact cases](../scripts/dory2_reference/p6_fresh.py) and eight
[written responses](../scripts/dory2_reference/p6_fresh_prose.py).
Run the loop above with `bf16 fp16 p6 tail sink` and pass `--tails` to both
`blind` and `score`. Identical answers to the same task receive one grade.
The original three-arm commands work unchanged. Compare each variant
with FP16 KV at fixed Q4_K_M weights for the cache effect, with plain P6
for the effect of corrections, and with BF16 weights as a separate
end-to-end reference. Compare `sink` directly with `tail` to isolate the
effect of retaining the first row.

The 2026-12-31 M2 Max follow-up used the same three control series
from the original 38. Regenerating the inputs and re-scoring reproduced
the previous records. The first, middle and last test cases in each
control also reproduced byte for byte on the updated runner. Both Tail
variants ran on all 38 cases. The new 24 were frozen before inference,
with 12 prompts in each language. All five modes ran on this set.
Each run used a separate Metal lease after three fresh GPU utilization
samples at or below 10%.

All 310 answers reached a stop token. The BF16 column uses FP16 KV.
The next four columns share the same Q4_K_M weights.

| Set and measure | BF16 | FP16 KV | P6 | P6-Tail | P6-Tail + Sink |
|---|---:|---:|---:|---:|---:|
| Original, whole answers | 21/38 | 21/38 | 20/38 | 22/38 | 22/38 |
| Original, exact | 19/30 | 19/30 | 19/30 | 19/30 | 19/30 |
| Original, prose | 2/8 | 2/8 | 1/8 | 3/8 | 3/8 |
| Original, prose content checks | 20/32 | 21/32 | 17/32 | 21/32 | 21/32 |
| New, whole answers | 19/24 | 17/24 | 16/24 | 16/24 | 15/24 |
| New, exact | 12/16 | 11/16 | 9/16 | 10/16 | 9/16 |
| New, prose | 7/8 | 6/8 | 7/8 | 6/8 | 6/8 |
| New, prose content checks | 31/32 | 30/32 | 31/32 | 30/32 | 30/32 |

Each pair below counts **fixed / introduced** whole-answer errors
relative to the named reference. A wording change alone counts as neither.

| Set and candidate | vs BF16 | vs Q4_K_M FP16 KV | vs P6 | vs P6-Tail |
|---|---:|---:|---:|---:|
| Original, P6-Tail | 1 / 0 | 1 / 0 | 2 / 0 | — |
| Original, P6-Tail + Sink | 1 / 0 | 1 / 0 | 2 / 0 | 0 / 0 |
| New, P6-Tail | 1 / 4 | 0 / 1 | 2 / 2 | — |
| New, P6-Tail + Sink | 1 / 5 | 0 / 2 | 1 / 2 | 0 / 1 |

On the original set both Tail variants recovered two complete answers
against P6. One specified the separately collected confirmatory sample.
The other preserved coordinator approval and registration for additional
guest nights. Against Q4_K_M with FP16 KV, Tail supplied the missing
free fare, but dropped the local nature of a firmware restart in an
already incorrect answer. The gain against BF16 was on the guest policy.
Neither raw reviewer found a whole-answer gain over the Q4_K_M FP16
control before adjudication. The two readers share a model lineage.

On the new set, Tail recovered the two signed setup times that P6
missed, but reverted to the old adapter and battery count in
`field_kit_plan_ru_01` and incorrectly charged the full fee for a
library cancellation. Both mistakes also occurred with Q4_K_M and
FP16 KV. Neither Tail variant honored the approved
case change from CASE-3 to CASE-5 in `field_kit_plan_ru_02`, which
both weight references got right. Every failed exact task had a
content error even if the response format was ignored.

The two raw reviewers and adjudication agreed on all 24 distinct new
prose verdicts. One common rationale needed correction. The full
CaptionBench source supports importing both formats. The strict rubric
requires saying that conversion retimes cues, which both wordings omit.
Accepting only the explicit Convert gate adds one pass in every mode
and changes no paired fixes or regressions. The original set informed
the experiment. The new set uses short, synthetic documents of
1,736–2,098 prompt tokens, including two caption-editor topics.
Keep FP16 KV as the default. The new results do not establish parity.
Repeat after changes to the model, tokenizer, prompts, codec, runtime
or rubric, including on longer documents before changing the default.

Tail and Tail + Sink generated identical token IDs, including stops,
on 38/38 original cases and 23/24 new cases. In `booking_resolution_en_02`
a single digit changed. Tail read the signed exception (18:20) while Sink
returned the base time (18:25). All prompts began with the same token.
Retaining that row replaced 16,242 logical bytes with 36,864 bytes,
an extra 20,622 bytes per request. The 326 exceptions in that row
were already exact in Tail. This comparison does not establish how
other first tokens or longer sequences would behave.

Tail averaged 110.29 and 110.08 logical bytes per 128 cold values on
the original and new sets respectively, compared with 104 for P6 and
256 for FP16. Exact exceptions covered 1.12% and 1.06% of cold values.
The unpadded estimate saves about 57% of cold KV and 32.91% and 26.65%
of total prompt KV after including the uncompressed suffix. The reference
path allocates FP16 KV throughout. These are quality tests and do not
estimate resident memory or throughput.

### Asymmetric K6/V6 attention on packed Metal buffers

[The experimental session](../src/ml/models/dory2/metal/k6_session.cr)
converts a completed FP16 prefix on the GPU. Each of the nine visits at
two loops owns a separate prefix. The FP16 suffix receives every new
token. Conversion requires room for at least one decode step and cannot
run with an active checkpoint. The session publishes packed buffers only
after all nine packs and the suffix copy succeed. This temporarily keeps
the dense and compressed caches resident together. Use a new session for
another prompt. Reset, batched append and verification are disabled after
conversion. Single-token and queued greedy decoding support checkpoints.

[The packer](../src/ml/metal/kernels/dory2/pack_k6.metal) gives K a separate
minimum and scale per channel across 64 positions. V has separate affine
parameters for each group of 32 channels within a token. With FP16 minimum
b and scale s rounded to FP16 after dividing the range by 63, each code z
is (x − b) / s rounded to nearest with ties to even and clamped to [0, 63].
A zero scale produces zero codes. The final page uses only valid positions.
The packer rejects nonfinite inputs and V endpoints that overflow FP16.

[The decode kernel](../src/ml/metal/kernels/dory2/attention_k6.metal)
shares each packed vector across three query heads. For each head it
evaluates (q · b + (q ⊙ s) · z) / √128. The page bias q · b enters the
score before the softmax, including when a partition starts inside a page.
K stays in code space. V is rounded to FP16 in registers before accumulation.
The FP32 partials use the existing split-attention fold and merge.

One head page contains 512 bytes of K parameters and 64 records of 208
bytes. Each record holds 96 bytes each of K and V codes and 16 bytes of V
parameters. A lane reads four low nibbles in a word and four high pairs in
a byte per vector. For C cold rows and total capacity N, two-loop KV uses
9 × (ceil(C / 64) × 8 × 13,824 + (N − C) × 4,096) bytes. This includes
unused positions in the last page and all reserved decode positions.
With 262,144 positions and 1,024 hot, that projects to 3.8172 GiB versus
5.078–5.638 GiB for the native P8 Compact and Wide layouts and 9 GiB
for FP16. These figures exclude weights, scratch, recurrent state and
the temporary conversion peak. No 256K throughput is inferred.

Use `--queued --k6-kv` with Q4_K_M in [the CLI](../examples/dory2.cr).
It keeps 1,008 recent rows in FP16 and requires at least one complete
64-row page to compress. Shorter prompts, a one-token request or EOS at
prefill leave KV dense. The CLI prints the actual cold row count, allocated
KV bytes and conversion time. The option excludes `--paged-p8` and drafting.
The default remains FP16. This is a fixed affine codec without a Hadamard
rotation, a Gaussian lookup or a separate outlier table.

#### Matched decode on the M2 Max

Use the release [benchmark](../scripts/dory2_reference/bench_p8_pages.cr)
with `DORY2_Q4_GGUF` and separate processes. Supply the same comma-separated
IDs per length. Set `DORY2_G32_GUARD` to an idle check, retain a separate
`gpu_clock.observe` trace per process and use fresh output directories.
Set `N` to 4096 or 16384. The comparison can also run without clock files
for quality and allocation checks alone.

```sh
for mode in fp16 p8-tail k6; do
  scripts/run_safe.sh "$RUN/bench_p8_pages" 600 21000 --decode=queued \
    --length="$N" --warmup "$mode" "$IDS" "$RUN/$mode" 4 128 || exit 1
done
for mode in p8-tail k6; do
  python3 -B scripts/dory2_reference/compare_p8_decoders.py "$IDS" \
    "$RUN/fp16" "$RUN/$mode" --clocks "$RUN/fp16-clock.json" "$RUN/$mode-clock.json"
done
```

The three modes use the local Q4_K_M weights (SHA-256 prefix
`d7435ce3eae3b05b`), two loops, the same 21 sparse FFN down matrices and
no drafting. `p8-tail` retains mandatory Gaussian exceptions with
`refine: false`. The existing `p8` mode also refines spare exceptions.
At each evaluation length the last 16 input tokens are teacher-forced
for logit comparisons. Greedy replay restores the checkpoint before
those 16 rows, with 1,008 recent FP16 rows and space for 128 successors.
Prefill logits must match bitwise. The timed interval includes all 128
successors and host overhead. It excludes prefill, conversion, 32 warmup
steps, checkpoint operations and untimed pauses.

Each process, prefill and repetition required three fresh GPU utilization
samples at or below 10%. The table uses the fastest complete repetition
at or above 1,370 active MHz with at least 70% clock coverage and 70%
GPU activity. The 4K Russian series ran K6/V6, P8-Tail, FP16 with 24 s
before the first timed guard and 8 s between repetitions. The 16K C++
series ran in reverse order with 35 s and 10 s pauses. Earlier 4K FP16
and P8-Tail trials had no eligible windows. Retest after changing the
hardware, runtime, model, prompts or schedule.

| Input | KV | Best tokens/s | Active MHz | Eligible / 4 | KV MiB | Freeze ms | Common steps with FP16 | Mean KL, nats |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 4K | FP16 | 79.11 | 1,388.3 | 4 | 147.94 | 0 | 128 | 0 |
| 4K | P8-Tail | 72.11 | 1,398.0 | 1 | 101.44 | 16.8 | 128 | 1.16e-5 |
| 4K | K6/V6 | 74.45 | 1,398.0 | 2 | 85.50 | 27.0 | 128 | 6.43e-6 |
| 16K | FP16 | 67.08 | 1,385.4 | 4 | 579.94 | 0 | 128 | 0 |
| 16K | P8-Tail | 68.52 | 1,381.4 | 4 | 347.44 | 62.4 | 72 | 1.47e-4 |
| 16K | K6/V6 | 70.68 | 1,376.8 | 2 | 267.75 | 35.3 | 128 | 6.81e-6 |

Each freeze time is a single observation. Both candidates matched FP16
top-1 on all 16 forced rows per prompt. KL is computed from the full
FP16-KV distribution to the candidate using the same Q4_K_M weights.
At 4K K6/V6 was 5.89% slower than FP16 and 3.25% faster than P8-Tail.
At 16K it was 5.36% faster than FP16 with the same 128 successors.
P8-Tail changed a C++ function call at successor 73. The 128-step
16K P8-Tail throughput is a standalone observation.

At 16K K6/V6 saved 53.83% of allocated KV versus FP16 and 22.94%
versus P8-Tail. With weights and scratch included, live Metal buffers
fell from 4,316.1 MiB for FP16 to 4,003.9 MiB for K6/V6. The conversion
peak grew from 4,318.7 to 4,583.9 MiB because the old cache was still
live. These counters cover application buffers and exclude allocator
overhead and unrelated processes.

To isolate the common trajectory at 16K, the same binary repeated each
mode with a 64-step budget in a fresh process. All 64 successors matched
the first 64 of the corresponding 128-step run and agreed across modes.
The forced logits matched the longer run bitwise within each mode.
FP16 reached 64.71 tokens/s at 1,390.2 MHz (4/4 eligible), P8-Tail 66.61
at 1,378.0 MHz (4/4) and K6/V6 67.32 at 1,397.9 MHz (2/4). The first
K6/V6 series had zero eligible passes with 35 s and 10 s pauses. Only
that series was repeated with 60 s and 15 s pauses. All four processes
started in fair thermal state. The best K6/V6 observation exceeded FP16
by 4.05% and P8-Tail by 1.07%. The latter gap is smaller than the 1.45%
difference in active frequency, so the ordering at equal clock is open.

#### Distribution checks across prompts

For the six distinct 4K prefixes `russian`, `kernel2`, `manual2`, `cpp4`,
`manual3` and `kernel3`, both candidates matched FP16 top-1 on 96/96
teacher-forced rows. The five extra inputs used the same queued schedule
with zero timing repetitions. Mean KL to K6/V6 was lower on each prefix,
2.14e-5 nats pooled versus 6.62e-5 for P8-Tail. Maximum KL was 4.46e-4
and 1.83e-3 respectively. On the 90 known next-token labels, mean NLL
relative to FP16 increased by 0.00118 nats with K6/V6 and decreased by
0.00121 with P8-Tail. Closer distributions need not score the recorded
continuation higher. A seventh suffix, `shift95`, reuses the Russian
prefix. It matched top-1 on 16/16 rows with both candidates and had mean
KL of 9.70e-5 and 4.28e-4 respectively. It is excluded from those pooled
results. None of these short replays measures long-form answer quality.

#### Free generation on the frozen 24-task set

Repeat the P6 free-generation procedure above with `prepare-fresh` and
arms `bf16 fp16 p8-tail k6`. Pass `--native-kv` to both `blind` and
`score`. Only the first arm uses BF16 weights. Both compressed arms now
read the packed cache in attention. The runner measures cold payload
from the allocated buffer sizes after subtracting the FP16 suffix and
the shared P8 table. The scorer independently checks page padding and
P8 slot widths. Each task holds out the final input token so compression
affects the first prediction. The last 1,024 input rows including that
token stay in FP16. Generation uses a fresh session, both passes, no
drafting, and an independent strict argmax check after every step.

These 16 objective and eight prose tasks in Russian and English have
1,736–2,098 input tokens. They previously informed the P6-Tail study
and are a regression set. The same-day BF16 responses were reused after
checking the model, tokenizer, inputs and keys. A fresh Q4_K_M + FP16
run reproduced all 24 archived responses byte for byte. Prose grades
carry over only for identical task, source, rubric, checks and text.

All 17 distinct prose responses matched earlier adjudications exactly.
All four arms reached EOS on every task.

| Weights and KV | Objective / 16 | Prose / 8 | Whole answers / 24 | Fixed / introduced vs Q4_K_M + FP16 |
|---|---:|---:|---:|---:|
| BF16 + FP16 | 12 | 7 | 19 | 3 / 1 |
| Q4_K_M + FP16 | 11 | 6 | 17 | 0 / 0 |
| Q4_K_M + P8-Tail | 10 | 6 | 16 | 0 / 1 |
| Q4_K_M + K6/V6 | 10 | 6 | 16 | 0 / 1 |

K6/V6 reproduced all output IDs including EOS for 23/24 P8-Tail and
22/24 Q4_K_M + FP16 cases. Both compressed modes missed the signed
setup-time exception in `booking_resolution_en_02`, giving 18:25 instead
of 18:20. The other K6/V6 change relative to FP16 added “recommended”
to the description of a line width in `ru_caption_editor_release` without
changing the verdict. Both compressed arms fixed one BF16 error and
introduced four. The weight change alone already accounted for the fix
and three of the four regressions. The matched grades between K6/V6
and P8-Tail on these tasks do not establish general quality parity.

#### One disputed digit

A post-hoc diagnostic replayed the 1,946-token booking input with the
same one-token holdout. Each run reproduced the same 32 leading output
tokens. At token 33 the two highest logits belonged to `0` and `5`.
The margin below is logit(0) − logit(5). A positive value gives the
correct setup time. The dense margin was +4.35862 for BF16 weights
and +0.09866 for Q4_K_M. Holding those quantized weights fixed gave:

| Cold rows | Times still in FP16 | K6/V6 margin | P8-Tail margin |
|---:|---|---:|---:|
| 922 | Neither | −0.06745 | −0.59645 |
| 704 | Neither | −0.04316 | −0.53598 |
| 640 | Signed exception only | −0.26706 | −0.02812 |
| 512 | Both | −0.00608 | +0.06593 |

The original and signed times end at zero-based input positions 540
and 676. Retaining both in FP16 still left K6/V6 just on the wrong side
of the decision. This sweep changes other rows and the attention path
as well. It cannot isolate an individual causal page or separate rounding
effects from quantization. It did not change the 24-task scores or CLI
policy.

The [packing and attention tests](../spec/dory2_k6_attention_spec.cr)
compare defined bytes against a separate CPU quantizer and all 3,072
outputs against FP64 attention on the quantized prefix and FP16 suffix.
They exercise a partial page and an append at position 4,096.
The [session test](../spec/dory2_k6_session_spec.cr) checks checkpoint
restoration after odd queue lengths, scalar replay and allocation
lifetime. Set `DORY2_GPU_TESTS=1` and `DORY2_Q4_GGUF` for these tests.

#### Weight and KV sensitivity

The [mixed K4/K6/FP16 experiment](dory2_k6_pages.md) crosses both
weight types with KV precision, measures the complete nine-visit
capacity, and replays individual page interventions at fixed token
histories. The [causal output scorer](dory2_k6_pages.md#causal-attention-output-scoring)
measures the effect of each candidate page on the full softmax, including
the dense suffix. On the 24-task Q4_K_M test it fixed one answer and
lost another relative to FP16 KV. The subsequent
[first-page and distributed-query test](dory2_k6_pages.md#first-page-protection-and-distributed-calibration)
found higher attention error with eight evenly spaced queries at the
same memory budget. The [early-query tie rule](dory2_k6_pages.md#early-queries-at-close-cutoffs)
retains all eight recent queries and lets earlier queries resolve
close page scores. It preserved the booking error on Q4_K_M.
The [joint error check](dory2_k6_pages.md#joint-page-errors)
scores page replacements with the rest of the mixed cache in place
and replays the whole proposal before accepting a KV head. It rejected
41 harmful proposals on the 24-task study but preserved the two known
Q4_K_M answer regressions against FP16 KV on the broader comparison.
The [disjoint-query test](dory2_k6_pages.md#disjoint-proposal-and-acceptance-queries)
moved selection eight queries earlier and used the final eight for
acceptance. This reduced subsequent Q4_K_M attention SSE by 13.78%
against `k46-out`, mostly from the earlier seed. It retained 50/82
correct answers with one fix and one loss relative to FP16 KV.
The [early seed and logit test](dory2_k6_pages.md#early-seed-and-logit-sensitivity)
let the early seed generate by itself and tested a choice between two
maps using the final known prompt token. Early also scored 50/82
with one fix and one loss. Choosing by the initial logit gap scored
49/82. Both missed the booking time. The synthetic 256K freeze fit
within 3 GiB of measured KV allocation plus retained host tags, with
a requested conversion peak of 12.001 GiB above the non-KV baseline.
The CLI continues to use FP16 KV.

### Adaptive P8-tail decode on Metal

The optional [P8Session](../src/ml/models/dory2/metal/p8_session.cr)
uses the [Qwen Gaussian quantizer](../src/ml/models/qwen35/qbit/gaussian_codec.cr)
and a precision map per logical attention visit. A Dory head has 128
channels. The Qwen 256-channel P4/P5/BF16/F32 row format cannot be bound
directly. As in the Inkling cold cache, an immutable prefix precedes an
FP16 suffix. The [Metal kernel](../src/ml/metal/kernels/dory2/attention_p8.metal)
unpacks one key and value for three query heads in registers, preserving
the 16 partitions, 256-key blocks and FP32 merge order. No dense cold
buffer is materialized during decode.

Each SIMD32 group stages the 256 Gaussian levels in 1 KiB of threadgroup
memory once per block containing cold rows. All lanes read the same
16-byte header for a head. Four fixed channel comparisons per exception
restore the original FP16 bits, including multiple exceptions in a lane.
Wide heads fetch the second set of four halves only when it is populated.
Each lane reads the next cold row's two 32-bit code words before
unpacking the current K/V pair and updating the three query heads.
Moments and exception records stay with the current row. This exposes
independent loads to the Metal compiler while keeping only one decoded
pair live. A nonempty cold span primes once and consumes its final pair
without a further load. An empty span skips both operations. No read
crosses a partition, 256-key block or cold boundary. The FP32 multiply
and add remain separate before rounding to FP16. Hot rows continue the
same three running softmaxes in position order.

Build the probes as in [Full attention through 256K](#full-attention-through-256k).
Use a comma-separated prompt in `DORY_IDS` and at least 128 free positions.
The last replay argument is the number of entire slots to retain in FP16.
Add `--p8-refine` to the attention benchmark for the refined variant.
Add `--p8-wide` to force 160-byte heads on the same input. The default
benchmark uses 144-byte heads. The production session still chooses the
layout per slot.

```sh
for protect in 0 2; do
  scripts/run_safe.sh build/replay_qbit 420 24000 "$DORY2_Q4_GGUF" "$DORY_IDS" \
    1024 128 0 greedy kv p8-metal "$protect"
done
for mode in greedy heldout; do
  DORY2_QBIT_BF16_GGUF="$DORY2_GGUF" scripts/run_safe.sh build/replay_qbit 600 24000 \
    "$DORY2_Q4_GGUF" "$DORY_IDS" 1024 128 0 "$mode" kv p8-metal-refined 2
done
python3 -B scripts/dory2_reference/bench_attention.py \
  --binary build/profile_attention --model "$DORY2_Q4_GGUF" \
  --phase tg --p8-hot 1024 --sizes 16384,65536,262144 \
  --reps 3 --min-mhz 1370 --max-gpu-pct 12
```

After dense prefill, `freeze_p8!(1024, protect: 2)` takes the greedy
successor of the prompt and measures the next logit vector with each
slot compressed in isolation. It ranks slots by squared change from the
FP16 result, restores the checkpoint after each probe and keeps the
two most sensitive slots intact. This costs ten extra one-step forwards
at two loops. No later continuation is used to choose the map. The
selection stays fixed for the request. An explicit `fp16_slots: [1, 8]`
skips calibration. All future appends use FP16 storage and must contain
one token. Checkpoint replay is supported. Reset and multi-row verification
are rejected after conversion.

By default the optional P8 session packs a completed prefix on Metal.
Pass `gpu: false` to `freeze_p8!` or set `DORY2_P8_CPU_PACK=1` in
`replay_qbit` to use the original CPU packer in 256-row chunks.
Ordinary sessions still keep FP16 KV. Conversion temporarily
owns the original and replacement slots together, so its peak exceeds
dense prefill. `allocated_kv_bytes` counts live KV buffers including
unused suffix capacity and one shared lookup table. The separate
`hypothetical_packed_prompt_bytes` describes the earlier variable-length
CPU estimate. Neither counter is process RSS.

The initial fixed 160-byte layout used the local Q4_K_M model on M2 Max at two loops,
nine KV slots, 1024 hot rows and 128 steps. The replay follows the intact
greedy inputs, repeats the dense control bit for bit and checks native
P8 against the same slot map materialized through the Gaussian bit-plane
codec. The two representations share the quantizer. Every P8 logit
matched that materialized reference across these eight replays. Relative
L2 below measures the change from **uncompressed FP16 KV** over all logits.

| Prompt | Tokens | Uniform P8 | Protect two | FP16 slots | Greedy changes, uniform / protected |
|---|---:|---:|---:|---|---|
| English technical prose | 4,608 | 0.026099 | 0.018714 | 1, 8 | 0 / 0 |
| Russian UI messages | 4,608 | 0.002312 | 0.001986 | 1, 8 | 0 / 0 |
| Python | 4,608 | 0.005470 | 0.004460 | 7, 8 | 0 / 0 |
| C++ | 16,384 | 0.007187 | 0.006266 | 7, 8 | 0 / 0 |

The prompts share no 32-token windows with one another or the 3968-ID
fixture. The English paragraphs, Python and C++ come from llama.cpp
`c7a2009584dc` (build and backend docs, `scripts/compare-llama-bench.py`,
`src/llama-grammar.cpp`). The Russian sample combines localization strings
from Akaunting `c019cb56ad33` and jsPDF `7403adbffc78`. SHA-256 prefixes of
the comma-separated ID files with a final newline, in table order, are
`3a51339a9870ff6e`, `3620bfe80cff892e`, `ce324d74d1dd7de1` and
`50269386bf1e16ba`.

Protecting two slots uses more memory. It lowered aggregate error on
these prompts but raised maximum absolute error on English from 1.151 to
1.570 and on Russian from 0.125 to 0.153. This test does not establish an
advantage over all fixed maps at the same budget, BF16 parity or unchanged
free-running quality. Dense FP16 KV remains the default.

#### Packing and memory

Each cold head stores 128 raw Gaussian codes plus a Float32 mean and
standard deviation. Channels outside the normalized range ±3.9375 keep
their original FP16 bits. With a compact 144-byte stride, four one-byte
indices and four high bytes follow the moments. Each exception reuses its
own code byte for the low byte. A fifth mandatory exception triggers a
retry of just that KV slot from the intact source with a 160-byte stride,
eight indices and eight full halves. This keeps indexing uniform within
a dispatch. Padding indices are 255. Malformed inputs, nonfinite halves
and non-tail half overflows abort conversion.

A survey of the first 2944 positions of the 3968-ID fixture found
214835, 145917, 42976, 16968 and 3240 vectors with zero through four
outliers respectively, out of 423936. A 144-byte head saves 10% versus
the wide layout and 43.75% versus a 256-byte FP16 head. Other prompts
did require wide slots. In particular, the protected English replay
used six compact slots and one wide slot. C++ used five compact and
two wide slots. Their live KV allocations including the 128 future
positions were 130,548,736 vs 174,587,904 bytes and 423,887,872 vs
608,698,368 bytes respectively. In both cases all 16,777,216 logits
still matched the materialized P8 reference bit for bit.

On a separate 64K layout probe, the cold rows cycled through those
captured KV vectors with a synthetic query and final append. All three
prototypes returned the same output checksum. The fastest of three
eligible GPU times were 2.419 ms at 1398 MHz for wide, 2.518 ms at
1398 MHz for compact and 2.450 ms at 1391.6 MHz for a 144-byte layout
with a separate overflow array. The inline layout used the fewest bytes
and avoided a second allocation at the cost of 4.1% more time than wide
on this probe.

#### Refinement and comparison to BF16

For accuracy-sensitive P8 experiments use `p8-metal-refined 2` or
`freeze_p8!(1024, protect: 2, refine: true)`. First preserve every
mandatory outlier. If fewer than four channels needed that protection,
use the remaining entries for the largest absolute errors **after**
rounding the Gaussian reconstruction to FP16. Skip zero errors and
break ties by lower channel index. A wide head uses the same four-entry
refinement budget and can still keep up to eight mandatory outliers.
For a fixed slot map this costs no additional bytes. It minimizes
squared reconstruction error within the available choices for each head.
The end-to-end effect on logits also depends on attention and on which
slots calibration chooses to retain.

The next table uses two protected slots and the same forced greedy inputs
as the earlier replays. The first error column isolates KV compression
at fixed Q4_K_M weights. The last three columns use the original BF16
weights with dense FP16 KV as a separate reference, scoring both Q4_K_M
variants on identical histories. Each relative L2 aggregates 128 rows of
131,072 logits. The BF16 run starts after releasing the Q4_K_M weights.

| Prompt | FP16 slots | Refined vs dense Q4 | Dense Q4 vs BF16 | Refined Q4 vs BF16 | Top-1 changes vs BF16, dense / refined |
|---|---|---:|---:|---:|---:|
| English | 3, 8 | 0.004301 | 0.158615 | 0.158372 | 0 / 0 |
| Russian | 1, 8 | 0.000601 | 0.151583 | 0.151601 | 2 / 2 |
| Python | 3, 8 | 0.000968 | 0.134302 | 0.134295 | 1 / 1 |
| C++ | 6, 7 | 0.001410 | 0.146790 | 0.146810 | 3 / 3 |

Across these four greedy replays, all 512 top-1 decisions matched dense
Q4_K_M. All 67,108,864 native logits matched the materialized refined
reference bit for bit. The compression error relative to dense Q4_K_M
was 3.3–4.6 times smaller than with the earlier two-slot policy.
The live KV savings were 25.2% on English and Russian, 24.7% on Python
and 30.4% on C++. CPU packing and calibration took about 4–6 seconds
at 4,608 tokens and 21.5 seconds at 16,384 in these accuracy runs.
Those single wall times describe setup cost and are not clock-filtered
throughput measurements.

On English the maximum absolute logit change against dense Q4_K_M fell
from 1.5703 to 0.2826 at the same 130,548,736 live KV bytes. Increasing
the budget to four protected slots took 143,393,792 bytes and gave
relative L2 of 0.017110 unrefined and 0.004056 refined. Both retained
all 128 greedy decisions. The smaller logit error at four slots does
not imply better agreement with BF16 on every metric.

To isolate the change in packing, a crossed replay fixed the English
map with `fp16_slots:` and switched refinement on and off. The forced
continuation contained 95 distinct IDs in 128 steps and no EOS. With
slots 1 and 8, relative L2 fell from 0.018714 to 0.004267. With slots
3 and 8 it fell from 0.021673 to 0.004301. Both maps used the same
number of bytes. The one-step selector chose 3 and 8 under refinement,
slightly worse than 1 and 8 over this longer replay.

In `heldout` mode, the last 129 IDs for a 128-step replay stay out of
prefill and calibration. Append the first 128 of those IDs one at a
time and score the last 128 as their next-token labels. The probe
reports mean negative log likelihood in nats per token using FP64
log-sum-exp. This checks the model's probability on the supplied text
even when its highest-ranked token is unchanged.

| Last 129 IDs held out | BF16 NLL | Dense Q4 NLL | Refined Q4 NLL | Top-1 changes vs BF16, dense / refined |
|---|---:|---:|---:|---:|
| English | 2.871535 | 2.918018 | 2.918148 | 14 / 14 |
| Python | 0.081968 | 0.086753 | 0.086763 | 0 / 0 |

With 4,479 prefix IDs, calibration selected slots 7 and 8 on English and
3 and 8 on Python. Both Q4_K_M variants chose the same token on all 256
steps. Refinement with compression still increased NLL relative to dense
Q4_K_M by 0.000130 and 0.000010 respectively. These are two short
continuations of the same source files, too few to infer a general bound.

A separate free-running check used a non-thinking chat turn with 240
lines of the form `Depot 014 has delivery code 771486.` and asked for
only the six digits for depot 014. Number the depots 000 through 239.
Each other code was `(i * 104729 + 128357) % 900000 + 100000`. Changing
only the target code from 771486 to 624913 produced two 4,129-token
prompts. BF16, Q4_K_M with dense KV and Q4_K_M with refined P8 returned
the correct code and stopped on both. The prompt head supplied the first
digit before freezing. Subsequent digits and the stop decision used the
selected cache. P8 protected slots 7 and 8 on both prompts. This small
retrieval check does not establish general free-running quality parity.

#### Metal packing and exception selection

The [packer](../src/ml/metal/kernels/dory2/pack_p8.metal) uses one
32-lane SIMD group per K or V head and four groups per threadgroup.
It reads the original FP16 bits directly, selects mandatory exceptions
and optionally fills the remaining budget with the largest positive
errors after FP16 rounding. Equal errors favor lower channel indices.
The indices and original exception bits are emitted in channel order.
The compact retry, packed strides, Gaussian levels and attention kernel
are unchanged.

The [moment calculation](../src/ml/metal/kernels/dory2/p8_moments.metal)
uses integers in units of 2⁻²⁴ so that half subnormals and small variances
survive the parallel reduction. Squared midpoint comparisons determine
the Float32 standard deviation. For a Gaussian threshold `t`, comparing
the fused residual `abs(x - mean) - t * sigma` to `sigma * half_ulp(t)`
reproduces the CPU's rounded Float32 division at the decision boundary.
The outlier cutoff uses the same comparison with the reconstructed level
3.9375.

An exact variance can still round differently from the sequential CPU
Float64 sum of squared deviations. A conservative guard sends those
heads to the [CPU codec](../src/ml/models/dory2/metal/p8_codec.cr).
The [dispatcher](../src/ml/models/dory2/metal/p8_gpu_pack.cr) reserves
eight bytes of status and one four-byte index per head for a single
slot. It reads back only flagged heads in batches of at most 1,024.
The repair buffer needs at most 416 KiB. The dense cache stays alive
until packing, repairs and calibration succeed. `repaired_heads` in
the replay counts successful slot packs before protection, including
slots later retained in FP16.

On M2 Max, both refinement settings produced the same 61,046,784 bytes
as CPU packing over the 423,936 captured heads above, with no repairs.
On the 16,384-token C++ prompt, all 326,369,280 refined bytes matched
across nine slots before protection. The two wide slots were 0 and 1.
One of 2,211,840 heads required a CPU repair. The
[GPU specs](../spec/dory2_p8_gpu_pack_spec.cr) also exercise 81,920
threshold comparisons, guarded private and shared storage, and 1,040
constructed heads where exact and sequential sigma rounding disagree.

For the C++ prompt, a warm sweep of all nine dense source slots took
**56.158 ms** per sweep at **1379.3 MHz** and 96.8% GPU busy. Repetition
1 was the only eligible one of three at the 1370 MHz floor. Each
repetition required three fresh utilization readings at or below 12%,
then at least 500 ms of identical warmup. The winning 1.853 s wall
interval covered 33 sweeps. Each sweep called `P8Prefix.pack` with
`refine: true` for 15,360 cold rows per slot and released each result.
This includes allocation, synchronization, wide retries and repairs.
It excludes prefill, hot suffix copies, slot calibration and decode.
An earlier series without the warmup had no eligible repetitions.

At the 256K capacity boundary, a separate probe tiled the first 2,944
captured rows of slot 1 to 261,119 cold rows, leaving 1,024 hot rows
and one append position. Every one of the 601,618,176 compact output
bytes matched the repeated CPU tile, including the partial last tile.
No head required repair. With the same warmup and clock rules, the
fastest of three eligible repetitions was 1 at 1391.4 MHz and 73.9%
busy, averaging 87.938 ms per pack across 21 calls. This checks one
slot with repeated data. It does not measure a 256K model prefill.

The English greedy and Python held-out replays above used the same
two protected slots (3 and 8) with Metal packing. Both reproduced the
materialized refined P8 reference bit for bit, covering 33,554,432
logits. All 256 top-1 decisions matched dense Q4_K_M. Python NLL still
increased by 0.000010 relative to dense Q4_K_M. Both free-running depot
lookups returned the requested digits and stopped. These checks isolate
the implementation change. They do not make P8 a lossless KV format.

Run the focused checks on Apple Silicon with the bridge built as above.
Use the same `p8-metal-refined` replay commands for the per-prompt
checks. The `freeze_ms` field includes packing, suffix copies, calibration
and any first-use pipeline compilation.

```sh
DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 240 16384 \
  spec spec/dory2_p8_*_spec.cr spec/dory2_qbit_reconstruction_spec.cr \
  spec/qwen_qbit_gaussian_codec_spec.cr --release --link-flags "$link"
```

#### Isolated decode cost

These historical M2 Max measurements compare the earlier P8 decoder
(`54e33ca7`) with the staged LUT, fixed exception selects and single-pair
loop at `ffabd6a5`, before adding the lookahead. Each row times one full
TG1 attention call with 1,024 prior FP16 rows and a refined P8 prefix.
The deterministic inputs, FP32 levels,
exception policy, append, split, fold and merge are unchanged. Setup,
packing and the other model operations are outside the timed command.

| Positions | Layout | Earlier ms (rep, MHz) | New ms (rep, MHz) | Speedup | Eligible earlier / new |
|---:|:---|---:|---:|---:|---:|
| 16,384 | Compact | 0.689717 (1, 1398.0) | 0.518695 (3, 1380.3) | 1.33× | 3/3, 3/3 |
| 65,536 | Compact | 2.581013 (3, 1398.0) | 1.403725 (2, 1389.5) | 1.84× | 3/3, 3/3 |
| 65,536 | Wide | 3.549318 (3, 1398.0) | 1.583346 (2, 1392.1) | 2.24× | 3/3, 3/3 |
| 262,144 | Compact | 8.522847 (1, 1398.0) | 5.048740 (3, 1380.3) | 1.69× | 3/3, 1/3 |

Each entry is the fastest eligible sample in a three-repetition series.
Three fresh device utilization readings at or below 12% preceded each
sample. All winners were 100% busy and cleared 1370 MHz. The wide 64K
run and the repeated compact 64K and 256K runs allowed a longer wait for
the same idle condition. The initial compact 64K series had no eligible sample
and the initial 256K series failed the idle check. Use `--p8-refine` for
all four cases and add `--p8-wide` for the wide row. The synthetic input
has no mandatory outliers. Refinement requests up to four exceptions
per head. The wide run forces the layout on that same input. For each
size the P8 output checksum was unchanged across implementations.
At 64K the paired dense FP16 control still took only 0.963570 ms
(rep 3, 1385.3 MHz, three eligible) in the new compact run.

Two additional P8-only comparisons used the same clock, idle and timing
rules. Each timed command used the production attention entry point.
Both pairs had matching checksums and 100% GPU busy time.

* A separate 256K probe tiled the first 2,944 captured FP16 rows of
  slot 1 across the cache before packing the compact refined prefix.
  The query and append remained synthetic. The best of three eligible
  runs on each side fell from 8.708896 ms (rep 3) to 4.984192 ms (rep 2),
  both at 1398 MHz. This tests the distribution of real KV values on
  repeated data. It does not measure a 256K model prefill.
* Without refinement on the 64K synthetic input, the compact path went
  from 1.931709 ms (rep 3, 1398 MHz, three eligible) to 1.419340 ms
  (rep 2, 1393.1 MHz, two eligible). This checks the empty exception path.

The [attention spec](../spec/dory2_p8_attention_spec.cr) checks all 256
level codes, both layouts, padding and up to eight original halves.
It compares all 3,072 output words against dense attention over separately
reconstructed KV up to 262,144 positions. In additional refined cases
at 16,384, 16,387 and 16,641 positions, the last cold row, first hot row
and append position each have over 10% of the attention mass for the
first query of every KV head.

The English, Python and 16K C++ model replays matched all 50,331,648
materialized P8 logits bit for bit. All 384 greedy choices agreed with
dense FP16 KV on Q4_K_M weights. The English and Python runs also agreed
with BF16 on all 256 greedy choices. This round did not repeat the BF16
comparison for C++. Both free-running depot lookups returned the expected
digits and stopped. The P8 format itself remains lossy.

Before this optimization one synthetic TG1 attention visit on M2 Max
with 1,024 preceding hot rows gave the results below. All winners ran
at 1398 MHz and 100% GPU busy. Each is the fastest of three eligible
repetitions after the same idle checks and 1370 MHz filter as the dense
profiler. This input uses
bounded synthetic values with no compulsory exceptions. Timings include
KV append and merge, excluding the one-time conversion and all other
model operations.

| Positions | Dense FP16, ms | Compact P8, ms |
|---:|---:|---:|
| 16,384 | 0.297083 | 0.533473 |
| 65,536 | 0.940025 | 1.923000 |
| 262,144 | 3.481406 | 6.293824 |

Two additional 65,536-position series used `--p8-refine`. The best
eligible refined visits were 2.613446 ms at 1387.7 MHz and 2.607221 ms
at 1388.1 MHz, each at 100% GPU busy with two eligible repetitions out
of three. Neither historical paired dense series cleared 1370 MHz.
The table immediately above measures unrefined P8 in separate runs.

None of the twelve full-model 16K timing repetitions with the original
wide experiment met the clock floor. These isolated timings cannot
establish an end-to-end generation rate. Recheck after changes to the
model, inputs, Metal compiler, device or packing policy.

#### One-row P8 lookahead

The 65,536-position M2 Max comparison used the same synthetic data,
refined P8, 1,024 prior FP16 rows, append, split, fold and merge as
the isolated TG1 benchmark above. A P8-only probe selected the shader
source and layout before each series. Both versions produced checksum
`40a438c01bb5dfc9`. All reported windows had 100% GPU busy time and
followed three fresh utilization readings at or below 12%.

| Layout | `ffabd6a5` ms (rep, MHz) | Lookahead ms (rep, MHz) | GPU time saved | Eligible before / after |
|:---|---:|---:|---:|---:|
| Compact | 1.385318 (1, 1398.0) | 1.255509 (2, 1398.0) | 9.37% | 3/3, 3/3 |
| Forced wide | 1.592941 (1, 1383.3) | 1.444562 (1, 1376.5) | 9.31% | 3/3, 2/3 |

Each entry is the fastest eligible call in a three-repetition series.
The active clock floor was 1370 MHz. Earlier series with and without
additional warmup had no eligible pair. Timing alone cannot determine
how the GPU scheduled the independent loads.

At 262,144 positions, a separate compact probe repeated the first
2,944 captured rows from slot 1, retaining 1,024 prior FP16 rows.
The query and append were synthetic. The fastest eligible call fell
from 4.886544 ms (rep 2) to 4.712556 ms (rep 1), saving 3.56%.
All six windows ran at 1398.0 MHz and 100% GPU busy time with checksum
`3489405dcbb199ae`. This measures one attention visit at capacity.
The full-model tests below use real 16K and 32K prompts.

The [boundary tests](../spec/dory2_p8_attention_spec.cr) exercise both
layouts with one, two or three cold rows in the last block, 31/32/33-row
cold spans, entirely hot final blocks and a suffix containing only the
append. For each shape the last cold row, first hot row and append each
receive more than 10% of the mass for the first query of every KV head.
The first hot row can itself be the append. The oracle runs dense
attention over separately reconstructed FP16 rows.

With 1,024 prior hot rows and two protected slots, the refined C++ 16K
greedy replay and Python held-out replay matched all 33,554,432
materialized P8 logits bit for bit. The logit errors relative to dense
Q4_K_M and the 256 greedy choices reproduced the results at `ffabd6a5`.
Python's 128 decisions also matched BF16. Mean Python NLL was 0.08676305
with P8, 0.08675290 with dense FP16 KV and 0.08196752 with BF16 weights.
This checks the arithmetic change on these inputs. The original cache
quantization error remains.

#### Free-running decode after a long prefill

Build the [native profiler](../scripts/dory2_reference/profile_p8_decode.cr)
with the bridge and `link` from [Full attention through 256K](#full-attention-through-256k).
Set `DORY_IDS` to a comma-separated real prompt. The
[driver](../scripts/dory2_reference/bench_p8_decode.py) runs one cache
mode per process and reports the fastest eligible wall time. For example,
use these commands for a 16,384-token prompt.

```sh
scripts/run_safe.sh "$(command -v crystal)" 300 10000 build \
  scripts/dory2_reference/profile_p8_decode.cr --release --link-flags "$link" \
  -o build/dory2_profile_p8_decode
for mode in dense p8; do
  python3 -B scripts/dory2_reference/bench_p8_decode.py --model "$DORY2_Q4_GGUF" \
    --ids-file "$DORY_IDS" --mode "$mode" --steps 128 --reps 3 \
    --hot 1024 --protect 2 --rest-seconds 9
done
```

Both modes use Q4_K_M weights, two loops and capacity equal to the
prompt plus the requested steps. The dense mode retains FP16 KV. P8
packs the cold prefix once with GPU refinement and protects two entire
slots selected from the prompt. Each repetition starts at the same
checkpoint. A host scan checks the prompt argmax. This seed feeds the
first call, then each GPU argmax feeds the next call. The timer covers
128 serial `append([token])` calls through the vocabulary head and
readback. It excludes prefill, conversion, calibration, checkpoint work,
cooling and idle checks. No drafting, queued decoding or forced tokens
are involved.

The driver prints SHA-256 fingerprints for the GGUF file and the prompt
(decimal CSV with a final newline). It checks the slot map and KV
allocation, rejects work past EOS and requires the same seed and all
predicted IDs across repetitions. Its digest covers the seed followed
by the outputs as comma-separated decimal IDs without a newline.
Only windows with valid GPU telemetry
at or above 1370 MHz can win on this M2 Max. Each window follows three
fresh device utilization readings at or below 12% by default. The
driver's 300-second limit includes prefill and measurement pauses.

The following two prompts use the first 16,384 IDs of `src/llama-grammar.cpp`
and the first 32,768 IDs of `src/llama-context.cpp` from llama.cpp
`c7a2009584dc`. The SHA-256 prefixes of their ID files are
`50269386bf1e16ba` and `0d57d0a055091852`. The Q4_K_M GGUF SHA-256
starts with `d7435ce3eae3b05b`. Separate release builds
embedded the `ffabd6a5` and lookahead kernels. Each ran three repetitions
per prompt, waiting for three idle readings after a 9 s pause at 16K
and 15 s at 32K. Both builds produced the same slot maps, seed and
128 outputs in every repetition. Neither continuation reached EOS.

| Prompt | FP16 slots | Compact slots | P8 session KV bytes | Dense KV bytes | Seed | Distinct outputs | Seed + output SHA-256 prefix |
|---:|:---|:---|---:|---:|---:|---:|:---|
| 16,384 | 6, 7 | 2, 3, 4, 5, 8 | 423,887,872 | 608,698,368 | 1044 | 81 | `f0f5ed7b65959c0c` |
| 32,768 | 6, 8 | 1, 2, 3, 4, 5, 7 | 822,608,896 | 1,212,678,144 | 10953 | 78 | `77ac90953cfdc4dc` |

The remaining slots used wide P8. KV totals include room for all 128
appends and exclude transient packing allocations. The 32K P8 allocation
was 32.17% smaller than the dense allocation. Separate dense FP16 KV
controls also reproduced the seed and all 128 outputs three times per
prompt. At 32K the fastest dense repetition was 53.387 tokens/s at
1392.1 MHz and 100.0% busy (rep 2, 2/3 eligible). The separate P8
builds had no pair of eligible series at either length.

A separate diagnostic ran both shaders under distinct pipeline names
in one process. After an eight-step warmup per version, it restored the
same prompt checkpoint before each 128-step decode in A B B A A B order
(A is `ffabd6a5`). Each window followed a 12 s pause and three fresh
idle readings. Both 16K and 32K reproduced the table in every window.
The first series at each length failed the timing filter. Retrying
after the system returned to a nominal thermal state yielded the
following fastest eligible repetitions.

| Prefix | `ffabd6a5` tokens/s (rep, MHz, busy) | Lookahead tokens/s (rep, MHz, busy) | Gain | Eligible before / after |
|---:|---:|---:|---:|---:|
| 16,384 | 58.050 (2, 1383.0, 99.8%) | 59.910 (2, 1398.0, 100.0%) | 3.20% | 3/3, 3/3 |
| 32,768 | 47.220 (3, 1397.9, 99.9%) | 48.563 (2, 1398.0, 100.0%) | 2.84% | 3/3, 3/3 |

Rates use unadjusted wall time. The clock floor filters out slow-clock
windows but the two winners can still have different clocks. At 32K
the separate dense control remained faster than either P8 version on
this input. P8 remains opt-in. Repeat the measurements after changes
to the hardware, compiler, model, prompt or KV policy.

#### Gaussian P8 reconstruction inside attention

The [Metal decoder](../src/ml/metal/kernels/dory2/attention_p8.metal)
now selects the high byte of each compact correction first and combines
it with the original low byte once per lane. A shifted high byte always
ends in zero, so `0xffff` can mark an unmatched channel before the merge.
Refined wide heads load all eight original halves in one aligned 16-byte
read. Only the second set of four selects depends on the extra indices.
The [dispatch code](../src/ml/models/dory2/metal/p8_attention.cr) keeps
the empty-list shortcut for unrefined wide heads. The refinement flag
only selects a schedule. Both kernels accept the same wide representation.
The FP32 Gaussian table, separate multiply and add, FP16 rounding,
outlier selection, hot suffix and reduction order are unchanged.

These M2 Max measurements compare the lookahead decoder at `326fed29`
with the new reconstruction. Each row measures one TG1 attention visit
including append, split, fold and merge, with 1,024 prior FP16 rows.
All winners were 100% busy. All three samples in each series cleared
1370 MHz after three fresh idle readings at or below 12%. Times are
the fastest eligible GPU milliseconds per call.

| Positions | Refined layout | Earlier ms (rep, MHz) | New ms (rep, MHz) | Time saved |
|---:|:---|---:|---:|---:|
| 65,536 | Compact | 1.259623 (3, 1398.0) | 1.226859 (2, 1398.0) | 2.60% |
| 65,536 | Forced wide | 1.400266 (3, 1397.8) | 1.320849 (2, 1398.0) | 5.67% |
| 262,144 | Compact | 4.705352 (2, 1398.0) | 4.589963 (1, 1397.3) | 2.45% |
| 262,144 | Forced wide | 4.477849 (2, 1393.1) | 4.362309 (2, 1397.4) | 2.58% |

The 64K screen used the synthetic attention inputs above and tested
each layout separately. Use `--p8-hot 1024 --p8-refine` and add
`--p8-wide` to force wide heads. Dense FP16 KV took 0.945802 ms
(rep 1, 1398.0 MHz) in a separate control. The 256K check used both
changes together and tiled the 2,944 captured rows of slot 1 as above.
Dense FP16 KV took 3.519721 ms (rep 3, 1397.0 MHz) on that input.
Even the faster wide layout took 23.94% longer than dense there.
The P8 checksums were identical across layouts and versions at each
length (`40a438c01bb5dfc9` and `3489405dcbb199ae`). Skipping corrections
changed the checksum and still failed to catch the 64K dense control.

The final release build of the native profiler repeated the 64K check.
Compact took 1.225327 ms (rep 3) with a paired FP16 control of
0.936542 ms (rep 1). Forced wide took 1.312681 ms (rep 1) with a
paired control of 0.937195 ms (rep 1). All four series had three
eligible samples at 1398.0 MHz and 100% busy with unchanged checksums.

The forced-wide synthetic control with refinement off exposed a cost
when every list was empty. Always loading the payload took 1.322783 ms
(rep 1, 1392.0 MHz) against 1.273095 ms (rep 1, 1390.2 MHz), with two
eligible samples per side. With the shortcut restored, the final build
took 1.275099 ms (rep 2) against 1.266068 ms (rep 3) for `326fed29`.
All three samples per side were eligible at 1398.0 MHz and 100% busy.
That leaves a 0.71% time increase on this control. Automatic packing
would use compact heads for this input.

The [direct unpack test](../spec/dory2_p8_attention_spec.cr) constructs
bytes without either packer. It checks every exception count, signed
zero, subnormals, finite extremes, four corrections in one lane and
nonzero padding payloads through all three kernel variants. Reusing
the first four wide halves for the final four slots or testing for
zero instead of `0xffff` in the final compact select caused the test
to fail.

For the full model, a diagnostic harness retained both caches after
one prefill of the 32,768-token C++ prompt above. It warmed each path
for eight steps under separate pipeline names and restored the same
checkpoint before every 128-step free-running decode. Each timed run
followed a 14 s pause and three fresh utilization readings at or below
12%. The nine windows used D B P B P D P D B order, where D is dense
FP16 KV, B is `326fed29` and P is the new refined P8. The two P8 paths
shared the packed bytes. The slot map, logical KV bytes, seed and all
128 outputs matched the 32K entry above. Retaining both caches precludes
a process-level memory comparison.

Long idle waits exhausted the first clock recording. A second recording
used the same monotonic clock, sampling interval and validation. Each
eligible window was covered by one recording alone. In this series the
best FP16 KV run reached 53.729 tokens/s (rep 3, 1389.2 MHz, 99.22%
busy, 2/3 eligible). The old and new P8 kernels reached 47.263 (rep 3,
1396.7 MHz, 100% busy) and 48.576 (rep 3, 1391.1 MHz, 99.65% busy).
Only one run per P8 version qualified. The 2.78% gain is relative to
this matched baseline. The previous section's separate 32K lookahead
result was already 48.563 tokens/s.

A repeat with the final shader used P D B D B P B P D order. It used
one continuous clock recording and the same 1370 MHz floor. All nine
windows reproduced the seed and all 128 outputs, with SHA-256 prefix
`77ac90953cfdc4dc` for the seed and continuation.

| 32K free decode | Best tokens/s | Rep | GPU MHz | Busy | Eligible |
|:---|---:|---:|---:|---:|---:|
| Dense FP16 KV | 54.812 | 2 | 1396.0 | 100% | 3/3 |
| Refined P8 at `326fed29` | 48.962 | 1 | 1395.6 | 100% | 3/3 |
| New refined P8 | 49.073 | 3 | 1398.0 | 100% | 2/3 |

The two P8 winners differed by 0.23% in throughput and 0.17% in GPU
frequency. The isolated attention savings did not establish a repeatable
full-model speedup. New P8 delivered 10.47% fewer tokens/s than dense
while using 32.17% fewer active KV bytes on this prompt. Keep FP16 KV
as the default. Rerun the paired profiles after a compiler, hardware,
model, prompt or cache-policy change.

The final native build reproduced the `326fed29` results for C++ 16K
greedy replay and Python held-out scoring using `p8-metal-refined 2`.
All 33,554,432 logits matched separately materialized P8 bit for bit.
Against dense FP16 KV, relative L2 was 0.001410 and 0.002023 respectively,
with 256/256 matching top-1 choices. Python also matched the BF16
teacher's 128 top-1 choices. Its mean NLL was 0.08676305 with P8,
0.08675290 with dense KV and 0.08196752 with BF16 weights. The change
preserves P8 reconstruction on these checks. Compression still changes
logits relative to dense KV.

#### Distributing Gaussian P8 softmax across SIMD lanes

The [P8 split kernel](../src/ml/metal/kernels/dory2/attention_p8.metal)
used to maintain three copies of the scalar online softmax recurrence
in every lane. The three scores are SIMD sums. Lanes 0, 1 and 2 can
therefore track one head each and broadcast its pair of FP32 weights.
The remaining lanes follow head 2 but never write statistics. All 32
lanes still accumulate four channels for each of the three queries.
This uses one SIMD call to `precise::exp` per key instead of three.
The cold loop points its last lookahead at the current row, so the
same update handles the last key without reading past the prefix.
The hot suffix continues the same state. The Gaussian reconstruction,
exception policy, reduction order, scratch layout and FP16 path are
unchanged.

The [Metal spec](../spec/dory2_p8_attention_spec.cr) poisons the append
row in both caches and checks all 2,048 appended halves. Where dense
attention uses the same 256-key blocks, it compares all 128 numerator
words, the peak and the denominator of every live head and block with
separately materialized P8. The targeted final block must have strictly
increasing peaks within each group of three. This catches errors that
can disappear during the final reduction. Flipping one bit in the first
block after GPU completion made the test fail at the expected word.

On M2 Max, each 256K sample timed 270 TG1 visits including append,
split, fold and merge after 33 untimed visits. As above, the input
tiles 2,944 captured slot-1 KV rows and uses a synthetic query and
append with 1,024 prior hot rows. The reference shader is `1b67c935`.
Each repetition followed three fresh GPU utilization samples at or
below 12%. All three repetitions per series cleared 1370 MHz. The
fastest GPU times per visit were all at 1398 MHz and 100% busy.

| 262,144 positions | Earlier ms (rep) | New ms (rep) | Time saved vs FP16 |
|:---|---:|---:|---:|
| Dense FP16 KV control | — | 3.469000 (2) | — |
| Refined compact P8 | 4.563500 (2) | 3.331085 (2) | 3.98% |
| Refined forced-wide P8 | 4.332893 (3) | 2.990244 (3) | 13.80% |

Both P8 layouts retained checksum `3489405dcbb199ae`. Their times fell
by 27.01% and 30.99% respectively against the previous P8 shader.
The dense checksum was `9811055ab04e8b25`. This is an isolated attention
comparison on tiled KV. It does not measure generation after a 256K
prefill.

The [release profiler](../scripts/dory2_reference/profile_attention.cr)
also tested synthetic inputs with `--phase tg --sizes 65536` and
`--p8-hot 1024 --p8-refine`, then repeated with `--p8-wide`. Each
layout had its own dense control. All three passes per series qualified
and every winner ran at 1398 MHz and 100% busy. Compact took 0.907790 ms
(rep 1) versus 0.943632 ms (rep 1) for dense, a 3.80% time saving.
Wide took 0.922382 ms (rep 1) versus 0.944280 ms (rep 3), saving 2.32%.
Both retained the P8 checksum `40a438c01bb5dfc9`. These results do not
justify forcing a single layout across all lengths and inputs.

For free generation, the three-arm profiler above used one Q4_K_M
prefill per prompt, restored the checkpoint between runs and timed
128 consecutive greedy steps through the vocabulary projection.
It warmed each mode for eight steps and excluded conversion and
checkpoint work. Both caches stayed resident. D denotes dense FP16 KV,
B the P8 shader at `1b67c935`, and P the new shader. Both P8 paths
used the same refined bytes with two protected slots and a hot suffix
of 1,024 rows. The 32K C++ prompt above used D B P B P D P D B order
with a 12 s pause before each idle check.

| 32K free decode | Best tokens/s | Rep | GPU MHz | Busy | Eligible |
|:---|---:|---:|---:|---:|---:|
| Dense FP16 KV | 54.118 | 2 | 1370.9 | 100% | 2/3 |
| Earlier P8 | 48.956 | 3 | 1393.1 | 100% | 1/3 |
| New P8 | 55.582 | 3 | 1385.3 | 99.98% | 1/3 |

All nine runs reproduced seed 10953 and all 128 outputs (digest prefix
`77ac90953cfdc4dc`). New P8 gained 13.53% over the previous P8 and
2.71% over dense in this series. Only one sample qualified for each
P8 shader and the winning clocks differed. Treat the margin over dense
as specific to this comparison.

For 64K, the input concatenated the 50,219 token IDs of
`src/llama-context.cpp` with the first 15,317 IDs of
`src/llama-grammar.cpp` from the same llama.cpp revision. The resulting
ID file had SHA-256 prefix `f153933e735a81f5`. Slots 3 and 8 stayed in
FP16, slot 0 used wide P8 and the other six used compact P8. Active
KV required 1,627,915,264 bytes versus 2,420,637,696 for dense, a
32.75% reduction. These counts exclude packing scratch and are not
process memory measurements. The first series used P D B D B P B P D
order and a 16 s pause. A concurrent CPU build overlapped part of
this series. No run reached 1370 MHz. All nine still reproduced seed
1763 and the same 128 tokens (digest prefix `664c38263598ac6d`).

A repeat in D B P B P D P D B order added a 40 s cooling interval
after warmup, an 18 s rest per run and a bounded wait for CPU load
to subside before checking GPU utilization. The CPU wait cap was 45 s
for the first run, 19 s for the next two and 10 s thereafter to fit
the recording window. All nine continuations matched the first series.
Eight clock readings were below the cutoff and one was incomplete.
There is no qualified 64K full-model throughput comparison.

The native replay reproduced every metric in the preceding C++ 16K
and Python held-out checks. All 33,554,432 logits matched separately
materialized P8 bit for bit. Top-1 matched dense KV on 256/256 rows
and BF16 weights on 128/128 Python rows. Python mean NLL remained
0.08676305 for P8, 0.08675290 for dense KV and 0.08196752 for BF16
weights. This tests the arithmetic change within P8. Compression still
perturbs logits relative to FP16 KV. Keep FP16 KV as the default and
repeat the comparisons for other prompts, cache policies, compilers,
models or GPUs.

### Three cold positions per SIMD group and P8 layout selection

The [P8 split kernel](../src/ml/metal/kernels/dory2/attention_p8.metal)
scores three consecutive cold positions against three queries sharing
a KV head. Lanes 0–2, 4–6 and 8–10 compute all nine softmax factors
with one SIMD call to `precise::exp`. Each position sees the maximum
of all earlier scores, including the earlier positions in this triple.
The three numerator and denominator updates stay in key order. Lookahead
never crosses the last cold row. The remaining zero to two keys and the
FP16 suffix use single-position updates. Prefill is unchanged.

The layout is selected at freeze time and the kernel follows the layout.

* For refined Wide, use triples. For refined Compact, use triples only
  from 32,768 frozen rows. Shorter Compact prefixes and unrefined P8
  keep the earlier schedule. The growing suffix cannot switch kernels.
* By default P8 still tries Compact (2,304 bytes/row) per logical slot
  and retries Wide (2,560) when four exception records do not suffice.
  To choose Wide by length, call
  `freeze_p8!(1024, protect: 2, refine: true, wide_from_cold_rows: 15_360)`
  or pass `--wide-from-cold-rows 15360` to
  [bench_p8_decode.py](../scripts/dory2_reference/bench_p8_decode.py).
  The cutoff is inclusive and counts prompt rows minus the hot suffix.
  It accepts 1 through 262,143. A cutoff of 1 forces Wide for every
  converted slot. Omit it to recover the original packing policy.
  Protected slots stay in FP16. Wide stores exception halves together
  in a 160-byte head and keeps the same refinement budget. Dense FP16
  KV remains the session default.

The M2 Max comparison used the tiled slot-1 fixture above, 1,024 prior
hot rows, a synthetic query and append, and the shader at `ec7cfad9` as
the single-position reference. Each sample timed append, split, fold
and merge for 1,510, 985 or 268 visits respectively. Each series had
three eligible repetitions after an idle check of three readings at
or below 12%. All winners in this table ran at 1398 MHz and 100% GPU busy.
Times are GPU milliseconds per attention visit, with repetition in
parentheses. The reference layout is indicated in each row.

| Positions | Reference layout | Single ms | Triple Compact ms | Triple Wide ms | Common P8 checksum |
|---:|:---|---:|---:|---:|:---|
| 32,768 | Compact | 0.492258 (3) | 0.509089 (1) | 0.474206 (2) | `e1fee9f02e8e4fba` |
| 65,536 | Compact | 0.900602 (3) | 0.876154 (3) | 0.796893 (1) | `8d6ca01b2edf1bf2` |
| 262,144 | Wide | 2.988295 (1) | 3.205593 (3) | 2.952593 (1) | `3489405dcbb199ae` |

Triples cost 3.42% in the 32K Compact case, which has fewer than 32,768
cold rows. At 64K they saved 2.71% in Compact. Switching to Wide saved
a further 9.05% relative to triple Compact. At 256K the same-layout
gain in Wide was 1.19%. These are isolated attention results. The
32,768-row scheduling cutoff lies between two measured cold lengths,
31,743 and 64,511 (each visit includes one append). The exact crossover
is unknown. Recheck the timings on a new device, compiler or workload.

The [native free-decode driver](#free-running-decode-after-a-long-prefill)
tested layout selection on the C++ 16K prompt with 1,024 hot rows,
two protected slots and a 7 s rest. With a cutoff of 15,361, slots
2, 3, 4, 5 and 8 stayed Compact. At exactly 15,360 cold rows they
switched to Wide. Slots 6 and 7 stayed in FP16. Active KV rose from
423,887,872 to 443,548,672 bytes (+18.75 MiB). All six runs qualified
and reproduced the seed and 128 generated IDs (SHA-256 prefix
`f0f5ed7b65959c0c`). The fastest runs were both repetition 2.
The mixed layout reached 62.874 tokens/s at 1395.9 MHz and 99.9%
GPU busy. Wide reached 64.907 at 1397.6 MHz and 100% busy (+3.23%).

On the first 4,096 IDs of the same prompt, the driver tested forced
Wide first, then the 15,360 cutoff. The latter kept five slots Compact
at 3,072 cold rows. Both kept slots 7 and 8 in FP16. All six runs
qualified and matched (seed and output digest prefix `f5e97d8d44a5df75`).
Both winners were repetition 1 at 1398 MHz and 100% busy. Wide added
3.75 MiB for 67.191 versus 66.809 tokens/s (+0.57%). This small
difference is weak evidence for widening short prompts. The 15,360
example prioritizes memory there and is independent of the Compact
kernel cutoff.

For full decode, each series used one Q4_K_M prefill of the same
65,536 C++ IDs as above. The comparison used the previous P8
shader (B), triples with the same mixed allocation (T) and triples with
all converted slots widened (W). To isolate layout, the comparison
harness expanded the six Compact slots after calibration and checked
every one of their 6,193,152 heads against the original records.
Slot 0 was already Wide. Slots 3 and 8 and the 1,024 hot rows stayed
in FP16. Active KV grew from 1,627,915,264 to 1,727,005,696 bytes
(+94.5 MiB). Both layouts were resident for timing. The harness
restored the same checkpoint between 128-token greedy runs and
excluded prefill, conversion, warmup, idle gates and restore.

The first series used T W B W B T B T W order with 13 s of rest before
each CPU and GPU check. Only the third T and W repetitions cleared
1370 MHz. T reached 46.449 tokens/s at 1390.96 MHz and 99.39% busy.
W reached 48.160 at 1390.10 MHz and 99.36% busy (+3.68%). None of
the B repetitions qualified.

The repeat used W T B T B W B W T order with a 150 s pause after the
eight-step warmup and 15 s rest per repetition. All nine samples
passed the GPU checks (three fresh idle readings at or below 12%,
at least 1370 MHz, 70% busy and 70% clock coverage during decode).
The host quiet check timed out on seven runs, including the best B
and W runs, so CPU contention may affect these wall times.

| 64K free decode | Best tokens/s | Rep | GPU MHz | Busy |
|:---|---:|---:|---:|---:|
| B · single, mixed | 45.333 | 2 | 1397.33 | 99.85% |
| T · triples, mixed | 47.019 | 1 | 1392.15 | 99.73% |
| W · triples, Wide | 48.099 | 1 | 1390.59 | 99.00% |

Triples gained 3.72% with the layout held fixed. Wide added 2.30%
for a combined 6.10% in the repeat. All 18 runs across the two
series reproduced seed 1763 and the same 128 outputs (digest prefix
`664c38263598ac6d`). On the eight shared warmup inputs per series,
both candidates matched every bit of the 1,048,576 reference logits.
These runs compare P8 variants only.

The C++ 16K greedy and Python held-out replays reproduced the earlier
quality metrics exactly. All 33,554,432 logits matched materialized P8
bit for bit. Top-1 matched dense KV on 256/256 rows and BF16 weights on all
128 Python rows. The P8 compression error relative to dense KV remains.
The block-level Metal tests also cover rising and falling scores in
the first triple, both possible tail lengths, a hot handoff and the
Compact dispatch boundary. Omitting the middle score from the last
position's running maximum in a test build failed the bitwise check.

### P8 decode with a single reduction dispatch

The [P8 reducer](../src/ml/metal/kernels/dory2/attention_p8_reduce.metal)
keeps the split over independent 256-key blocks. A head can span 1,024
such blocks at 256K. They finish in separate threadgroups before the
reduction starts. In the second dispatch, one group per query head
folds 16 partitions in parallel. Four lanes compute rescaling factors
using the running maximum before each block. All lanes apply the factors
in the original FP32 order. The first SIMD group then merges the 16
states in threadgroup memory.

Through 4,096 keys, each partition has only one block and goes straight
to the original merge. Both paths remove a dispatch and avoid writing
and rereading a 198 KiB plane per P8 attention visit. This counts logical
buffer accesses. The scratch reservation stays unchanged for the
separate fold and merge fallback if the optional pipeline is unavailable
or cannot run 512 threads at SIMD width 32. Dense KV, prefill, the P8
format and the layer protection policy are unchanged.

On M2 Max the control was `6283ae9e`. A local Metal microbenchmark
repeated the reduction on the same synthetic FP32 block states, timing
pre-encoded command buffers on the GPU. A second harness timed the
whole attention visit on the tiled slot-1 Wide fixture above, including
the append and split, with 1,024 previous hot rows. The fastest of
three eligible repetitions per arm is shown below. Each timed window
required three fresh idle readings at or below 12%, at least 1370 MHz,
70% busy and 70% clock coverage. Every winner ran at 100% busy and
1398 MHz except the new 256K whole visit at 1397.8 MHz.

| Keys | Separate µs | Fused µs | Visits per window | Whole visit before ms | Whole visit after ms | Time saved |
|---:|---:|---:|---:|---:|---:|---:|
| 16,384 | 6.3834 | 4.0541 | 3,800 | 0.257139 | 0.253418 | 1.45% |
| 65,536 | 12.7692 | 7.7956 | 1,000 | 0.801640 | 0.798516 | 0.39% |
| 262,144 | 43.2111 | 29.3595 | 275 | 2.976345 | 2.963495 | 0.43% |

Repeated reduction alone saved 32–39% of its time. Its cache conditions
differ from those following a split. The whole-visit differences are
small and the old and new checksums matched at all three sizes.

For free generation, a paired build of `6283ae9e` switched only the P8
reduction between separate (S) and fused (F) dispatches. Each C++ prompt
used one Q4_K_M prefill, 1,024 hot rows, two protected FP16 slots and
refined Wide for the other seven. The harness restored the same checkpoint
before each 128-token greedy run in S F F S S F order. It excluded the
restore, the eight-step audit and all idle waits from wall time. After
the audit it rested 24 s at 16K and 130 s at 64K, plus 8 s and 12 s
respectively before each run. All 12 runs passed the host quiet check
and the GPU filters above. Each winner was 100% GPU busy.

| Prompt | Separate tokens/s (rep, MHz) | Fused tokens/s (rep, MHz) | Change |
|---:|---:|---:|---:|
| 16,384 | 63.523 (2, 1398.00) | 63.838 (2, 1397.67) | +0.50% |
| 65,536 | 47.818 (2, 1397.46) | 48.036 (3, 1395.60) | +0.46% |

Every run reproduced the previous seed and 128 generated IDs for its
prompt. The eight shared inputs per prompt gave bitwise equal logits.
These small within-series gains did not exceed the earlier Wide runs
above. Repeat the paired comparison after compiler or device changes.

The [GPU spec](../spec/dory2_p8_attention_spec.cr) compares 3,072
output words against separate fold and merge on synthetic block states.
It covers all four tile widths, changing and tied peaks, NaN padding
and up to 64 block planes. The integrated check also inspects the
reserved plane. A scratch build reporting a 256-thread pipeline limit
used that plane and marked the fused-only check pending. Dropping the
second lane from the running maximum in another test kernel changed all
3,072 output words at 65,537 keys on random block states.

The 16K C++ greedy replay and Python held-out replay matched materialized
P8 bitwise on 33,554,432 logits in total. Top-1 matched FP16 KV on all
256 rows and BF16 weights on all 128 Python rows. Python NLL stayed at
0.08676305 for P8, 0.08675290 for FP16 KV and 0.08196752 for BF16.
These checks bound the change to the reduction on these inputs. P8
storage still changes logits relative to the dense cache.

### Skipping rescaling when all nine P8 scores stay below their peaks

The [P8 split kernel](../src/ml/metal/kernels/dory2/attention_p8.metal)
scores three cold keys before requesting the codes for the next triple.
It requests those codes before unpacking the current values. Every lane
sees the same scores after the SIMD sums. For finite scores, the
kernel checks whether each query's three scores are strictly below its
previous maximum. In that case each running sum has a multiplier of
exactly one. Each lane can select its position before computing the
exponential. The kernel still adds each weighted value and denominator
term in key order. A tie or a new maximum on any head takes the
original recurrence for the whole triple.

The short update disables contraction so the value product rounds to
FP32 before addition. On M2 Max, letting the compiler contract that
expression changed the 64K checksum. The correction records, Gaussian
table, precision, cache policy, single-position kernel and reduction
are unchanged. This optimization applies to refined Wide and to refined
Compact from 32,768 cold rows. It does not affect prefill.

On M2 Max the control was `d9f86ed2`. A local harness timed the append,
split and fused reduction with the tiled slot-1 fixture above, a synthetic
query and 1,024 prior hot rows. Each timed window followed three fresh
idle readings at or below 12% and an untimed warmup of one eighth of
the visit count, rounded down. All three repetitions per series passed
the 1370 MHz, 70% busy and 70% clock coverage filters. Every winner
ran at 1398 MHz and 100% GPU busy. Old and new P8 checksums matched
at each length, including across layouts.

| Keys | Layout | Visits per window | Control ms (rep) | New ms (rep) | Time saved |
|---:|:---|---:|---:|---:|---:|
| 16,384 | Wide | 3,850 | 0.251935 (2) | 0.237883 (2) | 5.58% |
| 65,536 | Wide | 1,130 | 0.794062 (3) | 0.731429 (2) | 7.89% |
| 65,536 | Compact | 1,130 | 0.871761 (3) | 0.820180 (1) | 5.92% |
| 262,144 | Wide | 305 | 2.944098 (3) | 2.739416 (2) | 6.95% |
| 262,144 | Compact | 305 | 3.196643 (2) | 3.004754 (1) | 6.00% |

Dense FP16 KV took 0.934798 ms at 64K (rep 1) and 3.458875 ms at
256K (rep 3) on the same fixture. The 256K measurements cover one
attention visit. Full-model timings below stop at 64K.

The [GPU spec](../spec/dory2_p8_attention_spec.cr) uses one-hot queries
to force a new peak for one head on the last key of the second triple,
followed by ties and a triple below all three peaks. It compares each block
against independently reconstructed P8 in the dense kernel. In two
isolated negative controls on this fixture, ignoring the third score
in the test for a new maximum changed word 0 of the first block.
Allowing contraction in the short update changed word 5.

The full Q4_K_M comparison used the same C++ prompts, Wide layout and
one shared checkpoint per length as the reduction test above. Only
the split shader changed. Control A and candidate B ran in A B B A A B
order, with 128 greedy steps per run and no drafting. At 16K the first
run of each arm failed the CPU quiet check. Both other runs per arm
qualified. At 64K all six qualified. GPU busy was 100% for the 16K
winners and 99.96% and 99.45% respectively for the 64K winners.

| Prompt | Control tokens/s (rep, MHz) | New tokens/s (rep, MHz) | Change |
|---:|---:|---:|---:|
| 16,384 | 64.613 (3, 1397.51) | 64.817 (3, 1398.00) | +0.32% |
| 65,536 | 48.487 (1, 1397.92) | 49.319 (1, 1389.35) | +1.72% |

All 12 runs reproduced the previous token IDs. For each prompt a separate
untimed audit compared all 131,072 logits at each of the 128 steps
against the control. All 33,554,432 words matched bitwise. The 16K
timing difference is small relative to run-to-run variation. Recheck
timing and rounding after a compiler or device change.

The separate 16K C++ greedy and Python held-out replays reproduced the
reduction test's quality metrics. Metal matched materialized P8 bitwise
on another 33,554,432 logits. Top-1 matched FP16 KV on 256/256 rows and
BF16 weights on 128/128 Python rows. Python NLL remained 0.08676305 for
P8, 0.08675290 for FP16 KV and 0.08196752 for BF16. The cache formats
still produce different logits.

### Cross-loop KV residuals at a fixed attention error

On the M2 Max with Q4_K_M and two loops, independent refined P8 was
smaller than every uniform residual configuration that met its error
limits on both held-out prompts. This is an offline test of three recurrent
layers. It leaves the production cache policy unchanged.

The [capture probe](../scripts/dory2_reference/capture_kv_pairs.cr) records
both visits to physical layers 19, 26 and 33. Each of four prompts has
4,096 IDs, a prefill of 4,080 and 16 teacher-forced single-token appends.
The instrumented and ordinary passes produced bitwise identical logits on
all 64 appends. The prefix of 3,072 rows is cold. The remaining 1,024 rows
are FP16, with 1,009 through 1,024 visible at the scored positions.

The [packer](../scripts/dory2_reference/pack_kv_pairs.cr) encodes the
second visit in native refined P8, decodes it to FP16, then subtracts
that reconstruction from the first visit in FP32. It restores the first
visit by adding the decoded residual and rounding to FP16. The
[experimental codec](../scripts/dory2_reference/kv_residual_codec.cr)
uses Gaussian QBit planes for each 128-channel K or V vector. P2 and P3
extend the Gaussian prefix table with conditional normal means. P4 uses
the existing table. Each vector costs `8 + 16*p + 3*n` bytes for FP32
moments, p planes and n largest-error exceptions (channel and FP16
residual). Refined P8 used Compact throughout, at 144 bytes per vector.

The [scorer](../scripts/dory2_reference/kv_residual.py) holds queries fixed,
applies causal masking and computes GQA in Float64. The reference with
unmodified KV agreed with captured Metal to relative L2 below 3.75e-7.
Each layer must independently meet the P8 sum of squared output errors
before the output projection, on each held-out prompt. The table pools
relative L2 over the three first visits for readability. Both visits are
charged for all six slots, including 24 MiB of hot rows. Three unrelated
slots, allocator padding and staging are excluded.

| First visit, second in P8 | Six slots (MiB) | Russian error | C++ error | All six limits met |
|---|---:|---:|---:|:---:|
| Independent P8 | 64.500 | 0.2065% | 0.3403% | yes |
| P2 residual | 49.875 | 17.6532% | 41.3665% | no |
| P3 residual | 52.125 | 13.0651% | 29.2529% | no |
| P4 residual | 54.375 | 9.7617% | 19.8557% | no |
| P4 with 16 exceptions | 61.125 | 0.5605% | 1.1446% | no |
| P4 with 24 exceptions | 64.500 | 0.4572% | 0.9262% | no |
| P4 with 64 exceptions | 81.375 | 0.2196% | 0.4119% | no |
| P4 with 80 exceptions | 88.125 | 0.1420% | 0.2751% | yes |

The main sweep used 0, 4, 16, 32, 64, 96, 112 and 120 exceptions.
For each direction a discrete search on English and Python minimized
bytes per layer under its pooled P8 error bound. Each KV head controls
three disjoint query heads, so squared errors add exactly over KV heads
at this boundary. Choices included P8 and FP16 fallback. A mixed layer
costs eight additional selector bytes. Both directions chose P8 for
all 24 heads. Allowing P4 on just K or V with 0, 4, 16 or 32 exceptions
also selected all P8. On C++ the first-visit P4 residual alone gave
16.5753% when applied only to K and 1.6927% only to V, with the other
operand in P8.

Follow-up checks at 24 and 80 exceptions used the two held-out prompts
without retraining the policies. Among measured uniform settings,
P4 with 80 corrections was the smallest passing first-visit residual.
The reverse direction first passed by size at P3 with 112 corrections
and 99.375 MiB. Intermediate correction counts remain untested.

To reproduce, build the bridge and set `link` and `DORY2_Q4_GGUF` as in
[Full attention through 256K](#full-attention-through-256k). Set `D` to
a fresh working directory containing the four named comma-separated ID
files. Use 4,096 or more IDs per file. Run each Metal process separately
on an idle GPU. The scorer needs Python 3 and NumPy.

```sh
s=scripts/dory2_reference
for tool in capture_kv_pairs kv_attention_replay; do
  scripts/run_safe.sh "$(command -v crystal)" 300 10000 build "$s/$tool.cr" \
    --release --link-flags "$link" -o "$D/$tool"
done
scripts/run_safe.sh "$(command -v crystal)" 240 10000 build "$s/pack_kv_pairs.cr" \
  --release -o "$D/pack"
for name in english python russian cpp; do
  scripts/run_safe.sh "$D/capture_kv_pairs" 200 16000 "$D/$name.ids" "$D/$name" 16
  scripts/run_safe.sh "$D/pack" 480 8192 "$D/$name" "$D/$name/packed" \
    3072 0,4,16,32,64,96,112,120
  python3 -B "$s/kv_residual.py" score "$D/$name" "$D/$name/packed" 3072 \
    --emit "$D/$name/replay" > "$D/$name.json"
done
python3 -B "$s/kv_residual.py" fit "$D/english.json" "$D/python.json" > "$D/policy.json"
python3 -B "$s/kv_residual.py" report "$D/policy.json" "$D/russian.json" "$D/cpp.json"
scripts/run_safe.sh "$D/kv_attention_replay" 240 16000 "$D/cpp/replay/p8" --batches 320 --reps 3
```

Use a fresh packing directory for `--reverse`, add `--split-p4` to scoring
for separate K/V choices, or use counts `0,24,80` for the follow-up.
The [Metal replay](../scripts/dory2_reference/kv_attention_replay.cr)
takes already reconstructed FP16 rows. The intact C++ replay reproduced
all three attention outputs bit for bit. All 24 final samples across eight
variants passed the 1370 MHz, 70% busy and 70% clock coverage filters
after three idle readings at or below 10%. The replay checks the arithmetic
of append and attention. It excludes codec execution, cross-layer feedback
and generated-token quality. No resident KV savings or throughput gain
is inferred.

### P8 keys and attention-calibrated P4 value deltas

A mixed first-visit V stream reduced **six recurrent slots from 64.500 to
63.762 MiB** at 4,096 tokens. All 24 layer-by-prompt errors were below
independent P8 over the next 16 appends. Individual appends regressed in
21 of 384 comparisons. This experiment does not change the runtime cache.

The [capture probe](../scripts/dory2_reference/capture_kv_pairs.cr) can
also save Q and pre-projection attention output for the last 128 prefill
rows, positions 3,952 through 4,079. The [fitter](../scripts/dory2_reference/kv_value.py)
uses only this window with the causal prefix. It keeps every cold K and
the second visit's V in refined P8. For each first-visit V vector, it
ranks FP16 restores by the P8 reconstruction error energy times the
squared norm of its column of P8 attention probabilities. It ranks the
remaining vectors by the analogous corrected P4 cost, starting with the
smallest. Layers 19, 26 and 33 use 8%, 25% and 40% P4 respectively,
with 2%, 4% and 4% exact FP16. The rest stay in P8.

At fixed keys the output is linear in V. The [optimizer](../scripts/dory2_reference/kv_value_opt.py)
starts with the four largest final V errors per P4 vector. It then makes
one coordinate sweep against full output error, including the effect
of P8 keys. For a channel with reconstruction error `d`, attention column
`a` and current output error `E` before patching that row, restoring the
original removes `a*d`. The score is the SSE reduction
`2*d*dot(a,E) - dot(a,a)*d*d` plus a local penalty credit
`8*dot(a,a)*d*d`. The sweep is discarded if true calibration SSE increases.

The [format](../scripts/dory2_reference/kv_value_codec.py) charges 16 header
bytes, two bits per vector and a 32-bit offset per 32 vectors. Record sizes
are 144 bytes for P8, 256 for FP16 and 84 for the Gaussian P4 residual
with four channel IDs and four original FP16 values. Each cold V stream
contains 24,576 token-head vectors. Actual serialized lengths include
all metadata. The three changed streams save 773,408 bytes (7.28% of
those streams, 1.14% of the six slots including the 24 MiB hot suffix).
The other three model slots, allocator padding, scratch and fitting
workspace are outside the accounting boundary.

| Policy | Six slots, MiB | Layer limits passed | Pooled relative L2 | Steps over P8 | Worst step / P8 |
|---|---:|---:|---:|---:|---:|
| Independent P8 | 64.500 | 24/24 | 0.394845% | 0/384 | 1.000 |
| Selected, four patches | 63.762 | 24/24 | 0.376468% | 21/384 | 1.340 |
| Same allocation, local patches | 63.762 | 24/24 | 0.376086% | 25/384 | 1.190 |
| No local penalty | 63.762 | 23/24 | 0.377688% | 23/384 | 1.341 |
| Smaller P4 fractions | 64.158 | 24/24 | 0.374727% | 10/384 | 1.100 |
| Conservative fractions | 64.334 | 24/24 | 0.378221% | 6/384 | 1.013 |
| No exact FP16 vectors | 63.500 | 16/24 | 0.397408% | 57/384 | 1.342 |

English and Python were used for development. The first passing profile
on Russian and C++ was frozen before two further disjoint C++ spans.
Two additional inputs used the first 4,096 IDs of `docs/inkling2-inference.md`
and `src/ml/metal/kernels/dory2/gdp_q4_decode.metal` at `5c53fe02`.
No pair shared a 32-token span. Each prompt fits its own prefix and scores
the next 16 queries against causal FP16 KV at fixed Q. The pooled metric
is the square root of total squared error divided by total reference
energy. Each layer limit instead compares the 16-step error for one
layer on one prompt with its own P8 error.

Removing the patches while preserving the mode map gave 63.557 MiB
and failed one limit (1.027 times P8). Uniform P4 with 16 patches failed
all six screening limits. On English, raising layer 19 to 25% P4 reduced
calibration error to 0.919 times P8 yet raised later error to 1.510 times
P8. The coordinate sweep has no consistent advantage over local patches.
Neither the layer gate nor the unchanged capture logits establish quality
of generated tokens with a live compressed cache.

Use the binaries and variables from the preceding experiment and a fresh
directory `D` containing `prompt.ids`. Each recipe is
`patches,P4-percent,FP16-percent,sweeps[,penalty]`. A slash separates
layers. Set sweeps to zero for local corrections. The output directory
for fitting must be new.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
s=scripts/dory2_reference
scripts/run_safe.sh "$D/capture_kv_pairs" 200 16000 "$D/prompt.ids" "$D/capture" 16 --calibration 128
scripts/run_safe.sh "$D/pack" 480 8192 "$D/capture" "$D/encoded" 3072 0
python3 -B "$s/kv_residual.py" score "$D/capture" "$D/encoded" 3072 > "$D/source.json"
python3 -B "$s/kv_value.py" fit "$D/capture" "$D/encoded" "$D/source.json" "$D/mixed" \
  --recipe 4,8,2,1,8/4,25,4,1,8/4,40,4,1,8 \
  --recipe 4,8,2,0/4,25,4,0/4,40,4,0 \
  --recipe 4,8,2,1,8/4,15,3,1,8/4,20,4,1,8 \
  --recipe 4,5,1,1,8/4,8,2,1,8/4,10,2,1,8
python3 -B "$s/kv_value.py" score "$D/capture" "$D/encoded" "$D/source.json" "$D/mixed" \
  --emit "$D/replay" > "$D/values.json"
scripts/run_safe.sh "$D/kv_attention_replay" 240 16000 \
  "$D/replay/n4d8e2s1r8_n4d25e4s1r8_n4d40e4s1r8" --batches 320 --reps 3
```

The scoring phase decodes the mixed bytes with the corresponding P8
donor and checks prefix identity. `steps_vs_p8` exposes regressions
hidden by `within_budget`. Metal replay consumes reconstructed FP16
buffers. On the C++ prompt, 29 of 42 samples passed the preceding idle,
frequency, coverage and utilization checks. Best GPU time per attention
call was 97.67 µs at 1,394 MHz for P8 and 98.19 µs at 1,392 MHz for the
selected profile. Both use the same kernel. The timings exclude fitting
and decoding, and establish no end-to-end speedup.

### Adaptive P4 corrections and native Metal replay

The [DVV2 experiment](../scripts/dory2_reference/kv_delta.py) keeps both
visits' K and the second visit's V in independent refined compact P8.
The first visit can refer to the second only after both visits have
finished the cold prefix. As above, each input has 3,072 cold rows,
1,024 hot FP16 rows, 128 calibration queries and 16 later appends.
The live model's cache policy is unchanged.

For each layer the previous four-patch recipe determines which vectors
use P8, FP16 or P4. The adaptive alternatives rank up to eight original
FP16 channels per P4 vector by the single-channel score above, evaluated
against the full **unpatched** mixed output. A dynamic program maximizes
the sum of these scores in each 64-vector page. Its budget is 25%, 50%
or 100% of the additional aligned bytes required by four patches on every
P4 vector. Alignment slack is usable. Interactions between changes make
the sum an approximation. The reported errors come from decoding the
sealed bytes and recomputing causal attention. The fixed-four control
retains the original coordinate sweep.

The [codec](../scripts/dory2_reference/kv_delta_codec.py) uses a 16-byte
header, a 32-bit absolute offset per page and a 16-bit descriptor per
logical vector. The low 12 bits address words within the page. The high
four bits encode P8 (15), FP16 (14) or the P4 patch count (0 to 8).
Physical order is stable within those three groups. P8 and FP16 occupy
144 and 256 bytes. P4 stores two FP32 moments, 64 bytes of paired
nibbles and three bytes per patch, padded to a word. Pages start on
16-byte boundaries. These costs are included in the table.

The original 8/25/40% P4 allocation failed on the third 4K span of the
Inkling manual. With the preselected 50% patch budget, the relative
error of layer 33 reached 1.293 times P8. At append 13, one query assigned
56.34% probability to row 1,711 under the P8 keys, up from a calibration
maximum of 0.061% for that KV head and row. Restoring just that V vector
to P8 after observing the failure reduced the ratio to 0.951. This
diagnostic uses future information and is excluded from fitting.

The revised allocation (`--cap-last`) reduces layer 33 to 20% P4.
It retains 8/25% on layers 19/26 and 2/4/4% exact FP16. It was frozen
before evaluating the second 4K spans of the manual and GDP Metal source.
The 12 prompts comprise the preceding eight and spans [8192,12288) and
[4096,8192) of both sources, with no common 32-token span across prompts.
The two final spans are held out from this adjustment. They come from
the same source documents. The 50% budget passed all six held-out layer
limits, with three of 96 individual steps over P8. On the full panel the
uncapped profile passed 35/36 at 63.779 MiB.

| Revised allocation | Mean MiB | Layer limits | Pooled relative L2 | Steps over P8 | Worst step / P8 |
|---|---:|---:|---:|---:|---:|
| Independent P8 | 64.500 | 36/36 | 0.372555% | 0/576 | 1.000 |
| No patches | 64.017 | 32/36 | 0.356793% | 40/576 | 2.318 |
| Fixed four | 64.167 | 36/36 | 0.354738% | 19/576 | 1.881 |
| Adaptive 25% | 64.050 | 36/36 | 0.355229% | 25/576 | 2.150 |
| Adaptive 50% | 64.089 | 36/36 | 0.354928% | 21/576 | 2.037 |
| Adaptive 100% | 64.167 | 36/36 | 0.354657% | 18/576 | 1.893 |

The 50% budget averages 1.949 patches per P4 vector. It saves 431,156
bytes (0.64%) across the six slots, including the hot suffix and counting
the second visit's V once. This is serialized storage assuming shared
donor V, excluding other slots, LUTs, allocator padding, workspace and
diagnostics. The replay supplies a separate donor V file for the first
visit. It does not measure total resident memory for a live model.

The [Metal kernel](../scripts/dory2_reference/kv_delta.metal) resolves
32 addresses across a SIMD group, broadcasts them in causal order and
loads the next pair of codes while processing the current one. It reuses
compact P8 unpacking, the three-query GQA update and the final reduction.
The [replay](../scripts/dory2_reference/kv_attention_replay.cr) validates
record layout before dispatch. It compares all 9,437,184 reconstructed
cold V values bitwise with the CPU decoder before timing each mixed run.
The diagnostic buffer is released before warmup. Only the hot suffix
of the dense KV fixture is uploaded for timed attention.

Use the preceding capture and packed inputs with a rebuilt replay binary.
Each replay invocation should run separately under the idle and clock
guards described above. Omit `--cap-last` to reproduce the rejected profile.

```sh
python3 -B "$s/kv_delta.py" fit "$D/capture" "$D/encoded" "$D/source.json" "$D/adaptive" --cap-last
python3 -B "$s/kv_delta.py" score "$D/capture" "$D/encoded" "$D/source.json" "$D/adaptive" \
  --emit "$D/native" > "$D/adaptive-scores.json"
scripts/run_safe.sh "$D/kv_attention_replay" 240 16000 "$D/native/p8" --packed-p8 --batches 256 --reps 3
scripts/run_safe.sh "$D/kv_attention_replay" 240 16000 "$D/native/adapt50" --delta-v --batches 256 --reps 3
```

On an M2 Max, all 24 final samples passed the same clock, utilization
and coverage filters as above. Each series ran separately with three
idle readings at or below 10% before each repeat. The table gives the
best of three GPU times per append and attention call, including inline
decoding and reduction. Each repeat ran 256 batches of 48 calls. Fitting,
upload, diagnostics and the output projection are outside the timing.

| Input | Cold KV | GPU µs/call | Active MHz | GPU busy |
|---|---|---:|---:|---:|
| C++ | Independent P8 | 217.469 | 1397.62 | 99.76% |
| C++ | No patches | 312.713 | 1387.24 | 98.14% |
| C++ | Fixed four | 381.123 | 1397.84 | 99.93% |
| C++ | Adaptive 25% | 324.038 | 1393.08 | 98.19% |
| C++ | Adaptive 50% | 339.086 | 1385.66 | 99.56% |
| C++ | Adaptive 100% | 368.853 | 1397.50 | 99.62% |
| Manual, third span | Independent P8 | 217.438 | 1397.26 | 98.81% |
| Manual, third span | Adaptive 50% | 311.581 | 1394.39 | 99.56% |

The serial-address prototype took 422.206 µs at 1397.27 MHz on C++
with the 50% budget. Resolving 32 addresses together took 407.733 µs
at 1397.96 MHz. Prefetching code words further reduced the time to
339.086 µs in the final build, with identical replay output hashes.
The maximum relative L2 difference from the CPU attention oracle was
below 3.3e-7 for the final series. A one-bit change to the expected
cold V data stopped the replay at the affected channel before warmup.
The original FP16 replay still reproduced all three C++ outputs exactly.

Keep independent P8 for this comparison. Even without patches the mixed
decoder was slower on C++. Adaptive 50% took 56% longer on C++ and 43%
longer on the manual span. Passing the aggregate layer limits at frozen
queries does not establish quality in free generation or at longer contexts.

### Adaptive precision within Gaussian P8

The [offline fitter](../scripts/dory2_reference/kv_ap8_fit.py) keeps the
128 Gaussian byte codes. It rounds each vector's mean and scale to FP16
and tries 16 scale multipliers from 0.95 through 1.70 in steps of 0.05.
The two- and four-exception candidates minimize reconstruction error
separately after FP16 rounding. Searching only near the empirical scale
failed the layer test on all four development inputs, with a worst
English layer at 1.174 times P8 error.

The [allocator and codec](../scripts/dory2_reference/kv_ap8.py) rank blocks
of 64 consecutive rows independently for each KV head and side. Each
slot has 768 blocks. Upgrading a block from two to four exact channels
per vector costs 256 bytes. Each exact FP16 value keeps its low byte in
the code plane. Two indices and their high bytes share one 32-bit word.
The directory uses one tagged absolute offset per block. At 50% upgrades
the measured cost is 138.0625 bytes per vector, including that directory,
versus 144 for refined Compact P8.

For each past query and row with probability p, score a V perturbation
by p² ‖δV‖² and a K perturbation by
p² (q·δK)² ‖V−Y‖² / 128, where Y is the original attention output.
Sum the decrease from two to four exceptions and spend a fixed budget
per slot. This diagonal approximation can miss cancellations. Scoring
reconstructs the serialized bytes, recomputes the full causal softmax
and includes all cross terms.

The comparison uses 12 distinct 4,096-token Q4_K_M inputs, two visits
to layers 19, 26 and 33, 3,072 cold and 1,024 hot FP16 positions per slot.
The 128 calibration queries precede 16 held-out appends. The 50% policy
was selected before testing the second manual and kernel spans. On those
two inputs its pooled relative L2 was 0.663 times P8, with a worst slot
ratio of 0.713. Hiding all future queries and outputs and masking future
KV produced the same 30 streams and manifest on the third manual span.
Stale calibration data and one-bit payload corruption failed validation.

| Upgraded blocks | Six slots, MiB | Pooled relative L2 | Slots over P8 / 72 | Appends over P8 / 1,152 |
|---|---:|---:|---:|---:|
| Refined Compact P8 | 64.500 | 0.344234% | 0 | 0 |
| 0% | 62.268 | 0.287633% | 8 | 298 |
| 25% | 62.549 | 0.227480% | 0 | 47 |
| 50% | 62.830 | 0.223128% | 0 | 41 |
| 75% | 63.111 | 0.222386% | 0 | 39 |
| 100% | 63.393 | 0.220874% | 0 | 46 |

At 50%, all 192 appends pooled across the six slots improved. The worst
individual regression was step 13 in layer 33 on the first visit to the
second manual span, from 0.241156% to 0.409755%. These are attention
outputs before the output projection under frozen queries. Neither
logits nor free generation quality follow from these measurements.

Reassigning the same 384 upgrades per slot isolates the value of the
ranking from that of the fitted scales. Switching from an alternating
map (parity of head, block and side) to the ranked map reduced pooled
error by 12.39%. Upgrading every K block was the strongest fixed control.
Ranking improved on it by 1.85% overall, winning 53 of 72 slot comparisons
and 9 of 12 on the two reserved spans. On average 226.8 upgrades went
to K and 157.2 to V. The gain over ordinary P8 includes the scale search.

The [Metal path](../scripts/dory2_reference/kv_ap8.metal) runs only in
the [replay harness](../scripts/dory2_reference/kv_attention_replay.cr).
Its 1,024 SIMD groups process 96 cold and 32 hot tiles per KV head.
Each of 16 reduction partitions begins with six full cold tiles, so an
empty hot tile cannot leave a partition without a valid softmax peak.
The control uses the existing Compact P8 decoder on exactly this schedule.
The fold and merge use the same FP32 code as the native path, with a
different grouping of the additions. Both tiled modes require seven
additional shared partial planes, 1.354 MiB in total. The table above
counts serialized KV including offsets and hot data. It excludes scratch,
other slots, LUTs, inputs, fitting and transient diagnostics.

Replay checks the directory before dispatch and compares all 18,874,368
cold half values for each three-slot adaptive run bitwise with the CPU
decoder before warmup. A one-bit mismatch failed at the changed channel.
A separate boundary test repeated the C++ query suffix across all 1,024
hot positions. Thirty-six individual FP64 reference checks, including
one-row and 31/32/33-row suffixes, had relative error below 2.6e-7.

Use the capture, encoded directory and source scores from the P4
experiment above. Rebuild the replay executable. Supply a new output
directory for fitting and emission. Repeat each replay command separately
with `--second-visit` for the other three slots.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
s=scripts/dory2_reference
python3 -B "$s/kv_ap8.py" fit "$D/capture" "$D/encoded" "$D/source.json" "$D/ap8" --budgets 0 25 50 75 100
python3 -B "$s/kv_ap8.py" score "$D/capture" "$D/encoded" "$D/source.json" "$D/ap8" \
  --emit "$D/ap8-replay" > "$D/ap8-scores.json"
scripts/run_safe.sh "$D/kv_attention_replay" 240 16000 "$D/ap8-replay/p8" --packed-p8 --batches 256 --reps 3
scripts/run_safe.sh "$D/kv_attention_replay" 240 16000 "$D/ap8-replay/p8" --tiled-p8 --batches 256 --reps 3
scripts/run_safe.sh "$D/kv_attention_replay" 240 16000 "$D/ap8-replay/ap50" --adaptive-p8 --batches 256 --reps 3
```

All 36 final M2 Max repeats passed the clock (at least 1,370 active
MHz), coverage and utilization (each at least 70%) filters. Runs were
serialized, with three fresh GPU idle readings at or below 10% before
each repeat. Entries are the best of three in GPU µs per call @ active
MHz, each over 256 batches of 48 calls. They include the hot append,
inline cold decode and reduction. They exclude fitting, upload,
diagnostic unpack, output projection and the rest of the model. Maximum
relative L2 drift from the corresponding FP64 oracle was below 3.3e-7.

| Input | Visit | Original P8 | Tiled P8 | Adaptive 50% |
|---|---:|---:|---:|---:|
| C++ | 1 | 217.497 @ 1397.64 | 65.438 @ 1396.40 | 74.393 @ 1394.80 |
| C++ | 2 | 217.613 @ 1398.00 | 65.604 @ 1397.54 | 74.293 @ 1398.00 |
| Manual 3 | 1 | 217.549 @ 1398.00 | 65.894 @ 1398.00 | 74.407 @ 1398.00 |
| Manual 3 | 2 | 217.391 @ 1398.00 | 65.422 @ 1398.00 | 74.643 @ 1397.14 |

On C++ visit one the original partitioning took 254.021 µs at 1,397.22
MHz for adaptive P8. Splitting into 64 tiles took 92.085 µs at 1,396.22
MHz. Loading one metadata record per lane brought this to 84.202 µs at
1,389.88 MHz. The final 128-tile split groups 32 aligned positions per
cold SIMD group, broadcasts the rearranged metadata and prefetches the
next code words. Unrolling four iterations instead of two took 93.648 µs
at 1,397.82 MHz. Loading metadata uniformly took 79.205 µs at 1,398 MHz.
Both produced the same output hashes as the selected kernel.

The primary policy saves 4.12% of cold KV and 2.59% including the hot
suffix. Its 2.91–2.93× speedup over the original path comes from the
schedule. On the same schedule it takes 12.9–14.1% longer than Compact
P8. Keep both options experimental. Test the tiled Compact control in
the full graph before changing the inference default. The offline scale
search is expensive and has no online encoder in this experiment.

## Can one learned KV cache replace the other eight?

The offline experiment at `next122` rejects the tested affine maps for
two-loop Q4_K_M. No inference defaults changed. The 12 captures each
contain 4,096 positions and nine visits to physical attention layers
5, 12, 19, 26, 33, 19, 26, 33 and 42. The middle three layers repeat.
The test spans share no 64-token window with the fit or validation spans.
Some spans come from the same source files. This is a short-context
falsifier, with FP16 KV on the original quantized graph as reference.

The [layer comparison](../scripts/dory2_reference/kv_layer_diff.py)
aligns the first 3,072 positions, keeping all queries and the last 1,024
positions intact. It tests each directed donor separately for K, V and
both. Cache cosines and relative changes are prompt means. Attention
errors are the square root of total squared error divided by total
reference energy, before the output projection, with the original causal
mask over the last 16 queries. The FP64 reference agreed with Metal to
within 4e-7 relative L2 on all 108 visits.

| Physical layer | K / V cosine | K / V change relative to II | Attention error I → II | II → I |
|---|---:|---:|---:|---:|
| 19 | .846 / .764 | 55.0% / 68.3% | 22.50% | 24.46% |
| 26 | .869 / .764 | 51.4% / 71.9% | 23.85% | 22.05% |
| 33 | .916 / .832 | 42.4% / 57.7% | 26.65% | 39.14% |

Between distinct physical layers the maximum absolute mean cosine was
0.01165 for K and 0.00599 for V. Different feature bases can hide a
predictable relation. Even within a repeated layer, per-prompt,
per-head PCA needed a mean 90–98 of 128 directions for 90% of centered
difference energy. The top 1% of positions by raw difference energy
accounted for just 3.5–5.7%. Layer 33 was closest and most sensitive.

The [fit](../scripts/dory2_reference/kv_projection.py) uses 18,432
training rows from six prompts. For each target, validation attention
SSE on two other prompts selects a standardized ridge penalty from
0.001, 0.1 and 1. The inputs combine K and V from the last visit, either
per head (256 features) or jointly (2,048). FP16 weights and FP32 biases
cost 8.0625 or 64.0625 MiB in total. All fitted variants lost to independent
P8 in every one of the 32 held-out prompt/target comparisons.

| Held-out cold replacement | Projected MiB at 256 Ki tokens | Attention error, eight targets | Full-graph mean KL in nats | Top-1 agreement |
|---|---:|---:|---:|---:|
| Independent refined P8 | 5,263.50 | 0.270% | 0.000003277 | 64/64 |
| P8, exact position zero on all visits | 5,263.54 | 0.235% | 0.000002595 | 64/64 |
| Head maps from P8 | 617.81 | 35.54% | 0.05636 | 60/64 |
| Dense maps from FP16 | 1,120.06 | 32.78% | 0.03993 | 61/64 |
| Dense maps from P8 | 673.81 | 32.77% | 0.03991 | 61/64 |
| Dense P8 with exact position zero | 673.84 | 19.59% | 0.01240 | 63/64 |
| Dense P8 with exact first 32 | 674.81 | 19.52% | 0.01213 | 64/64 |
| Dense P8 with selected positions | 695.23 | 17.83% | 0.01092 | 64/64 |

The [Metal replay](../scripts/dory2_reference/kv_projection_replay.cr)
prefills 4,080 tokens normally, replaces just the cold rows by blit and
runs the same 16 suffix IDs through the entire model. Unmodified replay
and exact replacement matched all 64 logit rows bitwise. KL compares
the reference to the candidate over the full vocabulary. These runs
measure quality only. They materialize the decoded history and do not
implement online projection, streaming eviction or a 256K allocation.

The budget includes all nine 1,024-row FP16 tails (36 MiB), 261,120
cold positions, maps and any retained exceptions. A single Compact P8
donor adds 573.75 MiB. A Wide donor would add another 63.75 MiB and push
the dense map over budget. Each held-out independent control had one Wide
slot. The selected variant keeps eight exact positions per head per
target on this 3,072-row prefix and budgets one per 384 cold positions
rounded up, charging 512 bytes plus a 32-bit index each. Its offline
selector ranks summed squared probabilities from the original and
predicted keys using only the preceding 128 prefill queries. It needs
the original history during selection. Reusing a past last-layer KV is
causal only after the donor token has completed all its visits.

The position tests are exploratory. Preserving positions 1–32 without
position zero gave 32.64% error. Keeping only its key gave 24.09% and
only its value 32.47%. For independent P8, retaining the first pair on
all nine visits costs 36 KiB and reduced attention error on 101/108
visits. Mean KL fell on three of four test prompts, while mean delta
NLL across 60 known next tokens rose from +0.000124 to +0.000211 nats.
Check a larger, untouched panel before adopting this policy.

The [native codec probe](../scripts/dory2_reference/kv_projection_codec.cr)
also re-encoded all 15 Wide slots in 32-position pages. Only 29 head
records exceeded four exceptions. Just 27 of those 1,440 pages required
Wide. Every page decoded bitwise identically to the slot-wide reference.
Across the 12 captures this saved 1.49% of cold bytes before indexing.
Check page dispatch overhead and longer contexts separately.

To reproduce, build `capture_kv_pairs`, `kv_projection_codec` and
`kv_projection_replay` from `scripts/dory2_reference` with the Metal
link flags below. Set `DORY2_Q4_GGUF` and use fresh output directories.
For each comma-separated `$D/ids/$name.ids` file run the capture command
once on an idle GPU. Run the codec and Python commands once per panel.

```sh
scripts/run_safe.sh "$D/capture_kv_pairs" 200 16000 "$D/ids/$name.ids" "$D/captures/$name" 16 --calibration 128 --all-slots
scripts/run_safe.sh "$D/kv_projection_codec" 240 10500 "$D/captures" "$D/p8"
R=scripts/dory2_reference
python3 -B "$R/kv_layer_diff.py" "$D/diffs.json" "$D"/captures/*
python3 -B "$R/kv_projection.py" "$D" "$D/models" --train english python cpp manual kernel cpp2 --validation manual3 cpp4 --test russian kernel2 manual2 kernel3
python3 -B "$R/kv_projection_patch.py" "$D" "$D/models"
```

For each test prompt replay each arm separately. Use `-` for native,
`$D/p8/$name` for independent P8 and `$D/models/replay/$name/$arm` for
projected or patched variants. The exact control uses the first
12,582,912 bytes of each original slot file in its own directory.
Use the same inputs and weights for every arm and check replay hashes.

```sh
scripts/run_safe.sh "$D/kv_projection_replay" 200 16000 "$D/ids/$name.ids" "$D/captures/$name" "$input" "$D/logits/$name/$arm.f32"
python3 -B "$R/kv_projection_logits.py" "$D" --test russian kernel2 manual2 kernel3 --arms exact p8 dense_fp16 head_p8 dense_p8 first1 first32 patched p8_first1
```

## Attention-guided Gaussian P8 pages on Metal

[Packed decode](../src/ml/models/dory2/metal/p8_pages_session.cr) is opt-in.
Construct a two-pass `ML::Dory2::Metal::PagedP8Session` with spare context,
then call `append_and_freeze_p8_pages!(ids, hot_rows, wide_percent: 10,
query_rows: 8)`. Earlier dense appends are allowed. Freeze once without an
active checkpoint. Subsequent single-token appends and checkpoints keep the
prefix immutable. A conversion failure leaves the completed dense prompt
available. Conversion temporarily needs both representations plus scratch.
The session checks working-set headroom before converting.

Each attention visit stores the original FP16 K and V for position zero
in a 4,096-byte header. An aligned directory has one little-endian UInt32
per 32 complete cold positions. Bit zero selects Wide and the remaining
bits hold the absolute page offset. A zero dummy occupies position zero in
the payload. The partial final page and the live suffix stay in FP16.
One SIMD group reads each mixed span directly for three query heads.
The diagnostic full unpack runs only in tests and outside timing windows.

The [candidate kernel](../src/ml/metal/kernels/dory2/p8_pages_candidates.metal)
reuses the native Gaussian packer and its boundary repairs. Compact stores
four exact exceptions in 144 bytes per head. Wide uses 160 bytes and fills
up to eight exceptions by descending residual magnitude. More than four
required exceptions in any record force the page to Wide. This takes
priority over the budget. The CPU assembles the selected packed pages.

The [Metal ranker](../src/ml/metal/kernels/dory2/p8_pages_rank.metal)
uses the final eight causal prompt queries per visit, including the live
suffix. It evaluates the change in squared attention-output error against
the original FP16 KV over 24 query heads when just one page changes to
Wide. Prefix and suffix softmax states avoid subtracting a dominant page
from the total. Starting from the mandatory Wide pages, take positive
gains in descending order up to the rounded-up percentage of all pages,
breaking ties by page ID. Gains are measured individually. Interactions
between selected pages and generalization to future queries are empirical.

The four reused 4,096-ID prompts from the projection experiment give
36 visit/prompt pairs. Each run uses identical Q4_K_M weights, two passes,
4,080 prefill tokens, 3,072 cold rows and 16 subsequent teacher-forced
appends. Calibration ends before the first evaluated query. The CPU
reference uses the original causal queries to measure local attention
error. KL and next-token NLL use the full Metal graph against its FP16 KV
control. These are exploratory comparisons on previously inspected inputs.

| KV policy | Mean allocated MiB | Pooled attention relative L2 | Mean KL, nats | Mean delta NLL, nats |
| --- | ---: | ---: | ---: | ---: |
| Native refined P8 | 101.438 | 0.2760% | 0.000003277 | +0.000124 |
| Exact zero, mandatory Wide only | 100.741 | 0.2427% | 0.000002594 | +0.000211 |
| Exact zero, evenly spaced Wide | 101.430 | 0.2406% | 0.000002571 | +0.000207 |
| Exact zero, attention-ranked Wide | 101.430 | 0.1785% | 0.000002490 | +0.000173 |

The allocation includes the hot capacity through position 4,207, page
directories, exact headers and one shared table where applicable. There
were seven mandatory Wide pages out of 3,456. The 10% budget rounded to
10 of 96 pages per visit, including mandatory pages. The uniform control
uses the same optional count per visit. Ranked pages lowered local error
on 36/36 pairs versus native P8 and 35/36 versus uniform. The exception
was visit 6 of `manual2`. The top token agreed with FP16 on all 64 steps
in every arm. Ranked mean KL improved over native P8 on all four prompts,
but its mean NLL on 60 known labels was higher. Its worst single-step KL
also exceeded uniform (0.000102 versus 0.000095 nats). Keep the mode
experimental. These results establish neither quality parity on new text
nor a material memory saving over native P8 at this budget.

A targeted replay exposes the limit of using only recent queries. Keep
`russian[:4080]` and append `russian[128:144]` instead of the original
suffix. This deliberately targets zero-based page 4, which ranked left
Compact in every visit and uniform stored Wide in eight. The original
FP16 attention mass on that page, averaged over queries, heads and
visits, rose from 0.243% during calibration to 11.994% on the replay.
The packed digests and plans for both policies were unchanged across
suffixes. Ranked relative L2 was 0.5588% against 0.3977% for uniform
and 0.5913% for native P8. Mean KL was 0.00001260, 0.00000437 and
0.00001204 nats respectively. All three matched the FP16 top token on
16/16 steps. This adversarial case is separate from the four-prompt
means and does not estimate the frequency of such reversals.

On the M2 Max the same release binary ran three separate 128-step greedy
continuations per mode on `russian` from the restored 4,080-token prompt.
No drafting was used. Wait for three new GPU utilization readings at or
below 10% before each run. Take the fastest window with active frequency
of at least 1,370 MHz, at least 70% sample coverage and 70% GPU busy time.
The one-time freeze is separate from decode and may include pipeline setup.

| KV policy | Eligible / 3 | Best tokens/s | Active MHz | GPU busy | Freeze ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP16 | 2 | 70.32 | 1383.85 | 99.98% | 0 |
| Native refined P8 | 2 | 65.63 | 1388.68 | 100.00% | 23 |
| Mandatory Wide only | 3 | 63.21 | 1378.82 | 99.48% | 90 |
| Evenly spaced Wide | 3 | 62.97 | 1387.61 | 100.00% | 150 |
| Attention-ranked Wide | 2 | 61.62 | 1379.77 | 99.91% | 177 |

All modes gave the same 128 greedy predictions on this prompt. Ranked
decode trailed native P8 by 6.1%. The independent CPU ranker and the
Metal implementation selected identical pages and encoded identical bytes
on all nine visits of `russian`. Direct paged logits matched a dense replay
of those decoded pages byte for byte on all 16 evaluated rows. A second
smoke test concatenated 4,096 IDs each from `english` and `russian`, froze
7,168 rows and matched dense replay on the next 20 greedy steps, including
three split-attention planes. This checks the decoder against the same
reconstruction. Remeasure before extrapolating to 256K or other devices.

Use the captures and native and P8 replay files described above. Build
`scripts/dory2_reference/bench_p8_pages.cr` in release mode with the same
Metal link flags and weights. Choose a fresh `$RUN` directory and set
`DORY2_G32_GUARD` to the local Python idle check. Run each mode separately.

```sh
for name in russian kernel2 manual2 kernel3; do
  for mode in fp16 p8 pages0 uniform10 pages10; do
    scripts/run_safe.sh "$RUN/bench_p8_pages" 600 21000 "$mode" "$D/ids/$name.ids" "$RUN/$name-$mode" 3 128
  done
done
python3 -B scripts/dory2_reference/score_p8_pages.py "$D" "$RUN" --test russian kernel2 manual2 kernel3 --modes fp16 p8 pages0 uniform10 pages10
```

The benchmark emits raw monotonic timing windows. Record GPU utilization
and active frequency over the same windows separately. Set repetitions
to zero for quality-only runs and retain 128 steps for equal KV capacity.
For a direct check of the packed attention path, pass the resulting
`$RUN/$name-pages10` directory to `kv_projection_replay` as the replacement
prefix and compare its logits byte for byte with the direct run.

### Sharing the Wide budget between KV and attention error

Pass `reconstruction_percent: 50` to `append_and_freeze_p8_pages!` to
reserve half the optional Wide pages for KV reconstruction. The default
of zero keeps the attention-only policy. At 100 the unweighted policy
skips query capture and attention scoring. A zero Wide budget retains
only mandatory pages and also skips capture. These policies share the
page format, exact position zero, dense tail, checkpoints and decode kernel.

For each visit the [Metal scorer](../src/ml/metal/kernels/dory2/p8_pages_rank.metal)
launches 128 threads per cold page. It compares the two decoded candidates
with the original FP16 KV, excluding position zero. For each of K and V
the gain is the reduction in squared error on the page divided by the
original squared norm over **all** cold pages in that visit. A zero-energy
side contributes zero. The kernel returns four FP32 values per page
(two gains before normalization and two energies). Crystal normalizes
and adds the two terms in Float64. At 3,072 cold rows this adds 1,536 bytes
of temporary Metal output per visit. Both scoring passes run sequentially.

The [selector](../src/ml/models/dory2/metal/p8_pages_rank.cr) rounds the
overall percentage up, subtracts mandatory pages and rounds the reserved
share to the nearest integer with ties up. Choose the largest positive KV
gains globally or, with `stratified: true`, take one winner per occupied
range using `floor(page_id * reserved / page_count)`. Fill the remaining
places by positive attention gain, skipping duplicates. Unused places
can take additional positive KV gains. Equal scores favor lower page IDs.
These quotas avoid comparing the numerical scales of the two objectives.

In the [benchmark](../scripts/dory2_reference/bench_p8_pages.cr),
`hybrid10x50` selects globally, `spread10x50` uses ranges and
`hybrid10x100` ranks by reconstruction alone. Each has a 10% Wide
budget. Append extra ID files after the repetition and step counts to
test alternative continuations from the same frozen checkpoint. Each
file must have the same first 4,080 IDs and a distinct final 16. For the
shift tests, use `russian[:4080] + russian[32*p:32*p+16]` with zero-based
page IDs 4, 11, 43 and 79. Generate separate ordinary FP16 KV captures
for those sequences as above. The scorer checks the complete prefix KV
and the FP16 logit hash of each new row before comparing policies.

```sh
R=scripts/dory2_reference
set -- fp16 p8 pages0 uniform10 pages10 hybrid10x100 hybrid10x50 spread10x50
for mode in "$@"; do
  scripts/run_safe.sh "$RUN/bench_p8_pages" 600 21000 "$mode" "$D/ids/russian.ids" "$RUN/russian-$mode" 3 128 \
    "$D/ids/shift4.ids" "$D/ids/shift11.ids" "$D/ids/shift43.ids" "$D/ids/shift79.ids"
done
for name in kernel2 manual2 kernel3; do
  for mode in "$@"; do
    scripts/run_safe.sh "$RUN/bench_p8_pages" 600 21000 "$mode" "$D/ids/$name.ids" "$RUN/$name-$mode" 0 128
  done
done
python3 -B "$R/score_p8_pages.py" "$D" "$RUN" --test russian kernel2 manual2 kernel3 --modes "$@"
python3 -B "$R/score_p8_pages.py" "$D" "$RUN" --shared-prefix russian --test shift4 --modes "$@"
python3 -B "$R/score_p8_pages.py" "$D" "$RUN" --shared-prefix russian --test shift11 shift43 shift79 --modes "$@"
```

On the same four ordinary prompts, all 10% policies spent exactly
106,357,120 bytes including hot capacity (10 Wide pages per visit).
KV error is the mean of K and V normalized squared errors added within
each visit, multiplied by one million. Attention uses the pooled relative
L2 of 36 visits. KL uses 64 rows and delta NLL uses 60 known labels.
All policies agreed with the FP16 KV top token on 64/64 rows.

| Policy | KV error × 10⁶ | Attention relative L2 | KL, µnats | Delta NLL, µnats |
| --- | ---: | ---: | ---: | ---: |
| Uniform | 72.911 | 0.2406% | 2.571 | +206.6 |
| Attention | 72.985 | 0.1785% | 2.490 | +173.5 |
| Reconstruction | 72.391 | 0.2166% | 2.592 | +165.1 |
| Global half | 72.648 | 0.1847% | 2.656 | +137.9 |
| Stratified half | 72.718 | 0.1852% | 2.632 | +160.6 |

Compared with attention alone, both splits reduced KV error in all
36 visits. Global improved local attention in only four visits and
stratified in three. Mean KL fell on `manual2` and `kernel3` and rose
on `russian` and `kernel2` for both splits. Keep hybrid selection opt-in.
The four prompts were previously inspected. Unchanged controls for the
three non-Russian prompts reuse the earlier matched runs. The Russian
controls reproduced the earlier logits byte for byte.

The page 4 replay above is a known failure case. Three further targets
(11, 43 and 79) were fixed before seeing the new plans. All four
continuations use the same Russian prefix, so these are correlated stress
tests. The first four columns count visits in which the target page was
Wide out of nine. The last two columns pool only the three new suffixes.
KL is averaged over 48 full-vocabulary rows against FP16 KV.

| Policy | Page 4 | Page 11 | Page 43 | Page 79 | Attention relative L2 | KL, µnats |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mandatory only | 0 | 0 | 0 | 0 | 0.5798% | 15.866 |
| Uniform | 8 | 0 | 8 | 0 | 0.4888% | 16.124 |
| Attention | 0 | 0 | 0 | 0 | 0.5682% | 13.912 |
| Reconstruction | 0 | 5 | 0 | 0 | 0.5625% | 15.659 |
| Global half | 0 | 5 | 0 | 0 | 0.5645% | 13.782 |
| Stratified half | 0 | 4 | 1 | 0 | 0.5554% | 14.111 |

The global split reduced mean KL on pages 11 and 79. On page 43 it
increased KL from 12.475 to 13.539 µnats. The stratified split reduced
local L2 on page 43 from 0.6622% to 0.6414%, yet KL rose to 14.224 µnats.
Both missed page 4 in all nine visits. On that replay KL rose from 12.604
to 13.179 and 13.113 µnats respectively. Uniform achieved 4.367 µnats.
All modes matched the top token on all 64 shift rows. Better reconstruction
or local attention error alone is insufficient to predict full-graph KL.

For the Russian prefix, a separate Float64 calculation reproduced the
27 page plans across the three new policies and nine visits. CPU packing
and decoding matched both Metal digests for every plan, including a
bitwise check of position zero. Feeding the materialized KV to the dense
graph reproduced all 48 full logit rows byte for byte. All eight modes
also produced the same 128 greedy tokens as FP16 KV on this prefix.

On M2 Max, each process ran separately with Q4_K_M weights, two loops,
4,080 prefix tokens and 128 greedy decode steps without drafting. Check
for three consecutive GPU readings at or below 10% before launching,
before prefill and before each repetition. Keep the fastest decode with
an active clock of at least 1,370 MHz, at least 70% sample coverage and
at least 70% active time. The last two columns are single wall-clock
observations from the winning process. Freeze includes selection. Both
are outside decode and can include pipeline compilation.

| Mode | Eligible / runs | Tokens/s | Active MHz | GPU busy | Selection ms | Freeze ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP16 KV | 2/6 | 70.55 | 1386.2 | 100.0% | — | — |
| Refined P8 | 2/9 | 57.95 | 1393.5 | 91.6% | — | 18.5 |
| Mandatory only | 3/3 | 57.80 | 1381.8 | 99.8% | <0.1 | 69.2 |
| Uniform | 3/3 | 62.69 | 1378.1 | 99.6% | 85.3 | 197.5 |
| Attention | 3/6 | 62.25 | 1390.9 | 99.1% | 36.4 | 92.8 |
| Reconstruction | 3/3 | 62.12 | 1393.0 | 100.0% | 3.8 | 58.9 |
| Global half | 2/9 | 63.10 | 1398.0 | 100.0% | 94.9 | 167.2 |
| Stratified half | 5/6 | 57.12 | 1388.1 | 93.0% | 41.7 | 101.2 |

All paged modes use the same decode kernel. Unequal eligible counts,
clock differences and variation between processes limit this comparison.
The peaks do not establish a repeatable speedup. These results cover one
decode prefix near 4K and do not predict long-context performance.

### Weighting K reconstruction by the captured queries

With `query_weighted: true` and a positive `reconstruction_percent`,
the paged session ranks key errors by their effect on pre-softmax scores.
For each visit the selector reads the last eight prefill queries by
default. On a 4,080-token prefix these are positions 4,072 through 4,079.
Every query sees the entire 3,072-token cold prefix. Position zero stays
exact and contributes to neither sum.

For a candidate page, compute the following reduction in projected error.
Each query head uses KV head `h // 3`. The numerator sums over the rows
of the page, query positions and all 24 query heads. The denominator
uses the same queries over **all** nonzero cold positions in this visit.

```text
  sum_page [ (Q · (K - K_base))² - (Q · (K - K_wide))² ]
  -------------------------------------------------------
                 sum_cold (Q · K)²
```

The common attention scale cancels. Projecting the difference before
squaring preserves interactions between coordinates. Errors orthogonal
to a query do not change its score. The V term remains the normalized
reduction in reconstruction error and enters once per KV element. This
score omits softmax probabilities. The remaining budget still uses the
causal attention-output gain. A 100% reconstruction share keeps query
capture and skips that attention pass. A zero Wide budget skips both.

The [Metal kernel](../src/ml/metal/kernels/dory2/p8_pages_rank.metal)
uses eight SIMD groups per page, one per KV head. The 32 lanes reduce
128 components and reuse each key across the three associated heads.
Each page returns four FP32 totals, or 1,536 bytes for 96 pages. The
page layout, position-zero header and decode kernel are unchanged.

For a paired comparison use `query10x20`, `query10x50` and `query10x100`
alongside `hybrid10x20`, `hybrid10x50`, `hybrid10x100` and `pages10`
in the benchmark above. Compare each share with its unweighted control
at the same 10% Wide budget. The scorer separately measures normalized
projected K error using the **next** 16 queries from the FP16 KV capture.
Those evaluation queries never enter the selector.

Keep the Q4_K_M weights and two loops fixed. FP16 refers to the KV
cache throughout this comparison. Also replay `cpp4` and `manual3` as
ordinary prompts. Use the same suffix construction as above for pages 26, 62
and 87. These three targets were fixed before inspecting the new plans.
Run the seven policies and FP16 KV with all seven alternate suffixes on
the Russian checkpoint. Pass the same policies to the scorer for each
panel, including FP16 KV for shared-prefix tests. The four original
prompts and two additional prompts have distinct prefixes. All seven
shift tests share one prefix and are correlated.

On the Russian prefix the independent Float64 calculation reproduced
all 27 Metal plans across the three query-weighted policies and nine
visits. Independent CPU packing and decoding matched all 27 pairs of
digests and preserved row zero bitwise. Dense replay of the decoded
KV reproduced the 48 full-vocabulary logit rows byte for byte. All
seven policies returned the same 128 greedy tokens as FP16 KV on this
one ordinary continuation.

All 42 ordinary prompt-policy pairs kept mandatory pages and selected
ten Wide pages per visit. Each used 106,357,120 bytes including the hot
tail and spare capacity for 128 steps. The controls for the non-Russian
prompts reuse matching runs where available. The previous four-prompt
attention and half-hybrid results reproduced to the precision above.

On the six ordinary prompts, all policies matched FP16 KV top-1 on
96/96 rows. Projected K averages the per-visit ratio of squared score
error to FP16 score energy over 54 visits, scaled by one million.
Attention L2 pools squared errors and energies. The last two columns
split mean KL in micro-nats by prompt set.

| Policy | Projected K | Attention L2 | KL, all six | KL, original four | KL, additional two |
| --- | ---: | ---: | ---: | ---: | ---: |
| Attention | 17.132 | 0.2471% | 3.335 | 2.490 | 5.025 |
| Hybrid 20% | 17.051 | 0.2495% | 3.311 | 2.576 | 4.781 |
| Query 20% | 17.019 | 0.2496% | 3.277 | 2.663 | 4.504 |
| Hybrid 50% | 16.944 | 0.2608% | 3.484 | 2.656 | 5.142 |
| Query 50% | 16.876 | 0.2588% | 3.524 | 2.802 | 4.969 |
| Hybrid 100% | 16.805 | 0.3077% | 5.255 | 2.592 | 10.581 |
| Query 100% | 16.694 | 0.3048% | 5.133 | 2.509 | 10.379 |

Projected K error fell on average at each matched share. At 20%,
weighting improved mean KL on only two of the six prompts. The gain
on `cpp4` alone exceeded the net improvement across the panel. At
100% the lowest projected error coincided with poor attention and KL
on the two additional texts. Keep query weighting opt-in.

For the shared-prefix tests, the first KL column covers pages 4, 11,
43 and 79 (64 rows). All remaining columns cover pages 26, 62 and 87
(48 rows, 45 known next tokens). KL and delta NLL are in micro-nats
relative to FP16 KV.

| Policy | Known KL | New KL | New projected K | New attention L2 | New delta NLL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Attention | 13.585 | 24.238 | 17.096 | 0.5572% | +1812 |
| Hybrid 20% | 13.157 | 24.338 | 17.073 | 0.5595% | +1266 |
| Query 20% | 12.939 | 25.305 | 17.047 | 0.5618% | +1568 |
| Hybrid 50% | 13.632 | 23.034 | 17.028 | 0.5592% | +1425 |
| Query 50% | 12.879 | 21.752 | 16.970 | 0.5472% | +2053 |
| Hybrid 100% | 14.964 | 24.668 | 17.005 | 0.5478% | +1104 |
| Query 100% | 13.967 | 23.102 | 16.902 | 0.5542% | +1465 |

At 50%, weighting improved mean KL on five of seven suffixes versus
the unweighted hybrid. On page 26 it raised KL from 9.332 to 14.001.
On the three new suffixes together it lowered KL by 5.6% but increased
delta NLL. All seven policies matched the FP16 top token on 64/64 known
and 47/48 new rows. The shared mismatch is row 9 (zero-based) on page
87. The two highest FP16 logits were just 0.002116 apart.

On that row, dense replay of `query10x50` reproduced the live logits
bitwise. The FP16 winner trailed the runner-up by 0.038523 after
compression. Four diagnostic replays exceeded the budget, changing
the cold cache at all nine visits while keeping the suffix IDs fixed.
Replacing only K with FP16 left a gap of 0.003013 in the wrong direction.
Replacing only V left 0.033248 and restoring both on page 87 alone left
0.028325. Even using Wide everywhere left 0.002517. A larger Wide quota
alone therefore gives no guarantee of recovering the FP16 choice.

Two offline checks help explain the failure on page 4. Starting from
`pages10`, upgrade this one extra page at all nine visits and hold the
FP16 suffix queries fixed. Upgrading just K reduces attention relative
L2 from 0.5588% to 0.4167%. Upgrading V alone gives 0.5328% and upgrading
both gives 0.3814%. This experiment exceeds the budget and isolates the
effect of the page. It does not measure a deployable policy.

At the original budget, ranking by projected K plus V alone selected
page 4 in zero visits with either eight or 128 preceding queries. For
a separate K-only diagnostic, rank by the reduction in squared score
error with each term multiplied by the squared causal FP16 softmax
probability at that position. With eight preceding queries this selected
page 4 once. With the 16 future queries the count rose to eight, versus
one with those same future queries and no probability weighting.
The future-query calculation is an offline diagnostic only.

To separate the effect of query timing from the number of queries, repeat
the K-only diagnostic with eight queries on each side of the checkpoint.
Use positions 4,072–4,079 for early selection or 4,080–4,087 for delayed
selection. Compute causal probabilities from FP16 KV through each query.
Keep the mandatory pages and choose ten pages in total per visit. Replace
both K and V on each chosen page. Evaluate only positions 4,088–4,095
using the same FP16 reference queries for every plan.

| Selection | Replayed page chosen, 7 suffixes × 9 visits | Pooled attention relative L2 |
| --- | ---: | ---: |
| Early projected K | 6/63 | 0.5965% |
| Delayed projected K | 8/63 | 0.5770% |
| Early projected K weighted by squared probability | 2/63 | 0.5951% |
| Delayed projected K weighted by squared probability | 49/63 | 0.4320% |
| Same delayed weighted plan from a different suffix | 15/63 | 0.5602% |

The mismatched control rotates plans by one suffix in the order 4, 11,
43, 79, 26, 62, 87 and wraps to 4. With squared probability weighting,
delaying selection reduced error on all seven replay suffixes. On the
ordinary Russian continuation the change was much smaller, from 0.1246%
to 0.1233%. These fixed-query comparisons use both candidate encodings
offline. A frozen Compact page has already discarded the extra precision
needed to upgrade it. The diagnostic establishes neither the cost of
retaining that precision nor the effect of delayed selection on logits.

For the separate M2 Max decode check, run each of the seven policies
and FP16 KV in its own process, twice, with three 128-step greedy
repetitions per process. Repeat the matched 50% pair once more with
six seconds of extra rest before each idle check. Require three fresh
GPU readings at or below 10% before each run and measure active clock
only inside the timed decode window. All repeated runs matched their
first runs on page plans, logits and greedy tokens. Of 54 windows, 46
had valid clock telemetry and all were below 1,370 MHz (maximum 1,330
MHz). Five had sample gaps and three had invalid readings. No window
met the timing criteria, so this experiment reports no speed ranking.

One additional process per mode in a separate GPU window reproduced all
eight sets of plans, logits and greedy tokens. Of the 24 new decode
windows, 23 had usable clock data (maximum 1,196.3 MHz) and one had a
sample gap. In total, **0 of 78** met the 1,370 MHz floor. These timings
cover the existing selectors only and exclude prefill and conversion.

### Delayed Wide selection on the full Metal graph

To isolate which queries inform the plan, switch the cold cache at the
**same position** for early and delayed selection. Prefill 4,080 tokens,
then replay eight individual known tokens with the original FP16 KV.
Before appending token 4,088, replace only rows 0–3,071 at all nine
visits. Preserve the hot KV and recurrent state. The last eight steps
run the entire graph with fixed token IDs and newly computed queries.
This lets changes in attention propagate to later layers and steps.

Use the [offline planner](../scripts/dory2_reference/score_p8_pages.py)
with the decoded `pages0` baseline and the same cold rows packed by
`PagedP8Codec.pack` with all 96 pages Wide, then decoded. Verify both
candidates against the exact first row. For each slot, `kv` is its
native FP16 capture and `cal` and `q` are its prefill and suffix queries.
Pass only keys through the end of each calibration interval.

```python
from score_p8_pages import calibration_page_plans

args = (base[:, 0], wide[:, 0], mandatory_pages, 10)
early_raw, early_mass = calibration_page_plans(cal[-8:], kv[:4080, 0], *args)
late_raw, late_mass = calibration_page_plans(q[:8], kv[:4088, 0], *args)
trial = base.copy().reshape(96, 32, 2, 8, 128)
trial[late_mass] = wide.reshape(trial.shape)[late_mass]
trial.tofile(plan_dir / f"slot{slot}.kv")
```

The raw ranking uses the reduction in squared projected K error.
The weighted ranking multiplies each term by the squared FP16 attention
probability for **that query head and key position**. Normalize over all
visible keys, including position zero and the hot tail. Each plan keeps
the mandatory pages and fills up to ten pages with positive gains.
All tested plans used exactly ten. The selected pages replace both K
and V. The rotated control borrows another suffix's delayed weighted plan.

Save one folder per plan. With the capture and replay setup above,
use a fresh logit directory and pass the same delay to both tools.

```sh
mkdir -p "$D/logits/$name"
scripts/run_safe.sh "$D/kv_projection_replay" 500 21000 --delay=8 \
  "$D/ids/$name.ids" "$D/captures/$name" - "$D/logits/$name/native.f32" \
  "$early" "$D/logits/$name/early_mass.f32" "$late" "$D/logits/$name/late_mass.f32"
python3 -B "$R/kv_projection_logits.py" "$D" --test "$name" --delay 8 --arms early_mass late_mass
```

The default delay is zero. Both tools check the native calibration
logits bitwise. The scorer excludes those rows and aligns each remaining
row with the next known ID. A delay of 15 leaves one KL row and no
known labels, so mean delta NLL is null. Delays outside 0–15 are invalid.

The seven replay suffixes share one 4,080-token prefix and each repeats
16 tokens from a different cold page. They are correlated stress cases.
The table uses micro-nats for mean KL from FP16 KV, worst single-row KL
and mean candidate minus FP16 NLL. There are 56 post-switch rows and 49
known labels. Each policy matched the FP16 top token on 55 of 56 rows.

| Selection | Mean KL | Worst KL | Delta NLL |
| --- | ---: | ---: | ---: |
| Early raw | 22.531 | 253.326 | −546 |
| Delayed raw | 23.270 | 255.378 | −550 |
| Early weighted | 22.374 | 250.205 | −219 |
| Delayed weighted | 11.040 | 88.380 | +152 |
| Rotated delayed weighted | 16.010 | 110.547 | +349 |

Delayed weighting reduced mean KL on all seven suffixes compared with
early weighting, a 50.7% pooled reduction. It beat the rotated plan on
six of seven, losing on page 4 (5.234 versus 4.629). Delta NLL increased
by 371 micro-nats relative to early weighting. On page 87, suffix row 9,
the FP16 winner still lost by 0.014975 logits, down from 0.040496 with
early weighting. Lower KL alone does not guarantee the same greedy token.

On the six ordinary prompts all four policies matched FP16 top-1 on
48/48 rows. The same units apply below, with 42 known labels.

| Selection | Mean KL | Worst KL | Delta NLL |
| --- | ---: | ---: | ---: |
| Early raw | 3.455 | 96.142 | +259 |
| Delayed raw | 3.678 | 106.486 | +106 |
| Early weighted | 3.227 | 100.978 | +145 |
| Delayed weighted | 2.990 | 84.014 | +316 |

At the delayed checkpoint, probability weighting reduced KL versus raw
projection on all six texts. Moving the weighted selection later helped
only three of six. The 7.4% pooled reduction depended on `manual2`.
Excluding it reversed the comparison, from 1.037 to 1.099 micro-nats.
Mean NLL increased on every text when delaying weighted selection.

Keep the live selector unchanged. These are teacher-forced quality
checks on 4,096 tokens with Q4_K_M weights and two loops. Across the
59 replacement runs, all 472 calibration rows matched the FP16 logits
bitwise. The replay uses decoded FP16 buffers and offline page rankings.
It does not measure packed decoding speed, memory savings or free
generation with this policy.

### Immediate projected-key selection on Metal

Use `key_ranking: :raw` or `key_ranking: :squared_probability` with
[`append_and_freeze_p8_pages!`](../src/ml/models/dory2/metal/p8_pages_session.cr).
Both opt-in policies choose the pages **before the first suffix token**.
They use the last eight prefill queries by default. Leave `key_ranking`
unset for the existing attention-output selector or hybrid policies.
The K-only modes cannot be combined with uniform or hybrid selection.

For each query head, project the two cold K errors onto Q. The raw
gain is `(Q · (K − Kbase))² − (Q · (K − Kwide))²`. The weighted gain is
that difference times `p²`, where `p = softmax(Q Kᵀ / √128)` uses the
original FP16 keys. The [Metal kernels](../src/ml/metal/kernels/dory2/p8_pages_rank.metal)
normalize each of the three Q heads independently over all visible
keys, including the exact sink and the causal hot tail. Row zero adds
no gain. The score omits V, although selecting a page upgrades both
K and V. It also omits interactions between changes to different keys.
The page budget, mandatory pages, positive-gain rule and tie order
are shared with the existing selector.

In [`bench_p8_pages`](../scripts/dory2_reference/bench_p8_pages.cr) use
`projected10` and `mass10` for the raw and weighted policies. With the
capture layout above, run each mode in a separate process. For the
shared-prefix cases, append the alternate ID paths after `3 128` in
the same Russian run. Each alternate replaces rows 4,080–4,095 with
the first 16 tokens of cold page `p`, starting at row `32 * p`.

```sh
set -- uniform10 pages10 query10x50 projected10 mass10
python3 -B "$R/score_p8_pages.py" "$D" "$RUN" --test russian kernel2 manual2 kernel3 cpp4 manual3 --modes pages0 "$@"
python3 -B "$R/score_p8_pages.py" "$D" "$RUN" --shared-prefix russian --test shift4 shift11 shift43 shift79 shift26 shift62 shift87 --modes fp16 "$@"
python3 -B "$R/score_p8_pages.py" "$D" "$RUN" --shared-prefix russian --test shift17 shift95 --modes fp16 "$@"
```

At 3,072 cold rows, a prefix of 4,080 and eight queries, the raw score
needs 73,728 bytes of Metal scratch for 96 × 24 × 8 FP32 gains. Squared
weighting adds 1,536 bytes for the peaks and denominators, giving
75,264 bytes versus 52,002,816 for the attention-output scorer.
This counts only scoring scratch. Both new policies use query batches
to bound it at 64 MiB. The candidates, captured queries and stored KV
are separate allocations.

On six ordinary 4,096-token texts with Q4_K_M weights and two loops,
each policy below used ten Wide pages per slot (90 in total). Stored
KV occupied 106,357,120 bytes versus 155,123,712 for FP16 at the same
4,208-row capacity. The last 16 rows per text gave 96 logits and 90
next-token labels. All five matched all 96 FP16 top choices. The
errors below are in micro-nats relative to FP16 KV. Both K selectors
ran on all six texts. Other than the new Russian runs and uniform
runs for `cpp4` and `manual3`, the controls reuse earlier captures
with matching inputs, capacity, prefill logits and first token.

| Policy | Mean KL | Worst KL | Mean delta NLL |
| --- | ---: | ---: | ---: |
| Uniform | 4.995 | 251.471 | +235 |
| Attention | 3.335 | 107.101 | +186 |
| Query 50% | 3.524 | 103.404 | +121 |
| Raw K | 5.140 | 249.845 | +546 |
| Weighted K | 3.337 | 104.829 | +75 |

Weighting reduced KL against raw K on five of six texts. Excluding
`cpp4` reduced the mean improvement from 1.803 to 0.279 micro-nats
and reversed the NLL comparison. Against the attention selector the
KL wins split three to three. All 108 raw and weighted slot plans
and decoded KV buffers matched the FP64 offline planner. On the
unshifted Russian text, replay from those decoded buffers reproduced
all 32 logit rows from the two packed runs bit for bit.

The following stress cases use one Russian prefix and are correlated.
The first seven suffixes were used in earlier experiments. Pages 17
and 95 were chosen before the new runs and are reported separately.
All columns are in micro-nats against FP16 KV. Each group shows mean
KL, worst single-row KL and mean candidate minus reference NLL. The
first group covers 112 rows and 105 labels, the second 32 and 30.

| Policy | Known KL | Worst | Delta NLL | New KL | Worst | Delta NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform | 15.968 | 232.090 | +585 | 37.108 | 613.289 | −1941 |
| Attention | 18.151 | 266.683 | +815 | 35.985 | 646.953 | −1302 |
| Query 50% | 16.682 | 266.968 | +898 | 35.338 | 521.350 | −1728 |
| Raw K | 18.363 | 267.203 | +573 | 18.807 | 149.131 | −3704 |
| Weighted K | 18.175 | 284.790 | +747 | 37.910 | 633.606 | −1148 |

Weighting reduced mean KL on four of seven known shifts, with higher
worst KL and mean NLL. On page 17 it lowered KL from 22.075 to 19.198.
On page 95 it raised KL from 15.538 to 56.622. Every policy agreed with
the FP16 winner on 111/112 known and 32/32 new rows. The common mismatch
was again row 9 of page 87. All five policies also reproduced all 128
FP16 greedy tokens on one unshifted Russian continuation.

An after-the-fact test on page 95 exchanged two Wide allocations.
Raw K covered page 95 in slots 7 and 8, while weighted K covered pages
67 and 62 there. These were the lowest-ranked optional weighted pages
absent from the raw plans in those slots. Swapping them for page 95
reduced weighted KL from 56.622 to 15.124. The reverse exchange raised
raw KL from 15.538 to 52.661. Dense replay reproduced both original
packed results before the swaps. This isolates the effect of the joint
exchange at fixed cost. It cannot isolate page 95 from the two donors
or identify the right pages before seeing the suffix.

Keep both modes experimental. Weighting by recent attention can miss
a page revisited after the freeze, even when the greedy tokens agree.

On M2 Max each process and timed decode started after three idle
samples at or below 10% GPU utilization. Of 24 greedy 128-step windows,
six failed telemetry validation and only one met the 1,370 MHz floor
with at least 70% coverage and utilization. Weighted K reached 42.95
tokens/s at 1,372.3 MHz (79.2% busy, 96.9% coverage). No matched
speed comparison passed. This timing excludes selection and packing.

### Queued decode with paged P8 KV

[`QueuedPagedP8Session`](../src/ml/models/dory2/metal/queued_p8_pages.cr)
shares the single-successor queue with `QueuedSession`. Both passes still
run for each token. The next command reads the previous strict argmax on
the GPU. Checkpoints bind the active GDP, history and logits buffers at
each save and restore, then restore the strict head from the saved logits.
This covers odd as well as even numbers of bank swaps. The immutable
prefix is shared across replays. Block verification is disabled.

Use `--queued --paged-p8` on Q4_K_M for the experimental `pages10`
policy. The CLI freezes whole 32-row pages after FP16 prefill, preserves
position zero exactly and keeps at least 1,008 recent rows in FP16.
The last eight prompt queries rank upgrades to Wide. The ordinary
10% budget and mandatory-page rules still apply. Fewer than 1,040 prompt
tokens or no room for a successor leave the entire cache in FP16.
Check `kv_cold_rows`, `kv_wide_pages`, `kv_bytes` and `freeze_ms` on stderr.

Pass `prepare_sparse: false` with fresh weights to skip building the
optional FFN down cache. An already prepared cache belongs to the
weights and remains available to every session using them. The CLI
equivalent is `--no-sparse-down`. The page plan is independent of this
choice. Generation stops at EOS and includes the prediction from prefill.
The benchmark uses `greedy_steps` to time exactly N successor commands,
excluding the prefill prediction and continuing through EOS.

Build [bench_p8_pages](../scripts/dory2_reference/bench_p8_pages.cr)
in release mode as above. Run each arm in a fresh process with the same
GGUF, IDs and idle guard. The four decoder choices independently toggle
queueing and weight preparation. The default remains `scalar`. Set
`RUN` to the directory containing the binary and `IDS` to a comma-separated
file. Each output directory must be new.

```sh
for decoder in scalar sparse queued-dense queued; do
  scripts/run_safe.sh "$RUN/bench_p8_pages" 600 21000 --decode="$decoder" --length=4096 --warmup pages10 "$IDS" "$RUN/$decoder" 3 128
done
scripts/run_safe.sh "$RUN/bench_p8_pages" 600 21000 --decode=queued --length=4096 --warmup fp16 "$IDS" "$RUN/fp16" 3 128
python3 -B scripts/dory2_reference/compare_p8_decoders.py "$IDS" "$RUN/fp16" "$RUN/queued" "$RUN/scalar" "$RUN/sparse" "$RUN/queued-dense"
```

`--length` includes 16 held-out IDs. The 128-step runs reserve 112
additional KV positions. Warmup replays up to 32 steps from a checkpoint.
The benchmark checks the packed decoder against the CPU implementation,
then records suffix logits, final logit digests and Metal buffer counters
outside timing. The [comparison script](../scripts/dory2_reference/compare_p8_decoders.py)
requires matched FP16 and paged decoders, checks the input and suffix
digests and compares additional same-policy runs exactly.

On M2 Max, two loops, Q4_K_M and 21 sparse FFN down matrices, the
following paired queued runs reproduced all 128 FP16 successors and
all 16 held-out top-1 predictions per prompt. KL is the mean over the
held-out distributions relative to FP16 KV with the same weights.

| Evaluation IDs | Prefix | FP16 / paged KV MiB | FP16 / paged live MiB | FP16 / paged peak MiB | KL in micronats |
|---|---:|---:|---:|---:|---:|
| Russian 4,096 | 4,080 | 147.94 / 101.43 | 3,884.11 / 3,837.60 | 3,886.70 / 4,067.37 | 0.331 |
| C++ 16,384 | 16,368 | 579.94 / 347.12 | 4,316.11 / 4,083.28 | 4,318.70 / 4,870.77 | 5.699 |

The live and peak figures count tracked Metal buffer bytes, including
weights and checkpoint storage. Physical residency can differ. Peak
includes the original FP16 allocation until every page has been packed
successfully and excludes diagnostic unpacking. On the 4K case all four
paged decoders matched on plans, packed and decoded digests, suffix
logits, 128 successors and final FP32 logits. The queue added 30.39 MiB.
Skipping sparse preparation reduced queued live bytes by 700.05 MiB to
3,137.55 MiB. The 16K pair tests KV precision with the queue enabled.
These two prompts do not establish general quality equivalence.

All 21 timed replays on battery fell below 1,370 MHz (739–822 MHz).
No speed comparison qualified. A separate 16-step counter capture
at 4K attributed 20.4% of the sampled paged passes and 8.5% of the
sampled FP16 passes to attention including KV append and reduction.
Each arm covered 144 attention visits. Added encoder boundaries increased
command GPU time by factors of 1.62 and 1.89 respectively. Those shares
are diagnostic only. Recheck both throughput and attribution under load
on external power before choosing a faster default.

### Working set during paged P8 conversion

After the last prefill command completes, the paged session shrinks its
scratch arena from up to 2,048 rows to eight. Logits, the
captured calibration queries, recurrent state and original FP16 KV stay
live. A failed conversion can still continue in dense mode and grow the
arena again. The regression test forces a failure in slot nine, checks
the prompt logits and appends another 17 rows against a dense control.

The two decoded candidate buffers now start after native packing and
end after page scoring. Assembly reads only the packed candidates and
the exact first row. The working-set check takes the largest concurrent
allocation across packing, dispatch, scoring and assembly, including
earlier slots, hot tails and the shared table. The session publishes all
nine prefixes together.

With the same queued `pages10` settings and prompts as above, fresh M2 Max
processes gave these Metal buffer counters against revision `78540346`.
Peak covers prefill through freeze, before diagnostic unpacking. Live
is measured after the warmup replay. Neither measures physical residency.

| Evaluation IDs | KV MiB, both | Old / new peak MiB | Old / new live MiB |
|---|---:|---:|---:|
| Russian 4,096 | 101.43 | 4,067.37 / 3,887.55 | 3,837.60 / 3,459.20 |
| C++ 16,384 | 347.12 | 4,870.77 / 4,492.37 | 4,083.28 / 3,704.88 |

Both prompts reproduced the original page plans and every packed and
decoded slot digest, prefill and suffix logits, 128 greedy successors
and final logits. Against the saved FP16 KV controls, each retained all
128 successors and all 16 held-out top-1 predictions, with the same
nonzero KL reported above. This comparison uses the same Q4_K_M weights.

### Replaying Compact and Wide attention

The split kernel handles the exact FP16 row separately and selects a
decoder once per page segment. Both decoders load the next row's K and V
codes while consuming the current pair. The lookahead stops at the
earlier of the page and split ends. Wide reads its eight FP16 corrections
with one aligned 16-byte load. Hot-only groups skip the level table and
its barrier. FP32 reconstruction, the order of attention updates and the
fold are unchanged.

Build [profile_p8_pages](../scripts/dory2_reference/profile_p8_pages.cr)
in release mode with the same Metal flags. Set `DORY2_Q4_GGUF` and
`DORY2_G32_GUARD` as for the full decoder benchmark. Use a new output
directory for each build and capture GPU clocks in parallel.

```sh
link="$PWD/build/bridge.o -framework Metal -framework Foundation -lc++ -fuse-ld=/usr/bin/ld"
scripts/run_safe.sh "$(command -v crystal)" 600 11000 build \
  scripts/dory2_reference/profile_p8_pages.cr --release --link-flags "$link" -o "$RUN/profile_p8_pages"
scripts/run_safe.sh "$RUN/profile_p8_pages" 600 21000 4096 10 6 "$IDS" "$RUN/replay4"
```

Arguments are evaluation length including 16 held-out IDs, Wide budget
in percent, repetitions, IDs and output directory. The probe captures
the first decode after a real two-pass prefill and replays all nine
visits at the same position. Each replay overwrites the same KV row.
The reported microseconds are GPU command time per nine visits, including
append, split, fold and merge. Each command batches eight replays.
Before each timed window the probe fills the outputs with NaNs and after
the window it checks all nine FP32 digests against the captured outputs.
Compare input digests, first token, page plans and output digests between
builds in `replay.json`. Use `gpu_clock.summarize` on the raw start and
end times divided by 1e6, with `include_utilization=True`. Discard invalid
windows, coverage or GPU utilization below 70%, and active clocks below
1,370 MHz. Use the smallest eligible time per build. Report queued token
throughput separately with `bench_p8_pages`.

The M2 Max runs used three fresh GPU load readings at or below 10%
before each process, prefill and measured window. The mixed 4K plan had
90 Wide pages out of 864 across all nine visits. The 16K plan had 432
out of 4,320. Both builds reproduced all nine FP32 output digests on
both inputs.

The Wide budget is a ceiling on optional upgrades. At 100% the 4K
selector chose 623 of 864 pages because only positive gains qualified.
This mix exposed a regression hidden by the 10% plan. With lookahead
only on Compact, two conditional eight-byte Wide loads took 3,469.216 µs
at 1,390.5 MHz. Restoring one unconditional 16-byte load brought this to
2,897.938 µs at 1,391.1 MHz, still above the 2,769.796 µs control at
1,394.8 MHz. The final kernel also looks ahead on Wide.

The table compares the best eligible GPU times for nine visits on M2 Max,
including append and reduction. Counts cover the comparison series with
the final replay driver and the same Q4_K_M checkpoint on both builds.
The control used the kernels and session from `78540346`.

| Evaluation IDs | Wide pages | Control µs / MHz | Final µs / MHz | Time saved | Eligible control / final |
|---|---:|---:|---:|---:|---:|
| 4,096 | 90 / 864 | 2,757.320 / 1,390.1 | 2,249.348 / 1,379.8 | 18.42% | 4 of 6 / 4 of 6 |
| 4,096 | 623 / 864 | 2,769.796 / 1,394.8 | 2,221.329 / 1,392.4 | 19.80% | 6 of 8 / 7 of 10 |
| 16,384 | 432 / 4,320 | 3,519.788 / 1,390.3 | 2,954.230 / 1,372.1 | 16.07% | 2 of 8 / 1 of 5 |

The high-budget result includes a repeat after rebuilding the same
sources. That repeat reached 2,252.266 µs at 1,381.2 MHz. At 16K the
control qualified only after a longer pause following calibration
(24 seconds versus nine for the final build). Only one final window
qualified, so the 16K estimate has limited replication. All nine
outputs were bitwise identical between builds for each plan. These
measurements isolate attention and cannot quantify token throughput.
Neither build produced an eligible 128-token queued generation window
at either length. The paged mode remains opt-in.

### Full queued generation with Compact and Wide

Use the same release build of `bench_p8_pages` for both modes. Run
`--decode=queued --warmup` with `fp16` and `pages10` in separate processes,
each with five repetitions of 128 successors. Use the same `--length`
and IDs for each pair. Retain the raw JSON array from
[`gpu_clock.observe`](../scripts/dory2_reference/gpu_clock.py) for each
process, covering all timed repetitions on the same monotonic clock.

```sh
python3 -B scripts/dory2_reference/compare_p8_decoders.py \
  "$IDS" "$RUN/fp16" "$RUN/pages10" \
  --clocks "$RUN/fp16-clock.json" "$RUN/pages10-clock.json"
```

The optional clock comparison checks the recorded throughput against
elapsed wall time and ranks whole repetitions. It requires at least
1,370 active MHz, 70% sample coverage and 70% GPU utilization. A missing
eligible arm or different greedy history leaves the speed delta null.
Check the idle guard separately. Each process, prefill and timed replay
here followed three fresh GPU utilization readings at or below 10%.
The measured interval includes both passes and host overhead for every
successor. It excludes prefill, conversion, the 32-step warmup and checkpoint
management. The M2 Max ran both modes from revision `f8df6e6a` on AC
power with Q4_K_M, 21 sparse FFN down matrices and no drafting.

The first series ran FP16 then paged at 4K and paged then FP16 at 16K.
The second reversed each pair. Untimed pauses before the initial
post-warmup idle check and subsequent checks were 17 and four seconds,
then 22 and seven seconds. At 4K each mode qualified in five of ten
repetitions. FP16 peaked at 74.14 tokens/s at 1,389.1 MHz. Paged reached
68.89 at 1,370.9 MHz, down 7.08%. A separate check at the same 1,398 MHz
within the first series gave 74.11 and 68.58 tokens/s respectively.

At 16K only one of ten paged repetitions qualified, at 58.14 tokens/s
and 1,372.1 MHz. Neither FP16 series qualified. Two further FP16 controls
tried 42 seconds before the first idle check after warmup and four between
repetitions, then 0.1 seconds before every check. Of 20 total FP16 windows,
five failed telemetry validation and all other active clocks were below
1,370 MHz. There is no qualified 16K speed comparison. The isolated
attention gains above compare two paged kernels and do not establish
a speedup over FP16 KV.

The Russian and C++ prompts used Wide for 90 of 864 and 432 of 4,320
pages respectively. Each retained all 128 greedy successors and
16 held-out top-1 predictions against FP16 KV. Mean KL was 0.331 and
5.699 micronats respectively. This checks two trajectories with the
same quantized weights. The distributions differ.

| Evaluation IDs | FP16 / paged KV MiB | KV saved | FP16 / paged live MiB | FP16 / paged peak MiB |
|---|---:|---:|---:|---:|
| 4,096 | 147.94 / 101.43 | 31.44% | 3,884.11 / 3,459.20 | 3,886.70 / 3,887.55 |
| 16,384 | 579.94 / 347.12 | 40.15% | 4,316.11 / 3,704.88 | 4,318.70 / 4,492.37 |

Live Metal buffer savings include 378.40 MiB from shrinking the paged
session's scratch arena. Peak through conversion still includes the
original FP16 KV for rollback. Physical residency can differ.
The allocation covers the full reserved context. Only the frozen prefix
gets packed, leaving all unused rows in FP16. For example, reserving
262,144 rows for the same 16K prompt would still save just 232.82 MiB.
With 261,120 frozen rows, 816 Wide pages per visit and 1,024 remaining
FP16 rows, the layout projects to 5,257.44 MiB versus 9,216 MiB of FP16.
This includes all nine visits, exact first rows, directories and the
shared table. It is a capacity estimate, without a 256K quality or speed
measurement.

At that capacity an all-Compact prefix would save only another 57.38 MiB.
The [earlier P4](#qbit-p4-kv-quality-check) and
[P6](#qbit-p6-and-p8-kv-quality-checks) codecs would use 2.56 and
3.68 GiB across the same nine visits with 16 vectors per row, before
indexing and staging. Those CPU probes expanded back into FP16 and
changed two and one of 128 decisions on the original 3,968-ID replay.
The much smaller single-donor estimates above assume reconstruction
of eight other visits, which had higher held-out attention error.

### Mixed P4/P6/P8 at a 3 GiB KV budget

The [offline planner](../scripts/dory2_reference/kv_mix.py) and
[Metal replay](../scripts/dory2_reference/kv_mix.metal) are experimental.
The layout fits the projected capacity. It failed the P8 attention-error
check on every tested prompt, so the session defaults are unchanged.

The [codec](../scripts/dory2_reference/kv_mix_codec.py) gives each visit,
KV head, and side (K or V) a separate choice for every 32 cold positions.
One 32-bit directory word contains a byte offset and a two-bit tag. Each
128-channel vector has FP16 mean and scale, two exact FP16 corrections
with channel indices, and Gaussian codes. The three strides are 76, 108
and 140 bytes. The encoder searches five scales after removing the two
largest channel errors. Row zero is copied exactly, with its otherwise
unused packed record counted in the budget.

For each candidate substitution the planner computes the change in
attention output on the last 16 prefill queries. A K change renormalizes
the softmax over the complete causal history. A V change retains its
probabilities. The planner minimizes the sum of isolated squared errors
within a fixed per-visit byte budget. That sum omits interactions between
blocks. The allocator also considers upgrades whose second step helps
more than their first. The frozen bytes and calibration inputs are hashed
before scoring the next 16 queries. Only the CPU performs this fit.

At 262,144 tokens, allow 261,120 cold positions and 1,024 FP16 positions
per visit. P6 costs one additional KiB per block over P4, P8 costs two.
The cap permits 34,830 such units per visit. Nine page-rounded cold buffers,
nine hot tails, exact first rows, directories and a shared 336-float table
round to **3,221,192,704 bytes (3,071.97 MiB)** with 16 KiB alignment.
This is about 41.6% below the projected 5,257.44 MiB of `pages10` above.
The 4K captures actually used 409 units per visit and 75,231,552 bytes
of payload including the hot tails and table. Across the five independent
captures the planner left 76.3–79.1% of the blocks in P4, assigned
15.2–20.8% to P6 and 2.9–5.7% to P8. These are KV sizes only.
No 256K session, online packing or conversion peak was measured.

#### Quality on held-out queries

Relative L2 below is pooled over all nine visits and 16 suffix queries
against FP16 KV before the output projection. The reference uses the same
Q4_K_M weights. The P8 column uses `pages10` with eight calibration queries.
The two ablations retain the mixed plan and restore the opposite side to
FP16. The last two rows reuse the exact frozen Russian prefix and plan
with a changed continuation.

| Prompt | P8 | Mixed K only | Mixed V only | Mixed K and V |
|---|---:|---:|---:|---:|
| Russian | 0.1070% | 0.8375% | 0.4611% | 0.9623% |
| Kernel 2 | 0.1844% | 1.3169% | 0.8124% | 1.5588% |
| Manual 2 | 0.1527% | 1.0071% | 0.7704% | 1.2695% |
| Kernel 3 | 0.2285% | 0.7532% | 0.7159% | 1.0381% |
| Shift 4 | 0.5588% | 5.3893% | 3.8814% | 6.6480% |
| Shift 95 | 0.5337% | 6.9651% | 3.5630% | 7.8805% |

On the separate C++ timing capture, mixed reached 1.0811% versus 0.2884%
for independent Compact P8 with an exact first row. None of the 63 visit
comparisons reached its matched P8 error. Minimizing reconstruction error
instead did worse on all five ordinary continuations but helped on Shift 95
(4.1214%). Even a retrospective diagnostic using future queries, individual
vectors and free indexing had 1.50–2.11 times the P8 error on the first
four prompts. This tests the additive objective and these reconstructions
only. It gives no lower bound for a different codec or joint objective.

For the first four prompts, [full graph replay](../scripts/dory2_reference/kv_projection_replay.cr)
replaced the nine cold prefixes with the decoded FP16 values. The exact
control matched native logits bitwise. Mixed and `pages10` both preserved
64/64 teacher-forced top-1 decisions. Mean KL from native was 97.30 and
2.49 micronats respectively, with maxima of 1,997.15 and 101.81 micronats.
These checks isolate representation error from the Metal implementation.
They do not measure free generation or end-to-end speed.

#### Metal replay at 4K

Each SIMD group decodes a 32-row cold tile for three Q heads, or handles
a portion of the FP16 tail. Four adjacent channels share a packed load
per lane, with an extra high byte for P6. Both visits together checked
37,748,736 reconstructed FP16 values bitwise against the CPU. Attention
agreed with the FP64 reference on the same reconstructed cache to relative
L2 below 2.3e-7. The vector and scalar decoders produced identical output
hashes on all six replayed slots.

The table gives the best GPU microseconds per attention call on the C++
capture on M2 Max, with active MHz in parentheses. Each process measured
three repetitions of 384 batches of
48 calls. Require three fresh idle samples at or below 10% before each
run, active frequency at least 1,370 MHz, coverage and utilization both
at least 70%. The timing control is tiled Compact P8. The quality control
above uses a different P8 policy.

| Slots | Scalar mixed | Vector mixed | Compact P8 |
|---|---:|---:|---:|
| 2–4 | 116.23 (1390.9) | 77.30 (1377.6) | 65.73 (1391.0) |
| 5–7 | 116.88 (1382.2) | 77.50 (1371.5) | 65.98 (1375.7) |

The fastest Compact controls came from the first build, with identical
Compact code and output hashes. The vector build qualified 2/6 and 1/6
mixed repetitions respectively. For Compact in that build, 0/12 qualified
on slots 2–4 and 1/6 on slots 5–7 (66.03 µs at 1377.4 MHz). This leaves
the first comparison dependent on the earlier control. Recheck these
results after changing the layout, query history, model, schedule or GPU.

Use the all-slot captures and release binaries described above. Set
`DORY2_Q4_GGUF` to the same model, `D` to the capture and logits root,
`P` to the reference `pages10` result for this prompt, and `RUN` to a
fresh output directory. Provide the native and exact logits from the
projection controls and place the matched `$P/logits.f32` at
`$D/logits/$name/pages10.f32` before scoring logits. Run GPU commands
separately under the idle guard.

```sh
s=scripts/dory2_reference
name=russian
cap="$D/captures/$name"
python3 -B "$s/kv_mix.py" fit "$cap" "$RUN/fit"
python3 -B "$s/kv_mix.py" score "$cap" "$RUN/fit" --pages "$P" --oracle --emit "$RUN/mixed"
scripts/run_safe.sh "$D/kv_projection_replay" 200 16000 "$D/ids/$name.ids" "$cap" "$RUN/mixed/cold" "$D/logits/$name/mix.f32"
python3 -B "$s/kv_projection_logits.py" "$D" --test "$name" --arms exact pages10 mix
scripts/run_safe.sh "$D/kv_attention_replay" 240 16000 "$RUN/mixed" --mixed-qbit --batches 384 --reps 3
scripts/run_safe.sh "$D/kv_attention_replay" 240 16000 "$RUN/mixed" --mixed-qbit --second-visit --batches 384 --reps 3
```

For the C++ timing pair omit `--pages` and supply
the matched `--tiled-p8` inputs from the earlier adaptive P8 experiment.
`--oracle` adds retrospective diagnostics only. It never alters the
emitted plan or the packed replay.

#### Grouping by real-query sensitivity at the same byte budget

The next experiment keeps the mixed Metal decoder, two corrections and
32-row directory unchanged. **Keep P8 for quality.** Grouping improved
attention error on all seven ordinary continuations. Even the best of
these prefix-only fits missed the matched P8 error on every prompt.
The new planners are offline options in [kv_mix.py](../scripts/dory2_reference/kv_mix.py).

* `isolated` remains the original default. Each visit gets 409 upgrades.
* [`grouped-local`](../scripts/dory2_reference/kv_mix_grouped.py) keeps
  that limit. For each visit and KV head, estimate the effect of replacing
  one vector on the 16 real queries at positions 4064–4079. Use the
  preferred (K bits, V bits) pairs to sort rows 1–3071 stably, moving
  each key with its value. Re-evaluate actual 32-row block substitutions
  in the new order and allocate precision again.
* `grouped` pools the same 3,681 upgrade units across the nine visits in
  both stages. The pooled objective assigned zero upgrades to visit 0
  on all seven prefixes. Pooling alone, without rearranging rows, changed
  Russian from 0.9623% to 0.9910% and Kernel 3 from 1.0381% to 0.8294%.
* [`joint`](../scripts/dory2_reference/kv_mix_joint.py) starts from
  `grouped`. Within each visit, two coordinate passes and up to eight
  budget-neutral cross-head swaps per pass use the joint causal softmax
  output, including the hot tail. This is local search. The fit checks
  calibration SSE again after decoding the final packed bytes.

The paired permutation is valid only for **fully visible post-RoPE**
history without a position-dependent bias or mask. Position zero stays
exact. The hot tail stays in order. The per-head order file serves only
for offline validation and single-side ablations. The GPU reads the
already permuted payload. Masking, eviction or rollback inside that cold
region would require recovering positions or rebuilding the cache.
The unquantized permutation changed FP64 attention by at most 6.1e-16
relative L2 over 63 visits. It changed full-graph logits slightly, as
expected when the sum order changes.

Each measured 4K plan occupied **75,231,552 bytes** including the hot
tails and LUT. Repeating the observed cold allocation 85 times, rounding
each visit to 16 KiB and including the shared table projects to
**3,071.41–3,071.50 MiB at 256K**. This is a KV capacity calculation.
It excludes the offline candidate bank and fit temporaries. No 256K
allocation or online fit was attempted.

The next 16 real Q rows, positions 4080–4095, were held out. The metric
is relative L2 of the attention output pooled over all nine visits against
FP16 KV. The P8 reference uses `pages10` except on C++, which uses
independent Compact P8 with exact position zero.

| Capture | P8 | Isolated | Grouped local | Grouped | Joint |
|---|---:|---:|---:|---:|---:|
| Russian | 0.1070% | 0.9623% | 0.6979% | 0.6851% | 0.6626% |
| Kernel 2 | 0.1844% | 1.5588% | 0.9642% | 0.9445% | 0.9454% |
| Manual 2 | 0.1527% | 1.2695% | 0.7060% | 0.6775% | 0.6935% |
| Kernel 3 | 0.2285% | 1.0381% | 0.6536% | 0.6410% | 0.6397% |
| C++ | 0.2884% | 1.0811% | 0.6510% | 0.5986% | 0.6006% |
| C++ 4 | 0.4073% | 3.4137% | 2.5704% | 2.3717% | 2.4301% |
| Manual 3 | 0.2735% | 2.0725% | 1.7549% | 1.5841% | 1.5836% |
| Shift 4 | 0.5588% | 6.6480% | 6.2670% | 5.8869% | 5.7563% |
| Shift 95 | 0.5337% | 7.8805% | 7.8965% | 7.7977% | 7.7612% |

Grouping with a shared budget reduced error by 23.6–46.6% relative to
isolated blocks on the seven ordinary continuations. Joint refinement
reduced the calibration SSE by 4.1–11.4% but improved the held-out L2
over grouping on only three of seven. On all seven, keeping just the
grouped K error and restoring V to FP16 gave larger errors than doing
the reverse. On nine different continuations of the frozen Russian
prefix, grouping beat isolated blocks eight times. Shift 17 regressed
from 5.6937% to 5.9783%. The grouped error across the nine shifts was
6.49–14.61 times the P8 error.

For diagnosis only, using the evaluation Q rows themselves for grouping
and joint refinement still gave 2.19, 1.74, 1.47 and 1.92 times P8 error
on the first four prompts respectively. No retrospective plan is saved.
This refutes parity for this search and these reconstructions. It does
not establish a floor for another codec or a globally optimal assignment.

#### Full-graph and Metal checks for grouped KV

Replace all nine cold prefixes in the full-graph replay above. On four
prompts of 16 teacher-forced rows each, every arm matched all 64 native
FP16-KV top-1 decisions. KL below is in micronats from the native logits.

| Cold prefix | Mean | Median | p90 | Maximum |
|---|---:|---:|---:|---:|
| Permuted FP16 | 0.000067 | 0.000004 | 0.000133 | 0.001097 |
| P8 pages10 | 2.49 | 0.10 | 2.84 | 101.81 |
| Isolated | 97.30 | 3.35 | 204.70 | 1,997.15 |
| Grouped local | 97.25 | 2.96 | 119.09 | 2,923.16 |
| Grouped | 116.11 | 4.08 | 142.74 | 3,319.02 |
| Joint | 113.31 | 3.41 | 105.41 | 3,243.44 |

The local cap had lower mean KL than both pooled policies on all four
prompts. It improved 55 of 64 rows over isolated blocks, yet Russian
row 1 and Manual 2 row 12 alone accounted for 62.5% of its summed KL
(zero-based suffix indices). Pooled attention SSE can hide large relative
errors at individual visits. For example, Russian visit 0 went from 8.56
times P8 error with local grouping to 45.93 times with pooling. This
does not identify the visit responsible for a particular logit change.
Joint refinement kept its pooled seed's per-visit limits. Its results
do not test refinement of a locally capped seed.

The same M2 Max C++ timing protocol as above gave the following best
GPU microseconds per attention call. Parentheses give active MHz and
qualifying repetitions out of all attempts. Each process used a separate
idle guard, with at least three fresh readings at or below 10% and active
frequency at least 1,370 MHz. Coverage and utilization each had to reach
70%. All new arms used the existing vector decoder. Per arm, 37,748,736
reconstructed FP16 values matched the CPU bitwise and the maximum
attention drift from FP64 on the reconstructed cache was below 2.3e-7.

| Slots | Compact P8 | Grouped local | Grouped | Joint |
|---|---:|---:|---:|---:|
| 2–4 | 65.70 (1382.4, 3/3) | 76.52 (1398.0, 3/3) | 77.17 (1387.6, 3/3) | 77.07 (1394.9, 3/6) |
| 5–7 | 65.66 (1383.1, 2/3) | 77.62 (1379.2, 1/3) | 77.40 (1379.3, 3/3) | 76.94 (1388.4, 3/6) |

For reproduction, use the same captures, matched P8 reference and
guarded replay commands as above. Use a fresh directory per planner.
Omit `--pages` on C++. For changed continuations, score the frozen
Russian fit against the new capture with the original Russian pages.
Only the first 4,080 KV positions and calibration queries must match.
The optional `--oracle` diagnostics run separately from the emitted
prefix-only plan. With `joint`, they include `suffix_grouped` and
`suffix_joint`. Changing the reconstruction, model, Q history, slot
mapping, cold span or GPU requires fresh checks.

```sh
planner=joint  # or grouped-local, grouped
python3 -B "$s/kv_mix.py" fit "$cap" "$RUN/fit" --planner "$planner"
python3 -B "$s/kv_mix.py" score "$cap" "$RUN/fit" --pages "$P" --oracle --emit "$RUN/mixed"
PYTHONPATH="$s" python3 -B -m unittest kv_mix_test kv_mix_grouped_test kv_mix_joint_test kv_mix_codec_test
```

## Prefill acceptance criteria

Compare repeated warm end-to-end prefill latency on the same BF16 file, IDs,
loop count, KV precision, context and final vocabulary projection. Use the
28-ID prompt and a 64-ID repetition, then check longer prompts separately.
Compare the fastest measured prefill of each engine at the same repetition
count and report the active GPU clock for each winner. Check decode separately.
A faster isolated projection is insufficient. Keep the single-row reduction
available as a control. Batching alone must preserve every logit bit, including
a subsequent decode. For a different FP32 matrix reduction, require finite
logits, identical greedy IDs on replay, maximum absolute logit error at most
0.02 and per-row relative L2 at most 0.0005 against single-row native execution.
Report ordered top-five changes and check free-running answers independently.
The cross-engine tolerances and known schedule disagreement below still apply.

## Replay and regression

Use the [pinned oracle instructions](dory2_reference.md) to populate
`$OUT/l1` through `$OUT/l4` with the five forced IDs and `$OUT/l2-steps`
with the separate GDP diagnostic graph. Keep the GGUF in `$DORY2_MODEL_DIR`.
The tests below include the real file and full GPU replays. Missing opt-in
variables omit or mark heavy cases pending.

```sh
export DORY2_MODEL_DIR="$(dirname "$DORY2_GGUF")"
OUT="$DORY2_MODEL_DIR/reference"
LINK="$PWD/build/bridge.o -framework Metal -framework Foundation -lc++ -fuse-ld=/usr/bin/ld"
DORY2_REFERENCE_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 180 12000 \
  spec -Dcpu_only spec/dory2_*_spec.cr spec/gguf_bf16_spec.cr
DORY2_GDP_FUSED=1 DORY2_REFERENCE_TESTS=1 DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 240 16384 \
  spec spec/dory2_*_spec.cr spec/gguf_bf16_spec.cr --link-flags "$LINK"
scripts/run_safe.sh build/dory2_verify 180 16384 "$DORY2_GGUF" "$OUT"/l{1,2,3,4}
python3 scripts/dory2_reference/compare_test.py
```

The verifier checks reference shapes, dtypes, lengths and run settings,
then compares input projections, GDP output, residuals through GDP, MLP and
attention, the input block, conditioned layer 14 on each visit, loop states,
final norm and all logits. It reports every top-five list, top-two margins,
and exits nonzero on a greedy mismatch, nonfinite value or threshold breach.
Intermediate relative L2 is screened at 0.03 except for the first GDP residual
(0.005).

For an additional text replay, copy `prompt_ids` from the CLI, append the
generated IDs except the terminal EOS, and use that exact list in the oracle's
`--ids`. Pass the resulting directory to `dory2_verify`. The row at
`prompt_length - 1` predicts the first generated token. An earlier prediction
during teacher forcing need not equal the next input ID.

## BF16 GEMM results on M2 Max

The implementation at `f0d70eaa` uses the checkpoint and pinned
llama.cpp fork above, Crystal 1.22.3, M2 Max and 64 GiB unified memory.
The GPU/reference suite passed 27 examples, CPU-only passed 19 and the
reference comparator passed three. The direct shader test uses an independent
Float64 dot product, nonzero input and output offsets, guards, odd strides,
partial tiles and a case that fails if activations are rounded to FP16.
The real checkpoint test compares the final logits and one further step at
19 lengths from 2 to 512, including 255, 256, 257 and two full chunks.

`dory2_verify` checks the optimized final row and a subsequent ID 42 against
strict native execution. Add `--prefixes` to restart the fast session at
every prefix. Strict batched replay stayed bitwise equal to serial execution.
The optimized replay matched greedy and ordered top five on 224/224 rows
(20 fixed, 195 chat prefixes and nine follow-ups), with 1,120/1,120 top-five
overlap. Worst absolute error was 0.001545 and worst per-row relative L2
was 0.0001382. The separate comparison with batched llama.cpp still exits
1 at history index 21 in `multi`, as detailed below. Free-running generation
matched llama.cpp on 39/39 tokens including seven stops. The seventh case
retrieved `175` from the middle of an 824-token prompt over four commands.
These short answers and numeric probes cannot certify overall model quality.

Use the same oracle binary and trace directories as in the replay instructions.
For older binaries, see the [persistent workspace instructions](dory2_reference.md#persistent-workspace).

```sh
REF=/opt/mldata_ssd/cogni-ml/dory2-astra/build/bin/dory2-reference
scripts/run_safe.sh build/dory2_verify 240 16384 --prefixes "$DORY2_GGUF" \
  "$OUT"/{l1,l2,l3,l4,english-serial,russian-serial,code-serial,unicode-serial,multi-serial}
scripts/dory2_reference/check_chats.sh "$DORY2_GGUF" "$REF"
python3 scripts/dory2_reference/bench_prefill.py "$DORY2_GGUF" "$REF" \
  --lengths 8 16 17 28 32 33 64 128 256 512 824 --repeat 5
```

The benchmark truncates or repeats the 28-token Unicode prompt and forces
eight more IDs after prefill. Both processes use L=2, per-loop FP16 KV,
context 4096, no flash attention, a single sequence and last-row logits.
The native interval includes GPU argmax and readback. The reference
synchronizes the logits without sampling. The two engines run serially
in alternating order by length. Each length gets one warmup, five timed
runs and a state reset before each timing. Latencies below are warm
min / median in milliseconds. Speedup is reference median divided by native
median. Memory pressure reported 89% free at both endpoints. The top CPU
process at the start was Chrome at 16%. GPU clocks were unavailable.

| Tokens | Native ms | llama.cpp ms | Speedup | Native tok/s | llama.cpp tok/s |
|---:|---:|---:|---:|---:|---:|
| 8 | 47.35 / 47.83 | 45.21 / 46.32 | 0.969× | 167.3 | 172.7 |
| 16 | 51.34 / 51.88 | 53.68 / 54.60 | 1.052× | 308.4 | 293.1 |
| 17 | 74.08 / 74.54 | 109.14 / 111.38 | 1.494× | 228.1 | 152.6 |
| 28 | 78.63 / 78.94 | 113.86 / 114.60 | 1.452× | 354.7 | 244.3 |
| 32 | 79.59 / 79.92 | 116.02 / 116.81 | 1.462× | 400.4 | 273.9 |
| 33 | 109.06 / 109.07 | 138.44 / 139.38 | 1.278× | 302.6 | 236.8 |
| 64 | 121.58 / 121.69 | 149.94 / 150.43 | 1.236× | 525.9 | 425.4 |
| 128 | 213.41 / 213.75 | 235.31 / 235.55 | 1.102× | 598.8 | 543.4 |
| 256 | 385.31 / 385.65 | 413.42 / 422.18 | 1.095× | 663.8 | 606.4 |
| 512 | 781.00 / 782.57 | 784.85 / 787.50 | 1.006× | 654.3 | 650.2 |
| 824 | 1311.24 / 1316.26 | 1242.89 / 1243.38 | 0.945× | 626.0 | 662.7 |

In earlier three-sample runs, the 28/64 medians were 328.91/753.82 ms
before batching (`4a153262`) and 232.47/492.96 ms with batched state and
row operations (`101e1751`). The final GEMM path improved the initial
medians by 4.17× and 6.19×. Moving tail checks out of the inner loop
reduced 256-token prefill from about 501 to 385 ms during development.
A 64×64 variant lost to 64×32 on all four 256-token projection probes.
Treat 512 as parity. An additional test before the SIMD layout guard
reversed the ranking at this length. The 8- and 824-token cases favor
llama.cpp. The 28-token run took 314.29 vs 285.95 ms for eight decode
steps (25.45 vs 27.98 tok/s). The GEMM change targets prompt processing.

With a 256-row limit the session reserves 65.125 MiB of scratch including
logits. Metal reported 8,489,762,816 allocated bytes at L=2 and context
4096, about 61.4 MiB more than the initial version below.

## Parallel attention for single-token decode

Starting with 128 tokens already cached, a one-row append divides the
causal prefix into 16 disjoint contiguous ranges per query head. A second
kernel merges their FP32 softmax numerators and denominators relative to
the global maximum. It reuses 202,752 bytes of unused FFN scratch. The
serial attention kernel remains available with `--strict-prefill`.

On the same M2 Max and BF16 setup, a paired run against `f0d70eaa` used
one warmup and three timed samples of eight decode steps. Throughput in
tokens/s went from 24.47 to 25.71 after 128 prompt tokens, 22.64 to 25.31
after 512, 21.08 to 25.07 after 824 and 16.57 to 25.02 after 2048. The
28 GPU/reference examples passed, including nonzero buffer offsets,
guard values, equal maxima across partitions, uneven prefix lengths and
the last valid KV position 4095. The 824-row full-model replay and the
following token met the same numeric and greedy requirements as GEMM.
All 39 free-running IDs still matched. The known batched reference mismatch
at history index 21 remained the only failed trace.

## Tiled causal attention for prefill

The [Metal implementation](../src/ml/metal/kernels/dory2/attention_prefill.metal)
adapts the FP32 fragment layout in
[Inkling 2 Mini](../src/ml/metal/kernels/inkling2/inkling2_prefill_flash.metal).
A group of 128 threads processes 32 queries for one head, sharing 16 keys
and values per tile. It expands the FP16 cache into 16 KiB of threadgroup
memory. Matrix products, queries, probabilities and streaming softmax
statistics stay in FP32. Each row masks its own future positions. This
path runs on chunks of at least 32 tokens. Shorter multirow chunks keep
the original kernel. Single-row appends follow the decode rules above.
Use `--strict-prefill` to disable both attention optimizations and GEMM.

The GPU/reference suite passed 28 examples and CPU-only passed 19.
The shader test compares the original and tiled attention at nonzero
offsets with nonuniform inputs, poisoned future rows, extreme logits,
tail groups and an append ending at position 4095. The full checkpoint
test includes a 2048-token prompt, a follow-up token and replay after
reset. The optimized path matched all 224 greedy predictions and ordered
top-five lists against strict execution with maximum absolute error
0.001845 and maximum per-row relative L2 0.0001382. The same lone
history mismatch with the batched, non-flash reference remained.

For a performance comparison with both engines using tiled attention,
enable Flash Attention in the pinned reference explicitly. The scripts
reject a run if the reference log does not confirm activation. The original
non-flash traces remain the fixed numeric control.

```sh
python3 scripts/dory2_reference/bench_prefill.py "$DORY2_GGUF" "$REF" \
  --reference-flash --lengths 32 2048 824 256 512 --repeat 3
scripts/dory2_reference/check_chats.sh "$DORY2_GGUF" "$REF" --reference-flash
```

On the same M2 Max, one warmup and three timed repetitions with the
repeated Unicode IDs gave these median rates. The process order alternated
between lengths. System memory was 91% free before and after the run.
The highest observed background CPU usage at these endpoints was 6.8%.

| Tokens | Native prefill tok/s | llama.cpp prefill tok/s | Native decode tok/s | llama.cpp decode tok/s |
|---:|---:|---:|---:|---:|
| 32 | 397.58 | 269.51 | 25.26 | 28.15 |
| 256 | 666.64 | 614.59 | 25.75 | 27.47 |
| 512 | 667.75 | 655.32 | 25.29 | 27.91 |
| 824 | 644.34 | 667.24 | 25.12 | 27.94 |
| 2048 | 618.06 | 583.00 | 24.72 | 27.20 |

An earlier 2048-token run slowed down in both engines, to 426.33 native
and 393.03 tok/s with reference flash disabled. The unchanged non-flash
reference had reached 662.81 tok/s in the quantization probe below.
The cause of the slowdown was not established. The long-prompt ranking
is sensitive to run conditions.

### Held-out code prompt

Take the first 2048 Dory token IDs of the Crystal code fixture from
the [macOS benchmark](../benchmarks/macos/runner.cr). The compact JSON
array of IDs has SHA-256
`a110a21f9e306a26da97d50722f478a53b2464a3fd0274ccc16415ddcd004878`.
Use a warm resident session reset to position zero.

```sh
export FIXTURE_IDS="$(mktemp)"
fixture="$(git show b3bb0b5c:benchmarks/macos/runner.cr | sed -n '/^private def fixtures /,/^end$/p')"
scripts/run_safe.sh "$(command -v crystal)" 90 8192 eval -Dcpu_only "
require \"./src/ml/models/dory2/tokenizer\"
$fixture
gguf = ML::GGUF::GGUFFile.new(ENV[\"DORY2_GGUF\"], mmap_tensors: false)
ids = ML::Dory2::Tokenizer.new(gguf).encode(fixtures[\"code\"]).first(2048)
File.write(ENV[\"FIXTURE_IDS\"], ids.join(\",\"))
"
python3 scripts/dory2_reference/bench_prefill.py "$DORY2_GGUF" "$REF" \
  --reference-flash --ids-file "$FIXTURE_IDS" --lengths 2048 --repeat 3
rm "$FIXTURE_IDS"
```

The same one-warmup, three-sample run on code gave the following times
and rates. The native engine and flash-enabled BF16 reference ran first. Subsequent
controls used the same token IDs and model settings. System memory was
91% free at the endpoints. The eight steps after prefill used forced IDs.

| Engine and weights | Prefill min / median ms | Prefill tok/s | Decode tok/s |
|---|---:|---:|---:|
| Native BF16 with tiled attention | 3418.85 / 3470.80 | 590.07 | 24.35 |
| llama.cpp BF16, flash enabled | 3574.22 / 3736.58 | 548.09 | 27.09 |
| llama.cpp BF16, flash disabled | 3708.62 / 3710.33 | 551.97 | 26.06 |
| Native BF16 before tiled attention, `b3bb0b5c` | 3405.02 / 3657.65 | 559.92 | 24.56 |
| Native BF16 with tiled attention, repeat | 3363.26 / 3544.03 | 577.87 | 24.53 |
| llama.cpp Q4_K_M, flash enabled | 3591.44 / 3613.06 | 566.83 | 48.66 |

In a separate greedy run, all 32 continuation IDs agreed between native
BF16 and both flash-enabled reference files. Native BF16 also matched
39/39 generated IDs in seven chats with reference flash enabled and with
it disabled. The code sample is repetitive and the test suite is small.
The differences in prompt throughput and greedy agreement do not establish
a general ranking across tasks or precision settings.

## Throughput targets and a Q4_K_M reference probe

For L=2 the 52 physical layers execute 76 times. Count the matrix work
in [the native graph](../src/ml/models/dory2/metal/session.cr) using the
pinned checkpoint shapes. Each prompt row takes 34 × 54,657,024 MACs for
GDP projections, 33 × 75,497,472 for the MLP, 9 × 25,165,824 for attention
projections, 62 × 1,572,864 for adapters and 2 × 9,437,184 for state updates.
That totals 4,692,639,744 multiply-accumulates before the final vocabulary
head. At 1,007 prompt tokens/s these matrices alone require 9.45 TFLOP/s
counting each MAC as two FLOPs.

The head adds 402,653,184 MACs on every generated token. Streaming every
visited BF16 matrix once per decode step represents 10.19 GB of logical
reads per token, or 601 GB/s at 59 tokens/s. This estimate excludes cache
reuse, activations, conditioning precomputed at session startup and KV
traffic. It is a workload estimate. Actual DRAM bandwidth was not measured.
Qwen4-35B-A3B at 1,008 prompt tokens/s used routed experts, UD-IQ4_XS and
a 2,048-token code prompt (revision `900873c9`). The total parameter
count alone does not predict Dory throughput.

A separate experiment quantized the BF16 file above with the pinned
llama.cpp library, default `llama_model_quantize` parameters except for
`LLAMA_FTYPE_MOSTLY_Q4_K_M` and six threads, without an importance matrix.
The local result was 2,693,927,648 bytes, SHA-256
`d7435ce3eae3b05b642572fb53615e27df3bd66426f65c29dedc7b3f1567dafb`.
It contained 436 Q4_K, 32 Q6_K and 306 F32 tensors (5.2204 bits per weight
as reported by the quantizer).

### Q4_K_M throughput estimates on the 38-core M2 Max

Use [Apple's 400 GB/s memory bandwidth](https://support.apple.com/en-us/111838)
and the [nominal 13.6 TFLOP/s FP32 rate](https://arxiv.org/html/2508.08531v1)
as separate idealizations for batch one. These estimates use the pinned
Q4_K_M file above, L=2 and per-loop FP16 KV. The inspector's
`--loops 2 --tensors` output gives the physical matrix shapes and the
visit count for each physical layer.

* **Prefill.** Projections alone give 1,449 tokens/s. For a fresh prompt
  of length N, add `2 × 9 × 3072 × (N + 1)` FLOPs per token for causal
  QK and AV, and `2 × 402,653,184 / N` for the single final head.
  The [GDP recurrence](../src/ml/metal/kernels/dory2/gdp_prefill.metal)
  adds about `34 × 96 × 32 × 64 × 15` FLOPs per token. Each state
  element sees one decay, three dot products with updates and one
  final readout. This counts a MAC as two FLOPs.
* **Decode.** Count the output head every step. Each visit reads one
  copy of its packed matrix in this model. The 3,223,584,768 Q4_K and
  1,871,708,160 Q6_K values occupy 3,348,652,032 bytes at 144 and
  210 bytes per 256 values respectively, giving 119.45 tokens/s for
  weights alone. At context N, add one read of the visible KV rows
  (`9 × N × 2 × 1024 × 2` bytes) and one read and write of the GDP
  state (`34 × 96 × 32 × 64 × 8` bytes).

| N | Ideal prefill, tok/s | Ideal decode at N, tok/s | TFLOP/s for 1007 PP | GB/s for 59 decode |
|---:|---:|---:|---:|---:|
| 2048 | 1417 | 115.0 | 9.67 | 205.2 |
| 3968 | 1401 | 112.7 | 9.77 | 209.4 |

These rates omit unpacking, normalization, softmax, convolution, scratch
traffic, synchronization and launch overhead. Cache hits and repeated
loads can change DRAM traffic in either direction. The decode estimate
describes one position, while the [timed runs](#direct-activation-loads-for-ffn-up-and-gdp-on-m2-max)
advance 128 positions. The estimates describe arithmetic and logical
bytes, without measuring sustained hardware rates.

For comparison, [Inkling 2 Mini](inkling2-inference.md) also repeats a
core. Its release IQ4_NL file has 26.07 billion parameters compared with
4.12 billion in the Dory file. Three Inkling passes
give 48 visits with 8 of 128 experts selected per visit. Summing the
[active projections](../src/ml/models/inkling2/metal/resident.cr) gives
3.058 billion expert MACs, 1.292 billion attention projection MACs and
0.071 billion router and controller MACs per prompt token. Controllers
run on passes two and three. The total of 4.42 billion is close to
Dory's 4.69 billion despite the difference in file sizes. With the head,
the corresponding packed matrix reads are about 4.00 GB per Inkling
decode step, including Q8_0 projections and FP32 controllers. The
[archived Inkling runs](text-inference-benchmarks.md#inkling-2-mini-on-m2-max-and-m5-max)
used different prompts, KV precision and timing rules.

### Reference quantization probe

Both columns below use the **same pinned llama.cpp binary** on the M2 Max.
Use the same repeated 28 IDs and eight forced decode IDs as
[bench_prefill.py](../scripts/dory2_reference/bench_prefill.py), L=2, batch
one, FP16 per-loop KV, context 4096, one warmup and three timed repetitions.
Numbers are tokens/s computed from median phase times in a separate run.

| Prompt tokens | BF16 prefill | Q4_K_M prefill | BF16 decode | Q4_K_M decode |
|---:|---:|---:|---:|---:|
| 28 | 239.41 | 247.20 | 27.74 | 51.59 |
| 256 | 615.94 | 622.44 | 27.16 | 51.07 |
| 2048 | 662.81 | 622.92 | 27.82 | 47.83 |

On the five batched teacher-forced chat traces, greedy predictions matched
BF16 at 165/195 positions including 19/19 answer positions. Ordered top
five matched at 30/195 positions. Per-trace relative logit L2 ranged from
0.153 to 0.221. In a separate free-running check, six of the seven answers
in [check_chats.sh](../scripts/dory2_reference/check_chats.sh) were identical
to BF16. The sky explanation first differed at generated index 9. BF16
mentioned preferential scattering of shorter blue wavelengths. Q4_K_M only
mentioned atmospheric scattering. These probes support testing a separate
quantized decode path. They do not establish equivalent answer quality or
faster long prefill. Repeat the comparison for any change of quantization
recipe, checkpoint, loop count, engine, device or workload.

## Native Q4_K_M on M2 Max

Keep the original BF16 checkpoint as the quality reference. The local export
above is a second, explicit choice of weights. The inspector requires GGUF
file type 15, quantization version 2 and the exact 4B inventory including
the Q6_K output head, 14 promoted value projections and 17 promoted MLP
down projections. It rejects other mixtures and incomplete 256-value blocks.
Queued decode can reuse a [four-code Q6_K cache](#four-code-q6_k-ffn-down-on-m2-max)
for these down projections. The full cache needs 616.79 MiB of additional
Metal storage. The original GGUF remains available for dense fallback.

The [dispatcher](../src/ml/models/dory2/metal/ops.cr) uses the shared
[Q4_K embedding and GEMV](../src/ml/metal/kernels/shared/gemm_q4k.metal)
and the same [Q6_K GEMV](../src/ml/metal/kernels/shared/gemm_q56k.metal)
as Qwen4. The grid covers the physical channels exactly, even when the
output pitch includes other projections. The [prefill kernel](../src/ml/metal/kernels/dory2/quant_prefill.metal)
reads K blocks from read-only mmap windows. Long FFN down and GDP V
projections [reuse Q6_K tiles](#reuse-q6_k-tiles-across-long-prefill)
in the existing GDP workspace. Other projections unpack directly to FP32.
Activations, matrix fragments and accumulation stay FP32. Large projections
use eight SIMD groups for a 64×64 tile. Shorter shapes use 16×8, 16×16,
32×32 or 64×32. Both formats support partial tiles and strided writes.
No model-sized dequantization buffer or llama.cpp runtime is involved.

~~~sh
export DORY2_Q4_GGUF=/opt/mldata_ssd/models/dory2/quantized/dory2-local-q4_k_m.gguf
shasum -a 256 "$DORY2_Q4_GGUF"
scripts/build_dory2.sh
scripts/run_safe.sh build/dory2 120 16384 --model "$DORY2_Q4_GGUF" \
  --loops 2 --chat --no-thinking --greedy --tokens 32 --print-ids \
  --prompt 'Write one sentence about why the sky looks blue. Use at most 20 words.'
scripts/dory2_reference/check_chats.sh "$DORY2_Q4_GGUF" "$REF" --reference-flash
~~~

Keep `DORY2_GGUF` set to BF16 and export both paths for the CPU and GPU
test commands above. The projection test compares independent GGUF row
unpacking and FP64 dot products with Metal, including offset guards,
padding, tails, repeated IDs and the first and last vocabulary rows.
Use the [trace instructions](dory2_reference.md) with the quantized model
and fresh directories. Pass those directories to `build/dory2_verify`
with `--prefixes`. Keep reference traces separate for each checkpoint.

### Numerical checks

These checks use L=2, FP16 per-loop KV and the English, Russian, code,
Unicode and multi-turn ID streams from the BF16 checks. The initial native Q4_K_M
build is `b8ace0fb` based on `3ff4f7c9`.
The pinned oracle uses its default non-flash trace mode.

| Comparison | Greedy matches | Ordered top-five matches | Max absolute logit error | Worst relative L2 |
|---|---:|---:|---:|---:|
| Native strict vs serial Q4_K_M oracle | 195/195 | 195/195 | 0.001702 | 0.0000350 |
| Native strict vs batched Q4_K_M oracle | 195/195 | 170/195 | 0.407832 | 0.011123 |
| Native optimized vs strict, all prefixes plus one continuation each | 200/200 | 200/200 | 0.002098 | 0.000131 |

Cross-engine relative errors are computed per trace, native prefill errors
per row. The smallest top-two oracle margins were 0.02251 serial and
0.02495 batched. Strict prefill and continuation reproduced serial native
logits bitwise. All seven free-running chats matched the flash-enabled
Q4_K_M oracle, including all 37 generated and stop IDs.

The sky prompt above produced “The sky looks blue because sunlight scatters
in the atmosphere.” BF16 produced “The sky looks blue because sunlight
scatters shorter blue wavelengths more effectively.” The difference starts
at zero-based generated position 9. Matching a quantized oracle does not
establish BF16 quality. In this fresh-process comparison with cached pages,
Q4_K_M reported 375 ms initialization, 598 ms to first token and 2,939,977,728
Metal bytes after initialization. BF16 reported 766 ms, 1,153 ms and
8,489,762,816 bytes. These readings measure allocations at startup only.

### Matched performance

Use the 2048-ID code fixture above before removing `FIXTURE_IDS`. The
longer decode run forces the first 128 IDs of the same fixture in order,
one step at a time. Both engines use identical Q4_K_M weights, L=2, one
sequence, context 4096, per-loop FP16 KV, one warmup, three timed repetitions
and the final vocabulary projection. The reference confirms Flash Attention.
The historical tables in this section use median phase times. The current
runner reports [best phase rates and active GPU clocks](#best-phase-rates-and-active-gpu-clocks)
and retains the median times for context.

The [benchmark](../scripts/dory2_reference/bench_prefill.py) reports
device-wide GPU utilization percentages to stderr before **each** native
or reference launch. On Apple Silicon it reads `Device Utilization %` from
the AGX accelerator via `ioreg`. The default is three informational samples
one second apart, outside the timed phases. A missing reading prints
`unknown`.

Pass `--max-gpu-pct 30` to require three consecutive readings at or below
30% in up to six attempts. A missing or high reading resets the streak.
The first reading can still include the previous process's final decode,
even after a pause. The script logs all readings and stops before launch
if no streak qualifies. An incomplete pair produces no timing row.
Other work can still start during a run. Test the sampler and order with
`python3 -B scripts/dory2_reference/bench_prefill_test.py`.

~~~sh
decode_ids="$(mktemp)"
cut -d, -f1-128 "$FIXTURE_IDS" > "$decode_ids"
python3 scripts/dory2_reference/bench_prefill.py "$DORY2_Q4_GGUF" "$REF" \
  --reference-flash --ids-file "$FIXTURE_IDS" --lengths 28 256 2048 --repeat 3 \
  --decode-ids-file "$decode_ids"
rm "$decode_ids"
~~~

| Prompt | Native prefill min / median ms | Reference min / median ms | Native / reference prefill tok/s | Native / reference decode tok/s |
|---:|---:|---:|---:|---:|
| 28 | 98.74 / 100.16 | 110.40 / 113.03 | 279.54 / 247.73 | 58.42 / 54.72 |
| 256 | 435.45 / 437.52 | 421.42 / 421.88 | 585.12 / 606.81 | 59.25 / 52.84 |
| 2048 | 3780.25 / 3880.60 | 3818.98 / 3832.50 | 527.75 / 534.38 | 54.73 / 50.69 |

A separate run with the original eight forced IDs gave 579.66 / 686.06
prefill and 57.31 / 53.60 decode at 2048. Both engines varied across
runs. Host idle CPU samples fell from 81–84% to 71% with browser activity.
GPU clock and temperature were unavailable. The cause of the variation
is unresolved. Native decode led at these three lengths. Prefill led only
at 28. The 1007/59 target remains open for the long code prompt.

A four-SIMD-group 64×64 tile regressed on the 256-token probe. Eight
groups maintained eight FP32 accumulator fragments per SIMD group and
improved on 64×32 in the initial probe (435 vs 449 ms). In a separate
32-step decode comparison, shared K-quant kernels took 537 ms vs 646 ms
for the custom packed implementation. Recheck on a new GPU, OS, compiler,
workload, model export or kernel revision.

### Grouped Q4_K_M prefill

At `b8ace0fb`, each GDP layer submitted six separate matrix operations.
The follow-up based on `b1668da6` schedules all six in one Metal grid.
Each threadgroup decodes one matrix tile. Only the value matrix may be
Q6_K in the supported GDP inventory. All six projections share the same
FP32 tile implementation as the single-matrix kernel. The [guarded test](../spec/dory2_quant_metal_spec.cr)
compares every output bit against separate dispatches on blocks 0 and 7,
including 96- and 288-channel tails, for 7, 13, 33 and 65 inputs.

In an initial alternating-order check on 256 code IDs and four forced
steps, the separate dispatches took 436.30 and 440.00 ms median prefill
on the outside runs. The grouped prototype took 417.41 and 417.91 ms on
the two inside runs. Each run used one warmup and three timed samples.

The integrated build repeated the [128-step comparison](#matched-performance)
above. CPU idle samples were 80.45% and 80.55% at the endpoints. The OS
reported 90% memory available at both endpoints. GPU frequency and
temperature were unavailable.

| Prompt | Native prefill min / median ms | Reference min / median ms | Native / reference prefill tok/s | Native / reference decode tok/s |
|---:|---:|---:|---:|---:|
| 28 | 84.83 / 85.64 | 110.88 / 111.98 | 326.96 / 250.04 | 59.01 / 54.91 |
| 256 | 412.60 / 412.66 | 408.72 / 410.24 | 620.36 / 624.03 | 60.28 / 53.68 |
| 2048 | 3349.83 / 3366.74 | 3233.71 / 3284.87 | 608.30 / 623.46 | 57.21 / 53.16 |

At 2048, native decode led by 7.6% and prefill trailed by 2.4%. The
reference also ran faster at 2048 than in the earlier comparison.
The entire cross-run difference cannot be attributed to grouping. The
single-token implementation was unchanged. The 1007/59 target remains
open on the 2048-token code fixture.

The optimized prefill matched all 200 ordered top-five lists against
the strict path again. The five batched oracle replays and all seven chats
reproduced the initial Q4_K_M results. The Metal and reference suite
passed all 34 examples. The CPU-only suite passed all 21. Recheck on a
different export, loop budget, device, compiler or dispatch change.

### Grouped Q4_K_M decode

The follow-up to `46c6e8f9` routes the Q4_K matrices in each GDP layer
through [one single-token grid](../src/ml/metal/kernels/dory2/gdp_q4_decode.metal).
Four adjacent output rows belong to each threadgroup. Promoted V uses the
existing Q6_K GEMV in a separate dispatch. The shared Q4_K GEMV entry point
and the Dory2 grid call the same inline function. Strict mode retains the
separate dispatches. The single-row projection test checks every output bit
on a Q4_K and a mixed GDP layer. Three real Qwen3.5 Q4_K projection checks
also passed with the shared shader.

~~~sh
scripts/run_safe.sh "$(command -v crystal)" 180 12000 spec spec/qwen35_metal_spec.cr \
  -e matmul_q4k --link-flags "$LINK"
~~~

A local A/B harness toggled only single-token grouping in two L=2
sessions. It alternated their order each token, forcing the first 272 IDs
of the code fixture after each prefix. All 544 pairs of FP32 logit rows
matched bitwise, including 16 warmup steps per prefix. After warmup the
grouped path won 241/256 wall-time pairs at 28 tokens and 239/256 at
2048. The upper median of separate / grouped time was 1.050× and 1.047×,
respectively. The integrated build passed 34 Metal and reference tests
and 21 CPU-only tests. Replaying the five Q4_K_M traces again matched
195/195 greedy IDs in both oracle modes, with 195/195 ordered top fives
for serial and 170/195 for batched. All seven Q4_K_M chats still matched.

The final release build repeated the [128-step comparison](#matched-performance).
Use the same 2048-ID code fixture, L=2, FP16 per-loop KV, Q4_K_M weights,
4096 context and flash-enabled oracle. CPU idle was 73.4% and 79.44% at
the endpoints. System-wide free memory was 91% at both endpoints.

| Prompt | Native prefill min / median ms | Reference min / median ms | Native / reference prefill tok/s | Native / reference decode tok/s |
|---:|---:|---:|---:|---:|
| 28 | 87.26 / 87.34 | 113.15 / 113.35 | 320.60 / 247.02 | 59.50 / 52.49 |
| 256 | 412.47 / 413.42 | 407.85 / 409.17 | 619.22 / 625.65 | 62.42 / 53.66 |
| 2048 | 3345.22 / 3345.85 | 2984.68 / 2985.00 | 612.10 / 686.10 | 58.50 / 53.17 |

The native build led decode by 10–16% in these tests. At 2048, the native
prefill rate was 10.8% below the oracle. Absolute rates varied between
runs. The 1007/59 target remains open on this fixture. Repeat both the full
comparison and the single-row checks if the shared arithmetic, group sizes,
projection shapes, compiler, hardware, loop count or weights change.

### Sharing GDP work across state rows

Starting from `740efe00`, the [GDP prefill kernel](../src/ml/metal/kernels/dory2/gdp_prefill.metal)
shares Q, K, decay and beta across eight rows when keys have 64 elements
and each value head contains a multiple of eight rows. The single-row
specialization handles all other supported shapes. Each row keeps its
original FP32 reduction order. The [differential](../spec/dory2_gdp_prefill_spec.cr)
compares every bit of outputs, history and state with the fused single-token
kernel from nonzero state, then decodes one more token. It covers a case
where the total row count is divisible by eight but individual heads are not.

On M2 Max, two release builds ran the 2048-ID code fixture with L=2,
Q4_K_M, 256-token commands and eight forced successors. With one warmup
and three timed repetitions per build, median prefill fell from 3344.46
to 3136.41 ms (612.36 to 652.98 tok/s). Eight rows also outperformed
two, four and sixteen in the 256-ID screening run. Remeasure on a
different GPU or after changes to the compiler or head dimensions.

### FP32 staging in K-quant GEMM

The [K-quant tile](../src/ml/metal/kernels/dory2/quant_prefill.metal) now
loads activations after storing the decoded weights. Both threadgroup
memory barriers remain. Within a SIMD group the fragment loads feed the
matrix operations directly, without three extra execution barriers.
On the same M2 Max and code fixture, an ABBA probe at 256 tokens with
eight-row GDP took 386.35–386.85 ms before and 380.28–380.97 ms after
the change (two timed samples per arm per order). All logits matched
bitwise after prefill and both forced successors. Separate tests check
strided writes and dequantized dot products through 256 rows.

A trial with both operands rounded to FP16 changed the logit rows by
up to 0.000701 relative L2 against the prior FP32 tiled path. This alone
exceeds the 0.0005 error budget used for comparison with serial execution.
The greedy token stayed the same. That variant was excluded. Two banks
of threadgroup memory also lost to the single-bank tile at 1024 tokens
on M2 Max. Repeat the numerical and timing probes after any tile change.

### Larger prompt commands on Q4_K_M

The [session](../src/ml/models/dory2/metal/session.cr) keeps the input
limit at 4096 tokens including the continuation. At this stage each command
bound up to 1024 Int32 IDs (4096 inline bytes). A 2048-ID prompt took two
commands instead of eight. The one-token path still uses GEMV. Larger
commands leave KV indexing, per-loop state and the final vocabulary
projection unchanged. The [session test](../spec/dory2_session_spec.cr)
checks the tail, next token, scratch reuse on reset and release on close.

Scratch starts at eight rows and grows to the next power of two when
needed. A new set is allocated before retiring the previous set, between
completed commands. Shared logits stay in place for speculative checkpoints.
Including logits, the scratch sizes are 2.52 MiB at startup, 65.125 MiB at
256 rows and 259 MiB at 1024. Reset retains the largest allocation until
the session closes. A release probe reset one L=2 session between code
prefixes of 256, 512, 1024 and 2048 tokens. Including the mapped weights,
`ML::MetalBuffer.stats` reported 2.68 GiB live at startup, 2.93 GiB live
at 2048 and a 3.05 GiB peak during the 512 to 1024 resize. Closing the
session and weights returned both tracked live counts to zero. Process
footprint and driver allocations are outside these counters.

Two release builds of a local logit replay harness used the same Q4_K_M
file, L=2 and context 4096. One used the sources at `740efe00`, the other
included the GDP, K-quant staging and command changes. Both called
`Session#append` with its default chunk limit. The following checks matched
all 22,806,528 finite FP32 values bitwise in 174 full vocabulary rows.

- Use prefixes of 257, 769, 824, 1025 and 2048 IDs of the code fixture.
  Also use 3968 synthetic IDs, with zero-based ID `i` set to
  `(5743 * i + 97 + 41 * (i // 29)) % 131072`.
- Reset before each prompt. Compare the logits immediately after prefill
  and after each of the first eight code IDs appended individually. For
  the 2048-ID prompt use 128 forced successors instead of eight.

The real-weight suite passed 35 Metal and reference examples and 21
CPU-only examples. Both serial and batched oracle traces matched all
195 greedy IDs. Ordered top-five matches were 195/195 and 170/195,
respectively. All 200 optimized prefill rows including follow-ups matched
the ordered top five of the strict native path, with maximum absolute
error 0.002098 or less and worst relative L2 below 0.000131.

All seven free-running Q4_K_M chats matched the flash-enabled oracle
and the earlier native build, including all 37 generated and stop IDs.
The [BF16 comparison](#numerical-checks) still applies.

The [128-step comparison](#matched-performance) ran twice on M2 Max.
Series A used ascending prompt lengths. Series B reversed the lengths
after extending the tail guard to nonmultiple manual limits such as
`--chunk 257`. Both series used the same default schedule. Both ran
native first at 28 and 2048, and the reference first at 256.

| Run | Prompt | Native prefill min / median ms | Reference min / median ms | Native / reference prefill tok/s | Native / reference decode tok/s |
|:---|---:|---:|---:|---:|---:|
| A | 28 | 85.06 / 85.70 | 115.18 / 149.03 | 326.74 / 187.88 | 57.82 / 40.12 |
| A | 256 | 438.70 / 626.19 | 529.85 / 648.23 | 408.82 / 394.92 | 50.04 / 42.63 |
| A | 2048 | 3887.70 / 3893.47 | 3972.09 / 4027.57 | 526.01 / 508.50 | 53.05 / 49.31 |
| B | 2048 | 2990.67 / 3007.87 | 2984.87 / 2985.47 | 680.88 / 685.99 | 57.82 / 53.38 |
| B | 256 | 380.34 / 380.99 | 407.12 / 407.66 | 671.94 / 627.97 | 62.18 / 53.37 |
| B | 28 | 83.62 / 83.84 | 111.96 / 113.31 | 333.97 / 247.11 | 60.42 / 53.72 |

At 2048 tokens, native prefill led by 3.4% in A and trailed by 0.7%
in B. Both engines slowed in A, with substantial spread at 256 tokens.
CPU idle at the endpoints was 88.67% / 86.10% in A and 86.82% / 87.29%
in B. Free memory was 91% throughout those samples. GPU clocks and
temperature were unavailable. The cause of the variation remains open.
Native decode led in both series. Neither established 1007/59 on the
long prompt. Repeat after any change to command sizes, kernels, weights,
loop count, compiler or device.

A separate run compared release builds before and after all three changes
(`78fa1481`, `248ad4ab` and larger commands). Use the same 2048 prompt IDs
with the benchmark's default eight forced successors, one warmup and
three timed samples per process. Run the processes in the order shown.

| Build | Prefill min / median ms | Median tok/s |
|---|---:|---:|
| `740efe00` | 3784.30 / 3879.31 | 527.93 |
| Updated | 3466.64 / 3472.59 | 589.76 |
| Flash-enabled reference | 3289.44 / 3774.41 | 542.60 |
| Updated | 3103.49 / 3395.70 | 603.12 |
| `740efe00` | 3476.11 / 3724.98 | 549.80 |

Native throughput increased 11.7% in the first pair and 9.7% in the
reverse pair. CPU idle fell from 88.23% to 79.53% and free memory
remained at 91% at the endpoints. The reference varied considerably
within its three samples. This run supports a native improvement while
leaving the ranking against llama.cpp on long inputs unresolved.

### Paired activation fragments in K-quant GEMM

Starting from `0c0f3f50`, the [64×64 tile](../src/ml/metal/kernels/dory2/quant_prefill.metal)
stages each 32-element activation slice as two 16-wide panels. Each pair
of adjacent 8×8 matrix loads shares a panel. Smaller tiles keep pitch 8.
The 16 KiB threadgroup allocation, FP32 operands, accumulation order and
single-token path are unchanged. Increasing the weight pitch, doubling
the K step to 64 to unpack both Q4 nibbles at once, and dividing the
same output among four SIMD groups all lost on the 256-ID screen.

A local release harness switched only the four 64×64 pipelines in one
L=2 session. It reset before each 2048-ID code prompt and compared all
logits after prefill and two forced tokens. All bits matched. With one
warmup and three timed samples per arm, median prefill on M2 Max went
from 2793.96 to 2727.38 ms in the first pair and from 2998.89 to 2930.01 ms
in the reverse pair. Throughput rose 2.4% in each pair despite the drift.

The [GPU test](../spec/dory2_quant_metal_spec.cr) checks all six GDP
projections at 131 tokens against 16-token windows and a three-token
tail. Deliberately swapping the two halves of each wide panel failed
at the first output. The two release builds also repeated the
[logit replay](#larger-prompt-commands-on-q4_k_m) above, adding prefixes
of 65, 95, 96, 127, 129 and 193 IDs. All 29,884,416 finite FP32 values
in 228 vocabulary rows matched the original build bitwise. This compares
native Q4_K_M implementations. The [BF16 differences](#numerical-checks)
remain. Remeasure after changes to the kernel, model, toolchain or GPU.

### Word unpacking for Q4_K and Q6_K prefill

The [GEMM shader](../src/ml/metal/kernels/dory2/quant_prefill.metal)
after `793bbe7e` reads a triplet of scale bytes shared by Q4_K sub-blocks
`p` and `p+4`. It shifts one 32-bit word and masks all four nibbles before
expanding them to FP32. The 144-byte Q4_K block preserves word alignment.
For Q6_K, every second 210-byte block starts two bytes off a word boundary.
A packed pair of 16-bit values forms each word in registers. The FP32
scale, minimum, multiply and accumulation order stay the same. This needs
no repacking or extra weight allocation.

The [real-weight test](../spec/dory2_quant_metal_spec.cr) projects 512
unit vectors through a Q4_K and a Q6_K matrix. It checks all 512 codes
on five channels per matrix against the CPU dequantizer, including
both Q4 nibbles and the misaligned Q6 block. Clearing one high bit in
one byte of the Q6 mask failed this check. The combined change matched
the 228 original logit rows above byte for byte. To repeat the comparison
on the [2048-ID fixture](#held-out-code-prompt), keep `FIXTURE_IDS` and
use the release link flags from the [tests](#replay-and-regression).
The [replay tool](../scripts/dory2_reference/replay_logits.cr) hashes
the concatenated FP32 rows in native byte order. Omit the last argument
to establish a baseline on another device or compiler.

~~~sh
scripts/run_safe.sh "$(command -v crystal)" 180 10000 build \
  scripts/dory2_reference/replay_logits.cr --release --link-flags "$LINK" \
  -o build/dory2_replay_logits
scripts/run_safe.sh build/dory2_replay_logits 180 16384 "$DORY2_Q4_GGUF" "$FIXTURE_IDS" \
  72acf38a75fd585d56b4221652e15296865f89bb51d8335f02331f06986584ea
~~~

The local pipeline comparison repeated the ABBA test with two timed
samples per arm at 2048 tokens. Against `0c0f3f50`, both changes together
raised median throughput from 732.60 to 776.15 tok/s in the first pair
and from 709.27 to 758.40 tok/s in reverse order (+5.9% and +6.9%).
Each arm used one warmup and two forced successors. These timings isolate
the four 64×64 pipelines. Use the following separate CLI measurements to
compare engines with the full 128-token continuation.

On M2 Max, repeat each length twice in the [matched benchmark](#matched-performance).
This runs native then llama.cpp, then llama.cpp then native. For the
second length, generate the code fixture with `.first(3968)` in place
of `.first(2048)`. Its first 2048 IDs are identical. Its full compact JSON
SHA-256 is `9cb3ed856ad0183d5ec5b19b00640f8a5ecb233b158e3f7d82046b6f010f4b40`.
With the 3968-ID file in `FIXTURE_IDS`, run the following commands.

~~~sh
decode_ids="$(mktemp)"
cut -d, -f1-128 "$FIXTURE_IDS" > "$decode_ids"
for n in 2048 3968; do
  python3 scripts/dory2_reference/bench_prefill.py "$DORY2_Q4_GGUF" "$REF" \
    --reference-flash --ids-file "$FIXTURE_IDS" --lengths "$n" "$n" \
    --warmup 1 --repeat 3 --decode-ids-file "$decode_ids"
done
rm "$decode_ids"
~~~

| First engine | Prompt | Native prefill min / median ms | Reference min / median ms | Native / reference prefill tok/s | Native / reference decode tok/s |
|:---|---:|---:|---:|---:|---:|
| Native | 2048 | 3364.23 / 3458.65 | 3795.03 / 3828.26 | 592.14 / 534.97 | 54.73 / 51.13 |
| Reference | 2048 | 3113.41 / 3128.48 | 3624.91 / 3702.93 | 654.63 / 553.08 | 57.09 / 51.23 |
| Native | 3968 | 5225.56 / 5542.34 | 6634.35 / 7098.34 | 715.94 / 559.00 | 54.71 / 51.44 |
| Reference | 3968 | 6539.25 / 6557.81 | 7347.09 / 7359.35 | 605.08 / 539.18 | 53.10 / 50.23 |

Native prefill led by 10.7–18.4% at 2048 IDs and 12.2–28.1% at 3968.
Native decode led by 5.7–11.4%. The long-prompt 1007/59 target remains
open. Both engines varied between series, especially at 3968. CPU idle
at the endpoints was 88.48% / 89.42% at 2048 and 90.10% / 88.39% at
3968. Free memory was 91% in all four samples. GPU clocks and temperature
were unavailable. This comparison covers these prompts, the pinned
flash-enabled reference and this M2 Max. Recheck after changing the
model, loop count, GPU, compiler or either engine.

The [regression suite](#replay-and-regression) passed 35 Metal and reference
examples and 21 CPU-only examples. Batched llama.cpp traces still matched
195/195 greedy IDs and 170/195 ordered top fives. Optimized native prefill
matched 200/200 ordered top fives against strict native execution, with
max absolute error 0.002098 or less and worst relative L2 below 0.000131.
All seven free-running chats reproduced all 37 generated and stop IDs from
the flash-enabled Q4_K_M reference.

A separate release replay compared the real 3968-ID code prefix with
`0c0f3f50`. It checked the last prefill row and each of the same 128
forced successors through position 4096. All 16,908,288 finite logits
matched byte for byte. This is in addition to the synthetic 3968-ID
case in the replay tool.

Three Q6_K GEMV experiments used packed words, packed input loads or
four-code masks in a separate four-session replay at 2048 IDs. After
16 warmup steps, rotating the execution order on each forced token gave
57.64–57.75 tok/s versus 57.81 for the existing kernel over 128 steps.
All logits matched bitwise. The single-token kernels remain unchanged.

### Whole-graph GPU profile

The standalone [profiler](../scripts/dory2_reference/profile_graph.cr)
uses a small [Metal counter bridge](../scripts/dory2_reference/profile_graph.mm)
shared by the standalone diagnostics. It runs the L=2 session with
the [code fixture](#held-out-code-prompt) and forces the first 32 IDs again
after prefill. It warms up, runs an ordinary control, then repeats the same
forward pass with [stage timestamps](https://developer.apple.com/documentation/metal/sampling-gpu-data-into-counter-sample-buffers)
around every dispatch. The profiler resolves outstanding samples after a
completion wait. On split decode the suffix wait covers both commands on
the ordered queue. The subsequent prefix status check has no new samples.
Every vocabulary row must be finite and bitwise equal to the control.

Use the release link flags from [replay and regression](#replay-and-regression).

~~~sh
xcrun clang++ -std=c++17 -fobjc-arc -O2 -Wall -Wextra -c \
  scripts/dory2_reference/profile_graph.mm -o build/dory2_counters.o
scripts/run_safe.sh "$(command -v crystal)" 180 10000 build \
  scripts/dory2_reference/profile_graph.cr --release \
  --link-flags "$LINK $PWD/build/dory2_counters.o" -o build/dory2_profile
scripts/run_safe.sh build/dory2_profile 180 16384 "$DORY2_Q4_GGUF" "$FIXTURE_IDS" 2048 32
~~~

On M2 Max at `25e3199e`, all 33 rows matched. There were 1746 dispatches
across two prefill commands and 867 per decode step. The table gives
percentages of **summed pass durations in GPU ticks**. It groups shared
matrix kernels by the weight actually bound at slot zero. The grouped
GDP dispatch includes all its projections, with a separate Q6_K V GEMV
when required. Attention includes Q/K/V, KV writes and output projection.

| Stage | Prefill 2048 | Decode 32 |
|:---|---:|---:|
| FFN up and down projections | 44.68% | 30.61% |
| ReLU² | 0.68% | 0.75% |
| GDP input projections | 27.64% | 18.10% |
| GDP convolution, normalization, updates and postprocessing | 10.32% | 10.99% |
| GDP output projection | 5.83% | 5.04% |
| Attention | 6.29% | 11.38% |
| Loop adapter projections and multiplication | 2.22% | 8.18% |
| RMSNorm and modulation | 0.50% | 5.92% |
| Vocabulary projection and argmax | 0.04% | 5.27% |
| Embedding, residuals and remaining loop operations | 1.80% | 3.77% |

Separate compute passes perturb scheduling and can overlap. Wall time
rose from 2604.21 to 2682.73 ms for prefill and from 552.98 to 840.87 ms
for decode. Small dispatches are especially sensitive. Use this breakdown
to choose experiments and the ordinary release CLI to measure speed.
The tool requires serial dispatches, one pipeline selection per dispatch
and stage counter support. Update the encoder hooks if the graph adds
binding or dispatch methods. Reprofile after kernel, GPU or model changes.

### FFN projection and ReLU²

On the Q4_K 64×64 prefill path the up projection now writes each FP32
accumulator tile to the existing threadgroup scratch. After a barrier,
threads clamp and square four channels at a time during the final store.
This removes 33 dispatches and a logical 3.09 GiB of device-buffer reads
and writes per 1024-token L=2 chunk. Actual DRAM traffic depends on the
cache. Short chunks below 64 tokens, other weight types and strict mode
retain the separate activation.

An M2 Max experiment alternated the execution order of a control and
a prototype on the same [code fixture](#held-out-code-prompt), with one
warmup pair. The median paired wall-time ratio (control over fused) was
1.0030 at 1024 tokens (6/6 wins) and 1.0035 at 2048 (8/8). The last
prompt logits and two forced successors matched bitwise in each pair.
A four-way run with down projection variants was noisier, with a ratio
of 0.9996 for up alone and 0.9973 for down plus residual. Directly
modifying SIMD matrix elements lost all ten 1024-token pairs. Combining
both operations with their respective decode GEMVs also lost time
(59.83 versus 60.43 tok/s over 160 interleaved steps). These results
support a small prefill optimization specific to this device.

The [Metal test](../spec/dory2_quant_metal_spec.cr) compares all output
bits with the separate projection and activation and checks guards on
both sides at 1, 63, 64, 65, 131 and 256 rows. Removing the square from
a test build failed at 64 rows. The release [replay](#replay-and-regression)
matched all 228 vocabulary rows from `25e3199e`.

### Modulated RMSNorm and combined measurements

The [normalization kernel](../src/ml/metal/kernels/dory2/decoder.metal)
applies the loop's per-channel gamma and beta after multiplying the
normalized activation by the FP32 weight. Conditioned layers and the
second loop entry use the same operation. Strict mode and BF16 still run
two passes. The inverse RMS reduction is shared, including its 256-thread
order and epsilon. The [test](../spec/dory2_quant_metal_spec.cr) compares
every output bit on one and 65 rows, checks the output guards and rejects
a short beta vector. A separate FP64 calculation checks five channels
on every row, including one with very small activations. Swapping the
coefficients or multiplying the shared epsilon by ten failed the test.

With both fusions active, the [profiler](#whole-graph-gpu-profile)
observed 1554 dispatches instead of 1746 at 2048 IDs. That removes 66
activations and 126 modulations. Each decode step used 804 dispatches
instead of 867. All 33 sampled vocabulary rows matched the ordinary run.
FFN projections including the activation still took 45.08% of summed
prefill pass durations. Grouped GDP input projections took another
27.89%. Reducing the dispatch count alone has limited impact here.

One warmed, uninstrumented control took 2640.83 ms for 2048 IDs
and 521.31 ms for 32 decode steps (775.51 and 61.38 tok/s). Background
GPU utilization was not recorded at launch. This short control cannot
establish sustained throughput for the 128-step benchmark.

An initial experiment on conditioned layers alternated two L=2 sessions
at every forced token, discarding the first 16 steps for timing. After
1024 prompt tokens, the fused kernel won 135/192 pairs and raised the
aggregate decode rate from 60.34 to 60.87 tok/s. At 3968 it won 79/112
pairs (54.58 to 55.03 tok/s). Every compared vocabulary row matched.
Combining the adapter projections with their multiplication and addition
reduced the 1024-token result to 60.44 tok/s. The adapter remains separate.

The [release replay](#word-unpacking-for-q4_k-and-q6_k-prefill)
matched the 228-row digest. A separate 3968-ID code prompt with 128
forced successors also matched the older native build at every output
through context position 4096 (129 rows, 16,908,288 finite logits).
At L=1 through L=4, both BF16 and Q4_K_M reproduced their respective
`25e3199e` outputs bitwise on 48 rows each. This check used prefixes of
1, 65 and 257 IDs in normal mode and 5 IDs in strict mode, each followed
by two forced tokens.

The batched llama.cpp Q4_K_M traces agreed on 195/195 greedy IDs and
170/195 ordered top fives. Across the five traces the worst absolute logit
difference was 0.40784 or less, the largest relative L2 was 0.01113 or
less and the smallest reference top-two gap was 0.02495 rounded. Fast
native versus strict native matched 200/200 ordered top fives, with
max absolute error below 0.002098 and relative L2 below 0.000131.
The flash-enabled oracle and native build agreed on all 37 generated
and stop IDs across seven free-running chats. These checks measure
the change within Q4_K_M. The [differences from BF16](#numerical-checks)
remain.

### GPU load before matched launches

The M2 Max ran the [matched benchmark](#matched-performance) on release
`0b79f09c` with the [3968-ID code fixture](#word-unpacking-for-q4_k-and-q6_k-prefill),
the pinned llama.cpp build with Flash Attention and identical Q4_K_M
weights. Each process ran one warmup and three timed repetitions. The
rates below use the median wall time for each phase. Decode forces 128
tokens, reaching position 4096 in the longer case.

~~~sh
decode_ids="$(mktemp)"
cut -d, -f1-128 "$FIXTURE_IDS" > "$decode_ids"
for n in 3968 2048; do
  python3 scripts/dory2_reference/bench_prefill.py "$DORY2_Q4_GGUF" "$REF" \
    --reference-flash --ids-file "$FIXTURE_IDS" --lengths "$n" "$n" \
    --warmup 1 --repeat 3 --decode-ids-file "$decode_ids" --max-gpu-pct 30
done
rm "$decode_ids"
~~~

Each cell lists native first and reference second, regardless of launch
order. The GPU column includes all readings, even the first busy reading
after the previous process exited. Only the final three readings determine
whether the next process may start.

| Prompt | First engine | GPU % before launch | Prefill tok/s | Decode tok/s |
|---:|:---|:---|---:|---:|
| 3968 | Native | 3,0,0 / 98,0,0,1 | 741.28 / 570.72 | 55.49 / 52.43 |
| 3968 | Reference | 99,5,0,0 / 99,0,0,0 | 523.60 / 507.58 | 48.30 / 49.58 |
| 2048 | Native | 99,0,0,0 / 98,0,0,0 | 500.92 / 359.96 | 50.98 / 40.09 |
| 2048 | Reference | 99,0,0,0 / 99,0,0,0 | 398.08 / 359.39 | 44.52 / 39.34 |

Native prefill led in these four pairs by 3.2–39.2%. Decode led in three
pairs and trailed by 2.6% when the reference ran first at 3968. An earlier
single pair at 2048 with GPU readings of 1,0,0 / 3,0,0 reached 789.92 /
674.51 tok/s prefill and 59.52 / 53.39 tok/s decode. Its initial sampler
stopped before the next pair on readings of 97,0,0. The table uses the
consecutive-reading rule above for both orders and lengths.

The final three GPU readings ranged from 0% to 5% across all eight
launches in the table. macOS reported a fair thermal state during the
series. Neither the launch readings nor the thermal state establish the
cause of the variation. This comparison includes all differences between
engines. The [isolated FFN](#ffn-projection-and-relu²) and
[normalization](#modulated-rmsnorm-and-combined-measurements) experiments
estimate the much smaller incremental gains. Sustained 1007/59 remains
open. Repeat the matched runs after changing the workload, either engine,
the GPU or the toolchain.

### Paired K fragments in FFN and GDP prefill

The [64×64 tile](../src/ml/metal/kernels/dory2/quant_prefill.metal)
uses each 16-wide activation panel for two consecutive matrix operations
on the same FP32 accumulator. Q4_K keeps the weight fragments live and
streams activations. Q6_K reverses those roles. Using the Q4_K schedule
for both formats slowed grouped GDP with a Q6_K V projection by about
3% at 1024 tokens. The shorter tiles still consume one fragment at a
time. The packing, shared memory footprint, K order and epilogues are
unchanged.

On M2 Max a local release harness replaced just the five 64×64 pipelines
in one process, comparing against `c7d84178`. It alternated the order
within each pair after warmup and checked all output bits and guards.
Each timing covers one projection at 1024 tokens, averaged over three
dispatches in one Metal command buffer. The ratios are medians of the
12 paired control times divided by candidate times. The two time columns
are separate medians. The initial GPU readings were 92, 0, 0, 0 percent.

| Projection | Block | Control ms | Paired K ms | Ratio | Faster pairs |
|:---|---:|---:|---:|---:|---:|
| FFN up with ReLU² | 1 | 8.717 | 8.591 | 1.0126 | 12/12 |
| FFN down, Q6_K | 1 | 9.321 | 9.253 | 1.0090 | 12/12 |
| Grouped GDP, Q4_K V | 7 | 10.639 | 10.420 | 1.0203 | 12/12 |
| Grouped GDP, Q6_K V | 0 | 10.768 | 10.549 | 1.0215 | 12/12 |
| GDP output | 0 | 2.267 | 2.247 | 1.0098 | 10/12 |

On the [2048-ID code prompt](#word-unpacking-for-q4_k-and-q6_k-prefill),
six alternating pairs of full L=2 prefills gave a median paired speedup
of 1.23%, with five wins. Initial GPU readings were 97, 0, 0, 0 percent.
Both arms slowed during the series. Candidate throughput ranged from
705.82 to 801.42 tok/s. All vocabulary logits after prefill and each of
two forced steps matched bit for bit.

The [projection tests](../spec/dory2_quant_metal_spec.cr) use 16-row
windows as an independent schedule for 131-row FFN up, both FFN down
formats and both grouped GDP formats. Reusing the first Q6_K weight
fragment in the second multiply failed at the first output. The
[release replay](#word-unpacking-for-q4_k-and-q6_k-prefill) retained all
228 logit rows. The 3968-ID prompt and its first 128 IDs as forced
successors retained all 129 rows through position 4096. These results
apply to the local Q4_K_M model. Repeat after changing the shader, model,
compiler or GPU.

### Packed Q4_K codes in FFN and GDP decode

The [Dory2 entry points](../src/ml/metal/kernels/dory2/gdp_q4_decode.metal)
select a [packed dot product](../src/ml/metal/kernels/shared/gemm_q4k.metal)
for standalone and grouped single-token Q4_K projections. Each lane
reads two eight-byte windows per row and block. Each mask extracts
fields from two 16-bit words at once. The four FP32 sums, compensation
factors and SIMD reduction keep their original order. Dory2 checks
16-byte alignment for each bound weight. The 144-byte block stride,
16-byte header and offsets `32 * iq + 8 * ir` and `+64` preserve the
eight-byte alignment of both loads. Strict Dory2 and other models keep
the original scalar masks. Two packed Q6_K variants lost all ten
FFN down pairs each, so the Q6_K decode kernel stays unchanged.

On M2 Max a release harness substituted only the Q4_K GEMV pipelines
in the same process with the same weights as `baaf6094`. Each isolated
test rotated four layers through 64 dispatches per command buffer.
The table gives the median control-to-candidate GPU time ratios for
two series of 12 pairs each. The GDP row with Q6_K V includes a
separate, unchanged V projection. GDP output varied between series.

| Single-token projection | First series | Second series |
|:---|---:|---:|
| FFN up | 1.0192 | 1.0279 |
| FFN down, Q4_K | 1.0158 | 1.0287 |
| Grouped GDP, Q4_K V | 1.0488 | 1.0485 |
| Grouped GDP, Q6_K V | 1.0157 | 1.0171 |
| GDP output | 0.9950 | 1.0383 |

The full L=2 graph used a 257-token code prefix and then forced IDs
at zero-based offsets 65 through 128 of the same fixture. After one
warmup per arm, execution order alternated across eight pairs. The
candidate won seven pairs with a median paired speedup of 2.94% for
64 single-token appends, excluding logit readback. All 65 vocabulary
rows matched bitwise. GPU readings before launch were 88, 0, 0, 2
percent. This comparison isolates the decode change.

The [projection tests](../spec/dory2_quant_metal_spec.cr) compare
single-token FFN and grouped GDP outputs against strict scalar masks.
Clearing one low bit of a packed mask failed at the first FFN down
output of block 36. The release build retained both replay digests
above, covering 228 and 129 rows respectively. In seven free-running
chats all 37 generated and stop IDs matched the flash-enabled Q4_K_M
reference. These results preserve the [existing BF16 comparison](#numerical-checks).

The [whole-graph profiler](#whole-graph-gpu-profile) verified all 33
rows at 2048 + 32 tokens. FFN and GDP matrix projections accounted for
79.18% of summed prefill pass ticks and 53.61% of decode pass ticks.
The Q6_K FFN down projection alone used 18.25% and 14.86%, respectively.
These shares describe the instrumented graph. Recheck both the profile
and ordinary release performance after changing the GPU, toolchain,
weights or kernels.

### Best phase rates and active GPU clocks

The [matched runner](../scripts/dory2_reference/bench_prefill.py) selects
the lowest warm wall time for each engine and phase separately. A tie
selects the first repetition. It excludes warmup and model loading.
The rates and prefill speedup in the numeric table use those minima.
Median times are retained as a measure of variability. Each `# best`
line on stderr identifies the zero-based repetition.

Rebuild both runners before using `--gpu-clock`. The optional
[observer](../scripts/dory2_reference/gpu_clock.py) requires existing
noninteractive access to `sudo -n /usr/bin/powermetrics`.
Only the observer invokes sudo. It requests GPU power samples every
100 ms. Both benchmark runners use `CLOCK_MONOTONIC_RAW` for all three
phase boundaries. The observer timestamps delivery of each complete
plist on the same clock and uses the reported elapsed time for the
interval. It excludes intervals crossing a boundary or within 25 ms
of one. MHz is the mean GPU frequency weighted by active time across
the retained intervals. The measurement is device-wide and delivery
latency limits precision. `coverage` is the fraction of the phase
covered by these intervals. Short or sparse phases report `unknown`.

For peak comparisons, combine `--gpu-clock` with `--min-gpu-mhz`. The
runner checks the active-time-weighted MHz of **each phase of each
repetition** before ranking. A phase with insufficient coverage or a
clock below the floor is excluded. A good decode can still qualify
when prefill in the same repetition ran at a lower clock, and vice
versa. Only eligible times enter the minima, rates, speedup and
diagnostic medians. Each winner reports `eligible=kept/total`. If any
phase has no qualifying repetition, the runner exits with an error
and omits the comparison row for that length. Without a floor, clock
reporting covers only the fastest phase of each series.

Choose the floor for the GPU under test. The example uses 1370 MHz,
about 98% of the 1398 MHz maximum observed on this M2 Max. Check
utilization before launch as well. A quiet device can still be throttled.

~~~sh
decode_ids="$(mktemp)"
cut -d, -f1-128 "$FIXTURE_IDS" > "$decode_ids"
python3 -B scripts/dory2_reference/bench_prefill.py "$DORY2_Q4_GGUF" "$REF" \
  --reference-flash --ids-file "$FIXTURE_IDS" --lengths 2048 3968 3968 2048 \
  --warmup 1 --repeat 3 --decode-ids-file "$decode_ids" \
  --max-gpu-pct 30 --gpu-clock --min-gpu-mhz 1370
rm "$decode_ids"
~~~

The next two tables are historical runs without a clock floor. See
[Q6_K FFN down](#q6_k-ffn-down-on-m2-max) for peak comparisons at
1370 MHz or above.

The M2 Max ran the two orders in separate invocations with the same
Q4_K_M weights, L=2, the [code fixture](#word-unpacking-for-q4_k-and-q6_k-prefill)
and 128 forced tokens. The reference confirmed Flash Attention. Each
row gives the best of three measured repetitions per engine after one
warmup. Entries are **tok/s at active MHz**. The GPU column lists
device utilization before launch, native first, reference second.

| Prompt | First engine | GPU % before launch | Native prefill | llama.cpp prefill | Native decode | llama.cpp decode |
|---:|:---|:---|---:|---:|---:|---:|
| 2048 | Native | 0,0,1 / 0,1,0 | 800.51 at 1390.4 | 680.50 at 1382.8 | 61.79 at 1397.9 | 54.72 at 1397.8 |
| 3968 | Reference | 0,0,0 / 0,14,0 | 749.89 at 1329.8 | 637.43 at 1342.9 | 56.97 at 1397.4 | 53.39 at 1390.1 |
| 3968 | Native | 0,0,0 / 0,0,5 | 547.37 at 973.1 | 473.79 at 938.9 | 54.48 at 1211.7 | 47.82 at 1089.2 |
| 2048 | Reference | 5,6,0 / 2,0,0 | 468.72 at 806.7 | 378.62 at 758.3 | 49.65 at 959.2 | 43.36 at 919.6 |

The first native 2048-token prefill won on repetition 1 and decode
on repetition 0. Their clock intervals covered 96.9% and 94.8% of
the respective phases. Coverage across the table was 92.5–97.6%.
GPU utilization reached 100% in both series. macOS reported nominal
and fair thermal states. The second series ran at lower active clocks
despite quiet preflight readings. Both engines slowed down. Use the
recorded frequencies when interpreting these rates. These best times
include all differences between engines and do not establish sustained
throughput. Native exceeded 59 tok/s at 2048 tokens. Neither length
reached 1007 tok/s prefill.

A separate control compared the runtime and kernels at `c7d84178`
with those at `b992b25b`. Both used the same timestamped CLI. The
matched runner compared the two native builds at 2048 + 128 tokens,
three measured repetitions per order after warmup. In this table the
optimized build is listed first in the GPU column.

| Prompt | First build | GPU % before launch | Optimized prefill | Control prefill | Optimized decode | Control decode |
|---:|:---|:---|---:|---:|---:|---:|
| 2048 | Optimized | 0,0,0 / 0,0,0 | 717.53 at 1235.7 | 781.64 at 1371.6 | 59.73 at 1345.3 | 60.41 at 1373.0 |
| 2048 | Control | 96,0,0,0 / 0,0,0 | 799.13 at 1385.2 | 781.88 at 1372.0 | 60.01 at 1386.3 | 59.47 at 1384.2 |

Across these six timed repetitions per build the fastest optimized
prefill led by 2.21%. Its best decode trailed by 0.66%, despite the
gain in the [64-step paired experiment](#packed-q4_k-codes-in-ffn-and-gdp-decode).
The decode gain did not reproduce consistently in this longer test.
The frequency difference in the first pair also limits attribution.
Recheck after changing the GPU, workload, compiler or either engine.

### Q6_K FFN down on M2 Max

The [prefill kernel](../src/ml/metal/kernels/dory2/quant_prefill.metal)
loads FP32 activation fragments directly from device memory for full
64-token tiles of the 12288-wide Q6_K projection. That leaves all 16 KiB
of threadgroup memory for a 64×64 weight panel. Each thread unpacks the
16 values governed by one signed scale. Centering six-bit codes in FP32
is exact. The accumulator still visits the same eight-wide K fragments
in order. A partial final tile uses the original 32-wide step and
replicates valid input rows. Staging both operands at K=64 and expanding
the weight panel to K=128 both lost to the original kernel in screening.

For [single-token FFN down](../src/ml/models/dory2/metal/ops.cr), the
[packed GEMV](../src/ml/metal/kernels/shared/gemm_q56k.metal) loads four
pairs of signed scales with a two-byte-aligned read. Each lane selects
the low or high byte of all four pairs. This preserves the 210-byte
GGUF block stride and the original FP32 reduction. Strict mode keeps
the scalar scale loads.

A local release harness alternated pipelines in one process against
`12ed14c1`. Each repetition timed one Metal command buffer. The table
shows the best mean GPU time per dispatch for each variant, with the
active MHz measured over that repetition's submit-to-completion window.
The prefill case used block 1. Decode rotated blocks 1, 3, 6 and 8.
Both series started at 0,0,0 percent device utilization. The comparisons
below use only phase winners at or above 1370 MHz, about 98% of the
observed 1398 MHz maximum on this M2 Max.

| Projection | Dispatches per repeat | Control at MHz | Candidate at MHz | Throughput gain |
|:---|---:|---:|---:|---:|
| 1024-token prefill | 105 | 9.1870 ms at 1398.0 | 8.4526 ms at 1397.1 | 8.69% |
| Single-token decode | 9056 | 99.038 µs at 1398.0 | 98.226 µs at 1394.5 | 0.83% |

The [projection checks](../spec/dory2_quant_metal_spec.cr) compare
every output bit against narrow prefill or strict decode, including
64 and 131 tokens. A one-hot probe checks the last two Q6_K blocks
against CPU dequantization on five channels with a padded output pitch.
Reusing the first activation fragment in the second multiply failed at
the first output of the 64-token case. Always selecting the low scale
byte failed at the first output of the single-token case.

The shared scalar entry point also ran against its previous source on
the output head and grouped GDP projections. Outputs and guard regions
matched bit for bit. Best head times were 0.9234 ms at 1393.9 MHz
versus 0.9253 ms at 1394.0 MHz before the change. Best grouped times
were 99.948 µs at 1396.0 MHz versus 99.724 µs at 1397.0 MHz.

For the full L=2 graph, the [matched runner](../scripts/dory2_reference/bench_prefill.py)
measured the same Q4_K_M [code fixture](#word-unpacking-for-q4_k-and-q6_k-prefill)
with its first 128 IDs as forced continuation. Each engine ran in a
fresh process with one warmup and three timed repetitions. The control
was rebuilt from `12ed14c1`. Rows are in launch order, with at least
20 seconds between processes at 2048 and 30 seconds at 3968. Each rate
is the best tok/s for its phase followed by the active GPU MHz for that
repetition. All twelve fastest phases cleared the clock floor. Clock
samples covered 90.1–97.0% of the winning phase windows. Utilization
reached 100% during the runs.

| Prompt | Engine | GPU % before launch | Prefill at MHz | Decode at MHz |
|---:|:---|:---|---:|---:|
| 2048 | Native | 0,0,0 | 812.25 at 1385.5 | 60.87 at 1397.7 |
| 2048 | Control | 0,0,0 | 802.32 at 1390.7 | 62.29 at 1397.9 |
| 2048 | llama.cpp Flash | 0,4,4 | 683.92 at 1379.4 | 54.97 at 1398.0 |
| 3968 | Control | 0,0,0 | 772.59 at 1374.2 | 56.70 at 1395.9 |
| 3968 | Native | 0,0,0 | 791.91 at 1388.3 | 56.92 at 1397.1 |
| 3968 | llama.cpp Flash | 0,0,7 | 677.10 at 1384.0 | 53.54 at 1398.0 |

Native prefill gained 1.24% and 2.50% over the control. The 3968-token
winner also ran at a 1.03% higher clock. Decode fell 2.28% at 2048 and
rose 0.39% at 3968. A separate within-process test changed only the
FFN down GEMV pipeline and used the same 2048-token prefill in both arms.
It reset state before each run, alternated order and compared the full
prefill and final decode logit rows bit for bit. The best 128-step rates
were 61.55 tok/s at 1398.0 MHz with packed scales and 60.42 tok/s at
1397.7 MHz with scalar loads. The process-level results do not establish
a consistent decode improvement. Recheck these measurements after a
change to the GPU, compiler, weights, prompt or runtime.

The clock-filtered runner repeated the 2048 + 128 comparison on
`4806c37e` with a 1370 MHz floor. All three native repetitions qualified
in both phases. Native prefill peaked on repetition 0 at 814.07 tok/s
and 1388.6 MHz, decode on repetition 2 at 60.50 tok/s and 1397.9 MHz.
For llama.cpp Flash, two prefill and three decode repetitions qualified.
Its best rates were 688.91 tok/s at 1387.6 MHz and 53.51 tok/s at
1398.0 MHz. Utilization readings before launch were 0,0,0 percent for
native and 97,0,0,0 for the reference. A separate 2000 MHz negative
control on the same GPU rejected the first prefill series and produced
no comparison row.

Reversing the 2048 + 128 native comparison put `12ed14c1` first and
`4806c37e` second, with 20 seconds between processes. Preflight readings
were 4,0,0 and 0,0,0 percent respectively. For each build one of three
prefills and all three decodes qualified. At effectively equal clocks
the new prefill gained 1.52% and decode fell 0.34%.

| Build | Best prefill tok/s at MHz | Best decode tok/s at MHz |
|:---|---:|---:|
| Control | 802.01 at 1390.1 | 61.32 at 1397.9 |
| Native | 814.22 at 1390.0 | 61.11 at 1397.8 |

The [release replay](#word-unpacking-for-q4_k-and-q6_k-prefill) matched
all 228 FP32 logit rows against the previous native Q4_K_M digest.
The real 3968-token prefix plus 128 forced steps matched all 129 rows
through position 4096. The seven free-running chats matched all 37
generated and stop IDs from llama.cpp Flash. These checks cover a fixed
quantization and fixture set. BF16 remains the separate quality reference.

The [graph profiler](../scripts/dory2_reference/profile_graph.cr) on
2048 + 32 tokens matched the unsampled run on all 33 rows. Q6_K FFN down
accounted for 17.18% of summed prefill pass ticks and 15.14% of decode
ticks. FFN up took 22.31% of prefill ticks and the two grouped GDP
projection variants together took 27.89%. The sampled graph separates
dispatches and serves only to locate costs.

### Direct activation loads for FFN up and GDP on M2 Max

The [quantized prefill kernel](../src/ml/metal/kernels/dory2/quant_prefill.metal)
extends the 64-wide K step to fused Q4_K FFN up, all six grouped GDP
projections and standalone Q4_K projections of shape 3072 × 3072. The
latter include GDP output and matching attention matrices. The grouped
grid retains the original V/K/Q offsets and supports both Q4_K and Q6_K
V weights. Decode, strict mode, BF16 and the GGUF layout are unchanged.

For each complete 64-token tile, the SIMD groups keep a pair of FP32
activation fragments live while streaming the corresponding weight
fragments from the 16 KiB threadgroup tile. Each thread decodes 16
consecutive weights within one scale group. Every accumulator visits K
in the original order. A partial token tile still stages both operands
and replicates valid rows. The 96- and 288-channel outputs keep their
masked stores even on full token tiles.

The [projection tests](../spec/dory2_quant_metal_spec.cr) compare full
tiles and tails with windows of at most 16 tokens. A 17-token remainder
splits into 15 and 2 so that both windows use GEMM. A 16+1 split would
switch the last row to GEMV and change the reduction order. The tests
also check padded GDP output strides against CPU dequantization using
the last two packed blocks. In a separate fault injection, reading
the first activation fragment twice caused a mismatch at the first
output of FFN up, both grouped GDP variants and GDP output on a
64-token input.

On the [code fixture](#word-unpacking-for-q4_k-and-q6_k-prefill), the
release replay retained the previous Q4_K_M digest for 228 FP32 logit
rows. The 3968-token prefix followed by 128 forced steps retained all
129 rows through position 4096. Seven greedy chats matched all 37
generated and stop IDs from llama.cpp Flash. These results cover the
fixed Q4_K_M weights and inputs. BF16 remains the quality reference.

The [matched runner](#best-phase-rates-and-active-gpu-clocks) ran L=2
with the same weights and 128 forced IDs. The control was rebuilt from
`6a3f07c5`. Each process ran one warmup and three timed repetitions.
Each entry gives the fastest qualifying phase in tok/s, its active
GPU MHz and the number of eligible repetitions at or above 1370 MHz.
During this series background rendering was active. The launch ceiling
was 45% and device utilization reached 100% during inference. Compare
within this series, separately from runs on a quiet GPU.

| Prompt | Engine | GPU % before launch | Prefill at MHz (eligible) | Decode at MHz (eligible) |
|---:|:---|:---|---:|---:|
| 2048 | Control | 0,38,35 | 752.60 at 1391.3 (2/3) | 57.79 at 1397.9 (3/3) |
| 2048 | Native | 36,35,35 | 767.94 at 1384.6 (1/3) | 57.29 at 1391.5 (3/3) |
| 2048 | llama.cpp Flash | 34,34,35 | 636.07 at 1383.9 (2/3) | 51.57 at 1398.0 (2/3) |

At 2048, prefill rose 2.04% over the control and 20.73% over llama.cpp.
Decode fell 0.87% against the control and exceeded llama.cpp by 11.09%.
Only one native prefill qualified. The decode kernels are unchanged.

Two continuous 3968-token series had no qualifying native prefill,
including one with nominal thermal status. For a separate comparison,
local copies of all three benchmark runners waited 14 seconds before
each measured repetition, after warmup and before resetting state.
The waits fall outside the timer. The launch ceiling was 30% and the
same 1370 MHz floor applied independently to prefill and decode.

| Prompt | Engine | GPU % before launch | Prefill at MHz (eligible) | Decode at MHz (eligible) |
|---:|:---|:---|---:|---:|
| 2048 | Native | 0,18,20 | 799.28 at 1371.6 (3/3) | 59.60 at 1396.7 (3/3) |
| 2048 | Control | 0,0,18 | 782.73 at 1387.6 (3/3) | 59.52 at 1397.5 (3/3) |
| 2048 | llama.cpp Flash | 0,21,21 | 669.65 at 1386.6 (3/3) | 52.80 at 1397.9 (3/3) |
| 3968 | Native | 26,0,22 | 795.81 at 1389.7 (3/3) | 56.70 at 1397.9 (3/3) |
| 3968 | Control | 0,26,23 | 758.23 at 1385.1 (3/3) | 55.35 at 1397.8 (3/3) |
| 3968 | llama.cpp Flash | 27,24,27 | 658.83 at 1384.7 (3/3) | 52.85 at 1398.0 (3/3) |

At 2048, native prefill gained 2.11% over the control at a 1.15%
lower GPU clock. It exceeded llama.cpp by 19.36% for prefill and
12.88% for decode. At 3968, prefill gained 4.96% over the control at a 0.33%
higher GPU clock. The native lead over llama.cpp was 20.79% for
prefill and 7.28% for decode. Differences in decode against the control
give an indication of run-to-run variation under background load.

A later series used the unmodified release runners with a 10% launch
ceiling and no waits between repetitions. The same warmup, three
repetitions, 128 forced IDs and clock filter applied. The launch
readings include any failed samples before three consecutive passes.

| Prompt | Engine | GPU % before launch | Prefill at MHz (eligible) | Decode at MHz (eligible) |
|---:|:---|:---|---:|---:|
| 2048 | Native | 0,0,0 | 837.61 at 1383.1 (3/3) | 62.15 at 1397.5 (3/3) |
| 2048 | Control | 0,6,12,0,0,0 | 806.42 at 1382.5 (1/3) | 59.93 at 1375.9 (2/3) |
| 2048 | llama.cpp Flash | 0,0,0 | 684.95 at 1376.8 (3/3) | 54.75 at 1397.8 (3/3) |
| 3968 | Native | 0,0,0 | 815.14 at 1384.0 (3/3) | 57.07 at 1397.7 (3/3) |
| 3968 | Control | 0,0,0 | 790.31 at 1385.4 (3/3) | 57.05 at 1397.8 (3/3) |
| 3968 | llama.cpp Flash | 0,0,0 | 677.83 at 1383.8 (3/3) | 55.89 at 1398.0 (3/3) |

Here the best 2048-token prefill gained 3.87% over the control at
nearly identical active clocks. Native led llama.cpp by 22.29% for
prefill and 13.52% for decode. Reaching 1007 tokens/s would require
cutting the 2445 ms prefill by another 411 ms, or 16.8%.

At 3968 the new projections improved prefill by 3.14% over the
control. Decode differed by only 0.02 tokens/s. Native led llama.cpp
by 20.26% for prefill and 2.11% for decode. Hitting 59 tokens/s at
this length would require saving 0.57 ms per decode step.

The [profiler](#whole-graph-gpu-profile) matched all 33 unsampled rows
at 2048 + 32. FFN up took 21.56% of summed prefill pass ticks, the two
grouped GDP variants took 27.49% together and GDP output took 5.47%.
Recheck these shares and timings after changing the GPU, background
workload, model, compiler or kernel revision.

### Q4_K down, GDP recurrence and split attention on M2 Max

[FFN down](../src/ml/metal/kernels/dory2/quant_prefill.metal) now uses
direct FP32 activation loads for full 64-token tiles in both Q4_K and Q6_K.
A separate Q4_K pipeline keeps the 12288-wide loop out of the 3072-wide
GDP output pipeline. Combining them raised the best GDP output time from
2.066 to 2.124 ms for 1024 tokens near 1398 MHz. With separate
pipelines the best GDP output times were 2.064 ms for the control and
2.065 ms for the candidate near 1398 MHz. Q4_K down fell from 8.997 ms
at 1395.65 MHz to 8.280 ms at 1397.45 MHz. Each timed batch rotated
through four layers. The last partial tile still stages activations
and masks stores.

The [eight-row GDP kernel](../src/ml/metal/kernels/dory2/gdp_prefill.metal)
loads all 24 values for a token in separate lanes and evaluates the three
gates in parallel. It broadcasts them in step order. The three state
updates and FP32 reductions remain sequential. In a 352-dispatch probe
with 1024 tokens per dispatch, elapsed time fell from 1113.10 to 932.58 ms
at 1398 MHz. Persistent state and output matched bit for bit.

[Split attention](../src/ml/metal/kernels/dory2/decoder.metal) reads
four K/V pairs ahead while advancing the running softmax one score at
a time. For a finite score and a running maximum, one exponential is
exactly one and the other is `exp(-abs(peak - score))`. The initial
maximum is negative infinity, so the first score replaces it with a
zero weight on the previous accumulator. The partition boundaries,
merge order and KV format stay fixed. At position 3968 the best time
per split and merge fell from 0.2182 to 0.0915 ms at 1398 MHz.
These isolated probes exclude the rest of the graph.

The [release replay](#word-unpacking-for-q4_k-and-q6_k-prefill) retained
both Q4_K_M digests across 357 rows (46,792,704 FP32 logits), including
the last position at 4096. Seven greedy chats matched all 37 generated
and stop IDs from llama.cpp Flash. BF16 remains the quality reference.
Separate fault injections repeated the first K fragment, the first
GDP value step or the first V in each group of four attention keys.
The differential checks rejected each on the first affected row.

The [matched runner](#best-phase-rates-and-active-gpu-clocks) used the
same code prompt, local Q4_K_M weights, L=2, 128 forced IDs, one warmup
and three measured repetitions. Each entry is the best qualifying rate
in tokens/s and the active GPU MHz for that phase. The floor was 1370 MHz
with the standard coverage filter. Before each launch, three consecutive
device utilization readings had to stay at or below 10%. Utilization
reached 100% during inference. The release binaries ran without pauses
between repetitions. Processes were separated by 35 seconds at 3968 and
23 seconds at 2048. The control was the previous release at `d6ffe765`.

| Prompt | Engine | GPU % before launch | Prefill at MHz (eligible) | Decode at MHz (eligible) |
|---:|:---|:---|---:|---:|
| 2048 | Control | 0,0,0 | 837.56 at 1383.1 (3/3) | 60.06 at 1397.7 (3/3) |
| 2048 | Native | 0,0,0 | 854.63 at 1384.2 (3/3) | 62.95 at 1397.7 (3/3) |
| 2048 | llama.cpp Flash | 0,0,0 | 686.97 at 1378.2 (3/3) | 53.61 at 1398.0 (3/3) |
| 3968 | Native | 0,0,0 | 831.63 at 1384.9 (3/3) | 61.31 at 1397.7 (3/3) |
| 3968 | Control | 0,0,0 | 815.63 at 1383.3 (3/3) | 56.70 at 1397.7 (3/3) |
| 3968 | llama.cpp Flash | 0,0,0 | 678.07 at 1382.1 (3/3) | 52.56 at 1398.0 (3/3) |

At 2048 the native rates increased by 2.04% for prefill and 4.81%
for decode over the control. They exceeded llama.cpp Flash by 24.41%
and 17.42%. The 1007 tokens/s prefill target requires saving another
363 ms (15.1%) at this length and 831 ms (17.4%) at 3968.

At 3968 the native prefill rate rose 1.96% over the control and decode
rose 8.13%, saving 1.33 ms per token at the same active GPU clock.
The lead over llama.cpp Flash in this series was 22.65% for prefill
and 16.65% for decode. The earlier 55.89 tokens/s llama.cpp result
shows that the size of the decode lead varies between series.

The [profile](#whole-graph-gpu-profile) at 2048 + 32 matched all 33
control rows. FFN up and down accounted for 45.35% of summed prefill
pass ticks, grouped GDP projections for 27.82% and GDP recurrence for
7.37%. Split attention used 3.24% of summed decode ticks. These shares
depend on the model, prompt, MSL compiler, GPU and background load.

### Windowed GDP gates and tiled K/V prefill on M2 Max

The [eight-row GDP kernel](../src/ml/metal/kernels/dory2/gdp_prefill.metal)
assigns one token to each SIMD lane for the decay and three gates.
These coefficients depend only on the inputs and are computed in windows
of 32 tokens before the state updates. Each token reads its coefficients
by SIMD broadcast. The three updates, reductions and token order stay
fixed. The first eight lanes write adjacent output rows together.
A partial window reads only valid tokens. The single-row fallback
continues to compute coefficients one token at a time.

[Prefill attention](../src/ml/metal/kernels/dory2/attention_prefill.metal)
keeps K and V in the cache's existing half format in threadgroup memory.
Staging uses 8 KiB per group, down from 16 KiB. The load transposes K
and arranges both matrices in contiguous 8×8 tiles. Each tile widens to
FP32 in registers before the matrix product. Softmax, the causal mask
and FP32 accumulation order are unchanged.

The isolated probes used 1024 tokens and selected the fastest of three
measured batches per kernel, rotating order. All winners ran at 1398 MHz.

| Probe | Control | Native | Time saved |
|:---|---:|---:|---:|
| GDP recurrence, 400 dispatches including commit and wait | 1059.73 ms | 856.31 ms | 19.20% |
| Attention, 1024 cached tokens, GPU time per dispatch | 3.750 ms | 3.339 ms | 10.97% |
| Attention, 3072 cached tokens, GPU time per dispatch | 8.543 ms | 7.554 ms | 11.58% |

The GDP probe compared nonzero state and output bit for bit. Attention
matched all output bits with 0, 33 and 3072 cached tokens. Separate
fault injections reused the first window of coefficients, swapped
adjacent GDP rows or swapped adjacent V tiles. The comparisons rejected
all three faults.

A separate FFN probe expanded a 3072 × 12288 weight matrix to a 144 MiB
FP32 tile buffer before timing. Even with expansion excluded, FFN up
took 8.690 ms at 1397.8 MHz versus 7.981 ms at 1396.7 MHz for packed
Q4_K. Down took 10.522 ms at 1391.0 MHz versus 8.721 ms at 1397.2 MHz
for packed Q6_K. Both production paths keep their packed weights.

The [release replay](../scripts/dory2_reference/replay_logits.cr) accepts
two fixture lengths. The [2048-ID check](#word-unpacking-for-q4_k-and-q6_k-prefill)
retains its 228 rows, including the synthetic 3968-token case. With the
[3968-ID code fixture](#word-unpacking-for-q4_k-and-q6_k-prefill), replay
uses the full prompt and forces its first 128 IDs as a continuation.
The digest includes the last prompt row and every subsequent row through
position 4096. Build the replay tool as above, then run

~~~sh
scripts/run_safe.sh build/dory2_replay_logits 180 16384 "$DORY2_Q4_GGUF" "$FIXTURE_3968_IDS" \
  52b8f72521a33dac04c896e93a3a112a4a9945af20b2cf8a2984b6b9a65105f2
~~~

Both Q4_K_M digests matched the previous release across 357 rows
(46,792,704 FP32 logits). Seven greedy chats matched all 37 generated
and stop IDs from llama.cpp Flash. BF16 remains the quality reference.

The [matched series](#best-phase-rates-and-active-gpu-clocks) used L=2,
the same Q4_K_M file, code prompt and 128 forced IDs, with one warmup
and three measured repetitions per process. The control was `1005a4c4`.
Each process started after three GPU utilization readings of 0% against
a 10% ceiling. Utilization reached 100% during both series. Processes
were separated by 23 seconds at 2048 and 35 seconds at 3968. There
were no pauses between repetitions.

Each cell gives the best tokens/s, the active GPU MHz for that phase
and the fraction of runs meeting the 1370 MHz floor and coverage check.

| Prompt | Engine | Prefill at MHz (eligible) | Decode at MHz (eligible) |
|---:|:---|---:|---:|
| 2048 | Control | 854.13 at 1383.6 (3/3) | 63.18 at 1397.8 (3/3) |
| 2048 | Native | 868.48 at 1383.5 (3/3) | 63.50 at 1397.7 (3/3) |
| 2048 | llama.cpp Flash | 688.07 at 1380.7 (3/3) | 54.02 at 1398.0 (3/3) |
| 3968 | Native | 847.29 at 1384.7 (3/3) | 62.10 at 1397.8 (3/3) |
| 3968 | Control | 831.08 at 1383.4 (2/3) | 61.94 at 1397.6 (3/3) |
| 3968 | llama.cpp Flash | 677.99 at 1382.1 (1/3) | 52.87 at 1398.0 (3/3) |

Native prefill improved 1.68% at 2048 and 1.95% at 3968 over the control,
saving 40 and 91 ms. The leads over llama.cpp Flash were 26.22% and
24.97%. Only one llama.cpp prefill qualified at 3968. Decode kernels
were unchanged, so the small differences against the control may
reflect run-to-run variation. Reaching 1007 tokens/s requires another
324 ms (13.8%) off prefill at 2048 and 743 ms (15.9%) at 3968.

The [GPU profile](#whole-graph-gpu-profile) at 2048 + 32 reproduced
all 33 unsampled rows bit for bit. FFN up and down accounted for 46.00%
of summed prefill pass ticks, grouped GDP projections for 28.32%,
GDP recurrence for 6.14% and prefill attention for 1.73%. Recheck these
shares and rates after a change in GPU, compiler, model or background load.

### Skip unused terminal FFN rows on Metal

The last output layer of Dory 2.0 is a pointwise MLP. Once the session
has updated every recurrent state and KV cache, intermediate commands
of a fast Q4_K_M append can omit that layer. For final chunks of at
least 128 tokens divisible by 64, only the last 64 rows need the FFN
and residual. Keeping the norm and adapter at full width preserves
their original tile selection. Strict verification still requests every
row. BF16, traces, and single-token generation retain the full path.

With the same L=2 code fixture, one warmup and three measured runs of
2048 + 128 on M2 Max, best prefill increased from 868.22 tokens/s at
1383.1 MHz on `47142a8c` to 879.46 at 1383.0 MHz. Best forced decode
was 64.69 at 1397.5 MHz and 63.20 at 1397.7 MHz respectively. All
phases passed the 1370 MHz clock filter. Both release digests above
matched. The session spec also compares a 256 + 128 append and its
next decode against separately materializing both terminal outputs.
Recheck pruning if a new layer layout introduces a stateful consumer.

### Reuse Q6_K tiles across long prefill

The [Metal projection kernels](../src/ml/metal/kernels/dory2/quant_prefill.metal)
used to extract the same low and high bits and scales for every 64
prompt rows. For 768 or more rows divisible by 64, FFN down and the
V matrix of grouped GDP can share that work across the prompt rows
in one command. Each 64×64 tile holds 256 FP32 scales and 4096
signed bytes. The centered codes fit exactly in the range −32 to 31.
The GEMM still multiplies each code by its original scale in FP32
before the same matrix operations in the same K order.

The [dispatcher](../src/ml/models/dory2/metal/ops.cr) borrows the
session's 56 MiB private GDP workspace. FFN down needs 45 MiB and GDP
V needs 33.75 MiB. The serial encoder finishes each consumer before
the next pack or recurrent operation can overwrite this memory. No
additional weight allocation survives a projection. The raw GGUF
path handles short or incomplete tiles, missing or unsuitable scratch,
strict execution and decode. The quantized Metal specs compare 768 and
769 rows against narrow or separate projections, with a nonzero scratch
offset and output guards.

The 2048 + 32 [GPU profile](#whole-graph-gpu-profile) recorded 52 FFN
and 34 GDP packs, one per tiled GEMM. Together the packs accounted for
0.77% of summed prefill ticks. FFN up still took 22.31%, and the two
grouped GDP kernels took 28.27% combined. All 33 sampled rows matched
ordinary execution bit for bit. Both release digests matched the prior
Q4_K_M build across 357 full rows (46,792,704 FP32 logits), including
position 4096. Seven greedy chats matched all 37 generated and stop
IDs from llama.cpp Flash. These checks cover the same quantized weights.
BF16 remains the separate quality reference.

The [benchmark](#best-phase-rates-and-active-gpu-clocks) compares the
combined changes with `47142a8c` and llama.cpp Flash on the same M2 Max,
L=2, Q4_K_M file, code prompts and 128 forced IDs. Each process ran one
warmup followed by three consecutive measurements. After initial runs
fell below the clock floor, a short matrix probe checked active frequency
before launching each process. The probe ran outside the measurements.
Every reported process started with three 0% GPU readings. Device use
reached 100% during the series.

Cells report the fastest qualifying tokens/s for each phase, its active
GPU MHz and the number of runs passing the 1370 MHz and coverage checks.
Four processes had no eligible prefill and were rerun after a pause.

| Prompt | Engine | Prefill at MHz (eligible) | Decode at MHz (eligible) |
|---:|:---|---:|---:|
| 2048 | Control | 868.51 at 1384.5 (3/3) | 63.13 at 1397.5 (3/3) |
| 2048 | Native | 890.93 at 1378.8 (3/3) | 63.21 at 1372.5 (3/3) |
| 2048 | llama.cpp Flash | 687.07 at 1379.4 (3/3) | 53.47 at 1398.0 (3/3) |
| 3968 | Control | 840.96 at 1374.8 (2/3) | 61.81 at 1381.4 (3/3) |
| 3968 | Native | 871.74 at 1383.8 (2/3) | 61.41 at 1397.6 (3/3) |
| 3968 | llama.cpp Flash | 678.73 at 1382.8 (3/3) | 52.82 at 1398.0 (3/3) |

Against llama.cpp Flash the native lead was 29.67% for prefill and
18.21% for decode at 2048, and 28.44% and 16.26% at 3968. Prefill
improved 2.58% and 3.66% over the control, saving 59 and
167 ms at 2048 and 3968 respectively. The changes target prefill.
Decode changed by +0.12% and −0.64%, with no consistent gain.
Reaching 1007 tokens/s needs another 265 ms (11.53%) and 611 ms
(13.43%) off the respective prefill times. Refresh these comparisons
after a change of model, compiler, GPU, load or command schedule.

### Wider Q4_K_M commands and sliding GDP convolution

The [session](../src/ml/models/dory2/metal/session.cr) now processes
2048 tokens in one command and 3968 in two (2048 + 1920). The old
1024-row limit came from Metal's 4096-byte inline binding. Only the
[embedding](../src/ml/models/dory2/metal/ops.cr) needs these IDs.
Split the binding at 1024 Int32 values, advance the output by the same
number of rows and keep the rest of the graph together. A final multiple
of 64 can join the wider command. A one-row tail still runs as decode.
The context limit remains 4096 including the continuation.

The serial encoder allows GDP and attention to store their packed
11264-wide projections in the idle 12288-wide FFN allocation. Split
attention uses the GDP workspace. GDP consumes its gate before the output
projection overwrites it, and the loop update reuses the normalized
input after the layer finishes. Recheck these lifetimes before allowing
concurrent dispatches. At 2048 rows this saves 136 MiB compared with
simply doubling the former layout. Live session scratch including logits
measured 381.5 MiB, up from 259 MiB at the old default. The new layout
uses 191 MiB at 1024. Growth temporarily retains the previous allocation.

For width four, 11264 channels and at least 64 tokens, the
[GDP convolution](../src/ml/metal/kernels/dory2/gdp_prefill.metal)
keeps three preceding values and four weights in registers for up to
16 outputs per thread. The first tile reads persistent history. Later
tiles start from the preceding three input rows. All tiles finish before
the history update. A local 1024-row probe timed 2100 dispatches in
413.73 ms versus 900.56 ms for the generic kernel, both at 1398 MHz.
The [differential test](../spec/dory2_gdp_prefill_spec.cr) checks output,
state, history, buffer guards and a subsequent token across full and
partial tiles. Other shapes keep the generic kernel.

At 2048 + 32 the [profile](#whole-graph-gpu-profile) counted 823 prefill
dispatches versus 1632 at `ee02d764`, including two embedding dispatches,
26 FFN and 17 GDP packs and 34 sliding convolutions. Decode stayed at
25728 dispatches. All 33 sampled rows matched ordinary execution.
FFN up accounted for 22.84% and grouped GDP projections for 28.99% of
prefill ticks. Sliding convolution took 0.83%. The dispatch counts and
tick shares describe this profile only.

Both L=2 release digests matched the previous Q4_K_M build across
357 rows (46,792,704 FP32 logits) through position 4096. Seven greedy
chats matched all 37 generated and stop IDs from llama.cpp Flash.
The [session test](../spec/dory2_session_spec.cr) compares full logit
rows at 1088, 1344, 1920, 2048 and 2049 tokens after a three-token prefix,
then checks three continuation rows per case. A separate release replay
against `ee02d764` with a 33-token prefix matched all 40 rows across seven
L=1 and three L=4 cases, including a 2049-token prompt. These checks
establish consistency on the tested quantized inputs. BF16 remains the
independent quality reference.

The [matched benchmark](#best-phase-rates-and-active-gpu-clocks) used
the same M2 Max, L=2, local Q4_K_M GGUF, code prompt prefixes and 128
forced continuation IDs. The control was `ee02d764`. Each process ran
one warmup and three measured repetitions. Device utilization was at
most 10% for three readings before launch and reached 100% during the
series. Both initial native processes had no qualifying prefill after
the full GPU test suite. The retries followed a pause and a short
matrix probe outside the timing windows. One native decode window
at 2048 lacked sufficient clock data.

Each cell gives the fastest eligible tokens/s for that phase, active
GPU MHz and qualifying runs at or above 1370 MHz with valid coverage.

| Prompt | Engine | Prefill at MHz (eligible) | Decode at MHz (eligible) |
|---:|:---|---:|---:|
| 2048 | Control | 896.76 at 1386.6 (3/3) | 63.98 at 1397.5 (3/3) |
| 2048 | Native | 916.35 at 1383.7 (3/3) | 63.40 at 1397.9 (2/3) |
| 2048 | llama.cpp Flash | 681.03 at 1373.4 (2/3) | 53.79 at 1380.3 (3/3) |
| 3968 | Control | 872.64 at 1385.3 (3/3) | 63.52 at 1397.8 (3/3) |
| 3968 | Native | 900.64 at 1383.4 (3/3) | 61.32 at 1397.7 (3/3) |
| 3968 | llama.cpp Flash | 672.88 at 1382.0 (2/3) | 53.17 at 1397.9 (3/3) |

Prefill improved 2.19% and 3.21% over the control, saving 49 and
141 ms. Decode fell 0.89% and 3.45% in this comparison. Against
llama.cpp Flash, native prefill led by 34.55% and 33.85%, with
decode ahead by 17.87% and 15.33%. Reaching 1007 tokens/s requires
cutting another 201 ms (9.00%) and 465 ms (10.56%) from prefill.

A second 3968-token comparison reversed process order with a short
frequency probe before each launch. The native build reached 886.31
at 1385.1 MHz (2/3) and 61.96 at 1397.5 MHz (3/3). The control reached
873.56 at 1387.1 MHz (3/3) and 62.39 at 1397.7 MHz (3/3). Prefill
improved again (+1.46%). Decode trailed by 0.69%, so the size of the
decode cost is uncertain. Keep these series separate and refresh after
changes to weights, compiler, GPU, load or command scheduling.

### Reuse Q4_K weights in FFN up and grouped GDP prefill

For at least 1024 tokens in complete 64-row tiles, the
[Metal projections](../src/ml/metal/kernels/dory2/quant_prefill.metal)
unpack each Q4_K weight once per matrix and command. A 64×64 tile holds
128 FP32 scale/minimum pairs and 4096 unsigned bytes. Each byte preserves
one original four-bit code. The consumer reconstructs the FP32 weights
with the same arithmetic and visits K in the same order as before.
The GGUF file and the decode representation are unchanged.

The [serial encoder](../src/ml/models/dory2/metal/ops.cr) borrows the
idle private GDP workspace for one projection at a time. FFN up uses
45 MiB and all six Q4_K GDP matrices together use 54.14 MiB. Alpha and
beta each pad their last 32 channels by repeating the last valid row.
Only valid output channels are stored. Smaller batches, partial token
tiles and unsuitable workspaces use the original kernels. A mixed GDP
group still packs only its Q6_K V matrix. In a separate 2048-token
experiment, packing the other five matrices too increased its best
time from 18.693 ms at 1395.2 MHz to 19.313 ms at 1394.8 MHz.
Revisit the workspace lifetimes before introducing concurrent dispatches.

The M2 Max isolated comparison rotated four layers per arm, included
the pack dispatch in every invocation and checked all output bits and
guards on the first layer. Three timed repetitions followed a warmup.
Each cell gives the lowest qualifying GPU milliseconds per invocation
and its active MHz at 2048 tokens. The cutoff was 1370 MHz.

| Projection | Invocations per repetition | Original | Packed | Time saved |
|:---|---:|---:|---:|---:|
| FFN up with ReLU² | 60 | 15.861 at 1397.9 | 15.585 at 1398.0 | 1.74% |
| Six Q4_K GDP projections | 50 | 19.614 at 1397.1 | 19.467 at 1392.3 | 0.75% |

The [projection tests](../spec/dory2_quant_metal_spec.cr) compare all
output bits with separate projection and activation calls. They inspect
both ends of the private workspace and the surrounding guards. The cases
cover 960 rows, 1024 rows, a 1025-row partial tile and 1088 rows with
one channel group less storage than required.

At 2048 + 32 the [profile](#whole-graph-gpu-profile) saw 872 prefill
dispatches, up from 823 at `cd7494be`. The 32 FFN and 17 GDP Q4_K pack
dispatches took 0.252% and 0.143% of summed prefill ticks. Their matrix
kernels took 22.36% and 14.73%. The last FFN ran on a short suffix
without packing. The 17 mixed GDP projections took 14.29%. Decode
stayed at 25728 dispatches. All 33 sampled logit rows matched ordinary
execution bit for bit.

Both L=2 release replays matched the previous Q4_K_M build through
position 4096 (357 rows, 46,792,704 FP32 logits). A separate replay
with a 33-token prefix matched all 40 rows from seven L=1 and three
L=4 cases, including three continuation steps per case. Seven greedy
chats matched all 37 generated and stop IDs from llama.cpp Flash.
These comparisons test the quantized path on those inputs. BF16
remains the independent quality reference.

For decode, three separate experiments shared the 3072 input values
between the two SIMD groups in the Q4_K matrix-vector kernels. The
fastest variant staged four blocks at a time. On 56 forced steps after
a 256-token prefix, its best qualifying time was 949.72 ms at 1386.1 MHz
versus 913.87 ms at 1373.5 MHz for the existing path. This was a short
two-repetition screen. All three variants were slower and were excluded.

The [full-graph comparison](#best-phase-rates-and-active-gpu-clocks)
used the same M2 Max, L=2, Q4_K_M file, code prompt prefixes and 128
forced continuation IDs. Each process ran one warmup and three timed
repetitions. A short matrix probe ran outside the timing windows. The
last three device utilization readings before launch were at most 10%
and utilization reached 100% during the tests. One control launch at
3968 was deferred for load. The first native series at 2048 had two
prefill windows below 1370 MHz and one with insufficient coverage.
The table uses the retry. Each cell reports the best qualifying tokens/s
for that phase, active GPU MHz and qualifying count at or above 1370 MHz.

| Prompt | Engine | Prefill at MHz (eligible) | Decode at MHz (eligible) |
|---:|:---|---:|---:|
| 2048 | Control | 917.02 at 1385.3 (3/3) | 64.29 at 1398.0 (3/3) |
| 2048 | Native | 920.48 at 1385.7 (3/3) | 65.39 at 1397.9 (3/3) |
| 2048 | llama.cpp Flash | 686.48 at 1379.9 (3/3) | 54.71 at 1398.0 (3/3) |
| 3968 | Control | 900.71 at 1383.8 (3/3) | 61.91 at 1397.3 (3/3) |
| 3968 | Native | 908.13 at 1388.7 (3/3) | 61.17 at 1397.8 (3/3) |
| 3968 | llama.cpp Flash | 676.92 at 1381.6 (3/3) | 54.21 at 1397.6 (3/3) |

Prefill saved 8.39 ms (+0.38% throughput) and 36.00 ms (+0.82%)
against `cd7494be`. Decode varied by +1.73% and −1.20% with unchanged
decode kernels. Relative to llama.cpp Flash, native prefill led by
34.09% and 34.16%, and decode by 19.53% and 12.84%. Reaching 1007
tokens/s requires another 191 ms (8.59%) and 429 ms (9.82%) off
prefill at these lengths.

In an additional 2048-token run, a single process alternated the
original and packed kernels. The final prompt logits and the next two
rows matched bit for bit. With three qualifying repetitions per arm,
the original reached 919.23 tokens/s at 1389.2 MHz and packing reached
914.38 at 1386.3 MHz (−0.53%). The small gain at 2048 did not repeat.
Interleaving pairs of channels to use two-wide threadgroup stores also
lost to the single-channel packing in both isolated projection tests.

A second 3968-token comparison reversed process order. Native reached
907.02 at 1387.8 MHz (2/3) and 62.85 at 1397.9 MHz (3/3). The control
reached 881.44 at 1387.4 MHz (3/3) and 61.49 at 1397.8 MHz (3/3).
The control launch was deferred once for GPU load. A previous attempt
to run this comparison lacked a qualifying control and was excluded.
The prefill lead repeated, but the decode difference changed sign.
Alternating kernels within one process at 3968 also favored packing,
901.75 tokens/s at 1388.0 MHz (1/3) versus 888.62 at 1387.0 MHz (2/3).
The final prompt logits and both continuation rows matched. The limited
number of qualifying runs leaves the size of this gain uncertain.
Keep the series separate and recheck after changes to the shaders,
command sizes, checkpoint, compiler, host load or device.

## Greedy self-speculation experiment

The separate [decoder](../src/ml/models/dory2/metal/speculative.cr)
uses one set of weights and two fixed loop budgets. L=1 drafts up to four
IDs by default. L=4 verifies all candidate rows in one causal chunk with
a strict vocabulary reduction per row. L=2 is also available as a target.
The draft and target keep separate modulation vectors, KV, GDP matrices
and convolution history. Reusing the L=1 state as an intermediate L=4
state would change the conditioning.

Both sessions save GDP state, history and last logits in private Metal
buffers. On the first mismatch they restore these buffers, rewind KV by
position, then run only the accepted prefix and the target correction.
A known first mismatch, singleton or target stop can skip the checkpoints.
A failed round requires a new prime. This mode is greedy only and stays
out of the default CLI.

The [rollback test](../spec/dory2_speculative_spec.cr) checks rejection
at each index 0–3, full acceptance, every teacher-forced logit including
rejected suffixes, and the following decode. It also checks natural
windows 1, 2 and 4. Run it with each checkpoint.

~~~sh
scripts/build_dory2.sh
for model in "$DORY2_GGUF" "$DORY2_Q4_GGUF"; do
  DORY2_GGUF="$model" DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 150 16384 \
    spec spec/dory2_speculative_spec.cr --link-flags "$LINK"
done
ids=10,25708,1010,11,1010,10,3263,1010,88427,2342,1593,3403,10693,1058,35858,119685,1152,1138,30549,11449,11,1010,10,1503,19464,1010,12,13
scripts/run_safe.sh build/dory2_speculative 240 16384 --model "$DORY2_Q4_GGUF" \
  --loops 4 --draft-loops 1 --ids "$ids" --tokens 32 --window 4 --warmup 1 --repeat 3
~~~

On M2 Max with the local Q4_K_M file and the experimental decoder based
on `b8ace0fb`, all generated IDs and the final FP32 logit bits matched
strict serial execution. The code prompt uses the first 32 fixture IDs.
Both modes feed each emitted token back, including a stop ID. Median decode
time excludes prompt ingestion, which is also slower with two sessions.

| Target | Prompt | Emitted | Accepted / proposed | Serial ms | Speculative ms |
|---|---|---:|---:|---:|---:|
| L=4 | Unicode | 9 | 9/9 | 288.53 | 325.57 |
| L=4 | Code | 32 | 26/38 | 962.84 | 1566.94 |
| L=2 | Unicode | 9 | 9/9 | 170.50 | 226.57 |
| L=2 | Code | 32 | 26/37 | 549.10 | 1170.23 |

Even complete acceptance on this short prompt failed to amortize draft
and verification work. A future verifier needs a cheaper block evaluation
while retaining serial greedy agreement. Repeat the rejection and throughput
checks after any change to state ownership, precision or window policy.

### Target-only verification cost

Neither local Dory GGUF contains a separate MTP block. The regular
timings above use no drafter. Qwen 4's [MTP graph](../src/ml/models/qwen4/metal/mtp/draft.cr)
requires its own next-token block. Inkling 2's [DSpark drafter](../src/ml/models/inkling2/metal/dspark_weights.cr)
requires a separate compatible checkpoint.

A diagnostic on the same M2 Max and Q4_K_M file measured the existing
[strict verifier](../src/ml/models/dory2/metal/predictions.cr) at L=2.
After a 256-token code prefix, strict serial greedy execution supplied
64 consecutive IDs. The verifier replayed these known IDs in blocks of
two and four, checking every logit bit and greedy prediction against
the serial run before timing. The prefix was restored outside each
measurement. Three repetitions rotated the order after warmup.
All repetitions qualified at 1370 MHz or higher.

| Target operation | Best ms for 64 IDs | IDs/s | Active MHz |
|:---|---:|---:|---:|
| Serial append | 1217.732 | 52.56 | 1397.5 |
| Verify two | 806.771 | 79.33 | 1397.7 |
| Verify four | 659.710 | 97.01 | 1392.1 |

With perfect proposals, each four-ID check took 41.23 ms, leaving
34.88 ms per block for all other work before matching strict serial
time. These timings exclude drafting, state snapshots and rejection
recovery. They do not measure end-to-end generation. Experimental
Q4_K and Q6_K kernels sharing weights across positions preserved the
checked bits but took 827.69 ms at 1398.0 MHz for pairs and 1519.35 ms
at 1397.7 MHz for fours. Keep the existing verifier. Repeat the probe
if its kernels, strict mode, prefix, device or checkpoint change.

## Adaptive n-gram drafting

The [decoder](../src/ml/models/dory2/metal/ngram.cr) uses one target session.
It follows Inkling 2 Mini's approach of indexing the prompt and committed
IDs. The first ID of each block is already known from the target. For the
remaining rows the [policy](../src/ml/models/dory2/ngram_policy.cr) looks
for suffixes of six to eight IDs. It takes the common continuation of the
two most recent matches at the longest length with a pair, falling back to
the longest single match when no pair exists. It can extend a period of
up to four IDs. Drafts stop before either EOS and normally need at least
three extra IDs to justify a block.

The window starts at four rows. Two full-width hits grow it by two rows,
up to eight. Expensive early rejections reset the window to four and skip
drafting for 2–16 scalar steps. Only exact greedy matches are accepted.
The first differing target ID, or the bonus prediction after a full hit,
becomes the next pending ID. The final emitted token stays unconsumed,
including EOS. An empty draft takes the ordinary single-token path.

The [verifier](../src/ml/models/dory2/metal/predictions.cr) keeps the
single-token reduction order for each row, including blocks crossing the
split-attention threshold at position 128. The prompt retains its normal
prefill schedule. On rejection the decoder hides the rejected KV suffix,
restores a GPU checkpoint and advances the GDP state and convolution history
through the accepted rows using the saved layer projections. Causality lets
it reuse the accepted KV rows and final logits without rerunning the FFNs.
The [Metal tests](../spec/dory2_ngram_spec.cr) compare FP32 bits at the
attention boundary, at every rejection position in an eight-row block,
on full acceptance and after a further append. Run them on both checkpoints.

~~~sh
scripts/build_dory2.sh
for model in "$DORY2_GGUF" "$DORY2_Q4_GGUF"; do
  DORY2_GGUF="$model" DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 180 16384 \
    spec spec/dory2_ngram_spec.cr spec/dory2_ngram_policy_spec.cr --link-flags "$LINK"
done
# Keep FIXTURE_IDS from the code prompt recipe above.
ids="$(cut -d, -f1-256 "$FIXTURE_IDS")"
scripts/run_safe.sh build/dory2 120 16384 --model "$DORY2_Q4_GGUF" \
  --ngram --ids "$ids" --tokens 161 --print-ids
python3 -B scripts/dory2_reference/bench_ngram.py "$DORY2_Q4_GGUF" \
  --ids "$ids" --tokens 161 --warmup 1 --repeat 3 --max-rows 8
~~~

The [benchmark](../examples/dory2_ngram_bench.cr) runs both generators
freely, alternating order. It requires the same IDs, final logit bits and
position on every pair, including warmup. The timer excludes prompt ingestion
and the first prediction. It includes building the index, proposing, checking,
checkpointing and recovering rejected blocks. The [driver](../scripts/dory2_reference/bench_ngram.py)
requires three consecutive GPU readings at or below 10% before launch.
It selects the fastest repetition of each mode independently with a measured
active GPU clock of at least 1370 MHz, at least three complete intervals and
at least 70% timing coverage. GPU busy time is device-wide. Use
`--rest-ms 5000` to pause for five seconds before each mode, including
warmup, when clocks fall during back-to-back repetitions. The default
is zero. The pause precedes prefill and lies outside every decode timer.
It still counts against the driver's 300-second process timeout.

### Free-running generation on M2 Max

These results use the local Q4_K_M at L=2 with the default prompt path,
one warmup and three measured pairs, each with 160 decode steps after
the first ID. Code prefixes come from the same [Crystal fixture](#held-out-code-prompt).
It repeats a function with changing names and constants. The policy was
developed using this fixture. Different prefix lengths test additional
positions in the same text.

| Prompt | Greedy t/s | MHz | N-gram t/s | MHz | Accepted / proposed | Rollbacks |
|:---|---:|---:|---:|---:|---:|---:|
| Code, 128 IDs | 64.97 | 1397.9 | 93.40 | 1390.2 | 111/116 | 1 |
| Code, 256 IDs | 65.94 | 1397.9 | 92.09 | 1389.9 | 100/100 | 0 |
| Code, 512 IDs | 65.38 | 1397.7 | 88.02 | 1389.4 | 98/105 | 1 |
| Copy source, 365 IDs | 65.17 | 1397.7 | 105.95 | 1385.9 | 134/134 | 0 |
| New code, 50 IDs | 64.47 | 1397.9 | 63.43 | 1396.6 | 4/9 | 3 |
| Prose, 30 IDs | 64.63 | 1397.9 | 62.87 | 1397.7 | 1/6 | 2 |

The winning intervals had 99.6–100% GPU busy time. The new-code prompt
was added after choosing the policy to check performance on a fresh task.
The chat cases use `--chat --no-thinking`. For the copy case, join
`Copy the following source code exactly, with no commentary.`, two LF
characters and lines 1–29 of `src/ml/models/dory2/metal/ops.cr` at
`e6be3cac`, with no trailing LF. For new code use `Write a Crystal
implementation of binary search over a sorted Array(Int32). Return the first
matching index or nil. Include tests for duplicates, empty input and missing
values.` For prose use `Explain how ocean currents affect coastal climates.
Give three examples.` Obtain the prompt IDs with
`--print-ids`, then supply them to the paired benchmark.

Repetitive output can amortize block verification. Sparse matches and
early rejections can make it slower than greedy, so drafting remains
opt-in. Equality here compares modes on the same checkpoint. It does
not establish equivalence between Q4_K_M and BF16. Repeat both timing
and parity checks after changing the weights, device, reduction order,
state recovery, policy or prompts.

## First-pass drafting

Use `--first-pass` for experimental greedy generation with L=2, 3 or 4.
The default remains ordinary greedy. The CLI rejects combinations with
`--bench` or `--ngram`. Both stop IDs, 2 and 11, require a target prediction.

The [first-pass session](../src/ml/models/dory2/metal/first_pass.cr) runs
the input stack and iteration zero with the target's own loop conditioning
and per-loop caches. An independent L=1 model has different conditioning.
The session writes the input activation and recurrent state into the
verifier's [private scratch rows](#loop-scratch-and-token-handoff-on-m2-max).
For a guess it applies the second loop's entry
normalization and input mixing and skips its recurrent blocks. Each guess
conditions the next one.

For ordinary Q4_K_M inference the provisional exit skips MLPs 0, 7 and 9
(zero-based within the output stack). It keeps all six GDP blocks, the
attention block and four MLPs.
The Q6_K guess projection dispatches only the first 65,536 vocabulary
rows. A separate argmax reads exactly that prefix. Tokens outside it can
still be emitted by the target, including as a correction on the first
row. This shortcut can hurt acceptance on text with many high token IDs.
BF16 and strict sessions retain the full provisional exit.

The verifier rewinds only the provisional output GDP state and convolution
history. It resumes the actual target at iteration one on the saved rows,
including the known pending ID. It runs every remaining loop and the output
stack with scalar-compatible reductions and all 131,072 vocabulary rows.
The same 2–8 row verifier serves n-gram drafts. On the quantized path
each packed Q4_K group keeps the scalar SIMD reduction. Adjacent groups
process different tokens at the same weight rows. One dispatch handles
the Q4_K GDP projections, with a separate GEMV for Q6_K values. Strict
and BF16 verification keep their original dispatches.
Causal writes replace provisional KV entries before they can be read.
A guess of EOS shortens the draft.
The target still evaluates its input. Only the consecutive matching IDs
are accepted. The target correction or bonus ID is the next pending token.
On mismatch the [shared rollback path](../src/ml/models/dory2/metal/draft.cr)
restores the complete checkpoint, replays the accepted GDP inputs and hides
the rejected KV suffix. The input stack and first iteration run once per
candidate row even on rejection.

The [policy](../src/ml/models/dory2/first_pass_policy.cr) times the first
three ordinary decode steps of each completion. It then starts with one
guess and grows the window after two full hits, up to seven guesses.
A rejection shrinks the window and triggers 2–16 ordinary steps. After
at least three draft attempts it compares their cumulative wall time per
committed token to the ordinary calibration. If this exceeds 105% of the
baseline, the rest of the completion runs ordinary greedy. The cost includes
failed guesses and early draft stops. Timing noise can change when drafting
stops. It cannot change the target acceptance rule. The benchmark option
`--fixed-window` disables calibration, backoff and the cost cutoff.

~~~sh
scripts/build_dory2.sh
scripts/run_safe.sh build/dory2 120 16384 --model "$DORY2_Q4_GGUF" \
  --first-pass --chat --no-thinking --tokens 161 --print-ids \
  --prompt 'Explain how ocean currents affect coastal climates. Give three examples.'
# Use the prompt_ids field from the command above as IDS.
python3 -B scripts/dory2_reference/bench_ngram.py "$DORY2_Q4_GGUF" \
  --ids "$IDS" --drafter first-pass --max-rows 8 --tokens 161 --warmup 1 --repeat 3
for model in "$DORY2_GGUF" "$DORY2_Q4_GGUF"; do
  DORY2_GGUF="$model" DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 240 16384 \
    spec spec/dory2_first_pass{,_policy}_spec.cr --link-flags "$LINK"
done
DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 240 16384 \
  spec spec/dory2_{quant_metal,verify_rows}_spec.cr --link-flags "$LINK"
~~~

The [Metal tests](../spec/dory2_first_pass_spec.cr) force all seven rejection
positions and a full hit, both draft stops, a split-attention crossing,
immediate reverification after rejection and deeper loop counts. The
[row tests](../spec/dory2_verify_rows_spec.cr) cover every width from
one to eight. They also inject an error after encoding a suffix, check
the submitted prefix completed, and require reset before reusing the
session. The [projection tests](../spec/dory2_quant_metal_spec.cr)
compare the draft prefix to the ordinary head and check that the rest of
the buffer is untouched. The tests compare the FP32 bits of each authorized
vocabulary row, the committed position and a subsequent scalar append. Forced guesses
are a test hook. The paired free-generation runner never supplies them.

### First-pass experiments on M2 Max

The original full-exit measurements below predate the reduced draft head
and grouped verifier. They use the local Q4_K_M checkpoint, L=2 and the
default prompt path. The prose and new-code chat prompts are
given in [the n-gram experiments](#free-running-generation-on-m2-max).
For a diagnostic, restore the target frontier before each ordinary append
and compare a single guess to its greedy successor. Across the first 64
steps of each prompt, applying only the final norm and vocabulary head to
the first recurrent state gave 0 matches on each. Feeding that state through
the full output stack gave 13 and 11. Applying the second loop's entry
transform before the output stack gave 39 and 40. The latter supplies the
drafts here. Keeping just the last 12 output blocks gave 34 and 38 matches.
Keeping the last eight gave 19 and 7. These are isolated guesses on correct
histories. Chaining guesses can reduce the match rate.

In a development run with only hit-based adaptation, the fastest eligible
free runs took 160 decode steps at 54.21 t/s (1397.9 MHz, 27/52 accepted)
on prose and 55.00 t/s (1397.5 MHz, 24/47) on new code. Their paired greedy
runs reached 63.92 (1397.7 MHz) and 63.12 (1397.7 MHz) respectively.
The measured overhead motivated the cost cutoff.

With the cost cutoff active, the paired benchmark matched every emitted
ID, final position and final FP32 logit bit on prose, new code and a
third chat prompt added after tuning. The latter used `--chat --no-thinking`
and the 48-ID prompt `Напиши короткий рассказ о смотрителе маяка, который услышал в радиоприёмнике собственный голос из будущего.`
Each timing series has three pairs in alternating order. Select the fastest
valid run in each mode independently using the same coverage and 1370 MHz
cutoff as the n-gram benchmark. A series without an eligible pair contributes
only to the parity checks.

The 160-step run uses the recipe above, including one warmup. The short
run uses `--tokens 49 --warmup 0 --repeat 3` and its first measured pair
includes lazy initialization. The first-pass rate includes calibration,
verification, recovery and ordinary steps following the cost cutoff.

| Prompt | Steps | Greedy t/s | MHz | First-pass t/s | MHz | Accepted / proposed | Rollbacks |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Prose | 160 | 64.15 | 1397.7 | 63.26 | 1397.8 | 2/4 | 1 |
| New code | 160 | 64.12 | 1398.0 | 63.22 | 1397.9 | 1/3 | 2 |
| Story | 160 | 64.74 | 1398.0 | 64.42 | 1397.8 | 2/3 | 1 |
| Prose | 48 | 63.69 | 1398.0 | 59.60 | 1388.5 | 2/4 | 1 |
| New code | 48 | 62.93 | 1397.7 | 59.69 | 1396.5 | 1/3 | 2 |
| Story | 48 | 62.73 | 1395.9 | 62.09 | 1398.0 | 2/3 | 1 |

GPU busy time was 99.8–100% in the winning 160-step intervals. All six
winning first-pass runs stopped speculating after three nonempty blocks.
Those blocks accounted for just four or five of the 160 steps per long run.
The cutoff limited the overhead. No prompt showed a throughput gain.

A second diagnostic isolated rejection cost. Generate 96 greedy decode
steps on the prose prompt, then replay the known continuation with
`verify_first_pass` using the correct next IDs as forced guesses. Keep all
first-pass, draft-exit, checkpoint and verification work. Check every
block's accepted count and next ID, final position and final logit bits.
After warmup, rotate widths 1, 2, 4 and 8 over three repetitions. Width
one uses ordinary append. With **every** guess correct, the fastest runs
at widths 2, 4 and 8 reached 62.53, 62.87 and 62.86 t/s at 1397.7, 1395.2
and 1392.0 MHz. Ordinary append reached 63.12 t/s at 1397.8 MHz. These
replays isolate the cost of the current implementation. They do not measure
free generation or establish a hardware limit.

At 80 t/s, each committed ID has a budget of 12.50 ms. The fastest
perfect-guess replay above took about 15.9 ms per ID. Improving acceptance
alone cannot close the observed 3.4 ms gap. The provisional exit runs
14 blocks and the vocabulary projection for each guess and the exact
target must still evaluate those layers on the verified activations.

As a final diagnostic, repeat the same forced replay with the provisional
exit removed. In a test subclass, replace `propose` with just the
`first_pass` command and a dummy return value overridden by the forced ID.
Keep the sequential prefix, activation saves, checkpoint copies, batched
verifier and all checks. The fastest eligible runs at widths 2, 4 and 8
reached 71.16, 77.57 and 79.57 t/s at 1379.1, 1375.7 and 1374.1 MHz.
Ordinary append reached 63.20 t/s at 1379.2 MHz in that series. Even this
replay with free, perfect guesses left no measured margin for a real
drafter at 80 t/s. Profile the sequential prefix and small-batch target
projections alongside any cheaper draft head.

Recheck these results after changing the exit, verifier, controller,
prompt, checkpoint or device. Parity is relative to ordinary greedy on
the same checkpoint.

### Small-window verification and reduced draft head on M2 Max

Use the same checkpoint, L=2, default prefill and frequency filter as
above. Speed comparisons use the fastest eligible repetition in each
series independently. Each series rotates or alternates order after one
warmup and has three measured repetitions.

For a target-only diagnostic, take the first 256 IDs of the Crystal code
fixture and generate 96 successive greedy inputs. Use a non-strict
`CheckpointSession` with context 4096. Restore the prefix outside each
timed interval. Compare `append_predictions` to scalar `append` for every
vocabulary bit and greedy ID at all 96 positions before timing. Check
every ID, final logits and position again on timed replays.

| Operation | Before (`a63b7701`) t/s | MHz | Grouped verifier t/s | MHz |
|:---|---:|---:|---:|---:|
| Scalar append | 66.64 | 1397.9 | 67.07 | 1395.6 |
| Verify 2 rows | 89.05 | 1397.3 | 92.53 | 1388.0 |
| Verify 4 rows | 105.21 | 1390.7 | 105.40 | 1374.5 |
| Verify 8 rows | 110.24 | 1387.9 | 111.28 | 1394.2 |

The largest observed difference was +3.9% on pairs. The four- and
eight-row changes were below 1%. These known-input rates exclude drafting,
checkpointing and rejection. They cannot establish free-generation speed.
The separate Q6_K grid experiment produced no qualifying paired run, so
the Q6_K verifier retains its original grid.

To screen draft heads, save the frontier before each of the first 64
ordinary steps of the prose and new-code prompts. Run the actual first
iteration and second entry transform once. For each candidate, restore
output GDP history, evaluate the selected blocks and take the argmax
over a vocabulary prefix. Restore the original frontier and advance
only with the target. This estimates single-guess matches on correct
histories. It does not predict the acceptance of a long chain.

| Output blocks | Vocabulary | Projection weights per guess | Prose matches | New-code matches |
|:---|---:|---:|---:|---:|
| Full exit | 131,072 | 894,541,824 B | 39/64 | 40/64 |
| Skip MLPs 0, 7, 9, 11, 13 | 32,768 | 420,323,328 B | 28/64 | 32/64 |
| Skip MLPs 0, 7, 9 | 65,536 | 589,602,816 B | 36/64 | 44/64 |

The byte counts sum the selected output-block matrix weights and the
active rows of the final Q6_K projection. They exclude the common first
iteration, caches and activations. They are not measured DRAM traffic.
The nine-block variant cut this sum by 53%, but on 64 freely generated
prose steps at a fixed two-row window it accepted only 18 guesses in
45 attempts. It reached 45.15 t/s at 1384.2 MHz. The full exit accepted 23 of 41
and reached 48.28 t/s at 1385.3 MHz on the same verifier. This motivated
keeping the last two MLPs and doubling the candidate vocabulary.

Compare the full and selected exits on the same grouped verifier. Hold
the window at two rows for 64 free decode steps with no cost cutoff.
Each attempt calls `verify_first_pass` with one extra row and no forced
guess. Check every generated ID, position and final logit bits against
ordinary greedy. These rates include verification and rollback, so they
reflect changes in acceptance as well as the cost of the exit.

| Prompt | Full t/s | MHz | Accepted / attempts | Eleven blocks t/s | MHz | Accepted / attempts |
|:---|---:|---:|---:|---:|---:|---:|
| Prose | 48.21 | 1398.0 | 23/41 | 49.80 | 1398.0 | 23/40 |
| New code | 49.60 | 1398.0 | 24/40 | 57.38 | 1398.0 | 28/36 |

With the selected eleven-block exit, run the paired free-generation
command above on the same three prompts with `--tokens 161`. The Russian
story was held out of head selection. In all twelve pairs including
warmup, every emitted ID, the final position and all final FP32 logit bits
matched ordinary greedy on the same Q4_K_M model.

| Prompt | Greedy t/s | MHz | Adaptive first-pass t/s | MHz | Accepted / proposed | Rollbacks |
|:---|---:|---:|---:|---:|---:|---:|
| Prose | 65.20 | 1398.0 | 64.64 | 1397.9 | 2/4 | 1 |
| New code | 65.63 | 1398.0 | 65.35 | 1398.0 | 2/3 | 1 |
| Russian story | 65.27 | 1398.0 | 64.45 | 1398.0 | 1/3 | 2 |

Winning intervals were 100% GPU busy to the reported precision. All
three winning adaptive runs stopped drafting after three nonempty blocks.
The cutoff kept the throughput close to ordinary greedy. None reached
80 t/s. The first-pass mode remains opt-in.

Repeat the 96-step perfect-guess replay above on prose with the grouped
verifier and eleven-block exit. The real proposal runs before each forced
guess. All blocks accepted the entire draft and matched the next target
ID, with matching final position and logit bits.

| Rows | Operation | t/s | MHz |
|---:|:---|---:|---:|
| 1 | Ordinary append | 63.99 | 1397.7 |
| 2 | Perfect guesses | 65.97 | 1398.0 |
| 4 | Perfect guesses | 67.63 | 1395.5 |
| 8 | Perfect guesses | 67.67 | 1391.0 |

The fastest perfect-guess replay took 14.78 ms per committed ID. Even
with all guesses correct, this implementation would need to save another
2.28 ms per ID to meet the 12.50 ms budget at 80 t/s.

In a separate matched replay, fix the width at eight and rotate three
exits over the same 96 steps. The full exit calls all 14 output blocks
and the full projection. The reduced exit calls the production proposal.
The last control runs only `first_pass` in the proposal command and
returns a dummy ID that the forced guess replaces. All three keep the
same sequential prefix, activation saves, checkpoint and grouped target.

| Provisional exit with perfect guesses | t/s | MHz | ms per committed ID |
|:---|---:|---:|---:|
| Full | 62.85 | 1392.0 | 15.91 |
| Eleven blocks | 66.18 | 1391.4 | 15.11 |
| Removed | 79.28 | 1391.2 | 12.61 |

The reduced exit saved 0.80 ms per committed ID in this comparison.
Removing it entirely saved a further 2.50 ms. Even this last control
left no measured margin for a real proposal at 80 t/s. The sequential
first pass and remaining target work need to get cheaper too. Recheck
after changing the kernels, exit, controller, prompts, checkpoint or
device. Exact agreement here is with greedy Q4_K_M on the tested inputs.

### GPU occupancy and single-row GDP on M2 Max

For a hardware counter baseline at `6ce735df`, attach Instruments to the
warmed L=2 Q4_K_M process with the Metal System Trace template and the
Metal GPU Counters instrument. Replay the same 96 successive prose inputs
in each phase. Use a separate untimed prefill and a pause between phases.
The isolated prefix runs iteration zero and saves its activations. The
two verifier phases use known inputs with `append_predictions`. The last
phase runs the real proposal head and substitutes correct guesses for all
seven candidates. It excludes the cost of rejections.

Export the `gpu-counter-info` and `gpu-counter-value` tables with
`xctrace export`. Match sample timestamps to each phase using the trace
start time. Exclude the first and last 60 ms, weight by consecutive
sample intervals below 100 µs and report the range of the four ring
means. Coverage was at least 95% in each trimmed interval. The counters
are device-wide. Profiling perturbs execution, so these intervals supply
no throughput measurements.

| Phase | Compute Occupancy | ALU Utilization | Buffer Read Limiter | Time below 5% occupancy |
|:---|---:|---:|---:|---:|
| Prefix only | 17.1–17.9% | 30.8–32.4% | 55.4–57.7% | 13.6–15.7% |
| Scalar decode | 18.7–19.5% | 32.2–33.8% | 58.1–60.3% | 11.1–13.4% |
| Verify 2 rows | 22.9–23.4% | 45.6–47.1% | 73.7–75.2% | 9.2–11.0% |
| Verify 8 rows | 28.5–28.7% | 57.4–58.2% | 88.4–88.9% | 3.1–3.7% |
| Full 8-row draft and verify, perfect guesses | 21.5–22.0% | 39.1–40.5% | 65.6–67.2% | 10.6–12.0% |

Compute Occupancy measures concurrent compute SIMD groups relative to
device capacity. A high GPU busy percentage can coexist with low occupancy.
The buffer limiter measures attempted loads relative to peak load capacity.
The external read and write bandwidth counters returned zeros throughout
these intervals, so the trace cannot establish DRAM saturation.

The scalar GDP path used to dispatch 32 threads for all Q/K heads,
followed by a barrier. The convolution now normalizes each aligned
64-element head within its own threadgroup. Repeating the ordered
sum in each lane preserves the scalar reduction order. For a 384-channel
post group, one SIMD group caches its twelve SiLU products per lane and
uses the original lane-zero reduction tree. Other layouts retain the
separate normalization or the general post kernel as needed.

The final draft token used to issue separate GDP projections because
it shared a verifier encoder with the target rows. It now gets the same
grouped Q4_K dispatch as other single-token prefixes, with Q6_K values
kept separate. In a stage-timestamp replay of 16 prose steps with forced
correct guesses and the real proposal head, the prefix dispatch count
fell from 6,552 to 5,664 at width two and from 6,090 to 5,664 at width
eight. Both widths matched the scalar IDs, final position and final
FP32 logit bits with and without instrumentation.

For a non-strict, untraced Q4_K_M single token, submit the embedding and
14 input layers while the CPU encodes the recurrent layers and exit. The
same split applies to sequential proposals. Both commands use the same
ordered queue. Wait for both before reading results or reusing storage,
including when the second command fails to encode. The last pending input
still shares its command with the batched verifier. BF16, strict mode,
traced steps and multirow prefill keep the original command boundaries.

Repeat the two scalar phases after both changes with the same inputs,
counter definitions and 60 ms trim. Time coverage exceeded 99.9% on
each ring. These rows compare two separate traces. They cannot isolate
how much of the change came from each optimization.

| Phase after changes | Compute Occupancy | ALU Utilization | Buffer Read Limiter | Time below 5% occupancy |
|:---|---:|---:|---:|---:|
| Prefix only | 17.9–18.7% | 33.1–34.7% | 58.1–60.5% | 12.5–14.6% |
| Scalar decode | 19.8–20.7% | 35.0–36.7% | 62.3–64.6% | 8.5–11.3% |

Time at exactly zero compute occupancy fell from 6.9–10.8% to 4.2–8.5%
for the prefix and from 5.3–8.6% to 2.3–5.9% for scalar decode. These
device-wide values include gaps between commands and work by other
processes. They cannot identify a count of idle physical cores.

For each ablation, save the L=2 state after the first 256 IDs of the code
fixture. Replay the next 80 greedy inputs in the same session, rotating the
order after one warmup. Check all predictions and finite FP32 vocabulary
bits before timing. Select the fastest of three wall-time repetitions
per arm with a measured active GPU clock of at least 1370 MHz. Pause
outside the timer for three seconds per arm in the GDP comparison and
four seconds in the split comparison. Background CPU load varied between
series. Compare within each series only.

| Scalar replay | Variant | t/s | MHz |
|:---|:---|---:|---:|
| GDP | Separate normalization and general post | 60.10 | 1394.2 |
| GDP | Fused normalization and specialized post | 62.30 | 1396.1 |
| Submission with both GDP changes | Single command | 67.25 | 1395.5 |
| Submission with both GDP changes | Split after six layers | 67.86 | 1377.3 |
| Submission with both GDP changes | Split after 14 layers | 68.59 | 1398.0 |

The same 80-row verifier check rejected changing Q6_K to packed code
and scale loads. Pairs fell from 81.18 t/s at 1384.1 MHz to 78.54 at
1390.0 MHz. Eight rows fell from 100.85 at 1384.5 MHz to 95.89 at
1386.4 MHz. Swapping the grid axes as well did not recover either loss.
Vectorizing Q4_K activation loads gave 88.05 t/s at 1390.0 MHz on pairs
versus 86.70 at 1380.5 MHz, with no qualifying eight-row control.
Neither experiment changes the shared projection kernels.

Against `6ce735df`, a separate release replay checked the initial
prediction and 160 greedy successors on each of the three prompts above.
All 483 Q4_K_M IDs and all 63,307,776 finite FP32 logit values matched
bit for bit, as did the final positions. A separate BF16 comparison with
the previous BF16 build matched all 17 prose rows. These are within-model
regression tests. They do not establish equivalence between quantizations.

The [whole-graph profiler](#whole-graph-gpu-profile) with 256 prompt
tokens and four decode steps matched all five vocabulary rows against
its uninstrumented control. The new scalar graph issued 770 dispatches
per step. Q6_K FFN down accounted for 16.67% of sampled decode ticks,
Q4_K FFN up for 14.33% and the grouped Q4_K GDP projection for 12.69%.
These shares include instrumentation overhead and exclude CPU work.

For free generation, repeat the paired first-pass benchmark above with
`--tokens 161 --warmup 1 --repeat 3 --max-rows 8 --rest-ms 5000`.
The first qualifying new-code series used an equivalent local five-second
pause before each reset or prime, before the option was added. The winning
160-step intervals were 100% GPU busy to the reported precision. Greedy
reached 69.25 t/s at 1397.9 MHz and adaptive drafting reached 67.28 t/s
at 1396.9 MHz. The latter accepted two of three proposals, rolled back
once and stopped drafting. All four pairs including warmup matched on
every generated ID, final position and final vocabulary bits. A later
back-to-back comparison with `6ce735df` had no qualifying greedy interval
in either build. The new prose and Russian story runs also failed the
clock filter. Those runs passed all pairing and logit checks. The absolute
speeds above do not establish a matched end-to-end gain over that revision
or reach the 80 t/s target.

### Loop scratch and token handoff on M2 Max

At L=2 the default decoder updates its hidden residual in place. Its
input activation and loop state cross the recurrent boundary in separate
private Metal buffers. KV and GDP history stay on the device. The ordinary
greedy loop reads the strict argmax ID and validity flag after each step.
The next embedding receives that ID through an inline Metal binding.
The full vocabulary stays on the device unless the caller asks for logits.

A first-pass proposal now writes the input activation and state straight
to the candidate's row in those two buffers. The provisional exit reads
the same row even after GDP recording stops. Verification resumes from
the contiguous prefix starting at row zero. No extra save or restore is
needed for those activations. A wider split-attention window can grow the
shared workspace alone without replacing any live candidate rows.

The initial loop entry now saves the original hidden value and forms
both copies of the sum in one dispatch. Later entries add the state to
the saved input directly. The last loop exit writes its computed value
to both the state and the output stack's input. These changes preserve
the FP32 expression order and remove six dispatches per ordinary L=2
step.

Replay the first 16 greedy steps of the prose prompt above with the
Q4_K_M model, L=2, 512 positions and forced matching drafts. Count
dispatches with the same per-dispatch Metal timestamps as the graph
profiler. Resolve the prefix and suffix at the suffix wait. Check all
IDs, the final position and the final FP32 vocabulary bits against
ordinary greedy, first uninstrumented and then with timestamps enabled.

| Window | Graph | All dispatches | `dory2_copy` dispatches |
|---:|:---|---:|---:|
| 2 | `23550685` | 10,264 | 144 |
| 2 | Direct verifier rows | 10,216 | 96 |
| 2 | Direct rows and fused loop boundaries | 10,128 | 8 |
| 8 | `23550685` | 8,362 | 120 |
| 8 | Direct verifier rows | 8,326 | 84 |
| 8 | Direct rows and fused loop boundaries | 8,244 | 2 |

The remaining copy preserves the last verified logit row once per
window. Metal allocation fell from 2,799,042,560 to 2,798,845,952
bytes in both runs, exactly the two eight-row FP32 activation buffers
(192 KiB). Dispatch counts and allocated bytes alone do not establish
a wall-time gain.

Two release builds compared ordinary greedy before and after these
changes against `23550685`. On new code, prose and the Russian story,
all 483 Q4_K_M predictions and 63,307,776 finite FP32 logits matched
bit for bit, with identical final positions. On prose, the first 17
BF16 predictions and their full logits also matched the older BF16
build. These checks compare each format to itself.

A separate Q4_K_M experiment at `23550685` pre-encoded the next
one-token command while the current one ran. It bound the GPU-selected
ID directly to the next embedding and waited for the stop check before
submitting. The best of three eligible 160-step repetitions after one
warmup reached 69.85 versus 70.21 t/s for ordinary greedy on new code
and 67.68 versus 67.98 on prose. All four winners ran at 1398.0 MHz
with 100% reported GPU busy time. Pauses of four seconds per arm were
outside timing. Both prompts matched IDs, positions and final FP32
logit bits. The separate early-stop check matched the continuation
after token 11. This scheduling variant stayed out of the decoder.

### Queued greedy on Metal

Use `--queued` for free-running Q4_K_M generation. The default is still
ordinary greedy. The option is exclusive with `--first-pass`, `--ngram`,
`--strict-prefill` and the teacher-forced `--bench` path.

The [queued session](../src/ml/models/dory2/metal/queued.cr) submits a
successor before the host validates the previous result. The next embedding
reads the strict, full-vocabulary argmax ID directly on the same ordered
Metal queue. Both steps still run the full target. The CPU checks every
accepted ID and validity flag. There is no separate draft model or acceptance
heuristic.

Transient activations use the existing private scratch. Only GDP state,
convolution history, the strict head and logits alternate between two banks.
The scalar GDP kernels read the previous bank and write a complete successor
without a state copy. At most one command can run past an EOS. Drain that
command and select the bank that produced EOS. The discarded KV slot lies
outside the causal prefix and is overwritten before reuse. As in ordinary
greedy, the final emitted ID has yet to be appended. An encoding, execution
or validation error drains outstanding work and requires a session reset.

Before the [sparse down cache](#grouped-gdp-and-sparse-q6_k-down-on-m2-max),
the L=2 CLI with 512 positions reported 2,773,909,504 bytes with the queue and
2,741,633,024 with ordinary greedy immediately after session creation.
The second bank cost 30.78 MiB. Short responses ending early may also
pay for a full unused step. On the pinned Q4_K_M the optional
[eight-layer cache](#aligned-ffn-up-and-gated-sparse-down-on-m2-max) adds up to
236.26 MiB per weight owner and a one-time packing pass at session setup.

~~~sh
scripts/build_dory2.sh
scripts/run_safe.sh build/dory2 120 16384 --model "$DORY2_Q4_GGUF" \
  --queued --chat --no-thinking --tokens 161 --print-ids \
  --prompt 'Explain how ocean currents affect coastal climates. Give three examples.'
# Set IDS to the prompt_ids field printed by the CLI.
python3 -B scripts/dory2_reference/bench_ngram.py "$DORY2_Q4_GGUF" \
  --ids "$IDS" --drafter queued --tokens 161 --warmup 1 --repeat 3 --rest-ms 6500
DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 150 16384 \
  spec spec/dory2_queued_spec.cr --link-flags "$LINK"
~~~

The paired benchmark uses `--drafter queued` to select the second decoder.
All draft counters are zero. It alternates order and checks every generated
ID, final position and final FP32 logit bit, including warmup. Each timer
starts after prefill and the initial prediction and includes the drain.
Use the same [prompt recipes](#free-running-generation-on-m2-max) and the
48-ID Russian story above. Rank each mode independently under the same
1370 MHz frequency and sample coverage requirements.

On M2 Max at L=2 all 18 measured intervals qualified. Each had 160
decode steps. All six winners reported 100.0% GPU busy time. The table
compares two paths in the same release build based on `38a45e98`,
using one warmup and three repetitions per mode and prompt. Pauses of
6.5 seconds before each arm were outside the timers.

| Prompt | Ordinary t/s | MHz | Queued t/s | MHz | Gain |
|:---|---:|---:|---:|---:|---:|
| New code | 67.79 | 1398.0 | 70.12 | 1398.0 | 3.4% |
| Prose | 67.87 | 1398.0 | 70.00 | 1398.0 | 3.1% |
| Russian story | 68.31 | 1398.0 | 69.44 | 1398.0 | 1.7% |

For an untimed cross-build check, save the predicted ID and full FP32
vocabulary after prefill and after each of 160 scalar appends at
`23550685`. In the new build, prefill the same IDs and call `greedy(3)`
80 times. Each call includes the pending ID and advances two rows. Read
the older logits from the spare bank and the newer logits from the current
bank after both commands complete. Across these three prompts all 483 IDs
and 63,307,776 finite FP32 values matched the Q4_K_M baseline bit for bit.
An additional 16-step prose check matched ordinary greedy at L=1, 3 and 4.

The [queue tests](../spec/dory2_queued_spec.cr) check EOS at prefill and
in both banks, append different tokens after stopping, cross position 128
and exhaust the context. They also inject an encoding failure and a head
with only NaNs. Both must drain submitted commands and require a reset.

These numbers measure the queue on the tested prompts and hardware.
They do not establish a speedup over every previous build or reach
80 t/s. Repeat the paired runs after changing the queue depth, GDP
kernels, device or checkpoint.

For a separate hardware-counter check, warm both paths, attach Instruments
and generate 96 successors of the same prose prompt at L=2 and 512
positions. Run ordinary greedy first, then queued greedy. Check all IDs,
positions and final logits. Apply the [same counter sampling procedure](#gpu-occupancy-and-single-row-gdp-on-m2-max)
including the 60 ms trim at each edge. Coverage exceeded 99.9% on each
of the four rings. This trace is separate from the timed repetitions.

| Path | Compute Occupancy | ALU Utilization | Buffer Read Limiter | Time below 5% occupancy |
|:---|---:|---:|---:|---:|
| Ordinary | 19.67–20.50% | 35.14–36.81% | 62.10–64.42% | 8.81–11.62% |
| Queued | 20.35–21.20% | 36.12–37.86% | 64.13–66.50% | 6.02–8.85% |

Within each ring, time below 5% occupancy fell by 2.67–2.86 percentage
points. Compute Occupancy rose by 0.68–0.70 points. External bandwidth
counters again returned zeros, leaving DRAM utilization unresolved.

### Four-key lookahead for short Q4_K_M attention on M2 Max

Before position 128 each query head still scans one causal prefix. The
[short kernel](../src/ml/metal/kernels/dory2/decoder.metal) loads four
K/V pairs ahead, then advances the running maximum, numerator and
denominator in the original order. It shares this loop with the existing
16-way split kernel. The short path divides the accumulator directly
and preserves the serial NaN on a positive-infinite score. There is no
partition merge for those rows. The [dispatcher](../src/ml/models/dory2/metal/ops.cr)
selects it for a single quantized row or the serial part of a verification
window. BF16, strict mode and ordinary multirow prefill keep their previous
kernels. The cache layout and split threshold are unchanged.

The [attention tests](../spec/dory2_attention_spec.cr) compare all output
bits with the original serial shader for partial and full groups of four,
tied maxima and verifier tails up to position 127. They check guard regions,
repeatability and overflow. Two local mutations repeated the first V of
each four-key group or removed the infinity check. The tests rejected both.

For a diagnostic profile, use the 50-ID code prompt, L=2 and 512 positions.
Warm up and advance 24 greedy steps one command at a time with `greedy(2)`
so a single set of Metal timestamp samples can be reused after each wait.
Each build issued 18,120 dispatches. The 216 short attention passes fell
from 4.19% to 1.69% of sampled GPU ticks. This instrumented run excludes
queue overlap and supplies no throughput numbers.

To choose the lookahead, time 96 successors on the same code prompt,
with one warmup and two measured repetitions per prototype. Rest 2.8 s
before each measured reset. At 1398 MHz the best runs reached 68.63 t/s
with serial reads, 71.03 with four keys and 70.63 with eight. The longer
comparison below uses the final four-key implementation with the shared
range helper and overflow check.

For the wall-time comparison use the [same three prompts](#free-running-generation-on-m2-max)
as the queue experiment. Compare separate release builds of `QueuedSession`
at `e3e6cfca` and with this change. Reset, append the prompt and time just
`greedy(161)`, including the final drain. Check the 161 IDs, position and
last vocabulary bits against the earlier build after every run. Use one
warmup and three measured repetitions in each process, resting five seconds
before each measured reset. Run the baseline first on code and story,
and the candidate first on prose. Select the fastest qualifying 160-step
interval independently for each build and prompt at 1370 MHz or higher.
All 18 measured intervals qualified. All six winners reported 100.0%
GPU busy time.

| Prompt | Previous t/s | MHz | Four-key t/s | MHz | Gain |
|:---|---:|---:|---:|---:|---:|
| New code | 70.16 | 1398.0 | 71.76 | 1398.0 | 2.3% |
| Prose | 69.87 | 1398.0 | 71.40 | 1398.0 | 2.2% |
| Russian story | 70.41 | 1398.0 | 71.60 | 1398.0 | 1.7% |

Repeat the untimed two-bank comparison above against `e3e6cfca`. All 483
IDs and 63,307,776 finite Q4_K_M logit values matched bit for bit.
A separate BF16 prose replay matched all 17 rows from the earlier BF16
build. These checks compare each checkpoint with itself. The timing
improvement applies to these short prompts. Prompts already at position
128 or later bypass the new kernel throughout generation.

For a separate [Metal counter capture](#gpu-occupancy-and-single-row-gdp-on-m2-max),
warm both attention kernels in the same queued session. Generate 96
successors of the prose prompt with serial reads first and four-key reads
second. Both runs matched the IDs, position and final vocabulary bits.
Coverage exceeded 99.9% on every ring after the 60 ms trim at both ends.

| Queued path | Compute Occupancy | ALU Utilization | Buffer Read Limiter | Time below 5% occupancy |
|:---|---:|---:|---:|---:|
| Serial reads | 20.28–21.12% | 36.12–37.81% | 64.03–66.38% | 6.22–9.09% |
| Four-key reads | 20.97–21.83% | 37.43–39.11% | 66.08–68.54% | 2.99–5.99% |

Time below 5% occupancy fell by 3.09–3.31 percentage points per ring.
These device-wide counters describe a single capture. They do not
establish sustained memory bandwidth or a maximum generation rate.

### Previous-bank GDP update on M2 Max

[Queued generation](#queued-greedy-on-metal) always has a distinct source
bank and no trace output. For 64 keys per head, eight key heads, 32 values
per head, 96 value heads and three updates, the [dispatcher](../src/ml/models/dory2/metal/gdp.cr)
uses a fixed-shape entry point. The [shader](../src/ml/metal/kernels/dory2/gdp.metal)
shares the row calculation with the general kernel. It runs four independent
SIMD groups per threadgroup and reads the prior bank through a const pointer.
The 3,072 state rows now use 768 threadgroups and eight buffer bindings per
dispatch. There are no scalar bindings for the dimensions or mode. Other
shapes, traces and pipelines unable to run 128 threads with 32-lane SIMD
groups retain the general dispatch.

The [GDP tests](../spec/dory2_gdp_spec.cr) compare every output, the final
history and the full FP32 state against five ordinary fused updates, starting
from nonzero state. They check the original bank after the first step and
exercise two fallback shapes, including a different key-head count at the
same state size. Replacing grouped head selection with modulo indexing in a
temporary shader caused the bitwise test to fail.

In separate stage-timestamp replays of the same 24 code steps, the 816
GDP updates took 15.06 million GPU ticks with one SIMD group per threadgroup,
11.52 million with four groups alone and 7.51 million with four groups and
fixed dimensions. Each replay validated the IDs, position and final logits
and issued 18,120 dispatches. These counters isolate the kernel under
instrumentation. They exclude normal overlap between queued steps.

Repeat the [four-key experiment](#four-key-lookahead-for-short-q4_k_m-attention-on-m2-max)
with four seconds of rest, using `4e3766d6` as the control. Each row reports
the fastest of three 160-step repetitions per build after excluding active
GPU clocks below 1370 MHz. Time includes the final drain. The control preceded
the fixed version on code and followed it on prose and story. Each winner
reported 100% GPU busy time.

| Prompt | Four-key t/s | MHz | Fixed GDP t/s | MHz | Gain |
|:---|---:|---:|---:|---:|---:|
| New code | 71.11 | 1398.00 | 74.48 | 1397.71 | 4.7% |
| Prose | 72.74 | 1386.95 | 74.63 | 1398.00 | 2.6% |
| Russian story | 72.81 | 1394.16 | 74.08 | 1384.47 | 1.7% |

In a separate replay, both banks matched all 483 IDs and 63,307,776 finite
FP32 logits from the original Q4_K_M run at `e3e6cfca`. This optimization is
specific to `--queued` and leaves BF16 and multirow prefill on their existing
paths.

### Retaining modulated RMSNorm inputs on M2 Max

The [modulated kernel](../src/ml/metal/kernels/dory2/decoder.metal) holds
twelve FP32 values per thread across the reduction. Each thread still
accumulates the same 256-strided elements in the same order. The subsequent
weight and modulation operations reuse those values. Ordinary RMSNorm
keeps its original input reads. Both kernels use the same final SIMD and
threadgroup reduction. The [projection tests](../spec/dory2_quant_metal_spec.cr)
exercise 1, 8 and 65 rows, including a low-energy row and a verifier row
dominated by its last 256 values. Dropping the last load from the sum in
a temporary shader failed the bitwise comparison with unfused modulation.

This was the third build in the [GDP comparison](#previous-bank-gdp-update-on-m2-max).
On code the order was four-key attention, fixed GDP, then fixed GDP with
cached RMSNorm inputs. Prose reversed that order. Story ran fixed GDP,
four-key attention, then both changes together. Of the 27 measured
intervals, two fell below 1370 MHz and were discarded. The table compares
the fastest qualifying runs against `de2583c4` over the same 160 steps.
All winners reported 100% GPU busy time. Gains use unrounded times.

| Prompt | Fixed GDP t/s | MHz | With cached inputs t/s | MHz | Gain |
|:---|---:|---:|---:|---:|---:|
| New code | 74.48 | 1397.71 | 74.75 | 1391.71 | 0.35% |
| Prose | 74.63 | 1398.00 | 75.09 | 1383.60 | 0.61% |
| Russian story | 74.08 | 1384.47 | 75.10 | 1383.85 | 1.38% |

The small wall-time differences can vary with run order and frequency.
In separate instrumented code replays the 1,512 modulated RMSNorm dispatches
took 16.18 million GPU ticks before and 12.61 million after the change.
All 483 Q4_K_M IDs and 63,307,776 finite logit values again matched
`e3e6cfca` bit for bit using both banks. All 17 BF16 rows matched the
earlier BF16 build separately.

For a comparison entirely beyond the short-attention path, append the
first 78 IDs generated by `e3e6cfca` to the 50-ID code prompt. Prefill
the resulting 128 IDs in each queued build and generate 160 successors
freely. Run the combined build first, with one warmup and three timed
repetitions per build and 5.1 seconds of rest before each reset. All six
intervals qualified. The best rates were **72.02 t/s** at 1398 MHz for
`e3e6cfca` and **73.97 t/s** at 1398 MHz for the combined build (+2.7%).
Both winners reported 100% GPU busy time. A separate two-bank replay
matched all 161 IDs and 21,102,592 finite logit values bitwise. This case
tests the GDP and RMSNorm changes together on one continuation.

### Parallel GDP normalization in queued generation on M2 Max

The [Qwen4 GDN kernel](../src/ml/metal/kernels/qwen4/recurrent.metal)
shares queries, keys and decay across four rows in one SIMD group.
In the [24-step code replay](#four-key-lookahead-for-short-q4_k_m_attention-on-m2-max)
the fixed GDP update at `8ea3edd8` accounted for 2.13% of sampled GPU
ticks. Using two or four rows per SIMD group in temporary builds took
7.81 or 7.42 million ticks for 816 updates, against 7.80 million for
the existing one-row implementation. The four-row experiment saved
about 0.1% of total sampled ticks. The three ordered updates stay as
they were.

The larger opportunity was the gate and normalization after the update.
The [queued post kernel](../src/ml/metal/kernels/dory2/gdp.metal) assigns
one thread to each of 384 channels, so twelve SIMD groups can compute
the gated values concurrently. After a threadgroup barrier, each SIMD
group repeats the same ordered twelve-term FP32 sum per lane and the
same shuffle tree as the original kernel. This preserves the original
reduction order without a second barrier. The [dispatcher](../src/ml/models/dory2/metal/gdp.cr)
uses this path only for the fixed previous-bank layout on a pipeline
with 32-lane SIMD groups and capacity for 384 threads.

A separate profile recorded all 816 post dispatches on the new pipeline.
Their summed time fell from 10.87 to 3.64 million GPU ticks. Both profiles
issued 18,120 dispatches. In a free-running 96-step code screen with
one warmup and two repetitions, the best rates were 72.79 t/s at
1398 MHz for `8ea3edd8` and 74.45 t/s at 1398 MHz for the post change
alone. Both winners reported 100% GPU busy time. The five-step
[bank differential](../spec/dory2_gdp_spec.cr) also runs with a nondefault
epsilon. Hardcoding the default in a temporary parallel kernel failed
at output channel zero.

### Fused FFN and mixed GDP projections for Q4_K_M decode on M2 Max

The [decoder](../src/ml/models/dory2/metal/session.cr) and the
[quantized projections](../src/ml/models/dory2/metal/ops.cr) eliminate
three kinds of separate dispatch on the single-token path.

* The single-row Q4_K FFN up kernel squares the positive part after the
  existing FP32 SIMD reduction. Multirow GEMM retains its existing tiles.
* On modulated single-row Q6_K FFN down, the owner of each output channel
  adds `(1 + gate) * delta` directly to hidden. The output is bound for
  read and write and must be disjoint from the inputs. Traces, strict
  execution, unmodulated layers and other weight formats retain the
  separate residual pass.
* In [grouped GDP](../src/ml/metal/kernels/dory2/gdp_q4_decode.metal),
  Q6_K V and the five Q4_K projections share a grid on decode and
  verifier windows up to eight tokens. Each V group owns two rows.
  The first four-row K group starts at logical row 9,216. Homogeneous
  groups use four rows throughout. Each token has its own output offsets.

The full single-row Q6_K language head also uses the existing packed
scale loads. The reduced draft head keeps its original kernel and prefix
bound. The full target still evaluates all 131,072 logits.

The [Metal tests](../spec/dory2_quant_metal_spec.cr) compare every
channel against separate strict projections, including guard regions,
both V formats and each verifier size from one through eight. Reusing
the previous token's V input in a temporary kernel failed at the first
channel of token two. Omitting the additive one in the gated residual
failed at the first channel of the nonzero hidden fixture.

The [same 24-step profile](#four-key-lookahead-for-short-q4_k_m_attention-on-m2-max)
recorded 16,440 dispatches, down from 18,120 at `8ea3edd8`. Each step
avoids 33 activation passes, 20 residual passes and 17 separate V
projections. Both sampled sessions reported 2,785,689,600 allocated
bytes. Changing Q6_K FFN down to word-wise code masks raised the time
for 624 dispatches from 62.68 to 80.16 million sampled ticks. Another
probe used aligned `float4` loads for Q4_K activations in the intermediate
GDP build. The 792 FFN up dispatches took 57.96 million ticks instead
of 54.78 million. The two GDP grids also took more ticks. Neither
experiment was retained. These diagnostics do not time free generation.

For the [free-running comparison](#four-key-lookahead-for-short-q4_k_m_attention-on-m2-max)
use the same prompts and the 128-ID continuation described above.
Compare release builds of `QueuedSession` at `8ea3edd8` and with both
the parallel post kernel and the projection changes. Use L=2, a
512-position session and one warmup per process. Time `greedy(161)`
after prefill, including the drain and excluding the initial prediction
from the 160-step count. Check IDs, position and final FP32 logits on
every run. Before each launch require three GPU readings at or below
10%. Select the fastest of three measured runs per build with active
GPU clock at least 1370 MHz. All winners reported 100% GPU busy time.
The table uses unrounded wall times for gains.

| Prompt | Baseline t/s | MHz | Combined t/s | MHz | Gain |
|:---|---:|---:|---:|---:|---:|
| New code | 74.68 | 1398.00 | 77.29 | 1398.00 | 3.49% |
| Prose | 72.94 | 1386.48 | 74.78 | 1397.26 | 2.53% |
| Russian story | 73.22 | 1398.00 | 74.87 | 1394.13 | 2.25% |
| Code continuation | 73.23 | 1398.00 | 76.09 | 1398.00 | 3.90% |

Code used 4.2 seconds of rest before each measured reset. The baseline
ran first, then an intermediate build with just the two GDP changes
(76.23 t/s at 1398 MHz), then the combined build. Incomplete pairs on
the other inputs were rerun with 6.7 seconds of rest. Story ran the
combined build first and the continuation ran it second. Prose
needed a further rerun with the combined build first and nine seconds
of rest. Both builds lost one interval below 1370 MHz on that rerun.
An earlier 77.50 t/s prose run at 1398 MHz lacked a qualifying baseline
in the same series and is excluded from the paired comparison.
These are warm, prompt-specific results. Cold shader compilation is
outside the timers. The measurements do not isolate a speedup from
either FFN kernel alone.

A separate replay read both logit banks after every two greedy steps.
All 644 IDs and 84,410,368 finite FP32 logit values matched the earlier
Q4_K_M build bitwise. The BF16 check separately matched all 17 rows
against the earlier BF16 build. Repeat both checks and the timing series
when changing weights, dispatch geometry, compiler or device.

### Q4_K scale reads and loop adapters on M2 Max

The [single-token path](../src/ml/models/dory2/metal/ops.cr) still reads
the mapped GGUF directly. Standalone [Q4_K projections](../src/ml/metal/kernels/shared/gemm_q4k.metal)
load the 12 scale bytes as three 32-bit words at block offset four.
Each lane selects its half of each word before unpacking the scales
and minima. This covers FFN up, Q4_K FFN down and GDP output. Grouped
GDP keeps the previous halfword reads. The Q6_K layout is unchanged.

The rank-256 loop adapter has one Q4_K block per up-projection row.
Only eight lanes used to process that block. The [new kernel](../src/ml/metal/kernels/dory2/gdp_q4_decode.metal)
assigns a separate row to each group of eight lanes. It shuffles each
row's partial sums into the first eight lanes of a vector reduction,
leaving the other 24 lanes zero as in the strict GEMV. This avoids
assuming a particular order of additions inside `simd_sum`. A manual
shuffle tree with distances 4, 2, 1 changed logit bits in a local test.
The down projection uses one row per SIMD group and folds in its gate.
The up projection adds directly to the normalized input. Both the
multirow path and the strict reference retain separate operations.

For one quantized row the [RMSNorm kernels](../src/ml/metal/kernels/dory2/decoder.metal)
load weights and any modulation coefficients before the reduction
barrier. They retain the same twelve FP32 terms per thread. BF16,
strict mode and multirow normalization keep their original paths.

The [24-step profile](#four-key-lookahead-for-short-q4_k_m_attention-on-m2-max)
recorded 13,464 dispatches versus 16,440 at `b999d514`. Each of the
62 adapters per step eliminates a multiply and an add dispatch. Both
profiles reported 2,785,689,600 allocated bytes. The 792 FFN up calls
took 53.87 million sampled ticks versus 57.21 million, and the 816 GDP
output projections took 19.25 million versus 20.71 million. Modulated
RMSNorm took 8.54 million versus 13.05 million. Grouped GDP and Q6_K
FFN down still account for 23.18% and 19.59% of the updated profile.
These instrumented timings do not isolate the wall-time gain of each
change.

In a separate experiment, splitting Q6_K FFN down into aligned planes
required another 526,417,920 bytes for 17 matrices. The 624 down projections
took 66.68 million sampled ticks versus 63.29 million with the original
weights. Folding the remaining 42 gated Q4_K residuals into their
projections gave 78.63 versus 78.61 t/s on new code at 1398 MHz in
an intermediate build. Neither experiment was retained.

For the [free-running comparison](#fused-ffn-and-mixed-gdp-projections-for-q4_k_m-decode-on-m2-max)
compare release builds at `b999d514` and with all three changes, using
the same four prompts, L=2 and a 512-position session. Time the 160
steps in `QueuedSession#greedy(161)` after prefill, including the drain.
The initial prediction is outside the timer. No speculative decoding
is involved. Check IDs, position and final logits on every run.

Require three consecutive GPU utilization readings at or below 10%
before launch. Run one warmup and three measured repetitions per
process. Select the fastest run for each build and prompt at an active
GPU clock of at least 1370 MHz. Rerun both arms if either has no
eligible run. Compute gains from the unrounded wall times.

| Prompt | Baseline t/s | MHz | Updated t/s | MHz | Gain |
|:---|---:|---:|---:|---:|---:|
| New code | 76.71 | 1398.00 | 81.54 | 1398.00 | 6.30% |

For the new code prompt, run the baseline first and rest five seconds
before each measured reset. All six runs qualified. The fastest runs
were repetition two for the baseline and repetition one for the
updated build. Both reported 100% GPU busy time. Cold compilation
and prefill are outside the timed interval.

The updated build reached 81.13 t/s at 1390.86 MHz on prose. The
baseline had no qualifying run in that series, so that result is
excluded from the paired comparison. The Russian story and 128-ID
code continuation also lacked a qualifying pair. Repeating all three
comparisons with ten seconds of rest between runs still produced no
qualifying pair under sustained background CPU load. The system
reported a thermal state of `fair` throughout the repeat.

A separate replay read both logit banks after every two greedy steps.
All 644 token IDs and 84,410,368 finite FP32 logit values matched the
Q4_K_M baseline bit for bit. A separate BF16 check matched all 17 rows
against the BF16 baseline. The Q4_K_M and BF16 checks each compare
builds using the same weights. For an additional Q4_K_M check with
`Session`, prefill the first 125 IDs of the continuation and trace the
last three prompt IDs followed by three generated steps. At L=1, 2,
3 and 4, all 408 captured tensors including logits and all 24 token
predictions matched the baseline bitwise.

The [Metal tests](../spec/dory2_quant_metal_spec.cr) check the adapter
against separate strict operations for two layers, one and eight rows,
and guard regions around the inputs and outputs. In temporary copies,
using only the low half of each scale word failed on the first FFN
down channel. Duplicating an octet failed the adapter comparison.
Reusing the first 256 gamma values failed at RMSNorm channel 256.
Repeat correctness and timing checks after changing the weights,
compiler, GPU or dispatch geometry.

### Grouped GDP and sparse Q6_K down on M2 Max

The [mixed GDP grid](../src/ml/metal/kernels/dory2/gdp_q4_decode.metal)
shares each 3072-wide V input across three Q6_K rows per SIMD group.
Two groups cover six rows. V uses 1,536 threadgroups and the five
Q4_K projections start at logical row 9,216. This shrinks the mixed
grid from 5,984 to 2,912 threadgroups per token. The all-Q4_K grid
still has 3,680. Gated FFN down uses four SIMD groups per threadgroup,
with one Q6_K row per group. The [shared GEMV](../src/ml/metal/kernels/shared/gemm_q56k.metal)
still takes its geometry from `MV6_NSG` and `MV6_NR0` for callers
that specialize the source.

A 16-step Q4_K_M trace with L=2 sampled 528 squared-ReLU outputs.
Start with 125 IDs of the code continuation, append the last three
one at a time, then feed back 13 predictions. Just 8.8% of the values
were nonzero, yet 99.72% of contiguous 256-value blocks contained a
nonzero. The dense GEMV splits each block into 16 windows. Each
window contains four groups of four values, spaced 32 apart. Across
the first six FFNs, 22.6% to 56.8% of the windows were active by
layer. Later layers reached over 90%. A trial skipping zeros directly
in the mapped layout took 15.50 million sampled ticks for the early
projections, above the original 14.50 million.

At `8073c99f` the first [queued session](../src/ml/models/dory2/metal/queued.cr)
prepared an optional [cache](../src/ml/models/dory2/metal/weights.cr)
for physical layers 1, 3, 6, 8, 10 and 13. It transposes the original
Q6_K bytes across 32 rows without requantizing. One allocation of
185,799,168 bytes (177.19 MiB) includes per-tile flags for nonfinite
scales. All eligible sessions sharing that weight owner can reuse it
until the weights close. The mapped GGUF remains intact. If the device
lacks space or the optional pipelines or buffer cannot be created,
the session keeps the dense path. GPU command failures propagate.

For an unpadded single row the [mask kernel](../src/ml/metal/kernels/dory2/sparse_down.metal)
borrows 128 bytes of idle GDP scratch. A SIMD group walks the active
windows in the original block order for 32 output rows. It can skip
only windows consisting entirely of positive zero. Negative zero,
nonfinite inputs and nonzero magnitudes outside [2⁻⁶⁴, 2⁶⁴] force
all blocks for that lane. A nonfinite block scale forces its block
for the whole tile. The kernel restores the original lane order
before `simd_sum`. Strict and multirow projections retain the dense
path, as do calls with unsuitable scratch.

In the 16-step trace, on average about 1,608 of the 4,608 windows per
step were active across the six selected layers. All 884,736 block
scales in those matrices were finite. Each active window reads 12
code bytes for each of 3,072 rows. That gives 59.29 MB of logical
code reads per step versus 169.87 MB for dense execution. This
estimate excludes scales, cache-line effects and scratch traffic.

The [24-step GPU profile](#four-key-lookahead-for-short-q4_k_m-attention-on-m2-max)
compared `20cd3c57` and the updated release build. Each run checked the
same predictions, position and final FP32 logits with and without
instrumentation. Splitting encoders for stage timestamps changes overlap.

| Stage | Calls | Baseline M ticks | Updated M ticks |
|:---|---:|---:|---:|
| Early Q6_K down, including masks | 144 | 14.46 | 8.46 + 0.63 |
| Gated Q6_K down | 480 | 47.67 | 49.31 |
| Mixed GDP | 408 | 41.72 | 41.64 |
| All-Q4_K GDP | 408 | 31.76 | 32.78 |

Early down used 37.2% fewer sampled ticks including the 144 additional
mask dispatches. Across all Q6_K FFN down projections the reduction
was 6.0%. In an earlier replay gated down went from 48.11 to 47.07
million ticks and mixed GDP from 41.87 to 40.94 million. The variation
limits claims about the individual grid changes. Total dispatches
rose from 13,464 to 13,608. Reported allocations increased from
2,785,165,312 to 2,970,976,256 bytes.

Repeat the [free-running comparison](#fused-ffn-and-mixed-gdp-projections-for-q4_k_m-decode-on-m2-max)
against `20cd3c57` with L=2, 512 positions and no drafting. Use one
warmup and three repetitions per process. Rest 3.3 seconds before
each measured reset. Run the baseline first for new code and story,
second for prose and continuation. Require three consecutive GPU
utilization readings at or below 10% before each launch. Time 160
steps of `QueuedSession#greedy(161)`, including the drain. Setup,
repacking, prompt ingestion and the first prediction are outside the
timer. Check IDs, position and final logit bits every time, then take
the fastest eligible run per arm with active GPU clock at least
1370 MHz. Compute gains from unrounded wall times. Repeat the same
four pairs with the launch order reversed.

| Prompt | Base 1 t/s | Updated 1 t/s | Base 2 t/s | Updated 2 t/s | Best vs best |
|:---|---:|---:|---:|---:|---:|
| New code | 81.17 | 82.98 | 83.05 | 82.97 | −0.08% |
| Prose | 82.41 | 82.77 | 83.05 | 84.71 | +2.00% |
| Russian story | 80.86 | 81.81 | 81.55 | 84.33 | +3.41% |
| Code continuation | 83.73 | 83.36 | 82.49 | 84.36 | +0.75% |

Both series used Crystal 1.22.3. All 48 measured runs qualified at
1398.00 MHz. All 16 per-series winners reported 100% device-wide
GPU busy time. This metric does not measure SIMD occupancy. The last
column compares each build's best of six for that prompt. The fastest
updated run, 84.71 t/s on prose, was repetition one of the second
series. The new-code result is effectively flat, and the continuation
changed direction between series. No prompt reached 90 t/s.

A separate replay inspected both banks every two steps. All 644 IDs
and 84,410,368 finite FP32 logits across the four prompts matched
the Q4_K_M baseline bitwise. The BF16 check separately matched 17
rows against the BF16 baseline. With the cache prepared, the
[continuation trace](#q4_k-scale-reads-and-loop-adapters-on-m2-max)
matched all 408 tensors and 24 predictions at L=1 through 4. These
checks compare builds at the same precision.

The [Metal tests](../spec/dory2_quant_metal_spec.cr) independently
rebuild all 32 masks, compare strict FP32 output bits, check scratch
and buffer guards, and exercise cache reuse and dense fallback.
Temporary faults dropping mask bit 23 and omitting the last six V
rows failed at the first FFN output and V row 9,210 respectively.
A simulated cache allocation failure preserved all 160 prose steps
and final logits. A synthetic 15,360 × 3,840 Q6_K GEMV with Qwen
3.5's four-group, two-row layout matched all 3,840 expected values.
Hardcoding the default layout in the wrapper broke 2,878 outputs.
Repeat the comparisons after changes to model, Metal compiler,
hardware, cache layout or dispatch geometry.

### Aligned FFN up and gated sparse down on M2 Max

The [fused Q4_K FFN up](../src/ml/metal/kernels/shared/gemm_q4k.metal)
reads each block's two half scales and twelve scale bytes as one
`uint4`. The [dispatcher](../src/ml/models/dory2/metal/ops.cr) checks
16-byte weight alignment and the 144-byte block stride preserves it.
The halfword selection, FP32 accumulation and squared ReLU are unchanged.
Other GEMV modes retain their narrower scale reads.

In the [16-step trace](#grouped-gdp-and-sparse-q6_k-down-on-m2-max),
57.0% and 61.1% of the 16-value windows were active in physical
layers 40 and 47. The Q6_K layers from 15 through 34 used 74.0% to
93.5% across the two passes. Routing all 20 gated Q6_K calls per
step through the sparse kernel cost more once mask construction was
included. Only layers 40 and 47 join the six early cached projections.
The [gated kernel](../src/ml/metal/kernels/dory2/sparse_down.metal)
adds `(1 + gate) * delta` directly to hidden after the original SIMD
reduction. The private mask workspace must also be disjoint from the
gate buffer. The remaining 18 gated Q6_K calls per step stay dense.

The [weight owner](../src/ml/models/dory2/metal/weights.cr) packs as
many eligible matrices as the working-set and single-buffer limits
allow, starting with the early layers. The full allocation takes
247,732,224 bytes (236.26 MiB), up 59.06 MiB from `8073c99f`.
A temporary build capped the budget at zero, six and seven matrices
in separate runs. It issued 0, 144 and 168 mask dispatches over 24 steps.
All three matched the expected IDs, position and final logit bits.

The [24-step profile](#four-key-lookahead-for-short-q4_k_m-attention-on-m2-max)
compared a release build of `8073c99f` with the updated build.
Each build matched the same predictions and final logits with and
without pass sampling. Splitting encoders changes the schedule.

| Stage | Calls before / after | Baseline M ticks | Updated M ticks |
|:---|---:|---:|---:|
| Q4_K FFN up | 792 / 792 | 53.17 | 52.78 |
| Dense gated Q6_K down | 480 / 432 | 47.30 | 42.47 |
| Sparse gated Q6_K down | 0 / 48 | 0 | 3.41 |
| Early sparse Q6_K down | 144 / 144 | 8.02 | 7.98 |
| All masks | 144 / 192 | 0.64 | 0.98 |

FFN up used 0.73% fewer sampled ticks and all Q6_K FFN down calls
including masks used 2.01% fewer. Total dispatches rose from 13,608
to 13,656. Reported allocations rose from 2,970,976,256 to
3,032,907,776 bytes. A four-row, eight-SIMD-group FFN up variant
looked faster with isolated pass timestamps, then lost all 14
comparisons in an unsplit command and took more ticks in the graph.
The original grid stays in use.

An isolated replay alternated the two gated kernels on 32 real
squared-ReLU vectors from layers 40 and 47 of the 16-step trace.
Both used the same deterministic residual and gate inputs. Supply
private mask scratch for the sparse path and omit it for the dense
control. After warmup, run four rounds in alternating order, then
repeat with the initial order reversed. Each measurement sums GPU
time for 24 serial command buffers of 256 projections apiece. Sparse
time includes all mask dispatches. Check every FP32 output bit after
each round, and reject missing clocks or clocks below 1370 MHz.

| Replay | Best dense µs @ MHz | Best sparse µs @ MHz | Time saved |
|:---|---:|---:|---:|
| First | 96.413 @ 1397.45 | 66.122 @ 1398.00 | 31.42% |
| Reversed | 96.923 @ 1397.01 | 65.434 @ 1398.00 | 32.49% |

All outputs matched. Five of 16 measurements lacked sufficient clock
coverage. Repeating only two matrices changes cache behavior, so these
per-call savings cannot predict the full graph's speed.

For [free generation](#grouped-gdp-and-sparse-q6_k-down-on-m2-max)
use Crystal 1.22.3 release builds, Q4_K_M, L=2, context 512 and
queued greedy without drafting. Require three consecutive GPU readings
at or below 10% before each launch and monitor the GPU throughout.
After one warmup, rest 3.3 seconds before each of three measured resets.
Time 160 steps of `greedy(161)` including the drain, with setup,
packing, prefill and the first prediction outside the timer. Verify IDs,
position and final logit bits on every run. Launch the baseline first
for new code and story in series 1. Reverse all pairs in series 2.

Each cell gives the best t/s and active GPU MHz for that build in that
series, discarding clocks below 1370 MHz. The last column compares the
two fastest eligible wall times per prompt, one per build, before rounding.

| Prompt | Base 1 | Updated 1 | Base 2 | Updated 2 | Best vs best |
|:---|---:|---:|---:|---:|---:|
| New code | 83.43 @ 1398.00 | 83.30 @ 1398.00 | 82.34 @ 1391.51 | 82.78 @ 1398.00 | −0.15% |
| Prose | 82.17 @ 1398.00 | 83.67 @ 1398.00 | 82.72 @ 1392.01 | 83.25 @ 1396.01 | +1.14% |
| Russian story | 82.50 @ 1398.00 | 82.66 @ 1398.00 | 82.80 @ 1398.00 | 82.63 @ 1398.00 | −0.16% |
| Code continuation | 84.48 @ 1383.26 | 84.73 @ 1384.07 | 84.81 @ 1398.00 | 83.86 @ 1392.02 | −0.10% |

The first continuation pair had no qualifying runs. Both builds ran
again in the same order after cooling. Of 54 measured repetitions,
39 qualified and 15 fell below the cutoff. All 16 winners reported
100% device-wide GPU busy time. This does not measure SIMD occupancy.
Prose improved in both series. The other three prompts changed sign
with launch order. The fastest updated continuation was repetition
two of series 1 at 84.73 t/s. The baseline reached 84.81 t/s on
repetition three of series 2. The measurements show no consistent
end-to-end gain across prompts and no run above 90 t/s.

A separate two-bank replay against `8073c99f` matched all 644 IDs and
84,410,368 finite Q4_K_M FP32 logits bit for bit. BF16 separately
matched 17 rows from the BF16 build. With the cache prepared, all
408 traced tensors and 24 predictions matched for L=1 through 4.
The [Metal tests](../spec/dory2_quant_metal_spec.cr) check both new
layers against strict projection followed by a separate residual,
including dense, zero and out-of-range inputs, guarded buffers,
scratch aliases and fallback. Swapping adjacent gate channels and
reading the wrong Q4_K scale word in temporary copies failed at
output offsets 8 and 9 respectively, including the eight-value prefix.
The [Qwen 3.5 GEMV test](../spec/qwen35_metal_spec.cr) also exercised
the shared Q4_K kernel on the 9B model's 4096 × 12288 FFN up matrix.
Maximum absolute error against its CPU reference was 3.28 × 10⁻⁷.
Repeat the comparisons after changing the checkpoint, GPU, Metal
compiler, cache layout or projection geometry.

### Four-code Q6_K FFN down on M2 Max

At `38ee9654` the nine Q6_K down matrices in the repeated stack
(layers 15, 17, 20, 22, 24, 27, 29, 31 and 34) still ran dense
twice per L=2 decode step. In the same [16-step trace](#grouped-gdp-and-sparse-q6_k-down-on-m2-max)
191,065 of 221,184 sixteen-value windows contained a nonzero
(86.38%). Only 356,390 of their 884,736 four-value groups did
(40.28%). All 2,506,752 half scales in the 17 Q6_K matrices were finite.

The [packer](../src/ml/metal/kernels/dory2/sparse_down.metal) stores
four adjacent six-bit codes and their original signed scale in one
32-bit word. Across 32 output rows, each participating SIMD group
reads a contiguous 128 bytes per active group. The half scale stays
unchanged. Replicating the signed scales expands each 210-byte
block to 258 bytes. There is no requantization. The [mask dispatch](../src/ml/models/dory2/metal/ops.cr)
borrows 512 bytes of private GDP scratch for four masks per lane.
Only groups of four positive zeros can be skipped. Negative zero,
nonfinite activations and nonzero magnitudes outside [2⁻⁶⁴, 2⁶⁴]
force every block for that lane. A nonfinite block scale forces
its block across the tile. Each of 32 SIMD groups computes one
original reduction lane for 32 rows. A threadgroup transpose
restores the dense order before `simd_sum`.

For the 18 previously dense calls, the original weights occupy
557.38 MB per step counting each use of a matrix once. On the trace
the shader requests 273.71 MB of code-and-scale words plus 73.37 MB
of half scales per step, counting the latter once per active window
and output row. This gives 347.08 MB even with repeated half reads.
These are logical weight bytes. The calculation excludes masks,
activations, cache lines and hardware reuse. Physical DRAM traffic
was not measured. A new capture matched all 528 squared-ReLU vectors
from the earlier trace bit for bit.

The [optional cache](../src/ml/models/dory2/metal/weights.cr) now holds
up to 17 physical matrices in 646,755,072 bytes (616.79 MiB), up
399,022,848 bytes from the eight-matrix cache. Constrained devices
prioritize the original eight layers, then 15 and 34. Missing space,
unsupported 1,024-thread groups or unsuitable scratch leave the
original GGUF path available. Multirow prefill and strict projection
use the mapped weights.

For an isolated test, replay all 288 inputs (16 steps × 18 calls)
with deterministic gates and residuals. Alternate dense and sparse
as in the [gated replay](#aligned-ffn-up-and-gated-sparse-down-on-m2-max). Each timed
round sums 27 serial command buffers of 256 calls including masks
where applicable. Rest 7.5 seconds between rounds. Run one warmup
and three measured rounds per path, then repeat with the initial
order reversed. All output bits matched after each round. Two dense
rounds lacked sufficient frequency coverage in the reversed series.

| Replay | Best dense µs @ MHz | Best sparse µs @ MHz | Time saved |
|:---|---:|---:|---:|
| First | 89.234 @ 1392.12 | 79.097 @ 1398.00 | 11.36% |
| Reversed | 93.193 @ 1392.60 | 79.160 @ 1398.00 | 15.06% |

In a [24-step diagnostic profile](#four-key-lookahead-for-short-q4_k_m-attention-on-m2-max)
the 432 dense gated dispatches disappeared. The new kernel handled
480 gated and 144 ungated calls. Mask dispatches rose from 192 to
624 and total dispatches from 13,656 to 14,088. The Q6_K FFN down
kernels including their masks consumed 52.19 million sampled ticks
versus 55.60 million before (−6.13%). Pass boundaries affect these
counters. The end-to-end measurements below use unsplit commands.

The mixed GDP projection trials used eight sets of six real matrices,
with 36 serial commands of 192 calls each per measured round. All four
output buffers matched bit for bit. Increasing Q6_K V from three to
six rows per SIMD group cost 97.390 µs versus 95.148 µs at 1398 MHz.
A different trial interleaved two Q6_K blocks in lane order, with a
separate array of scales and three aligned 128-byte code planes per
pair. With the idle check before every repetition it took 93.215 µs
at 1395.58 MHz versus 95.343 µs at 1393.93 MHz. The 13 V matrices
would require another 301,916,160 bytes of private storage.

In a full graph trial, adding this layout to the new FFN changed
prose from 84.37 to 84.09 t/s and code continuation from 85.31
to 85.63 t/s. All four winners ran at 1398 MHz using the generation
protocol below, one series and opposite launch orders across prompts.
Given the mixed results and memory cost, GDP retains its original
layout. No GDP traffic reduction is claimed.

For [free generation](#aligned-ffn-up-and-gated-sparse-down-on-m2-max),
compare Crystal 1.22.3 release builds against `38ee9654` on the same
Apple M2 Max with Q4_K_M, L=2 and context 512. Use queued greedy
without drafting. After one warmup per process, run three measured
resets. Rest at least five seconds. Require three consecutive GPU
samples at or below 10% before launching each process and again
before each timed repetition. Monitor device usage throughout. Time
160 steps of `greedy(161)` through the drain, excluding preparation,
prefill and the first prediction. Check every ID, the final position
and the last logits in every run. Start with the baseline for new code
and story, and the updated build for the other two prompts. Reverse
every pair for the second series.

Each cell reports the fastest eligible t/s and its active GPU MHz.
Reject missing readings and frequencies below 1370 MHz. The final
column compares the best eligible times per build across both series
before rounding.

| Prompt | Base 1 | Updated 1 | Base 2 | Updated 2 | Best vs best |
|:---|---:|---:|---:|---:|---:|
| New code | 83.14 @ 1398 | 83.74 @ 1398 | 81.92 @ 1398 | 83.92 @ 1398 | +0.93% |
| Prose | 82.65 @ 1398 | 83.27 @ 1398 | 81.52 @ 1398 | 82.48 @ 1398 | +0.75% |
| Russian story | 80.40 @ 1398 | 81.52 @ 1398 | 81.68 @ 1398 | 82.23 @ 1398 | +0.67% |
| Code continuation | 84.81 @ 1398 | 84.99 @ 1398 | 83.67 @ 1398 | 85.19 @ 1398 | +0.45% |

All 48 measured repetitions qualified. One baseline continuation
launch timed out waiting for idle after warmup, before its first
measurement. The retry used the same idle threshold with a longer
wait. All 16 winners reported 100% device-wide GPU busy time, which
does not establish SIMD occupancy. The updated build won all eight
pairs. Its fastest run was repetition one of the reversed continuation
series at 85.19 t/s. The best baseline was repetition three of the
first continuation series at 84.81 t/s. Gains were below 1% when
comparing the fastest runs across both series. These measurements
do not establish a general speedup or 90 t/s.

A separate replay checked both queued output banks and matched
all 644 IDs and 84,410,368 finite FP32 logits bit for bit against
the Q4_K_M baseline. BF16 matched its own reference on 17 rows.
With the cache prepared, the L=1–4 trace matched all 408 tensors and
24 predictions. The traced path keeps the separate gated residual.
[Metal tests](../spec/dory2_quant_metal_spec.cr) compare the fused
path with strict projection and a separate residual for all 11 gated
matrices. They also check the packed tail, exceptional activation
masks, nonfinite scale flags, buffer guards and fallback. Injecting
a corrupt scale or mask into separate builds failed at the first
output element. Temporary limits of 0, 8 and 10 cached matrices
produced 0, 192 and 288 mask dispatches in 24 steps, preserving IDs,
position and final logit bits. Recheck after changing the GPU,
checkpoint, compiler, packing or dispatch geometry.

### Fixed-width FFN up and grouped GDP decode on M2 Max

At `71f8912a` a 24-step queued profile at L=2 attributed 17.39% of
summed GPU ticks to 792 Q4_K FFN up calls. The 408 mixed GDP calls
took 13.20% and the 408 all-Q4_K GDP calls took 10.42%. The profiler
splits command encoders, so the timing comparison below uses ordinary
queued generation.

The [Dory2 shader](../src/ml/metal/kernels/dory2/gdp_q4_decode.metal)
specializes the 3072-wide Q4_K dot product. Each SIMD group computes
two output channels. Four sets of eight lanes traverse the twelve
blocks in three iterations. Each block uses an aligned 16-byte header
load and two 8-byte code loads per lane. The scale extraction and FP32
reduction preserve the order of the shared kernel. The weights stay in
GGUF layout with no extra buffers or dispatches. FFN up uses this path
for a single row with ReLU². Grouped GDP also uses it for the row-wise
verifier. The mixed group's Q6_K V projection is unchanged.

The comparison used Crystal 1.22.3 release, Q4_K_M, L=2, context 512
and greedy generation without drafting. A single queued session held
both sets of the three affected pipelines. After one warmup per set,
the harness alternated their order for three pairs per prompt, resetting
and prefilling each time. It timed 160 decode steps through the final
drain and checked every generated ID, the final position and the final
logits against the baseline. Each cell shows the fastest eligible
tokens/s and its active GPU MHz. The clock floor was 1370 MHz.

Background GPU activity prevented consistent use of the usual 10%
idle threshold. This separate series required three consecutive
readings at or below 20% before launch and each timed repetition.
Compare within each row only.

| Prompt | `71f8912a` | Fixed width | Change |
|:---|---:|---:|---:|
| Code continuation | 82.35 at 1398 | 84.50 at 1398 | +2.61% |
| Prose | 82.04 at 1398 | 83.01 at 1398 | +1.18% |
| New code | 82.72 at 1398 | 83.05 at 1398 | +0.41% |
| Russian story | 81.75 at 1398 | 83.16 at 1398 | +1.72% |

All 24 timed repetitions qualified at 1398 MHz with 100% device-wide
GPU busy time. The fixed-width version won 10 of 12 pairs. These
results do not measure SIMD occupancy or establish 90 tokens/s.

Separate replays matched both queued output banks against `71f8912a`
on all 644 IDs and 84,410,368 finite FP32 logits bit for bit. Tracing
the continuation at L=1–4 matched all 408 tensors and 24 predictions.
The 24-step profile retained 14,088 dispatches and 3,431,923,712
bytes of Metal buffers. [GPU tests](../spec/dory2_quant_metal_spec.cr)
exercise signed inputs at opposite ends of 32-code groups in every
block, both GDP formats and guarded output views.
A separate BF16 replay matched its own baseline on 17 rows.
Projection replays checked eight real layers each for FFN up, all-Q4_K
GDP and mixed GDP. Replacing ReLU² with ReLU or reading the first
code window twice failed at the first output element.

Two other decode experiments kept the original 10% idle limit and
ran separate processes. Fusing residuals into output projections
removed 1,200 dispatches per 24 steps. Adding a second layout for Q4_K
FFN up and grouped GDP also cost 826.25 MiB. On code continuation the
best eligible baseline was 84.93 t/s at 1398 MHz, residual fusion
reached 84.00 at 1397.97 MHz and the combination reached 84.25 at
1395.28 MHz. On prose the corresponding results were 84.03 at 1398,
83.47 at 1375.54 and 83.20 at 1394.28. Neither variant was retained.
This experiment does not isolate the cost of reordering alone.

#### Transfer to prefill

Multi-row prefill uses [matrix kernels](../src/ml/metal/kernels/dory2/quant_prefill.metal).
In the [2048-token profile](#reuse-q4_k-weights-in-ffn-up-and-grouped-gdp-prefill),
FFN up and both GDP matrix paths accounted for 51.38% of summed
prefill ticks. The two Q4_K packing stages together took 0.395%.
The main opportunity is how the matrix kernels consume each tile.

A separate probe kept two adjacent four-bit codes per byte and left
the FP32 scale/minimum pairs intact. That reduced the intermediate
64×64 tile from 5120 to 3072 bytes. The probe rotated four real layers,
included packing and checked the first layer's output bits and guards.
At 2048 rows each repetition ran 60 FFN or 50 all-Q4_K GDP calls.
Three timed repetitions followed warmup. The preflight limit was 25%
and the clock floor was 1370 MHz. Cells show the best eligible GPU
milliseconds per call and active MHz.

| Projection | Current tile | Compact tile |
|:---|---:|---:|
| FFN up | 16.207 at 1384.59 | 16.333 at 1384.41 |
| FFN up, reversed order | 16.184 at 1384.53 | 16.224 at 1376.45 |
| All-Q4_K GDP, reversed order | 20.151 at 1385.25 | 20.187 at 1380.01 |

The first GDP series lacked an eligible compact run. The smaller tile
showed no advantage in these isolated tests. Keep the existing prefill
path. Full prefill throughput was not measured in this experiment.
Recheck these results after changing compiler, hardware, weights,
tile layout or scheduling.

#### Can prefill reuse the sparse Q6_K decode masks?

A diagnostic build captured the ReLU² inputs to all 26 Q6_K FFN down
calls during ordinary L=2 prefill. It used the 128-ID continuation
and the first 1024 IDs of the [code fixture](#held-out-code-prompt).
The prediction and all final logits matched an uncaptured run after
reset on each input. For each projection partition the activation
matrix into aligned rectangles of T consecutive tokens and K adjacent
channels. Count a rectangle only if every FP32 bit pattern is positive
zero. A scalar scan of the first 64 rows of the first projection
checked the mask counts for each shape.

| Prompt length | Tokens per rectangle | K=4 | K=8 | K=16 | K=64 |
|---:|---:|---:|---:|---:|---:|
| 128 | 1 | 62.665% | 42.143% | 22.662% | 3.781% |
| 128 | 8 | 19.512% | 6.968% | 1.632% | 0.001% |
| 128 | 16 | 10.108% | 2.614% | 0.355% | 0% |
| 128 | 64 | 1.355% | 0.118% | 0% | 0% |
| 1024 | 1 | 61.034% | 40.515% | 22.035% | 4.589% |
| 1024 | 8 | 19.415% | 7.624% | 2.239% | 0.011% |
| 1024 | 16 | 10.498% | 3.135% | 0.511% | 0% |
| 1024 | 64 | 1.855% | 0.178% | 0.005% | 0% |

The packed 64-token kernel reads 16 codes per worker. Only 16 of
319,488 corresponding rectangles were zero at 1024 tokens, and none
of 39,936 at 128. Even a four-code load shared by 64 tokens would
have fewer than 2% zero rectangles here. These fractions are upper
bounds on mask opportunities before control overhead and exceptional
values. They do not predict an equal reduction in execution time.
Keep the dense path for full tiles. Recheck the distribution for
short batches or a different checkpoint.

### Reading FFN down and GDP output weights during decode on M2 Max

At `baf1c367` a 24-step L=2 profile attributed 6.39% of summed GPU
ticks to GDP output (`ssm_out`), 4.03% to Q4_K FFN down and 15.97%
to the two sparse Q6_K down kernels. The profile splits encoders.
The throughput measurements below use ordinary queued generation.

* The [Q4_K shader](../src/ml/metal/kernels/dory2/gdp_q4_decode.metal)
  now also uses the aligned FFN up loads for single-token GDP and
  attention projections of width 3072 and FFN down of width 12288.
  Four octets traverse four blocks per iteration, for three or twelve
  iterations. One token needs no output pitch adjustment, including
  views inside wider scratch rows. The host dispatches full groups of
  four output channels. Multi-token GEMM and strict projection are unchanged.
* The [Q6_K packer](../src/ml/metal/kernels/dory2/sparse_down.metal)
  lays out the 24 blocks visited by each reduction lane together.
  Each four-code group spans 128 bytes across 32 output rows. Moving
  all 48 sets of half scales to a 3072-byte tail removes the 64-byte
  misalignment on odd blocks. This changes only the transient cache
  layout. The 17 matrices still use 646,755,072 bytes, with the same
  bits, skip conditions and order of FP32 operations. The measurements
  cover elapsed time only. Physical DRAM traffic remains unknown.

Isolated replays rotated eight real GDP matrices and six Q4_K down
matrices with signed inputs. The sparse replay used 320 captured FFN
activations across 11 matrices from the [16-step trace](#four-code-q6_k-ffn-down-on-m2-max),
including mask dispatch and a deterministic gate and residual. All
output bits matched after warmup and each timed round. Each cell
reports the best GPU microseconds per call and active MHz from three
interleaved rounds, excluding packing and command encoding.

| Projection | Calls per round | `baf1c367` | New | Time saved |
|:---|---:|---:|---:|---:|
| GDP output Q4_K | 48,256 | 18.527 at 1397.82 | 17.577 at 1398 | 5.12% |
| FFN down Q4_K | 14,688 | 67.867 at 1398 | 66.950 at 1398 | 1.35% |
| Gated sparse FFN down Q6_K | 11,520 | 80.698 at 1398 | 79.761 at 1398 | 1.16% |

Loading both output rows earlier did not retain its initial advantage
on grouped GDP in a repeat. Changing the placement of the Q4_K nibble
scaling changed output bits on the first FFN up layer tested. Both
variants were discarded.

The A/B harness switched precompiled pipelines and repacked the same
17 buffers before each run. After three fresh GPU busy samples at or
below 10%, it reset and prefilled the prompt outside the timer. Each
window timed 160 greedy decode steps through the final drain, Q4_K_M,
L=2, context 512, without drafting. Each prompt had one warmup per
version and three pairs with alternating order. The best eligible
tokens/s per version had to reach 1370 active MHz, 70% clock coverage
and 70% device busy time.

The first series gave 87.02 to 87.59 tokens/s on code continuation
and 86.08 to 87.22 on new code, all at 1398 MHz. Only one prose pair
qualified (84.59 at 1384.96 MHz to 85.30 at 1386.28 MHz). No story
pair qualified. The new version won all seven eligible pairs. A second
series reversed prompt order and waited three seconds before each
idle check. The Russian story completed at 85.44 to 85.93 tokens/s
at 1398 MHz, with three of three pairs faster. Background GPU work
then prevented the next idle check. The incomplete prose run is excluded.

A full repeat with the same pauses and reversed prompt order gave
the following best tokens/s and active MHz. Only the third new prose
window lacked a usable clock reading. All listed winners had 100%
device busy time. Compare within rows and series.

| Prompt | `baf1c367` | New | Change | Faster pairs |
|:---|---:|---:|---:|---:|
| Russian story | 85.95 at 1398 | 85.57 at 1398 | −0.45% | 0/3 |
| Prose | 85.33 at 1398 | 85.73 at 1398 | +0.46% | 1/2 |
| New code | 86.22 at 1398 | 86.87 at 1398 | +0.75% | 2/3 |
| Code continuation | 87.46 at 1398 | 87.51 at 1384.46 | +0.05% | 2/3 |

The isolated gains did not translate consistently to whole-model
throughput. In particular, the direction reversed on the story.
No eligible run reached 90 tokens/s. Every completed window matched
the reference IDs and final logit bytes, including discarded timings.

Separate two-bank replays of both builds matched the archived
`71f8912a` reference on all 644 IDs and 84,410,368 finite FP32 logits
bit for bit. L=1–4 matched on 408 traced tensors and 24 predictions.
BF16 matched its own 17 reference rows. The 24-step profile retained
14,088 dispatches and 3,431,923,712 bytes of Metal buffers. The
[Metal tests](../spec/dory2_quant_metal_spec.cr) check odd and terminal
blocks, exceptional scales, subgroup boundaries and padded output
views. In temporary builds, dropping the last four Q4_K blocks or
swapping adjacent Q6_K streams failed at the first output element.
Recheck after changing GPU, compiler, checkpoint, layout or scheduling.

### Replaying single-token FFN up and grouped GDP projections on M2 Max

At `647044e9` a 24-step L=2 queued profile attributed 16.39% of
summed GPU ticks to FFN up, 12.67% to mixed GDP and 9.76% to all-Q4_K
GDP. The profile splits encoders. Use the [projection replay](../scripts/dory2_reference/profile_projections.cr)
to isolate a shader change before measuring ordinary queued generation.

Build with the [release bridge flags](#replay-and-regression) and export
`DORY2_Q4_GGUF`. Set `CANDIDATE` to a modified `gdp_q4_decode.metal`
or a replacement `src/ml/metal/kernels` directory if the shared GEMV
helpers also changed. Keep the same buffer bindings, grid and threadgroup
geometry. The replay compiles both sources from disk in the same process.

~~~sh
scripts/run_safe.sh "$(command -v crystal)" 300 11000 build \
  scripts/dory2_reference/profile_projections.cr --release --threads 2 \
  --link-flags "$LINK" -o build/dory2_projections
for mode in up q4 q6; do
  python3 -B scripts/dory2_reference/bench_projections.py \
    build/dory2_projections "$mode" "$CANDIDATE"
done
~~~

To try an experimental shader patch against the measured baseline
without modifying the checkout, set `PATCH` to its absolute path and
run from the repository root at the unchanged kernel revision.

~~~sh
scratch="$(mktemp -d)"
git archive 647044e9 src/ml/metal/kernels | tar -x -C "$scratch"
(cd "$scratch" && git apply --check "$PATCH" && git apply "$PATCH")
python3 -B scripts/dory2_reference/bench_projections.py \
  build/dory2_projections q6 "$scratch/src/ml/metal/kernels"
~~~

Each window rotates eight distinct physical layers on the same signed
3072-element input. The replay sets every output to NaN before each
window and compares all final outputs with the finite control bits.
After one warmup per version, three rounds alternate launch order.
A timed window sums 32 serial Metal command intervals of 384 projections
each. Encoding, preflight and output checks are outside these intervals.
The [driver](../scripts/dory2_reference/bench_projections.py) requires
three fresh GPU readings at or below 10% before launch and each window.
It selects the lowest GPU time per call for each arm with at least
1370 active MHz, 70% clock coverage and 70% device busy time.
Use these timings only for comparisons within a projection and series.

The following M2 Max replays used Q4_K_M. Each cell shows the best
GPU microseconds per projection and the corresponding active MHz.
Every winner had 100% device busy time.

| Projection and change | `647044e9` | Candidate |
|:---|---:|---:|
| FFN up, read the four input segments with two float4 loads each | 60.023 at 1392.54 | 59.602 at 1394.13 |
| FFN up, disable outer loop unrolling | 59.762 at 1393.37 | 59.963 at 1393.55 |
| All-Q4_K GDP, interleave the two SIMD groups' output rows | 70.434 at 1390.64 | 70.436 at 1392.76 |
| Mixed GDP, paired Q6_K blocks and float4 inputs | 92.319 at 1395.43 | 92.246 at 1388.49 |
| Mixed GDP, same change on repeat | 91.987 at 1398 | 91.795 at 1398 |
| Mixed GDP, reversed runner roles | 91.698 at 1398 | 91.104 at 1398 |
| Mixed GDP, replay from the applied patch | 93.140 at 1398 | 91.782 at 1398 |

The FFN up vector loads lost in a separate 11,520-call series
(62.099 µs at 1379.81 MHz to 63.186 at 1379.82). Separating the weight
headers and codes also slowed FFN up on eight layers, from 60.038 µs
at 1391.45 MHz to 61.826 at 1390.10, while adding 162 MiB of storage.
Keep the existing FFN up and all-Q4_K GDP paths.

A 3072-wide V row in mixed GDP has twelve Q6_K blocks.
[Ops](../src/ml/models/dory2/metal/ops.cr) checks 16-byte activation
alignment and contiguous rows. The experimental
[Q6_K loop](../src/ml/metal/kernels/shared/gemm_q56k.metal)
let each lane visit the even or odd member of six consecutive block
pairs, keeping the original FP32 reduction order. Four aligned float4
loads supplied the same sixteen values per lane and iteration. Only
[the mixed GDP entry point](../src/ml/metal/kernels/dory2/gdp_q4_decode.metal)
opted in. Other callers and odd block counts retained scalar addressing.
The candidate won 11 of 12 mixed GDP replay pairs. Even the
largest difference between best times, 1.358 µs, would save only
23.1 µs for 17 calls per token if it transferred to the queued graph.

For the end-to-end check, one queued session alternated precompiled
pipelines on the same weights, L=2 and context 512. After one warmup
per arm, three pairs timed 160 greedy decode steps through the final
drain without drafting. Reset and prompt processing were outside the
timer. Each window had a six-second pause before the idle check.
The same frequency, coverage and utilization thresholds applied.
The table gives the fastest eligible tokens/s and active MHz by arm.
The last column counts wins only when both runs of a pair qualified.

| Prompt | `647044e9` | Paired GDP | Faster pairs |
|:---|---:|---:|---:|
| Code continuation | 86.72 at 1390.25 | 86.95 at 1398 | 0 eligible |
| Code continuation, repeat | 88.07 at 1398 | 88.59 at 1398 | 1/3 |
| Prose | 87.25 at 1398 | 86.87 at 1398 | 0/3 |
| New code | 87.66 at 1398 | 87.58 at 1398 | 1/3 |

All winners had 100% device busy time. In the first continuation
series, one control and two candidate runs qualified in different pairs.
All 18 timed runs in the last three rows qualified. A separate four-prompt
series with shorter pauses produced no eligible timings. The mixed GDP
change won only two of nine eligible end-to-end pairs. Its best result
on continuation still needs a further 177 µs per token to reach 90
tokens/s. Keep the existing mixed GDP kernel in production.

Separate queued replays of both versions matched the archived Q4_K_M
reference at `71f8912a` on 644 IDs and 84,410,368 finite FP32 logits,
bit for bit across both banks. L=1–4 traces matched on 408 tensors
and 24 predictions. BF16 matched its own 17 reference rows. The
24-step profile retained 14,088 dispatches and 3,431,923,712 bytes of
Metal buffers. Substituting even blocks for odd ones in either FFN
up or mixed GDP caused the replay to fail at the first output element.
Recheck timings and output bits after changing hardware, compiler,
scheduling, weights or dispatch geometry.

### Skipping inactive Q4_K FFN down weights on M2 Max

The L=2 Q4_K_M decode graph at `47238a59` visits 3,348,652,032 bytes
of quantized projection weights per token if every matrix is dense.
This counts repeated layers on each visit, including adapters, state
updates and the output head. It excludes the embedding lookup, vector
parameters, convolutions, precomputed conditioning, KV and scratch.
The existing sparse Q6_K path already skips a substantial part of that
total. For the following comparison, count a weight byte once per
projection visit, even if several SIMD lanes read it. These are distinct
logical weight addresses. Cache lines, repeated loads and actual DRAM
traffic can differ.

| Projection family | Dense bytes per token | Calls |
|:---|---:|---:|
| FFN down Q6_K | 805,109,760 | 26 |
| FFN up Q4_K | 700,710,912 | 33 |
| Six grouped GDP projections, mixed | 556,498,944 | 102 |
| Six grouped GDP projections, all Q4_K | 432,414,720 | 102 |
| Output head | 330,301,440 | 1 |
| GDP output | 180,486,144 | 34 |
| FFN down Q4_K | 148,635,648 | 7 |
| Attention Q/K/V/output | 129,024,000 | 36 |
| Adapter down/up | 54,853,632 | 124 |
| State update | 10,616,832 | 2 |

The [new shader](../src/ml/metal/kernels/dory2/sparse_q4_down.metal)
packs four physical matrices (36, 38, 43 and 45). Layer 36 runs twice.
The packer preserves the GGUF codes and half scales and expands the
12-byte minimum/scale table to two eight-byte records. A block grows
from 144 to 148 bytes. With nonfinite flags, these optional views cost
87,300,096 bytes per weight owner after prioritizing Q6_K. Unsupported
hardware, an insufficient allocation budget or unsuitable scratch
leave the dense route available. Strict, ungated and multirow Q4_K
projections keep using the original weights.

A mask pass borrows 6,656 bytes of private GDP scratch for 32 sets
of four 12-bit masks and four FP32 sums per lane and wave. Each
32-bit weight word covers four pairs of activations 32 positions
apart. Only positive zeros can be skipped. Negative zero, nonfinite
inputs and nonzero magnitudes outside [2⁻⁶⁴, 2⁶⁴] force all words
for the original lane. A nonfinite d or dmin forces the corresponding
block across its 32-row tile. The projection transposes its partial
sums to preserve the original SIMD reduction order and applies the
gated residual directly. Mask plus projection replaces projection plus
residual without adding a dispatch.

On the [16-step trace](#four-code-q6_k-ffn-down-on-m2-max), the
416 Q6_K calls touch 407,296 four-byte words and 19,896 two-byte
block scales per output row. For the 80 selected Q4_K calls, the
corresponding counts are 45,115 four-byte words, 3,840 four-byte
headers and 7,663 eight-byte records. Multiply by 3,072 rows and
divide by 16 steps. This excludes the tile flags (1,536 bytes per
Q4_K visit and 768 per Q6_K visit). The selected Q4_K calls drop
from 106,168,320 to 49,367,808 bytes per token (−53.50%). Including
the unchanged projections, the total drops from 2,863,985,664 to
2,807,185,152 bytes (−1.98%).

Three held-out captures each used the first 16 free decode steps
after the prompt (528 squared-ReLU vectors per capture). Their
predictions and logits matched the Q4_K_M archive. Using the same
layers without retuning saved 51.47 MB/step on prose (1.75% across
all projections), 48.75 MB on new code (1.66%) and 54.09 MB on the
story (1.86%). Dense activations could instead cost more than GGUF.

In an initial unfused replay the selected layers took 59.013 µs
versus 64.315 µs dense, both at 1398 MHz. Layers 49 and 51 together
took 63.381 µs at 1398 versus 62.636 µs at 1394.39, so stay dense.
For the fused replay, rotate the same 80 captured inputs with a
deterministic signed gate and residual. Compare the original decode
GEMV plus residual with mask plus gated projection. Alternate the
order across one warmup and three timed rounds. Sum GPU time over
36 serial command buffers of five passes, 14,400 calls per round,
excluding encoding and one-time packing. All output bits matched
after each round. Best time fell from 65.408 to 59.627 µs per call
(−8.84%) at 1398 MHz and 100% device busy. Applied five times, the
difference is only 28.9 µs per token.

The wider search also rejected compact Q6_K reads. On 416 captured
inputs, fetching a half-word for groups with one active code took
81.402 versus 70.286 µs at 1398 MHz. Keeping 210-byte Q6_K blocks
took 76.049 µs at 1389.47 versus 70.470 µs at 1398. Sharing Q4_K
headers via SIMD shuffles on FFN up took 66.975 µs at 1393.34 versus
60.280 µs at 1392.78. Smaller logical reads alone did not predict
GPU time.

The split-encoder profile of 24 queued steps retained 14,088
dispatches. It counted 120 Q4_K masks and 120 fused projections,
reducing dense Q4_K down calls from 168 to 48 and separate residuals
from 1,008 to 888. Metal allocated 3,519,234,048 bytes versus
3,431,923,712 in the control, including allocation rounding.

For free generation, alternate both routes in one queued session
(L=2, context 512, no drafting). Each arm had one warmup and three
timed runs per prompt. Time 160 greedy steps including drain after
reset and prefill. Verify all IDs, final logits and positions, with
800 fused calls per timed candidate window and zero in the control.
Wait for three consecutive idle samples at or below 10% before
starting. Require at least 1370 active MHz, 70% clock coverage and
70% GPU busy time. Each cell gives the best eligible tokens/s and
active MHz independently by arm. The reverse series changed the
prompt order and increased the rest from three to five seconds.

| Prompt | Control | Sparse Q4_K | Control, reverse | Sparse Q4_K, reverse |
|:---|---:|---:|---:|---:|
| Code continuation | 84.92 at 1398 | 85.67 at 1397.90 | 87.99 at 1398 | 87.66 at 1398 |
| Prose | 85.07 at 1398 | 83.32 at 1397.67 | 86.31 at 1398 | 85.89 at 1398 |
| Story | No eligible run | No eligible run | 85.82 at 1398 | 86.87 at 1393.29 |
| New code | 86.61 at 1394.25 | 86.93 at 1393.16 | 86.53 at 1398 | 86.89 at 1394.21 |

Separate release binaries without route counters repeated the code
continuation and prose cases. Use a fresh process with one warmup, three
timed runs and a six-second rest before each idle check. The control
ran first for code continuation and second for prose. The same GPU
thresholds and 160-step output checks applied.

| Prompt | Control tokens/s at MHz | Sparse Q4_K tokens/s at MHz |
|:---|---:|---:|
| Code continuation | 86.91 at 1398 | 87.43 at 1398 |
| Prose | 85.84 at 1398 | 86.51 at 1398 |

The isolated replay was faster. Fewer weight bytes were needed on
all four traces. End-to-end timing varied in both directions and no
series reached 90 tokens/s. Recheck layer selection and timing after
changing the checkpoint, input distribution, loop count, compiler or GPU.

In a separate queued replay both logits banks matched `71f8912a` on
644 token IDs and 84,410,368 finite FP32 logits, bit for bit. Dropping
wave 11 from the shader in a temporary build caused a logit mismatch
on the first decode step. The ordinary L=1–4 trace route matched
408 tensors and 24 predictions. BF16 matched its own 17 reference
rows. These are regression checks within each format.

With the [release bridge flags](#replay-and-regression) and
`DORY2_Q4_GGUF` set, exercise the packer, exceptional masks, guard
regions, scratch fallbacks, dense parity and queued continuation
with the following tests.

~~~sh
DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 360 16384 spec \
  spec/dory2_quant_metal_spec.cr spec/dory2_queued_spec.cr \
  spec/dory2_verify_rows_spec.cr --release --link-flags "$LINK"
~~~

### Four-byte Q6_K reads in grouped GDP decode on M2 Max

At `0f397025`, FFN up, mixed GDP and all-Q4_K GDP accounted for
17.32%, 13.38% and 10.19% of GPU ticks in a 24-step split-encoder
profile at L=2. The [mixed GDP kernel](../src/ml/metal/kernels/dory2/gdp_q4_decode.metal)
now unpacks four Q6_K codes at a time in the 3072 × 9216 V projection.
Each 210-byte block is only guaranteed two-byte alignment, so the
three four-byte reads use `packed_ushort2`. Masks on the resulting
words keep the four bytes independent. The lane assignment, signed
scales, FP32 accumulation order and SIMD reduction are unchanged.
This changes unpacking work without reducing the weight payload.
There is no repack, additional dispatch or new scratch buffer.

The screen rotated eight real layers and checked the outputs bit for
bit, including all six projections in GDP. After warmup, the two
timed rounds ran the alternatives in opposite orders. Each window
covered 10,176 calls for mixed GDP and 10,752 for the Q4_K tests.
The table reports the best GPU µs per call with active MHz, using
the [projection replay](#replaying-single-token-ffn-up-and-grouped-gdp-projections-on-m2-max)
thresholds of 1370 MHz, 70% clock coverage and 70% GPU busy time.
Each launch required three fresh readings at or below 10% GPU busy.

| Projection and experiment | Control µs at MHz | Candidate µs at MHz |
|:---|---:|---:|
| Mixed GDP, four-byte reads | 93.313 at 1398 | 91.339 at 1398 |
| Mixed GDP, repeat | 92.079 at 1398 | 90.652 at 1397.75 |
| Mixed GDP, applied shader with replay roles reversed | 96.085 at 1387.79 | 93.909 at 1395.66 |
| FFN up, exchange adjacent 16-byte reads by SIMD shuffle | 60.281 at 1393.39 | 60.785 at 1383.92 |
| FFN up, transpose input and prepare sums before each call | 62.515 at 1378.50 | 63.810 at 1382.06 |
| All-Q4_K GDP, redistribute projection groups | 71.046 at 1390.94 | 71.320 at 1390.79 |

On a first try with the repository replay, no run reached 1370 MHz.
The reversed check used the same 12,288 calls per window and three
timed rounds per version. The driver called the applied shader `base`
and the previous implementation `candidate`.
To repeat this check, build the replay as above and run from the repo root.

~~~sh
old="$(mktemp)"
git show 0f397025:src/ml/metal/kernels/dory2/gdp_q4_decode.metal > "$old"
python3 -B scripts/dory2_reference/bench_projections.py build/dory2_projections q6 "$old"
~~~

In the second mixed GDP series, repacking V into separate panels
took 92.428 µs at 1397.75 MHz per projection, even with preparation
excluded. Keep GGUF weights in place. Both FFN up and all-Q4_K GDP
retain their previous kernels. The first two mixed GDP differences
would save only 24–34 µs per token at 17 calls if they transferred
fully to queued generation.

One L=2 queued session with context 512 alternated precompiled pipelines
on the same Q4_K_M weights. Each version had one warmup and three
timed runs per prompt, with a five-second pause before each idle check.
The timer covered 160 greedy steps through the final drain, excluding
prompt processing. Drafting was off. The initial run under CPU load
had one qualifying pair on continuation and no qualifying control on
new code. All twelve measured runs qualified in the code repeat.

| Prompt | Control tokens/s at MHz | Four-byte reads tokens/s at MHz |
|:---|---:|---:|
| Code continuation, initial | 65.740 at 1376.75 | 66.583 at 1372.75 |
| Code continuation, alternating repeat | 84.795 at 1378.81 | 80.560 at 1383.59 |
| New code, alternating repeat | 85.295 at 1389.41 | 85.437 at 1384.91 |
| Code continuation, separate builds | 85.593 at 1381.76 | 86.095 at 1383.91 |
| Prose, separate builds | 83.526 at 1384.55 | 82.446 at 1386.51 |
| Prose, alternating repeat | 84.613 at 1384.91 | 85.244 at 1389.84 |
| Story, alternating | 85.178 at 1388.36 | 85.265 at 1385.33 |

In the code repeat with other CPU jobs active, the new shader lost
all three continuation pairs and won all three new-code pairs.
GPU busy time on the fastest continuation runs was 99.6% for the
control and 96.4% for the new shader. To check the loss, two separate
release builds ran one warmup and three timed windows each. The new
build ran first for continuation and second for prose. Idle checks
followed pauses of 7.5 and 8.2 seconds respectively. On continuation,
both winners were 100% busy and the slowdown did not repeat. On prose
both winners were also 100% busy, but the new build was 1.29% slower.
A repeat with alternating pipelines on prose and a further story prompt
reversed the prose result. The new shader won all six pairs across the
two texts. All four winners had 100% GPU busy time.

The isolated mixed GDP gain persisted across all three comparisons.
Keep the four-byte reads for mixed GDP. The full graph showed no
consistent gain across workloads. Its best eligible result in these
series still needs about 504 µs less per token to reach 90 tokens/s.

The queued Q4_K_M replay matched `71f8912a` bit for bit on 644 token
IDs and 84,410,368 finite FP32 logits across both banks on four prompts.
L=1–4 traces matched on 408 tensors and 24 predictions. BF16 matched
its own 17 reference rows. In a negative control, clearing one byte of
the second high-bit mask produced a mismatch at layer zero, output zero.
The [Metal spec](../spec/dory2_quant_metal_spec.cr) isolates each byte
on a separate input row and checks the selected decode pipeline.
The 24-step profile retained 14,088 dispatches and 3,519,234,048
bytes of Metal buffers. Repeat the comparisons after changing the
checkpoint, GPU, compiler or scheduling.

### Can BF16 exceptions make Q4 cheaper than Q6 on Dory2 weights?

The [offline calibrator](../scripts/dory2_reference/calibrate_weights.cr)
reads original BF16 weights and the matching local Q4_K_M checkpoint. Use
a pair from the same model revision. Shape and type checks alone cannot
establish that one file was quantized from the other. The default build visits
each physical FFN up, FFN down and GDP projection once, even when L=2
executes a layer twice. It leaves inference and both files unchanged.

```sh
scripts/run_safe.sh "$(command -v crystal)" 240 7000 build --release \
  scripts/dory2_reference/calibrate_weights.cr -o build/dory2_calibrate_weights
for rows in 32 64; do
  RUN_SAFE_PASSTHROUGH_STDIO=1 scripts/run_safe.sh build/dory2_calibrate_weights \
    450 5500 "$DORY2_GGUF" "$DORY2_Q4_GGUF" "$rows" > "build/weights-$rows.csv"
done
```

Each 256-weight block can use the Qwen Gaussian codec at P4, P5 or P6
(136, 168 or 200 bytes including two FP32 moments), or raw BF16 at 512
bytes. Each exception replaces the largest remaining reconstruction
error with its original BF16 value. It adds one byte for the position
and two for the value. The base codes and moments stay fixed. Precision,
exception count and offsets are allowed to vary per block for free.

The [solver](../scripts/dory2_reference/weight_calibration.cr) builds
the lower convex hull of squared error versus bytes for each block. It
merges the marginal error reductions per byte across a matrix. A fractional
last upgrade gives a lower bound on bytes at the native weight error.
Buying that upgrade in full gives a feasible choice before directory and
alignment costs. The inverse calculation bounds the error at native
bytes. The CSV uses relative L2 as a fraction and average bytes per
256 values. [Tests](../spec/dory2_weight_calibration_spec.cr) compare
the bounds with exhaustive discrete search on small problems.

On the local Dory2 4B pair at `50382419`, two disjoint samples took the
midpoints of 32 and 64 equal row strata per matrix (105,984 and 211,968
blocks). The 177 Q4_K matrices and 30 Q6_K matrices all required more
bytes to match their current weight error on both samples. The gap
between the two byte bounds was under 0.077 bytes per block throughout.
Medians across physical matrices follow.

| Rows | Current format | Bytes | Current relative L2 | Gaussian L2 floor at same bytes | Gaussian byte floor at same error |
|---:|:---|---:|---:|---:|---:|
| 32 | Q4_K | 144 | 7.3411% | 10.3027% | 162.74 |
| 64 | Q4_K | 144 | 7.3417% | 10.2853% | 162.78 |
| 32 | Q6_K | 210 | 1.8189% | 2.9268% | 255.49 |
| 64 | Q6_K | 210 | 1.8170% | 2.9274% | 255.51 |

A separate local projection check used the 32-row sample and inputs
captured for 16 decode steps each on code continuation, prose, new code
and story, including both visits to repeated layers. None of the 17
Q6_K FFN down or 13 Q6_K GDP V matrices matched the current projection
error on all four prompts with P4 plus 24 or P6 plus three exceptions
per block. For P4 the 24 replacements reduced median relative weight
error from 14.337% to 6.514%. Q6_K measured 1.819% on those matrices.

A separate Metal replay replaced just those 30 matrices in a BF16 model.
All three arms materialized their reconstructions as BF16 and ran the
same BF16 graph on identical BF16 greedy histories. Each row compared
131,072 logits with the original BF16 model. The 16 code and 32 story
positions give a sensitivity check. They cannot establish task accuracy
or packed decode throughput.

| Replacement | Bytes per 256 | BF16 top-1 matches | Logit RMS error | Mean KL(BF16 ‖ candidate) |
|:---|---:|---:|---:|---:|
| Q6_K | 210 | 46/48 | 0.06886 | 0.001226 |
| Gaussian P4 + 24 BF16 | 208 | 45/48 | 0.23563 | 0.010210 |
| Gaussian P6 + 3 BF16 | 209 | 47/48 | 0.09082 | 0.002178 |

P6 gained one top-1 match but moved the distribution farther from BF16.
Keep the existing Q4_K_M assignments. Repeat the screen after changing
the checkpoint, codebook, block geometry or reconstruction rule. A scheme
that refits scales after removing outliers or optimizes against activations
needs its own comparison.

#### Retaining GGML K blocks where they help

An optional build links only the offline probe with the pinned GGML
reference library. Point `REF_BIN` to the absolute `bin` directory from
the external Dory2 reference build. This mode visits the 30 Q6_K matrices.
It fits Q4_K and Q5_K directly to BF16 with the GGML reference encoders
and also allows each block to keep its existing Q6_K or use raw BF16.
The same BF16 exception rule applies to all three quantized choices.

```sh
scripts/run_safe.sh "$(command -v crystal)" 240 7000 build --release \
  -Ddory2_ggml_calibration scripts/dory2_reference/calibrate_weights.cr \
  --link-flags="$REF_BIN/libggml-base.dylib -Wl,-rpath,$REF_BIN" \
  -o build/dory2_calibrate_k
for rows in 32 64; do
  RUN_SAFE_PASSTHROUGH_STDIO=1 scripts/run_safe.sh build/dory2_calibrate_k \
    450 5500 "$DORY2_GGUF" "$DORY2_Q4_GGUF" "$rows" 1,1.01,1.05,1.10 \
    > "build/mixed-k-$rows.csv"
done
```

The final argument in either build gives multipliers on each matrix's
native relative L2 error, defaulting to 1. An independent calculation
minimized bytes plus a penalty times squared error per block. At the
original error target, its dual bound agreed with the convex hull within
0.000001 bytes per block on both samples. Re-encoding the sampled BF16
blocks as Q6_K with GGML at `c7a2009` reproduced the checkpoint bytes.

With a single Q4_K base, only 22 indexed BF16 exceptions fit in 210
bytes (144 + 22 × 3). On the 64-row sample, allowing the exception
count to vary freely across blocks gave a median relative L2 of 5.941%
at that budget. Q5_K gave 3.304% and the existing Q6_K gave 1.817%.
Matching Q6_K with a fixed Q4_K base required a median of 143.48
exceptions per 256 values across matrices.

For the mixed scheme the table sums bytes over the 62,208 sampled
blocks from the 64-row run. These are savings on the sampled Q6_K
weights alone, before tags, addressing or alignment. The percentages
in the first column change the weight error allowance, with no
assumption about how that change affects language quality.

| Allowed increase in relative L2 | Feasible savings | Optimistic ceiling |
|---:|---:|---:|
| 0% | 0.0076% | 0.0096% |
| 1% | 0.2089% | 0.2130% |
| 5% | 0.8530% | 0.8566% |
| 10% | 1.5978% | 1.6030% |

At the original error target even one byte of overhead per block erases
the possible gain in every sampled matrix on both splits. Keep the
current layout. The optional build has no effect on runtime dependencies.

### Activation-aware Q4_K fitting and compact Metal layouts

The [offline fitting and replay guide](dory2_activation_quant.md) covers
BF16 input collection, per-block selection, the separate GGUF exporter,
and shared-prefix quality checks. On the local four-prompt pilot the fitted
checkpoint reduced mean KL to BF16 by 23.25% with the same 236/256 top-1
matches overall. Code lost three matches. The guide also reports two
compact table layouts. A subsequent experiment fits LUT8 on full FFN
outputs and opts in only selected matrices. A separate
[Q4_K replacement trial](dory2_activation_quant.md#replacing-q6_k-down-with-q4_k-and-shared-corrections)
tested both visits of shared FFN down matrices. No replacement passed
the Q6_K quality check. A follow-up
[adaptive Q5_K trial](dory2_activation_quant.md#adaptive-q5_k-with-sensitive-q6_k-blocks)
kept sensitive blocks in Q6_K. None of the 17 matrices passed selection.
The default checkpoint is unchanged.

The [group-adaptive FFN up trial](dory2_activation_quant.md#group-adaptive-q4_k-and-gaussian-qbit-p4)
keeps the Q4_K byte budget and switches selected groups of 32 weights
to Gaussian QBit P4. On eight prompts the selected 21 matrices raised
BF16 top-1 agreement from 461 to 464 of 512 positions, with regressions
on three prompts. The separate Metal kernel reached 69.625 tokens/s
at 1395.98 MHz against 75.087 at 1383.24 MHz for native Q4_K_M on code.
Only one run per mode qualified. This remains an opt-in diagnostic.

[SIMD regrouping](dory2_activation_quant.md#simd-regrouping-of-g32-weights)
separates those groups by codec when loading the trial. On code, the
best qualifying split run reached 71.812 tokens/s at 1375.59 MHz,
against 69.795 at 1371.30 MHz for the original hybrid and 83.859 at
1379.80 MHz for native in the same series. Only one run per mode
qualified. Both hybrids generated the same 161 IDs on each of two
prompts. Native Q4_K_M remains the default.

[Compact G32 masks](dory2_activation_quant.md#compact-g32-masks-on-metal)
replace the 96 group IDs with three 32-bit words. The Metal kernel
recovers the original indices in parallel and shares the twelve scale
pairs by SIMD shuffle. Against split, FFN up dispatch time fell by
11.3% and 10.0% in two layer-3 series. Both layouts matched on all
512 predicted IDs and FP32 logit row digests in the teacher test.
The first code series reached 71.447 tokens/s at 1389.13 MHz for
compact and 81.972 at 1378.86 MHz for native. Split qualified only
in a separate series at 72.439 tokens/s and 1393.14 MHz. There is no
matched generation speedup over split. Compact remains opt-in.

[Five linear iterations](dory2_activation_quant.md#five-full-linear-iterations-on-metal)
specialize compact FFN up for the 95.48% of selected rows containing
80 to 95 linear groups. The new Metal kernel shuffles one Gaussian
partial per lane to preserve accumulation order. Layer-3 dispatch
time fell by 5.47% and 5.48% in two series. Without drafting, the
best qualifying runs reached 75.795 tokens/s at 1398.00 MHz on code
and 75.014 at 1389.48 MHz on story, up 1.22% and 1.82% from compact.
Native reached 85.687 tokens/s at 1395.40 MHz on code and 85.587
at 1397.93 MHz on story.
The `five` path remains a diagnostic option.

[Paired Gaussian centroids](dory2_activation_quant.md#paired-gaussian-p4-centroids-on-metal)
decode both P4 nibbles of a packed byte with one 2 KiB lookup table.
In two layer-3 probe series, dispatch time fell by 7.26% and 7.25%
from Five. The installed `table` mode matched Five on 512 teacher-forced
predictions and FP32 row digests, plus every byte of 322 free-generation
logit rows. On 80 decode steps the best qualifying Table run reached
60.930 tokens/s at 1370.36 MHz against 73.265 at 1396.80 MHz for Five.
Only one Table run qualified, with 82.4% GPU busy. No 160-step Table
run met the clock cutoff. Native Q4_K_M stays the default.

[Linear Q4_K unpacking](dory2_activation_quant.md#linear-q4_k-unpacking-with-16-bit-integers)
uses unsigned 16-bit intermediates for the 88.97% of selected G32 groups
with linear codes. The weight layout and FP32 dot products are unchanged.
Layer-3 GPU time fell by 5.81% in the initial probe and 6.44% for the
Crystal-embedded `u16` kernel against Table. Only one run per mode qualified
in the latter comparison. Table and U16 matched at all 512 teacher-forced
positions and on 322 full logit rows during free replay. Across 56 code
steps U16 reached 76.318 tokens/s at 1389.41 MHz, Table 75.716 at
1397.55 MHz and native Q4_K_M 82.406 at 1382.69 MHz.
On the 160-step repeat only native qualified, reaching 85.369 tokens/s
at 1396.72 MHz. U16 remains a diagnostic mode.

[Paired scale conversion and tail decoding](dory2_activation_quant.md#paired-scales-and-a-single-decoder-per-tail-slot)
specialize `u16` for the 95.48% of selected rows with 80–95 linear
groups. Layer 3 FFN up took 3.74% less GPU time. In two 160-step
greedy series without drafting, `paired` reached 80.588 tokens/s on
code and 80.123 on story, up 0.62% and 0.89% over U16. Native Q4_K_M
reached 86.659 and 86.933 respectively. All winners ran at 1398 MHz
with 100% GPU busy. The new mode remains opt-in.

[Direct group IDs](dory2_activation_quant.md#direct-group-ids-for-the-paired-g32-decoder)
let the paired decoder skip reconstruction of the group index table.
The `wide` trial saves 5.05% of the layer-3 projection time at a cost
of 31.5 MiB more storage for the selected matrices. At 56 code steps
without drafting, `wide` reached 79.305 tokens/s at 1398 MHz, `paired`
78.139 at 1391.76 MHz and native Q4_K_M 84.241 at 1377.61 MHz.
At 160 story steps, wide trailed paired by 9.18% with different GPU
utilization, then led by 1.00% in a two-mode repeat with both winners
at 100% GPU busy. The hybrid modes matched across 512 teacher-forced
positions and 322 free replay rows. Neither 160-step code series had
a qualifying wide run. Native Q4_K_M remains the default.

[Compact direct addressing](dory2_activation_quant.md#compact-direct-addressing-for-g32-ffn-up)
reduces the G32 row from 1,872 to 1,792 bytes without a shared index
table. The selected replacement buffers save 19.6875 MiB. Direct
matched Wide on 512 teacher-forced positions and 322 free replay
rows. On 160 greedy steps without drafting, Direct reached 81.491
tokens/s on code and 80.335 on story. Wide reached 82.054 and
80.957, and native Q4_K_M reached 88.014 and 86.992. All winners
ran at 1398 MHz with 100% GPU busy. The native continuations differ.
The new mode is an opt-in memory tradeoff.

[Six-wave G32 decoding](dory2_activation_quant.md#six-wave-g32-decoding-on-metal)
uses the Wide row format and removes 218,490 padded Gaussian and
45,990 padded linear group slots per generated token. The opt-in
`stream` trial matched Wide across 512 teacher-forced positions and
322 replayed predictions, including every FP32 logit. It retained
464 of 512 BF16 top choices versus 461 for native Q4_K_M. The initial
Stream timing series had no qualifying window at 1370 MHz.

[Integer high-nibble extraction](dory2_activation_quant.md#integer-high-nibble-extraction-in-g32-stream)
keeps Stream's weight bytes and replaces the high-code FP32 rescale
with packed integer shifts. The opt-in `shift` trial matched Stream
on 512 teacher-forced positions and 322 free-generation predictions,
including all FP32 logits. Native Q4_K_M remains the default.
The first 18 generation and 39 projection windows missed the clock
or telemetry requirements.

A [GPU-idle repeat](dory2_activation_quant.md#gpu-idle-repeat-of-stream-and-shift-on-m2-max)
admitted 12 of 54 generation windows. On the same 57 predictions,
Stream reached 77.023 tokens/s at 1396.00 MHz, Shift 76.556 at
1387.22 MHz and native Q4_K_M 82.784 at 1398.00 MHz. On 160 code
steps, Shift led Stream with one qualifying attempt each and different
GPU busy times. Neither long repeat yielded a qualifying comparison.
The results leave the relative speed of the G32 decoders unresolved.

[Exact binary16 unpack](dory2_activation_quant.md#exact-binary16-unpack-for-g32-stream)
loads G32 linear nibbles into the mantissa of a half and removes an
exact bias before the FP32 dot. The opt-in `mantissa` trial matched
Stream on 512 teacher-forced positions and both 161-prediction
replays. Its best layer-3 projection took 87.878 µs at 1378.74 MHz.
At 56 greedy steps without drafting, the only series with all three
G32 decoders above the frequency floor gave Mantissa 78.153 tokens/s
at 1381.86 MHz and Shift 77.516 at 1372.09 MHz. With one qualifying
window each and different clocks, the throughput gain is unresolved.
Native Q4_K_M remains the default.

[Dense G32 rows](dory2_activation_quant.md#dense-g32-rows-without-stored-group-ids)
reconstruct group IDs in a SIMD scan. This reduces the packed row from
1,872 to 1,728 bytes, saving 50.625 MiB of packed data across 30 FFN up
visits per token. Dense matched Mantissa on every tested FP32 logit row.
Both retained 464/512 BF16 top choices against 461/512 for native Q4_K_M.
None of the 36 generation windows qualified at the 1370 MHz threshold
with valid telemetry. Dense remains opt-in.

[Register routing for G32 Dense](dory2_activation_quant.md#register-routing-for-g32-dense)
removes the shared ID table and one SIMD barrier per row while retaining
the same packed weights and logits. On 56 matched greedy steps, Routes
reached 70.597 tokens/s at 1383.16 MHz and Dense reached 77.158 at
1388.89 MHz. The `routes` trial is available for diagnostics. Native
Q4_K_M remains the default.

[Folded ranks for G32 Dense](dory2_activation_quant.md#folded-ranks-for-the-g32-dense-table)
computes three table offsets with one packed integer multiply. Fold
matched Dense on all 512 teacher positions and every FP32 logit in two
161-prediction replays. The best FFN up times were 92.639 µs for Fold
at 1379.00 MHz and 92.450 µs for Dense at 1378.70 MHz. This provides
no evidence of a speedup. The `fold` and `fold_all` trials remain opt-in.

[Prime on the two-pass graph](dory2_activation_quant.md#g32-prime-on-the-two-pass-metal-graph)
appends four bytes per Dense row to cache Gaussian counts and flag
ambiguous scales. The opt-in `prime` and `prime_all` layouts keep
the same FFN arithmetic. Prime matched Dense on all 768 BF16 teacher
positions and matched Dense and Fold on every logit in two 161-prediction
replays. It retained more BF16 top choices than Q4_K_M on both prompt
sets, but mean KL rose by 1.82% on four fresh prompts. Only one of four
graph series passed the timing gates for all its modes. Prime reached
51.839 tokens/s at 1374.99 MHz, Dense 56.303 at 1384.70 MHz, Fold
56.261 at 1372.76 MHz and native Q4_K_M 56.991 at 1372.02 MHz.
The reversed series provided no qualifying confirmation.

[Stripe on the two-pass graph](dory2_activation_quant.md#g32-stripe-on-the-two-pass-metal-graph)
reuses six descriptors per lane pair and saves 8,257,536 resident
bytes across 21 matrices relative to Mantissa. The two layouts
matched on 768 teacher positions and had nearly identical projection
times. Stripe peaked at 75.737 tokens/s at 1398.00 MHz without
drafting, below Q4_K_M at 81.300 and 1393.55 MHz in the same series.
Its ranking against Dense reversed when the run order changed.
The `stripe` and `stripe_all` trials remain opt-in.

A [queued command trace](dory2_activation_quant.md#queued-metal-command-timing-for-g32)
put the largest delay before the first GPU command in the four-session
Stripe comparison. With only Stripe loaded the best traced run reached
78.036 tokens/s at 1398 MHz, with 0.028 ms of internal gaps over 56
steps. GPU execution alone averaged 12.513 ms per step in that run.
Use the same number of loaded sessions when comparing implementations.

An [in-command profile](dory2_activation_quant.md#ffn-and-gdp-inside-queued-metal-commands)
found 0.720–0.737 ms of extra FFN up time per token in Stripe across
two launch orders and two sampling granularities. The difference was
concentrated in 30 visits to 21 converted matrices. GDP input projections
took about 3 ms per token on both models. Splitting the encoder perturbs
GPU time. The fastest unsplit controls reached 79.787 tokens/s for Stripe
and 84.668 for Q4_K_M, both at 1398 MHz.

### Testing two more sparse FFN down layers on M2 Max

A separate local candidate enabled the existing sparse Q4_K down path
on layers 49 and 51. On 16-step captures for each of four prompts,
the estimated logical weight reads fell by 15.18–21.93 MB per token
(0.53–0.76%). This counts requested weight bytes, without measuring DRAM
traffic. Resident Metal buffers grew by 43,646,976 bytes. The 24-step
profile retained 14,088 dispatches. The four queued replays matched
644 IDs and 84,410,368 FP32 logits bitwise against the archived control.
All 408 trace tensors at L=1–4 and 17 BF16 reference rows matched.

An L=2, context-512 session alternated both paths for three timed
160-step greedy generations per prompt after warmup, without drafting.
Each timing followed three GPU idle samples at or below 10%. The
fastest qualifying runs at 1370 MHz or higher all recorded 100% GPU
busy time. Only one timing per path qualified on code continuation.
Story had three qualifying controls and two qualifying candidates.

| Prompt | Current tokens/s at MHz | Two more sparse layers, tokens/s at MHz |
|:---|---:|---:|
| Code continuation | 86.218 at 1388.38 | 85.276 at 1388.57 |
| Story | 83.999 at 1397.23 | 84.586 at 1384.02 |

The direction changed between prompts. Leave the sparse layer list
unchanged and remeasure after kernel, GPU or scheduling changes.

### Sharing FFN up and GDP weight panels across 128 tokens on M2 Max

The previous packed GEMM decoded each 64-channel weight panel again
for every 64 tokens. A 512-thread group now shares it across 128 tokens.
Its two halves fill adjacent 64-wide K panels in 32 KiB of threadgroup
memory. For a 3072-wide reduction over the same 64 × 128 output, this
halves the number of weight decodes and reduces group barrier encounters
from 192 (two groups × 48 steps × two barriers) to 48 (one group × 24
steps × two barriers). Each FP32 accumulator still visits K in order.
FFN up writes ReLU² through a separate SIMD matrix fragment, eliminating
two scratch barriers per group. GDP omits the padded 32 channels at the
end of alpha and beta after the final barrier.

The new kernels require complete 128-token tiles in a command, SIMD
width 32 and support for 512 threads per group. The existing packing
thresholds remain 1024 tokens for FFN up and all-Q4_K GDP, and 768 for
GDP with Q6_K V. Only V is packed in the mixed case. An odd number of
64-token tiles or an unavailable larger pipeline keeps the whole packed
command on 64-token tiles. Ineligible workspace and partial 64-token tiles
retain the raw path. The change leaves decode and FFN down alone.

We compared the kernels from `b9af3445` and this change in one release
process per length, using Q4_K_M at L=2 and context 4096. The
[2048-token prompt](#held-out-code-prompt) is the prefix of the
[3968-token fixture](#word-unpacking-for-q4_k-and-q6_k-prefill).
The longer prompt used commands of 2048 and 1920.
Each arm warmed up once. Three timed pairs alternated order. The timer
covered wall time in `Session#append` through first-token readback.
Reset and two subsequent forced tokens were outside the interval.
Before each measured pass, three fresh device utilization readings had
to be at most 10%. All twelve passes cleared the 1370 MHz floor. The
table shows the fastest eligible pass per arm, its active GPU clock
and GPU busy percentage. All four winners were in the first timed pair.

| Prompt tokens | Previous tok/s · MHz · busy | New tok/s · MHz · busy | Change |
|---:|---:|---:|---:|
| 2048 | 908.358 · 1386.05 · 99.7% | 922.216 · 1384.11 · 99.4% | +1.53% |
| 3968 | 897.373 · 1384.19 · 100.0% | 913.208 · 1381.86 · 99.9% | +1.76% |

An isolated 2048-token run included packing and rotated four layers
over 56 calls per timed command. Each of three timed pairs used the
same idle and clock filters, with five untimed calls before each arm.
Both first-pair FFN measurements fell below 1370 MHz and were excluded.
The table gives the best eligible GPU milliseconds per call and active
MHz. All six winners recorded 100% GPU busy.

| Projection | Previous ms · MHz | New ms · MHz | Time saved |
|:---|---:|---:|---:|
| Q4_K FFN up with ReLU² | 15.674 · 1390.19 | 15.143 · 1394.37 | 3.39% |
| All-Q4_K GDP | 19.479 · 1395.52 | 18.289 · 1391.47 | 6.11% |
| GDP with Q6_K V | 18.714 · 1395.68 | 18.265 · 1394.19 | 2.40% |

Separate uninstrumented release builds matched both Q4_K_M
[replay](../scripts/dory2_reference/replay_logits.cr) digests through
position 4096, covering 357 rows and 46,792,704 finite FP32 logits.
Pipeline traces confirmed all three 128-token kernels at 1152 rows and
their 64-token counterparts at 1216. A negative control that read the
first packed K panel twice failed the output comparison for each kernel.
In a separate build with all three new entry points hidden, the long
replay selected the original packed kernels 64, 34 and 34 times for
FFN up, all-Q4_K GDP and mixed GDP respectively. All 129 logit rows
still matched the baseline digest.
These checks cover the tested quantized paths. BF16 remains the quality
reference. Recheck after a device, compiler, checkpoint, tile layout or
scheduling change.

### Sharing FFN down and GDP output panels across 128 tokens on M2 Max

At `0f3f3c10`, the Q6_K FFN down kernel decoded a packed
64-channel panel for every 64 tokens. Q4_K FFN down and GDP output
still decoded GGUF blocks directly. These operations now use the
existing 128-token FP32 GEMM. A workgroup stages two adjacent
64-wide K panels per step. Over a 64-channel by 128-token FFN down
tile, the 12288-wide reduction now encounters 192 group barriers
instead of 768 across two smaller groups. Each accumulator visits K
in the same order. There is no new persistent weight copy.

For these Q4_K projections, packing requires at least 1024 tokens in
complete groups of 128, a 32-byte aligned output, a stride divisible
by eight floats and enough private, non-overlapping scratch.
The same 3072-wide kernel also handles 1024- and 3072-channel
attention projections and the loop state update. Q6_K keeps the
existing packing threshold of 768 and uses the taller kernel only for
complete, aligned, contiguous output tiles. If a 512-thread pipeline
is unavailable, the packed buffer stays on a matching 256-thread
kernel. The terminal 64-token FFN suffix, short prompts, decode and
BF16 paths are unchanged.

In an instrumented PP2048 trace, 26 Q6_K and six Q4_K FFN down
dispatches used the new kernels. The 70 other Q4_K dispatches covered
34 GDP outputs, 34 attention projections and two state updates.
The six 128-token GEMM pipelines accounted for 84.0% of sampled
prefill ticks, including FFN up and grouped GDP input. Packing
accounted for 1.15%. The profiler splits compute passes, so these
shares are diagnostic only.

We timed the first 2048 IDs of the 3968-token fixture in separate
release processes with Q4_K_M, L=2 and capacity 4096. Each process
warmed up once and reset before each pass. The timer covered wall time
in `QueuedSession#append` through argmax. Two following greedy steps
and three full logit digests were checked outside the timer. Each pass
required three fresh GPU load readings at or below 10% before launch.
We ranked the fastest pass per build with an active GPU clock of at
least 1370 MHz, three or more intervals, at least 70% coverage and
at least 70% GPU busy.

The fastest control reached 902.254 tok/s at 1390.21 MHz. The final
build reached 904.463 tok/s at 1391.21 MHz (+0.24%). An earlier
prototype without the Q6_K output offset guard reached 915.896 tok/s
at 1388.43 MHz. The two builds are ranked separately. Only
2 timed passes of the final build qualified. The small
difference between peaks does not establish a repeatable gain or a
new record. The 1050–1100 tok/s PP2048 target remains open.

The quantized Metal suite checked 1152-token dispatch, 1216-token
tails, odd pitches, shifted output views, aligned attention views and guard
regions against narrow GEMMs. Separate builds matched 44 projection
outputs (112,054,784 FP32 elements including edge cases) and both
[replay](../scripts/dory2_reference/replay_logits.cr) digests through
position 4096 (357 rows, 46,792,704 finite logits). Hiding all three
new 128-token entry points switched all 102 dispatches to their
64-token equivalents and preserved the 129-row long replay digest.
These checks compare the same Q4_K_M checkpoint. Recheck after changes
to the device, compiler, checkpoint, tile ABI or command scheduling.

### Eight SIMD groups per packed prefill tile on M2 Max

Build with `-Ddory2_pp_sg8` to split each packed 64-channel by
128-token tile into two 32-channel workgroups. Each uses eight
32-lane SIMD groups and 16 KiB of static threadgroup memory.
Each SIMD group owns 32 channels by 16 tokens, keeping the original
eight FP32 accumulator fragments. The 256 workers each decode 16
weights from the existing pair of packed K64 panels. The K step
stays at 128, with the same two barriers per step and the same
ascending pairs of K8 matrix operations per accumulator. There is
no split-K reduction or new weight format.

Only a selected 128-token pipeline doubles the grid along X. GDP
routes each pair in the original 64-channel units. The unused halves
of the last alpha and beta tiles exit uniformly before the first
barrier. A missing pipeline or insufficient thread capacity selects
the matching 64-token kernel with its original grid. Short prompts,
decode and BF16 keep their existing routes.

The PP2048 trace reached all six SG8 pipelines in 168 dispatches
(32 FFN up, 26 Q6_K and six Q4_K FFN down, 34 grouped GDP inputs
and 70 other Q4_K projections). Metal reported 16,384 bytes per
workgroup for each, down from 32,768. Halving scratch doubles the
number of workgroups and may change activation reuse. These resource
figures alone do not establish an occupancy gain.

The quantized Metal suite passed all 14 examples with the flag on
and off. Against the original build, 44 projection outputs matched
bitwise (112,054,784 FP32 values), as did both replay digests through
position 4096 (357 rows, 46,792,704 finite logits). Hiding the six
SG8 entry points moved all 168 dispatches to their 64-token kernels
and preserved the 129-row replay digest. This checks parity with the
same Q4_K_M model on these inputs.

Using the same PP2048 protocol as above, the best SG8 pass reached
889.266 tok/s at 1374.63 MHz and the control reached 878.961 tok/s at
1374.06 MHz (+1.17% for SG8). Only one of 16 audited SG8 passes
and two of 16 control passes qualified. Both peaks fell below 1370 MHz in a
sensitivity check that included complete intervals at the edges of
the timing window instead of applying the usual 25 ms margins.
The small number of qualifying passes and sensitivity to window
boundaries leave the speed difference inconclusive. SG8 remains
opt-in and the 1050–1100 tok/s goal remains open. Recheck after
changes to Metal, the device, checkpoint, packing or scheduling.

### Shared activations and weight lookahead on M2 Max

Build with `-Ddory2_pp_stage` to try a K32 loop in the six packed
64-channel by 128-token prefill pipelines. Each of 512 workers stages
four weights and eight FP32 activations. Two SIMD groups use each
activation for different output channels. The workgroup uses 8 KiB
for weights and 16 KiB for activations. Between the two K16 products
each worker decodes the next four weights into a private vector,
skipping the last lookahead. Each accumulator keeps its original K8
order. This schedule allows overlap, but the timing data cannot show
whether Metal actually overlapped the instructions.

The direct K128 path stays on by default. Sharing halves logical
activation loads per tile, while the number of group barriers rises
from 48 to 191 at K=3072 and from 192 to 767 at K=12288. The staged
build requires both SIMD columns in one workgroup and rejects
`-Ddory2_pp_sg8`. The existing 64-token fallback remains available.

For PP2048, the best staged pass reached 619.69 tok/s at 1395.70 MHz,
32.76% below the same source with staging disabled (921.67 tok/s at
1384.10 MHz). Five of six passes qualified in each build. The original
`d396ae87` reached 920.72 tok/s at 1383.89 MHz. The closest prototype
assigned all 64 channels and eight tokens to each SIMD group and read
activations directly. It reached 892.67 tok/s at 1383.57 MHz, falling
to 783.94 at 1393.03 MHz with early loads of packed weights. Across
11 builds, 36 of 60 measured passes qualified. Each series ran alone
after three GPU samples at or below 10%, with the same idle check
before each measured pass. Both primary peaks cleared 1370 MHz with
all four clock margins (0, 25, 50 and 100 ms). The 1050–1100 tok/s
goal remains open.

All 44 projection digests matched the original build. The staged
replay matched 46,792,704 finite Q4_K_M logits across 357 rows through
position 4096. The default, staged and SG8 builds each passed the 14
quantized Metal examples. A PP2048 trace reached all six staged kernels
in 168 dispatches. Hiding those entries moved all 168 to their 64-token
fallbacks and preserved the 129-row replay digest. Recheck parity and
speed after changes to the device, compiler, packing or scheduling.

### GDP and adapter prefill on M2 Max

For 64-channel GDP heads the Q/K kernel retains all 64 values in
four-float vectors with four-byte alignment. It adds the squares in
the original scalar order. For 384-channel groups the output kernel
retains 12 gated values per lane and uses SIMD shuffles for the same
reduction tree. Other widths keep the generic paths.

Build with `-Ddory2_pp_adapter` to fold the gate and residual addition
into the two Q4_K adapter projections. This path uses rank 256 and
complete 64-token tiles with aligned inputs. Strict, verifier and
partial-tile paths keep the old projections. In a PP2048 trace the
two passes used 62 pairs of fused projections, removing 124 dispatches
(942 to 818). A packed-input alternative spent the savings on two
packing kernels per pair.

At 1398 MHz the best of three 2048-token delta measurements took
4.331 ms for eight rows per SIMD group, 5.047 ms for four rows and
5.803 ms for two. A separate series at 1398 MHz measured 4.338 ms
for eight rows, 4.347 ms with early key reads and 4.351 ms with
next-token Q/V reads. Neither 16 rows nor vectorized state beat its
matched control. Keep the eight-row recurrence. Each sample averages
192 dispatches, with exact state and output checks outside timing.

The GDP-only prototype peaked at 909.96 tok/s at 1384.31 MHz, versus
907.56 at 1377.75 MHz for the original control (`4d858b2d`). A 0.26%
difference between two peaks is inconclusive. The two residual/RMS
experiments peaked at 894.88 and 864.12 tok/s. All series ran alone
after three consecutive GPU readings at or below 10%, with the same
check before each measured pass. Only passes with at least 1370 MHz
in both active-frequency reconstructions qualified.

Eleven of 60 measured passes cleared all filters. Neither final build
qualified in nine measured passes each. Keep adapter fusion opt-in.
The 1050–1100 tok/s target remains open. The six large packed matrix
kernels accounted for 84.17% of sampled prefill ticks in the control.
Trace percentages are diagnostic and cannot establish wall-time gains.

Both release builds passed all 17 adapter, GDP and quantized Metal
examples and matched 46,792,704 finite Q4_K_M logits bitwise on the
two replay fixtures through position 4096. This establishes parity on
the tested inputs. Recheck after changes to the GPU, compiler, model,
tile geometry or scheduling.

### Paired K8 weight fragments in packed prefill on M2 Max

In a direct 64-channel by 128-token GEMM, each worker contributes 16
weights to two 8-by-8 FP32 fragments that used to be 512 floats apart in
threadgroup memory. Grouping them by K16 and then by channel brings
the stride down to 64 floats. The writer and both matrix readers use
the same layout. Activation loads, ascending K order, 512 threads,
32 KiB of shared memory and the barrier count stay unchanged. Raw
weights, smaller tiles, staged loads and SG8 retain K8-major storage.

Packing each 64-by-64 tile now takes 128 workers instead of 256.
Each worker writes two K16 vectors separated by 32 columns. Q4_K
shares a load across the low and high nibbles. Q6_K shares the
upper-bit stream and still reads the two low streams separately.
Odd Q6_K blocks need two-byte alignment. Destination indices stay
local to the tile even for grouped GDP, where source rows can be
clamped. Tile size and scratch lifetime are unchanged.

The Q4_K_M release runs used two loops, capacity 4096 and the same
2048-token prefix as the previous comparison. Each series ran alone
with one warmup and three measured appends through first-token
readback. Three consecutive GPU samples at or below 10% preceded each
pass. Only peaks at or above 1370 MHz in both clock reconstructions
qualified. The table gives active residency after a 25 ms edge trim.

| PP2048 variant | Best tok/s | GPU MHz | Eligible passes |
| --- | ---: | ---: | ---: |
| Control at `8a183ce9` | 927.50 | 1383.42 | 11/15 |
| Adjacent fragments | 931.58 | 1384.21 | 9/9 |
| Paired Q4_K and Q6_K packing only | 926.75 | 1383.99 | 5/6 |
| Combined | 934.10 | 1384.72 | 5/12 |
| Final rebuild of combined | 931.50 | 1384.37 | 3/3 |

Two combined series peaked at 933.92 and 934.10 tok/s. The higher
peak beat the control by 0.71%. After comment and spacing changes,
the final rebuild led by 0.43%. A layout-only series also trailed a
control series. Such small differences between peaks do not establish
a sustained speedup. The 1050–1100 tok/s target remains open. The
six packed GEMMs accounted for 84.74% of sampled ticks in the combined
trace, versus 1.07% for 168 packing dispatches. Trace shares are
diagnostic and include the effects of splitting compute passes.

The 44 projection checks matched the baseline bitwise. The direct,
staged and SG8 builds passed 17 Metal examples each, including
one-hot inputs at both ends of the K dimension. Two replays matched
all 46,792,704 finite reference logits bitwise through position 4096.
This covers the tested Q4_K_M fixtures. Recheck after changing the
compiler, GPU, model or layout.

### Independent K8 products in the Dory2 prefill GEMM

Build with `-Ddory2_pp_k8` to try a different issue order in the six
packed 64-by-128 pipelines. The default visits both K8 halves for one
accumulator before moving to the next. The experiment loads two
activation fragments and four weight fragments, issues all eight
independent matrix products for a single K8, then advances K. Each
weight fragment serves both token fragments. The number of logical
loads, per-accumulator FP32 summation order, 512 threads, 32 KiB of
threadgroup storage and barriers are unchanged. In mixed GDP the raw
Q4_K projections keep their original schedule. Smaller tiles are also
unchanged. The alternative uses the `_k8` pipeline suffix and cannot be
combined with `-Ddory2_pp_sg8` or `-Ddory2_pp_stage`.

[The graph profiler](../scripts/dory2_reference/profile_graph.cr)
now reports matrix work and effective TFLOP/s for these direct dispatches.
It records the launched grid and uses the K dimension specialized in
each kernel. This includes the masked halves of the GDP alpha and beta
tiles because they finish the K loop before skipping their stores.
The numerator counts two operations per FMA. Sampled pass time includes
operand preparation and the epilogue. The profiler checks paired Metal
clock samples against uptime and checks that the sampled intervals fit
within the prefill commands. The result measures delivered matrix
throughput. It does not measure hardware occupancy or DRAM traffic.

On M2 Max with Q4_K_M and two loops, the profiler found 168 such
dispatches, with 18.514 trillion matrix operations per 2048-token
prompt. They accounted for 84.98% of sampled GPU ticks in the final
default build and 85.09% with K8. The 168 packing dispatches accounted
for 0.97% and 0.94%. These traces are diagnostic only.

The separate speed test used the queued session at capacity 4096.
Each process ran one warmup and three measured appends through the first
token. Each started after three GPU samples at or below 10%. The table
ranks only peaks at or above 1370 MHz in both frequency reconstructions
and reports active-residency MHz with 25 ms trimmed at both ends.

| PP2048 build | Best tok/s | GPU MHz | Eligible passes |
| --- | ---: | ---: | ---: |
| Reference at `eab2a628` | 927.43 | 1390.15 | 8/9 |
| Independent K8 prototype | 933.26 | 1383.40 | 7/9 |
| Standalone K8 branch | 927.79 | 1381.99 | 2/3 |
| Final default | 916.77 | 1377.15 | 6/9 |
| Final `-Ddory2_pp_k8` | 920.52 | 1383.10 | 6/9 |

The prototype led the reference in two series and trailed it in the
third. The final builds use identical source files and differ only by the
K8 flag. The best K8 pass led the final default by 0.41% at a 5.95 MHz
higher active clock. K8 lost the first comparison and won the next two.
Keep the existing schedule by default. The results do not establish a
repeatable gain or reach 1050–1100 tok/s. Under this workload
the six GEMMs alone would require 9.49–9.94 TFLOP/s averaged over the
entire append to reach that range.

Increasing the per-SIMD output to 32 by 32 cut the peak to 178.42 tok/s
with a K128 step and 167.74 with K64. At eight accumulators, switching
to 64 by 8 or 16 by 32 yielded 884.48 and 845.45 tok/s. Contiguous
vector stores with transposed loads at pitches 128 and 16 yielded
692.06 and 706.92 tok/s. These are measured effects of the complete
variants. The tests do not identify a register spill or a bank conflict.

Both final builds matched all 44 reference projection digests at 2048
and 65 tokens and both frozen replay digests covering 46,792,704 finite
logits through position 4096. The default, K8, SG8 and staged builds
each passed 17 Metal examples. The sampled K8 trace used the six
`_k8` pipelines and matched all three uninstrumented output rows bitwise.
Recheck these fixture-scoped results if the model, compiler, launch
geometry, hardware or kernel changes.

## Initial measurements on M2 Max (`0c14198f`)

These results cover the BF16 checkpoint above on Apple M2 Max with 64 GiB
unified memory and Crystal 1.22.3. The native revision is `0c14198f`, based
on `db1a734d`. The reference harness at `04cac65e` used the pinned llama.cpp
graph above. Revision `55f77d15` adds the free-running check. It reproduced
the original five-row L=2 logits exactly. The native implementation borrows
Qwen4's strict argmax and follows its bounded mmap approach. Inkling 2's
resident scratch and ordered command encoding informed the session design.
Dory has its own projections, attention, conditioning and recurrent kernels.

### Numeric evidence

The GPU and reference suite passed 24 examples. The CPU-only build passed
19 examples. Both suites included tests on the real checkpoint. Set
`DORY2_GDP_FUSED=1` for the optimized real GDP replay,
or omit it for the separate-dispatch implementation. A native session uses
the optimized variant. The 15 real Metal update states differed from the
diagnostic reference by at most 2.385e-7. The final convolution history and
the raw convolution output matched exactly. Synthetic tests use nonzero
history, different head groups, altered decay and update order, and lengths
1, 3, 4, 5, 31, 32, 33, 127, 128 and 129.

The fixed IDs are `1,42,123,456,789`. Each row below aggregates the full
five-by-131072 logits. All 20 greedy IDs and all 20 ordered top fives
matched. L=2 predicted `1784,1010,1063,11,1258`.

| L | Max absolute error | Relative L2 | Smallest reference top-two gap |
|--:|--:|--:|--:|
| 1 | 0.00178230 | 6.714e-5 | 0.028566 |
| 2 | 0.00188303 | 6.010e-5 | 0.421146 |
| 3 | 0.00228202 | 6.823e-5 | 0.118031 |
| 4 | 0.00200033 | 6.408e-5 | 0.031633 |

At L=2 the [chat check](../scripts/dory2_reference/check_chats.sh) supplies
only prompt IDs to the reference, with thinking closed and greedy selection.
The six completions matched across 35 generated IDs including all six stops.

| Case | Prompt IDs | Generated IDs including stop | Native output |
|---|---:|---:|---|
| English | 28 | 2 | Paris |
| Russian | 33 | 2 | 4 |
| Code | 34 | 3 | 42 |
| Unicode | 28 | 9 | café 😊 中文 |
| Multi-turn | 58 | 3 | 17 |
| Additional explanation | 34 | 16 | The sky looks blue because sunlight scatters shorter blue wavelengths more effectively. |

The first five chats also have teacher-forced traces with every prompt ID
and all nonterminal generated IDs. Each oracle saw the same 195 positions.
The reported errors are the worst per-trace values. All 19 answer positions
matched both traces, including stop predictions.

| Reference input schedule | Greedy | Ordered top five | Top-five overlap | Max abs | Relative L2 | Minimum gap |
|---|---:|---:|---:|---:|---:|---:|
| One token per call | 195/195 | 195/195 | 975/975 | 0.001730 | 3.522e-5 | 0.003816 |
| All IDs together | 194/195 | 181/195 | 968/975 | 0.226128 | 0.005076 | 0.0000744 |

The batched check exits 1 at history index 21 in `multi`. The same
[near tie changes inside llama.cpp](dory2_reference.md#decomposing-a-near-tie)
when its input schedule changes. Native favors 1010 by 0.037485, serial
llama.cpp favors 1010 by 0.037220 and batched llama.cpp favors 7934 by
0.004622. Preserve the failure when comparing against that specific schedule.
No tolerance was widened. These samples do not establish broader model quality.

The initial verifier also reset the session and replayed the IDs with a
16-token command bound. The last logits and the logits after appending ID
42 matched single-step execution bit for bit on all nine distinct streams
and loop settings. A 33-ID case crossed tile and command boundaries with
chunks 1, 3, 8, 9, 15 and 16. Separate tests cover A/B/A and two interleaved
sessions. Negative probes rejected a diagnostic graph, truncated logits and
a NaN. A changed stop ID failed the free-running comparison.

```sh
REF=/opt/mldata_ssd/cogni-ml/dory2-astra/build/bin/dory2-reference
scripts/dory2_reference/check_chats.sh "$DORY2_GGUF" "$REF"
scripts/run_safe.sh build/dory2_verify 200 16384 "$DORY2_GGUF" \
  "$OUT"/{english,russian,code,unicode,multi}-serial
# This returns 1 on the recorded history disagreement.
scripts/run_safe.sh build/dory2_verify 200 16384 "$DORY2_GGUF" \
  "$OUT"/{english,russian,code,unicode,multi}
```

### Initial matched performance

Use one process at a time with the same IDs on both engines. The 28 prompt
IDs encode the Unicode chat above. The eight decode IDs are its nonterminal
answer. Each sample clears state before timing and runs one sequence at
L=2 with per-loop FP16 KV, context 4096 and no flash attention. The prefill
computes the last logits. Native timings include the GPU argmax and ID
readback. The oracle synchronizes after logits with no sampling. There are
no tensor trace copies in either benchmark.

```sh
prompt=10,25708,1010,11,1010,10,3263,1010,88427,2342,1593,3403,10693,1058,35858,119685,1152,1138,30549,11449,11,1010,10,1503,19464,1010,12,13
decode=3173,1102,1337,119685,1152,1138,30549,11449
for exe in build/dory2 "$REF"; do
  RUN_SAFE_PASSTHROUGH_STDIO=1 scripts/run_safe.sh /usr/bin/time 180 16384 \
    -l "$exe" --model "$DORY2_GGUF" --loops 2 --ids "$prompt" \
    --bench --decode-ids "$decode" --warmup 1 --repeat 3
done
```

| Engine | Prefill min / median ms | Prefill tokens/s | 8-step decode min / median ms | Decode tokens/s |
|---|---:|---:|---:|---:|
| Crystal + Metal | 334.44 / 334.90 | 83.61 | 310.49 / 311.42 | 25.69 |
| Pinned llama.cpp | 113.64 / 115.04 | 243.40 | 285.97 / 286.08 | 27.96 |

Median native latency per decode step was 38.93 ms, versus 35.76 ms in the
reference. Metal command-buffer timestamps accounted for median 327.44 ms
of prefill and 305.68 ms of decode. Both phases spent over 97% of the
measured interval on GPU. This prefill gap motivated the GEMM work above.

| Native change | Median prefill ms | Median 8-step decode ms |
|---|---:|---:|
| Initial row-by-row path, `78a687a6` | 1576.17 | 473.41 |
| Three ordered GDP updates in one SIMD pass, `1899bf65` | 1367.76 | 410.09 |
| Two projection rows per SIMD group, `7ca31bf8` | 1009.41 | 310.83 |
| Eight-token tiles, up to 16 per command, `0c14198f` | 334.90 | 311.42 |

Within the tiled build, command bounds of 4, 8 and 16 yielded prefill
medians of 514.97, 400.24 and 336.97 ms in a separate sweep. Each tile
reuses the BF16 weights with FP32 activations and the single-token
accumulation order. GDP and KV still advance in token order within each
logical visit. Condition vectors are computed once per (iteration, L) and
session. The GDP shader keeps two state elements per lane across all three
updates and writes the final row once. Hardware spill counters were
unavailable. Runtime shader compilation succeeded, but the optional offline
Metal toolchain was absent. Unprivileged GPU frequency and temperature
readings were unavailable. The machine reported 90% memory free at both
benchmark starts. The top background CPU user was a VM at 5.7% and 32.3%
respectively, with a mail client at 12.8% during the latter snapshot.

Fresh benchmark processes reported 636.72 ms native initialization and
496.82 ms reference loading. The start points differ slightly. Across
three new native CLI processes with the Unicode prompt, load time was
628.43 / 628.97 ms minimum / median. Time to the first selected ID was
1178.32 / 1182.82 ms including load, tokenization and first-use pipelines.
The CLI prints complete text at the end. The OS file cache was warm. The
warm native model-only time to the first ID is the prefill row above.

At L=2 the mapped GGUF is 8,243,634,912 bytes. The session has 144 MiB KV,
25.5 MiB GDP matrices, 4.38 MiB convolution history, 3.72 MiB scratch
including logits and 2.33 MiB precomputed modulation/entry vectors before
allocator padding and argmax storage. Metal reported 8,425,390,080 bytes
allocated at native initialization. The measured macOS peak process footprint
was 228.34 MiB native and 315.02 MiB reference. Maximum RSS was 59.47 and
8208.52 MiB respectively. These process counters account for mapped GPU pages
differently and cannot be used as total unified-memory peaks or evidence of
a corresponding memory saving.
