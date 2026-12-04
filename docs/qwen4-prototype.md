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

### Metal prefill chunks

`--prefill-batch N` groups up to four prompt positions into each layer's
command sequence. Each layer processes those positions in causal order.
The windowed graph retains one packed expert slot per active position
between its router and expert commands. The output head reads the final
prompt position, and generated tokens advance one position at a time.

For windowed prefill, add `--metal-graph --prefill-batch 4` to the CLI
invocation.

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

The next throughput slice keeps the existing 2,056-position bound. A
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

Multi-token projection paths must preserve causal GDN, QSA, and PLE state,
including across a partial chunk and the first QSA pruning position.
Compare complete logits at multiple chunk widths and keep the existing
scalar path as the decode reference. A context or buffer limit remains
enforced when a weight mode cannot admit a requested width.

MTP draft discovery and measurement precede speculative state mutation.
The evidence for integration is strict greedy parity and elapsed time per
committed output token against the fast scalar baseline. It includes draft,
verification, and the measured cost of handling rejected candidates.
