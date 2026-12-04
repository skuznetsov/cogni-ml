# Qwen4-35B-A3B text prototype

The native Crystal and Metal CLI runs the 40 base text blocks on Apple Silicon.
It accepts one raw prompt and emits a greedy continuation. The decoder accepts
up to 128 input tokens per session, including generated tokens fed back to
produce the next token. The supported checkpoint is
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

This CLI is a single-session, short-context text prototype. Multimodal input,
MTP, batching, and chat templates are outside this scope. The reference for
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

The pinned checkpoint keeps up to 2,048 positions in QSA with four positions
per pooled group. The first complete group that causes pruning arrives at
2,052 input tokens, beyond this prototype's context limit.
