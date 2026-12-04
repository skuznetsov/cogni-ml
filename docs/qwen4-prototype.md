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
in place while the CLI is running.

## Memory and scope

Metal runs matrix-vector projections and the routed and shared experts. Crystal
keeps the attention cache, recurrent state, hyper-connections, PLE history, and
token selection. Backbone matrices stay quantized and use temporary file-backed
Metal views. PLE reads only the selected compressed rows from its separate
shard. One token uses 16 rows, 1,152 compressed bytes before read coalescing;
macOS can retain file pages between requests.

This CLI is a single-session, short-context text prototype. Multimodal input,
MTP, batching, and chat templates are outside this scope. The reference for
the layer order and tensor layout is
[llama.cpp qwen4exp](https://github.com/ggml-org/llama.cpp/blob/74e7f44650e264c311e777cd894e24f9847dc050/src/models/qwen4exp.cpp).

## Checkpoint validation

On an Apple M2 Max with 64 GiB, the CLI matched the reference byte for byte and
by token ID with one-token batches, greedy sampling, and MTP disabled.

| Prompt | Generated token IDs | End-to-end time | Max RSS |
| --- | --- | ---: | ---: |
| `The capital of France is` | `11751 13 561 6511 314 9338 369 524` | 28.48 s | 314.5 MiB |
| `Столица Франции —` | `198528 16467 1892 170634 22346 172466 200500 200998` | 25.90 s | 306.0 MiB |
| 122 copies of ` one` followed by ` The capital of France is` | `11751 13` | 293.00 s | 231.0 MiB |

The last case fills all 128 context slots with 127 prompt tokens and one
generated token fed back into the decoder. System swap usage was unchanged
before and after each run. RSS is the process resident-set measurement from
`/usr/bin/time -l`. It does not include all system file-cache usage or establish
peak system-wide memory pressure. The 32 GiB target still needs a run on a
machine with that capacity.
