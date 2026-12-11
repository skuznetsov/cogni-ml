# Apple Silicon text inference results

PP is prompt processing throughput and TG is token generation throughput, both
in tokens per second. Each pair is **median / maximum** from the same samples.
The Apple Silicon suite uses in-process Release builds and keeps GPU timing
and validation out of scored runs. These measurements describe native
inference. The HTTP guides list the server defaults.

## Matched macOS suite

The Macs ran on AC power with 64 GiB of unified memory. Each cell summarizes
three measured samples. Suffix PP appends 2,048 tokens after a resident
2,048-token prefix and includes attention over that prefix. TG measures from
the first output token to the last of 128 generated tokens. The code prompt
has 1,536 tokens and the prose prompt has 96. Greedy processes one token per
step.

### Qwen4-35B-A3B on M2 Max and M5 Max

Both chips used the same UD-IQ4_XS GGUF shards and FP16 KV at revision
`7ced5c8060c2`.

| Chip | Warm suffix PP, W2048 | Code greedy TG | Prose greedy TG | Code MTP TG | Prose MTP TG |
| --- | ---: | ---: | ---: | ---: | ---: |
| M2 Max, 38 GPU cores | 827.07 / 827.78 | 60.09 / 60.10 | 62.35 / 63.44 | 83.24 / 83.76 | 73.92 / 74.45 |
| M5 Max, 40 GPU cores | 1,515.25 / 1,519.68 | 101.27 / 101.87 | 104.24 / 104.41 | 150.02 / 150.32 | 126.07 / 126.11 |

MTP verifies two rows per round and produced the same token IDs as greedy on
each chip for both fixtures. Code output IDs also match across chips. Prose
output IDs differ across chips. The separate steady TG metric starts at the
second output token and peaked at 158.25 tok/s for MTP code on M5 Max.

### Inkling 2 Mini on M2 Max and M5 Max

Both chips ran `v0.42.0` (`22c9e779`) with matching IQ4_NL GGUF SHA-256,
FP32 KV and fixed three-pass inference. The M2 Max build used Crystal 1.22.3
and the M5 Max build used Crystal 1.22.2.

| Chip | Fresh PP, W2048 | 8K PP, W2048 | Warm suffix PP, W2048 | Code greedy TG | Prose greedy TG |
| --- | ---: | ---: | ---: | ---: | ---: |
| M2 Max, 38 GPU cores | 706.84 / 708.35 | 661.94 / 662.08 | 671.11 / 671.15 | 33.96 / 34.00 | 36.36 / 36.42 |
| M5 Max, 40 GPU cores | 1,081.51 / 1,083.26 | 1,014.54 / 1,032.31 | 1,026.80 / 1,045.39 | 52.51 / 52.70 | 57.14 / 57.16 |

Fresh PP starts from an empty context, and the 8K result covers all 8,192
prompt tokens in four W2048 blocks. Two of the three fresh W2048 samples on
M5 Max exceeded 1,000 tok/s. The third measured 906.92 tok/s.

The prompt ID digests matched in every case, and all 128 code output IDs
matched across chips. The prose output ID digests differed, so the prose TG
cells describe the continuation generated on each chip. The strict comparator
rejects that case.

[Reproduce the suite and compare JSON reports](macos-benchmark.md).

## Warm W2048 and external engines on M2 Max

### Qwen4-35B-A3B

The v0.42.0 engine at `8dd5e400` processed a standalone W2048 code prompt
at **1,010.53 / 1,012.77 tok/s** on M2 Max with UD-IQ4_XS and FP32 KV. The
three measured runs reused one resident decoder after resetting its context.
The first run warmed the decoder and was excluded from throughput. All four
runs returned identical logits and token IDs.

On a standalone warm 2,048-token code prompt, the routed-MoE release panel
recorded a median of **1,008.0 tok/s** on UD-IQ4_XS. That experiment used
revision `900873c9` and four pairs. Its published summary records the median.
This prefill starts from an empty context with warm weights. The matched
macOS suffix already has a 2,048-token prefix.
[Warm W2048 route experiment](qwen4-prototype.md#run-only-the-final-rows-routed-experts-for-w2048-output).

The same-checkpoint external panel below used three repeats on M2 Max and a
2,048-token Crystal prompt. PP is prompt IDs divided by time to first token.
Native timings are in process. llama.cpp timings include the localhost HTTP
request. Both llama.cpp W2048 rows use Flash Attention.

| Engine | Batch | KV | PP median / max |
| --- | ---: | --- | ---: |
| Cogni-ML at `0275d923` | W2048 | FP32 | 948.87 / 952.34 |
| llama.cpp b13000 at `8b8de44c2` | W2048 | FP16 | 895.10 / 910.77 |
| llama.cpp b13000 at `8b8de44c2` | W2048 | FP32 | 889.83 / 902.43 |
| llama.cpp b13000 at `8b8de44c2` | W512 | FP32 | 829.76 / 842.70 |

[Same-checkpoint prefill and decode panel](qwen4-prototype.md#matched-w2048-crystal-prefill-against-llamacpp).

The historical same-GGUF decode panel below used 128 output tokens. Crystal
had 1,536 prompt tokens and prose had 88. This panel and the macOS suite use
different prose fixture lengths. The public experiment records medians.
The historical Ollama entry came from a separate session on the same Crystal
prompt, GGUF and output length.

| Engine and mode | Crystal TG median / max | Prose TG median / max |
| --- | ---: | ---: |
| Cogni-ML at `0275d923`, greedy | 45.25 / — | 47.02 / — |
| Cogni-ML at `0275d923`, native MTP | 63.19 / — | 57.13 / — |
| llama.cpp b13000 at `8b8de44c2`, greedy, FP16 KV | 55.27 / — | 56.53 / — |
| Ollama, same-GGUF historical run | 66.61 / — | — |

[Decode panel](qwen4-prototype.md#matched-crystal-and-prose-generation) ·
[Ollama reference](qwen4-prototype.md#paired-qsa-projections-and-a-narrow-mhc-epilogue).

A later oMLX panel used the same Crystal prompt IDs as Cogni-ML and a
different oQ4e-mtp checkpoint. Both engines verified MTP against their
own greedy output. Cogni-ML ran from the long-prefill development branch
at `70e5a5c2`. PP uses a warm resident model without prefix reuse. TG
uses a 1,536-token code prompt and 128 decode intervals. The cold Cogni-ML
TG trial included first use of the decode pipelines, so the table reports
one warm TG sample for that row.

| Engine and checkpoint | W2048 PP median / max | Greedy TG median / max | MTP depth 1 TG median / max |
| --- | ---: | ---: | ---: |
| Cogni-ML at `70e5a5c2`, UD-IQ4_XS | 1,012.72 / 1,013.57 | 57.41 / 57.41 | 82.72 / 82.72 |
| oMLX at `8afab1cf`, oQ4e-mtp | 909.65 / 909.70 | 77.25 / 78.69 | 92.78 / 93.57 |

Cogni-ML has three warm PP samples. The oMLX cells each have two samples.

### Inkling 2 Mini

The external panel used a 2,048-token code prompt with three repeats and
128 decode advances. A separate 32,768-token run provides one sample per
engine. The Cogni-ML row is from the long-prefill development branch. Each
engine ran three passes with speculation disabled. PP measures prompt
processing throughput.

| Engine | Checkpoint | 2K PP median / max | 2K TG median / max | 32K PP, one run | 32K TG, one run |
| --- | --- | ---: | ---: | ---: | ---: |
| Cogni-ML at `70e5a5c2` | IQ4_NL GGUF | 601.34 / 745.75 | 31.77 / 33.51 | 544.05 | 26.28 |
| Strata at `3f72fa282` | IQ4_NL GGUF | 402.39 / 403.61 | 16.72 / 16.73 | 343.51 | 15.59 |
| llama.cpp at `0a59041a3` | IQ4_NL GGUF | 275.88 / 279.14 | 25.99 / 26.69 | 68.26 | 9.66 |
| oMLX 0.8.6rc1 at `8afab1cf` | oQ4e-mtp | 623.80 / 643.10 | 53.68 / 54.47 | 596.30 | 47.43 |
| Locals at `560f452` | MLX research checkpoint | 532.13 / 539.76 | 29.23 / 29.27 | 370.75 | 26.47 |

In the external panel, Cogni-ML used W2048 prefill and FP16 KV. llama.cpp
used batch and microbatch sizes of 2,048 with Flash Attention disabled.
The GGUF comparisons use a shared
continuation fixture for decode. oMLX used MLX 0.32.5 and generated its own
continuation. oMLX and Locals are comparisons with their respective checkpoint
and execution stack.

## Serve locally

- [Qwen4-35B-A3B OpenAI-compatible server](qwen4-serving.md)
- [Inkling 2 Mini OpenAI-compatible server](inkling2-serving.md)
