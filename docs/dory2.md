# Dory 2.0 4B on Apple Silicon

Experimental, batch one. Target the NVIDIA [BF16 GGUF](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF/tree/a08b6fd522cfca5b2a5d63cb075073da944125c9)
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

Out of scope for this path are last-loop KV, speculative execution, persistent
prefix reuse, quantization and batched requests. A change of L starts a new session.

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
