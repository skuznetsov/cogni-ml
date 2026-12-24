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
Thinking is enabled by the template unless `--no-thinking` is passed. The
tokenizer adds no automatic BOS/EOS. Generation stops on 2 or 11, including
the stop ID in diagnostics and excluding it from displayed text. A token
limit may cut a UTF-8 sequence short, so the CLI replaces incomplete bytes on
display. Full IDs remain available. Sampling and tool calls are unsupported.

Weights are read-only, page-aligned windows of a single mmap, each at most
1 GiB. Sessions may share weights on one thread. Close sessions before weights.
One session owns its KV, GDP history and state, scratch and precomputed
modulation vectors for each (iteration, L). Reset zeros history and GDP and
hides stale KV rows until they are overwritten. Each chunk synchronizes before
the next command. Trace copies are opt-in, valid only for the last traced
single-token step. The CLI skips the vocabulary projection on intermediate
prompt tokens. The context setting is an allocation limit.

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
DORY2_REFERENCE_TESTS=1 DORY2_GPU_TESTS=1 scripts/run_safe.sh "$(command -v crystal)" 240 16384 \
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

The initial single-row engine matched all 20 greedy and ordered top-five
predictions for the five-token fixture at L=1..4, worst logit error 0.002283.
On five additional L=2 chats, the 60-token conversation exposed a discrepancy
at input index 21. Batched llama.cpp predicted 7934, native predicted 1010,
reference margin 0.004622. The three answer predictions matched (17 and EOS).
Keep this case as a regression probe for the effect of projection precision.
