# Apple Silicon benchmark

Run the same Release build, GGUF files, and workloads on each Mac. The runner
uses the native Metal decoders. It measures monotonic wall time with Metal
profiling and validation disabled by the launch environment.

## Run

Use a clean checkout of the same commit on both machines. Requirements are
Python 3.8 or later, Crystal, the macOS command-line developer tools, and enough
unified memory for the selected resident checkpoint. Each invocation builds
the native runner from source.

```sh
python3 scripts/macos_benchmark.py run qwen4 \
  --model /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --ple /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf \
  --output build/bench-results/qwen4-m5-max.json
```

Qwen4 uses the MTP weights included in the backbone. Use the same backbone
revision for both runs. For Inkling 2 Mini, keep the same GGUF quantization
and use the fixed three-pass suite:

```sh
python3 scripts/macos_benchmark.py run inkling2 \
  --model /path/to/Inkling-2-Mini-IQ4_NL.gguf \
  --output build/bench-results/inkling2-m5-max.json
```

Start from a quiet machine and keep other GPU workloads closed. Use comparable
power modes and model storage if the goal is to isolate the chip. The report
records power source and mode at the start and end,
macOS and SDK versions, Crystal and Clang versions, chip, cores, and memory.
Each case has one discarded warmup and three measured samples by default.
Samples run serially, alternating the order of the cases each pass.
Use `--repeats 1` on both machines for a quick checkout test. Use the default
for comparison and inspect the min/max spread alongside the median.

## Workloads and metrics

| Case | Prompt tokens | Generated tokens | What it measures |
| --- | ---: | ---: | --- |
| `pp-2048` | 2,048 | 0 | Prompt processing and final logits |
| `pp-8192` | 8,192 | 0 | Longer prompt processing, including sparse QSA for Qwen4 |
| `pp-2048-after-2048` | 2,048 | 0 | Additional prompt processing after an untimed 2,048-token prefix |
| `code-greedy` and `code-mtp` | 1,536 | 128 | Code continuation |
| `prose-greedy` and `prose-mtp` | 96 | 128 | Prose continuation |

The suite tokenizes fixed synthetic code and prose. Generation runs for
exactly 128 tokens, so the benchmark continues past EOS if encountered.
Qwen4 uses fast prefill with batch 2,048 for prefill-only cases and batch
1,536 for generation, an FP16 KV cache, and fixed MTP in the MTP cases.
Inkling uses fast prefill and an FP32 KV cache. It runs the greedy cases.
Qwen4 opens a fresh decoder for each sample. Its fresh-sequence PP and TTFT
can include Metal's first-use mapping cost even after the suite warmup.
Inkling resets its sequence between samples and keeps its model resident.

- **PP** is prompt tokens divided by prefill wall time. It includes the final
  logit readback. The 8,192-token rate covers the whole prompt.
- **TTFT** is wall time through emission of the first ID. **TG** measures
  from that ID to the last. **First gap** exposes the latency between the first
  two emitted IDs. **Steady TG** measures from the second ID to the last.
  For Qwen4 MTP, final prompt-chunk draft seeding falls inside the first gap.
- **E2E** is wall time from starting prefill to emitting the final ID. All
  timed intervals exclude model setup, tokenization, and hashing.

## Compare

Copy only the JSON reports back from the second machine.

```sh
python3 scripts/macos_benchmark.py compare \
  build/bench-results/qwen4-m2-max.json build/bench-results/qwen4-m5-max.json
```

The comparator checks the source commit, suite settings, repeat count, and
SHA-256 of the GGUF contents, independent of the file paths. It also checks
prompt and continuation ID digests. The Qwen4 suite checks MTP against greedy
locally for both prompts. If a cross-machine continuation differs, pass
  `--case pp-2048 --case pp-8192 --case pp-2048-after-2048` to compare only
  matching prefill workloads.
Speedup above 1 means the candidate is faster for both rates and latencies.
