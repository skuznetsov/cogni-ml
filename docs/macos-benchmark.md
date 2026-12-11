# Apple Silicon benchmark

Run the same Release build, GGUF files, and workloads on each Mac. The runner
uses the native Metal decoders. It collects passive Metal command timings on
warmup and runs a separate Qwen4 kernel replay. The measured passes use
monotonic wall time with GPU timing and Metal validation disabled. See the
[published results](text-inference-benchmarks.md) for measured medians and maxima.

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
Each case has one diagnostic warmup and three measured samples by default.
Only measured samples contribute to the performance statistics.
Samples run serially, alternating the order of the cases each pass.
Use `--repeats 1` on both machines for a quick checkout test. Use the default
for comparison and inspect the min/max spread alongside the median.

## Share your results

Select the model, enter your Apple chip, and upload the complete JSON file
written by `--output`.
[Submit a benchmark result on GitHub Issues](https://github.com/skuznetsov/cogni-ml/issues/new?template=benchmark-result.yml).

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

## Warmup diagnostics

Each case records `warmup_profile` in the JSON, with separate `prefill` and
`decode` phases where applicable. The prefill phase ends at the first emitted
token for generation cases. The decode phase runs from that token until the
generation call returns, including any final cache resolution. Model setup and
the untimed prefix in `pp-2048-after-2048` are outside the profile.

Each phase reports wall time, the union of Metal command execution intervals
(`gpu_ms`), that union as a percentage of wall time (`gpu_busy_pct`), and the
remaining wall time (`uncovered_ms`). Stage totals and command counts distinguish
normal model work (`target`) from Qwen4 MTP seed (`draft_seed`) and proposal
(`draft`) work. MTP seed work after the first token appears under decode.
Stage times can overlap and should be read separately from the phase total.
If a timestamp is missing, the affected GPU totals are omitted and the
affected stage reports its untimed command count.

Warmup phases also report these intervals in milliseconds.

- `ple_read_ms` is the union of Qwen4's host PLE gather intervals, including
  row lookup and copies. The direct mmap path reads and dequantizes in one
  pass, so the interval includes both. Inkling does not use PLE.
- `command_encode_ms` covers the lifetime of host compute and blit encoders,
  including pipeline lookup or compilation inside those intervals.
- `gpu_start_wait_ms` sums the time from entering Metal's `commit` to GPU
  execution start for each command. `first_gpu_start_wait_ms` reports the
  same interval for the first command submitted in the phase.
  `first_commit_ms` is the time spent inside that command's `commit`.
  GPU execution can start before `commit` returns. Start waits require valid
  Metal timestamps. Small negative values can reflect timestamp uncertainty.

These intervals can overlap each other and GPU execution. They do not add up
to `uncovered_ms`, and a long submit-to-start interval alone cannot identify
first-use mapping as its cause. GPU coverage measures command execution time
without measuring core occupancy or individual kernels. Use warmup to
diagnose delays and the clean samples to compare PP/TG.

### Qwen4 kernel diagnostics

The Qwen4 runner collects a separate replay after the last measured sample.
It writes three profiles under `kernel_profiles`. Each profile checks its
output ID against the regular warmup. Placing the replay last also preserves
the regular warmup's first-use Metal measurements.

| Profile | Capture |
| --- | --- |
| `prose-w1` | One greedy target step at position 96 |
| `prose-w2` | First two-row MTP target verification at position 96, excluding the draft |
| `pp-w2048` | The 2,048-token code prefill, including the final logits head |

Rows in `kernels` group launches by pipeline and launch geometry. They include
the grid, threadgroup shape, SIMD width, maximum pipeline threads per
threadgroup, static and dynamic threadgroup memory, timed launch count, and
summed GPU milliseconds. An indirect dispatch has a null grid because its
threadgroup count comes from a GPU buffer. `available_counter_sets` describes
what the device exposes, and `sampled_counter_sets` describes what the replay
could collect. Unsupported or missing samples provide no measurement.

Metal devices that support dispatch-boundary sampling keep the original
encoder structure and insert counter samples around each dispatch. Devices
with only stage-boundary sampling use a serial, one-dispatch-per-encoder
replay. The report identifies the sampling method. Compare durations using the
same method and launch geometry. Instrumentation affects scheduling and
cache behavior, so these durations are diagnostic. The scored PP/TG samples
run with the counters disabled. Launch geometry can reveal a small grid or a
partial SIMD group, while measured occupancy requires appropriate hardware
counters.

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
The comparison shows each machine's median and best measured value, with
speedups for both. Best means the highest token rate or the lowest latency.
Each best value comes from that metric's fastest sample and may come from a
different sample than another metric's best. Speedup above 1 means the
candidate is faster for both rates and latencies.
