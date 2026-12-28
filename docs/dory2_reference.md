# Dory 2 reference traces

The reference executable uses the NVIDIA-linked llama.cpp fork at
`c7a2009584dce855eb7dece379010e89f1ceb521`. It is an offline validation and
benchmark tool. The native inference path does not link to it.

## Persistent workspace

Keep the reference checkout, builds, experiment inputs and logs on the mounted
SSD at `/opt/mldata_ssd/cogni-ml/dory2-astra`. The model files and reference
traces have a separate directory under `/opt/mldata_ssd/models/dory2`.
Use a filesystem that supports Unix symlinks and executable permissions.

Older benchmark scripts, checksum lists and the original reference binary's
library search path still use `/private/tmp/dory2-astra`. If the temporary
link disappears after a reboot, mount the SSD and run this once before using
those artifacts. It leaves any occupied path untouched.

```sh
python3 - <<'PYTHON'
from pathlib import Path
root = Path("/opt/mldata_ssd/cogni-ml/dory2-astra")
link = Path("/private/tmp/dory2-astra")
if not (root / "build/bin/dory2-reference").is_file() or not (root / "llama.cpp").is_dir():
    raise SystemExit("Mount the SSD and check the Dory reference workspace")
if link.is_symlink() or link.exists():
    if not link.is_symlink() or link.resolve() != root.resolve():
        raise SystemExit(f"Refusing to replace {link}")
else:
    link.symlink_to(root, target_is_directory=True)
PYTHON
```

## Build

For a fresh checkout, use the commands below. For a rebuild after moving a
CMake tree, choose a new build directory because the old cache contains
absolute paths. The instrumentation script checks
the commit and refuses to overwrite unrecognized changes to the upstream file.
It changes only `src/models/dory2.cpp` in that checkout. The default graph
keeps the fused GDP operation. The extra labels do not change tensor values.

```sh
WORK=/opt/mldata_ssd/cogni-ml/dory2-astra
test -d /opt/mldata_ssd || exit 1
mkdir -p "$WORK"
git clone --no-checkout https://github.com/shan18/llama.cpp.git "$WORK/llama.cpp"
git -C "$WORK/llama.cpp" checkout --detach c7a2009584dce855eb7dece379010e89f1ceb521
scripts/dory2_reference/build.sh "$WORK/llama.cpp" "$WORK/build"
file "$WORK/build/bin/dory2-reference"
```

The build requires Apple Silicon, Xcode command-line tools, CMake and Python 3.
It enables Metal, targets arm64, and limits the safe build to five jobs.
The executable rejects a missing Metal device and requests all layers on GPU.
Keep the llama.cpp load log as evidence of actual layer offload. The scheduler
can still use CPU operations or host-mapped tensors.

## Model and traces

The official BF16 GGUF from revision
`a08b6fd522cfca5b2a5d63cb075073da944125c9` is 8,243,634,912 bytes with
SHA-256 `9cbc59e3100d768affe4372fb0cc5cbc2ed28c3e19529171aadd254f344ccd17`.
Check the digest before comparing results. Neither weights nor traces belong
in Git.

```sh
MODEL=/opt/mldata_ssd/models/dory2/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf
WORK=/opt/mldata_ssd/cogni-ml/dory2-astra
REF="$WORK/build/bin/dory2-reference"
OUT=/opt/mldata_ssd/models/dory2/reference
shasum -a 256 "$MODEL"
RUN_SAFE_PASSTHROUGH_STDIO=1 scripts/run_safe.sh "$REF" 600 32768 \
  --model "$MODEL" --loops 2 --ids 1,42,123,456,789 --trace-dir "$OUT/l2-new" \
  > "$WORK/trace-l2-new.log" 2>&1
```

Run `--loops 1`, `3` and `4` in separate invocations to cover each
conditioning budget. The harness overrides `dory2.num_loops` and
`dory2.recurrent_kv_cache_mode` using llama.cpp metadata overrides. It uses
batch size one, context 4096, FP16 K/V, and explicit non-flash attention by
default. Use `--flash 1` only when both sides use the same setting. The
token IDs are passed directly and are never retokenized. A trace directory must
be empty. An interrupted or failed run can leave partial output, which must
not be treated as a complete trace. A successful run writes `run.json` last.

Each `manifest.jsonl` entry names a raw little-endian float32 file. Shape is
in ggml axis order, with axis 0 contiguous in the saved file. The recorded
source strides describe the original tensor and do not apply to the packed
file. For `[3072, 5, 1, 1]`, consecutive blocks of 3072 values correspond to
successive tokens. Logits contain a full vocabulary block per token.

The principal names are listed below.

| Name | Meaning |
| --- | --- |
| `dory_gdp_residual_in-0` | First GDP layer input before RMSNorm |
| `dory_gdp_input-0` | First GDP input after layer normalization |
| `dory_gdp_{q,k,v}_proj-0` | Raw projections before convolution |
| `dory_gdp_conv_input-0` | Concatenated convolution history and input |
| `dory_gdp_conv-0`, `dory_gdp_conv_silu-0` | Convolution output before and after SiLU |
| `dory_gdp_{q,k,v}-0`, `dory_gdp_decay-0`, `dory_gdp_beta-0` | Inputs to the delta operation, with repeated heads |
| `dory_gdp_state_in-0`, `dory_gdp_state_out-0` | Initial and final GDP matrix state |
| `dory_gdp_delta_out-0`, `dory_gdp_gated_norm-0`, `dory_gdp_out-0` | Delta output, gated and normalized output, and projected output |
| `l_out-{i}` | Residual after virtual layer `i` for selected physical layers |
| `dory_mlp_*`, `dory_attn_*` | First MLP and full-attention intermediate values |
| `dory_loop_{input,entry,output,state}-{k}` | Loop boundaries; entry exists from loop index 1 |
| `result_norm`, `logits` | Final normalized hidden states and vocabulary logits |

Virtual indices follow 14 input layers, 24 layers per loop, then 14 output
layers. Loop indices in trace names start at zero. GDP head repetition and
convolution packing follow the pinned graph. A trace may include additional
intermediates from the instrumentation. Older traces created before
`dory_gdp_residual_in-0` was added do not include that file.

## Serial traces

Use `--serial` to process one token at a time, synchronizing after each call
and retaining the same live sequence memory. This mode writes the rowwise
intermediates captured by the native verifier and one packed logits row per
input ID. GDP matrix states, convolution history and other non-rowwise tensors
are omitted. The manifest uses packed aggregate strides for these rows. The
`run.json` file records `serial: true` and is written after all rows succeed.
The mode uses the same Metal backend and model settings as a regular trace.
It cannot be combined with `--steps` or `--bench`.

```sh
RUN_SAFE_PASSTHROUGH_STDIO=1 scripts/run_safe.sh "$REF" 1800 32768 \
  --model "$MODEL" --loops 2 --ids 1,42,123,456,789 \
  --trace-dir "$OUT/l2-serial" --serial
```

Compare this trace with a regular trace using `compare.py --tensor logits` or
select a shared rowwise tensor. The two modes can select different execution
graphs, so their numerical equivalence requires measurement for each input.

## Individual GDP updates

For a short single-sequence input, add `--steps` and use a fresh directory.
This constructs a separate diagnostic graph for the first GDP layer with
one delta operation per substep and token. It records
`dory_gdp_step_out_tNNN_sK-0` and
`dory_gdp_step_state_tNNN_sK-0`. The final step state is recorded as
`dory_gdp_state_out-0`. The diagnostic is limited to 16 input tokens.
Its graph differs from the normal fused graph, so compare the final state,
projected output, and logits with the fused trace before using substeps as
reference evidence.

```sh
RUN_SAFE_PASSTHROUGH_STDIO=1 scripts/run_safe.sh "$REF" 600 32768 \
  --model "$MODEL" --loops 2 --ids 1,42,123,456,789 \
  --trace-dir "$OUT/l2-steps" --steps \
  > "$WORK/trace-l2-steps.log" 2>&1
python3 scripts/dory2_reference/compare.py "$OUT/l2-new" "$OUT/l2-steps" \
  --tensor dory_gdp_state_out-0 --tensor dory_gdp_out-0 --tensor logits
```

The comparison reports maximum absolute error, relative L2 error, per-token
top-k and top-two margins for logits, and the first greedy mismatch.
Thresholds are optional and should be selected for the implementation and
dtype being tested. With `--max-abs` or `--relative-l2`, a threshold
violation exits 1. Invalid data or a missing tensor exits 2. Relative L2 is
undefined for a zero reference with nonzero error and is reported as null.

## Untraced benchmark

Pass a fixed decode sequence to measure prefill and single-token decode with
identical tokens across runs. Each repetition clears the model state.
Warmups are reported separately. Timings include synchronous processing and
exclude model loading, which is reported separately. The benchmark does not
install the evaluation callback.

Both runners report `start_ns`, `split_ns` and `end_ns` on the shared
`CLOCK_MONOTONIC_RAW` time base for every benchmark repetition. They
correspond to prefill start, decode start and decode completion. Rebuild
both executables before using the [clock sampler](dory2.md#best-phase-rates-and-active-gpu-clocks).

```sh
RUN_SAFE_PASSTHROUGH_STDIO=1 scripts/run_safe.sh "$REF" 600 32768 \
  --model "$MODEL" --loops 2 --ids 1,42,123,456,789 \
  --bench --decode-ids 10,20,30 --warmup 1 --repeat 3
```

Run GPU jobs serially. Record the exact input, loop count, flash setting,
device, memory pressure and background load when interpreting timings.
This harness does not measure a 256K context or free-running generation.
Use `--reference-flash` with `bench_prefill.py` or `check_chats.sh` to
select the optimized reference for the [tiled prefill comparison](dory2.md#tiled-causal-attention-for-prefill).
Both tools check that the pinned binary confirms Flash Attention in its log.
Without this flag they keep the original non-flash reference.

## Recorded verification

On Apple M2 Max, the arm64 build loaded the official BF16 GGUF with the
SHA-256 above. The llama.cpp log reported MTL0 and 53/53 physical layers
offloaded. Logs are in `/opt/mldata_ssd/cogni-ml/dory2-astra/trace-l{1,2,3,4}.log`.
The traces at `/opt/mldata_ssd/models/dory2/reference/l{1,2,3,4}/`
used IDs `1,42,123,456,789`, per-loop FP16 KV, context 4096 and
non-flash attention. Those original traces predate the raw residual-input
label. The first GDP input, convolution output, final state and projected
output, together with selected input-layer residuals, matched byte-for-byte
across all four loop counts.

The `l2-steps` trace includes the raw first GDP residual input and all 15
substep outputs and states. The final state, projected output, layer-0
residual, final norm and all logits matched the fused L2 trace with maximum
absolute error and relative L2 both zero. The log is
`/opt/mldata_ssd/cogni-ml/dory2-astra/trace-l2-steps.log`. This establishes equality for
these inputs and this build, including the diagnostic graph. It does not
establish equality for other token sequences or hardware.

Run the CPU-only comparison tests from the repository root with
`python3 scripts/dory2_reference/compare_test.py`. The comparison tool checks
the recorded loop, KV, context, flash and token scope before comparing files.
Verify the model digest independently, including for older traces without a
model filename in their metadata.

## Decomposing a near tie

At L=2 the 60-ID multiturn case in [the native notes](dory2.md)
changes its next-token prediction at zero-based input index 21 inside
llama.cpp itself. One prefill batch gives 7934 ahead of 1010 by 0.00462246,
while 60 synchronized calls give 1010 ahead of 7934 by 0.0372200.
This is the only greedy difference between those two reference traces.
The first normalized GDP inputs agree. The V projection already differs.
The batched log selects `kernel_mul_mm_bf16_f32`, whose pinned
[Metal specialization](https://github.com/shan18/llama.cpp/blob/c7a2009584dce855eb7dece379010e89f1ceb521/ggml/src/ggml-metal/kernels/mul_mm.metal#L725-L726)
uses BF16 tiles for both operands. Native projections keep activations in FP32.
Use both references when changing projection math. Serial agreement alone
does not establish equality to batched generation.

## Free-running greedy check

A serial trace forces all input IDs. A regular trace processes prompt and
completion together. To check the serving workload separately, give the oracle
only the prompt IDs and let it choose the rest. It processes the full prompt
once, then one token per call with the live sequence memory. This mode leaves
the trace callback disabled. The host checks all reference logits for finite
values and chooses the lowest ID on a tie. This reference-only selection has
no role in native generation or benchmark timing.

```sh
scripts/dory2_reference/check_chats.sh "$MODEL" "$REF"
scripts/run_safe.sh "$REF" 120 16384 --model "$MODEL" --loops 2 \
  --ids 1,42,123,456,789 --greedy 8
```

The script uses the separately tested native tokenizer and compares generated
IDs including the end token. It stops at the first unequal position or
length. The script now adds a lookup spanning multiple prefill commands.
For the original six prompts against native `0c14198f` on M2 Max, all
35 predictions matched, including 16 from an additional
explanation prompt. A negative control changed the second answer ID from
11 to 12 and failed at index 1. A fresh five-ID L=2 reference trace after
adding this mode reproduced the original logits byte for byte.
