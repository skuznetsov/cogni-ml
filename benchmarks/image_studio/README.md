# Warmed Image Studio A/B on M2 Max

This benchmark compares staged (A) and direct (B) K/V reads in ordered
attention. Both runs use the local Studio API, Qwen Image 2.1 Q4 and
Ideogram 4.6 Dev NF4. It does not change serving defaults. The capture
server uses Studio's real backend and retains hard links to native artifacts
before the app removes each temporary directory. Keep its library and
evidence on the same local volume.

## Run

Use an otherwise idle Mac on AC power. Build on the revision under test.
Set the four model paths to local installations. Only the system power
sampler uses non-interactive sudo. The next command fails if that sampler
is unavailable. Run Studio as your regular user.

```sh
make qwen_image21_studio ideogram46_native qwen_image21_studio_bench
export QWEN_IMAGE21_MODEL_DIR=/path/to/qwen/package/model
export QWEN_IMAGE21_GGUF=/path/to/qwen/weights.gguf
export IDEOGRAM46_BF16_MODEL_DIR=/path/to/ideogram/bf16
export IDEOGRAM46_PACKED_MODEL_DIR=/path/to/ideogram/nf4
out="$HOME/studio-ab-$(date +%Y%m%d-%H%M%S)"
caffeinate -i python3 -B benchmarks/image_studio/power.py "$out"
```

The destination must be new. Use `--bin-dir DIR` for an alternate release
build. The initial telemetry sample must arrive before any warm-up.
The launcher uses `scripts/run_safe.sh`, its quiet-host checks and a fresh
loopback server per block. Allow several hours for the 24 renders. Retained
inputs, paths, logs and images are local benchmark data.

## Paired measurements

Each block renders a full warm-up and then two measured jobs with no
intentional pause. All requests use 1024×1024, 12 steps and the pinned
prompts and seeds in [cases.json](cases.json). The first two blocks per
model warm with scene and measure type, layout. The next two warm with type
and measure materials, scene. Qwen runs ABBA and Ideogram BAAB. See
[baseline-env.json](baseline-env.json) for fixed flags. The only attention
switches are `QWEN_IMAGE21_ATTENTION_DIRECT` and
`IDEOGRAM46_ATTENTION_LONG_DIRECT`. Qwen must reuse its generation worker
and hit the VAE cache on both measured jobs. Ideogram keeps conditioning
resident and starts its normal denoiser and decoder for each job.

The report uses four measured frames per arm and model.

- **Seconds/frame** is the arithmetic mean from immediately before the
  enqueue request until the first terminal status response. This includes
  conditioning, denoise, VAE, writing the output and polling. Downloading
  the PNG for verification falls outside the request.
- **GPU joules/frame** is the mean integrated device-wide GPU energy over
  those same windows. On the tested M2 Max the plist `gpu_energy` counter
  is millijoules per sample. Check the unit against the text GPU power
  reading on other hardware. A sample ends at monotonic receipt time and
  spans `elapsed_ns`. Prorate boundary bins, count overlapping time once,
  never fill gaps, and reject coverage below 98% on any job. Mean GPU
  watts use covered seconds. The estimate includes other GPU clients and
  excludes CPU and total system energy.
- **Sustained frames/hour** is 3600 times the measured frame count divided
  by the sum of the two measured block spans, from the first enqueue to
  the second terminal response. Include the gap inside each pair. Exclude
  warm-ups and restarts. This measures back-to-back pairs. Two frames per
  block cannot establish thermal equilibrium.

`report/frames.csv` includes warm-ups, stage times, GPU activity, frequency
weighted by active residency, and thermal pressure. A separate observer can
supply optional PMU die temperatures and sampled process footprints.
`report/pairs.csv` contains the matched jobs and B minus A changes.
`report/summary.json` includes the per-block and aggregate rates and changes
relative to A. The report fails on incomplete or overlapping runs, changed
requests or flags, cache failures, or different conditioning, per-step
latents, final latent or served PNG bytes. It also compares each warm-up to
the corresponding measured job and checks the PNG served by Studio against
the native file. It verifies Qwen's image dispatch counts and the selected
Ideogram attention pipeline. Timing differences on one panel can
reflect frequency, thermal state or unrelated system load.

## Recalculate and test

```sh
python3 -B benchmarks/image_studio/report.py "$out"
python3 -B -m unittest discover -s spec -p 'image_studio_*_test.py'
```

## SAM 3 clicks

Use a local Studio build and the [native SAM 3 helper](../../scripts/sam3/README.md).
Set `QWEN_IMAGE21_MODEL_DIR`, `QWEN_IMAGE21_GGUF`, `SAM3_CLICK_BIN` and
`SAM3_MODEL_BUNDLE`. The sample plan expects two 512×512 PNGs named
`table.png` and `person.png`. To exercise your own images, edit a copy of
`sam3_cases.json`. Each entry pairs an image stem with the full list of
signed point coordinates for that click. Use identical files in both runs.

```sh
studio=/path/to/qwen_image21_studio
assets=/path/to/images
plan=benchmarks/image_studio/sam3_cases.json
out=$(mktemp -d)
SAM3_RESIDENT=0 python3 -B benchmarks/image_studio/sam3.py "$studio" "$assets" "$plan" "$out/once"
SAM3_RESIDENT=1 python3 -B benchmarks/image_studio/sam3.py "$studio" "$assets" "$plan" "$out/resident" --reference "$out/once"
```

Each run starts a fresh loopback Studio and uploads the images before timing.
Latency covers the HTTP request through the last response byte, excluding
browser rendering. The first click includes model load. A switch is the first
click on a different document. A repeat may use entirely different points.
The resident run checks load and encode events against that sequence and
compares every PNG byte with the reference. Filesystem caches can affect
first-click times. Repeat in the opposite order to check for this effect.

`results.json` reports milliseconds and bytes. The macOS sampler polls Studio
and its descendants every 5 ms and tracks peak summed physical footprint
and summed RSS separately. Short peaks can be missed and RSS can count shared
pages multiple times. The helper lifetime peak is the largest individual
child high-water mark. The final footprint is sampled 200 ms after the
last click, while the resident model is still loaded.
