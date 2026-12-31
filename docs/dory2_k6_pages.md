# Dory2 mixed KV pages on Metal

This experiment asks two different questions. Can the complete cache fit
in 3 GiB at 262,144 tokens? Does selecting pages by reconstruction error
preserve the answers obtained with the same weights and dense FP16 KV?
The [existing fixed K6/V6 results](dory2.md#one-disputed-digit) motivate
the second question. The policy is opt-in and applies after dense prefill.

## Page selection and layout

Each of the nine logical visits has a separate stream. One entry covers
64 time steps for a single KV head and its three query heads. A four-byte
directory entry stores a byte offset and a two-bit format tag. The last
partial page reserves a complete record. Only valid rows enter the error
and attention calculations.

| K and V format | Payload bytes per entry | Entries per visit at 256K |
|---|---:|---:|
| 4 bits each | 9,728 | 26,203 |
| 6 bits each | 13,824 | 5,927 |
| FP16 | 32,768 | 510 |

The [Metal scorer and packer](../src/ml/metal/kernels/dory2/pack_k6_pages.metal)
share the asymmetric quantizer. K uses a per-channel range over the page,
V a per-row range over groups of channels. The score is summed squared K
and V reconstruction error, including the FP16 rounding used by the V
decoder. No future query, gold label or model answer enters selection.
The [host planner](../src/ml/models/dory2/metal/k6_page_plan.cr) reserves
one FP16 page per 64 entries for the largest six-bit residuals, subject
to the budget. Among the remaining entries it upgrades four bits to six
in descending order of error saved. Ties use the entry index. Short tests
keep the full-context density cap, including rounding and future capacity.

* `k46` recomputes the scores from the activations of the loaded weights.
* `k46-q` captures the last eight prefill Q rows at each visit. It
  substitutes a query-dependent error for the K term while preserving
  the quotas and decoder. For each row and precision the proxy is
  `||dV||² + ||V||² mean_q((q · dK)²) / 128` over eight rows and
  three GQA heads. The eight calibration positions are in the hot suffix.
  This proxy ignores softmax probabilities and interactions between rows.
  The extra nine private Q buffers use 884,736 bytes during conversion.
* `k46-control` uses the same quotas and a fixed permutation seeded by
  visit. This is one positional control, not a distribution over random seeds.
* `k6-guard` retains the same rescue rule but leaves every other page at
  six bits. It intentionally exceeds the budget.
* `k6` uses the existing uniform six-bit implementation without a directory.

The [attention kernel](../src/ml/metal/kernels/dory2/attention_k6_pages.metal)
reads codes in place. All lanes in a SIMD group use one page format at a
time. The [session](../src/ml/models/dory2/metal/k6_session.cr) publishes
the nine private streams and private FP16 append buffers together after
conversion. A failed conversion retains the original cache. The immutable
prefix supports single-token decode and checkpoint replay.

## Capacity

The target split reserves 261,120 cold rows and 1,024 FP16 rows **including
future tokens**. One visit holds 32,640 directory entries. The stream is
353,679,872 bytes per visit including the directory. Each dense suffix is
4,194,304 bytes. Requested KV totals across all nine visits are:

| Policy | Bytes | GiB |
|---|---:|---:|
| FP16 | 9,663,676,416 | 9.0000 |
| Uniform K6/V6 | 4,098,686,976 | 3.8172 |
| K6 with FP16 rescue | 4,186,814,976 | 3.8993 |
| Mixed, all three selectors | 3,220,867,584 | 2.9997 |

The planner rounds each GPU allocation to 16 KiB and reserves another
32 KiB per visit for the host audit map (293,760 mode bytes in total).
Weights, temporary exports, allocator metadata, workspaces and conversion
peak are separate. The current freeze still needs the original dense cache
while building the new one. A 3 GiB machine cannot run this conversion.

The [capacity test](../spec/dory2_k6_pages_capacity_spec.cr) allocated
nine separate 1 GiB private buffers on the M2 Max. It filled them with
synthetic values, warmed the page pipelines, froze a real session and
subtracted the warmed non-KV baseline from the device's allocation counter.

* The net allocation fell from 9,663,676,416 to 3,220,881,408 bytes
  immediately and stayed there after one second. Adding 293,760 host
  mode bytes gives 3,221,175,168 bytes, just 50,304 below 3 GiB. This
  accounts for raw mode storage, excluding host object and allocator
  overhead. The process-wide Metal buffer counter implies a **conversion
  peak of about 12 GiB** for requested KV and staging storage above the
  starting non-KV live set. It does not measure peak physical residency.
* The same test with the previous bridge exceeded the target by 3,488,640
  bytes including the host modes. ARC retained shared staging buffers
  through an autoreleased receiver of an interior pointer. The lifetime
  fix in `bb100ea1` releases the extra reference at the function boundary.
* The test read back all 293,760 directory entries and checked the final
  attention output against its analytic value at position 262,143
  (maximum absolute error zero). With 1,023 existing FP16 rows and one
  position left, the session accepted the final token, produced finite
  logits, then refused an extra token. GDP state was reset. This tests
  addressability, allocation and decode, not language quality after
  262,144 tokens of prefill.

## Weight × KV checks on the M2 Max

The regression set has 16 automatically scored tasks and eight prose
tasks in English and Russian, from 1,736 to 2,098 tokens. All 240 free
greedy generations reached a stop token. One prompt token is held back
until after packing. Every required fact is in the cold prefix. The input
manifest is the same as for the uniform K6 run. The dense baselines and
Q4_K_M + K6 output IDs are reused from that run. The other seven arms
were generated here. This suite was already known, and the Q-based
policy was added after inspecting the first eight arms.

Scores use task keys, not agreement with BF16. The eight prose answers
per arm were scored against four facts each, without arm names. An exact
match under the same prompt and rubric reuses its grade. For example, a
missing Russian reflexive ending in the ceramics notice was counted as a
wording error with the nonrefund condition intact. The scoring rule does
not measure fluency. “Fixed” and “lost” compare with dense KV under the
same weights. Identical means every generated token ID matched.

| Weights | KV | Objective /16 | Prose /8 | Total /24 | Fixed | Lost | Identical /24 |
|---|---|---:|---:|---:|---:|---:|---:|
| BF16 | FP16 | 12 | 7 | 19 | — | — | 24 |
| BF16 | K6 | 12 | 7 | 19 | 0 | 0 | 24 |
| BF16 | k46 | 12 | 7 | 19 | 0 | 0 | 21 |
| BF16 | k46-q | 12 | 7 | 19 | 0 | 0 | 21 |
| Q4_K_M | FP16 | 11 | 6 | 17 | — | — | 24 |
| Q4_K_M | K6 | 10 | 6 | 16 | 0 | 1 | 22 |
| Q4_K_M | k6-guard | 10 | 6 | 16 | 0 | 1 | 22 |
| Q4_K_M | k46-control | 9 | 6 | 15 | 0 | 2 | 20 |
| Q4_K_M | k46 | 10 | 6 | 16 | 1 | 2 | 17 |
| Q4_K_M | k46-q | 9 | 6 | 15 | 0 | 2 | 18 |

Changing only the weights from BF16 to Q4_K_M at dense KV fixed one
answer and lost three. The packed-cache failures below are additional
paired changes from the Q4_K_M baseline.

* Uniform K6 and K6 with FP16 rescue changed a booking from 18:20 to 18:25.
* All three mixed policies also changed CASE-5 to CASE-3 in a field kit.
* Only reconstruction-based selection corrected a cue from 6 to 3.

Protection depends on the weights. For `k46`, 168 of 252 exact entries
coincided between BF16 and Q4_K_M. Of 5,562 entries at six bits or better,
5,077 coincided. With `k46-q` the intersections fell to 75 and 4,125.
Each arm has 25,416 head-pages across the suite. The extra sensitivity
to the weights did not improve quality. Both selectors saved 65.45% of
cold storage but only 28.86% of the pooled requested KV bytes here,
because the hot suffix and decode reservation are large on short tasks.

## Why the same cache can change only one set of weights

At the first differing decision on each of three tasks, replay used the same
prompt and the same preceding generated IDs under both weight sets. The
[first-divergence probe](../scripts/dory2_reference/k6_page_probe.cr)
compares two logits on this fixed history. Positive numbers favor the
original Q4_K_M + FP16 decision. That decision was wrong for the cue.
The all-FP16 page layout reproduced the dense margins at the precision shown.

| Task and decision | Q4 FP16 | Q4 K6 | Q4 mixed | Q4 mixed with BF16 map | BF16 FP16 | BF16 mixed |
|---|---:|---:|---:|---:|---:|---:|
| Booking, 33, 0 vs 5 | +0.099 | −0.067 | −0.351 | −0.426 | +4.359 | +3.724 |
| Field kit, 9, 5 vs 3 | +0.248 | +0.113 | −0.012 | −0.030 | +3.476 | +4.126 |
| Cue, 1, 6 vs 3 | +0.203 | +0.104 | −0.069 | −0.071 | −0.135 | −0.201 |

Mixed here means `k46`. Swapping only the selection map between weights
changed none of these six argmax decisions. For booking under Q4_K_M,
restoring just time page 0, 8 or 9 across all heads and visits individually
flipped uniform K6 back to the correct digit. Restoring page 9 added 0.165
to the margin. Restoring page 10 reduced it by 0.224. Restoring an entire
visit instead also worked for visits 2, 5 and 7 (zero-based). These are
over-budget causal probes at one history. They do not prescribe a page
index for unseen tasks. A page's own squared reconstruction error misses
the sign of its effect on a nearly tied output decision.

### Interventions within the same budget

The [quota-preserving sweep](../scripts/dory2_reference/k6_budget_page_plan.cr)
asks whether assigning at least six bits to one whole time page helps.
For each of the 15 time pages of each prompt, it upgrades that page's
four-bit entries and demotes six-bit entries elsewhere in the same visit,
starting with the smallest predicted benefit. It holds the FP16 positions
and byte count fixed. All 45 runs covered every target head with 40–72
swaps. All preceding greedy decisions matched the replay history.

| Q4_K_M task | Original mixed margin | Range after swaps | Changed decision |
|---|---:|---:|---|
| Booking | −0.351 | −1.352 to −0.058 | 0/15 |
| Field kit | −0.012 | −0.123 to +0.018 | 1/15, corrected |
| Cue | −0.069 | −0.023 to +0.065 | 9/15, damaged |

Page 9 fixed the kit, lost the cue and made the wrong booking decision
more confident. Each intervention also changes donor pages, so the effect
cannot be assigned to the target alone. These are digit decisions at
matched histories, without a claim about later tokens or unseen prompts.

## Separate 8K retrieval check

The six previously defined prompts (8,200–8,228 tokens) cover record
lookup, a two-hop join, arithmetic, a state update, code tracing and
structured extraction. They were not used to select the mixed policies.
For the dense controls we verified the input, key and tokenizer manifests
and reused the original generations from `next134/length`.

With Q4_K_M weights, uniform K6 and both mixed policies reproduced every
FP16-KV output ID across all six cases. Three tasks passed. Arithmetic,
state update and code tracing were already wrong in both dense baselines.
The two mixed selectors differed on 7,943 of 48,816 head-pages and agreed
on just 175 of 756 FP16 placements. Both saved 58.15% of pooled requested
KV bytes including the reserved suffix, compared with 50.15% for K6.

With BF16 weights, `k46` also reproduced all six of its own dense
continuations. The BF16 and Q4_K_M reconstruction selectors chose different
formats at 2,308 entries, with 488 of 756 FP16 placements in common.
All 36 generations stopped normally. On code tracing the BF16 pair answered
91 and the Q4_K_M group answered 90. Both missed the expected 111.
These six examples provide limited evidence about retrieval and no
evidence of semantic parity on full-length 256K prompts.

## Matched decode on the M2 Max

The Q4_K_M decoder used queued single-token generation with prepared
sparse layers, no drafting, 32 warm-up tokens, then four 64-step trials
per process. We measured wall time including host overhead, excluding
prefill, conversion and warm-up. Before each process and timed trial
three fresh samples had to show at most 10% device utilization.
The table selects the fastest trial with an active GPU frequency of at
least 1,370 MHz, at least 70% trace coverage and at least 70% GPU busy
time. The denominator includes rejected runs. FP16 and K6 at 4K each
needed a second process after four low-frequency trials. Replay checks
matched token sequences, logits, KV bytes and routing within each policy.
The first processes preceded the ARC lifetime fix. Rebuilt FP16 and K6
at 4K reproduced the same results, except for timing.

The 16 teacher-forced rows and the free continuation start from the same
checkpoint, 16 tokens before the reported length. KV MiB includes the
reserved decode space. The speed difference is shown only when all 64
successors match the FP16 control.

| Length | Policy | KV MiB | Eligible | Best tok/s | MHz | Common successors | Mean KL, nats | Speed vs FP16 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 4K | FP16 | 145.69 | 3/8 | 73.73 | 1385.2 | 64 | — | — |
| 4K | K6 | 83.25 | 3/8 | 69.48 | 1372.5 | 64 | 6.43e-06 | -5.77% |
| 4K | k46 | 73.38 | 4/4 | 69.85 | 1398.0 | 17 | 0.000147 | — |
| 4K | k46-q | 73.38 | 3/4 | 70.59 | 1389.7 | 17 | 0.000117 | — |
| 16K | FP16 | 577.69 | 4/4 | 64.48 | 1390.1 | 64 | — | — |
| 16K | K6 | 265.50 | 4/4 | 67.40 | 1383.6 | 64 | 6.81e-06 | +4.52% |
| 16K | k46 | 216.23 | 1/4 | 66.29 | 1375.6 | 64 | 0.000151 | +2.80% |
| 16K | k46-q | 216.23 | 3/4 | 68.29 | 1398.0 | 47 | 0.000166 | — |

At 4K all 16 teacher-forced top choices agreed, yet both mixed runs
diverged on successor 18. FP16 and K6 produced “Поле :attribute должно
быть неотрицательным числом.” Both mixed policies instead repeated
“Поле :attribute должно быть неоткуда.” The Q-based variant changed 664
of 3,456 format choices, reduced mean KL on those 16 rows by 20.4%
relative to `k46`, and produced the very same 64 generated IDs as `k46`.
The free continuation exposes a failure hidden by the short top-1 check.

At 16K, FP16, K6 and `k46` generated the same 64 successors, repeating
a C++ fragment. Only one of four `k46` runs met the frequency criterion.
The result describes this prompt, which is a weak language test.
At successor 48, `k46-q` began a comment where the control repeated
a function call. Its 68.29 tok/s is a measured rate on a different
continuation. The truncated fragment does not establish which is better.

## Decision

Leave the CLI default unchanged. On these examples, the 3 GiB layout
fits after conversion. Neither the reconstruction score nor the
query-based score preserves Q4_K_M quality. Averaging across weights or
checking only agreement on the next token would hide that result. A
follow-up should predict **which decision is at risk** at a fixed byte
budget. For example, test whether an attention-output residual weighted
by observed softmax mass predicts the sign of the margin changes on
unseen prompts. Matching the calibration set alone is insufficient.

## Reproduce

Use a new directory for each run. Export `RUN`, `DORY2_GGUF` (BF16),
`DORY2_Q4_GGUF`, `DORY2_TOKENIZER` and the usual Metal lease and idle guard.
Build the Metal bridge first. Run each GPU process separately on an idle
device. The page tests include a packed-byte oracle, a 3,072-component
FP64 attention reference, a partial page, and checkpoint replay.

```sh
make build/bridge.o
s=scripts/dory2_reference
export PYTHONPATH="$PWD/$s"
link="$PWD/build/bridge.o -framework Metal -framework Foundation -lc++ -fuse-ld=/usr/bin/ld"
for app in p6_free k6_page_probe bench_p8_pages; do
  crystal build "$s/$app.cr" --release --link-flags="$link" -o "$RUN/$app" || exit 1
done
python3 -B -m unittest k6_pages_test p6_quality_test compare_p8_decoders_test \
  p6_fresh_test p6_fresh_prose_test p6_prose_test p6_tasks_test
crystal spec spec/dory2_k6_page_plan_spec.cr spec/dory2_k6_budget_page_plan_spec.cr
DORY2_GPU_TESTS=1 crystal spec --link-flags="$link" \
  spec/dory2_k6_page_plan_spec.cr spec/dory2_k6_pages_spec.cr \
  spec/dory2_k6_attention_spec.cr spec/dory2_k6_session_spec.cr \
  spec/dory2_queued_p8_pages_spec.cr
DORY2_GPU_TESTS=1 DORY2_K6_CAPACITY=1 crystal spec --release --link-flags="$link" \
  spec/dory2_k6_pages_capacity_spec.cr
d="$RUN/quality"
python3 -B "$s/p6_quality.py" prepare-fresh "$d" "$DORY2_TOKENIZER"
for arm in bf16 fp16 bf16-k6 k6 bf16-k46 k46 k46-control k6-guard bf16-k46-q k46-q; do
  case "$arm" in bf16*) model="$DORY2_GGUF" ;; *) model="$DORY2_Q4_GGUF" ;; esac
  scripts/run_safe.sh "$RUN/p6_free" 600 21000 "$model" "$arm" \
    "$d/inputs.jsonl" "$d/$arm.jsonl" || exit 1
done
python3 -B "$s/p6_quality.py" blind "$d" "$DORY2_TOKENIZER" --page-kv
```

Grade the distinct texts in `review.json` against their four checks.
Provide a JSON object keyed by the blinded key with a boolean `correct`,
a boolean array `fields`, and a nonempty `reason` per response.

```sh
python3 -B "$s/p6_quality.py" score "$d" "$DORY2_TOKENIZER" --page-kv \
  --verdicts "$d/adjudicated.json"
for model in "$DORY2_Q4_GGUF" "$DORY2_GGUF"; do
  scripts/run_safe.sh "$RUN/k6_page_probe" 180 21000 "$model" \
    "$d/inputs.jsonl" "$d/fp16.jsonl" "$d/k6.jsonl" booking_resolution_en_02 \
    "$d/k46.jsonl" "$d/bf16-k46.jsonl" || exit 1
done
```

For the kit and cue interventions, replace the alternate output file
`k6.jsonl` with `k46.jsonl` and change the case ID. The two optional
map arguments must be in Q4_K_M, BF16 order. A replay rejects a change
to its own routing decisions. Add `--budget-sweep` before the model path
for the separate fixed-quota interventions. The sweep requires both maps.

Timings use the existing
[decoder comparison](dory2.md#matched-decode-on-the-m2-max) with `--decode=queued`,
`--warmup`, modes `fp16`, `k6`, `k46` and `k46-q`, four repetitions and 64 steps.

For the long retrieval check use a fresh directory and the same model
mapping as above, with the following subset. These six prompts are scored
automatically.

```sh
d="$RUN/length"
python3 -B "$s/p6_quality.py" prepare-8k "$d" "$DORY2_TOKENIZER"
for arm in bf16 fp16 k46 k46-q k6 bf16-k46; do
  case "$arm" in bf16*) model="$DORY2_GGUF" ;; *) model="$DORY2_Q4_GGUF" ;; esac
  scripts/run_safe.sh "$RUN/p6_free" 600 21000 "$model" "$arm" \
    "$d/inputs.jsonl" "$d/$arm.jsonl" || exit 1
done
python3 -B - "$d" "$DORY2_TOKENIZER" <<'PY'
import sys
from pathlib import Path
from tokenizers import Tokenizer
from p6_quality import collect, score
directory, path = map(Path, sys.argv[1:])
arms = ('bf16', 'fp16', 'k46', 'k46-q', 'k6', 'bf16-k46')
rows, review = collect(directory, Tokenizer.from_file(str(path)), path, arms)
assert len(rows) == 6 and not review
print(score(rows, review, {}, arms)['all'])
PY
```

The local archive is `/opt/mldata_ssd/cogni-ml/dory2-astra/next137`.
See `query/results.json`, `interventions.txt`, `sweep.txt`,
`session2-{legacy,final}.log`, `length/check-6.json`, and the per-run
`.audit` files. The results apply to these GGUFs, prompt and tokenizer
hashes, generation settings, policy, Metal implementation and device.
Rerun the affected checks if any of these change.
