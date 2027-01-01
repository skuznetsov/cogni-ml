# Dory2 mixed KV pages on Metal

This experiment asks two different questions. Can the complete cache fit
in 3 GiB at 262,144 tokens? Can a page selector preserve
the answers obtained with the same weights and dense FP16 KV?
The [existing fixed K6/V6 results](dory2.md#one-disputed-digit) motivate
the second question. All mixed policies are opt-in and apply after dense prefill.
The [early seed and logit comparison](#early-seed-and-logit-sensitivity)
tests whether better attention scores preserve actual answers.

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
V a per-row range over groups of channels. The baseline score is summed squared K
and V reconstruction error, including the FP16 rounding used by the V
decoder. This reconstruction baseline uses only the prefill cache.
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
* [`k46-out`](#causal-attention-output-scoring) uses the same eight
  queries and the same quotas. It ranks the effect of changing one cold
  head-page on the complete causal attention output.
* [`k46-tie`](#early-queries-at-close-cutoffs) keeps the last eight
  queries as the primary signal and uses disjoint earlier queries only
  to resolve close scores at precision cutoffs.
* [`k46-joint`](#joint-page-errors) scores replacements in the mixed
  cache and tests each complete proposal on the same eight queries.
* [`k46-split`](#disjoint-proposal-and-acceptance-queries) uses the
  preceding eight queries for selection and the last eight for acceptance.
* [`k46-signed`](#signed-effects-of-page-exchanges-on-three-decisions)
  measures the signed effect of page exchanges on three consecutive
  logit gaps. It uses the dense model’s own greedy predictions.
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
| Mixed K4/K6/FP16 selectors | 3,220,867,584 | 2.9997 |

The planner rounds each GPU allocation to 16 KiB and reserves another
32 KiB per visit for the host audit map and overhead. The initial
measurements below used 293,760 host mode bytes. The later
[packed audit map](#early-seed-and-logit-sensitivity) uses 73,440
bytes at the same quotas. Earlier tables retain their original accounting.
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

## Decision after the reconstruction and Q projection tests

Leave the CLI default unchanged. On these examples, the 3 GiB layout
fits after conversion. Neither the reconstruction score nor the
query-based score preserves Q4_K_M quality. Averaging across weights or
checking only agreement on the next token would hide that result. The
next test asks whether scoring changes to the full attention output
can prevent those decision errors at the same byte budget.

## Causal attention output scoring

The [Metal scorer](../src/ml/metal/kernels/dory2/k6_pages_output.metal)
sees the dense cache through the last prefill token. For each of the eight
captured queries, the visible range ends at that query, including its own
KV row. The held-out prompt token and all generated tokens are excluded.
For a cold page `p` belonging to one KV head, let `O` denote dense
attention and `O(p,b)` the output after replacing only that page by its
`b`-bit version. The score is

```text
E(p,b) = sum over 8 positions and 3 GQA heads of ||O(p,b) - O||²
O(p,b) = (N_other + N_page,b) / (Z_other + Z_page,b)
```

Here `Z` is the sum of exponentials of scaled QK logits and `N` is the
corresponding weighted sum of V. Both terms use a common maximum before
merging. The protected page can change its own probability and the
normalization of every other row. Even a large V error has little effect
if the query attends elsewhere. The FP16 quota goes to the largest
`E(p,6)`, then the K6/V6 quota to the largest remaining `E(p,4)-E(p,6)`.
The score measures a single substitution. Errors from several quantized
pages can cancel or reinforce each other.

The scorer reconstructs K in FP32 before the dot product. The packed
decoder separates the minimum and scaled code terms and merges different
partitions, so rounding can differ. The replay below uses the actual
packed decoder.

The [host binding](../src/ml/models/dory2/metal/k6_pages_output.cr) tiles
the 192 query/head combinations in sets of eight. For each tile, a reverse
scan records the dense state strictly after each cold page, then a forward
scan supplies the dense prefix strictly before it. This avoids subtracting
a dominant page from its own total. For a partial last page, dense hot rows
sharing the same 64-row span participate unchanged in all three versions.
Work is linear in the number of pages for a fixed query count. The scorer
uses one command buffer per visit and reads back two FP32 scores per entry
plus a status word. It runs once at conversion and adds no decode kernels.

At 261,120 cold and 262,143 visible rows the scorer requests 75,734,020
temporary bytes per active visit, in addition to the 884,736 bytes of
captured queries across visits. The full-capacity synthetic run used
uniform queries, checked the complete directory and reached the final
append with zero maximum absolute error in its analytic attention check.
Net Metal allocation remained 3,220,881,408 bytes after one second, or
3,221,175,168 bytes including host mode bytes. The requested peak above
the initial non-KV baseline was 12,885,428,736 bytes during conversion.
The [FP64 test](../spec/dory2_k6_pages_output_spec.cr) separately checks
a partial page, the causal hot suffix, three GQA subheads, a dominant
cold page, constant values and rejection of nonfinite inputs.

The [paired probe](../scripts/dory2_reference/k6_output_probe.cr) checks
the map digest against each free run. It evaluates all mixed caches and
a paged FP16 control on the same dense Q, K and V at every visit. Only
dense outputs feed subsequent layers in this test. A separate replay
propagates each policy throughout the graph on the same token history up
to the first disagreement between `k46` and dense KV. This separates a local
change in attention error from a change in the model's next-token decision.

### Paired free generation with output scoring

The two new arms use the same frozen 24 prompts, token limits, tokenizer
and weight files as the ten controls above. All 48 new continuations
stopped normally. Of 30 distinct prose responses across all arms, 27
retained their earlier grades for identical text and rubric. The three
new texts each satisfied all four factual checks in a blinded review.
The ceramics notice again contained a missing reflexive ending.

| Weights | KV | Objective /16 | Prose /8 | Total /24 | Fixed | Lost | Identical /24 |
|---|---|---:|---:|---:|---:|---:|---:|
| BF16 | k46-out | 12 | 7 | 19 | 0 | 0 | 21 |
| Q4_K_M | k46-out | 11 | 6 | 17 | 1 | 1 | 18 |

On Q4_K_M the new selector changed 8,385 of 25,416 head-page formats
relative to `k46` and 7,181 relative to `k46-q`. It recovered CASE-5
against both older policies and retained the correct cue of 3 from
`k46`. Compared with dense KV, the cue correction and the wrong setup
time (18:25 instead of 18:20) cancel in the aggregate. Both changes are
specific to Q4_K_M on this set. The BF16 and Q4_K_M maps shared 144 of
252 FP16 entries and 4,699 of 5,562 entries at six bits or better.

### Attention error on the next queries

For Q4_K_M, the probe evaluated up to the first eight predictions per
prompt on the dense trajectory, including the first prediction after
packing. These query rows were excluded from page selection. They are
temporally held out on known prompts, not a new task set. The 161 steps
cover 1,449 individual attention calls. All 72 selected maps (24 prompts
times three policies) matched the free runs. Each observation sums squared
differences from dense FP16 across 3,072 channels and nine visits before
any projection. The paged FP16 control reproduced every component exactly.

| Policy | Sum of squared errors | Mean per step | p95 | Maximum |
|---|---:|---:|---:|---:|
| All FP16 pages | 0 | 0 | 0 | 0 |
| k46 | 3,966.48 | 24.637 | 46.879 | 59.736 |
| k46-q | 3,552.73 | 22.067 | 45.863 | 54.849 |
| k46-out | 2,313.13 | 14.367 | 35.431 | 48.002 |

The output score reduced total error on all 24 prompts against both
selectors. It beat `k46` on 156/161 steps (41.68% lower total) and
`k46-q` on 154/161 (34.89% lower total). The comparisons are paired.
Steps within a prompt are correlated. On the same 16 prompts with at
least eight steps, the reduction against `k46` was 84.41% on step one
and 30.14% on step eight.

For three known disagreements we also measured the exact decision using
the dense token history. Each margin is the logit of the dense token
minus that of the `k46` token, after propagating the policy through the
whole model. Local SSE is measured separately with dense Q, K and V.
The first cue decision is already in the table above. The two later
decisions are outside its eight-step window.

| Decision | Step | Dense margin | k46 margin | k46-out margin | k46 SSE | k46-out SSE |
|---|---:|---:|---:|---:|---:|---:|
| Setup, 0 vs 5 | 33 | +0.09866 | -0.35124 | -0.31612 | 67.084 | 61.143 |
| Kit, 5 vs 3 | 9 | +0.24837 | -0.01167 | +0.32585 | 47.803 | 49.300 |
| Cue, 6 vs 3 | 1 | +0.20344 | -0.06873 | -0.00537 | 19.325 | 4.848 |

The kit recovered even though local error increased. The setup time
remained wrong despite lower error. The correct cue won by only 0.00537.
Squared error discards the direction in which the residual affects the
two logits. Ranking pages by local error alone cannot guarantee that
a particular decision will be preserved.

### Does the reduction persist through the answer?

A separate full replay reproduced the short probe's maps, errors and
three decision replays exactly. The 1,114 predictions through the stop
tokens gave 10,026 attention calls. The FP16 page control again had
zero error. Output scoring reduced the summed error on every prompt
relative to both alternatives, including the 16 continuations with
more than eight steps when their first eight steps were excluded.

| Policy | Sum of squared errors | Mean per step | p95 | Maximum | Steps won by k46-out |
|---|---:|---:|---:|---:|---:|
| k46 | 35,358.92 | 31.741 | 53.495 | 75.437 | 855/1,114 |
| k46-q | 34,621.66 | 31.079 | 54.761 | 71.517 | 864/1,114 |
| k46-out | 29,476.13 | 26.460 | 53.171 | 81.537 | — |

The reductions over the whole trajectory were 16.64% and 14.86%.
The worst individual error increased. On step 38 of the ceramics notice
the three errors were 75.44, 67.95 and 81.54 in table order.

Short answers stop early. To control for the changing mix of prompts,
we also compared the same eight prose responses through their shortest
common length of 85 steps. The advantage of the eight prefill queries
was concentrated near the start of generation.

| Steps | SSE reduction vs k46 | SSE reduction vs k46-q | Prompts improved vs k46 |
|---|---:|---:|---:|
| 1–8 | 39.32% | 30.31% | 8/8 |
| 9–32 | 18.67% | 12.81% | 7/8 |
| 33–64 | 3.27% | 2.70% | 4/8 |
| 65–85 | 5.23% | 9.94% | 4/8 |

### Cross-check on the earlier 38 tasks

The original 38 prompts (1,588–3,864 tokens) use different task IDs
from the 24 above. We reran three arms against the frozen BF16 and
Q4_K_M controls with dense FP16 KV. The review covered eight prose
questions and 28 distinct responses. Seventeen matched an earlier
blinded text and rubric exactly. We graded the other eleven against
the same four facts before joining the results to policy names.
Every generation reached a stop token.

| Weights | KV | Objective /30 | Prose /8 | Facts /32 | Total /38 | Fixed | Lost | Identical /38 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 | FP16 | 19 | 2 | 20 | 21 | — | — | — |
| BF16 | k46-out | 19 | 2 | 20 | 21 | 0 | 0 | 35 |
| Q4_K_M | FP16 | 19 | 2 | 21 | 21 | — | — | — |
| Q4_K_M | k46 | 19 | 3 | 22 | 22 | 1 | 0 | 32 |
| Q4_K_M | k46-out | 19 | 2 | 20 | 21 | 1 | 1 | 32 |

Fixed, lost and identical compare each arm with dense KV at the same
weight precision. Q4_K_M with output scoring matched all 30 objective
token sequences. It restored the free fare on the ferry shuttle but
dropped the explicit statement that other clinic wings stay open.
In an already incorrect port explanation it also omitted that the
restart was local. The two page selectors differed on 19,659 of
61,416 Q4_K_M head-page formats. Relative to `k46`, the new selector
recovered a task on the 24 prompts and lost one here.

### Output scoring at 8K

Both new arms reproduced every token from their respective FP16-KV
controls on all six retrieval prompts. The same three tasks passed,
and all runs stopped normally. Relative to `k46`, output scoring changed
14,766 of 48,816 head-page formats with Q4_K_M weights and 14,819 with
BF16 weights. Matching these short outputs does not measure accuracy
over an extended generation. These prompts lengthen six of the 38 tasks
with the same evidence and expected answers. We report them separately
to avoid counting the same task twice.

In the Q4_K_M paired probe, up to eight steps per prompt yielded 32
predictions and 288 attention calls. Summed errors were 930.76 for
`k46`, 707.51 for `k46-q` and 30.60 for `k46-out`. The paged FP16
control was exact. All 32 steps improved against both alternatives
(96.71% and 95.67% lower total error). This small sample covers the
start of each answer.

One difference is visible in the maps. Across six prompts, nine visits
and eight KV heads, the first 64 positions had 432 head-page entries.
At identical quotas, `k46-out` preserved 385 of them in FP16, compared
with 8 for `k46` and 82 for `k46-q`. Count format 16 in the first
eight entries of each visit in `page_modes` to reproduce this check.
The association does not isolate the first page's contribution. A
fixed first-page priority control under the same quotas could test
how much of this gain needs the output scorer.

### Matched decode with output scoring

We reran the FP16 controls and the new policy in separate processes
under the same 1,370 MHz, coverage, utilization and idle rules above.
Each process timed four 64-step greedy continuations without drafting.
The control used the pre-change executable on the same Q4_K_M model,
input IDs, sparse layers, checkpoint and warm-up settings. Both first
tokens, all 64 successors and all 16 teacher-forced top choices matched
within each pair. One 16K trial was excluded for 36.2% GPU busy time
despite an active frequency above the threshold.

| Length | KV | MiB | Eligible | Best tok/s | MHz | GPU busy | Mean KL, nats | Speed vs FP16 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 4K | FP16 | 145.69 | 4/4 | 72.51 | 1396.3 | 100.0% | — | — |
| 4K | k46-out | 73.38 | 4/4 | 70.84 | 1385.6 | 99.1% | 8.30e-05 | -2.31% |
| 16K | FP16 | 577.69 | 4/4 | 64.16 | 1384.0 | 98.5% | — | — |
| 16K | k46-out | 216.23 | 3/4 | 66.82 | 1381.9 | 98.7% | 5.81e-05 | +4.15% |

At 4K the output selector preserved “неотрицательным числом” at the
earlier failure. At 16K the continuation repeats the same C++ fragment.
This test measures decode throughput on two particular trajectories.
The one-time freeze, including the first use of the page pipelines, took
0.359 s at 4K and 0.676 s at 16K. These untimed costs are outside the
table. The best 16K decode times differed by only 0.040 s over 64
tokens, so that continuation alone did not recover the conversion cost.

### Decision on output scoring

Keep `k46-out` opt-in. Across the 24 and 38 distinct tasks, BF16
weights retained all FP16-KV verdicts (40/62 correct, 56/62 identical
sequences). Q4_K_M retained the total of 38/62, with two corrections
and two regressions, 50/62 identical sequences and 50 rather than 51
of 64 prose facts. The older `k46` also scored 38/62 with Q4_K_M.
Lower local error is useful evidence for page selection, but these
results do not establish lossless quality. The 256K test establishes
capacity on a synthetic cache. Real prompts in the quality sets reach
8K, with a separate 16K timing case.

## First-page protection and distributed calibration

The first page spans positions 0 through 63. Protecting it means giving
its eight KV heads priority within **each** visit. The four policies share
the same kernel for decoding, byte budget, number of calibration queries,
FP16 suffix and tie-breaking rule.

| Policy | FP16 and K6 priority | Eight calibration positions |
|---|---|---|
| `k46-out` | Global scores | Last eight |
| `k46-first` | First page | Last eight |
| `k46-spread` | Global scores | Across the hot suffix |
| `k46-first-spread` | First page | Across the hot suffix |

The planner first allocates FP16 in descending order of `E(p,6)`.
With priority enabled it ranks the first page's heads ahead of all
other pages. It repeats this priority on the remaining entries when
assigning K6 by `E(p,4) - E(p,6)`. Quotas do not grow. At a cold length
of 521 rows, one first-page head per visit gets FP16 and seven get K6.
For tiny prefixes even the K6 quota can run out. At 256K all 72 first-page
entries get FP16. The other 502 FP16 records per visit remain available
to the scorer.

For an exclusive prefill end `end`, capture span `H` and sample index
`i = 0..7`, the [session](../src/ml/models/dory2/metal/k6_session.cr)
copies Q at `end - H + floor(i * (H - 1) / 7)`. The
[Metal scorer](../src/ml/metal/kernels/dory2/k6_pages_output.metal)
includes keys up to and including that position. With the last prompt
token held out, the 1,023 visible hot rows yield offsets 0, 146, 292,
438, 584, 730, 876 and 1,022. Span eight recovers the original positions.
The session rejects a span inconsistent with the freeze policy. Any
freeze attempt releases the samples, including a rejected attempt.

The capacity run filled all nine visits with synthetic KV and zero queries
and verified the first-page routes, complete directory and final append.
The measured net Metal allocation was 3,220,881,408 bytes. With 293,760
host mode bytes this is 3,221,175,168 bytes, 50,304 below 3 GiB.
The requested peak above the non-KV baseline was 12,885,428,736 bytes
while the dense cache and packed copy coexisted. These figures exclude
weights and non-KV working storage. Exact agreement on this constant
fixture tests address and capacity handling only.

### Fixed-history attention errors

We replayed the Q4_K_M dense trajectory, using the same per-step sum
across nine visits as above. Both the all-FP16 and `k46-out` controls
reproduced the previous routing digests and every per-visit error.
The FP16 control was exact. The 8K column uses up to eight predictions
from each of the six length checks. Compare policies within columns.

| Policy | SSE over 1,114 steps on 24 prompts | p95 per step | SSE on steps 33–85 of eight long answers | SSE over 32 steps at 8K |
|---|---:|---:|---:|---:|
| k46-out | 29,476.13 | 53.17 | 14,049.45 | 30.60 |
| k46-first | 29,471.25 | 53.17 | 14,045.60 | 30.89 |
| k46-spread | 38,643.32 | 62.38 | 16,731.20 | 194.22 |
| k46-first-spread | 38,365.67 | 62.55 | 16,599.20 | 194.09 |

Spreading Q alone raised total error by 31.10%. The combined policy
raised it by 30.16% and improved only 35 of 1,114 steps and none of the
24 prompt totals. Even on steps 33–85 the combined error grew by 18.15%.
Giving the first page priority alone reduced overall error by 0.017%.
The combined policy moved 6,546 of 25,416 head-page entries relative to
`k46-out`. Of the 1,728 first-page entries, the counts at FP16/K6/K4
went from 219/1,424/85 to 252/1,476/0.

At 8K the combined policy assigned FP16 to all 432 first-page entries.
Error rose by a factor of 6.34. Excluding the largest increase
(`record_lookup_en_05`) still gave a factor of 2.97. The change
increased total error on eight of nine visits on both sets. On the six
8K tasks the Q4_K_M verdicts were unchanged. The size of a local error
does not determine whether the next token changes.

### Free generation with both interventions

We reused the frozen FP16-KV and `k46-out` runs after checking input
and model hashes. The 24-task and 38-task sets have 62 distinct IDs.
Text answers were matched to their old blind grades only for the same
task, prompt, rubric, fields and exact response. Six new texts received
blind grades on four fields each. Each task counts once. Fixes, losses
and identical token sequences are paired against FP16 KV at the same
weight precision. All generations stopped within their budgets.

| Weights | KV | Correct on 24 | Correct on 38 | Total | Fixed / lost | Facts / 64 | Identical sequences / 62 |
|---|---|---:|---:|---:|---:|---:|---:|
| BF16 | FP16 | 19 | 21 | 40 | — | 51 | 62 |
| BF16 | k46-out | 19 | 21 | 40 | 0 / 0 | 51 | 56 |
| BF16 | k46-first-spread | 19 | 21 | 40 | 0 / 0 | 51 | 55 |
| Q4_K_M | FP16 | 17 | 21 | 38 | — | 51 | 62 |
| Q4_K_M | k46-out | 17 | 21 | 38 | 2 / 2 | 50 | 50 |
| Q4_K_M | k46-first | 17 | 21 | 38 | 2 / 2 | 50 | 50 |
| Q4_K_M | k46-first-spread | 15 | 22 | 37 | 1 / 2 | 52 | 50 |

The combined Q4_K_M run restored the free fare in the ferry summary.
It changed the setup time from 18:20 to 18:25 and the kit from CASE-5
to CASE-3. The kit error is new relative to `k46-out`, which already
missed the setup time. Compared directly with `k46-out`, the combined
policy also restored the scope of a clinic notice and lost the correct
cue revision.

On the dense history the logit margin for CASE-5 over CASE-3 at decision
nine was +0.2484 with FP16, +0.3259 with `k46-out`, +0.3261 with
`k46-first`, −0.0654 with `k46-spread` and −0.0587 with both.
At decision 33 in the booking task the margin for the correct time was
+0.0987 with FP16 and negative under all four packed policies. These
two decisions were selected after observing the discrepancies.

On the 24-task set we ran the full two-by-two comparison under both
weight types. For each choice of calibration positions, adding first-page
priority changed every routing map but no generated sequence, across all
96 paired checks. Holding priority fixed and changing the positions changed
three Q4_K_M answers (cue, kit and a ceramics notice) and one BF16 answer
(the notice). The notice kept its grade. BF16 scored 19/24 throughout.
Q4_K_M scored 17/24 with the last eight queries and 15/24 with evenly
spaced queries. The ten-arm CLI reproduced the same blind review, decoded
answers and counts. All Q4_K_M replay digests matched the free runs.

The additional Q4_K_M check on 38 tasks also changed every map and
preserved every `k46-out` token with `k46-first`. In total these policies
agreed on 62/62 sequences, including the two regressions against FP16 KV.

For both weight types, the combined policy exactly reproduced all six
FP16-KV token sequences at 8K (3/6 correct). The Q4_K_M first-page-only
check matched them as well. These are length variants of existing tasks
and are excluded from the 62-task denominator.

### Decode timing with first-page protection and spread queries

On the M2 Max we ran FP16 KV and `k46-first-spread` separately with
Q4_K_M weights and queued decoding. Each series used the same frozen
input IDs, 32 warmup steps and four timed 64-token continuations. The
FP16 control used the archived baseline binary. Each run and repetition
required three fresh GPU load samples at or below 10%. The table selects
the fastest complete repetition with at least 1,370 MHz, 70% clock
coverage and 70% GPU utilization. One 4K control missed the clock floor.
Another had an invalid frequency sample. Both were excluded.

| Length | KV | MiB | Eligible | Best tok/s | MHz | GPU busy | Speed vs FP16 |
|---|---|---:|---:|---:|---:|---:|---:|
| 4K | FP16 | 145.69 | 2/4 | 72.95 | 1,395.9 | 100.0% | — |
| 4K | k46-first-spread | 73.38 | 4/4 | 71.03 | 1,383.2 | 100.0% | −2.64% |
| 16K | FP16 | 577.69 | 4/4 | 64.11 | 1,379.3 | 97.2% | — |
| 16K | k46-first-spread | 216.23 | 4/4 | 67.61 | 1,377.3 | 99.4% | +5.46% |

Both pairs agreed on 64/64 generated successors and 16/16 held-out
top choices. Mean KL was 0.00006360 nats at 4K and 0.00004345 at 16K.
One-time conversion, including first use of the pipelines, took 0.394 s
and 0.633 s respectively, outside the timed loops. The faster decode
saved only 0.052 s at 16K over 64 tokens. This comparison cannot isolate
the speed effect of first-page priority from that of packing the cache.

### Decision on first-page protection and calibration

Keep the new policies opt-in and retain FP16 KV as the default. The
combined policy fits the steady KV budget but fails the no-regression
criterion with Q4_K_M. First-page priority did not repair the original
answer changes. The final eight queries are the stronger calibration
baseline for this workload. The 256K fixture provides no evidence of
semantic parity at that length.

## Early queries at close cutoffs

The opt-in `k46-tie` policy starts with the complete `k46-out` map. It
does not prioritize page zero. On each of the nine logical visits the
session keeps eight consecutive projected Q rows at the end of the
visible prefix. It separately captures eight earlier rows at
`cold + floor(i * (H - 9) / 7)`, where `i = 0..7` and `H >= 16` is the
number of visible hot rows. Both groups use the same causal Metal
attention-output scorer. The second call shortens the visible prefix by
eight and uses a span of `H - 8`. Each call includes the softmax mass of
all keys up to that query. Unseen prompt rows and generated tokens have
no vote. The earlier queries add 884,736 bytes of temporary Q buffers
across all visits. The two calls reuse the same workspace budget.

The host planner compares the last-eight scores at each original cutoff.
It pairs the weakest FP16 winners with the strongest original K6
challengers by six-bit error E6. Then it pairs the weakest remaining
original K6 winners with the strongest original K4 challengers by
Float32 marginal gain E4 − E6. For a pair of scores a ≥ b the fixed
test is `20 * (a - b) <= max(abs(a), abs(b))`, evaluated in Float64.
The 5% threshold was fixed before generation. A pair swaps only when
the earlier group strictly prefers the challenger on the same metric.
Each entry can move at most once. Equal secondary scores leave the map
unchanged. No chain of near ties can move a page directly between K4
and FP16. Only the swaps depend on early scores. Computing those scores
still requires a second full pass during conversion.

### Capacity and limits

At 262,144 positions the synthetic full-size Metal fixture used 261,120
cold rows, 1,023 visible FP16 rows and one reserved append. Each visit
retained 510 FP16, 5,927 K6 and 26,203 K4 head-pages. The net device
allocation was 3,220,881,408 bytes immediately and after one second.
The one-byte-per-entry host map adds 293,760 bytes, leaving 50,304 bytes
below 3 GiB before host container overhead. Requested KV-related buffers
peaked at 12,886,313,472 bytes during conversion with the original dense
cache still live. Model weights, non-KV buffers and process overhead are
outside these numbers. The zero-query fixture checked the last append
and synthetic attention output. It cannot establish quality at 256K.

### Does the tie rule change attention?

On Q4_K_M, a separate Python replay reconstructed every choice from
the Float32 score pairs logged by Metal. It checked all 25,416 entries
across 24 prompts and 48,816 entries across six 8K variants against the
two free-generation maps. Substituting the final queries for the earlier
ones failed the replay on both sets. The short set had 69 K4/K6 swaps
and eight K6/FP16 swaps, affecting 23 prompts. The 8K set had 72 and
nine respectively, affecting all six prompts. The largest primary gap
among exchanged pairs was 4.964% or less. No entry crossed two tiers.

At each held-out step all policies saw the same dense token history.
The all-FP16 page path reproduced dense attention exactly. The all-FP16
and last-eight controls reproduced the archived per-visit errors exactly.
The table sums squared attention-output error over the nine visits.
Each decision belongs to one prompt, so decisions are correlated.

| Q4_K_M replay | Decisions | k46-out | k46-tie | Change | Prompts better / same / worse |
|---|---:|---:|---:|---:|---:|
| 24 prompts, full continuations | 1,114 | 29,476.13 | 29,458.88 | −0.059% | 12 / 1 / 11 |
| Six 8K variants, first eight decisions at most | 32 | 30.6034 | 30.3753 | −0.745% | 6 / 0 / 0 |

Removing the architecture walk prompt reversed the first result to
+0.015%. Across the first eight decisions of the 24 prompts the error
rose 0.046%. At 8K the largest improvement came from record lookup.
Excluding that prompt left a 0.163% reduction. The median per-prompt
reduction at 8K was 0.028%. These changes do not establish a general
improvement in answer quality.

The early queries preferred the new map on every changed visit when
summing the isolated page costs. On future decisions, measuring all
compressed pages together, 38 of 71 changed visits improved and 33
worsened on the short set. At 8K the split was 21 versus 17. All 161
unchanged visits across both sets reproduced their prior error exactly.
The eight 8K visits involving an FP16 exchange accounted for most of
the drop. Visits with only K4/K6 swaps reduced their combined error by
0.003%. This grouping is descriptive. A visit can include both kinds
of exchange, and visits within the same prompt share a token history.

At decision 33 in the previously identified booking example, the logit
margin for the correct time was +0.09866 with FP16 KV, −0.31612 with
`k46-out` and −0.30499 with `k46-tie`. The smaller error still left
18:25 ahead of the expected 18:20.

### Free generation with the tie rule

The first two sets used the hash-checked FP16 and `k46-out` controls
from the prior study. The 48 existing blind grades covered every distinct
prose response on its own task with the same rubric and fields. The
six-arm CLI reproduced the decoded texts, field judgments and scores.
Every generation stopped within its limit. Fixes and losses compare
against FP16 KV at the same weight precision.

| Weights | KV | Correct / 24 | Correct / 38 | Fixed / lost | Facts / 64 | Identical to FP16 KV / 62 |
|---|---|---:|---:|---:|---:|---:|
| BF16 | FP16 | 19 | 21 | — | 51 | 62 |
| BF16 | k46-out | 19 | 21 | 0 / 0 | 51 | 56 |
| BF16 | k46-tie | 19 | 21 | 0 / 0 | 51 | 55 |
| Q4_K_M | FP16 | 17 | 21 | — | 51 | 62 |
| Q4_K_M | k46-out | 17 | 21 | 2 / 2 | 50 | 50 |
| Q4_K_M | k46-tie | 17 | 21 | 2 / 2 | 50 | 50 |

On Q4_K_M the tie rule changed 59 of the 62 maps and reproduced every
`k46-out` sequence. Both packed policies fixed the cue count (6 to 3)
and restored the free fare in the ferry summary. Both lost the statement
that other wings stayed open in the clinic summary and gave the wrong
booking setup time. The aggregate score of 38/62 hides these two losses.
With BF16 weights the tie rule changed 58 maps and one answer versus
`k46-out`. The clinic answer changed "confirmatory result" to
"confirmatory sample" and retained all four required facts.

Both packed variants reproduced the six FP16-KV token sequences at 8K
for each weight type. All six runs scored 3/6. The 8K variants extend
earlier tasks and are excluded from the 62-task denominator.

### Additional holdout

For 12 new English tasks we generated all six arms from scratch after
freezing the questions and answer keys. The three families had four
variants each, with the required facts in the compressed prefix. Each
arm processed the same 26,063 input tokens and stopped naturally. Every
arm got the same seven answers right, including two clock updates, one
crate ordering and all four coach updates. No errors were fixed or introduced
on this set. All 12 maps changed under both weight types versus
`k46-out`. The Q4_K_M token sequences matched FP16 KV in all 12 cases.
On BF16, `k46-tie` differed from FP16 KV on a space in a wrong crate
answer and on a clock rollover. It returned 23:57 where both FP16
and `k46-out` returned 23:46. The correct time was 00:17.

Across the 74 distinct prompts each Q4_K_M arm scored 45/74 and each
BF16 arm scored 47/74. Relative to `k46-out`, the tie rule preserved
74/74 Q4_K_M and 72/74 BF16 token sequences. Only twelve tasks were
new to this comparison and they share three templates. Equal totals
cannot establish equivalence or exclude rare regressions.

### Timing the tie rule

The M2 Max runs used Q4_K_M weights, the same queued decoder, 32 warmup
steps and four measured 64-token continuations per process. FP16 used
the archived control binary. We required three new GPU load samples
at or below 10% before each process and repetition. The fastest complete
repetition had to reach 1,370 MHz, 70% coverage and 70% GPU utilization.
The first `k46-out` series at each length had no eligible repetitions.
We kept those traces, added 60 seconds of idle time before each retry,
and retained the same frequency and utilization filters. Conversion time
includes first use of the scoring pipelines and is outside decode timing.

| Length | Mode | KV MiB | Eligible | Best tok/s | MHz | GPU busy | vs FP16 | Conversion s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 4K | FP16 | 145.69 | 3/4 | 72.85 | 1,386.3 | 93.9% | — | 0 |
| 4K | k46-tie | 73.38 | 4/4 | 69.11 | 1,398.0 | 100.0% | −5.14% | 0.363 |
| 4K | k46-out, retry | 73.38 | 2/4 | 68.73 | 1,384.5 | 100.0% | −5.66% | 0.199 |
| 16K | FP16 | 577.69 | 3/4 | 62.64 | 1,385.7 | 100.0% | — | 0 |
| 16K | k46-tie | 216.23 | 3/4 | 65.65 | 1,374.9 | 98.6% | +4.81% | 1.350 |
| 16K | k46-tie, reverse | 216.23 | 1/4 | 66.70 | 1,382.0 | 100.0% | +4.88% | 1.603 |
| 16K | FP16, reverse | 577.69 | 3/4 | 63.59 | 1,371.2 | 97.9% | — | 0 |
| 16K | k46-out, retry | 216.23 | 4/4 | 67.61 | 1,375.6 | 99.5% | +6.32% | 0.670 |

The `k46-out` percentages use the best qualifying FP16 result at each
length. Both retries reproduced their initial packed stream, logits
and continuation exactly. They matched FP16 KV on 64/64 successors
and 16/16 held-out choices. The `k46-tie` percentages compare within
each pair. At 16K the second pair ran the packed cache first. Both pairs matched
on all 64 generated successors and 16 held-out top choices. Each mode
reproduced its own logits byte for byte across runs. The packed map and
stream digests also matched. At 4K the tie rule matched all 64 and 16
choices as well. Its mean KL versus FP16 KV was 0.00008198 nats at 4K
and 0.00006048 at 16K. At 16K each pair saved about 47 ms for 64 tokens,
well below the measured conversion cost. The 4K difference of 0.38 tok/s
between packed modes is smaller than their within-series variation.
At 16K the best qualifying `k46-out` pass was 0.92 tok/s faster than
the best `k46-tie` pass with the same size of cache. The tie rule cost
0.68–0.93 s more to convert on these runs. These timings include pipeline
startup and give no isolated measurement of the second scorer.

### Decision on early queries

Keep `k46-tie` opt-in. Retain FP16 KV by default and `k46-out` as the
simpler packed reference. The tie rule fits the measured steady KV budget
and avoids the larger error from spreading all eight queries. It still
fails the no-regression criterion against FP16 KV with Q4_K_M weights.
The extra scoring pass did not fix either known error.

## Joint page errors

`k46-joint` is an opt-in refinement of `k46-out`. Two page errors can
amplify or cancel each other. Even their softmax denominators interact
when quantized keys change the mass assigned to each page. The starting
map, eight final causal projected queries, three query heads per KV head
and dense hot suffix are identical to the reference. All nine visits
are planned separately. Generated tokens never enter calibration.

For each head, let `A(M)` be its attention outputs under map `M`,
concatenated over the 24 query and head combinations. The cost of
putting page `p` in mode `b` is
`C(p,b) = ||A(seed with p set to b) - A(dense)||²`.
A reverse scan stores mixed suffixes. A forward scan combines the
mixed prefix, each of the three candidate states and the suffix. Each
state carries its maximum, denominator and weighted value sum. Merging
these states rescales both sides to the larger maximum, including when
one page dominates. All three costs include the errors on the other
pages. The implementation uses linear work in page count per query,
with eight query-head pairs per tile. A partial cold page retains the
exact values of any hot rows in that page.

For each KV head, the host preserves the seed count of every tier.
It ranks FP16 slots by descending `C(p,6) - C(p,16)`, then K6 slots
on the remaining pages by descending `C(p,4) - C(p,6)`. Ties favor
the incumbent tier, then the lower page index. These individual gains
can be inconsistent after several moves. A second Metal pass therefore
evaluates both complete maps against dense attention in the same forward
order. The new map is accepted for a head only if its measured total
squared error strictly decreases. A tie or regression reverts that
entire head. This is one proposal and a check, with no global optimum
or guarantee on later queries. The packed layout and decode kernels
are unchanged.

### Why a joint check matters

For Q4_K_M on 24 tasks, 209 of the 1,728 head proposals differed from
their seeds. The full-map check accepted 168 and rejected 41. For all
41, summing individual gains predicted the opposite sign. For 38 of
them both the predicted improvement and actual loss exceeded 0.1% of
the seed error. The other 1,519 heads kept identical maps. The offline
audit repeated the ranking and acceptance decisions for all 25,416
page/head entries from the exported costs and verified the free-run maps.

For example, on `cue_revision_ru_01`, visit 3, head 7 (all indices
zero-based), the seed SSE was 0.413114. Changing page 8 from K6/V6 to
K4/V4 alone produced 0.466945. Changing page 10 in the other direction
alone produced 0.342695. Adding the two changes predicts about 0.396526
for the swap. The measured joint SSE was 0.444787, up 7.7%. The guard
restored the seed. This comparison uses the same dense attention target,
causal queries, weights and precision budget.

### Transfer beyond the eight calibration queries

The sum of calibration SSE decreased by 0.272% before rollback and
0.357% after it. For each of the 1,114 later Q4_K_M decisions we replayed
the FP16-KV history and summed squared attention errors across all nine
visits. All-16 errors were zero. The seed maps and per-visit errors
matched the prior study exactly. On these later queries, total SSE
went from 29,476.1303 to 29,474.8409 (−0.0044%). Only 11/24 prompts
improved. Excluding one prompt at a time moves the relative change
between −0.132% and +0.103%. Over the first eight available decisions
on each task (161 decisions) error increased 0.574%.

Two token margins illustrate the limits of this objective. The sign
is the FP16 choice's logit minus the alternative's logit. On booking
decision 33, FP16 chose the correct setup time 18:20 (+0.09866).
The seed (−0.31612) and joint policy (−0.21678) both yielded 18:25.
On the first cue-count decision FP16 chose 6 (+0.20344) and both packed
policies chose the correct answer 3 (−0.00537 and −0.00605). The
all-16 packed control matched the FP16 margins on both histories.

The six 8K extensions show a larger calibration gain (−3.648%) but a
small change on 32 later decisions (30.60335 to 30.58499, −0.060%).
Only two prompts improved. The joint check accepted 345 changed heads
and rejected 62. Of the rejections, 59 had positive additive gains.
All six trajectories matched FP16 KV at each weight precision. All
arms scored 3/6. These extensions repeat earlier tasks and stay out
of the unique-task counts.

### Free generation with joint scoring

The first 74 distinct tasks comprise 24 calibration-study prompts,
38 original tasks and 12 prior holdouts. All six arms used the same
164,461 input tokens and stopped within their limits. Four frozen
controls from the prior study were verified byte for byte. Both joint
arms ran afresh. The same 47 distinct prose answers under the same
questions, fields and rubrics already had blind grades. An independent
CLI invocation reproduced all verdicts and fields.

| Weights | KV | Correct / 74 | Fixed / lost vs FP16 KV | Facts / 64 | Identical token sequences vs FP16 KV / 74 |
|---|---|---:|---:|---:|---:|
| BF16 | FP16 | 47 | — | 51 | 74 |
| BF16 | k46-out | 47 | 0 / 0 | 51 | 67 |
| BF16 | k46-joint | 47 | 0 / 0 | 51 | 67 |
| Q4_K_M | FP16 | 45 | — | 51 | 74 |
| Q4_K_M | k46-out | 45 | 2 / 2 | 50 | 62 |
| Q4_K_M | k46-joint | 45 | 2 / 2 | 50 | 62 |

All 74 maps changed relative to the seed at each weight precision
(2,638 of 102,672 entries on Q4_K_M and 2,552 on BF16). Every token
sequence matched the seed at the same precision. On Q4_K_M the two
packed schemes fixed the cue count and restored the free ferry shuttle
fare. They missed the booking setup time and omitted that the other
clinic wings remain open. In a port summary already judged incorrect
they also dropped the local restart detail. Counting only whole
answers hides that additional lost fact.

### Linked facts on separate cold pages

Eight new English prompts used four templates with two variants each.
Setup times, manifest order, permits and revised shuttle records require
combining information from separate 64-token pages. Tokenizer checks
placed each fact exactly once, outside the dense suffix, on disjoint
pages. We froze the 21,650 input tokens and answers before evaluation
and ran all six arms from scratch. Every arm scored 5/8. Each packed
arm matched the eight FP16-KV trajectories at the same weight precision.

On Q4_K_M the joint check lowered calibration SSE by 0.971% on this set.
Over the 74 later decisions the SSE increased from 258.8144 to 270.5514
(+4.535%). Three prompts improved and five got worse. Removing any one
prompt leaves a regression between +2.810% and +6.446%. This is a
small test of four templates. It shows that the calibration improvement
does not reliably predict the direction of later attention error.

Across all 82 distinct tasks the two packed maps differ on every prompt,
with 3,000/118,008 changed entries for Q4_K_M and 2,886/118,008 for
BF16. They generate identical sequences on all 82 tasks at each weight
precision. Each KV policy scored 50/82 on Q4_K_M and 52/82 on BF16.
Equal aggregate accuracy still includes the Q4_K_M regressions above.

On the booking task, later attention SSE fell by 4.876% relative to
the seed across 36 fixed-history decisions. Both packed maps still
gave the wrong time. On the ferry task, later SSE rose by 3.069%
across 70 decisions, yet both retained the correct free fare. These
comparisons distinguish the effect on attention from the change in
answer quality relative to FP16 KV.

### Full fixed-history replay

For Q4_K_M we also replayed the remaining 38 and 12 tasks in full.
Each row compares the joint map with its own `k46-out` seed on the
same FP16-KV histories. The last row sums squared errors before taking
the ratio. Longer trajectories and larger attention errors carry more
weight. The rightmost column gives each task one vote.

| Set | Later decisions | Calibration SSE change | Later SSE change | Prompts improved |
|---|---:|---:|---:|---:|
| 24 prompts | 1,114 | −0.357% | −0.004% | 11/24 |
| 38 original tasks | 1,009 | −0.493% | +1.221% | 14/38 |
| 12 prior holdouts | 124 | −0.662% | +1.657% | 4/12 |
| 8 linked prompts | 74 | −0.971% | +4.535% | 3/8 |
| 82 distinct tasks | 2,321 | −0.488% | +0.496% | 32/82 |

Of 5,904 visit/head proposals, 4,616 were unchanged. The guard accepted
1,091 changes and rejected 197. Among the rejected changes, 181 showed
a strictly positive summed benefit for the individual moves but a
strictly negative measured benefit for the full map. The all-16 control
had zero SSE on every replay step. Calibration SSE fell from 716.1921 to
712.6962. Later SSE rose from 48,465.8827 to 48,706.1909. The relative
increase stays positive (+0.257% to +0.590%) when excluding any one
task. Fifty tasks had lower calibration error and higher later error.
This is a test of calibration transfer on fixed histories. Answer
quality comes from the separate free-generation comparison.

### Joint capacity and timing

The 262,144-position synthetic Metal test populated all nine visits
with 261,120 cold rows and 1,024 FP16 positions reserved per visit.
Each visit retained 510 FP16, 5,927 K6/V6 and 26,203 K4/V4 entries.
An attention read after packing matched the synthetic oracle. This
exercise measures capacity and addressing only.

| KV accounting | Bytes |
|---|---:|
| Dense FP16 before packing | 9,663,676,416 |
| Requested Metal buffers after packing | 3,220,867,584 |
| Actual Metal allocation minus non-KV baseline, stable after one second | 3,220,881,408 |
| Raw host audit maps | 293,760 |
| Steady Metal delta plus host map contents | 3,221,175,168 |
| Remaining below 3 GiB | 50,304 |
| Peak requested Metal delta during conversion | 12,885,428,736 |

The limit applies to the steady cache. It excludes host container
overhead, the model and other inference buffers. Packing still holds
the original dense KV. The maximum joint scoring scratch for one visit
is 79,030,660 bytes and is released before packing the stream.

On M2 Max we ran four repetitions per arm at 4K and two series of
four per arm at 16K, with 32 warmup and 64 timed steps. A fresh
three-sample idle check (≤10%) preceded each process and repetition.
Intervals required active GPU frequency ≥1,370 MHz, coverage ≥70%
and utilization ≥70%. A single 16K joint interval at 1,361 MHz failed,
leaving 35 of 36. The table uses the fastest qualifying interval at
each length and the one-time freeze cost from the same run.

The order was FP16, seed, joint at 4K and joint, seed, FP16 in the
first 16K series, with 30 s of rest before timing and 12 s between
repetitions. The second 16K series reversed the order and extended
the rests to 55 s and 18 s, respectively.

| Prompt | KV | MiB | Freeze, s | Best tok/s | MHz | Mean KL vs FP16, nats |
|---|---|---:|---:|---:|---:|---:|
| 4K Russian | FP16 | 145.69 | 0 | 77.248 | 1398.0 | 0 |
| 4K Russian | k46-out | 73.38 | 0.139 | 73.033 | 1398.0 | 0.00008298 |
| 4K Russian | k46-joint | 73.38 | 0.524 | 73.006 | 1398.0 | 0.00008311 |
| 16K C++ | FP16 | 577.69 | 0 | 67.051 | 1398.0 | 0 |
| 16K C++ | k46-out | 216.23 | 0.644 | 70.710 | 1394.1 | 0.00005810 |
| 16K C++ | k46-joint | 216.23 | 1.540 | 69.935 | 1373.3 | 0.00005077 |

All three 16K maxima came from the first series. The second series
peaked at 63.945 tok/s at 1,381.6 MHz for FP16, 67.154 at 1,387.4 MHz
for the seed and 68.351 at 1,378.0 MHz for joint. Both packed policies
beat FP16 on 16K decode in both series. The ranking between the packed
policies reversed. The kernels are shared, the clocks differed, and
the joint policy incurred more work before decoding.

The joint map changed 206/3,456 entries at 4K and 742/17,280 at 16K.
Both packed policies matched all 64 greedy successors and 16 held-out
top-1 decisions at each length. The two 16K runs reproduced the same
maps and logits within each packed policy. These results do not
establish quality on 256K inputs.

### Decision and evidence

Keep FP16 KV as the default and `k46-out` as the packed reference.
Use `k46-joint` only for experiments. Evaluating proposed changes
together catches destructive combinations on the calibration queries,
but the measured improvement did not transfer to later queries.
The two lost Q4_K_M answers also rule out a no-regression claim.
The following experiment separates proposal and acceptance while
holding generation out of both steps.

The local study at `/opt/mldata_ssd/cogni-ml/dory2-astra/next141`
contains `verified82.txt` and `cohort82.txt` for the pooled comparisons,
`interaction-report.py` for the individual versus joint gains,
`cap1.log` for the synthetic allocation test, and `timing-final.txt`,
`all-final.audit` and `gpu-scope.txt` for timing and device checks.
`verified-results.sha256` indexes the evidence. Recheck the comparisons
if the weights, tokenizer, prompt histories, capture schedule, quantizer,
planner or decoder change. Device timings apply to the tested M2 Max.

## Disjoint proposal and acceptance queries

The opt-in `k46-split` policy tests whether a separate validation block
reduces overfitting to the eight queries used for the page proposal.
Let `e` be the exclusive end of prefill at freeze time. Each of the nine
attention visits records two contiguous blocks of projected Q. Dory
passes the Q projection directly to attention without rotary embeddings.

1. Use only rows `[e-16, e-8)` to score the early seed and propose
   changes. Both calls use a visible prefix ending at `e-8`. The Metal
   kernels also apply each query's causal boundary inside this block.
2. On `[e-8, e)`, evaluate the complete early seed and proposal against
   dense attention. For each KV head, sum squared output error over
   eight queries and its three associated Q heads. Accept the proposed
   map for that KV head only on strict improvement. An equal or higher
   error keeps its entire early seed. The quota of each precision per
   KV head is unchanged by this step.
3. Freeze the selected pages using the existing K4/V4, K6/V6 and FP16
   layout. Calibration needs at least 16 hot rows. A freeze rejects
   incomplete samples, a moved cold boundary or a capture armed for
   another policy, even when the ranges happen to coincide.

The validation queries have different positions but share the causal
history of the proposal queries. They are not statistically independent.
The held-out replay starts **after** both blocks. For each step it feeds
the same Q4_K_M with FP16-KV token history, checks the dense prediction,
then compares each candidate against the dense attention output at
each visit. This measures local errors on fixed histories. Separate
free generations measure effects that propagate through later tokens.

### Isolating the change

The existing `k46-out` policy uses the late block for page selection.
Shifting selection eight tokens back changes the seed and can move
precision between KV heads. Comparing only `k46-out` and `k46-split`
therefore confounds this shift with the validation rule. In this split
study two probe controls use the same early seed as the runtime policy.
`k46-early` keeps the seed. `k46-early-joint` evaluates
the proposal on the early block itself. Comparing `k46-split` with
`k46-early-joint` isolates the effect of changing the acceptance queries.

### Calibration and later attention error

On 82 distinct Q4_K_M prompts (186,111 input tokens), the audit
reconstructed all 118,008 page/head entries across 738 visits.
The two gates saw the same 1,522 changed head proposals. Both accepted
680, only the early gate accepted 707, only the final gate accepted 66,
and neither accepted 69. The other 4,382 heads had identical maps.
On the last eight queries, accepting on the early block increased SSE
by 0.993% versus the early seed. Accepting on the final block decreased
it by 1.238%. That block is part of the selection procedure.

On the 2,321 **subsequent** decisions, the FP16-KV histories, all-16
zero errors, late seed maps and late seed error at every visit matched
the previous study. The table sums squared error over decisions and
visits. Each row uses the same histories across all four policies.

| Set | Decisions | Late seed | Early seed | Early acceptance | Final acceptance |
|---|---:|---:|---:|---:|---:|
| 24 calibration-study prompts | 1,114 | 29,476.13 | 23,683.62 | 23,704.24 | 23,674.35 |
| 38 original tasks | 1,009 | 18,477.10 | 17,671.48 | 17,725.87 | 17,672.45 |
| 12 earlier holdouts | 124 | 253.84 | 241.37 | 261.49 | 238.12 |
| 8 linked tasks | 74 | 258.81 | 200.96 | 207.81 | 202.62 |
| All 82 | 2,321 | 48,465.88 | 41,797.43 | 41,899.42 | 41,787.54 |

Compared with the late seed, split reduced total SSE by 13.779%
(49 prompts improved, 33 worsened). Leaving out each prompt in turn
gave changes from −16.124% to −11.657%. This aggregate weights long
and high-error responses heavily. On the 38-task subset alone, 19
improved and 19 worsened. Its −4.355% change can reverse sign after
removing one prompt.

Moving seed selection earlier accounted for nearly the whole decrease
(−13.759%). Using final instead of early acceptance reduced SSE by
0.267% on the same proposals (61 better, 18 worse, 3 tied). Against
keeping the early seed untouched, final acceptance reduced SSE by just
0.024%. Leaving out one prompt at a time gives −0.131% to +0.033%
for that comparison. A reliable gain over the simpler early seed
has not been established.

The first eight available decisions per prompt gave the opposite
result against the late seed (+3.329% over 513 decisions). In a
follow-up diagnostic, we held the set of 37 histories longer than
eight decisions fixed across both segments. Split raised total error
10.238% on decisions 1–8 and lowered it 15.350% on decisions 9 onward
(31 of 37 improved in the latter segment). These numbers describe
where the error changed. They do not validate a runtime switching rule.

### Free generation with separate query blocks

The four control arms came from the preceding joint study, verified
against their file hashes and the same inputs, GGUFs and tokenizer.
Both split arms generated fresh greedy answers. No run reached its
generation cap. The prior joint and late-seed token sequences were
identical at each weight precision. The table compares each policy
with FP16 KV at its own weight precision.

| Weights | KV | Correct / 82 | Fixed / lost | Facts / 64 | Identical sequences / 82 |
|---|---|---:|---:|---:|---:|
| BF16 | FP16 | 52 | — | 51 | 82 |
| BF16 | `k46-out` | 52 | 0 / 0 | 51 | 75 |
| BF16 | `k46-split` | 52 | 0 / 0 | 51 | 74 |
| Q4_K_M | FP16 | 50 | — | 51 | 82 |
| Q4_K_M | `k46-out` | 50 | 2 / 2 | 50 | 70 |
| Q4_K_M | `k46-split` | 50 | 1 / 1 | 53 | 75 |

Compared with `k46-out`, split changed 14,582 page/head entries at
Q4_K_M and 14,843 at BF16. All 82 prompts changed maps at both
precisions. At Q4_K_M, split restored the clinic answer but lost
the cue-count correction (6 instead of 3). The booking error persisted.

The 16 prose prompts have four required facts each. We reused 47
blinded verdicts only where the decoded answer, prompt, fields and
rubric matched exactly. We graded eight new answers with the arm
labels hidden and checked the results with the scoring CLI. These
are rubric-based judgments, not independent human evaluations.

With Q4_K_M, both packed policies mention the free shuttle, which
the FP16-KV answer omitted. Unlike `k46-out`, the split policy also
keeps the other clinic wings open. Two partial answers illustrate why
the individual facts matter. The museum answer assigns the signed
climate log to the correct borrower but omits two time constraints.
The port answer correctly places the fog after the stop but loses the
local restart detail. Counting whole answers alone hides these changes.

For each Q4_K_M prompt we also stopped at the first token where any
of FP16 KV, the late seed and split disagreed. This keeps the preceding
tokens identical. There were 12 such divergences. On six, both packed
variants disagreed with FP16. On the remaining six, the variant with
the smaller local SSE matched the FP16 token three times. This small
diagnostic gives no basis for treating lower SSE as a guarantee of
token agreement or factual correctness.

### What happens at the disputed digit

On the English booking prompt, all variants produced the same first
32 tokens. At decision 33, the correct setup time is 18:20. The
alternative is 18:25. The margin below is the logit for 0 minus the
logit for 5. For local SSE, each attention visit sees the dense inputs.
For the margin, the full model propagates each variant's attention
outputs through subsequent layers and through the shared token history.

| Policy | Local SSE, all nine visits | Margin | Last digit |
|---|---:|---:|---:|
| FP16 KV | 0 | +0.09866 | 0 |
| All pages FP16 | 0 | +0.09866 | 0 |
| `k46-out` | 61.1433 | −0.31612 | 5 |
| `k46-early` | 29.7797 | −0.75610 | 5 |
| `k46-early-joint` | 32.3214 | −0.93427 | 5 |
| `k46-split` | 29.9581 | −0.79634 | 5 |

The split policy more than halved the local error relative to
`k46-out` while increasing the logit advantage of the wrong digit.
The norm treats output directions equally. The model's decision
can be much more sensitive to some directions than to others.

### Separate 8K check

The six length extensions reuse earlier tasks and stay outside the
82-prompt total. On these 49,303 input tokens the two packed variants
matched all six FP16-KV trajectories at each weight precision. Every
arm scored 3/6. At Q4_K_M, the first eight available decisions per
prompt (32 total) gave SSE 30.6034 for the late seed, 25.0460 for the
early seed, 27.2438 for early acceptance and 24.4769 for split. Split
improved four histories versus the late seed and five versus the early
seed. This small repeated-task result does not establish generalization
to long prompts.

### Capacity and decode

The synthetic 262,144-position freeze on M2 Max kept the same page
counts and allocation as the joint policy. After one second the device
delta was 3,220,881,408 bytes. Adding the 293,760 raw host map bytes
leaves 50,304 bytes below 3 GiB. This excludes the host containers,
allocator overhead, weights and other inference buffers. Peak requested
Metal storage above the non-KV baseline during conversion reached
12,886,313,472 bytes (12.001 GiB). The final synthetic attention read
had zero absolute error. The test exercises capacity with uniform data,
not model quality on a 256K prompt.

Timed runs used Q4_K_M and queued decode on a Russian 4K prompt and
a C++ 16K prompt. Each process and repetition required three fresh GPU
samples at or below 10% utilization. Each series had four 64-token
intervals per policy after 32 warmup steps. The fastest interval must
have active frequency at least 1,370 MHz and both telemetry coverage
and utilization at least 70%. Freeze is a one-time cost from the same
process, excluded from decode. MiB denotes requested KV buffers.

| Prompt | KV | MiB | Freeze, s | Best tok/s | MHz | Mean KL vs FP16, nats |
|---|---|---:|---:|---:|---:|---:|
| 4K | fp16 | 145.69 | 0.000 | 75.431 | 1398.0 | 0.00000000 |
| 4K | k46-out | 73.38 | 0.144 | 72.101 | 1398.0 | 0.00008298 |
| 4K | k46-split | 73.38 | 0.489 | 72.697 | 1398.0 | 0.00008775 |
| 16K | fp16 | 577.69 | 0.000 | 66.084 | 1391.3 | 0.00000000 |
| 16K | k46-out | 216.23 | 0.632 | 70.054 | 1398.0 | 0.00005810 |
| 16K | k46-split | 216.23 | 1.523 | 70.416 | 1398.0 | 0.00007936 |

All 36 intervals qualified. The first series ran FP16, late seed,
split at 4K, then split, late seed, FP16 at 16K, with 30 s rest
before timing and 12 s between repetitions. A second 16K series
reversed the order and increased rests to 55 s and 18 s. Its best
results were 66.068, 69.720 and 69.950 tok/s respectively, all at
1,398 MHz. The two 16K series reproduced the logits for each policy
and the packed maps and buffers for each mixed policy.

Both mixed policies matched all 64 greedy tokens and all 16 held-out
top-1 choices against FP16 at each length. Relative to the late seed,
split changed 658 of 3,456 page/head assignments at 4K and 2,592 of
17,280 at 16K. Mean KL increased at both lengths.

Split decoded 6.56% faster than FP16 at 16K and 3.62% slower at 4K.
Its best 16K rate was just 0.52% above the late seed. The two mixed
paths share decode kernels and the difference is smaller than the
variation between the two split series. At 16K, adding the one-time
freeze to the fastest 64-token interval gives 0.968 s for FP16,
1.545 s for the late seed and 2.432 s for split, excluding prefill.
A decode-only lead does not establish shorter completion time.

### Decision and local evidence

Keep FP16 KV as the default and `k46-out` as the packed reference.
`k46-split` remains opt-in. The early seed is worth testing by itself
in free generation. It accounts for most of the attention improvement
and would skip both joint passes. A replacement must still address
the booking counterexample and preserve the corrected facts on new
prompts. The fixed-history early-seed probe does not test those
free-generation outcomes.

The local archive is `/opt/mldata_ssd/cogni-ml/dory2-astra/next142`.
See `cohort-4.txt`, `paired-4.txt`, `transfer-4.json`, `agreement-4.txt`,
`margins-4.txt`, the per-suite reviews, verdicts and `results.json`,
and `cohort-1.txt` and `transfer-1.json` for length extensions. The
capacity run is in `cap1.log`. See `timing-final.txt`, `all-final.audit`
and `gpu-scope.txt` for speed, clock and idle checks. The controls in
`next141` were generated before the split implementation at the same
settings. The parent revision for this experiment was `d40332c2`.
`source.sha256` records the tested files and `verified-results.sha256`
indexes the local evidence. Recheck these findings after any change to
the model, prompts, tokenizer, capture schedule, cache budget, scorer
or decode path. Speeds apply only to the tested device and conditions.

## Early seed and logit sensitivity

The earlier split study used `k46-early` only inside a fixed-history
probe. Here it can generate freely. With prefill ending at exclusive
position `e`, it scores only the projected queries in `[e-16,e-8)`
and gives the scorer a visible length of `e-8`. The late seed
(`k46-out`) scores `[e-8,e)`. Both leave the same FP16 suffix.
Neither runs the joint proposal or acceptance passes.

The opt-in `k46-logit` selector chooses one of those two complete maps
for all nine attention visits. It holds the weights fixed and runs
three one-token Metal forwards from the same recurrent checkpoint.
In free generation the token is the final **known prompt token**.
The first forward uses FP16 KV. Let `a` and `b` be the two highest
logit IDs on that forward, and let `m = z[a] - z[b]`. For each
candidate, measure the signed gap on **those same IDs**, even if
their order changes. Choose the early map only when
`abs(m_early - m) < abs(m_late - m)`. Ties keep the late map.
This is a finite difference through the model. It ignores changes
to other vocabulary entries and does not measure future sensitivity.

The trials restore the frontier and recurrent state after each append.
The actual generation consumes the prompt token again from the frozen
cache. The selector sees no task key or subsequent answer tokens.
The new [transfer audit](../scripts/dory2_reference/k6_logit_transfer.py)
first rechecks the split probe's causal scores, hashes both Q4_K_M
maps against it and checks that the selected map and generated IDs
equal the chosen standalone run. It excludes the calibration decision
from later attention SSE on the fixed FP16-KV histories. It compares
free token decisions only up to the first fork shared by the dense,
early and late trajectories.

### Capacity after calibration

The 256K synthetic fixture checks all nine page streams, their
directories, a known attention result at the last position and a final
full-model append. It warms the page pipelines, then charges the whole
change in Metal allocation to the cache, even if a trial also triggers
a first-use allocation elsewhere. Before changing the host representation,
the logit run exceeded the cap by 211,840 bytes. Its device delta was
262,144 bytes larger than the early run. The requested buffer counts
were identical. The allocation counter alone does not establish what
owns the difference.

The [host map](../src/ml/models/dory2/metal/k6_page_mode_map.cr)
now stores four audit tags per byte for all page policies. Export
expands a detached array. The GPU directory, budget, selected modes and
decoder are unchanged. The retained host payload fell from 293,760 to
73,440 bytes, with no adjustment to the original ceiling.

| Bytes at 262,144 positions | Early | Logit |
|---|---:|---:|
| Requested GPU KV | 3,220,867,584 | 3,220,867,584 |
| Net device allocation at 1 s | 3,220,881,408 | 3,221,143,552 |
| Device delta plus retained host tags | 3,220,954,848 | 3,221,216,992 |
| Remaining below 3 GiB | 270,624 | 8,480 |

The device readings were stable immediately, at 200 ms and at 1 s.
These are cache figures for this device and fixture. They exclude
weights, pre-existing workspaces, temporary host exports, object
headers and allocator metadata. The peak **requested** Metal storage
above the initial non-KV live set was 12,886,313,472 bytes (12.001 GiB)
in both runs. The dense prefix stays live through conversion. Neither
the peak physical footprint nor language quality at 256K was measured.

### Queued generation on M2 Max

Each separate Q4_K_M process warmed up for 32 steps before four
64-successor passes. The second FP16 16K process checked the initial
1371.5 MHz result against 1398 MHz. Take the best pass from the pool of
eligible repetitions, requiring three fresh idle readings at or below
10% before launch and each timed pass, at least 1370 MHz active-time
weighted frequency, at least 70% clock coverage and at least 70% busy.
A separate clock audit recomputed the rankings. The initial controls
used the frozen reference executables. The new binaries use packed
host tags. Freeze time is a separate single observation per process.

| Context and KV | Eligible | Best tok/s | MHz | Freeze s | Later mean KL (nats) |
|---|---:|---:|---:|---:|---:|
| Russian 4K FP16 | 4/4 | 77.246 | 1398.0 | 0 | 0 |
| 4K late | 4/4 | 73.485 | 1398.0 | 0.248 | 0.00008004 |
| 4K early | 4/4 | 72.690 | 1398.0 | 0.240 | 0.00008920 |
| 4K logit | 3/4 | 71.919 | 1386.9 | 0.473 | 0.00008920 |
| C++ 16K FP16 | 6/8 | 65.707 | 1398.0 | 0 | 0 |
| 16K late | 4/4 | 69.907 | 1398.0 | 0.556 | 0.00006075 |
| 16K early | 4/4 | 70.133 | 1398.0 | 0.542 | 0.00009317 |
| 16K logit | 4/4 | 69.969 | 1398.0 | 1.688 | 0.00006075 |

Every packed run matched all 64 dense successors and all 15 later
teacher-forced argmaxes. Both initial suffix inputs matched the dense
prediction. Independently recomputing the top two IDs and all three
signed margins from the first forced rows reproduced both choices.
The selected map, complete forced logit stream, final logit digest
and successor IDs matched the chosen standalone run. The early map
changed 655 of 3,456 entries at 4K and 2,427 of 17,280 at 16K.
At 4K the selector chose early, reducing the calibration gap error
from 0.03258 to 0.02139 despite higher subsequent KL. At 16K it
chose late. The decoder is shared. Differences of a few tenths of a
token per second between the packed runs do not establish a ranking.

Early beat FP16 by 6.74% in 16K decode and trailed by 5.90% at 4K.
At 16K, adding freeze time to the fastest 64-step interval gives
0.974 s for FP16, 1.471 s for late, 1.455 s for early and 2.602 s
for logit, excluding prefill. The logit trials add work before any
answer can be emitted. Short completions do not recover that cost.

For each of the 15 later rows the comparator identifies that row's
two highest dense logits, breaking ties by lower token ID. It measures
the absolute change of their signed gap. An independent stable sort
and scalar subtraction reproduced every mean. On **both** prompts
the selected map had lower distortion at calibration but higher
mean distortion afterwards. At 4K, early gave 0.02542 against 0.02187
for late. At 16K, late gave 0.01661 against 0.01452 for early. The
selected map gave the smaller error on 7 of 15 later rows in each
case. At 16K, late still had lower mean KL and a smaller worst gap
error (0.05263 versus 0.10799). A single pair does not describe the
full logit distribution.

### Free generation on 82 tasks

We reused the four byte-checked control files from the split study
for each cohort (FP16 KV and late, each at both weight precisions).
Early and logit generated fresh greedy answers on the same 186,111
input tokens. The 24, 38, 12 and 8 task cohorts have distinct prompts.
No run reached its generation limit. For all 164 choices the map and
entire generated token sequence matched the selected standalone arm.

Compare every packed arm against FP16 KV at its **own** weight
precision. A fix recovers a wrong answer. A loss changes a correct
answer to a wrong one. Identical means the full token sequence matches.

| Weights | KV | Correct / 82 | Fixed / lost | Facts / 64 | Identical / 82 |
|---|---|---:|---:|---:|---:|
| BF16 | FP16 | 52 | — | 51 | 82 |
| BF16 | Late | 52 | 0 / 0 | 51 | 75 |
| BF16 | Early | 52 | 0 / 0 | 51 | 73 |
| BF16 | Logit | 52 | 0 / 0 | 51 | 75 |
| Q4_K_M | FP16 | 50 | — | 51 | 82 |
| Q4_K_M | Late | 50 | 2 / 2 | 50 | 70 |
| Q4_K_M | Early | 50 | 1 / 1 | 52 | 75 |
| Q4_K_M | Logit | 49 | 1 / 2 | 51 | 71 |

Early changed 14,336 page/head assignments from late at Q4_K_M and
14,590 at BF16, affecting all 82 prompts at each precision. The BF16
selector chose early 25 times. It reduced the first gap MAE from
0.03733 for late to 0.03155 with no change in whole-answer accuracy.

Of the 66 objective tasks, Q4_K_M got 42 right with dense or late
and 41 with early or logit. Of the 16 prose answers it got 8 right
with dense, late or logit, and 9 with early. We reused 54 blinded
verdicts only on exact matches of prompt, rubric, fields and decoded
answer. One new answer was graded with arm labels hidden. The scoring
CLI reproduced the case-level verdicts. These are rubric judgments
on previously studied prompts, without independent human review.

### Does the first margin predict later decisions?

For Q4_K_M, all 118,008 mode entries in each standalone map agreed
with the corresponding seed in the prior split probe, over the same
738 visits. The selector took early on 37 prompts and late on 45.
It reduced mean absolute error on the **calibration** gap by 17.82%
against late. This improvement is built into the selection rule.

We removed the first decision of every prompt from the replay, leaving
2,239 decisions on fixed dense histories. Each SSE sums the squared
differences in attention outputs over all nine visits. These are local
errors on the same inputs. The free generations propagate those errors
through the model.

| Q4_K_M map | First gap MAE | Later SSE | Change vs late |
|---|---:|---:|---:|
| Late | 0.03915 | 48,326.38 | — |
| Early | 0.05713 | 41,549.08 | −14.02% |
| Logit | 0.03217 | 46,256.83 | −4.28% |

All three free trajectories (dense, early and late) agreed on 70
prompts. Of the 12 first forks, one was the calibration decision
itself. At six later forks both maps differed from dense. At the
five remaining later forks the selector chose the map matching dense
once. This is a small descriptive count. The comparison stops at the
first fork to avoid treating a later match on different histories as
a matched decision.

Early lowered later SSE on 53 prompts and raised it on 29. Removing
each prompt in turn gave changes of −16.39% to −11.79% against late.
The selector picked the lower-error map on 36 of 82 prompts.
Compared with late, it improved 22, worsened 15 and left 45 unchanged.
The total SSE weights long and high-error histories more heavily.

### Where the decision changes

The two Q4_K_M maps disagreed on whole-answer correctness on just two
tasks. The selector chose the incorrect answer both times.

* On the cue count, the dense model favored 6 over the correct 3 by
  0.20344 at the first decision. Early kept 6 (+0.04946). Late
  corrected it to 3 (−0.00537). Preserving the dense margin more
  closely preserved a model error.
* On the clinic summary, the selector picked late. At the first
  divergent token (decision 3), late matched dense and early did
  not. Early went on to mention that the other wings stay open.
  Both the dense and early answers met the rubric. Late omitted that
  condition. A first-token match on a common history does not certify
  the rest of a free answer.

On the booking task both maps turned the correct setup time 18:20
into 18:25. The trials measured the margin between two unrelated IDs
at the first decision. Their absolute errors were 0.00317 for early
and 0.01856 for late. All three runs then shared the first 32 tokens.
The [fixed-history digit probe](#what-happens-at-the-disputed-digit)
predicted the token actually emitted by each map at decision 33.
Choosing early more than halved the local attention SSE (61.14 to
29.78) but pushed the decisive gap further below zero (−0.31612 to
−0.75610). No choice between these two complete maps can recover
that digit on this prompt.

Both maps added the missing free fare in the ferry notice. Both
also changed which facts survived in some incomplete answers. In
the port summary, early and the selector kept the timing of the fog
but lost the local restart detail. Against the previous `k46-split`
experiment, early attributed the museum climate log to the wrong party.
Both museum answers missed two time conditions and failed the rubric.

### Repeated 8K controls

Six longer versions of existing tasks (49,303 input tokens) stay
outside the main total. At each weight precision all three packed
policies reproduced the complete dense trajectories. Every arm
scored 3/6. Of the first eight available Q4_K_M decisions per prompt,
26 remained after dropping calibration. Their SSE totals were 28.92
for late, 23.34 for early and 27.97 for the selector. This is a
short replay on repeated tasks.

### Decision on the two seeds

Keep FP16 KV as the default. Early is a simpler experimental alternative
to split. Their Q4_K_M free outputs differed on just the museum prompt,
where early lost one fact. The prompt-only logit selector adds three
model evaluations and chose the incorrect answer in both cases where
the two maps disagreed on correctness. Even an offline oracle choosing
the correct answer whenever either map produced it reaches only 51/82
at Q4_K_M, with the booking regression still present. A different
choice of pages is required there. A useful next test would change
the page allocation at fixed cost, measure its signed effect on several
known prompt-token gaps, then evaluate untouched later decisions and
new free answers. The disputed digit must stay outside calibration.

The parent revision is `bdb478b6`. The frozen control and probe archive
is `/opt/mldata_ssd/cogni-ml/dory2-astra/next142`. The corresponding
`next143` directory holds the protocol, binaries, hashes, raw runs,
`cohort-4.txt`, `transfer-4.json`, `witnesses.txt`, `crosscheck-4.txt`,
`cap3.log`, `cap4.log`, `timing-final.txt`, `margins.txt` and the clock
audits. The first logit capacity failure and an early 4K run stopped
by the idle guard before its first timed interval are excluded.
A control wrapper reported an error after all four child exits. The
individual zero exits, clock traces, matched IDs and independent timing
recomputation were checked before reusing those controls. Rebuild
and rerun after changes to the models, tokenizer, prompts, scoring,
policy, calibration, decode path or hardware. The capacity fixture
cannot establish real 256K answer quality.

## Signed effects of page exchanges on three decisions

The opt-in `k46-signed` policy starts from `k46-early` and uses
`k46-out` to nominate changes. Both maps come from the same dense
prefill and use the same per-visit quotas. The first eight entries of
each visit keep their early modes. This protects the first temporal
page from exchange without forcing all its heads to FP16.

For each unordered mode pair (4/6, 4/16 or 6/16), pair opposite
transitions by ascending entry index within a visit. Sort the resulting
disjoint pairs by their lower and upper indices. Take one per visit in
order 0, 8, 1, 7, 2, 6, 3, 5, 4 and repeat until four are selected
or the lists run out. This is a deliberately bounded search. It misses
three-way cycles and pages on which both seeds agree. A swap moves
precision between two 64-token KV-head pages in the same visit.
Every subset has exactly the same storage cost as its seed.

Use one dense checkpoint to measure three consecutive greedy decisions.
Free generation supplies the last prompt token. The timing harness uses
the dense prefix's own first prediction. In either case the next two
inputs are the dense model's predictions, independent of any target.
At each step fix the dense top two IDs and measure their signed logit
gap on the same input history for every candidate. A negative value
means that the challenger now outranks the original winner. Other
vocabulary entries can still win.

Let `d` be the three dense gaps, `s` the early gaps and `u_i` the
gaps after exchange `i` alone. Minimize the squared distance to `d`
of `s + sum(u_i - s)` over at most 16 subsets. If this predicts a
multi-exchange winner, measure that combination on the full model.
Publish the lowest **measured** squared error among the seed,
singletons and measured combination. Ties prefer fewer exchanges,
then the lower bit mask. The additive approximation can miss a better
combination. It cannot publish an unmeasured one.

The existing Metal page kernels and model forwards produce the
measurements. Crystal enumerates the tiny subset space on the host.
Each trial borrows the dense suffix, restores the recurrent state and
position and releases its temporary packed prefix. The selected map
is packed again for ordinary greedy decoding. With four exchanges
and a combined trial, calibration costs 21 one-token forwards and
six temporary packings. No draft tokens are committed.

The [transfer check](../scripts/dory2_reference/k6_signed_transfer.py)
uses a separate prompt-only replay. It binds the dense continuation
through EOS, the calibration gaps, the selected map digests and each
free run through its first fork. Later decisions always use the common
dense history. It reports the first three available decisions and all
subsequent decisions separately. An early EOS truncates the evaluation,
even though the selector always looks three steps ahead. This measures
transfer along one trajectory. Free answers are graded separately.

### Capacity and timing on the M2 Max

The capacity test initializes all nine visits with 261,120 cold
positions and 1,021 hot positions, then fills the last three positions
after calibration. Opposite K patterns in 128 pages of visit 8 force
four real exchange candidates. Both proposal and winner were mask 11
(three exchanges). A direct attention check on the analytic visit 0
fixture had maximum absolute error 1.20e-7 or less. The three appends
traversed every visit and reached position 262,144 with finite logits.
This checks capacity and addressing on synthetic KV. It says nothing
about answer quality on a natural 256K prompt.

* Dense KV used 9 GiB. After packing, the device delta above the
  non-KV baseline was 3,221,143,552 bytes immediately, after 200 ms
  and after one second. The compact host map adds 73,440 bytes, leaving
  8,480 bytes below 3 GiB, or 4,384 with an extra 4 KiB allowance
  for the decision record. The allowance is a budget estimate.
  Object headers, allocator overhead on the host and process RSS are
  outside this measure.
* The transient **requested** peak above the non-KV model and session
  buffers reached 12,886,313,472 bytes (12.0013 GiB). Dense and packed
  storage coexist during calibration. A 3 GiB peak limit would fail.
* The initial fixture allocated two extra 98,304-byte shared Q buffers.
  Its measured device delta plus map and allowance exceeded the cap by
  192,224 bytes. The checked-in fixture fills existing buffers directly
  with opposite finite query patterns and keeps the same budget test.
  A separate repeat copied the original ±0.25 queries through the
  existing KV staging allocation. It reproduced the device delta,
  winning mask and analytic error of the checked-in test. The
  production selector and the budget were unchanged.

Each timing series used four 64-token queued greedy repeats after
warmup. Require three fresh idle readings at or below 10% before
launch and each repeat. Rank the fastest repeat with at least 70%
clock coverage, at least 70% active time and active-weighted GPU
frequency of at least 1,370 MHz. The freeze times are separate
observations outside the timed decode.

| Prompt | Q4_K_M KV | Eligible | Tokens/s | MHz | Freeze (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| 4K | FP16 | 3/4 | 76.30 | 1398.00 | 0 |
| 4K | early | 4/4 | 72.99 | 1394.65 | 0.140 |
| 4K | signed | 2/4 | 72.84 | 1375.27 | 0.773 |
| 16K | FP16 | 4/4 | 66.59 | 1392.29 | 0 |
| 16K | early | 4/4 | 70.52 | 1398.00 | 0.541 |
| 16K | signed | 4/4 | 69.88 | 1398.00 | 1.547 |

All three modes reproduced the same 64 IDs at each length. Signed
moved four of 3,456 and four of 17,280 entries respectively. Its
best decode rates were 4.54% below and 4.94% above FP16 KV and
0.20% and 0.90% below early. Small differences between peak rates
do not establish a stable speed ranking. Calibration adds startup
cost. The 16K prefill plus freeze took 32.76 s for signed and
23.59 s for early in these individual runs, without a matched
prefill clock gate.

### Free generation on the same 82 tasks

The four cohorts have 82 distinct prompt hashes and 186,111 input
tokens. Reuse the frozen inputs, rubrics, control predictions and
identical text verdicts from the preceding early study. Grade the
four new prose responses blinded to the arm. Independent calls to
the scorer checked the paired results. All continuations ended in
EOS. An exact match below means the full token sequence matched the
same-weight FP16 KV run. Fixes and losses count **task results**
against that same reference, using the task keys or rubrics.

| Weights | KV | Correct / 82 | Exact IDs / 82 | Fixed | Lost | Prose fields / 64 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Q4_K_M | FP16 | 50 | 82 | 0 | 0 | 51 |
| Q4_K_M | early | 50 | 75 | 1 | 1 | 52 |
| Q4_K_M | signed | 49 | 73 | 1 | 2 | 51 |
| BF16 | FP16 | 52 | 82 | 0 | 0 | 51 |
| BF16 | early | 52 | 73 | 0 | 0 | 51 |
| BF16 | signed | 52 | 74 | 0 | 0 | 51 |

Both Q4_K_M packed arms restored the fact that the ferry shuttle was
free. Both used the superseded setup time for the booking. Signed
also dropped the clause keeping other wings open in the clinic
revision. Of four changed Q4_K_M answers relative to early, only
the clinic changed its grade. The BF16 signed arm preserved every
same-weight verdict despite eight changes in full token sequences.

The Q4_K_M selector changed 296 of 118,008 entries on 75 prompts.
Of 50 proposed combinations with multiple exchanges, two lost to
measured alternatives. On BF16 it changed 316 entries on 76 prompts
and rejected three of 56 multi-exchange proposals. Every selected map
kept the original packed byte count. Even on this small search the
sum of per-exchange effects cannot be treated as a measured result.

### Does a better fit carry over?

For Q4_K_M, a separate replay recovered every dense trajectory, both
map digests, all calibration records and each free prediction up to
and including its first fork. With all three calibration positions
included, 75 prompts improved their squared gap error and seven tied.
Three positions fell after EOS. Dropping them made one two-token
case (`cue_revision_en_02`) slightly worse, despite an improvement
over all three fitted positions. The live selector always evaluates
three positions. Restricting its objective to EOS would require a
separate test.

| Common dense history | Decisions | Early gap RMSE | Signed gap RMSE | Top-1 gains / losses vs early |
| --- | ---: | ---: | ---: | ---: |
| First three, through EOS | 243 | 0.089805 | 0.079749 | 1 / 0 |
| All later decisions | 2,078 | 0.143994 | 0.144134 | 0 / 3 |

For the 69 prompts reaching step four, signed reduced subsequent
squared gap error on 34, increased it on 29 and tied on six.
Steps 4–8 and 9–16 improved slightly in aggregate, then steps 17–32
and 33 onward got worse. The set of surviving prompts changes with
length. These descriptive slices cannot identify a universal horizon.

The one fitted top-1 recovery was `en_clinic_revision`. At decision 3,
the dense gap for " preliminary" over " screening" was +0.07855.
Early gave −0.02209 and signed gave +0.01071. Signed then agreed with
the dense output through token 36. At token 37 the dense gap for
" with" over " and" was +0.06315. Both packed maps had a negative
gap on that history. In free generation early had already taken a
different path that preserved every required clause. Signed took
the second fork and omitted a clause. Closer early tokens do not
guarantee better answers.

The six repeated 8K tasks add 49,303 input tokens and stay outside
the 82-task total. Both packed policies reproduced all six FP16 KV
token sequences for each weight type. All arms scored 3/6. On the
57 later Q4_K_M decisions, gap RMSE went from 0.033071 to 0.032882.
There were no top-1 changes.

### The booking counterexample

For `booking_resolution_en_02`, record CAL-52-B4 establishes
Auditorium D, start 19:10 and setup 18:25. Accepted CAL-52-A3
changes only the room to E. Pending CAL-52-D8 has no effect.
Signed CAL-52-X2 applies to the exact booking FORUM-731-K on
2027-06-02 and overrides setup to **18:20**. The answer cannot
be derived from a generic setup interval. Both BF16 controls and
the Q4_K_M FP16 KV run returned 18:20. The Q4_K_M early and signed
outputs used the superseded 18:25.

On the common prefix through token 32, the dense gap for digit 0
over 5 was +0.098660. Early had −0.756102 and signed had −0.755993.
An offline replay kept the token pair and all inputs fixed through
decision 33. None of the 16 masks recovered 0. Their gaps ranged
from −0.782785 to −0.591364. Neither complete seed nor any of the
18 single-visit substitutions between the seeds recovered 0 either.
The closest of those substitutions (late with visit 6 from early)
reached −0.037140, but changed the first temporal page in seven
visits relative to early. This is outside the signed policy.
The 36 measurements covered 35 distinct maps because mask 0
duplicates early.

We then removed the four-candidate limit for a diagnostic. Pair all
reciprocal transitions between early and late in ascending order as
above, still excluding entries 0–7. There were 81 disjoint pairs.
No singleton, entire visit's set of pairs or union of all 81 restored
the digit. Of the singletons, 45 shifted the disputed gap upward.

Rank those 45 by **observed** increase of the gap at step 33. Test
prefixes of length 1–12 and the entire positive set. A separate
greedy control adds one of the 81 unused pairs at a time to minimize
the predicted three-step calibration error. The same 36 dense
decisions through EOS were replayed for every map, including the
control. The first 32 predictions matched for all of them.

| Selection rule | Pairs | Predicted gap at 33 | Measured gap at 33 | Dense IDs through EOS |
| --- | ---: | ---: | ---: | --- |
| First three steps, greedy | 4 | −0.743839 | −0.743332 | No |
| First three steps, greedy | 12 | −0.656538 | −0.656761 | No |
| Step 33 in hindsight | 6 | +0.032873 | −0.011806 | No |
| Step 33 in hindsight | 7 | +0.130993 | +0.065348 | Yes |
| Step 33 in hindsight | 8 | +0.212168 | +0.130293 | Yes |

Seven was the first successful prefix **in this ranking**. This is
not a minimum over all subsets. In order, the zero-based
`(visit, entry, entry)` triples were (8,57,66), (5,85,89), (3,84,94),
(4,61,71), (5,73,83), (8,63,85) and (2,17,70). Fourteen entries
changed, every visit kept its quotas and all eight heads of the
first temporal page stayed intact. Six exchanges also demonstrate
why the sign of an additive prediction needs checking on the model.

All tested prefixes of length 7–12 and the full 45-pair positive
set reproduced the dense answer. All 12 greedy calibration prefixes
failed on this digit. The retrospective ranking used the disputed
future decision and its dense history. It **cannot** be used online
as measured here, and it contributes no credit to the 82 free runs.
This establishes that a suitable equal-cost map exists for this
case. It does not establish a way to identify that map from the prompt.

### Decision and evidence

Keep signed selection experimental. The three-step fit improved,
but the transfer and free-answer checks do not warrant enabling
it by default. A useful next test would rank a wider set of exchanges
on low-margin decisions in a withheld *prompt* suffix, then check
whether the ranking transfers to later free decisions on new tasks.
Do not tune it on the booking digit.

Local evidence is under
`/opt/mldata_ssd/cogni-ml/dory2-astra/next144`. The archive contains
`verified-results.sha256`, build and frozen-input hashes, GPU window
and DVFM checks, `cap1.log`, `cap2.log`, `sameQ1.log`,
`timing-final.txt`, `cohort82.txt`, `transfer82.json`, per-cohort
free runs and replays, and the separate booking diagnostics.
The latter include the probe sources and outputs in `diagnostic/`
and the checks in `check-booking.sh`, `check-pairs.py` and
`check-rank.py`. Rebuild and rerun for a different chip, model,
tokenizer, prompts, quotas, selection method, decode path or rubric.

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
for app in p6_free k6_page_probe k6_output_probe bench_p8_pages; do
  crystal build "$s/$app.cr" --release --link-flags="$link" -o "$RUN/$app" || exit 1
done
python3 -B -m unittest k6_pages_test p6_quality_test compare_p8_decoders_test \
  p6_fresh_test p6_fresh_prose_test p6_prose_test p6_tasks_test
crystal spec spec/dory2_k6_page_plan_spec.cr spec/dory2_k6_budget_page_plan_spec.cr
DORY2_GPU_TESTS=1 crystal spec --link-flags="$link" \
  spec/dory2_k6_page_plan_spec.cr spec/dory2_k6_pages_spec.cr \
  spec/dory2_k6_attention_spec.cr spec/dory2_k6_session_spec.cr \
  spec/dory2_queued_p8_pages_spec.cr spec/dory2_k6_pages_output_spec.cr
DORY2_GPU_TESTS=1 DORY2_K6_CAPACITY=1 DORY2_K6_CAPACITY_POLICY=k46-out crystal spec --release --link-flags="$link" \
  spec/dory2_k6_pages_capacity_spec.cr
d="$RUN/quality"
python3 -B "$s/p6_quality.py" prepare-fresh "$d" "$DORY2_TOKENIZER"
for arm in bf16 fp16 bf16-k6 k6 bf16-k46 k46 k46-control k6-guard bf16-k46-q k46-q bf16-k46-out k46-out; do
  case "$arm" in bf16*) model="$DORY2_GGUF" ;; *) model="$DORY2_Q4_GGUF" ;; esac
  scripts/run_safe.sh "$RUN/p6_free" 600 21000 "$model" "$arm" \
    "$d/inputs.jsonl" "$d/$arm.jsonl" || exit 1
done
python3 -B "$s/p6_quality.py" blind "$d" "$DORY2_TOKENIZER" --output-kv
```

Grade the distinct texts in `review.json` against their four checks.
Provide a JSON object keyed by the blinded key with a boolean `correct`,
a boolean array `fields`, and a nonempty `reason` per response.

```sh
python3 -B "$s/p6_quality.py" score "$d" "$DORY2_TOKENIZER" --output-kv \
  --verdicts "$d/adjudicated.json"
scripts/run_safe.sh "$RUN/k6_output_probe" 240 21000 "$DORY2_Q4_GGUF" "$d" \
  booking_resolution_en_02 field_kit_plan_ru_02 cue_revision_en_02 > "$RUN/probe.log" || exit 1
python3 -B - "$d" "$RUN/probe.log" <<'PYTHON'
import json, math, statistics, sys
from pathlib import Path
from p6_quality import index_rows, lines

suite, log = map(Path, sys.argv[1:])
ref = index_rows(lines(suite / 'inputs.jsonl'), lines(suite / 'fp16.jsonl'), 'fp16')
rows = [json.loads(x) for x in log.read_text().splitlines() if x.startswith('{')]
assert [r['id'] for r in rows] == list(ref)
for row in rows:
    case = ref[row['id']]
    assert row['prompt_sha256'] == case['prompt_sha256']
    assert len(row['held_out']) == min(8, len(case['ids']))
    for step in row['held_out']:
        assert all(len(v) == 9 and all(math.isfinite(x) and x >= 0 for x in v)
                   for v in step.values())
for policy in ('all-16', 'k46', 'k46-q', 'k46-out'):
    v = [sum(step[policy]) for row in rows for step in row['held_out']]
    print(policy, len(v), sum(v), statistics.mean(v), sorted(v)[math.ceil(len(v)*.95)-1], max(v))
PYTHON
for model in "$DORY2_Q4_GGUF" "$DORY2_GGUF"; do
  scripts/run_safe.sh "$RUN/k6_page_probe" 180 21000 "$model" \
    "$d/inputs.jsonl" "$d/fp16.jsonl" "$d/k6.jsonl" booking_resolution_en_02 \
    "$d/k46.jsonl" "$d/bf16-k46.jsonl" || exit 1
done
```

For a full replay, pass `--full` before the model to `k6_output_probe`
and check against `len(case['ids'])` in place of the eight-step limit.
For a step range from `lo` to `hi` inclusive, sum each row's
`held_out[lo-1:hi]`. For the matched prose analysis restrict rows to
those with at least 85 steps before taking these slices.
The optional case IDs must have a disagreement between dense and
reconstruction-based KV. Omit them to collect only per-step errors.

For the kit and cue interventions, replace the alternate output file
`k6.jsonl` with `k46.jsonl` and change the case ID. The two optional
map arguments must be in Q4_K_M, BF16 order. A replay rejects a change
to its own routing decisions. Add `--budget-sweep` before the model path
for the separate fixed-quota interventions. The sweep requires both maps.

Timings use the existing
[decoder comparison](dory2.md#matched-decode-on-the-m2-max) with `--decode=queued`,
`--warmup`, modes `fp16`, `k6`, `k46`, `k46-q` and `k46-out`, four repetitions and 64 steps.

For the separate 38-task check, use `prepare` in a new directory
instead of `prepare-fresh`. Run `bf16`, `fp16`, `k46`, `bf16-k46-out`
and `k46-out` with the same weight mapping. The five-arm subset uses
the Python API because `--output-kv` requires all twelve arms. Run the
following command once to produce the blind review. Grade it as above,
then rerun the command with the verdicts in `adjudicated.json`.

```sh
python3 -B - "$d" "$DORY2_TOKENIZER" <<'PY'
import sys
from pathlib import Path
from tokenizers import Tokenizer
from p6_quality import collect, dump, parse, score
directory, path = map(Path, sys.argv[1:])
arms = ('bf16', 'fp16', 'k46', 'bf16-k46-out', 'k46-out')
rows, review = collect(directory, Tokenizer.from_file(str(path)), path, arms)
assert len(rows) == 38 and len(review) == 8
blind = directory / 'review.json'
if not blind.exists():
    dump(blind, review)
else:
    assert parse(blind.read_text()) == review
    grades = parse((directory / 'adjudicated.json').read_text())
    print(score(rows, review, grades, arms)['all'])
PY
```

For the long retrieval check use a fresh directory and the same model
mapping as above, with the following subset. These six prompts are scored
automatically.

```sh
d="$RUN/length"
python3 -B "$s/p6_quality.py" prepare-8k "$d" "$DORY2_TOKENIZER"
for arm in bf16 fp16 k46 k46-q k6 bf16-k46 k46-out bf16-k46-out; do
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
arms = ('bf16', 'fp16', 'k46', 'k46-q', 'k6', 'bf16-k46', 'k46-out', 'bf16-k46-out')
rows, review = collect(directory, Tokenizer.from_file(str(path)), path, arms)
assert len(rows) == 6 and not review
print(score(rows, review, {}, arms)['all'])
PY
scripts/run_safe.sh "$RUN/k6_output_probe" 240 21000 "$DORY2_Q4_GGUF" "$d" \
  > "$RUN/probe-8k.log" || exit 1
```

Apply the eight-step aggregation above to this directory and its probe log.

### Reproduce the first-page and calibration comparison

Use the builds and environment above with a fresh directory. For the
six-arm free-generation comparison use `bf16`, `fp16`, `bf16-k46-out`,
`k46-out`, `bf16-k46-first-spread` and `k46-first-spread` in the Python
`collect` and `score` calls. Repeat with `prepare-fresh`, `prepare` and
`prepare-8k`. To repeat the extra first-page checks, include `k46-first`
on the 38 tasks and the 8K variants. For a full crossed comparison
include the individual interventions under both weight types. The ten-arm group has its own
`--spread-kv` flag for `blind` and `score`. The replay can calculate the
individual interventions directly and checks their routing digests if
their free-run files are present.

```sh
DORY2_GPU_TESTS=1 DORY2_K6_CAPACITY=1 DORY2_K6_CAPACITY_POLICY=k46-first-spread \
  crystal spec --release --link-flags="$link" spec/dory2_k6_pages_capacity_spec.cr
d="$RUN/spread"
python3 -B "$s/p6_quality.py" prepare-fresh "$d" "$DORY2_TOKENIZER"
for arm in bf16 fp16 bf16-k46-out k46-out bf16-k46-first-spread k46-first-spread \
           bf16-k46-first k46-first bf16-k46-spread k46-spread; do
  case "$arm" in bf16*) model="$DORY2_GGUF" ;; *) model="$DORY2_Q4_GGUF" ;; esac
  scripts/run_safe.sh "$RUN/p6_free" 600 21000 "$model" "$arm" \
    "$d/inputs.jsonl" "$d/$arm.jsonl" || exit 1
done
python3 -B "$s/p6_quality.py" blind "$d" "$DORY2_TOKENIZER" --spread-kv
# Grade the review before scoring.
python3 -B "$s/p6_quality.py" score "$d" "$DORY2_TOKENIZER" --spread-kv \
  --verdicts "$d/adjudicated.json"
scripts/run_safe.sh "$RUN/k6_output_probe" 330 21000 --spread --full \
  "$DORY2_Q4_GGUF" "$d" booking_resolution_en_02 field_kit_plan_ru_02 \
  > "$RUN/spread-full.log" || exit 1
```

Use the same aggregation with policies `all-16`, `k46-out`, `k46-first`,
`k46-spread` and `k46-first-spread`. With `--spread` the margin case IDs
must differ between `fp16` and `k46-first-spread`. For the six 8K cases,
keep `--spread` and omit `--full` and the margin case IDs. Time the
combined mode using `--decode=queued --warmup` against `fp16` as above.

### Reproduce the early-query comparison

Use the builds and guard above. Repeat the six arms with `prepare`,
`prepare-fresh` and `prepare-8k`. For the separate twelve-task set use
`python3 -B "$s/k6_tie_holdout.py" "$d" "$DORY2_TOKENIZER"` to create
the directory in place of the prepare command. It uses four variants
each of clock arithmetic, crate ordering and dispatch updates. All
evidence must appear exactly once before the dense suffix.

```sh
python3 -B -m unittest k6_tie_audit_test k6_tie_holdout_test
DORY2_GPU_TESTS=1 DORY2_K6_CAPACITY=1 DORY2_K6_CAPACITY_POLICY=k46-tie \
  crystal spec --release --link-flags="$link" spec/dory2_k6_pages_capacity_spec.cr
d="$RUN/tie"
python3 -B "$s/p6_quality.py" prepare-fresh "$d" "$DORY2_TOKENIZER"
for arm in bf16 fp16 bf16-k46-out k46-out bf16-k46-tie k46-tie; do
  case "$arm" in bf16*) model="$DORY2_GGUF" ;; *) model="$DORY2_Q4_GGUF" ;; esac
  scripts/run_safe.sh "$RUN/p6_free" 600 21000 "$model" "$arm" \
    "$d/inputs.jsonl" "$d/$arm.jsonl" || exit 1
done
python3 -B "$s/p6_quality.py" blind "$d" "$DORY2_TOKENIZER" --tie-kv
# Grade new prose blind. Omit --verdicts for objective-only suites.
python3 -B "$s/p6_quality.py" score "$d" "$DORY2_TOKENIZER" --tie-kv \
  --verdicts "$d/adjudicated.json"
scripts/run_safe.sh "$RUN/k6_output_probe" 330 21000 --tie --tie-scores --full \
  "$DORY2_Q4_GGUF" "$d" booking_resolution_en_02 > "$RUN/tie-full.log" || exit 1
python3 -B "$s/k6_tie_audit.py" "$RUN/tie-full.log" "$d"
```

For the six 8K variants omit `--full` and the booking case ID to replay
up to eight decisions.
Use the same queued benchmark as above with `fp16`, `k46-out` and
`k46-tie` in separate processes.

The earlier archive is `/opt/mldata_ssd/cogni-ml/dory2-astra/next137`.
See `query/results.json`, `interventions.txt`, `sweep.txt`,
`session2-{legacy,final}.log`, `length/check-6.json`, and the per-run
`.audit` files. The output scoring archive is
`/opt/mldata_ssd/cogni-ml/dory2-astra/next138`. It includes
`spec1.log`, `cap1.log`, `query/results.json`, `suite/results.json`,
`length/check-8.json`, `heldout.txt`, `probe1.log`, `probe-full1.log`,
`full.txt`, `probe-8k1.log`, `heldout-8k.txt`, `maps.txt`,
`f4a-vs-o4a.json`, `f16a-vs-o16a.json`, the per-run clock traces
and idle samples.

The first-page and spread-query archive is
`/opt/mldata_ssd/cogni-ml/dory2-astra/next139`. See `spec3.log`, `cap1.log`,
`query/ablations/results.json`, `cross/results.json`, `suite/results.json`,
`length/results.json`, `combined-extra.txt`, `replay-query-verified.txt`, `replay-length.txt`,
`strata.txt`, `maps.txt`, the per-series `.audit` files, `f4a-vs-o4a.json`,
`f16a-vs-o16a.json` and `timing-verified.txt`.

The early-query archive is
`/opt/mldata_ssd/cogni-ml/dory2-astra/next140`. See `spec2.log`, `cap1.log`,
`probe-full1.log`, `probe-8k1.log`, `tie-audit-{query,length}.json`,
`replay-{query,length}.txt`, `paired-error.txt`, the four dataset
directories, `summary-all.txt`, `study-verified.txt`, `all.audit`,
`mirror.txt`, `repeat-check.txt` and the per-series timing and clock files.

The results apply to these GGUFs, prompt and tokenizer
hashes, generation settings, policy, Metal implementation and device.
Rerun the affected checks if any of these change.

### Reproduce the joint comparison

Use the builds and idle guard above. Run each arm separately in a fresh
directory. The example uses the eight linked tasks. For the other suites
substitute `prepare`, `prepare-fresh`, `prepare-8k` or the twelve-task
generator from the preceding comparison. For prose, run `blind` with
`--joint-kv` and supply the resulting adjudications to `score` as above.

```sh
python3 -B -m unittest k6_joint_audit_test k6_joint_holdout_test
DORY2_GPU_TESTS=1 crystal spec --link-flags="$link" spec/dory2_k6_joint_output_spec.cr
DORY2_GPU_TESTS=1 DORY2_K6_CAPACITY=1 DORY2_K6_CAPACITY_POLICY=k46-joint \
  crystal spec --release --link-flags="$link" spec/dory2_k6_pages_capacity_spec.cr
d="$RUN/linked"
python3 -B "$s/k6_joint_holdout.py" "$d" "$DORY2_TOKENIZER"
for arm in fp16 k46-out k46-joint bf16 bf16-k46-out bf16-k46-joint; do
  case "$arm" in bf16*) model="$DORY2_GGUF" ;; *) model="$DORY2_Q4_GGUF" ;; esac
  scripts/run_safe.sh "$RUN/p6_free" 600 21000 "$model" "$arm" \
    "$d/inputs.jsonl" "$d/$arm.jsonl" || exit 1
done
python3 -B "$s/p6_quality.py" score "$d" "$DORY2_TOKENIZER" --joint-kv
scripts/run_safe.sh "$RUN/k6_output_probe" 390 21000 --joint \
  --joint-scores "$d/scores.jsonl" --full "$DORY2_Q4_GGUF" "$d" > "$d/probe.log" || exit 1
python3 -B "$s/k6_joint_audit.py" "$d/probe.log" "$d/scores.jsonl" "$d"
```

The audit rebuilds the seed and proposal from the saved costs, checks
per-head quotas and rollback, then compares the accepted maps with the
free-generation runs. Sum `held_out` across all nine visits at each fixed
FP16-KV decision. For the six 8K extensions omit `--full` and pass
`--first-eight` to the audit to check the first eight available
decisions. Use the same queued benchmark as above with `fp16`, `k46-out` and `k46-joint`.

### Reproduce the split comparison

Use the same builds and idle checks. Prepare a fresh suite as above and
replace both `k46-joint` arms with `k46-split` and `bf16-k46-split`.
Select `--split-kv` for blind review and scoring. The split study
requires no free generations for either early control.

```sh
PYTHONPATH="$s" python3 -B -m unittest k6_joint_audit_test k6_split_transfer_test
DORY2_GPU_TESTS=1 DORY2_K6_CAPACITY=1 DORY2_K6_CAPACITY_POLICY=k46-split \
  crystal spec --release --link-flags="$link" spec/dory2_k6_pages_capacity_spec.cr
scripts/run_safe.sh "$RUN/k6_output_probe" 600 21000 --split \
  --joint-scores "$d/scores.jsonl" --full "$DORY2_Q4_GGUF" "$d" > "$d/probe.log" || exit 1
python3 -B "$s/k6_joint_audit.py" --split "$d/probe.log" "$d/scores.jsonl" "$d"
python3 -B "$s/k6_split_transfer.py" --suite "$d" "$d/probe.log" "$d/scores.jsonl"
```

Repeat `--suite DIR PROBE_LOG SCORES` to pool distinct prompts. The
transfer report reruns each audit and rejects repeated IDs or token
hashes. With full replays it also compares decisions 1–8 and 9 onward
for the same histories longer than eight decisions. Keep length
extensions separate. For truncated replays omit
`--full` and pass `--first-eight` to both Python programs. Benchmark
`fp16`, `k46-out` and `k46-split` in separate queued processes.

### Reproduce the early seed and logit comparison

Use the same builds and idle checks. For an existing split study, let
`split` be its suite directory and `d` a new directory. Copy the frozen
inputs, task keys, manifest and four controls exactly. Run each new arm
as a separate process. The prompts must have a nonempty cold prefix and
one final prompt token withheld from prefill.

```sh
python3 -B -m unittest k6_logit_transfer_test k6_pages_test compare_p8_decoders_test
mkdir "$d" || exit 1
for name in inputs.jsonl keys.jsonl manifest.json bf16.jsonl fp16.jsonl bf16-k46-out.jsonl k46-out.jsonl; do
  cp "$split/$name" "$d/$name" || exit 1
done
for arm in k46-early k46-logit bf16-k46-early bf16-k46-logit; do
  case "$arm" in bf16*) model="$DORY2_GGUF" ;; *) model="$DORY2_Q4_GGUF" ;; esac
  scripts/run_safe.sh "$RUN/p6_free" 600 21000 "$model" "$arm" \
    "$d/inputs.jsonl" "$d/$arm.jsonl" || exit 1
done
python3 -B "$s/p6_quality.py" blind "$d" "$DORY2_TOKENIZER" --early-kv
python3 -B "$s/k6_logit_transfer.py" \
  --cohort "$split/probe.log" "$split/scores.jsonl" "$split" "$d"
```

Repeat `--cohort` for disjoint suites. Pass `--first-eight` only for
the separate truncated probes. After reviewing the blinded responses,
use `score` with `--early-kv` and the verdict file as above. Repeat the
capacity spec with `DORY2_K6_CAPACITY_POLICY` set to each new policy.
For timings, run `fp16`, `k46-out`, `k46-early` and `k46-logit` in
separate queued processes. The benchmark calibrates with the dense
prefix's own first prediction. Use the comparator's `post_calibration`
fields for matched teacher-forced metrics. They discard row zero
from **all** four runs, even when the first suffix input differs
from that prediction. The remaining 15 rows have 14 labels.

### Reproduce the signed page comparison

Start with a frozen early study in `early`, and use a new directory
`d` per cohort. Use the build, fresh GPU idle checks and single-process
lease above. All prompts need one withheld input token, at least three
decode positions and a nonempty cold prefix.

```sh
python3 -B -m unittest k6_signed_transfer_test k6_pages_test p6_quality_test compare_p8_decoders_test
crystal spec spec/dory2_k6_signed_plan_spec.cr
DORY2_GPU_TESTS=1 DORY2_K6_CAPACITY=1 DORY2_K6_CAPACITY_POLICY=k46-signed \
  crystal spec --release --link-flags="$link" spec/dory2_k6_pages_capacity_spec.cr
mkdir "$d" || exit 1
for name in inputs.jsonl keys.jsonl manifest.json bf16.jsonl fp16.jsonl \
  bf16-k46-out.jsonl k46-out.jsonl bf16-k46-early.jsonl k46-early.jsonl; do
  cp "$early/$name" "$d/$name" || exit 1
done
for arm in k46-signed bf16-k46-signed signed-replay; do
  case "$arm" in bf16*) model="$DORY2_GGUF" ;; *) model="$DORY2_Q4_GGUF" ;; esac
  scripts/run_safe.sh "$RUN/p6_free" 600 21000 "$model" "$arm" \
    "$d/inputs.jsonl" "$d/$arm.jsonl" || exit 1
done
python3 -B "$s/p6_quality.py" blind "$d" "$DORY2_TOKENIZER" --signed-kv
python3 -B "$s/k6_signed_transfer.py" "$d"
```

After grading the blinded texts, use `score` with `--signed-kv` and
the verdict file as above. Pass multiple directories to the transfer
check only for distinct tasks. Keep length extensions separate.
Run the queued timing protocol with `fp16`, `k46-early` and
`k46-signed` separately. For a matched comparison drop three rows
from every teacher-forced logit trace and the corresponding labels,
leaving 13 rows and 12 labels.
