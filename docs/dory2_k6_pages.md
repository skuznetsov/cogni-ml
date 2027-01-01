# Dory2 mixed KV pages on Metal

This experiment asks two different questions. Can the complete cache fit
in 3 GiB at 262,144 tokens? Can a page selector preserve
the answers obtained with the same weights and dense FP16 KV?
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
V a per-row range over groups of channels. The baseline score is summed squared K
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
* [`k46-out`](#causal-attention-output-scoring) uses the same eight
  queries and the same quotas. It ranks the effect of changing one cold
  head-page on the complete causal attention output.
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
| Mixed, all four selectors | 3,220,867,584 | 2.9997 |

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
baseline for this workload. A future test could retain those queries and
use earlier samples only to break close page rankings. It should check
the booking, kit and clinic failures and use unseen prompts before any
promotion. The 256K fixture provides no evidence of semantic parity at
that length.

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

The results apply to these GGUFs, prompt and tokenizer
hashes, generation settings, policy, Metal implementation and device.
Rerun the affected checks if any of these change.
