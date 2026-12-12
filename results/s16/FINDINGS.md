# Step 16 — RTX 5070 and one Tesla M10 on WRX80

The target is Qwen4-35B-A3B on the installed Basalt B003 engine. The M10 has four GM107 dies. The Q8 control uses four sliced helpers, a 16-row helper build, INT8 KV, a 204,800-token context ceiling and RAM-resident experts and PLE. The concurrency control adds four running slots. The MXFP8 comparison runs on the 5070. Targeted Q4 comparisons use the existing Q4_K_M pack.

All ten experiment families ran. All 43 benchmark engine runs passed 10/10 medium SQL checks. The standalone prefix and kernel measurements are additional. Four changes showed a workload-specific benefit: a checkpoint inside a user message, Q8 helpers with a Q4 main pack, window-ranked Q8 expert placement for short decode, and native MXFP8 for long cold prefill. Alternate draft successor reuse merits further work. The 32-row helper gave inconsistent results. Keep stock for the tested CPU split, sensitivity mask, alternative Q8 tile and fused M10 kernel. These were isolated test builds. [Run metrics and probe comparisons](results.json) · [Full run records](ledger-s16.jsonl)

## Cross-request prefix reuse

Four independent HTTP requests shared a 63K document in pairs. Each changed its last instruction and requested a different integer. Both layouts produced the four expected answers. Each pair had a different first document token so the second pair started cold.

| Shared text location | Cold engine prompt times | Repeated-prefix request wall time | Reused tokens |
|---|---:|---:|---:|
| Inside a single user message | 8.40, 8.64 s | 8.92, 8.78 s | 0, 0 |
| Separate system message | 8.70, 8.71 s | 0.321, 0.297 s | 63,451 on both |

The shared system-message boundary already creates a reusable checkpoint. For a real application this applies to trusted shared instructions or schemas that belong in that role. Putting a mutable suffix in a separate request did not produce a checkpoint inside the first user message. The first user-message request included model startup in its wall time, so the cold column uses reported prompt evaluation time.

An isolated engine build added a 4,096-token-aligned checkpoint inside a long user message. The two repeated suffix requests reused 61,440 tokens and took 1.225 and 1.000 seconds. Stock reused zero tokens and took 8.92 and 8.78 seconds. Changing the first document token correctly produced zero reuse. The patch answered all four simple suffix requests correctly. A second four-request test retrieved an ID from the beginning of the document. Both stock and patched engines returned the first ID twice, produced SQL on the first cold request for the changed document, and returned the correct updated ID on the following request. The patched repeats took 1.039 and 1.066 seconds. Only one active document and one client were exercised. [Patched suffix requests](prefix-checkpoint.jsonl) · [Patched ID requests](prefix-content.jsonl) · [Stock ID requests](prefix-content-stock.jsonl)

## Placement replay

47 traces, five folds split by conversation, twelve four-token windows per trace, 40 layers and exactly 2,260 expert slots. Ranking by distinct windows that use each expert reduced mean distinct helper misses in every fold. The five frequency results were 10.278, 10.376, 10.374, 10.796 and 11.809 per layer. The corresponding window-ranked results were 9.562, 9.772, 10.112, 10.260 and 11.005. Fully local windows remained below 0.2%. These traces approximate verifier work with four consecutive routed tokens. They omit rejected speculative tokens and contain no measured window duration.

## Q8 helper overflow in two consecutive chunks

Order was control, candidate, candidate, control. Each entry is the aggregate generated tokens per second across the two fixed workload waves.

| Treatment | One request | Four requests | SQL checks |
|---|---:|---:|---:|
| 16-row helper | 149.78 | 200.82 | 10/10 |
| Overflow chunk | 148.30 | 195.81 | 10/10 |
| Overflow chunk | 152.28 | 203.43 | 10/10 |
| 16-row helper | 150.97 | 204.91 | 10/10 |

The extra sequential round trip gave 199.62 tok/s at four requests against 202.87 for the control (−1.6%). Keep the control over this version. The single-dispatch 32-row test measures a different implementation of the same idea.

The single-dispatch 32-row build reached 198.54 and 203.21 aggregate tok/s with four short requests, against 194.87 and 194.05 for 16 rows (+3.3%). The independent final pair reversed that result, 193.03 versus 198.97. Serving two simultaneous 63,459-token requests took 18.99 seconds with 32 rows versus 18.93 with 16. Their cached follow-ups took 2.09 versus 1.92 seconds. Retain 16 rows. In the separate CPU self-check, 107 of the last reported 20,480 entries beyond row 16 differed by over 0.001 relative to the row maximum, with a peak of 0.00660. Self-check timings are excluded from throughput comparisons.

## Q8 placement on the WRX80

The six live screens ran in stock, frequency, window, window, frequency, stock order. Each run checked the same Python, TypeScript and SQL workloads. Decode is the harmonic mean across those three workloads. Every run passed 10/10 SQL checks.

| Expert placement | First decode tok/s | Repeat decode tok/s | Mean |
|---|---:|---:|---:|
| Stock | 183.73 | 178.91 | 181.32 |
| Frequency ranking from the 47 traces | 183.33 | 181.47 | 182.40 |
| Distinct four-token windows from the same traces | 193.43 | 188.38 | 190.91 |

Window ranking improved the mean by 5.3% over stock and 4.7% over frequency ranking.

On the two longer test runs, the short-workload means were 178.76 and 181.09 tok/s for window ranking against 176.05 and 173.43 for stock. The long SQL answers themselves favored stock. All long SQL checks, follow-up answers and tool calls passed. Each long-context condition was measured once.

| Input and measurement | Stock Q8 + M10 | Window-ranked Q8 + M10 | MXFP8 on 5070 |
|---|---:|---:|---:|
| 63,453 tokens, prompt seconds | 8.5 | 8.5 | 7.0 |
| 63,453 tokens, SQL decode tok/s | 208.1 | 205.6 | 149.2 |
| 200,219 tokens, prompt seconds | 28.2 | 28.1 | 23.6 |
| 200,219 tokens, SQL decode tok/s | 181.9 | 161.7 | 117.7 |

MXFP8 has a use case for long cold inputs with brief answers. Its 48-prompt agreement with the earlier Q8-alone reference was 12/48 exact with a 3.03% first-divergence rate. Stock Q8 + M10 was 13/48 and 2.53%, and window-ranked Q8 + M10 was 14/48 and 2.62%. Exact agreement measures reproducibility against that reference, not answer correctness.

## Predicted CPU/M10 split

Reserving low-reuse singleton experts for the CPU gave 172.45 and 176.25 tok/s versus 181.21 and 177.89 for the two surrounding stock Q8 controls. The means were 174.35 and 179.55 tok/s (−2.9%). All four passed 10/10 SQL. Keep the existing dispatch over this cost rule.

## GPU kernel screens

The gate/up/down fusion produced exactly the baseline outputs on the tested M10 shapes. Its fastest variant took 324.5, 378.2, 585.1 and 695.8 µs across four shapes. The existing two-launch implementation took 254.0, 352.4, 427.6 and 624.5 µs. The smaller launch count cost time at every shape. [M10 timings](fusion.log)

The alternative Q8 tensor-core tile on the 5070 agreed with the engine within 1.2×10⁻⁷ relative L2 across all four synthetic matrix shapes. It took 3.4–6.5× as long as the stock grouped matrix multiplication. Both measurements timed kernels in isolation. [5070 timings](tile.log)

Synchronized layer timing attributed 3.23 of 8.53 seconds (38%) of the 63K Q8 prefill to routed-expert execution, including staging. At 8K the same path accounted for 0.51–0.54 of 1.13–1.15 seconds.

## Sensitivity-ranked mixed precision

At layer 20, each of two frequency-matched masks replaced the outputs of 11 offloaded Q8 experts with their Q4_K counterparts during decode. The later calibration rows gave median relative L2 errors of 0.112 for the low-error set and 0.129 for the high-error set. On the 24 held-out prompts, substitutions in the low-error set gave 4 exact matches and 2.80% first divergences relative to the diagnostic Q8 helper run. The high-error set gave 8 and 2.24%. The local error ranking did not predict better whole-answer agreement in this test. This sampled one layer and simulated lower precision at the output, so it gives no throughput or packing result. [Mask calibration](masks.log)

## Alternate DFlash successor

Across 883 recorded Q8 verifier windows, the second-choice token matched 173 of 377 target corrections. For 170 matched corrections with an observable next position, the alternative branch also predicted the following target token correctly 115 times (67.6%). A corrected token already comes from the verifier; the successor is the opportunity for additional useful work.

A live greedy-only variant submitted one successor to the normal verifier in place of generating a fresh draft block when the corrected anchor and its position both matched. Two repeats reached 183.71 and 188.13 tok/s against surrounding identically instrumented controls of 180.00 and 181.39 (+2.9% on average). All four passed 10/10 SQL. The live tests submitted 122 and 13 successors respectively; only the first included the full 48-prompt probe. The first live mean includes no probe timing. This provides preliminary evidence for recovering a successor. The prototype still copies the draft candidates back to the host and the measurement does not establish a production speedup over uninstrumented stock.

## Different weight formats on the two cards

With Q4_K_M as the primary pack, serving used the same Q4 prefill and local experts in both conditions. The candidate loaded Q8 weights for the 5,898 nonresident experts held by the four M10 dies during decode. The first two long pairs ran in opposite order. Every run passed 10/10 medium SQL checks. Both configurations also passed the long SQL, follow-up and tool checks at both lengths.

| Measurement | Q4 main and helpers | Q4 main, Q8 helpers |
|---|---:|---:|
| Three-workload decode, first screen (tok/s) | 229.54 | 245.42 |
| Three-workload decode, 63K suite (tok/s) | 229.09 | 241.36 |
| Three-workload decode, 200K suite (tok/s) | 226.46 | 241.88 |
| 63K prefill (s) | 8.4 | 8.4 |
| 63K SQL decode (tok/s) | 236.2 | 230.3 |
| 200K prefill (s) | 27.5 | 27.6 |
| 200K SQL decode (tok/s) | 193.9 | 216.5 |
| 200K continuation decode (tok/s) | 195.5 | 257.1 |

Mixed weights improved the three-workload mean by 6.4% across the three paired measurements. The 200K SQL decode improved 11.7% in one pair. The Q8 agreement probe varied between comparisons and did not establish a general quality gain. The separate native NVFP4 screen reached 252.17 tok/s on the 5070 alone and 253.82 with Q8 helpers, a 0.7% difference on one pair. Both scored 10/10.
