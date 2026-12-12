# WRX80 research follow-up

The system is a Threadripper PRO 3955WX with 188 GiB usable RAM, a 12 GB RTX 5070 and one four-die Tesla M10. Model weights were Q8_0 for every engine experiment. Cache or drafter formats named below describe a component of the workload. Both stock and candidate engine runs used the same temporary RAM-staged pack, native DFlash2, four sliced helpers, a single running slot and a 204,800-token context ceiling. Stock means the installed B003 binary. The binary changes were isolated test builds.

[Run-by-run measurements](MEASUREMENTS.md) · [Papers, implementations and coverage](RESEARCH.md) · [Machine-readable results](results.json)

## What the comparisons measure

The short screen is the harmonic mean of generated tokens per second for one Python, one TypeScript and one 8K SQL task. The 63,453-token and 200,219-token runs time reading a document, generating the SQL answer and generating a separate continuation. The short screen can improve even when the long continuation gets slower. The 48-prompt probe collects log probabilities. Even two stock engines can generate different text at temperature zero, so exact agreement with stock measures reproducibility. The separate 13-task test omits log probabilities, measures time and generated length for each answer, and checks four structured answers against explicit values.

The original prototype retains a sibling from the existing DFlash scores on the 5070. If the target corrects a draft to that sibling, the next window can propose its recorded successor immediately. The target still verifies the proposal. The one-successor full run logged at least 128 reuse windows. A second path reuses transitions predicted by verifier rows, and a third copies a matching suffix from committed output. Their source histories and activation rates differ.

The code-ranked draft vocabulary also changes memory placement. The 4,096-token build logged 4,096 listed selector rows and 2,271 initial main-GPU expert slots. The measured effect includes the engine's automatic reallocation of freed memory. An isolated engine with the list override disabled provides a control for rebuilding the code.

## Repeated-document scheduling

On the 5070 and four M10 helper dies, eight already-waiting requests for four 63K documents shared an engine using S16's in-user checkpoint. Arrival order A–B–C–D–A–B–C–D took 74.72 and 74.82 seconds. Grouping A–A–B–B–C–C–D–D took 41.26 and 41.21 seconds (44.9% less). Mean time from arrival to completion fell from 42.15 to 25.40 seconds. The four second requests per grouped run each reused 61,440 tokens. Arrival order had zero deep hits. All 32 integer answers were correct. Reordering can delay an individual early request, and this experiment measures no waiting to gather a batch. [Individual requests](queue.jsonl)

## M10 kernel changes

Five variants reproduced the native output at four routed shapes. None consistently accelerated the two-kernel slice. At 16 groups and 26 entries the two stock measurements were both 427.8 µs, versus 459.9–460.1 for read-only loads, about 461 for explicit caching or streaming, 466 for narrower integer multiplication, and 535 for exact FP32 dot products. The opening 8-group stock time varied with run order, but the closing stock control was faster than all five alternatives. Retain the stock helper. [Forward and reverse timings](maxwell.log)

## Expert prediction and movement

Charging twice as much for evicting a main-GPU expert without a complete M10 backup gave 172.62 and 175.22 short tok/s. Charging four times as much gave 165.89 and 169.46. The 1× implementation control gave 173.51. Capping the stock adaptation schedule at 16 swaps every four rounds gave 149.40 and 151.81. These results favor the installed adaptation policy. The replay below tested a separate, one-time placement change following an observed prefix.

Five conversation-held-out folds used 47 real routing traces. In each test request, the first 16 observed tokens provided routing history. The following 32 tokens supplied eight four-token windows. Every placement had exactly 2,260 main-GPU expert slots. The window trace counts unique helper expert groups per layer. Rejected draft tokens and online transfer time are absent.

| Placement rule | Mean helper groups per layer | Mean main-GPU experts replaced |
|---|---:|---:|
| Global four-token-window ranking | 10.178 | 0 |
| Give extra weight to high-spill layers and windows | 10.322 | 212 |
| Blend four similar earlier requests with the global profile | 8.261 | 669 |
| Blend this request's observed routes with the global profile | 6.083 | 936 |
| Limit the history-based change to 64 replacements | 9.082 | 64 |
| Hindsight placement using the test windows themselves | 1.204 | 1,225 |

The next-window predictor chose one nonresident expert per layer and hit 45.9% versus 11.6% for the static top miss. Predicting from the immediately preceding layer in the same window hit 50.9% versus 11.6%. Following a predicted expert over four subsequent windows gave only 1.60 group uses per proposed upload. At 3,342,336 Q8 weight bytes and the engine's 27.8 GB/s calibrated link, one unhidden one-way upload costs about 120 µs. S16's M10 timings imply about 30 µs per group on its tested shapes. Multiple reuses or spare transfer bandwidth matter. These are separate point measurements, not a measured prefetch speedup.

With four waiting conversations split into two pairs, fixed pairing needed 1,559 group evaluations per window across layers and pairs. Prior-window-informed pairing needed 1,549 (0.65% fewer). Hindsight pairing needed 1,541 (1.16% fewer). This is little incentive to delay requests for expert overlap. Repeated-document *prefix* affinity has a different cost structure. [Replay measurements](replay.out)

## Drafter changes with adverse or inconsistent results

Standalone generated-output suffix lookup gave 175.47 and 173.78 short tok/s. Reusing just the rejected verifier rows gave 174.46 and 175.69. Doubling the retained successor length and combining it with suffix lookup both cleared the initial short screen, but neither established a benefit over one-successor reuse. Using all verifier rows gave 184.45 and 187.56 on the short screen and 185.64 in confirmation. Its screen reused only a few windows, making the independent prompt timings especially important.

At 200K, the 512-token and 128-token draft-attention windows generated the SQL answer at 156.6 and 153.6 tok/s. Stock on either side gave 169.7 and 165.5. The 128-token window also dropped the extended continuation to 119.9 tok/s. Removing the MLP in drafter layer 2 reduced short throughput to 162.91 and 164.78. Removing it in layer 4 reduced throughput to 132.59 and 130.70. Both cheapening strategies can cost more in target verification than they save in draft work.
