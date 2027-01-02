# Mistral 5 Nano 95B Q4 on two Tesla M10s

I tested [NemoChonk Nano 95B-A7B Preview](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF) at UD-Q4_K_XL with MXFP4 routed experts on a Dell Precision 5820. The Quadro RTX 4000 runs all 40 transformer blocks, the router, shared work, vision and the most frequently used experts. Each of the other experts belongs to one M10 board and is split across its four dies. All 14,336 base experts stayed in VRAM. I recorded zero CPU expert routes in these SQL runs.

[Build and profiles](../../engines/turing/mistral-5-nano/README.md) · [SQL timings](sql.csv) · [Placement and temperatures](runs.csv) · [Vision timings](vision.csv)

## 128K output in a single response

I asked for 10,000 literal SQL inserts to keep the model generating a sequence I could check row by row. I ran the same [prompt](output-prompt.txt) once per mode. Each run generated **131,072 new tokens**, with no additional prompts or cache resets. The model accepted 95,515 of 106,608 draft tokens (89.6%). This repetitive task is particularly favorable to speculative decoding.

| Mode | Prefill (247 tokens) | Decode time | Mean decode (tok/s) | Final 4K tok/s | Quadro peak | Hottest M10 die |
|:---|---:|---:|---:|---:|---:|---:|
| Plain | 487.88 tok/s (0.506 s) | 38m 21s | 56.96 | 55.12 | 77 °C | 53 °C |
| Speculative | 437.67 tok/s (0.564 s) | 24m 38s | **88.66** | **79.90** | 77 °C | 59 °C |

Drafting saved **13m 43s** of decode time. The advantage narrowed as the response grew. Each point below measures only the latest 4,096 tokens.

![Throughput in successive 4K windows for plain and speculative decoding](output-speed.png)

[Cumulative checkpoints and thermals](output.csv) · [4K intervals behind the chart](output-windows.csv)

### What I checked

Every token ID and all 357,645 output bytes matched between runs. I checked the text of each complete statement for the expected ID, slug and next ID, without executing the SQL. Each run produced 5,156 correct rows in order with no gaps or duplicates. Both hit the token limit 43 bytes into row 5,157, before finishing the requested 10,000 rows. Neither run suppressed an end token.

### How I measured sustained output

- **Build.** I used an experimental r18 engine with r20 timing instrumentation for `output20plain` and `output20draft`. The [published r15 and r16 profiles](../../engines/turing/mistral-5-nano/README.md) cover the separate prompt and vision tests below.
- **Input and timing.** The Tekken v15 chat template and prompt used 244 tokens. An opening SQL code fence added three. Prefill predicted the first token, so the mean decode rate is 131,071 divided by elapsed generation seconds. I timed 4,095 tokens in the first 4K interval and 4,096 in each subsequent interval. The checkpoints come from the same two responses. Timings include tracing and exclude loading, prefill and cooldown.
- **Settings.** Both modes used greedy decoding, a 163,840-token context, Q8_0 KV, 1,024-token chunks and the same measured `cal02` expert ranking. Speculative decoding used Q8_0 multi-token prediction (MTP) at adaptive depth up to three with the full 262,144-token vocabulary.
- **Placement.** All 14,336 base experts stayed in VRAM. The draft added 512 more in VRAM and reduced the Quadro’s slots per routed layer from ten to five. The Quadro and all eight M10 dies processed expert work during both prefill and decode, with zero CPU fallback. In each run I compared the split experts with unsplit calculations 24 times. Maximum relative L2 error was below 10⁻⁷.
- **Cooling.** I capped the Quadro at 105 W and each M10 die at 34 W. Sampled combined GPU power peaked at 288.00 W plain and 320.57 W with drafting. This excludes the rest of the system. Neither run triggered a thermal slowdown flag.

## Long-context Python coding

I asked Mistral 5 Nano Q4 to implement a Python report, reconcile streaming batches and write tests. I compared plain decoding with full-vocabulary Q8_0 multi-token prediction at adaptive depth up to three. Both used the experimental r18 build, a 163,840-token context, a 105 W Quadro limit and 34 W per M10 die. The [published profiles](../../engines/turing/mistral-5-nano/README.md#pick-a-profile) still use separate settings for long context and drafting.

Each pair below lists **plain / speculative**. Times include prefill and generation and exclude model loading and cooldowns. Each cell reports one run per mode.

| Input tokens | Output limit | Tokens generated | Total time (s) | External checks |
|---:|---:|---:|---:|:---|
| 65,536 | 4,096 | 2,452 / 4,096 | 152.00 / 172.41 | Plain passed 40/40, draft incomplete |
| 65,536 | 8,192 | 3,705 / 1,947 | 174.26 / 136.57 | Both passed 40/40 |
| 131,072 | 4,096 | 4,096 / 4,096 | 306.91 / 301.68 | Both incomplete |
| 131,072 | 8,192 | 8,192 / 8,192 | 382.92 / 371.01 | Both incomplete |
| 131,079 with starter | 4,096 | 1,812 / 1,841 | 264.08 / 259.23 | Both passed 40/40 |

At 64K, the successful speculative answer was much shorter, which accounts for part of the time saved. At 128K, I added seven input tokens to start the answer with a Python code fence and `def report(rows):`. Both completions then passed the external checks. The plain answer had an incorrect expected order in one of its own tests.

**Where the 400-token estimate comes from.** In the 128K completion, prefill took 231.004 s plain and 232.490 s with drafting. Decode took 33.073 s plain and 26.741 s with drafting. The first token comes from prefill. For equal-length answers at the observed speeds, the extra 1.486 s of prefill pays for itself at `1 + 1.486 / (1/54.76 − 1/68.81) ≈ 400` output tokens. Different prompts and draft acceptance rates move that point.

## 64K and 128K SQL measurements

| SQL input | Prefill (tok/s) | Decode (tok/s) |
|:---|---:|---:|
| 64K (65,536) | **604.30** | **60.96** |
| 128K (131,072) | **568.40** | **58.58** |

I measured prefill and decode separately for each request in run `ecoExact`. The engine reset its sequence between prompts. Both used the same r15 long profile, 163,840-token context limit, Q8_0 KV, 1,024-token chunks, greedy sampling and no draft. Both generated queries passed all ten SQLite checks.

I kept the original [SQL task](../../tests/prompts/long_sql_200k.txt), schema, reconciliation rules and output contract. I removed only archived filler rows. The native Tekken v15 tokenizer counted 65,536 and 131,072 input tokens including the chat template. These are separate inputs from the original three prompts below. Use the [batch preparation helper](../../engines/turing/mistral-5-nano/README.md#prepare-an-input-batch) with `long` and `--contexts` to reproduce them.

[Measured rates, phase times and prompt hashes](context.csv) · [Prefill intervals from the separate 139,977-token comparison](progress.csv)

## Original SQL prompts before and after tuning

The two builds below use the same 163,840-token context limit, 1,024-token chunks, Q8_0 KV, measured cal02 expert ranking and no draft. These are paired engine settings on the same nine GPUs. Each row represents one completed request per build.

| Input tokens | Earlier prefill (tok/s) | Tuned prefill (tok/s) | Tuned decode (tok/s) | Prefill time saved | SQLite |
|---:|---:|---:|---:|---:|---:|
| 5,697 | 565.25 | 628.10 | 63.16 | 1.01 s | 10/10 |
| 44,241 | 559.11 | 613.61 | 61.44 | 7.03 s | 10/10 |
| 139,977 | 521.60 | **564.29** | **58.30** | 20.30 s | 10/10 |

The earlier run was `ecoLong` and the tuned one was `ecoEnd`. The longest [prompt](../../tests/prompts/long_sql_200k.txt) takes 139,977 tokens with the model's chat template. The filename comes from another tokenizer. On this run, prefill dropped from 268.360 to 248.058 seconds. The two longest replies matched their earlier versions exactly.

### Short SQL with the vision projector loaded

Same 5,697-token prompt, 16,384 context limit and mixed placement. The first three profiles reserve 17 hot expert slots per base MoE layer on the Quadro. The draft leaves 13 and adds a 512-expert layer. The time column adds prompt processing and generation. Model load and the other requests in the batch are excluded.

| Profile | Prefill (tok/s) | Decode (tok/s) | Time | SQLite |
|:---|---:|---:|---:|---:|
| Earlier mixed | 584.05 | 62.84 | 11.68 s | 10/10 |
| Higher precision | 451.68 | 62.39 | 14.52 s | 10/10 |
| **Default** | **658.89** | 62.47 | **10.58 s** | 10/10 |
| Depth-three Q8_0 draft | 605.06 | **87.89** | 10.77 s | 10/10 |

The draft accelerated generation, but reading this much input cost more time than it saved on the short answer. For repeat comparisons, use the same prompt, projector, draft and context settings. These are single-stream measurements. The Qwen4 chart in the main README uses a different three-task score. I have no matched CPU-offload or one-M10 baseline for Mistral here.

## Vision

I used the F16 projector on the Quadro with a 512-image-token limit. The first image took 10.23 seconds of prefill in the default run, including the initial projector reads. With the model warm, three new images averaging about 480 image tokens took **0.76 s to encode and 1.50 s for prefill including encoding**. Two repeated images averaged **0.75 s** of total prefill with cached embeddings. The higher-precision profile averaged 3.08 seconds on the same three new images.

The final profiles passed the scene-color and two chart-reading checks. Fine details were less reliable. Repeating one image and prompt changed a description of a back ornament. I also excluded two early development outputs with nonfinite embeddings. The revised projector scales its inputs, checks the output and retries in FP32 on failure. The public data include aggregate timings only.

## How I measured the prompt and vision tests

- I used the three [repository SQL prompts](../../tests/prompts), temperature 0, seed 42, reasoning disabled and a 448-token reply budget. I scored the generated queries with the ten SQLite checks from [strata-bench.py](../../tests/strata-bench.py) at [f668b2d](https://github.com/Yafrovon/tesla-m10-llm/tree/f668b2dbb4948dfa3fefb654d0ec94b3032f724e). The original 59 completed SQL attempts and the two additional context runs passed. They exercise the same problem at different lengths. The CSVs list the paired and final profiles and the two context runs.
- The workstation used 32 GB RAM, the proprietary NVIDIA 580 driver and CUDA 12.4. The two M10s ran at 34 W per die with directed airflow. The Quadro limit was 125 W. During the tuned long run I saw peaks of 83 °C on the Quadro, 68 °C on the hottest M10 die and 411.76 W across all nine GPUs. These are independently sampled maxima. The power measurement excludes the rest of the system.
- A separate sustained vision workload later triggered the Quadro software thermal slowdown flag at 82 °C. Shorter batches with cooldowns completed. The short image timings above do not demonstrate continuous thermal stability.
