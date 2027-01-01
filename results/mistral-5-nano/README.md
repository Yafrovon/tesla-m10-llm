# Mistral 5 Nano 95B Q4 on two Tesla M10s

I tested [NemoChonk Nano 95B-A7B Preview](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF) at UD-Q4_K_XL with MXFP4 routed experts on a Dell Precision 5820. The Quadro RTX 4000 runs all 40 transformer blocks, the router, shared work, vision and the most frequently used experts. Each of the other experts belongs to one M10 board and is split across its four dies. All 14,336 base experts stayed in VRAM. I recorded zero CPU expert routes in these SQL runs.

[Build and profiles](../../engines/turing/mistral-5-nano/README.md) · [SQL timings](sql.csv) · [Placement and temperatures](runs.csv) · [Vision timings](vision.csv)

## 64K and 128K at a glance

| Input tokens | Cumulative prefill (tok/s) | Estimated decode (tok/s) |
|---:|---:|---:|
| 65,536 | 600.8 | ~60.7 |
| 131,072 | 568.4 | ~58.6 |

These are **checkpoints in a single 139,977-token prompt**. At 65,536 tokens the prefill timer read 109.0836 seconds. At 131,072 it read 230.6113 seconds. I divided the tokens processed by elapsed time at each checkpoint. The final 8,192-token interval at each point ran at 571.3 and 515.2 tok/s respectively.

The engine generated its reply only after reading the full prompt. For the two intermediate decode rates I used a straight line between the measured 44,241-token and 139,977-token results below. Routing, prompt content and output length can move real decode rates. [Two-row CSV](context.csv) · [8,192-token intervals](progress.csv)

## Measured SQL results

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

## How I measured

- I used the three [repository SQL prompts](../../tests/prompts), temperature 0, seed 42, reasoning disabled and a 448-token reply budget. I scored the generated queries with the ten SQLite checks from [strata-bench.py](../../tests/strata-bench.py) at [f668b2d](https://github.com/Yafrovon/tesla-m10-llm/tree/f668b2dbb4948dfa3fefb654d0ec94b3032f724e). All 59 completed SQL attempts across development passed. These are repetitions of one problem at three lengths. The CSV lists the paired and final profiles.
- The workstation used 32 GB RAM, the proprietary NVIDIA 580 driver and CUDA 12.4. The two M10s ran at 34 W per die with directed airflow. The Quadro limit was 125 W. During the tuned long run I saw peaks of 83 °C on the Quadro, 68 °C on the hottest M10 die and 411.76 W across all nine GPUs. These are independently sampled maxima. The power measurement excludes the rest of the system.
- A separate sustained vision workload later triggered the Quadro software thermal slowdown flag at 82 °C. Shorter batches with cooldowns completed. The short image timings above do not demonstrate continuous thermal stability.
