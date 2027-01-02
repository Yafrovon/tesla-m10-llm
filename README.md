# Tesla M10 for local LLM inference

I started this project to see whether a Tesla M10 could speed up mixture-of-experts LLM inference by running experts that don’t fit on the primary GPU. At about $100 (December 2026), the M10 offers 32 GB of GDDR5 across four GPUs. Running those experts on the CPU from system RAM can slow down token generation, so I split the work across the M10’s four GPUs. In my single-stream Q8 benchmarks, **one M10 increased token generation speed by 51–73%** over CPU/RAM offloading across NVIDIA cards from Pascal through Blackwell and AMD’s Radeon RX Vega 56, the only AMD card I’ve tested so far. A second M10 delivered further gains, particularly with concurrent requests. I’ve included the modified engines, tuned configurations, benchmarks and findings so you can reproduce the experiments and build on them.

[Qwen4 benchmarks](results/q8-current.csv) · [Qwen4 builds](engines/README.md) · [Interactive Q8 charts (download HTML)](results/q8-gpu-comparison.html) · [Q8 benchmark workbook](results/strata-ab-results.xlsx) · [Mistral 5 Nano Q4](#mistral-5-nano-95b-q4-with-vision)

## Qwen4-35B-A3B Q8 · Single-stream generation

Best supported configurations, measured in **tokens per second**. The baseline uses the main GPU with CPU/RAM offload. Each M10 column counts physical cards.

| Main GPU | CPU/RAM baseline | +1 M10 | +2 M10s |
|:---|---:|---:|---:|
| [RTX 5070](engines/blackwell/README.md) | 109.6 | 188.4 | **201.6** |
| [RTX 2070 SUPER](engines/turing/README.md) | 71.8 | 108.6 | **122.8** |
| [GTX 1080](engines/pascal/README.md) | 50.2 | 86.7 | **107.9** |
| [Quadro P4000](engines/pascal/README.md) | — | 75.4 | **85.2** |
| [RX Vega 56](engines/vega/README.md) | 44.3 | 71.4 | **77.2** |

![Q8 single-stream generation by main GPU and M10 count](results/q8-gpu-comparison.png)

The GTX 1080 used B450 for the first two columns and WRX80 for two M10s. All other runs used WRX80. We have no P4000 baseline. Its two-M10 result used VRAM for experts. The RAM-backed preset reached 85.0.

<details>
<summary>Concurrent throughput and measurement notes</summary>

![Aggregate generation speed with one or two M10s and the number of active requests](results/q8-concurrent.png)

Single-stream scores use the harmonic mean across Python, TypeScript and an 8K SQL prompt. Each included screen passed all ten SQL checks. We use the reported averages for repeated configurations. The RTX 5070 runs Basalt. The other cards run Strata.

Concurrent scores count all generated tokens over elapsed time, including prompt processing. Request counts vary by configuration. These comparisons include tuning and platform differences.

[Chart data and sources](results/q8-current.csv) · [Original six runs](results/q8-runs.csv) · [Preset measurements](engines/reference.csv) · [Benchmark instructions](tests/README.md)

</details>

## Quadro RTX 4000 and two M10s at 128K

On a Dell Precision 5820 with 32 GB of system RAM, I kept all 10,240 experts in VRAM and the Qwen4-35B-A3B UD-Q8_K_XL lookup table in RAM. I packed the input rows once on the Quadro before sending them to the eight M10 GPUs. At 131,072 input tokens, this cut about **4 seconds from SQL prefill** and **5 seconds from Python prefill**. The paired replies matched byte for byte.

| Prompt | FP32 prefill (tok/s) | Packed prefill (tok/s) | Packed decode (tok/s) |
|:---|---:|---:|---:|
| 32K SQL | 884.0 | **914.2** | 100.2 |
| 128K SQL | 853.0 | **875.7** | 93.3 |
| 128K Python | 841.7 | **870.9** | 87.7 |

These are single-request measurements with two runs per method at 32K and one at 128K. The earlier chart combines three decode tasks. The packed transfer path is an archived experiment. The [CUDA dot-product change from #1](https://github.com/Yafrovon/tesla-m10-llm/issues/1) is included in the builds and was tested separately.

[5820 results and test settings](results/precision-5820/README.md) · [Interactive temperature charts (download HTML)](results/precision-5820/thermals.html) · [Matched measurements](results/precision-5820/data/trials.csv)

## Mistral 5 Nano 95B Q4 with vision

I ran **Mistral 5 Nano (NemoChonk 95B-A7B Preview, UD-Q4_K_XL)** on a Quadro RTX 4000 and two Tesla M10s. The Quadro handles all 40 transformer blocks, routing, vision and the busiest experts. Each M10 splits its assigned experts across its four GPUs. All 14,336 base experts fit in VRAM.

### Generating 128K tokens

I asked for a long sequence of SQL inserts with a 247-token prompt. On an experimental build, the model generated **131,072 tokens in one continuous response** per mode. Speculative decoding raised average throughput from **56.96 to 88.66 tok/s** (+55.6%). It cut generation time from **38m 21s to 24m 38s**, saving **13m 43s**. Both outputs matched byte for byte.

| Tokens generated | Prefill (tok/s)<br>Plain / Speculative | Plain decode (tok/s) | Speculative decode (tok/s) | Decode gain |
|---:|---:|---:|---:|---:|
| 16,384 | 487.88 / 437.67 | 59.19 | 102.04 | +72.4% |
| 32,768 | 487.88 / 437.67 | 58.62 | 99.32 | +69.4% |
| 65,536 | 487.88 / 437.67 | 58.00 | 95.84 | +65.3% |
| **131,072** | **487.88 / 437.67** | **56.96** | **88.66** | **+55.6%** |

Each run processed the 247-token prompt once, so the same prefill rates apply to all four checkpoints. Decode rates are cumulative averages. Over the **last 4,096 tokens**, the draft still delivered **79.90 tok/s** against **55.12** without it.

![Decode speed in successive 4K windows. Speculative decoding stayed faster throughout the 128K SQL output.](results/mistral-5-nano/output-speed.png)

Both runs reached the token limit after 5,156 complete, correctly ordered rows. The repetitive SQL format favors drafting, so I’d expect the speedup to vary on other coding tasks.

### When to use speculative decoding with Mistral 5 Nano

**I’d enable drafting for long code generation, refactors and large SQL scripts.** I’d keep it off for short queries, image classification and brief answers about long documents. Prefill costs a little more with drafting, so the expected **answer length** matters even when the prompt is huge.

These are the two Python comparisons where both modes passed all 40 external checks on the experimental r18 build.

| Python input | Prefill (tok/s)<br>Plain / Speculative | Decode (tok/s)<br>Plain / Speculative | Decode gain |
|:---|---:|---:|---:|
| 64K | 601.56 / 598.67 | 56.71 / **71.82** | **+26.6%** |
| 128K with a function signature supplied | 567.43 / 563.81 | 54.76 / **68.81** | **+25.7%** |

On the 128K completion, drafting added **1.49 s** to prefill and saved **6.33 s** on generation. Total time fell from **264.08 s to 259.23 s**. At those rates, I’d expect to break even at roughly **400 generated tokens** for equal-length answers. That estimate depends on how often the model accepts draft tokens.

Without the supplied function signature, both 128K runs hit the 8,192-token output cap before finishing. [See the coding results, output limits and break-even calculation](results/mistral-5-nano/README.md#long-context-python-coding).

### Reading 64K and 128K prompts

| SQL input | Prefill (tok/s) | Decode (tok/s) |
|:---|---:|---:|
| 64K (65,536) | **604.30** | **60.96** |
| 128K (131,072) | **568.40** | **58.58** |

For these tests I used the published long-context profile with drafting off. Each prompt produced a 120-token answer that passed all ten SQLite checks.

On the shorter 5,697-token SQL prompt, the default build reached **658.89 tok/s prefill and 62.47 tok/s decode**. Drafting raised decode to **87.89 tok/s**, but the extra prefill time made the short answer slightly slower overall (10.77 s vs. 10.58 s). With vision enabled and the model warm, new images averaged **1.50 seconds** for encoding and prefill combined.

[Mistral builds and settings](engines/turing/mistral-5-nano/README.md) · [Test methods, SQL and vision results](results/mistral-5-nano/README.md) · [Output checkpoints](results/mistral-5-nano/output.csv) · [Input benchmarks](results/mistral-5-nano/context.csv)

[WRX80 findings](results/FINDINGS.md) · [B450 findings](results/FINDINGS-b450.md) · [5070 driver setup](drivers/5070-m10/README.md) · [Integration guide](AGENTS.md)
