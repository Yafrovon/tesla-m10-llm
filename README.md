# Tesla M10 for local LLM inference

I started this project to see whether a Tesla M10 could speed up mixture-of-experts LLM inference by running experts that don’t fit on the primary GPU. At about $100 (December 2026), the M10 offers 32 GB of GDDR5 across four GPUs. Running those experts on the CPU from system RAM can slow down token generation, so I split the work across the M10’s four GPUs. In my single-stream Q8 benchmarks, **one M10 increased token generation speed by 51–73%** over CPU/RAM offloading across NVIDIA cards from Pascal through Blackwell and AMD’s Radeon RX Vega 56, the only AMD card I’ve tested so far. A second M10 delivered further gains, particularly with concurrent requests. I’ve included the modified engines, tuned configurations, benchmarks and findings so you can reproduce the experiments and build on them.

[Mistral 5 Nano Q4](#mistral-5-nano-95b-q4-with-vision) · [Qwen4 builds](engines/README.md) · [Interactive Q8 charts (download HTML)](results/q8-gpu-comparison.html) · [Q8 benchmark workbook](results/strata-ab-results.xlsx)

## Mistral 5 Nano 95B Q4 with vision

I ran **Mistral 5 Nano (NemoChonk 95B-A7B Preview, UD-Q4_K_XL)** on a Quadro RTX 4000 and two Tesla M10s. The Quadro handles all 40 transformer blocks and vision. Each M10 splits its assigned experts across its four GPUs. All 14,336 routed experts fit in VRAM.

| SQL input | Prefill (tok/s) | Estimated decode (tok/s) |
|:---|---:|---:|
| 64K | **601** | ~61 |
| 128K | **568** | ~59 |

I measured cumulative prefill at 65,536 and 131,072 tokens during one long SQL prompt. I estimated decode between the two nearest completed runs. At **139,977 tokens** I measured **564.29 prefill and 58.30 decode**. The answer passed all ten SQLite checks.

On the shorter 5,697-token SQL prompt, the default build reached **658.89 prefill and 62.47 decode**. The optional draft reached **87.89 decode** but took slightly longer overall on that prompt. With vision enabled, new warm images averaged **1.50 seconds** for encoding and prefill combined.

[Mistral builds and settings](engines/turing/mistral-5-nano/README.md) · [Measured results and estimation method](results/mistral-5-nano/README.md) · [64K and 128K CSV](results/mistral-5-nano/context.csv)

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

[WRX80 findings](results/FINDINGS.md) · [B450 findings](results/FINDINGS-b450.md) · [5070 driver setup](drivers/5070-m10/README.md) · [Integration guide](AGENTS.md)
