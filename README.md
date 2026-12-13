# Tesla M10 for local LLM inference

Could a Tesla M10 speed up mixture-of-experts LLM inference by running experts that don’t fit on the primary GPU? When we started this project in December 2026, about $100 bought an M10 with 32 GB of GDDR5 spread across four GPUs. Running those experts on the CPU from system RAM can slow down token generation, so we tried splitting the work across the M10’s four GPUs. In our single-stream Q8 benchmarks, **one M10 increased token generation speed by 51–73%** over CPU/RAM offloading across NVIDIA cards from Pascal through Blackwell and AMD’s Radeon RX Vega 56. The Vega result suggests other AMD architectures are worth testing, and adding a second M10 delivered further gains, particularly with concurrent requests. This repository includes the modified engines, tuned configurations, benchmarks and findings so you can reproduce the experiments and build on them.

[Build and run](engines/README.md) · [Interactive charts (download HTML)](results/q8-gpu-comparison.html) · [Benchmark workbook](results/strata-ab-results.xlsx)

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

[WRX80 findings](results/FINDINGS.md) · [B450 findings](results/FINDINGS-b450.md) · [5070 driver setup](drivers/5070-m10/README.md) · [Integration guide](AGENTS.md)
