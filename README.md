# Tesla M10 for local LLM inference

**[Build and run the four GPU families](engines/ready/README.md)** on Linux. Includes GTX 1080, Quadro P4000, RTX 2070 SUPER, RTX 5070 and Vega 56 presets for one or two M10s.

One Tesla M10 contains four Maxwell GPU dies. These experiments use the four dies to compute slices of mixture-of-experts layers alongside a main GPU and system RAM.

![Q8 generation speed by GPU with and without the M10](results/q8-gpu-comparison.png)

| Platform | Main GPU | Engine | Main GPU + RAM | With one M10 |
|---|---|---|---:|---:|
| B450 · Ryzen 7 5700G | GTX 1080 | Strata | 48.4 | 71.2 |
| WRX80 · Threadripper PRO 3955WX | RTX 2070 SUPER | Strata | 71.8 | 108.6 |
| WRX80 · Threadripper PRO 3955WX | RTX 5070 | Basalt + Strata helper on the M10 arm | 109.6 | 180.5 |

Values are generated tokens per second for Qwen4-35B-A3B with Q8 weights, one stream, one run per bar, harmonic mean across Python, TypeScript and 8K SQL. Each run passed ten SQL checks. Different engines and platforms affect absolute speed. [Run data](results/q8-runs.csv) · [Interactive comparison](results/q8-gpu-comparison.html)

## Workbook and findings

- [Excel benchmark workbook](results/strata-ab-results.xlsx) — the original workbook snapshot. The experiment history CSV includes later runs.
- [WRX80 findings](results/FINDINGS.md) and [B450 findings](results/FINDINGS-b450.md) — hardware setups, comparisons, and conclusions for each machine.
- [Step 16 findings](results/s16/FINDINGS.md) and [Step 17 findings](results/s17/FINDINGS.md) — RTX 5070 and Tesla M10 follow-ups. Step 17 reflects the available snapshot from the paused investigation.

## Start here

- [Strata integration](engines/strata/README.md) for the GTX 1080, RTX 2070 SUPER, and the M10 helper used alongside Basalt.
- [Basalt integration](engines/basalt/README.md) for the RTX 5070 main engine.
- [5070 and M10 driver coexistence](drivers/5070-m10/README.md) for the tested Linux dual-driver setup.
- [Benchmarks](tests/README.md) for the workloads, SQL grader and M10 kernel tests.
- [Agent handoff](AGENTS.md) for porting the changes to another checkout.

The [source bundles and launch presets](engines/ready/README.md) include the measured expert profile and model preparation steps. Published rates come from the original hardware runs. Independent hardware reproduction is pending.

[Experiment history](results/experiment-history.csv) collects 1146 distinct run IDs in the available local snapshots. Empty cells indicate missing measurements. This archive includes other weights, experimental configurations and failures. Use the six-row chart CSV for the matched Q8 comparison.
