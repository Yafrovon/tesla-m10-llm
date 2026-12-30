# Qwen4 at 128K on a Precision 5820

**Packing the input rows once on the Quadro saved 4.0 to 5.2 seconds per long request.** I measured Qwen4-35B-A3B UD-Q8_K_XL on a Quadro RTX 4000 and two Tesla M10 boards on December 30, 2026. Each board has four Maxwell GPUs. The model ran one stream at a time.

[Workbook with all tests](../strata-ab-results.xlsx) · [Downloadable thermal viewer](thermals.html) · [Matched trials](data/trials.csv) · [Experimental patches](../../archive/development-patches/precision-5820/README.md)

## Input transfers

The FP32 path sends selected activations from the host to each M10 die. Each die then quantizes them. The packed path quantizes once on the Quadro and sends the resulting Q8_1 blocks through host staging. A row of 2,048 activations takes 2,304 bytes instead of 8,192. Model weight precision stays the same.

| Workload | Input | Runs | Prefill tok/s | Decode tok/s | Mean wall time |
|---|---|---:|---:|---:|---:|
| 32,768 SQL | FP32 | 2 | 884.0 | 100.1 | 38.20 s |
| 32,768 SQL | FP32, skip CPU packing | 2 | 893.5 | 97.8 | 37.83 s |
| 32,768 SQL | Packed | 2 | **914.2** | 100.2 | **36.98 s** |
| 131,072 SQL | FP32 | 1 | 853.0 | 93.7 | 155.07 s |
| 131,072 SQL | Packed | 1 | **875.7** | 93.3 | **151.04 s** |
| 131,072 Python | FP32 | 1 | 841.7 | 87.3 | 164.59 s |
| 131,072 Python | Packed | 1 | **870.9** | 87.7 | **159.42 s** |

Rates use total tokens divided by total engine time for that phase. Wall time includes client overhead. Each comparison used the same model, fresh prompts and the same transfer-test binary. Session `135641` ran the three 32K variants in the order listed, then in reverse. Session `144055` ran FP32 first on SQL and packed first on Python. Packed prefill improved by **3.4%, 2.7% and 3.5%** respectively. Each 128K workload has just one pair. The long-prompt decode differences were under 0.5 tok/s.

All matched input-transfer replies had identical SHA-256 digests. SQL passed ten checks. The Python and prose tasks measure speed only. Generated code was never executed. The [byte checks](data/proof.csv) compared the two calculations across 14,080 buffers and 36,652,078,080 bytes with zero mismatches. The first 128K trace recorded 11,616,520 rows including copies to separate dies. That implies **88.63 GiB down to 24.93 GiB** for the helper input payload. This calculation excludes other PCIe traffic. Diagnostic runs incurred extra copies and synchronization and are excluded from the timing table.

## Hardware and model placement

| Component | Configuration |
|---|---|
| Host | Dell Precision 5820, Xeon W-2135, 32 GB RAM, Ubuntu, proprietary NVIDIA 580.196.11 |
| Engine | [Repository at ece715a](https://github.com/Yafrovon/tesla-m10-llm/tree/ece715aef6b892a5ac56f30ee9de313e72eeaf38), Strata f73230dbdb18, CUDA 12.4.1, GCC 13, Python 3.12 |
| Quadro RTX 4000 | Slot 1, 160 local experts in the matched tests, 132,096-token INT8 KV capacity |
| Tesla M10s | Slots 4 and 2, 5,050 and 5,030 experts respectively, each split across four dies |
| Model | Unsloth Qwen4-35B-A3B UD-Q8_K_XL, derived Q8_0 output head, compact projections, DFlash2 with Q4 selector |
| Host memory | Mapped PLE lookup table, token embedding and temporary staging. All 10,240 experts resident on GPUs |
| Matched input tests | 4,096-token chunks, 90% helper target, 1,536-row limit per board per full chunk, copy mode 2, host mode 0, width 8, draft confidence 0.50 |

The cap limits actual helper work even at the 90% target. The 128K prompts contain 131,072 input tokens, leaving 1,024 positions for generation. I could not fit an equivalent RAM-backed expert baseline on the 32 GB host. These measurements compare GPU-resident variants and are separate from the [three-task hardware chart](../../README.md).

The first long runs used smaller local caches and different scheduling. For example, SQL went from 743.8 prefill tok/s in `103244-131072-r1` to 850.8 in `115658-131072-r2` before the packed-transfer experiment. Several settings changed between those two runs. Use the matched table above to isolate the effect of packing.

## VMAD and the other experiments

### CUDA helper arithmetic

Thanks to [ABagOfPotato for the complete patch in #1](https://github.com/Yafrovon/tesla-m10-llm/issues/1#issuecomment-7790618928). The patch uses Strata's signed byte dot products for the Q8 and K-quant helper kernels. The [parity program](../../tests/README.md#maxwell-dot-product-parity) compared 1,048,576 input tuples per function, four functions per GPU, with [zero errors across nine GPUs](data/arithmetic.csv). I checked the linked CUDA objects and confirmed the Maxwell variants contained VMAD instructions. See [compiled kernel counts and digests](data/machine-code.json).

I ran four fresh loads in original, VMAD, VMAD, original order (`132125`, `133013`, `133856`, `134738`). All replies matched for each main workload. Rates are pooled across the two loads of each variant.

| Workload | Original prefill | VMAD prefill | Original decode | VMAD decode |
|---|---:|---:|---:|---:|
| 8K SQL | 827.42 | 822.48 | 110.15 | 110.34 |
| 32K SQL | 892.17 | 884.97 | 101.85 | 102.42 |
| 128K Python | 844.52 | 840.54 | 87.95 | 88.42 |

The 128K Python request averaged 164.09 s on the original and 164.78 s with VMAD. The contributor measured Q4_K on a different system. This Q8 series does not establish a Q4 throughput result. VMAD is in the current CUDA helper sources. The packed-transfer tests used the earlier arithmetic implementation. The combined speed of those two changes is unmeasured.

### Draft verification

Each width used confidence 0.50 and one fresh load. I used the per-request width in [the verification log](data/rounds.csv) because the startup banner can report a larger graph capacity. All widths produced the same reply for each task.

| Output tok/s | Width 8 | Width 6 | Width 4 |
|---|---:|---:|---:|
| 8K SQL | 109.8 | 108.4 | 103.1 |
| 32K SQL | 101.4 | 102.9 | 98.9 |
| Station prose | 60.1 | 62.0 | 63.1 |
| Orchard prose | 65.8 | 66.6 | 68.5 |
| 128K Python | 88.2 | 89.9 | 86.7 |
| All 2,018 output tokens | 74.30 | 75.79 | 75.64 |

Width 4 led on prose. Width 6 led on long Python. The five full requests took 247.73, 248.44 and 247.63 seconds respectively. The differences are too small for me to change the general setting after one run per task.

### Extra expert copies

I ranked experts using the two SQL traces and [simulated placement](data/routing.csv) on the held-out Python trace. The simulation counts rows for prefill and decode and weight reads for readback. It sums the larger of the two board loads for each call. The ideal bound assumes work can be divided evenly.

In [the live test](data/replicas.csv), all variants reserved 3,264 MiB of additional VRAM across eight dies. Only the number of extra copies available for routing changed. With 1,024 enabled, the busier board's summed work fell by 11.21% across logged calls including short controls. SQL decode went from 109.2 to 109.4 tok/s, orchard prose from 65.6 to 66.5 and long Python from 87.8 to 89.2. The full Python request saved 0.41 s. I left replicas experimental.

## Temperature and power

| Scope | M10 peak | Quadro peak | Peak GPU power | Minimum intake |
|---|---:|---:|---:|---:|
| All 131 measured tests | 53 °C | 81 °C | 361.29 W | 2,868 RPM |
| Final 48 tests, including short controls | 52 °C | 81 °C | 314.86 W | 2,873 RPM |

No measured test reported hardware or software thermal slowdown. GPU power is the maximum simultaneous sum of the nine sensors. It excludes power used by the rest of the system. The [interactive viewer](thermals.html) shows each main prompt and its cooling pause. Download it and open it locally. The test table also includes the short controls in each test's peaks.

## Working with the measurements

Run `python3 results/precision-5820/verify.py` from the repository root to check the data and recalculate the headline comparisons without a GPU.

- [131 main tests](data/tests.csv), [settings](data/settings.csv) and [382 requests](data/requests.csv) share a test ID. The first six digits identify the session start in US Eastern time. The request table includes 250 short controls and one prompt-reuse exclusion. All 108 scored main SQL tests passed ten checks. The [startup table](data/startup.csv) includes the exclusions and setup failures.
- [35 matched summaries](data/trials.csv) identify their source test IDs. [Per-GPU measurements](data/gpus.csv), [helper timings](data/traffic.csv) and [isolated probes](data/probes.csv) provide the individual readings. Empty cells indicate unavailable measurements. The three-case column is a harmonic mean where both short controls were collected.
- [Compressed telemetry](data/telemetry.csv.gz) covers 32 engine sessions and the individual probes. Session `093607` stopped on a port conflict before its first sample. There are nine rows per sample. Count the shared fan, RAM and combined power readings once per timestamp.
- [Session configurations](data/sessions.json) replace local paths with `$MODEL`, `$REPO`, `$SESSION` and `$LAB`. Per-request overrides take precedence over initial values. See [build digests](data/tuning-manifest.json) and the [patch sequence](../../archive/development-patches/precision-5820/README.md). These are experimental configurations for this host, separate from the launch presets.
- [Six benchmark inputs](prompts.zip) supplement the [standard prompts](../../tests/prompts/). Long SQL uses the repository scorer. Long Python allows 768 output tokens and prose allows 512, at temperature 0, seed 42 and thinking disabled. The two short controls between prompts are capped at 128 tokens. Check `reused_tokens` before comparing prefill.
