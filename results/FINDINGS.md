# Findings

## SUMMARY (as of 2026-12-10 06:10 EST) - read this first

Same weights throughout: ggml-org Qwen4-35B-A3B **Q8_0**, n-gram (PLE) table and all experts in RAM, nothing read from
SSD while serving. Machine: WRX80, Threadripper PRO 3955WX, 188 GB RAM, RTX 2070 SUPER + one Tesla M10 (4 x GM107).
Every figure below passed the 10 executable SQL checks, the cached follow-up and the two-turn tool test.

| Measure | Stock Strata, 2070 only | Best 2070-only settings | **Final: 2070 + 4 x M10** |
|---|---:|---:|---:|
| Short decode (mean of 3 prompts) | 50.3 tok/s | 65.0 | **104.5-108.3** (see `s3-22`) |
| 8K prompt read | 805 tok/s | 807 | **1230** |
| 63K prompt cold read | 863 tok/s (73.5 s) | - | **1245 tok/s (51.0 s)** |
| Decode after the 63K prompt | 54.4 | - | **105.2** |
| 200K prompt cold read (204,800 ctx) | 756 tok/s (265 s) | 760 | **1067 tok/s (187.7 s)** |
| Decode after the 200K prompt | 54.7 | 56.2 | **102.4** |
| 384-token continuation at 200K | 51.7 | 54.8 | **92.6** |
| Two-turn tool test | 15.7-16.2 s | 16.1 s | **9.5-10.7 s** |

Laptop reference (RTX A2000, Q4_K_XL): 33.6-34.8 tok/s decode, 772 tok/s at 63K, 651 tok/s at 200K.

**Later work (2026-12-10 afternoon), see Step 5, 5b and 6 at the end of this file:** Q6 and Q4 weights on both recipes (short decode 2070 alone / with M10s: Q8 71 / 109, Q6 85-88 / 109, Q4 107 / 125 tok/s; prompt reading does not need the M10s), concurrency (totals flat in the number of requests; slot drafts off helps; patch 0018 overlaps two slot groups on the one 2070: 116 / 125 tok/s for 4 at once on Q8 / Q4), Basalt review, float weights on the M10s (slower), die headroom.

**Final configuration** (batch `s3-20-final2-confirm`; queue file `queues/s3-20-final2-confirm.json` is the exact recipe):

- Engine: `~/ai-tools/strata/build/b50/strata` = pinned Strata f73230dbdb18 + `patches/0001`-`0013`, built with CUDA 12.4.1 for sm_50 + sm_75
  (`-DSTRATA_EXPERIMENTAL_SM60=ON -DSTRATA_GEOMETRY=q4_lite`); libs `~/ai-tools/strata/cuda12/lib64`.
- GPUs: `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4` (2070 first).
- Drafter: DFlash2 for Qwen4 (RadixArk checkpoint, 4-bit pack) through the server keys `"drafting": "dflash2"`,
  `"dflash2": {"pack", "family": "qwen4", "tap": "block-input"}`, no `qwen4_mtp*` keys; `user_args: --draft-conf 0.35 --spec 8`;
  `STRATA_DF2_HEAD=native`.
- 2070: `--adapt-async 1 --vram-reserve-mib 256 --pcie-frac 0.0 --expert-profile profile-measured.bin` (ranking from routing traces).
- M10s: `--expert-cache-device1..4 auto`, `STRATA_REMOTE_Q8P=1` (our planar Q8 kernel), `STRATA_REMOTE_Q8S=4` (every die holds a
  quarter of every expert). Stock clocks and power.
- Prefill: `STRATA_PREFILL_CPU_SHARE_NT=512`, `STRATA_PREFILL_CPU_SHARE=0.6`, `STRATA_BF16_TC=1`.

**What moved the numbers** (decode tok/s, screen tier; details in the sections below):

| Step | Decode | 8K prefill |
|---|---:|---:|
| Stock (MTP depth 3) | 50.3 | 805 |
| DFlash2 drafter ported to Qwen4 (patch 0001) + `--adapt-async 1` + reserve 256 | 63.6 | 805 |
| + four M10s, Strata's generic helper kernel, measured ranking | 58.1 | 804 |
| + our GM107 kernel v1 (patch 0006) | 79.6 | 805 |
| + kernel v2 (patches 0007, 0008) | 89.1 | 806 |
| + `--pcie-frac 0` | 95.3 | 807 |
| + drafter confidence 0.35, window 8 | 101.2 | 808 |
| + sliced experts (patches 0010, 0011) | 108.3 | 808 |
| + prefill CPU share (width 512, share 0.6) | 109 | 1041 |
| + `STRATA_BF16_TC=1` | 108 | 1233 |

**Tried and rejected** (do not repeat without a new idea): M10 clocks by keep-busy (core clock is not the limit; memory clock already at maximum), huge pages, SMT pool workers, parallel staging of the helpers, `--remote-expert-opt` (wrong answers with four helpers),
partial M10 fills, CPU-overflow cap (patch 0009, off), M10 application clocks (driver refuses), CPU governor,
M10 share of prefill on one card (patch 0012, off), uniform ranking with helpers (-25%), lossy tail skip (no gain),
PCIe streaming of misses, MTP at any depth versus DFlash2, larger KV formats.

**'RAM cannot hold the weights' scenario** (weights for prompt reading come from the M10s, the M10s compute the shared experts; patch 0015): 8K prefill 654 tok/s (stock mechanism 373; weights in RAM 1225), decode unchanged. Recipe in its section below.

**Not done / open**: HomeAI still launches the stock release engine (the final configuration runs only in the A/B
runner); eight helper GPUs (patch 0013) is untested for lack of a second M10 card; decode straight after a cold 200K
read varied between runs (86-102 tok/s); `--kv-resident` gave inconsistent results; one known -0.6% from patch 0013.

Newest first inside each phase. Numbers are from `ledger.jsonl`; run ids point at the exact record.

## Hardware state that invalidates or explains results

- **2026-12-07, Quadro RTX 4000:** every number taken on that card was under `HW Power Brake Slowdown`
  (47 W of 125 W, 1005 of 2100 MHz): about 12.5 tok/s decode, 204 tok/s prefill. Those are not baselines.
- **2026-12-09:** the Quadro was replaced by an **RTX 2070 SUPER** (8 GB, sm_75, no throttle flags, PCIe Gen 3
  x16 under load, up to 172 W / 1995 MHz in the first control) plus one **Tesla M10** (4 x GM107, 8 GB each,
  compute capability 5.0, 53 W limit each, Gen 3 x8... link speed to be confirmed under load).
- CPU side: Threadripper PRO 3955WX (16 cores, AVX2 only), 188 GB RAM. Governor `powersave` under
  `amd-pstate-epp` (not changeable without root). NVMe drives still not detected; model files on a SATA SSD,
  which only affects load time because experts and the PLE table are held in RAM.
- ComfyUI (system service on the 2070) was stopped by the owner at 18:05 on 2026-12-09, during the first
  control run. That run sized its expert cache with ComfyUI's ~100 MiB present (685 slots).

## Step 2: RTX 2070 SUPER only, misses on RAM / CPU

Control configuration (`base.json`): release engine 0.1.75.1, context 65,536, `--expert-cache auto`,
`--prefill 4096` (the engine lowers it to 2048 so buffers fit), `--vram-reserve-mib 512`, `--kv int8`,
`--kv-resident 16384`, `--ple-io ram`, Q8 MTP drafter at depth 3 (`--spec 3 --spec-min-p 0.5`),
`CUDA_VISIBLE_DEVICES=0` (the 2070 by PCI bus order).

### Baseline (run `20261209-180133-control`, full tier)

| Measure | RTX 2070 SUPER, Q8 | Laptop RTX A2000, Q4_K_XL (reference) |
|---|---:|---:|
| Short decode (Python / TypeScript) | 47.5 / 48.9 tok/s | 27-37 |
| 8K SQL: prompt read / decode | 805 / 52.8 tok/s, 10/10 checks | 783 / 35-39 |
| 63K SQL: cold prompt read | 863 tok/s (73.5 s), 10/10 checks | 772 tok/s (82 s) |
| 63K SQL: decode | 54.4 tok/s | 33.6-34.8 |
| Cached follow-up | exact `0`, 0.84 s | exact, 1.1-1.25 s |
| 384-token continuation at 63K | 52.7 tok/s | 34.3 |
| Two-turn tool test | correct, 14.9 s | correct, 15.8-20.0 s |

Engine evidence: 685 GPU expert slots of 10,240 (2.1 GiB); decode cache hit rate 44-57%; about 4% of routed
experts streamed over PCIe, the rest of the misses computed by 15 CPU workers at 76 us per missed expert;
draft acceptance 556 of 653 (85%).

### Single-factor batch `s2-01-single-factor` (23 experiments, screen tier)

Finished 2026-12-09 19:16. Batch id `20261209-1808-s2-01-single-factor`: 23 experiments + 7 controls, all `ok`,
all 10/10 SQL checks. Base: 65,536 context, MTP depth 3, release engine 0.1.75.1, 717 cache slots.

**Noise floor (7 controls):** decode 48.95-49.96 tok/s (mean 49.5), 8K prefill 802-804 tok/s. Treat anything
inside +/-1.5% decode as no effect.

| Experiment | Change | Decode | 8K prefill | Conclusion |
|---|---|---:|---:|---|
| adapt-async-1 | `--adapt-async 1` | 53.18 (+7.4%) | 804 | **Win.** Carry forward. |
| adapt-overlap | env `STRATA_ADAPT_OVERLAP=1` | 52.73 (+6.5%) | 803 | **Win.** Same code path as above; test whether they add. |
| reserve-256 | `--vram-reserve-mib 256` | 50.90 (+2.8%) | 809 | Small win; must survive 63K/200K without OOM. |
| mtp-k2 | `qwen4_mtp_spec` 3 -> 2 | 50.65 (+2.3%) | 803 | Small win; acceptance 174/180 vs 209/249 at depth 3. |
| pcie-0 / pool-12 | `--pcie-frac 0` / `--pool-workers 12` | 50.24 | 802-803 | Within noise. |
| cache-per-layer, prefill-2048, kvres-8192, kvres-32768, adapt-async-0 | | 49.3-50.0 | 801-804 | No effect. |
| ctx-204800 | `--max-context 204800` | 49.48 | 796 | Big context costs 65 slots (652 vs 717) and ~1% prefill at short prompts; decode equal. |
| pool-8 | `--pool-workers 8` | 48.36 (-2.3%) | 802 | Slightly worse. |
| mtp-k4 | depth 4 | 48.44 (-2.1%) | 803 | Worse (219/280 accepted). |
| pcie-30 / pcie-60 / pcie-100 | `--pcie-frac` 0.3 / 0.6 / 1.0 | 46.2 / 30.0 / 19.9 | 791-804 | Streaming Q8 experts (3.34 MB each) over PCIe loses to the CPU pool; monotonic. |
| mtp-off | no drafter | 44.06 (-11%) | 821 (+2%) | Keep MTP. |
| kv-fp16 / kv-q4_0 | `--kv` | 49.8 | 747 / 677 | Decode equal, prefill -7% / -16%. Keep int8. |
| prefill-1024 | `--prefill 1024` | 49.55 | 566 (-30%) | Keep 4096 (engine uses 2048 on this card). |
| prefill-cpushare-off | CPU share of prompt experts off | 49.79 | 256 (-68%) | The CPU share is essential for prefill here. |
| no-prefill-borrow | `--no-prefill-borrow` | 39.17 (-21%) | 378 (-53%) | Keep the borrow. |

Next: `s2-02-xl-200k` (tier `xl`, base `base-200k.json` = 204,800 context, ~200K-token prompt) and
`s2-03-combos-full` (stacked winners on the full tier).

### DFlash2 drafter on Qwen4: not run, blocked in the engine (checked 2026-12-09)

- A Qwen4 DFlash2 checkpoint exists (RadixArk/Qwen4-35B-A3B-Dflash2, 395M parameters) and Strata's
  `tools/dflash2_pack.py` packs it; the server accepts `"drafting": "dflash2"` + `"dflash2": {"pack", "family": "qwen4", "tap": "block-input"}`.
- The engine at the pinned commit refuses the pack: `engine/src/core/dflash2.cpp:232` requires
  `NH_ == 32, NKV_ == 8, HD_ == 128, rank_ == 256, N_ == 2560` (Qwen3.8-Flash-Next geometry). The Qwen4 pack is
  16 heads / 2 K/V heads / hidden 2048. Upstream `docs/QWEN4_35B.md` section 13 says this needs a second kernel
  instantiation (a port, not a flag). Every upstream Qwen4 bench result says "DFlash2 is for Qwen3.8-Flash-Next only".
- So MTP is the only drafter available for Qwen4 in Strata today. Testing DFlash2 means porting that kernel in our
  own source build (same build as the M10 one) and downloading the checkpoint. Not started.


## Source changes to Strata (pinned commit f73230dbdb18), all in `patches/`

Build tree on the box: `~/ai-tools/strata/build/Strata-f73230dbdb18` (a copy of `src/`; the release engine is untouched).
Toolkit: CUDA 12.4.1 in `~/ai-tools/strata/cuda12` (installed from NVIDIA's runfile without root). Build script: `~/ai-tools/strata/build/build-all.sh`.

| Patch | Files | What and why |
|---|---|---|
| `0001-dflash2-qwen4-geometry.patch` | `kernels/dflash2.hpp`, `kernels/cuda/dflash2.cu`, `core/dflash2.cpp` | The DFlash2 drafter accepted only hidden 2560 / 32 query heads / 8 K/V heads (Flash-Next). Qwen4's RadixArk drafter is 2048 / 16 / 2. The attention kernel now runs "virtual" K/V heads of 4 query heads that read real head `v >> kshift`; fixed sizes 2560 / 80 / 640 / 320 became `N_`, `N_/32`, `4*N_/group_`, half of that. Flash-Next behaviour is unchanged (same grid, shift 0). Not yet checked against the Python reference (`terminal/tools/dflash2/dflash2_ref.py`). |
| `0002-four-helper-gpus.patch` | `program/generate.cpp`, `core/expert_source.hpp` | Helper expert caches were limited to CUDA1..3. Arrays and loops widened to four and `--expert-cache-device4` added, so one 2070 SUPER + all four M10 GPUs can be used (user requirement 2026-12-09: use all four, not a progressive rollout). |
| `0003-sm50-build-floor.patch` | `cmake/backends/cuda.cmake` | CMake refused architectures below sm_52; lowered to sm_50 (GM107). |
| `0004-sm50-runtime-floor.patch` | `core/device.cu` | The `STRATA_EXPERIMENTAL_SM60` build refused cards below compute capability 6.0 at start; lowered to 5.0. |

Two builds: `build/b75` (sm_75 only, SM60 off: DFlash2 and parity tests on the 2070) and `build/b50` (sm_50 + sm_75, SM60 on: 2070 + M10s).

Known confound for step 3: when the visible cards do not all share one compute capability, the engine skips its
per-card default tuning (`apply_nv_defaults`, `apply_spec_adapt_default` in `generate.cpp` ~line 4640) and several
defaults follow the LOWEST card. So "M10s visible" changes the 2070's own defaults. Step-3 batches therefore carry a
control with the M10s visible but holding no experts.

## Step 2, batch `20261209-1917-s2-02-xl-200k`: 204,800 context, ~200K-token prompt (tier `xl`)

Base `base-200k.json` (= control with `--max-context 204800`), release engine, 2070 SUPER only. Prompt
`long_sql_200k.txt` = 200,219 tokens. All runs: 10/10 SQL checks at 8K and at 200K, follow-up answer `0`, tool test correct.

| Run | Slots | 200K cold read | Decode after 200K | 384-token continuation | Follow-up | Tool test | Short decode (hmean) | 8K prefill |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| control | 652 | 756.2 tok/s (264.8 s) | 54.0 | 51.2 | 0.88 s | 15.9 s | 49.50 | 797 |
| async1 (`--adapt-async 1`) | 652 | 754.5 (265.4 s) | 57.4 | 51.9 | 0.85 s | 16.4 s | 53.00 | 796 |
| async1 + overlap + reserve 256 + MTP depth 2 | 732 | 759.5 (263.6 s) | 56.2 | 54.8 | 0.84 s | 16.1 s | 53.83 | 800 |
| control | 652 | 754.9 (265.2 s) | 54.8 | 52.5 | 0.85 s | 15.9 s | 50.06 | 795 |

Laptop reference (A2000, Q4_K_XL, 200K): 651 tok/s read (307.5 s), 26.2 tok/s decode, 30.2 tok/s continuation.

Conclusions:
- The 200K read is ~756 tok/s and no setting tried moves it (prefill is CPU-share + GPU bound, not cache bound).
- `--adapt-async 1` keeps its +7% short-decode gain at 204,800 context; at 200K depth decode is +5%.
- `--vram-reserve-mib 256` survived a 200K prompt without running out of memory (732 slots).
- The stacked run is the best all-round so far; whether overlap/K2/reserve each add on top of async1 is what `s2-03-combos-full` answers.

## Step 2, batch `20261209-1958-s2-04-own-build-dflash2`: build parity (screen tier, 2070 only)

| Run | Decode | 8K prefill | Note |
|---|---:|---:|---|
| control (release engine, CUDA 13) x3 | 50.21 / 50.24 / 50.37 | 801-803 | |
| b75-mtp (our build, sm_75, CUDA 12.4.1, SM60 off) | 50.17 | 791.5 | decode equal, prefill -1.2% |
| b50-mtp (our build, sm_50+sm_75, SM60 on) | 50.05 | 792.1 | decode equal, prefill -1.2% |
| b75-df2-q4-spec8, b75-df2-q8-spec8 | 46.61 / 46.66 | 791-792 | **MISLABELLED: DFlash2 was not loaded.** |

- Our builds are valid stand-ins for the release engine: decode identical, prefill 1.2% lower (CUDA 12.4 vs 13 compiler).
  Compare patched-engine experiments against `b75-mtp` / `b50-mtp`, not only against the release control.
- The two "df2" runs measured **MTP with `--spec 8`** (-7% decode vs depth 3; acceptance 74-76 of 95-110). The server
  (`serve/server.py` -> `strata_control/drafting.py apply`) strips hand-written `--draft*` flags from `args` unless the
  config says `"drafting": "dflash2"`. The correct keys are `"drafting": "dflash2"` and
  `"dflash2": {"pack": ..., "family": "qwen4", "tap": "block-input"}` (batch `s2-05-dflash2-server-keys`).

## Step 3 baseline, batch `20261209-2013-s3-01-m10-baseline`: 2070 SUPER + four Tesla M10 GPUs, stock clocks (screen tier)

Engine `build/b50` (patches 0001-0004), `CUDA_VISIBLE_DEVICES=0,1,2,3,4` (PCI order: 2070 first), MTP depth 3, 65,536 context.
Helper caches = `--expert-cache-deviceN auto`: each M10 GPU took 2,315 Q8 experts (7.21 GiB), so with the 2070's ~650
slots the VRAM hit rate rose from ~50% to 94%. M10s ran at 1137-1150 MHz, 22-33 W of their 53 W cap, no throttle flags.

| Run | Decode (py / ts / 8K) | hmean | vs control | 8K prefill | SQL |
|---|---|---:|---:|---:|---|
| control (release, 2070 only) x4 | 48.1 / 49.1 / 54.0 | 50.1-50.4 | 1.00 | 802-804 | 10/10 |
| m10-visible-unused | 47.8 / 48.7 / 54.0 | 50.02 | 1.00 | 790 | 10/10 |
| m10x1-auto (1 GPU, 2,315 experts) | 46.2 / 47.6 / 51.1 | 48.21 | 0.96 | 790 | 10/10 |
| m10x2-auto | 42.1 / 42.4 / 46.9 | 43.69 | 0.87 | 787 | 10/10 |
| **m10x4-auto (BASELINE, all four)** | 27.2 / 29.7 / 32.3 | 29.59 | 0.59 | 785 | 10/10 |
| m10x4-layer (placement by layer) | 27.1 / 29.6 / 32.2 | 29.49 | 0.59 | 786 | 10/10 |
| m10x4-auto-async1 | 28.2 / 30.9 / 33.3 | 30.66 | 0.61 | 785 | 10/10 |
| m10x4-ropt (`--remote-expert-opt`) | 16.6 / 17.5 / 15.9 | 16.64 | 0.33 | 784 | **0/10** |
| m10x4-ropt-layer | 16.6 / 17.5 / 15.9 | 16.64 | 0.33 | 784 | **0/10** |

Conclusions:
- **The four-helper patch and the sm_50 build work**: all four GM107s load, compute and return correct rows (10/10).
- **Filling the M10s is slower than the CPU pool** (baseline 29.6 vs 50.2 tok/s), and it gets worse with each card added.
  Engine log: each helper launch (one layer, ~16 expert entries of a verify window) keeps the host waiting ~2.1 ms
  (1,395 ms over 640 launches). 16 Q8 experts are ~53 MB of weights; GM107's DDR3 VRAM reads ~28 GB/s, so ~1.9 ms is
  the memory-bandwidth floor. The 3955WX with 8-channel DDR4 reads the same bytes in ~0.3 ms. The M10s are
  bandwidth-bound, not clock-bound: more clock would not fix this.
- Merely making the M10s visible costs no decode and ~1.7% prefill (mixed-capability defaults, see the confound note above).
- `--remote-expert-opt` gives wrong answers on this setup (0/10 SQL) and is slower. Do not use; possibly a bug with four
  helpers or with sm_50 (upstream validated two cards only).
- Placement (stripe vs layer) makes no difference; `--adapt-async 1` adds ~3.6% here too.
- **Next**: every layer waits for all helpers, so the M10s should hold only as many experts as they can return in the
  time the CPU needs for the rest. Sweep explicit `--expert-cache-deviceN <count>` (100-800 per GPU) instead of `auto`.

## Step 2, batch `20261209-2042-s2-05-dflash2-server-keys`: first real DFlash2 runs on Qwen4 (screen tier, 2070 only)

Engine `build/b75` with patch 0001. Config keys `"drafting": "dflash2"`, `"dflash2": {"pack", "family": "qwen4", "tap": "block-input"}`,
env `STRATA_DF2_HEAD=native`. The server added `--draft-conf 0.8` on its own (few cache slots).

| Run | Window | Slots | Decode hmean | vs control | 8K prefill | SQL | Draft acceptance |
|---|---|---:|---:|---:|---:|---|---|
| control (MTP depth 3, release) x2 | 4 | 717 | 50.13 / 50.41 | 1.00 | 803 | 10/10 | 209/249 |
| df2-q4 (4-bit pack, `--spec 3` inherited) | up to 5 | 878 | 55.96 | 1.11 | 801 | 10/10 | 77/78, 68/75 |
| **df2-q4-nomtpkey (4-bit pack, `--spec 6`)** | up to 8 | 878 | **59.05** | **1.17** | 799 | 10/10 | high |
| df2-q8 (8-bit pack, `--spec 3` inherited) | up to 5 | 783 | 54.01 | 1.07 | 793 | 10/10 | 72/77, 71/72 |

Conclusions:
- **The Qwen4 DFlash2 port (patch 0001) is correct in practice**: 90-99% of drafts accepted, all SQL checks pass.
- **DFlash2 beats MTP by 17% on decode** with the 4-bit pack and the wider window: the best single change so far.
  It also frees VRAM (drafter 243 MiB vs MTP 928 MiB): 878 expert slots instead of 717.
- Leave the `qwen4_mtp*` keys out of a DFlash2 config: with them the server keeps `--spec 3`, capping the window at 5.
- The 4-bit pack is better than the 8-bit one here (more slots, same acceptance).
- Open: `--draft-conf` (0.8 was chosen automatically), window 8 via `--spec 8`, the draft-head cost (515 MiB reported),
  combination with `--adapt-async 1` / overlap / reserve 256, and a full-tier + 200K confirmation.

## Step 2 closed, batch `20261209-2055-s4-01-m10-counts-dflash2-tuning` (screen tier)

2070-side configuration is now FROZEN (user, 2026-12-09: the 2070 is the baseline, the work is the M10s):
**DFlash2 4-bit pack + `--adapt-async 1` + `STRATA_ADAPT_OVERLAP=1` + `--vram-reserve-mib 256`, server defaults for window (`--spec 6`) and `--draft-conf 0.8`** = 63.56 tok/s decode, 805 tok/s 8K prefill, 10/10 (MTP control 50.3). Still owed: full-tier and 200K confirmation of this config.

| Run | Decode | Note |
|---|---:|---|
| control (release, MTP) x5 | 50.29-50.38 | |
| b50-mtp | 50.34 | build parity again |
| df2 (b50 build) | 58.80 | repeats s2-05 |
| df2-spec8 / df2-spec4 | 58.31 / 57.59 | window: 6 is fine |
| df2-conf35 / conf50 / (0.8) / conf90 | 54.54 / 58.22 / 58.80 / 56.57 | 0.8 (server default) is the best |
| df2-vocab-subset (no `STRATA_DF2_HEAD=native`) | 57.63 | full head is slightly better |
| df2-async1 | 62.56 | +6% on top of DFlash2 |
| **df2-async1-overlap-res256** | **63.56** | best |
| m10x4-n100 / n200 (MTP) | 49.32 / 50.35 | **not a fair test, see below** |
| df2-m10x4-n200 | 55.98 | DFlash2 and helper caches coexist; -5% vs df2 alone |

**The M10 count sweep (and the s3-01 baseline) used an uninformed expert ranking.** `profile.bin` was written by
`qwen4_family.write_uniform_profile`: pairs in expert-major index order, no usage data. The 2070 recovers through its
adaptive tier (it swaps in what is routed), but helper caches are static: the M10s held arbitrary experts. Fix in
progress: routing traces (`--dump-routing`, 45-prompt corpus + our 3 workload prompts) -> `make_profile.py --no-base`
-> `~/ai-tools/strata/profile/profile-measured.bin`. Script: `~/ai-tools/strata/profile/collect.sh`.

## GM107 ceilings: `m10bench/gm107_gemv.cu` (2026-12-09, one M10 GPU, stock clocks 1032-1150 MHz, ~24 W)

32 MiB planar Q8 matrix (16384 x 2048 = gate+up of 16 experts), one warp per row, x in shared memory, shuffle reduction:

| Variant | Time | Weight stream | Max rel. error |
|---|---:|---:|---:|
| read (raw 32-bit loads) | 0.447 ms | 75.1 GB/s | - |
| imul4 (4 int8 x int8 multiplies per load, like emulated dp4a) | 0.532 ms | 63.0 GB/s | 3.4e-4 |
| fma8 (8 int8 -> float, 8 FMA) | 0.577 ms | 58.2 GB/s | 2.6e-4 |
| fma4 | 0.633 ms | 53.0 GB/s | 2.0e-4 |
| fma16 (128-bit loads) | 0.912 ms | 36.8 GB/s | 2.4e-4 |

- **Correction:** the s3-01 note blamed GM107 "DDR3 at ~28 GB/s". Wrong. The die reads at **75 GB/s** (GDDR5, NVIDIA
  quotes 83) and a simple fused Q8 GEMV reaches **53-63 GB/s**. Integer multiplies are NOT slow on GM107 here: imul4 beat every FMA variant.
- The same 32 MiB took Strata's helper path ~2.1 ms per launch in s3-01 (that figure also includes the down projection,
  activation quantisation, two host copies and the stream wait). A direct kernel does gate+up in ~0.55 ms; down
  (16 MiB) would add ~0.3 ms. **So the helper path has roughly 2-2.5x headroom per launch before touching clocks.**
- Wider loads are worse (fma16): register pressure / fewer independent warps, as the Maxwell tuning notes predict.
- Next: instrument where Strata's helper launch spends its 2.1 ms (kernel vs copies vs sync), then replace the kernel.

## Expert usage is flat globally, concentrated per conversation (routing traces, 2026-12-09)

47 prompts (45 of Strata's profile corpus + our short Python / TypeScript prompts), `--dump-routing`, decode only;
3.87 M routed entries, 10,199 of 10,240 pairs used at least once. Ranking: `~/ai-tools/strata/profile/profile-measured.bin`
(`make_profile.py --no-base --n-layer 40 --n-expert 256`). The 8K SQL prompt could not be traced (one-shot mode cannot prefill it).

| Experts held | Lookups covered by the global ranking | Covered by that prompt's own top-N |
|---:|---:|---:|
| 880 | 25.2% (worst prompt 15.8%) | 60.8% |
| 2,000 | 45.0% | 82.3% |
| 5,000 | 78.8% | 98.8% |

A fixed hot list cannot be hot for every conversation; the 2070 does well only because its tier adapts. For the M10s
this means: hold everything the 2070 does not, and make each launch fast, rather than tune which experts go where.

## Step 3, batch `20261209-2159-s3-02-m10-measured-profile` (screen tier, early reject on)

Frozen 2070 side (DFlash2 4-bit + `--adapt-async 1` + overlap + reserve 256), b50 build, generic helper kernel.
Reference = `frozen-uniform` (2070 only, uniform ranking).

| Run | Decode | vs reference | 8K prefill | Note |
|---|---:|---:|---:|---|
| control (release, MTP) x3 | 50.1-50.4 | 0.79 | 800-802 | |
| frozen-uniform (reference) | 63.26 | 1.00 | 805 | |
| frozen-measured (2070 only) | 65.02 | 1.03 | 807 | measured ranking helps the 2070 a little |
| **m10x4-auto-measured (M10 BASELINE)** | 58.10 | 0.92 | 804 | 938 + 4 x 2,315 experts in VRAM, 42 left to the CPU |
| m10x4-n50 / n100 | 62.86 / 62.78 | 0.99 | 806 | |
| m10x4-n200 | 64.44 | 1.02 | 804 | |
| **m10x4-n400** | **66.19** | **1.05** | 805 | first M10 configuration above the 2070 alone (65.0 on the same ranking) |
| m10x4-n800 / n1600 | 60.40 / 59.68 | 0.95 / 0.94 | 806 / 800 | |
| m10x4-auto-measured-prof (diagnostic) | 33.57 | - | 800 | serialised by the timer; not a speed result |

- **The M10 baseline with a fair setup is -8%, not -41%.** The s3-01 figure (29.6 vs 50.2) combined an arbitrary ranking with MTP's narrower windows.
- **Timing split of a helper launch** (STRATA_REMOTE_PROF=1, patch 0005; 4,000 launches per GPU): 3.3 experts and 5.1 entries per
  launch; stage copies 0.008 ms, quantize 0.016 ms, **expert kernels 0.69 ms**, result copy 0.001 ms. 3.3 experts are 11 MB,
  so the generic kernel streams ~16 GB/s on a die that streams 63 GB/s in `gm107_gemv`. The kernel is the whole cost;
  host copies are negligible. This is what patch 0006 replaces.
- With the M10s full, decode leaves 42 experts (0.14 GB) to RAM/CPU. Prefill does not use the helpers at all.

## Step 3, batch `20261209-2228-s3-03-m10-q8p-kernel`: custom M10 kernel v1 (patch 0006), screen tier

`STRATA_REMOTE_Q8P=1`: helpers store Q8_0 experts planar and run `q8p_gu_kernel` + `q8p_down_kernel` (source: `patches/0006`,
bench: `m10bench/gm107_gemv.cu`, `m10bench/q8p_bench.cu`). Frozen 2070 side, measured ranking, b50 build.

| Run | Decode | vs 2070-only reference | SQL | Note |
|---|---:|---:|---|---|
| control (release, MTP) x2 | 50.5 / 50.3 | 0.79 | 10/10 | |
| frozen-uniform (reference, 2070 only) | 63.77 | 1.00 | 10/10 | |
| **m10x4-auto-q8p (all four M10s full)** | **79.59** | **1.25** | 10/10 | generic kernel in s3-02: 58.10 |
| m10x4-n100 / n200 | 65.82 / 64.98 | 1.03 / 1.02 | 10/10 | |
| m10x4-n400 | 71.55 | 1.12 | 10/10 | DISTURBED (a benchmark ran on one M10 during it) |
| m10x4-n800 / n1600 | 77.79 / 77.42 | 1.22 / 1.21 | 10/10 | |
| m10x4-auto-q8p-prof (diagnostic) | 49.75 | - | 10/10 | timer on |

- **The M10s are now a clear gain: +25% over the 2070 alone, +58% over the stock MTP control, same Q8 weights, 10/10.**
- Timing split with kernel v1: expert kernels 0.32 ms per launch (generic: 0.69 ms) at 3.2 experts / 5 entries.
- With the fast kernel a FULL fill is best (auto > 1600 > 800 > ...): leave nothing to the CPU.
- Prefill unchanged (~805 tok/s): helpers serve decode only.

## Kernel variants on one GM107 (`m10bench/q8p_bench.cu`, 2026-12-09, launch = 3 experts / 5 entries unless noted)

| Part | Variant | Time | Note |
|---|---|---:|---|
| gate/up | v1: lane = word, one row at a time, test per entry | 142 us (44 GB/s) | patch 0006 |
| gate/up | lane owns 32-value blocks, integer sum per block (`gu_blk`) | 240-260 us | slower: loads 32 bytes apart |
| gate/up | integer sums combined across 8 lanes by shuffles (`gu_wsumi`) | 183 us | slower, and wrong at 32 entries (bug, dropped) |
| gate/up | entry count compiled in (1 / 2 / 4) | 126 us | |
| gate/up | + two rows at a time per warp | **120 us (53 GB/s)** | adopted, patch 0008 |
| gate/up | + gate and up interleaved word by word | 126 us | no gain: keep the planar layout |
| gate/up | 128 or 512 threads a block | 130-166 us | 256 is best |
| down | v1: warp per output row | 128 us (25 GB/s) | patch 0006 |
| down | transposed, one thread per output row, integer sum per block | **74 us (42 GB/s)** | adopted, patch 0007 (m10dis's layout) |
| whole launch | v1 | 268 us | engine timer agreed: 0.32 ms |
| whole launch | v2 = paired gate/up + transposed down | **~194 us** | 28% less |

At 8 experts / 12 entries the v2 parts reach 59 and 46 GB/s; at 1 expert / 1 entry a launch costs ~94 us, i.e. fixed
per-launch cost matters for small launches (two kernel launches, block staging).

## Step 3, batch `20261209-2253-s3-04-k2-knobs`: kernel v2 (patches 0007 + 0008) and settings on top (screen tier)

All four M10s full, frozen 2070 side, measured ranking, b50 build with kernel v2. Reference = `m10x4-k2`.

| Run | Decode | vs reference | 8K prefill | Note |
|---|---:|---:|---:|---|
| control (release, MTP, 2070 only) x2 | 50.2 / 50.5 | 0.56 | 803 | |
| **m10x4-k2 (reference)** | **89.10** | 1.00 | 806 | kernel v1: 79.59; expected +3-8%, got +12% |
| m10x4-k2-prof (diagnostic) | 58.0 | - | 806 | expert kernels 0.25 ms per launch (v1 0.32, generic 0.69) |
| k2-conf65 / conf50 / conf35 | 91.71 / 87.75 / 92.03 | 1.03 / 0.98 / 1.03 | 806-809 | non-monotonic: looks like noise; repeated in s3-05 |
| k2-spec8 | 88.96 | 1.00 | 807 | |
| k2-zerocopy0 | 81.20 | 0.91 | 810 | keep zero-copy |
| k2-pool8 / pool4 | 88.27 / 90.27 | 0.99 / 1.01 | 807 / 811 | no effect |
| **k2-pcie0 (`--pcie-frac 0`)** | **95.06** | **1.07** | 803 | repeated in s3-05 |
| k2-async0 | 89.26 | 1.00 | 806 | `--adapt-async` no longer matters with the helpers full |
| k2-uniform-profile | rejected early (0.75x) | - | - | the measured ranking matters a lot in this configuration |
| k2-reserve512 | 87.12 | 0.98 | 803 | |

- Kernel v2: **89.1 tok/s**, +77% over the stock control, 10/10.
- `--pcie-frac 0` is the one clear settings gain (+7%): nothing should be streamed to the 2070 any more.
- The uniform ranking loses 25% here (it was -3% for the 2070 alone): with it the 2070 starts on arbitrary experts and the
  striping across the M10s is arbitrary too. Always use `profile-measured.bin` with the helpers.

## Step 3, batch `20261209-2333-s3-05-k2-pcie0-cap`: noise, `--pcie-frac 0`, CPU-overflow cap (screen tier)

| Run | Decode | vs reference | Note |
|---|---:|---:|---|
| m10x4-k2 (reference) x3 | 88.88 / 88.97 / 88.83 | 1.00 | **noise at this speed is +/-0.1 tok/s** |
| k2-pcie0 x2 | 95.36 / 95.26 | 1.07 | confirmed: adopt `--pcie-frac 0` |
| k2-pcie0-conf65 | 95.65 | 1.08 | |
| **k2-pcie0-conf35** | **98.50** | **1.11** | lower drafter confidence pays once misses are cheap |
| k2-pcie0-cap1 / 2 / 3 / 4 / 6 (`STRATA_REMOTE_MAX_GROUPS`, patch 0009) | 73.7 / 83.9 / 91.1 / 92.8 / 94.7 | 0.83-1.07 | every cap is worse than no cap (95.3) |
| control (release, MTP, 2070 only) x2 | 50.2 / 50.4 | 0.57 | |

- **The CPU-overflow cap is rejected**: handing any expert of a layer to the CPU instead of an M10 loses. The M10 path is
  now faster per expert than the 15-thread CPU pool, so the M10s should keep everything. Patch 0009 stays in the tree, off.
- With repeats this tight, differences above ~0.5% are real at this operating point.
- Where the time goes at 95 tok/s (from the per-request helper lines): a 128-token answer takes ~41 verify windows
  (~3.1 tokens each), ~0.83 ms per layer, of which the layer waits ~0.34 ms for the helpers (kernels 0.25 ms + staging).
  The helper path is still ~40% of decode time. Per layer ~13 experts go to the four dies; with whole experts on one
  die the busiest die gets ~5 while the average is 3.3, and the layer waits for the busiest one.
  Next: balance the dies (slice every expert across the four dies, m10dis-style), cut per-launch fixed cost, more dies.

## Step 3, batch `20261210-0013-s3-06-conf-and-confirm`: drafter confidence, and the first long-prompt runs with the M10s

Kernel v2, all four M10s full, `--pcie-frac 0`, frozen 2070 side, measured ranking. Reference `k2-pcie0` = 95.35.

| Run | Decode | vs reference | Note |
|---|---:|---:|---|
| k2-pcie0 (conf 0.8, window 6) | 95.35 | 1.00 | |
| conf 0.5 | 96.28 | 1.01 | |
| conf 0.35 (s3-05) | 98.50 | 1.03 | |
| conf 0.25 | 100.13 | 1.05 | |
| conf 0.15 | 100.34 | 1.05 | |
| conf 0.05 | 89.45 | 0.94 | past the peak |
| **conf 0.35 + window 8** | **101.17** | **1.06** | best screen result |

**Full tier (63K) and tier xl (200K), conf 0.35, window 6 - all checks pass:**

| Measure | 2070 + 4 x M10 (63K run) | 2070 + 4 x M10 (200K run, 204,800 context) | 2070 only, stock (s2 baseline) | 2070 only, best (s2-02) |
|---|---:|---:|---:|---:|
| Short decode (hmean) | 98.2 | 96.9 | 49.6 | 53.8 |
| 8K prefill | 806 | 798 | 805 | 800 |
| Long prompt cold read | 863 tok/s (73.5 s) | 751 tok/s (266.7 s) | 863 / 756 | 760 |
| Decode after the long prompt | 103.5 | 101.9 | 54.4 / 54.0 | 56.2 |
| 384-token continuation | 80.1 | 78.7 | 52.7 / 51.2 | 54.8 |
| Cached follow-up | `0` in 0.5 s | `0` in 0.5 s | 0.84 s | 0.84 s |
| Two-turn tool test | correct, 13.9 s | correct, 15.1 s | 14.9 s | 16.1 s |
| SQL checks (8K / long) | 10/10, 10/10 | 10/10, 10/10 | 10/10 | 10/10 |

- **Decode at 200K context is 101.9 tok/s** (2070 alone: 54-57): the M10 gain holds at full context.
- **Prefill is untouched** (863 / 751 tok/s): the helpers serve decode only. Prefill is now the weak side of the balance.
- The long continuation (384 tokens of Python) decodes at ~80 tok/s, lower than the short answers: fewer drafts accepted there.
- Drafter confidence: broad optimum 0.15-0.35 (0.8 was right only while misses were expensive).

## Step 3, batches `s3-07-sliced` and `s3-08-sliced-recheck`: sliced experts (patches 0010, 0011)

`STRATA_REMOTE_Q8S=4` (with `STRATA_REMOTE_Q8P=1`): every M10 die holds a quarter of each of the same 9,263 experts
(rows 128q..128q+127 of gate/up and the down weights of those inputs, 835,584 bytes a slice), computes its quarter, and
the host adds the four partial output rows. Frozen 2070 side, `--pcie-frac 0`, confidence 0.35, window 8, measured ranking.

| Run (s3-08, patch-0011 build) | Decode | SQL | Note |
|---|---:|---|---|
| control (release, MTP, 2070 only) x2 | 50.3 / 50.5 | 10/10 | |
| whole experts (k2-pcie0-conf35-spec8) x2 | 100.99 / 101.24 | 10/10 | reference |
| whole experts on the saved pre-slicing binary | 101.31 | 10/10 | confirms the build is not slower |
| **sliced (q8s4-conf35-spec8) x2** | **108.30 / 108.33** | 10/10 | **+7% over whole experts** |
| sliced, per-stage timer | - | 10/10 | 15.8 quarter-experts / 25.7 entries per die per launch, expert kernels 0.288 ms |

- **Slicing is correct and faster: 108.3 tok/s**, +115% over the stock control.
- s3-07 (the first slicing build) showed whole experts at 93.6 and sliced at 104.3: patch 0010 had made the slice size a
  run-time kernel argument, which cost ~8% on both paths. Patch 0011 makes it a template parameter again. **Lesson: any
  address arithmetic in these kernels must be compile-time constant.**
- In sliced mode confidence 0.35 is better than 0.25 / 0.15 (104.3 vs 100.5 / 99.0 on the s3-07 build).
- `m10bench/q8s_bench.cu` (2026-12-10): for sliced launches the engine's kernel shape is already the best of those tried.
  Looping several groups inside a block (`*_mg`) or giving a group one block for all its rows (`gu_one`) are all slower
  (e.g. 16 groups / 26 entries: engine 277 us, best variant 380 us). A sliced launch runs at ~45 GB/s per die.

## Step 3, batch `20261210-0134-s3-09-m10-clocks-governor`: first system-level modifications (screen tier)

Runner gained `pre_cmd` / `post_cmd` per experiment (system settings applied before the engine starts and restored
after; both logged with their output). Base: sliced experts, 108.3 tok/s.

| Run | Decode | Note |
|---|---:|---|
| q8s4-conf35-spec8 (reference) x2 | 107.84 / 107.67 | |
| q8s4-m10clk1306 (`nvidia-smi -ac 2600,1306` on the four dies) | 107.86 | **the driver refuses: "Setting applications clocks is not supported" for the M10 dies.** No change applied. |
| q8s4-gov-performance (CPU governor performance) | 107.99 | no effect |
| both | 107.92 | no effect |
| control-gov-performance (stock 2070-only under the performance governor) | 50.42 | no effect (control 50.29 / 50.38) |

- **Application clocks cannot be set on the Tesla M10 through nvidia-smi** (driver 580.126.09), although
  `--query-supported-clocks` lists 1306 MHz. Under our bursty load the dies sit at 1032-1150 MHz and 25-37 W of 53 W.
- The CPU governor does not matter for this workload (amd-pstate-epp powersave already ramps fast enough).
- System state was restored (governor powersave, M10 max clock 1202) and the closing reference agrees.
- Open: whether keeping the dies continuously busy (a persistent worker kernel, as in m10dis) raises their core and
  memory clocks during decode, and whether that is worth it; the engine's sliced launch (0.288 ms) already matches the
  standalone benchmark at steady load (277 us), so the upside from clocks alone looks small.

## Prefill: batch `20261210-0153-s3-10-prefill-cpu-share` and the M10 prefill probe

Prefill is PCIe-bound on the 2070: a 2,048-token chunk routes nearly every expert of every layer, so ~240 experts x
3.3 MB per layer are streamed from RAM over a 13 GB/s link (~34 GB, ~2.6 s per chunk = ~790 tok/s, what we measure).
The engine's CPU share takes experts that few tokens route off that stream.

| Run (base: sliced M10s, 108 tok/s decode) | 8K prefill | Decode | SQL |
|---|---:|---:|---|
| reference (`STRATA_PREFILL_CPU_SHARE_NT` default 8) | 807.7 | 107.69 | 10/10 |
| NT 4 | 809.7 | 108.15 | 10/10 |
| **NT 16** | **884.2 (+9%)** | 107.38 | 10/10 |
| **NT 32** | **982.6 (+22%)** | 107.72 | 10/10 |
| **NT 64** | **1017.4 (+26%)** | 106.15 | 10/10 |
| `STRATA_PREFILL_CPU_SHARE_AUTO=1` (link rule) | 808.9 | 108.37 | 10/10 |
| `STRATA_PREFILL_CPU_SHARE_MAX=4096` | 809.7 | 108.03 | 10/10 |

- **First prefill gain of the whole program: +26% from one environment variable.** The 16-core CPU can take experts
  routed by up to 64 tokens of a chunk; the default (8) was sized for weaker CPUs / faster links. Sweep continues in s3-11.
- The link-aware rule (`_AUTO=1`) does nothing on this card.

`m10bench/m10_prefill_probe.cu` (one M10 card, 2026-12-10):
- One GM107 with the engine kernels does **~155-170 G int8 multiply-adds per second** regardless of tokens per expert
  (4 to 256) and slice size. Four dies: ~650 G/s. A 2,048-token chunk needs 2,048 x 8 x 3.15 M x 40 layers = 2.06 T
  multiply-adds, so the four dies alone would read ~640 tok/s; as a 30% share on top of the 2070 + CPU they are worth
  roughly +40% prefill, at the cost of returning one 2,048-float row per token-expert entry.
- PCIe return path: 6.6 GB/s per die alone (either direction), **13.1 GB/s for the four dies together** (the card's x16 uplink).
- So an M10 prefill share is feasible but not free: it needs a wide-entry path in the helper, per-token reduction on the
  die (or 4x duplicated rows over the 13 GB/s uplink), and hooks in the prefill CPU-share job list. Not started.

## Prefill: batches `s3-11-prefill-share-nt` and `s3-12-prefill-fixed-share` (CPU share tuned; long prompts confirmed)

| Setting (base: sliced M10s) | 8K prefill | Decode |
|---|---:|---:|
| default (`_NT` 8, measured balance) | 809 | 107.7 |
| `_NT` 64 / 96 / 128 / 192 / 256 / 512 (measured balance) | 1011-1021 | 106-109 |
| `_NT` 512, `STRATA_PREFILL_CPU_SHARE` 0.5 / 0.55 / **0.6** / 0.65 / 0.7 | 975 / 1017 / **1041** / 993 / 908 | 105.5-110 |
| `_NT` 128, share 0.6 / 0.8 | 1044 / 731 | |

Adopted for prefill: **`STRATA_PREFILL_CPU_SHARE_NT=512`, `STRATA_PREFILL_CPU_SHARE=0.6`** (+29% at 8K).

Long prompts with it (sliced M10s, conf 0.35, window 8; all checks pass):

| Measure | 63K run | 200K run (204,800 ctx) | before the prefill setting (s3-06, whole experts) | 2070 only, stock |
|---|---:|---:|---:|---:|
| Short decode (hmean) | 109.3 | 106.5 | 98.2 / 96.9 | 49.6 |
| 8K prefill | 1039 | 1023 | 806 / 798 | 805 |
| Long prompt cold read | **1045.5 tok/s (60.7 s)** | **906.8 tok/s (220.8 s)** | 863 (73.5 s) / 751 (266.7 s) | 863 / 756 |
| Decode after the long prompt | 103.4 | 86.3 | 103.5 / 101.9 | 54.4 / 54.0 |
| 384-token continuation | 91.4 | 99.7 | 80.1 / 78.7 | 52.7 / 51.2 |
| Tool test | 11.0 s | 12.7 s | 13.9 / 15.1 s | 14.9 s |

- 63K is read in 60.7 s (was 73.5), 200K in 220.8 s (was 266.7).
- Open question: decode right after the 200K read is 86.3 tok/s here against 101.9 in s3-06 (whole experts, window 6),
  while the continuation is faster (99.7 vs 78.7). One sample each; needs a repeat before reading anything into it.

## Prefill on the M10s: batch `s3-13-m10-prefill-share` and timer run `s3-14` (patch 0012)

`STRATA_PF_HELPER_FRAC=F`: of the prompt path's CPU-share list (whole experts with their tokens of the chunk) the widest
experts go to the four sliced M10s until they hold fraction F of the share's rows; each die computes its slice, the host
adds the four partial rows into the rows the CPU share fills. Falls back to the CPU if the helpers fail.

| Run (CPU-share width 512) | 8K prefill | SQL |
|---|---:|---|
| share 0.6, no M10 share (reference) | 1042.5 | 10/10 |
| share 0.7, M10 frac 0.3 | 936.5 | 10/10 |
| share 0.8, M10 frac 0.4 / 0.55 | 791.1 / 818.9 | 10/10 |
| share 0.9, M10 frac 0.55 / 0.7 | 632.2 / 575.4 | 10/10 |
| share 0.95, M10 frac 0.7 | 530.6 | 10/10 |

- **Correct (10/10 everywhere) but slower in every combination tried.** The first grid gave the M10s far too much.
- Timer (`STRATA_PF_HELPER_PROF=1`, share 0.8 / frac 0.4): per layer 20 experts, 1,666 entries, 1,135 tokens, one batch:
  compact x 0.9 ms, stage 0.2 ms, **wait for the helpers 17.6 ms**, **add the four partial rows 5.3 ms** = 24 ms a layer,
  ~70K entries/s. The whole prompt path reads ~334K entries/s (16,384 entries a layer, 40 layers, ~1.96 s a chunk).
  The dies were at 1032 MHz during prefill (not parked), so clocks are not the cause.
- Where the 17.6 ms goes (estimate from the probe): ~8.5 ms kernels (5.1 us per entry per die) and ~9 ms PCIe: every
  die needs the tokens' activations (9 MB up) and returns a full 2,048-float row per entry (13.6 MB down), four times
  over one 13 GB/s uplink. Slicing makes the return path 4x what whole-expert placement would need.
- So one M10 card can carry at most ~15-20% of a layer's entries; second grid (s3-15) aims there.

## Prefill on the M10s, second grid `s3-15-m10-prefill-grid2`: rejected for one card

| CPU share / M10 fraction | 8K prefill |
|---|---:|
| 0.6 / none (reference) | 1041.4 |
| 0.65 / 0.4 | 1022.9 |
| 0.7 / 0.4, 0.5, 0.6, 0.7 | 955.5 / 974.3 / 981.0 / 952.3 |
| 0.75 / 0.5, 0.6 | 889.6 / 898.4 |

- At a given total share the M10s do help (0.7 alone: 908; with the M10s taking 60% of it: 981), but **no combination
  beats share 0.6 without them (1041)**. Past 0.6 taking more experts off the 2070 no longer shortens the 2070's side
  of a chunk (its dense layers, attention and its own widest experts are what remain), so the extra share only adds
  CPU / M10 work the layer then waits for.
- **Decision: M10 prefill share OFF** (`STRATA_PF_HELPER_FRAC` unset). Patch 0012 stays in the tree. It would need a
  cheaper return path (whole-expert copies for prefill, or a second card's uplink) and a 2070 side that is the bottleneck.
- Prefill result for this hardware: **~1040 tok/s at 8K, 1045 at 63K, 907 at 200K** (stock: 805 / 863 / 756), all from
  the CPU-share settings.

## Final 200K comparison, batch `20261210-0411-s3-16-final-200k` (tier xl, 204,800 context, 200,219-token prompt)

Final configuration: b50 build, DFlash2 4-bit (conf 0.35, window 8), adapt-async 1 + overlap, reserve 256, measured
ranking, `--pcie-frac 0`, four M10s with kernel v2, prefill CPU share 0.6 / width 512, M10 prefill share off.
All runs: 10/10 SQL at 8K and at 200K, follow-up answer `0`, tool test correct.

| Measure | stock control x2 (2070 only, MTP) | final, SLICED x2 | final, WHOLE experts |
|---|---:|---:|---:|
| Short decode (hmean) | 50.2 / 50.1 | **106.2 / 106.8** | 100.2 |
| - Python / TypeScript / 8K SQL answer | 48 / 48 / 54 | 122 / 92 / 110 | 103 / 89 / 112 |
| 8K prefill | 797 | **1027 / 1026** | 1028 |
| 200K cold read | 756 tok/s (264.8 s) | **906-908 tok/s (220.4-220.9 s)** | 907 (220.7 s) |
| Decode right after the 200K read | 54.7 / 54.6 | 86.4 / 86.4 | **94.8** |
| 384-token continuation | 51.7 / 51.1 | **97.7 / 99.9** | 87.3 |
| Cached follow-up | 0.9 s | 0.5 s | 0.5 s |
| Two-turn tool test | 16.2 / 15.7 s | 13.0 / 12.7 s | 12.3 s |

- Against the stock engine on the same weights at full context: **decode x2.1, 200K read 44 s shorter, continuation x1.9**.
- Sliced beats whole experts on short decode (+6%) and on the long continuation (+13%); whole experts are better only
  for the first answer straight after a cold 200K read (94.8 vs 86.4, reproducible). After a cold read the 2070's cache
  holds what the prompt left, so more experts per layer go to the helpers, and a sliced launch has four times as many
  (small) groups. Sliced stays the default.
- Repeats agree within 0.6%.

## Batches `s3-17-patch13-check` and `s3-18-2070-side` (screen tier, final configuration)

Patch 0013 (arrays and flags for up to eight helper GPUs, eight slices; untested beyond four for lack of a second card):
new build 109.26 / 109.27 tok/s, previous binary 109.90 (-0.6%); prefill equal (1040-1043).

2070-side settings on the final configuration (reference 109.29 tok/s decode, 1042.5 tok/s 8K prefill; all 10/10):

| Run | Decode | 8K prefill | Note |
|---|---:|---:|---|
| **`STRATA_BF16_TC=1`** | 107.98 | **1234.6 (+18%)** | BF16 projections on the 2070's FP16 tensor cores (Turing switch, docs/OLDER_GPUS.md). Rounding differs from the default path. |
| `STRATA_SELECT_SIMT=1` | 106.76 | 1049.1 | no gain |
| both | 110.19 | **1240.2 (+19%)** | |
| `--kv-resident 8192` / `4096` | 102.54 / 111.01 | 1044 | inconsistent (one worse, one better); not adopted without repeats |
| drafter confidence 0.5 / 0.25 | 109.59 / 103.32 | 1036 / 1042 | 0.35 stays |
| `STRATA_ROUTE_TAIL_SKIP=7` (LOSSY) | 110.31 | 1039.1 | no gain here; dropped |

- **`STRATA_BF16_TC=1` is the second prefill gain: 1042 -> ~1237 tok/s at 8K**, decode unchanged, 10/10 SQL.
  The 2070's side of a prompt chunk gets faster, so the CPU-share balance and the M10 prefill share are re-swept in s3-19.
- The lossy tail-skip option gives nothing on this setup (misses are already cheap), so there is no reason to consider it.

## Batch `s3-19-bf16tc-share`: prefill balance with `STRATA_BF16_TC=1` (screen tier)

| CPU share / M10 fraction | 8K prefill | Decode |
|---|---:|---:|
| **0.6 / none (reference)** | **1233.2** | 108.0 |
| 0.5 / none | 1139.1 | 108.1 |
| 0.55 / none | 1197.5 | 108.0 |
| 0.65 / none | 1163.9 | 108.4 |
| 0.7 / none | 1041.3 | 107.5 |
| 0.65 / 0.4 | 1206.6 | 107.6 |
| 0.7 / 0.5 | 1136.6 | 106.5 |
| 0.75 / 0.6 | 1038.0 | 109.2 |

- CPU share 0.6 stays the optimum with the tensor-core switch on.
- The M10 prefill share again helps at a given share (0.65: 1164 -> 1207, 0.7: 1041 -> 1137) but never beats 0.6 without
  it. Same conclusion as s3-15: off for one card.

## Batches `s3-20-final2-confirm` and `s3-21-parallel-staging` (twice)

`s3-20` is the long-prompt confirmation of the final configuration; its numbers are in the SUMMARY at the top.

Parallel staging (patch 0014, `STRATA_REMOTE_PAR=1`: each helper's CUDA calls are issued by its own spinning thread, so
the four dies start together instead of ~11 us apart):

| Batch | reference (off) | previous binary | parallel staging |
|---|---:|---:|---:|
| 0616 (helper threads inherited the host thread's CPU pin) | 108.32 | 107.88 | **12.87 / 12.60** |
| 0636 (helper threads pinned to logical CPUs 17-20) | 104.44 | 104.40 | 104.86 / 104.33 |

- First try: five busy threads on the one core the engine pins its host thread to: decode fell to 13 tok/s (results
  still correct). Lesson: a thread created inside the engine inherits the host thread's affinity mask.
- With their own CPUs: **no gain**. Host staging is not on the critical path; the layer waits for the dies' kernels
  (~0.29 ms) either way. Patch 0014 stays in the tree, off.
- The same settings read 108.3 tok/s in one batch and 104.4 in the next (the generated text differed: 378 vs 400 drafts
  offered). Repeats inside a batch agree much better than batches do with each other; `s3-22` measures the spread.
- Runner fix (2026-12-10 06:44): a runner started in the background of a non-interactive shell left SIGINT ignored in
  the server it starts, so every run waited 90 s to be killed (147 s per screen run instead of 62 s). The server is now
  started with SIGINT restored. Timings inside a run were never affected.

## Batch `s3-22-final-repeats`: spread of the final configuration's decode figure

Six repeats of the final configuration in one batch: decode 104.53-104.86 tok/s (mean 104.67), 8K prefill 1224-1226,
identical draft counts (292 accepted of 400 offered) in every repeat. Stock control 50.4-50.5.

Why the same settings read 108.3 in batch 0616: there the 2070 loaded **938** expert slots, here **939** (a few MiB of
free VRAM more at start; the earlier batches followed engines that had been killed, these follow clean exits). One slot
changes which experts the 2070 computes itself, the 2070 and the M10 kernels round differently, and the drafter then
proposes a different sequence: 378 drafts offered for the same answers instead of 400. Fewer wasted drafts = 3.5% more
tok/s. So this is path sensitivity of the benchmark texts, not a faster or slower system.

**Consequences for reading the ledger:** repeats inside a batch agree to ~0.3%; a difference between configurations
that change what the 2070 holds (slots, reserve, context, ranking) or the kernels' rounding can include a few percent
of this path effect. Decode claims below ~4% between such configurations need more than one prompt set to be trusted.
The large steps in the SUMMARY (50 -> 64 -> 80 -> 89 -> 95 -> 101 -> 108) are far outside it.

## Batch `s4-01-macro-leftovers` (screen tier, final configuration unless noted)

| Run | Decode | 8K prefill | Note |
|---|---:|---:|---|
| final2-screen (reference) | 104.44 | 1230.1 | |
| huge pages for the expert arena (`vm.nr_hugepages=16500`, engine log: "hugetlb 2 MB pages") | 105.32 | 1227.3 | no effect; reset to 0 afterwards |
| `--pool-workers 24` / `30` (SMT) | 101.73 / 100.85 | 1203.8 / 1234.1 | no gain; decode slightly lower |
| whole experts + generic helper kernel, weights from RAM | 59.85 | 1219.0 | reference for the next row |
| same, `STRATA_PREFILL_HELPER_SOURCE=1` (weights from the M10s' VRAM) | 60.20 | **372.9** | 28,517 blobs / 90.9 GB taken from the helpers for the 8K prompt |

- Strata's stock "helpers as weight source" mechanism costs 70% of prefill: each expert makes an extra hop
  (M10 -> host -> 2070) and, because the host no longer has a stable copy, the CPU share is lost (as in s2-01:
  CPU share off = 256 tok/s). It also only works with whole experts in the original layout.
- Patch 0015 (batch s4-02): the planar / sliced slots are converted back to GGUF bytes on the dies
  (`q8p_unlayout_kernel`), the four dies return their parts together and the host stitches the down rows; and experts
  whose weights are only on the helpers are computed by the helpers during prompt reading (patch 0012's share, forced).

## "RAM cannot hold the weights" scenario: batches `s4-02-noram-scenario`, `s4-03-noram-grid2` (patch 0015)

User backlog item: prompt reading with the expert weights coming from the M10s' VRAM instead of system RAM (n-gram table
still in RAM). Final configuration otherwise (sliced M10s, our kernel); decode is unaffected (~105 tok/s). All 10/10 SQL.

| Configuration | 8K prefill |
|---|---:|
| weights in RAM (normal final configuration) | 1225-1228 |
| Strata's stock mechanism (whole experts, generic kernel, `STRATA_PREFILL_HELPER_SOURCE=1`), s4-01 | 373 |
| sliced slots recombined on return, no M10 computing (`noram-source-only`) | 403 |
| + M10s compute the shared experts (`STRATA_PF_HELPER_FRAC=1`): share 0.3 / width 16 | 518 |
| share 0.5 / width 16, 32 | 562 / 604 |
| share 0.6 / width 128 | 643 |
| **share 0.7 / width 64** | **654** |
| share 0.7 / width 32, 128 | 623 / 645 |
| **share 0.85 / width 64** | **654** |
| share 0.85 / width 32, 128 | 627 / 601 |
| share 0.95 / width 128, 512 | 596 / 457 |

- The recombination (un-layout kernel on each die, four parts returned at once, host stitches the down rows) is correct
  and a little faster than the stock whole-expert copy (403 vs 373).
- With the weights only on the helpers the CPU cannot take its share of prompt reading; **the M10s computing that share
  themselves lifts prefill from 403 to ~654 tok/s (+62%)**. This is patch 0012's M10 prefill share, which lost to the CPU
  when the weights were in RAM and is the right tool when they are not.
- Optimum for one M10 card: share 0.7-0.85 of the streamed experts, width 64. Beyond that the M10s' ~70K entries/s limit bites.
- Recipe: final configuration + `STRATA_PREFILL_HELPER_SOURCE=1 STRATA_PF_HELPER_FRAC=1 STRATA_PREFILL_CPU_SHARE=0.7 STRATA_PREFILL_CPU_SHARE_NT=64`.
- Caveat: on this box the RAM copy still exists (the engine loads it); the runs measure the data path of a machine
  without it (no expert is read from RAM during prompt reading for helper-held experts), not its memory footprint.
  Decode would still need the 2070's cache refills and the 42 experts no card holds to come from somewhere.

## M10 clocks, second route: batch `s4-04-keepwarm` (patch 0016)

Measured on one die (2026-12-10): sustained load = 1150 MHz core, 2600 MHz memory (its maximum), 36-51 W of 53 W;
decode duty (~0.3 ms of every ~0.7 ms) = 1032 MHz; idle = 135 / 405 MHz. `STRATA_REMOTE_KEEPWARM=<iterations>` runs one
tiny busy kernel per launch on a low-priority stream so the die looks continuously busy.

| Run | Decode | Average core clock of the four dies while busy |
|---|---:|---|
| reference | 104.28 | 1032 / 1032 / 1050 / 1048 MHz |
| keep-warm 50,000 iterations | 103.99 | 1077 / 1032 / 1137 / 1052 |
| keep-warm 200,000 | 104.53 | 1079 / 1052 / 1093 / 1079 |
| keep-warm 1,000,000 | 104.86 | 1126 / 1150 / 1102 / 1091 |

- Keep-warm does raise the dies' core clock (up to +7% on average) and decode moves by at most +0.5%: **the M10 kernels
  are memory-bound, and the memory clock is already at its maximum, so core clock is not a lever.** Off by default.
- That also bounds the remaining clock routes (driver registry keys at module load, X-server overclock offsets, VBIOS
  tables): even the full 1306 MHz the driver lists would be worth about 1-2% on decode. Not pursued: the registry-key
  route needs the NVIDIA driver reloaded, which closes the desktop session on the machine; a VBIOS flash can brick a die.
- Undervolting would only save power and heat; the dies draw 21-37 W of their 53 W limit in decode.

## Step 5 (2026-12-10): Q6 and Q4 weights, best 2070-only recipe against best 2070 + 4 x M10 recipe

User request: prepare a Q6 and a Q4 and run the two recipes we already settled on, on each. Batches `s5-01` (screen; its Q6/Q4 M10 rows
failed, see below), `s5-01b` (rerun on the unfixed binary by my mistake: failed again), `s5-01c` (screen, fixed), `s5-02` (full, 63K),
`s5-03` (xl, 200K, base `base-200k.json`). Queue files of the same names. All rows that ran passed 10/10 SQL checks, the follow-up and the tool test.

**Weights** (all on the box under `~/models`, trunks under `~/ai-tools/strata/qwen4-q6|q4`, prepared by `prepare-kq.sh`):

| Tag | Source | Experts | Expert size | Notes |
|---|---|---|---:|---|
| Q8 | ggml-org `Qwen4-35B-A3B-Q8_0.gguf` (every earlier row) | Q8_0 | 3.34 MB | |
| Q6 | Unsloth `UD-Q6_K_XL` shard 1, repo revision 3260a77d | Q6_K in all 40 trunk layers (gate, up, down) | 2.58 MB | ggml-org publishes no Q6. bartowski's Q6_K mixes Q6_K and Q8_0 per layer; Unsloth's UD-Q6_K mixes Q5_K/Q6_K. |
| Q4 | ggml-org `Q4_K_M` (three shards), repo revision a13293c9 | Q4_K in all 40 layers | 1.77 MB | Shard 1 holds only metadata; `mk_split_shards.py` makes a copy of Strata's split tool that reads every shard. Unsloth's UD-Q4 files mix Q4_K/Q5_K/Q6_K/IQ4_XS. |

Held the same in every row: the Q8_0 PLE (n-gram) table of the Q8 file (`--ple-gguf`, in RAM), the expert ranking `profile-measured.bin`
(measured on Q8), the DFlash2 4-bit drafter, 65,536 context (204,800 in `s5-03`).

**Recipes.** `*-2070best` = `frozen-measured` of `s3-02` (b50 build, DFlash2 4-bit, `--adapt-async 1`, overlap, reserve 256, measured ranking)
plus the three prompt-reading settings found later that do not involve the M10s (`STRATA_PREFILL_CPU_SHARE=0.6`, `_NT=512`, `STRATA_BF16_TC=1`).
`*-m10final` = the `s3-20` recipe. Trunk swapped with `--pack`, `--native`, `--native-dense-gguf` and the config's `tokenizer`.

**Patch 0017** (`patches/0017-kquant-planar-helper-kernel.patch`, kernels in `m10bench/kq_engine_kernels.inc`, test `m10bench/kq_bench.cu`):
the sliced planar M10 kernel for K-quant experts. `STRATA_REMOTE_Q8P=1` now picks the form from the experts' type (needs `STRATA_REMOTE_Q8S`;
no un-layout kernel, so not with `STRATA_PREFILL_HELPER_SOURCE`):

| Form | Bits a weight on the die | One die, 3 experts / 5 entries, whole expert | Quarter slice | Used |
|---|---:|---:|---:|---|
| Q8_0 (patch 0006-0011) | 8 | ~194 us (q8p_bench) | - | Q8 |
| Q4_K packed (nibbles; scale and min per 32; the min term from block sums of the activations) | 4.3 | 198-200 us | 59 us | Q4 (default) |
| Q6_K packed (4-bit plane + 2-bit plane) | 6.6 | 320 us | 88 us | `STRATA_REMOTE_KQ6=packed` only |
| Q6_K as int8 (q - 32 stored as int8, Q6_K's own int8 scales per 16 and fp16 d per 256: exact) | 8.2 | 226 us | 73 us | Q6 (default) |

`kq_bench` checks every form against a double-precision reference built from ggml's dequantization (relative error ~5e-4, the q8_1 rounding
of the intermediates; a layout error gives ~1). Finding: **packed Q4 at half the bytes is no faster than Q8** and joining two bit planes for Q6
is 1.65x slower, so at decode's launch shape (about 1.7 entries per expert) a helper launch is NOT memory-bound; it is bound by instructions
per weight. This corrects the "memory-bound" reading of the keep-warm batch (`s4-04`): what that batch showed is only that clock is not a lever.

Bug found by the first engine run (kept in the ledger as two error rows per batch in `s5-01` and `s5-01b`): the slot fill passed Q8_0's
`up_off`/`down_off` to the re-layout for every type, so Q6/Q4 slots were read from the wrong offsets -> non-finite logits. `kq_bench` could
not see it because it calls the re-layout with the right offsets. Fixed in the patch (`lay.fmt[layer]` types).

**Results** (decode = mean of three; `s5-01`/`s5-01c` screen, `s5-02` full, `s5-03` xl; stock control = release engine, Q8, MTP):

| Measure | Stock Q8 | Q8 2070 | Q8 +M10 | Q6 2070 | Q6 +M10 | Q4 2070 | Q4 +M10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Short decode, screen | 53.3-55.9 | 71.0 | 108.8 / 109.3 | 84.8 | 109.7 | 106.8 | **125.6** |
| Short decode, full / xl batch | 55.6 / 56.3 | 71.8 / 70.8 | 108.6 / 105.5 | 87.7 / 87.2 | 108.9 / 106.2 | 107.9 / 104.0 | 124.8 / 118.0 |
| 2070 expert slots (65K ctx) | 717 | 958 | 938 | 1231 | 1212 | 1818 | 1798 |
| Experts per M10 die (slices) | - | - | 9263 (7.21 GiB) | - | 9028 (7.09 GiB) | - | 8442 (3.61 GiB) |
| 8K prompt read, tok/s | 800 | 913 (screen) / 1229 | 1237 | 1409 | 1401 | 1549 | 1543 |
| 63K cold read, tok/s (s) | 861 (73.7) | 1249 (50.8) | 1246 (50.9) | 1346 (47.1) | 1347 (47.1) | 1488 (42.6) | 1488 (42.6) |
| Decode after 63K | 61.6 | 78.5 | 105.5 | 83.6 | 101.7 | 103.3 | 114.4 |
| 200K cold read, tok/s (s) | 755 (265.1) | 1085 (184.6) | 1076 (186.0) | 1251 (160.1) | 1250 (160.2) | 1366 (146.5) | 1366 (146.6) |
| Decode after 200K | 61.1 | 73.5 | 102.8 | 85.7 | 102.0 | 99.2 | 108.5 |
| 384-token continuation at 63K / 200K | 62.1 / 58.7 | 61.4 / 64.8 | 88.7 / 94.2 | 72.3 / 72.7 | 92.8 / 91.3 | 83.8 / 99.2 | 86.9 / 97.9 |
| Tool test, s (63K / 200K batch) | 15.5 / 15.3 | 10.8 / 12.5 | 9.6 / 10.6 | 9.2 / 11.1 | 8.8 / 10.0 | 8.8 / 10.2 | 8.5 / 9.7 |

(The Q8 2070-only 8K read of 913 in the screen batch against 1229/1222 in the two later
batches is unexplained and worth one repeat.)

Reading:
- **The lower the quant, the more the 2070 does alone and the less the M10s add:** M10 gain on short decode +53% (Q8), +29% (Q6), +18% (Q4);
  after a 200K prompt +40%, +19%, +9%.
- **Q4 on the 2070 alone (104-108) is level with Q8 on the 2070 + four M10s (105-109).**
- **Q6 + M10 = Q8 + M10 on decode:** with the M10s in, decode is set by the helper launches, and the Q6 kernel is no faster than the Q8 one.
- **Prompt reading never needed the M10s:** on Q8 the 2070-only recipe with the CPU share and BF16_TC reads 63K and 200K as fast as the
  M10 recipe (50.8 s vs 50.9 s; 184.6 s vs 186.0 s). The "prefill 808 -> 1233" step in the SUMMARY belongs to the CPU/2070 settings.
  Lower quants read faster: 63K in 47.1 s (Q6) and 42.6 s (Q4), 200K in 160 s and 147 s.
- Quality is NOT measured here beyond the 10 SQL checks, the follow-up and the tool test; all pass at every quant. Strata's own table gives
  UD-Q4_K_XL top-1 0.977 / KL 0.015 against BF16; nothing comparable was measured for ggml-org's Q4_K_M.

## Step 5b (2026-12-10): concurrency - several requests at once, 2070 alone against 2070 + M10s, three quants

User request: measure throughput under concurrency. Batches `s5-04` (Q8, 4 slots), `s5-05` (Q6/Q4, 4 slots), `s5-07` (2 slots), `s5-06` (8 slots).
New runner tier `conc` (`tools/strata-ab.py`) and client `tools/strata-conc.py`: the engine is started with `"parallel": N` (Strata's `--batch N`),
the 8K SQL case runs first (10 checks), then waves of c different coding prompts sent at the same moment (256 new tokens each, two rounds);
**total tok/s = all generated tokens / wall time of the wave**. Last, one wave of N 8K SQL prompts. Workbook tab "Concurrency".

| Recipe, quant | Slots | 2070 expert slots | Total tok/s: 1 / 2 / 4 at once | Each request at the top level | 8K read, one request | N 8K prompts at once |
|---|---:|---:|---|---:|---:|---:|
| Stock engine, Q8 (no slots) | 1 | 717 | 52-53 | 52 | 801 | 12.0 s (one) |
| 2070 alone, Q8 | 2 | 700 | 60.0 / 57.3 | 29.3 | 272 | 63.9 s |
| 2070 alone, Q8 | 4 | 482 | 57.5 / 54.0 / 54.4 | 13.8 | 267 | 131.5 s |
| 2070 + M10, Q8 | 4 | 461 | 90.2 / 88.8 / 89.2 | 22.5 | 266 | 128.6 s |
| 2070 alone, Q6 | 2 | - | 70.8 / 69.4 | 35.1 | 892 | 21.8 s |
| 2070 + M10, Q6 | 2 | - | 92.4 / 92.8 | 46.7 | 892 | 21.1 s |
| 2070 alone, Q6 | 4 | - | 66.5 / 62.0 / 64.1 | 16.1 | 334 | 105.6 s |
| 2070 + M10, Q6 | 4 | - | 92.7 / 90.1 / 88.3 | 22.4 | 334 | 104.7 s |
| 2070 alone, Q4 | 2 | - | 91.4 / 83.5 (SQL 0/10) | 44.0 | 1538 | 14.1 s |
| 2070 + M10, Q4 | 2 | - | 105.0 / 100.1 (SQL 0/10) | 51.8 | 1542 | 13.8 s |
| 2070 alone, Q4 | 4 | - | 85.0 / 77.8 / 80.2 | 20.3 | 666 | 55.8 s |
| 2070 + M10, Q4 | 4 | - | 99.1 / 95.5 / 96.2 | 24.4 | 664 | 55.0 s |

(2070 slot counts of the later rows were cut from the ledger's evidence lines; the runner now keeps the start-up lines. They are in each run's `engine.log`.)

Findings:
- **Total throughput does not rise with the number of requests, on either setup, at any quant.** A step ("window") carries at most 8 token rows
  (`STRATA_VERIFY_MAX_T`, a build option: 8, 12 or 16; NVIDIA default 8). One stream fills them with DFlash2 drafts (about 6 accepted); with N
  streams the same rows are shared (each slot's token plus spare-row drafts). Engine log, Q8 + M10, 4 slots: 6.0 rows in 64 ms, 7.4 rows in 76 ms
  = about 12 ms + 8.6 ms per row, of which ~27 ms waits for the 2070, ~24 ms for the expert pool/helpers, 8-16 ms "emit".
  So rows per second are nearly flat in the row count; the 2070 and the helpers each sit idle about half of every step.
- **The M10 gain holds under load:** 4 at once, +64% (Q8), +38% (Q6), +20% (Q4) - the same order as for one stream.
- **Slots cost the single stream:** every slot session takes 0.33 GiB of the 2070 (65K context, `--kv-resident 16384`): Q8 keeps 482 of 958 expert
  slots at 4 slots, and one stream falls from 71 to 57.5 (2070 alone) and 109 to 90 (with M10s).
- **Prompt reading collapses with slots** because the engine shrinks the prompt chunk to fit the smaller expert cache ("prompt chunk 4096 -> 512"):
  Q8 8K read 1230 -> 266-272 tok/s; Q6 892 (2 slots) / 334 (4); Q4 unaffected at 2 slots (1540), 665 at 4.
- **Eight slots do not start on the 8 GB 2070** at this context (all six runs of `s5-06` stopped while loading: prompt buffers or the verify arena did not fit).
- **Helper fill bug with fewer 2070 slots (Q8):** `auto` lets die 1 take what it can hold (9260); die 2 has a little less free memory and refuses the
  same list ("slots leave less than 512 MiB free"). Seen at 2 and 8 slots. Workaround: an explicit count (`--expert-cache-deviceN 9200`).
- The M10s work with batch slots and per-slot DFlash2 drafters without changes (Strata's notes: never run with helper caches).
- **QUALITY WARNING, Q4:** with 2 slots the Q4 trunk answered the 8K SQL prompt with a wrong query (MySQL `SUBSTRING_INDEX` on invented columns):
  0 of 10 checks, on both recipes; 10/10 with 1 and with 4 slots. The starts differ in the prompt chunk (rounding order while reading). One greedy
  answer on one prompt, but it means the 10 checks at one configuration overstate Q4 (ggml-org Q4_K_M) here. Batch `s6-02` measures this per quant.

## Step 6 (2026-12-10): concurrency optimisation, answer robustness, Basalt review, float kernels, die headroom

Batches `s6-01` .. `s6-09` (queue files of the same names; every hypothesis and expectation was written into the workbook's "Planned" tab before the run).
Build `b50w16` = b50 with `-DSTRATA_WINDOW_MAX_T=16` (`build/build-w16.sh`). Saved binaries: `strata-b50-final5-kq` (patches 0001-0017), `strata-b50-final6-p0018`.

### 6.1 Answer robustness (`s6-02`): hypothesis rejected
Q8, Q6 and Q4 on the 2070-only recipe with the prompt chunk forced to 512 / 1024 / 2048: **10/10 SQL checks in all nine runs**. So the prompt chunk alone does not
explain the Q4 failure of `s5-07` (0/10 with two request slots on both recipes). That failure stands as observed and is unexplained; Q4 speed rows are speed only.

### 6.2 Concurrency, settings only (`s6-01`, `s6-03`; total tok/s, 1 request / all slots busy; all 10/10)
| Row | Q8 + M10 | Q4 + M10 |
|---|---|---|
| 4 slots, as first measured (s5-04/05) | 90.2 / 89.2 | 99.1 / 96.2 |
| 4 slots, slot drafts off (`STRATA_BATCH_DF2=0`) | 90.0 / **102.6** | 101.7 / **115.2** |
| 4 slots, `--kv-resident 4096` | 95.7 / 91.5 | 103.4 / 98.5 |
| 4 slots, drafts off, `--max-context 16384` | 92.9 / 109.5 | - |
| 4 slots, drafts off, opt-in switches (`STRATA_QSA_SLOTS`, `_BATCH_SELF_COMMIT`, `_SLOT_COPY_DIRECT`, `_SLOT_COPY_BATCHSYNC`) | 90.0 / 102.7 | - |
| 4 slots, slot drafts on at `--draft-conf 0.8` | 86.0 / 86.6 | - |
| 8 slots, `--kv-resident 4096`, 8-row build | 89.9 / 105.3 | 98.3 / 115.7 |
| 8 slots, `--kv-resident 4096`, 16-row build | 94.8 / 106.0 | 97.2 / 115.5 |
| 8 slots, 16-row build, kv 4096, drafts off | 88.7 / 112.0 | - |
| 2 slots, M10 fill capped at 9200 (rerun of the s5-07 failure) | 93.6 / 89.4 | - |
| 2070 alone, Q8, 4 slots, drafts off | 56.6 / 58.1 | - |

- **Slot drafts off is the one settings gain under load: +15% (Q8) and +20% (Q4) at 4 at once.** The opposite of my expectation.
- **16-row steps give nothing** (106.0 vs 105.3; 115.5 vs 115.7): step time is linear in rows. One stream on the 16-row build is unchanged (90.4 in the wave).
- Eight slots need `--kv-resident 4096` to start at 65K context; with the default they fail at any quant and on either build.
- `--kv-resident 4096` and the opt-in switches do not help; a higher draft threshold is worse than either extreme.
- Prompt reading with slots stays at ~265-270 tok/s on Q8 in every row (chunk 512): the slot sessions' VRAM, not the K/V window, is what shrinks the cache.
- **A plain queue is nearly as good as slots for throughput:** `s6-04` (batching silently off, see 6.3) served 4 queued requests at 87-97 tok/s total
  with the full expert cache, full-speed single stream and full-speed prompt reading (1233 tok/s). Slots buy fairness (nobody waits for a whole answer), not total.

### 6.3 Overlapped steps on ONE 2070 (patch 0018, `patches/0018-same-card-real-stage.patch`)
Idea: a serial step leaves the 2070 and the helpers each idle about half the time; Strata pipelines slot groups through the stages of a layer split, so put both
stages on the same card. `--layer-split 20 --split-device 0 --batch-groups 2` alone does NOT do it: the engine logs `--batch 4 is off: it needs each stage of a
layer split on its own GPU` and queues the requests (`s6-04`; `s6-03` first failed on conversation parking, needs `--conversation-cache-mib 0`).
Patch 0018: `STRATA_SPLIT_SAME_REAL=1` makes the second stage a real `GpuStage` on CUDA0 (and skips the helper preflight that refuses the primary device).
What each probe hit, in order: the split's memory walk wants 6.5 GiB on the "second card" (`STRATA_SPILL_OFF=1`); helper preflight on CUDA0 (patched);
stage 0's automatic expert cache takes the whole card (`--expert-cache N`); each stage allocates its own prompt path (smaller context, reserve, `--prefill 512`).
Working recipe (`s6-08`): final M10 recipe + `"parallel": 4`, `STRATA_BATCH_DF2=0`, `--layer-split 20 --split-device 0 --batch-groups 2 --conversation-cache-mib 0`,
`STRATA_SPLIT_SAME_REAL=1 STRATA_SPILL_OFF=1`, `--expert-cache 150 --max-context 16384 --vram-reserve-mib 900 --prefill 512`. Engine: `strata batch (pipelined, 2 groups of 2)`.

| Row (4 slots) | 2070 expert slots (stage 0 + 1) | 1 / 2 / 4 at once | 8K read | SQL |
|---|---|---|---:|---|
| Q8 + M10, overlapped (`s6-08`) | 150 + 222 | 83.4 / 83.0 / **116.3** | 296 | 10/10 |
| Q8 + M10, overlapped, stage-0 cache 80 | 80 + ~290 | 85.2 / 82.1 / 113.3 | 296 | 10/10 |
| Q4 + M10, overlapped (`s6-09`) | 150 + 246 | 94.9 / 88.5 / **125.0** | 541 | 10/10 |
| Q8 / Q4, 8 slots overlapped | - | failed: no room for stage 1's expert cache | | |
| for comparison: serial, drafts off, 16K ctx (Q8) / 65K (Q4) | 636 / - | 92.9 / - / 109.5 and 101.7 / - / 115.2 | 271 / 1226 | 10/10 |

- **Best 4-at-once totals so far: 116.3 (Q8) and 125.0 (Q4), +6% and +8.5% over the best serial rows, with the 2070 holding only ~370-400 experts.**
- Costs in this first form: one stream 83-95 (pipelined groups carry no drafts and the cache is small), two at once no better than one, prompt reading 296-541 tok/s,
  `--adapt-async` off on a split. Open work for patch 0018: one shared prompt path and one expert cache for both stages (they are the same card), which frees
  ~1.5 GiB; then eight slots (two groups of four) and the 65K context.

### 6.4 Basalt (jesdga95/basalt, MIT, a Strata fork for NVIDIA Blackwell only) - what applies
Docs read 2026-12-10 (`docs/architecture/batching.md`, `continuous.md`, `configuration/gpus.md`, `adaptive.md`, `precision/qwen4-35b-a3b.md`, changelogs 0.7.0-0.7.2).
Nothing runs on sm_75/sm_50. Useful statements: batching is "close to free" with experts on the card and "close to linear in its slots" with experts in RAM (our
measurement exactly); slots share one KV pool so "single-stream context never shrinks for slots" and a prompt "borrows no expert slots" (our slots cost 0.25-0.33 GiB
each and collapse prompt reading: an engine change to make here); every live slot gets a row before any draft row and drafts are kept by measured tokens/ms
(matches drafts-off winning here); two chains of windows on a two-card split (our patch 0018 does this on one card); Qwen4 on an RTX 5090: 918 tok/s at 1 request,
5,220 at 32 (everything in VRAM). Quality there is measured as KLD / top-1 against BF16 over ~200K rows (Q8_0 pack 0.0345 / 95.7%, NVFP4 0.072 / 93.7%;
8-bit vs 16-bit activations 0.0713 vs 0.0708: no difference). We have no such measure for Q6/Q4 yet. (goodmai/basalt is an unrelated Apple MLX project.)

### 6.5 Float weights on the M10s (`m10bench/fl_bench.cu`, `fl_bench.out`): slower - closed
User question: the dies have spare room at lower quants, store experts in the card's native float format. One die, same kernel shape, no quantization:
| Stored as | 3 experts / 5 entries, whole | quarter slice | read rate |
|---|---:|---:|---:|
| Q4_K packed (kq 4) | 200 us | 59 us | - |
| Q6_K as int8 (kq 60) | 226 us | 73 us | - |
| fp16 | 415 us | 140 us | 46 GB/s |
| fp32 | 581 us | 162 us | 65 GB/s (the die's memory limit) |
fp32 is memory-bound, fp16 pays the conversion; both are 2-3x slower than the integer forms. Space would also allow only ~3,500 of the M10s' experts at fp16 on Q4.

### 6.6 Does a die have parallel headroom? (`m10bench/kq_streams.cu`, `kq_streams.out`)
Two quarter-slice launches at once on two streams against the same two back to back, one die:
3 experts / 5 entries 0.72x (Q4) and 0.73x (Q6); 8 / 12: 0.78x; 24 / 40: 0.94x / 0.93x. So a SMALL launch leaves ~25% of a die unused (its gate/up and down kernels
run one after the other and do not fill five SMs), while a launch of decode's real size (5-8 rows x 8 experts) is within ~6% of saturated. Overlapped groups (6.3)
put two launches on a die at once and collect this for free; splitting one launch over two streams is worth at most ~6% at real sizes.

## Step 7 (2026-12-10): overlap patch continued, single-stream overlap, two streams at 63K, research backlog

Batches `s7-01` .. `s7-07`. Client `tools/strata-conc.py` gained a long-context wave (`long_wave` in a queue entry): N conversations, each its own copy of a long prompt,
sent together (256 new tokens), then a follow-up on each, again together.

### 7.1 Overlapped slot groups on one 2070 (patch 0018), what limits it
- A stage lends prompt buffers only if its cache keeps 128 slots beyond the loan (512-token chunk: 118 + 128 = 246 slots a stage); the later stage's cache is sized by
  `--vram-reserve-later-mib` (300 here), stage 0's by `--expert-cache N`. With both lending (280 + 280 slots) four overlapped requests gave 115.1 - the same as with
  150 + 222 or 80 + 290 slots. **The 2070's cache size does not matter in overlapped mode; rows per chain do.**
- Two chains do not slow each other: 2 groups of 2 rows ran 115-123 rows/s where one serial 2-row step gives ~69.
- Eight slots (two chains of four) need 16 slot-sessions: dropped the drafter (`"drafting": "off"`; pipelined groups carry no drafts) and shrank sessions
  (`--kv-resident 2048`, `--max-context 16384` or 8192: 0.06-0.07 GiB a session instead of 0.13-0.17).

| Row (all + M10, overlapped, no drafter) | 1 / 4 / 8 at once | 8K read | SQL |
|---|---|---:|---|
| Q8, 4 slots, 16K ctx (`s7-03`) | 48.5 / 109.6 / - | 298 | 10/10 |
| Q8, 8 slots, 8K ctx (`s7-04`) | 48.1 / 106.8 / **131.1** | - | not run (context shorter than the SQL prompt; row logged as error) |
| Q8, 8 slots, 16K ctx, kv 2048 (`s7-05`) | 49.1 / - / **129.3** | 167 | 10/10 |
| Q4, 8 slots, 16K ctx, kv 2048, stage-0 cache 450 (`s7-05`) | 56.8 / - / **142.5** | 534 | 10/10 |
| Q8, 16 slots | did not fit (stage 1 cache 80 slots, cannot lend) | | |

**First totals above the best single stream: +19% on Q8 (129 vs 109), +14% on Q4 (143 vs 125).** Price: 16K context, one request alone at 49-57 tok/s, slow prompt
reading (eight 8K prompts at once: 349 s on Q8, 114 s on Q4). A throughput configuration, not a usable one.

### 7.2 Single-stream overlap (`s7-06`, 2070 alone, Q8, MTP depth 3, b50)
| Row | Decode | 8K read |
|---|---:|---:|
| b50, MTP, no split | 59.1 | 1210 |
| same-card split (patch 0018), no pipeline | 51.3 | 362 |
| + `--pipeline-windows 2` | 45.5 | 360 |
| + `--pipeline-windows 1` | 52.9 | 350 |
Slower: on the 2070 alone both overlapped windows share the CPU pool, and the engine notes the draft layer must sit on the first stage (with `draft_vocab.bin`) for the
pipeline to pay. With helper GPUs the engine refuses the mode (also with `--adapt-async`). Not tested with the M10s: backlog B12.

### 7.3 Two streams, 63K context each (`s7-07`; 65,536 context, two slots unless noted)
"First" = both 63K prompts sent together (reads are admitted one after the other; the first conversation decodes while the second is read). "Follow-up" = a second turn
on both at once, 128 tokens, prompt cached.
| Row | Both prompts read (wall) | Read tok/s | Follow-up: decode per stream, wall for both | SQL (one request) |
|---|---:|---:|---|---|
| Q8 + M10, 2 slots | 443 s | 288 | 30-38 tok/s, 5.0 s | 10/10 |
| Q8 + M10, 2 slots, slot drafts off | 440 s | 290 | 33-42, 4.0 s | 10/10 |
| **Q8 + M10, no slots (queue + conversation parking)** | **105 s** | 1240 | 70-80 one after the other, 4.4 s | 10/10 |
| Q6 + M10, 2 slots | 150 s | 860 | 34-41, 4.5 s | 10/10 |
| Q4 + M10, 2 slots | 89 s | 1460 | 35-43, 4.0 s | **0/10** |
| Q4 + M10, 2 slots, slot drafts off | 90 s | 1450 | 37-46, 3.7 s | 10/10 |
| Q4, 2070 alone, 2 slots | 90 s | 1450 | 30-37, 4.9 s | **0/10** |
- At 63K context with both streams busy each gets 30-46 tok/s (about 70-85 total), at every quant.
- While the second prompt is read, the first conversation's decode crawls (14-27 tok/s over its 256 tokens): backlog B11 (prompt beside decode).
- **On Q8 the plain queue beats two slots on every figure**: prompts read 4x faster and the follow-ups finish as fast, because conversation parking restores each
  conversation's cache (both follow-ups reported ~63.5K cached tokens). Slots only pay on Q8 if their memory cost is removed (B10) or the 2070's cache can shrink for free (B02).
- **The Q4 0/10 is tied to slot drafts at two slots:** Q4 with 2 slots and DFlash2 slot drafters fails the SQL case on both recipes, three times now (s5-07 twice, here twice);
  with `STRATA_BATCH_DF2=0` it passes, and Q8/Q6 pass with the drafters on. So it is the two-slot drafting path on Q4, not Q4 as such (still to be pinned down).
- Not yet run: 200K context per stream.

### 7.4 Research review (ExpertFlow, S2-MoE, EasyBalance, GPU-NDP scheduling) -> `queues/backlog-01-research-ideas.json` (workbook tab "Planned", B01-B14)
Checked against the papers: ExpertFlow's grouping step alone is 1.03-1.17x (Switch models; the rest is predictive caching); S2-MoE's large factors are against SSD-thrashing
baselines and its verification gating is lossy; EasyBalance's "40% less idle" is ~4.5% end to end over micro-batching (prefill, 8 big GPUs); GPU-NDP is simulation and most of
its gain is the tensor-parallel expert split we already have (sliced experts). Transferable and not yet tested here: per-quant draft settings (B01), balancing the 2070's
expert share against the helpers (B02), overlap between concurrent conversations' experts (B03, measurement), a stream per chain on each die (B04), more than two chains (B05),
prompt-pass hot table (B06), measured draft-length controller (B07), plus our own B10-B14.

## Step 8 (2026-12-10): running out the backlog (B01-B14 of `queues/backlog-01-research-ideas.json`)

### 8.1 B02 - the 2070's expert cache with the M10s present (`s8-01`, single stream, screen tier, all 10/10)
| 2070 expert slots | Q8 + M10 decode | Q4 + M10 decode |
|---:|---:|---:|
| 64 | 95.5 | 93.3 |
| 200 | 99.8 | 98.4 |
| 500 | 100.9 | 103.9 |
| auto (938 / 1798) | 108.8 | 125.6 |
The hit path earns its time for ONE stream: every expert the 2070 holds is faster than the same expert on the M10s (Q4: -26% from 1798 to 64 slots). So the GPU-NDP
"do not maximise the main GPU's share" rule does not apply to a single stream here, and slots cannot be made free by shrinking the cache. (In overlapped mode the cache
size did not matter - there the chains wait on each other, not on the cache.) Q8 rows had the M10 fill capped at 9200, so ~800 cold experts sat on the CPU.

### 8.2 B01 - draft settings per quant (`s8-01`): no better optimum
Q4 + M10 (reference 125.6 at conf 0.35 / window 8): conf 0.25 122.2, 0.5 126.2, 0.8 118.6; window 6 117.2. Q6 + M10 (109.7): conf 0.25 107.6, 0.5 109.3.
Q4 on the 2070 alone (106.8 at the server defaults): conf 0.35 / 8 106.5, conf 0.5 / 8 108.8. All within noise of the current settings or worse: 0.35-0.5 / 8 stays.

### 8.3 B03 - expert overlap between conversations (`b03_overlap.py` on the 47 routing traces, `b03_overlap.out`): closed
Shared fraction per layer = 1 - distinct / total expert uses:
| Rows | Same conversation (consecutive tokens) | Different conversations (one row each) | Maximum possible |
|---:|---:|---:|---:|
| 2 | 0.221 | 0.029 | 0.500 |
| 4 | 0.392 | 0.078 | 0.750 |
| 8 | 0.531 | 0.168 | 0.875 |
Splitting 4 or 8 conversations into two groups: the best split needs 0.986x / 0.971x the distinct expert uses of an average split (worst 1.010x / 1.018x).
Request grouping by routing (ExpertFlow) is worth 1-3% here. The same table explains why one stream ties with many: eight rows of ONE conversation share 53% of
their experts (a window of drafts is cheap), eight rows of eight conversations share 17%.

### 8.4 B06 - cache seeded from the prompt pass: already the engine's behaviour, closed
Engine logs of `s5-02`: the 2070's hit rate is HIGHEST on the answer right after a 63K prompt (2070 alone: Q8 64.1% against 48.6-57.2% on the short prompts; Q4 79.4%
against 65-72%; with M10s 94.5% / 96.7%). The adaptive tier already follows the prompt's routing while it is read.

### 8.5 Correction to 6.3 / 7.1 (how the overlapped chains use the helpers)
`drive_pool_split_impl` gives every stage the SAME base drive (helpers included) and the expert phase runs on the one GPU host-callback thread, so both chains use
the M10s, one chain's expert phase at a time, while the other chain is on the 2070. B04 as written ("a stream per chain on each die") therefore needs a second
callback thread and per-chain helper state, not just a stream; with two chains each resource is still idle while both chains happen to want the same one, which is
what more chains (B05) address.

### 8.6 Two streams at 200K context each (`s8-02`, 204,800 context, base `base-200k.json`, with M10s; all 10/10 SQL)
| Row | Both 200K prompts read (wall) | Read tok/s | Follow-up: decode per stream | Follow-up: both done in | Cached on follow-up |
|---|---:|---:|---|---:|---|
| Q4, 2 slots, slot drafts off | 379 s | 1070 | 32 / 45 (together) | 5.4 s | 200K / 200K |
| **Q4, no slots (queue + parking)** | **296 s** | 1360 | 86 / 88 (one after the other) | 4.7 s | 200K / 200K |
| Q8, no slots (queue + parking) | 375 s | 1075 | 72 / 67 | 5.6 s | 200K / 200K |
| Q6, 2 slots, slot drafts off | 1277 s | 315 | 40 / 30 | 4.8 s | 200K / 200K |
- Two 200K conversations fit and stay cached in every row; two slot sessions at 204,800 load on Q4 and Q6.
- The queue beats two slots at 200K as at 63K: faster reads, full-speed answers, follow-ups done sooner. With slots the first answer crawls (15-16 tok/s) while the second
  prompt is read, and Q6's read chunk collapses (315 tok/s).
- Usable two-conversation setup today: NO slots; 67-88 tok/s per answer at 200K context.

### 8.7 B13 - quality probe (`tools/strata-probe.py`; batches `s8-03`, `s8-05`)
48 prompts of the routing corpus, greedy, 48 tokens, top-20 log-probabilities; a run is compared with the reference (Q8, 2070 alone, best recipe) token by token while
both have produced the same tokens. Flip = the other run's top token differs (the answer stops there). KL over the reference's top-20 plus a rest bucket.
| Configuration (against Q8 2070 alone) | Positions | Flip rate | Mean KL | Identical answers (of 48) |
|---|---:|---:|---:|---:|
| same configuration again | 2304 | 0 | 0 | 48 |
| Q8, 2070 alone, expert cache 500 | 1375 | 2.5% | 0.020 | 13 |
| Q8, 2070 alone, expert cache 200 | 1439 | 2.2% | 0.010 | 16 |
| Q8, 2070 alone, default prompt-read path (no BF16_TC / CPU share) | 1300 | 2.8% | 0.011 | 12 |
| Q8, stock release engine, MTP | 1302 | 2.7% | 0.011 | 13 |
| Q8 + M10, Strata's generic helper kernel | 1352 | 2.6% | 0.014 | 13 |
| **Q8 + M10, our planar kernel (final recipe)** | 1301 | 2.5% | 0.012 | 15 |
| Q6, 2070 alone | 1118 | 3.6% | 0.018 | 8 |
| Q6 + M10 (patch 0017) | 1180 | 3.1% | 0.019 | 11 |
| Q4, 2070 alone | 795 | 5.4% | 0.047 | 5 |
| Q4 + M10 (patch 0017) | 875 | 4.7% | 0.044 | 7 |
- The engine is deterministic for a fixed configuration, but **any change of where or how experts are computed moves greedy answers by 2.2-2.8% flips / KL 0.010-0.020**
  on the same Q8 weights (cache size, prompt path, engine build, helper kernel). That is the floor of this probe.
- **The M10 kernels are inside that floor** (planar vs generic helper kernel: 3.0% / 0.013 between themselves; Q6 and Q4 with M10s against their own 2070-only runs: 3.1% / 0.015 and 3.6% / 0.016).
- **Q6 is barely above the floor; Q4 is clearly outside it** (about 2x the flips and 2.5-4x the KL). Not Basalt's KLD suite: no teacher forcing and no BF16 reference.

### 8.8 The Q4 two-slot wrong answer (`s8-04`): deterministic, and tied to one arrangement
Q4 + M10, "parallel": 2, DFlash2 slot drafters, async adaptive tier, automatic cache: 0/10 on the 8K SQL case, every time (5 runs over three batches; also on the 2070 alone).
It passes (10/10) with any ONE change: slot drafters off, three slots, `--expert-cache 1000`, or `--adapt-async 0`; `--draft-conf 0.8` still fails. Each passing change alters
which experts are computed where, so this is one arrangement in which Q4's greedy answer to this prompt lands on a wrong query (MySQL syntax, invented columns) - consistent
with 8.7 (Q4's answers move twice as easily). Q8 and Q6 have not failed the SQL case in any configuration of this program. Not shown to be an engine bug; not excluded either.

### 8.9 B05 - more than two overlapped chains (`s8-06`, `s8-07`, `s8-08`; patch 0018 gained several same-card stages and `STRATA_STAGE_CACHE_SLOTS`)
- Q8 + M10, three chains of two rows (`--layer-split 13,27 --split-device 0,0 --batch-groups 3`, 6 slots, stage caches 260 each): **119.2** at 6 at once
  (engine 119-124 rows/s), against 115 for two chains of two and 129 for two chains of four. A third chain adds almost nothing; rows per chain do.
  Reading: every chain pass costs a fixed ~12 ms of the one expert thread (40 helper round trips) plus ~3 ms a row.
- Q4 with three or four chains, and sixteen slots as two chains of eight (16K context): do not fit on the 8 GB card (stage sessions + 2-4 caches of the 246+ slots a
  prompt loan needs + 16-36 slot sessions).

### 8.10 B11 - decode share while a prompt is read (`s8-09`; Q4 + M10, two slots, drafts off, two 63K conversations sent together)
Strata already has the user's idea as a setting on one card, and it works with the M10s: `STRATA_BATCH_DECODE_SHARE` (default 0.5) = the busy slots decode between
the prompt's chunks for that fraction of the chunk's time.
| Share | Running answer's decode while the other 63K prompt is read | That answer done after | Both prompts + both answers (wall) |
|---:|---:|---:|---:|
| 0.1 | 5.2 tok/s | 63.4 s | 89.2 s |
| 0.5 (default) | 14.6 | 50.2 s | 89.4 s |
| 1.0 | 22.7 | 47.6 s | 89.6 s |
| 2.0 | 22.7 (the 256 tokens finished) | 47.7 s | 89.7 s |
A higher share makes the running answer responsive at almost no cost to the total (+0.4 s of 89 s): **use 1.0 or more with slots.** (Not available in the
overlapped/pipelined mode, where `STRATA_PIPED_READ_PIECE` / `STRATA_PIPED_CONCURRENT` are the counterparts; not tested.)

### 8.11 B12 - single-stream overlap with the M10s (`s8-11`, `s8-12`; patch 0019 `STRATA_PW_WITH_HELPERS=1`, MTP depth 3, Q8, `--adapt-async 0`)
| Row | Decode | 8K read |
|---|---:|---:|
| Q8 + M10, MTP, no split | 74.4 | 1223 |
| + same-card split (patch 0018), no pipelined windows | 76.2 | 361 |
| + `--pipeline-windows 2` (draft layer on the last stage) | 64.7 | 353 |
| + `--pipeline-windows 2`, draft layer on stage 0 (`STRATA_MTP_STAGE0=1`, `draft_vocab.bin` in the MTP folder) | 72.7 | 314 |
| 2070 alone, pipeline + draft layer on stage 0 | 48.4 (unsplit 59.1) | 322 |
The mode runs with helper GPUs once the guard is lifted (10/10 SQL), but one stream does not gain: 72.7 against 76.2 without the pipelined windows, and the MTP
drafter is far behind DFlash2 (109) to begin with. A hand-written `--mtp-draft-vocab` is dropped by the server; the folder copy plus the env switch is what works.
**Closed: single-stream overlap does not pay on this machine.**

### 8.12 Sixteen overlapped slots (`s8-08`, `s8-10`): do not fit on the 8 GB card
Q4, two chains of eight: at 16K context 32 slot sessions take 2.3 GiB and stage 1 keeps 118 cache slots (cannot lend a prompt loan); at 8K context,
`--kv-resident 1024`, 256-token chunk, caches 230 + 230 the loan needs 148 + 128 slots and still does not fit. The overlapped route tops out at eight slots here
(129 on Q8, 143 on Q4); more rows per chain needs a larger main card.

### 8.13 B07 as an engine rule - slot drafts only while few slots are busy (patch 0020, `STRATA_BATCH_DF2_MAX_BUSY=N`; `s8-13`, four slots, total tok/s)
| Row | 1 at once | 2 | 3 | 4 |
|---|---:|---:|---:|---:|
| Q8 + M10, slot drafts always (s5-04) | 90.2 | 88.8 | - | 89.2 |
| Q8 + M10, slot drafts off (s6-01, s8-13) | 90.0 | 83.2 (2 slots, s7-07) | 93.8 | 102.6 / 103.2 |
| **Q8 + M10, `STRATA_BATCH_DF2_MAX_BUSY=2`** | 90.5 | 87.4 | - | 98.3 |
| Q8 + M10, `..._MAX_BUSY=3` | 89.7 | - | 87.1 | 102.1 |
| **Q4 + M10, `..._MAX_BUSY=2`** | 99.0 | 93.4 | - | 113.3 |
Drafts help up to two busy slots and hurt from three (87.1 with against 93.8 without at 3), so N = 2 is the rule; one setting now gets within ~4% of the better
figure at every level without a restart (the slot drafters stay loaded, which is the remaining gap at 4).

### 8.14 B10 by settings, first try: a smaller on-card K/V window with slots (`s8-14`, 65,536 context, `--kv-resident 2048`, decode share 1.0, drafts up to 2 busy)
| Row | Slot session | 2070 expert slots | Prompt chunk | 8K read | Two 63K prompts read | Follow-up per stream | SQL |
|---|---:|---:|---:|---:|---:|---|---|
| Q8 + M10, 2 slots | 0.20 GiB (0.33 at 16384) | 816 | 1024 | 370 | 352 s (443 s before) | 37 / 31 | **7/10** |
| Q6 + M10, 2 slots | 0.20 GiB | - | 2048 | 1410 | 99 s (150 s before) | 38 / 32 | 10/10 |
| Q8 + M10, 4 slots | 0.20 GiB | - | 512 | 271 | 445 s | 35 / 31 | 10/10 |
| Q8 + M10, no slots, kv 2048 (control) | - | 977 | 2048 | 1238 | 104 s | 70 / 81 (one after the other) | 10/10 |
- The small window is free at 63K context without slots (control = the 16384 figures) and fixes Q6's reads; on Q8 it is not enough.
- **Why Q8 stays slow, from the log:** with slots on, a 1024-token chunk borrows 667 cache slots (2.08 GiB); without slots a 2048-token chunk borrows 284. The engine does
  not arm the CPU prompt share beside batch slots, so reads use the streamed walk with ~3x the buffers per token. `STRATA_PREFILL_CPU_SHARE_BATCH=1` is Strata's opt-in for
  that: batch `s8-15`.
- **First Q8 answer below 10/10 in this program:** Q8 + M10, 2 slots, kv 2048 gave 7/10 on the SQL case (a valid-looking query with FIRST_VALUE that fails 3 edge cases).
  The same settings with 4 slots or no slots pass. So Q8 is not immune to the arrangement effect of 8.7/8.8 - one configuration in roughly two hundred Q8 starts.

### 8.15 B10 solved by a setting: `STRATA_PREFILL_CPU_SHARE_BATCH=1` (`s8-15`; with decode share 1.0 and drafts up to 2 busy; 65,536 context; all 10/10)
| Row (+ M10) | 2070 expert slots | Prompt chunk / loan | 8K read (before) | Two 63K prompts read (before) | Short waves 1 / 2 / 4 |
|---|---:|---|---:|---:|---|
| Q8, 2 slots | 700 | 2048 / 284 slots | **1221** (272) | **108.6 s** (443 s) | 89.4 / 90.4 |
| Q8, 4 slots | 461 | 2048 / 284 | **1202** (267) | **109.6 s** | 93.1 / 91.3 / 100.8 |
| Q6, 2 slots | 902 | 2048 / 327 | 1282 (892) | 104.5 s (150 s) | 91.3 / 92.6 |
| Q4, 4 slots (drafts off) | 1004 | 2048 / 462 | 1366 (665) | 98.0 s | 100.1 / 90.8 / 111.9 |
With the CPU prompt share kept beside the slots, reads use the staged walk again (2048-token chunk, a small loan) and are as fast as without slots - also the second
prompt, read while the first answer decodes (1158-1226 tok/s on Q8). **The prompt-reading cost of slots is gone at every quant, without an engine change.**
What slots still cost: one stream runs at ~90 (Q8) / ~100 (Q4) instead of 109 / 125, because the slot sessions take expert-cache room (8.1).

**Slot recipe (use when answers must stream at the same time):** final M10 recipe + `"parallel": 2` (or 4), `STRATA_PREFILL_CPU_SHARE_BATCH=1`,
`STRATA_BATCH_DECODE_SHARE=1.0`, `STRATA_BATCH_DF2_MAX_BUSY=2` (patch 0020; on Q4 use `STRATA_BATCH_DF2=0`), Q8 M10 fill `--expert-cache-device1..4 9200`.
**Otherwise no slots:** the queue with conversation parking keeps full single-stream speed and both conversations' caches (7.3, 8.6).

### 8.16 Backlog status (`queues/backlog-01-research-ideas.json`)
| Item | Outcome |
|---|---|
| B01 draft settings per quant | no better optimum (8.2) |
| B02 2070 share cap | cache matters for one stream; not free (8.1) |
| B03 request grouping by routing | 1-3%: closed (8.3) |
| B04 two helper launches at once per die | NOT RUN: needs a second expert thread and per-chain helper state; ceiling ~6% at real launch sizes (6.6, 8.5) |
| B05 more than two chains | no gain; 3-4 chains / 16 slots do not fit on 8 GB (8.9, 8.12) |
| B06 prompt-pass hot table | the engine already does it (8.4) |
| B07 measured draft controller | done as a rule: patch 0020, drafts up to 2 busy slots (8.13) |
| B08 cost-aware draft admission | NOT RUN: needs a routing prediction for draft tokens; expected to collapse to the confidence threshold already tuned (B01) |
| B09 self-drafter with fewer experts | NOT RUN: a new drafter in the engine; each draft token would pay a full 2070 step; expected slower than DFlash2 |
| B10 slot memory / prompt reading | solved by `STRATA_PREFILL_CPU_SHARE_BATCH=1` (8.15) |
| B11 decode beside prompt reading | a setting: `STRATA_BATCH_DECODE_SHARE=1.0` (8.10) |
| B12 single-stream overlap with M10s | runs with patch 0019, does not pay (8.11) |
| B13 quality probe | built and run (8.7); floors established |
| B14 second M10 card | needs the hardware (patch 0013 ready, untested beyond four dies) |
| B15 task benchmark with checks | parked by the user |

### 8.17 The slot recipe at 200K context (`s8-16`; 204,800 context, two slots, two 200K conversations sent together; both 10/10)
| Row (+ M10) | Both 200K prompts read | Read tok/s | Running answer during the other read | Follow-up, both together | Cached |
|---|---:|---:|---:|---|---|
| Q8, recipe of 8.15 | 385 s (queue: 375 s) | 1043-1062 | 23.4 tok/s | 35.8 / 25.7 tok/s, 6.3 s | 200K / 200K |
| Q4, recipe, slot drafts off | 356 s (slots before: 379 s; queue: 296 s) | 1126-1148 | 17.9 | 43.4 / 31.3, 4.6 s | 200K / 200K |
Prompt reading with slots is now as fast as without at 200K as well. Decode under concurrency is unchanged: the total stays ~90-115 tok/s in every usable
configuration (one stream 109 / 125 without slots, 90-100 with slots enabled, two at once ~45 each, four ~25 each, two at 63K-200K context 26-45 each); only the
overlapped 8-slot setup exceeds it (129 / 143) at the price of context and single-request speed. Remaining decode levers are hardware: a larger main card, a second M10 card.

### 8.18 M10 share of prompt reading, revisited on Q6 / Q4 (`s8-17`, screen tier, all 10/10)
| Row | 8K read | Reference |
|---|---:|---:|
| Q4 + M10, `STRATA_PF_HELPER_FRAC=0.1` | 1550 | 1543 |
| Q4 + M10, 0.25 | 1535 | 1543 |
| Q4 + M10, 0.25 with CPU+M10 share 0.8 | 1532 | 1543 |
| Q6 + M10, 0.1 | 1405 | 1401 |
No gain on Q6 / Q4 either, as on Q8 (s3-13..15). The four dies together finish about 70-100K expert uses a second; a prompt needs 320 per token, so their ceiling is
~300 tok/s of a 1400-1550 tok/s read, and what they take they take from the CPU share, which does it as fast. The M10s' value is decode (single stream 71 -> 109 on Q8,
85 -> 110 on Q6, 107 -> 125 on Q4; +20-64% under concurrency), where the work arrives a few tokens at a time and the 2070's batch advantage does not apply.

## Step 9 (2026-12-10): dual-channel emulation - the M10s on a machine where the CPU route is weak

User request: test the M10s on a system with dual-channel memory. This box has eight DIMMs (DDR4-2933) and reads 70.5 GB/s with 15 threads (`m10bench/membw.c`).
The CPU supports memory-bandwidth allocation (resctrl MBA), so the engine's own memory traffic is capped while all 16 cores stay: runner key `"membw_cap": V`
(`tools/strata-ab.py`; V per L3 domain in 1/8 GB/s, four domains). Calibration with membw, 15 threads: V 96 -> 54 GB/s, 72 -> 38, 48 -> 25, 32 -> 16, 24 -> 12, 16 -> 8.
Setup (sudo): `mount -t resctrl resctrl /sys/fs/resctrl; mkdir /sys/fs/resctrl/dualch; chown homeai .../dualch/{tasks,schemata}`; removed again after the batches.
Limit of the emulation: only what the CPU threads read and write is throttled, not DMA to the GPUs (a real dual-channel machine would be slightly worse for streamed experts).
Batches `s9-01`, `s9-02`, screen tier, the two frozen recipes, all 10/10 SQL.

| Bandwidth (class) | Q8 2070 | Q8 + M10 | gain | Q6 2070 | Q6 + M10 | gain | Q4 2070 | Q4 + M10 | gain | 8K read Q8 / Q6 / Q4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 70.5 GB/s (this box) | 71.0 | 108.8 | +53% | 84.8 | 109.7 | +29% | 106.8 | 125.6 | +18% | 1230 / 1400 / 1545 |
| 38 (dual-channel DDR4-3200) | 63.2 | 109.2 | +73% | 82.1 | 109.6 | +34% | 108.4 | 125.3 | +16% | 1226 / 1399 / 1537 |
| 25 (slow dual-channel) | 51.6 | 103.3 | +100% | 65.3 | 107.7 | +65% | 93.3 | 124.3 | +33% | 1221 / 1399 / 1530 |
| 16 (single-channel DDR4 class) | 39.6 | 87.8 | +122% | - | - | - | 75.4 | 113.6 | +51% | 1001 / - / 1524 |
| 12 (stress case) | 34.1 | 74.6 | +119% | - | - | - | 68.3 | 100.3 | +47% | 835 / - / 1512 |

- **The less memory bandwidth, the more the M10s are worth**: on Q8 their gain goes from +53% to +73% at dual-channel DDR4 and doubles decode from 25 GB/s down.
  The M10 recipe itself is flat down to 25 GB/s (109 -> 109 -> 103) and only then starts to fall (88, 75: its host-side copies and the 2070's adaptive tier are throttled too).
- 2070 alone: Q8 71 -> 63 -> 52 -> 40 -> 34. Q4 alone is unaffected at 38 GB/s (the card holds enough small experts) and falls below that.
- **Prompt reading does not feel dual-channel levels at all** (the CPU share needs ~12-20 GB/s): it only falls on Q8 at 16 GB/s (1001) and 12 GB/s (835); Q4 never.
- **M10s for prompt reading under a weak CPU (Q8, 16 GB/s; reference 1008):** M10s take half the shared prompt experts 968; all of them 710; no-RAM recipe (weights from
  the M10s) 430. Still no gain: even at single-channel bandwidth the CPU share beats the M10s for prompts. The M10s' case on a weak-memory machine is decode.

## Step 10 (2026-12-10/11): second machine - consumer board, GTX 1080 + one M10 ("B450 box")

Machine: `osrshome@192.168.0.150` (key and host key in `OSRS/hosts.json`, entry "buildbox"). ASUS ROG STRIX B450-F, Ryzen 7 5700G (8c/16t),
46 GB DDR4-3200 in two channels (2x16 + 2x8), **39.5 GB/s** measured with `m10bench/membw.c` (the WRX80 emulation level of Step 9 was 38).
GTX 1080 8 GB (Pascal, sm_61) in the CPU slot at x8, one Tesla M10 behind its switch on a x4 Gen3 uplink. Ubuntu 24.04, kernel 7.0,
driver 580.196.07 (packaged, prebuilt modules). Same layout as the WRX80 under `~/ai-tools/strata`; ledger copy: `ledger-b450.jsonl`.

Port: nothing had to be patched. Toolkit, source tree and weights were copied over (tar through the workstation; sha256 of every weight
file compared), the engine was built there for `50-real;61-real` (`build/b61`, script `build/build-b61.sh`). The stock release engine is
CUDA 13 and cannot run Pascal, so the **control of every batch on this box is our build with Q4 weights and the MTP drafter**
(`ab/base-200k-q4.json`), not the stock engine. `STRATA_BF16_TC` is ignored below sm_70.

Single stream (batches s10-01, s10-02; tier screen; all 10/10):

| Weights | 1080 alone | 1080 + 4 M10 dies | gain | 8K read alone / + M10 |
|---|---:|---:|---:|---:|
| Q4 | 71.7 | 75.3 | +5% | 639 / 593 |
| Q6 | 57.5 | 71.6 | +25% | 576 / 541 |
| Q8 | 48.4 | 71.2 | +47% | 560 / 544 |

- Control (Q4, MTP, stock-like settings): 52 tok/s, 8K read 560-650.
- Q8 loads on 46 GB (37.6 GB of experts; the 20.3 GB table is not locked and pages in and out), no swap use in single stream.
- **The M10 arm ends at 71-75 tok/s whatever the weights** (WRX80 + 2070: 109-125). Not diagnosed: candidates are the 1080's own part of a
  token, eight cores serving the helper threads next to the CPU pool, and the x4 uplink. NEXT: `STRATA_REMOTE_PROF=1` on this box.
- Against the emulation of Step 9 at the same bandwidth (2070: +16% / +34% / +73%) the direction is the same and the size smaller.
- Prompt reading is about half the 2070's (no tensor cores); `STRATA_DENSE_F32=1` (docs/OLDER_GPUS.md) not tried yet.

Concurrency (s10-03 with 4 slots, s10-04 with 2 slots; slot recipe of Step 8):

| Run | totals tok/s | long wave | note |
|---|---|---|---|
| Q4 alone, 4 slots | 54 / 47 / 57 at 1 / 2 / 4 | two 63K: 326 s | |
| Q4 + M10, 4 slots | - | - | engine exited while loading, log ends after the helper contexts; not explained |
| Q8, 4 slots (both arms) | - | - | did not load in 20 min: experts + table + 2 GB K/V per slot exceed 46 GB, the box swapped and stopped answering ssh |
| Q4 alone, 2 slots | 60 / 53 at 1 / 2 | two 63K: 322 s | |
| Q4 + M10, 2 slots | 64 / 60 | two 63K: 312 s | |
| Q8 alone, 2 slots, 32K context | 40 / 40 | two 8K: 42 s | |
| Q8 + M10, 2 slots, 32K context | 60 / 59 | two 8K: 46 s | **7 of 10 SQL checks** (the same 7/10 was seen once on the WRX80 with Q8 and 2 slots, Step 6) |

Rule for this box: no Q8 run with more than 2 slots or a 200K context.

## Step 11 (2026-12-10/11): RTX 5070 on the WRX80, next to the M10s - driver coexistence and the split engine

The 2070 SUPER was replaced by an RTX 5070 (12 GB, sm_120). **Problem:** the 5070 runs only on NVIDIA's open kernel modules, the M10s
(Maxwell) only on the proprietary ones; a machine loads one flavour. The user's decision: make them coexist. Everything is in
`experiments/strata-q8/coexist/` (box: `~/ai-tools/nvopen`). The pre-5070 engine is archived on the box:
`~/ai-tools/strata/backups/engine-wrx80-2026-12-10-pre5070.tar.gz`.

1. **Two drivers at once** (`prep_nvidiao.py`, `nvo-load.sh`). A copy of open-gpu-kernel-modules 580.126.09 (the installed version) is
   built with other names: modules `nvidiao` / `nvidiao-uvm`, character major 196, renamed procfs / chrdev / class names, every exported
   symbol prefixed `nvo_`, PCI table = device 10de:2f04 only. Proprietary `nvidia` stays loaded and keeps the M10s; the 5070 is unbound
   from it and bound to `nvidiao` (`driver_override`). Not persistent: `nvo-load.sh` after each boot.
2. **Userspace** (`nvo-run.sh`, `nvo_shim.c`). The unmodified NVIDIA libraries are pointed at the open modules inside a private mount
   namespace: `/dev/nvidiactl`, `/dev/nvidia0`, `/dev/nvidia-uvm*`, `/dev/nvidia-caps`, `/proc/driver/nvidia` and a rewritten
   `/proc/devices` are bind-mounted from the renamed module's nodes; an LD_PRELOAD shim reports major 195 in stat results (the libraries
   insist on it). Inside `nvo-run.sh CMD` a process sees the 5070 only; outside, the M10s only. **One process cannot use both.**
3. **Split engine, patch 0021** (`remote_ipc.inc`, `apply_0021.py`). `RemoteExperts` becomes a proxy in the main process
   (`STRATA_REMOTE_IPC=<tag>`); a second process started with `STRATA_REMOTE_SERVER=<tag>` runs the real helper code for its GPUs. One
   shared-memory segment and one spinning server thread per helper GPU; the expert layout is sent once, each expert's weights are fetched
   from the main process while the helper caches fill. Main = `build/b120` (sm_120, CUDA 12.9.1 in `~/ai-tools/strata/cuda129`),
   helper = `build/b50` (sm_50, CUDA 12.4). The prompt-path helper features and `--remote-expert-opt` are not available through the proxy.
4. **Runner**: cfg key `"nvo_run"` starts server and engine inside the namespace (the server's own card detection must see the 5070, or it
   silently drops the DFlash2 drafter: the first run of this step measured an undrafted engine, 71 tok/s, for that reason); experiment key
   `"helper_server"` starts and stops the helper process. Base for this card: `ab/base-200k-5070.json` (stock release engine, CUDA 13).

Single stream (s11-01..03; decode = short cases; all 10/10 unless noted):

| Weights | stock engine | our recipe, 5070 alone | + 4 M10 dies | M10 effect | 8K read | 63K read | 200K read |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q8 | 89-93 | 100.5-103.6 | 117.6-118.7 | +15-17% | ~3,140 | 21.2 s | 71.6 s |
| Q6 | - | 134.7-140.6 | 135.3-139.7 | none | ~3,650 | 17.9 s | 62.2 s |
| Q4 | - | 193-209 | 183-186 | -6 to -11% | ~3,850 | 16.9 s | 59.1 s |

- Stock engine, Q8: 8K read 3,035; 63K 21.8 s; 200K 73.3 s. (2070 best: 51 s and 185 s.) Prompt reading is the same with and without M10s.
- **On the 5070 the M10s pay only on Q8.** Decode after the 200K prompt on Q8: 126.5 alone, 146.3 with M10s.
- The recipe is still the 2070's; nothing was retuned for the 5070 (cache reserve, draft window, CPU prompt share, slices).
- The helper link is unoptimised: per layer and helper one round trip to launch and one to collect (8 a layer); the four launches carry the
  same inputs and could be one, and the four partial rows could be summed in the helper process. Helper host time in a 128-token request:
  about 200 ms staging + 200 ms waiting (in-process on the 2070: about 45 + 160).
- One late control run (stock engine, after the 200K batch) passed 7/10 on the 8K SQL case; the other eleven controls passed 10/10.

Concurrency (s11-04; 4 slots, slot recipe of Step 8):

| Run | totals at 1 / 2 / 4 | two 63K prompts at once |
|---|---|---|
| Q4, 5070 alone | 153 / 127 / 158 | 38 s |
| Q4, 5070 + M10s | 146 / 111 / 152 | 38 s |
| Q8, 5070 alone | 74 / 70 / 74 | 49 s |
| Q8, 5070 + M10s | 91 / 99 / 102 | 49 s |

Totals still do not rise with requests. With slots the M10s are worth more on Q8 (+23% at one request, +38% at four).

Mistake to avoid: queue entries copied from older queues carry `"tier": "screen"`, which overrides the batch tier; the first 63K / 200K
batch of this step therefore repeated the short cases. Remove the key when deriving long-context queues.

**Basalt** (the user's next direction, after these baselines): `basalt/INTEGRATION-MAP.md` is a source study (nothing measured). Its main
claims: Basalt's tensor-core expert kernels take NVFP4 / MXFP8 experts only; its converter copies GGUF expert bytes unchanged, so Q8 runs
on dp4a kernels there too; it has no helper-GPU tier and needs CUDA 13 (no sm_50), so the M10s would attach through the patch 0021 helper
process; the trees are too far apart for a line-level merge. First step: build stock Basalt on the 5070 and measure it with our Q8 / Q6 /
Q4 files and with its published NVFP4 pack.

## Step 12 (2026-12-11): stock Basalt on the RTX 5070 - its NVFP4 pack and our Q8 file converted

Setup: Basalt 0.7.3 (github.com/jesdga95/basalt, commit 3548683) in `~/ai-tools/basalt` on the WRX80, built with CUDA 13.0.2
(`~/ai-tools/strata/cuda13`, user folder) for sm_120, `-DBASALT_MODELS=qwen4exp` (`~/ai-tools/basalt-setup.sh`). Runs inside `nvo-run.sh`
(5070 only; **no M10s: Basalt has no helper tier**). Runner: cfg key `"launch_cmd"` = the full `basalt serve` command, base
`ab/base-basalt-nvfp4.json` (control of these batches = the published NVFP4 pack with `--kv int8 --max-context 204800 --ple-io ram`).
Packs: `models/Qwen4-35B-A3B-NVFP4.basalt` (published, 32 GiB) and `models/Qwen4-35B-A3B-Q8_0.basalt` = our ggml-org Q8_0 GGUF through
`tools/convert/convert.py --gguf ... --compat-bf16 --sections-from <NVFP4 pack>` (`conv-q8.sh`; the GGUF's expert, dense, head and table
bytes unchanged, drafter and vision from the published pack). Same test cases as every earlier step; all runs 10/10.

| 5070 alone | decode | 8K read | 63K read | 200K read | decode after 200K |
|---|---:|---:|---:|---:|---:|
| Basalt, NVFP4 pack | 262-275 | 14,000-14,150 | 4.6-5.0 s | 15.7-16.8 s | 220-242 |
| Basalt, our Q8_0 converted | 110-118 | 7,030-7,090 | 8.1 s | 26.8 s | 116 |
| our engine, Q4 (Step 11) | 193-209 | 3,850 | 16.9 s | 59.1 s | 219 |
| our engine, Q8 (Step 11) | 101-104 | 3,140 | 21.2 s | 71.6 s | 127 |
| our engine, Q8 + 4 M10 dies | 118 | 3,100 | 21.2 s | 71.6 s | 146 |

Concurrency (`--max-running 4`; totals at 1 / 2 / 4 requests; two 63K prompts at once):

| | totals | two 63K |
|---|---|---:|
| Basalt, NVFP4 | 225 / 290 / 342 | 11.5 s |
| Basalt, our Q8_0 | 90 / 106 / 123 | 19.9 s |
| our engine, Q4 alone | 153 / 127 / 158 | 38 s |
| our engine, Q8 alone / + M10s | 74 / 70 / 74 and 91 / 99 / 102 | 49 s |

Reading:
- With its own 4-bit weights Basalt is 1.3-1.4x our Q4 on decode, 3.7x on prompt reading, and its totals RISE with requests (ours never did).
- With our Q8 weights Basalt's **decode is only 8-14% above ours** (the 5070 holds about a fifth of the Q8 experts; the rest is CPU work in
  both engines), but **prompt reading is 2.2-2.7x ours** and concurrency scales (123 at four against our 74).
- Basalt + Q8 alone (110-118) equals our engine + Q8 + four M10s (118). The CPU-side misses are what limits Q8 in Basalt, which is exactly
  the work the M10s take over in our engine: the M10 helper process (patch 0021) attached to Basalt is the obvious next test.
- Not done: Q6 and Q4 GGUF conversions (the study says ggml-org's Q4_K_M is not in the device-planned tail's format list), Basalt's
  12 GB flag set (`--kv nvfp4 --ple-io direct`), any tuning.

Disk: to fit the 60 GB Q8 pack, `~/ai-tools/strata/qwen4-q6/trunk.gguf` and `qwen4-q4/trunk.gguf` were removed from the WRX80
(sha256-identical copies on the B450 box under the same paths; our engine on the WRX80 can run only Q8 until they are copied back).

## Step 13 (2026-12-11): the M10 helpers attached to Basalt (patch B001) - Q8 on the RTX 5070 goes from 110 to 180 tok/s

User direction: "yes, m10s into basalt, and keep testing".

**What was built.** Basalt cannot open an M10 (it refuses every card that is not compute capability 12.x, CUDA 13 cannot compile sm_50, and
the 5070 and the M10s need different kernel drivers), so the M10s stay in OUR helper process: the patched Strata binary `build/b50/strata`
started with `STRATA_REMOTE_SERVER=t1` (engine patch 0021, unchanged). New is only the client inside Basalt:
`experiments/strata-q8/basalt/helper_ipc.inc` + `apply_b001.py` (diff: `patches/B001-basalt-m10-helper-client.patch`; on the box
`~/ai-tools/basalt-b001/`, binary `~/ai-tools/basalt/bin/basalt` = patched, `bin/basalt-stock` = original, `bin/basalt-b001` = copy).
- Hook: `expert_pool_dispatch_multi()` in `src/models/qwen4exp/decode/expert_dispatch.cpp`. After Basalt has decided every routed entry's
  tier (0 main card, 1 PCIe, 2 peer, -1 CPU pool), the CPU entries whose expert the helpers hold get kind 3 and the pool skips them; after
  the pool has run, the helpers' rows (sum of the four slices' partial rows) are written into the same `out` rows. Four insertions in that
  file. Basalt's device-planned tail stays on: it only ever sees "the host's rows are ready". (The source study feared that tail was the
  risky part; it was not, because the helpers replace CPU rows and nothing else.)
- Protocol: 0021's segments and requests, but all four helper GPUs are asked AT THE SAME TIME (post BEGIN to all, wait for all; pool runs;
  post FINISH to all, wait for all) = 2 parallel waits per layer instead of 0021's 8 serial round trips.
- Start-up: at the first decode window the client sends the expert layout (in Strata's `NativeFmt` form) and offers the experts ranked by
  `BASALT_HELPER_PROFILE` (profile-measured.bin; "STRP" files and Basalt's magic-less ones both read) minus what the 5070 holds; the helper
  process fetches the blobs through the segment: 31,920 slice fills in 22 s, **7,980 of 10,240 Q8 experts on the M10s** (6.2 GiB per die).
  With the 5070's own share nothing is left that only the CPU can do. That 22 s lands in the first request of a run (warm-up).
- Env (main): `BASALT_HELPER_IPC=<tag>`, `BASALT_HELPER_PROFILE`, `BASALT_HELPER_MAXT` (rows the helper build takes, 8 or 16),
  `BASALT_HELPER_CHECK=1` (self-check), `BASALT_HELPER_MIN`. Helper env as before (`STRATA_REMOTE_Q8P=1 STRATA_REMOTE_Q8S=4`). Only the
  sliced mode is supported. Its statistics go to Basalt's engine log (`~/.cache/basalt/<id>/engine.log`, lines "basalt helper:").
- Runner: no change (`helper_server` + `launch_cmd` + `env` already combine). Base `ab/base-basalt-nvfp4.json`, queues s13-01..04.

**Self-check (s13-01, `BASALT_HELPER_CHECK=1`: the CPU also computes every M10 row, CPU rows kept).** 24,005 rows compared: largest
difference 0.0081 absolute, 0.76% of the row's largest value; 158 rows (0.7%) above 0.1%. 10/10. So the pass-through pack's blob layout
and Basalt's activation rule match what the M10 kernels expect.

**Results, Q8 (ggml-org Q8_0 through Basalt's pass-through converter), RTX 5070, all 10/10:**

| | decode short tests | 8K read | 63K read | 200K read | decode after 63K / 200K |
|---|---:|---:|---:|---:|---:|
| our engine alone (Step 11) | 101-104 | 3,140 | 21.2 s | 71.6 s | - / 127 |
| our engine + 4 M10 dies (Step 11) | 118 | 3,100 | 21.2 s | 71.6 s | - / 146 |
| Basalt alone (Step 12) | 110-118 (98 / 109 / 114) | 7,050 | 8.1 s | 26.8 s | 116 |
| **Basalt + 4 M10 dies (B001)** | **177-183** (160-165 / 178-186 / 191-206) | 7,040 | 8.5 s | 28.2 s | **178-217 / 155-169** |

| concurrency, 4 running slots | totals at 1 / 2 / 4 | two 63K at once |
|---|---|---:|
| our engine Q8 + M10s | 91 / 99 / 102 | 49 s |
| Basalt Q8 alone | 90 / 106 / 123 | 19.9 s |
| Basalt Q8 + M10s, 8-row helper (b50) | 142 / 156 / 156 | 18.9 s |
| **Basalt Q8 + M10s, 16-row helper (b50w16, rebuilt with 0018-0021)** | **147 / 179 / 198** | 19.0 s |

Sweep s13-02, cap on the experts the helpers take per layer window (`STRATA_REMOTE_MAX_GROUPS` in the helper env): 4 -> 148, 8 -> 163,
12 -> 179, uncapped 180. More for the M10s is always better here.

Reading:
- **+60% decode over stock Basalt on Q8 (110 -> 180), +53% over our engine with M10s (118)**; it holds after 63K and 200K prompts
  (155-217) and under concurrency (+60% at four requests with the 16-row helper). Q8 on a 12 GB card now decodes at about our engine's
  Q4-alone speed (193-209) while reading prompts at twice its speed.
- Why the M10s are worth more in Basalt than in our engine: Basalt's CPU pool on this box is limited by memory traffic (3.3 MB per Q8
  expert; a window's ~15 missed experts are ~50 MB per layer), not by cores: stock Basalt spends about 1 ms per layer window, the M10s
  about 0.5 ms for the same entries (client timing: send 0.08 ms, wait 0.47-0.50 ms, 22-23 entries per window), and with the M10s
  the CPU pool is idle. In our engine the rest of the layer was slower, so the same M10 time bought less.
- The layer now waits for the M10s: ~0.55 ms x 40 layers per window of 4-5 tokens is essentially the whole decode time. Next levers:
  M10 kernel time, fewer entries for them (more experts on the 5070: smaller quants), more tokens per window (drafter).
- A wider batch window (several requests) only sends its first 8 / 16 rows' entries to the helpers (the helper build's window size);
  with the 16-row build 2,840 of 22,528 windows were still wider. The helper build's maximum is 16.
- Prompt reading is untouched (helpers are decode only): 63K 8.5 s, 200K 28.2 s (run-to-run: 8.1 / 26.8 without).

Disk: the 62 GB Basalt Q8 pack was deleted after these runs to make room for the Q6 and Q4 packs (rebuild: `~/ai-tools/basalt/conv-q8.sh`,
about 20 minutes).

## Step 14 (2026-12-11): Q4 and Q6 in Basalt on the RTX 5070, alone and with the M10s; patch B002 turns Basalt's planned tail on for Q4

Packs (Basalt's pass-through converter, as for Q8; `~/ai-tools/basalt/conv-q6q4.sh`): `models/Qwen4-35B-A3B-Q4.basalt` (ggml-org Q4_K_M,
33 GiB) and `models/Qwen4-35B-A3B-Q6.basalt` (Unsloth UD-Q6_K_XL, 50 GiB). **Difference from every row of our own engine: the n-gram (PLE)
table is the GGUF set's own, not the Q8_0 one** (the converter takes it from the same GGUF; for Q6 that needed the second shard, 21.8 GB,
downloaded today from the same Unsloth repo: our engine never used it). Queues s14-01..04. Binary: B001 (+B002 from s14-03 on).

**Patch B002** (`basalt/apply_b002.py`, diff `patches/B002-basalt-planned-tail-q4k-down.patch`): stock Basalt logs "the device-planned MoE
tail is off: an expert format the kernels do not cover" for ggml-org's Q4_K_M, because Q4_K is not among the tail's DOWN formats
(`DM_D_FMTS` / `DM_PAIRS` in `src/models/qwen4exp/kernels/dec_moe.cuh`). The kernels are templates over the ggml type; adding type 12 to
`DM_D_FMTS` and (12, 12) to `DM_PAIRS` compiled as is, the warning is gone, 10/10.

Single stream, all 10/10 (decode = the three short tests; M10 = four dies through B001, helper b50, sliced planar kernels):

| weights | our engine alone / + M10 (Step 11) | Basalt alone | Basalt + M10s | 8K read ours / Basalt | 63K read ours / Basalt |
|---|---|---:|---:|---|---|
| Q8 | 101-104 / 118 | 110-118 | **177-183** | 3,140 / 7,050 | 21.2 s / 8.1-8.5 s |
| Q6 | 135-140 / 135-140 | 170-172 (155 / 182 / 175) | **198-206** (200 / 203 / 215) | 3,650 / 6,980 | 17.9 s / 9.0 s |
| Q4, stock Basalt (tail off) | 193-209 / 183-186 | 181 (172 / 189 / 183) | 186 (160 / 186 / 222) | 3,850 / 7,100 | 16.9 s / 8.6 s |
| Q4, Basalt + B002 (tail on) | | **239** (222 / 262 / 237) | 235 (205 / 242 / 265) | 3,850 / 7,750 | |
| (Basalt's own NVFP4 pack) | | 262-275 | no helper path | 14,100 | 4.6-5.0 s |

The M10s held: Q8 7,980 experts (6.2 GiB per die), Q6 7,298 (5.7 GiB), Q4 5,898 (2.5 GiB; the 5070 holds the rest).

Reading:
- **The M10 gain in Basalt follows the share of routed entries that miss the 5070**: Q8 +60% (5070 hit rate 63-75% without helpers),
  Q6 +17-20% (64-82%), Q4 about 0 (90-97%; -2% with B002). In our engine it was +16% / 0 / -8%.
- **B002 is worth +32% on Q4 alone (181 -> 239)**: the first on/off pair for Basalt's device-planned tail on this card. Q4 in Basalt is now
  at 87-91% of Basalt's own NVFP4 pack on decode, with our weights.
- With the M10s the three quants are within 30% of each other on decode (180 / 200 / 235) where our engine alone spread them 2x
  (103 / 138 / 200): the M10s mostly buy QUALITY (Q8 at near-Q4 speed), as on the 2070.
- Prompt reading in Basalt is about 7,000-7,750 tok/s for all three GGUF quants (2x our engine) and half the NVFP4 pack's: it is not
  limited by the expert format here.

Disk: the Q4 GGUF shards (33 GB), the Q6 GGUF shards (52 GB) and the CUDA 12.4 installer were deleted after conversion (sources:
`~/ai-tools/strata/dl-q6q4.sh` plus the `-00002-of-00002` Q6 shard); the Basalt Q8 pack was deleted before (Step 13).

Concurrency, Q4 and Q6 in Basalt (s14-04; `--max-running 4`; M10 rows use the 16-row helper b50w16; all 10/10):

| | totals at 1 / 2 / 4 | two 63K at once |
|---|---|---:|
| Q4 + B002, alone | 220 / 249 / 311 | 18.2 s |
| Q4 + B002, + M10s | 215 / 264 / 324 | 18.1 s |
| Q6 alone | 140 / 158 / 187 | 19.8 s |
| Q6 + M10s | 167 / 199 / 236 | 19.5 s |
| Q8 alone / + M10s (Step 13) | 90 / 106 / 123 and 147 / 179 / 198 | 19.9 / 19.0 s |
| Basalt's NVFP4 pack | 225 / 290 / 342 | 11.5 s |
| our engine Q4 alone / Q8 + M10s (Step 11) | 153 / 127 / 158 and 91 / 99 / 102 | 38 / 49 s |

- Q4 with B002 is within 2-9% of Basalt's own NVFP4 pack under load, with our weights. With several requests the M10s help Q4 a little
  (+4-6% at 2 and 4) where they did nothing single stream.
- Q6 + M10s: +19-26% at every level.

More experts on the 5070 (s14-05, Q6): `--kv nvfp4` (K/V ceiling 2.4 -> 1.5 GiB) gave 168 alone (171 before) and **183 with M10s (202
before)**: worse, drafts are accepted less often on the short tests (62-65% vs 72-77% on one of them); `--max-context 66661` (ceiling
0.8 GiB) gave 177 alone and 198 with M10s: no gain. In all four runs Basalt still placed "cuda0=9.4GiB" and the hit rates are unchanged
(64-82% alone): **the freed K/V room is not given to experts at load**, so neither flag is a lever here. Open: what sets the 9.4 GiB.

Disk (user, 2026-12-11): the Hugging Face download of Qwen3.8-27B-FP8 (29 GB) and the pip cache (13 GB) were deleted on request; the
Basalt Q8 pack is rebuilt (98 GB were free before it).

## Step 15 (2026-12-11): Basalt Q8 + M10s, second tuning round - no lever found; the M10 expert kernels are the limit

Queue s15-01 (Q8 pack rebuilt from the same GGUF; binary B001 + B002; helper b50w16 with `BASALT_HELPER_MAXT=16`; screen tier; 10/10):

| row | decode | note |
|---|---:|---|
| reference (16-row helper) | 184 (165 / 187 / 206) | same as the 8-row helper (180): single-request windows are at most 8 rows |
| `--vram-reserve-mib 256` | 177 | Basalt placed cuda0 = 9.8 GiB instead of 9.4; hit rate unchanged within a point |
| `--spec 12` | 173 | tokens per window unchanged (4.0 / 3.9 / 5.0): the DFlash 2 block is 7 tokens, a larger window is not filled |
| `--spec 16` | 182 | same |
| helper `STRATA_REMOTE_PROF=1` (diagnostic) | 151 | per launch on each die: 8.7 experts, 12.9 entries; **expert kernels 0.27 ms**, quantize 0.034, copies 0.009 |

Run-to-run spread of this configuration is about +-5 tok/s, so none of the three settings is a gain.
- The profile settles where the per-layer wait goes: **0.27 of about 0.32 ms per launch is the M10 expert kernel itself** (compute on the
  GM107 dies, a quarter of each expert per die); copying over their links and the shared-memory hop are 3% of it. The IPC link needs no
  further work.
- So Q8 + M10s in Basalt sits at about 180 tok/s single stream until the M10 kernels get faster or there are more dies per expert
  (the second M10 card is in the B450 box; eight slices would halve each die's share), or fewer entries reach them (a larger main card).

**Patch B003** (`basalt/apply_b003.py`, diff `patches/B003-basalt-helper-fill-at-load.patch`; `helper_ipc_warm()` at the end of
`helper_ipc.inc`, called from `src/models/qwen4exp/load/token_path.cpp` once the 5070's residency table exists): the helpers are filled at
model load instead of at the first decode window. s15-02 (full tier): first request prompt time 22.5 s -> 0.3 s, decode 179
(158 / 184 / 200), 63K read 8.5 s, decode after it 213 / 158, 10/10. Binaries on the box: `bin/basalt` = B001 + B002 + B003
(`bin/basalt-b003` copy), `bin/basalt-b002`, `bin/basalt-b001`, `bin/basalt-stock`.

**Quality probe in Basalt** (s15-03; `tools/strata-probe.py`, 48 prompts, greedy, 48 tokens; Basalt's server returns the log-probabilities
the probe needs). Reference = Basalt Q8 alone unless stated:

| compared run | positions | flip rate | mean KL | identical answers (of 48) |
|---|---:|---:|---:|---:|
| **Basalt Q8 + M10s (B001)** | 1180 | 3.2% | 0.012 | 10 |
| our engine Q8, 2070 alone (the old reference run) | 1103 | 3.4% | 0.014 | 10 |
| Basalt Q6 alone | 1219 | 2.9% | 0.017 | 13 |
| Basalt Q6 + M10s (against Basalt Q6 alone) | 1156 | 3.2% | 0.013 | 11 |
| Basalt Q4 + B002 alone | 783 | 5.6% | 0.052 | 4 |

- The M10 rows move Basalt's answers by the probe's floor and no more (floor in our engine: 2.2-2.8% / 0.010-0.020 for any change of where
  experts are computed), for Q8 and for Q6.
- Basalt and our engine compute the same Q8 model (3.4% / 0.014 across engines, cards and drafters).
- Q4 with B002 sits where Q4 sat in our engine against Q8 (5.4% / 0.047): the Q4_K down path B002 enabled gives the same distance, i.e.
  no sign of an error in it. Q4 itself remains about 2x the floor from Q8, as before.

## Step 16 (2026-12-11) — RTX 5070 and one M10

The follow-up covers Q8 placement, helper scheduling and width, native MXFP8, selective Q4, expert kernels, speculative branches and cross-request prefix caching. [Step 16 results and controls](s16/FINDINGS.md)
