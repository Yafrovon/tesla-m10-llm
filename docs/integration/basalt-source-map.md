# Basalt <-> patched Strata: integration map

Written 2026-12-11. Read-only analysis; nothing was built or run.

**Sources**

| Tag | Source |
|---|---|
| BAS | Basalt `main` at `3548683` (2026-12-11), version 0.7.3, shallow clone |
| BAS-H | Basalt commit history only (6,090 commits, no files) |
| STR-H | Upstream Strata (github.com/Niko1221/Strata) commit history only (11,368 commits) |
| UP | Unpatched Strata `f73230dbdb18` |
| OURS | Patched tree (0001-0021) |

Marks: no mark = read in the file named. **[inferred]** = my conclusion from what was read, not stated or tested anywhere.
**[computed]** = arithmetic from read values. Paths without a prefix in sections 2-3 are BAS paths; `engine/...` paths are UP/OURS.

**Three findings that change the plan**

1. Basalt has **no Q8-to-NVFP4/MXFP8 transcoder**. The "conversion step" for a Q8_0 GGUF is `tools/convert/convert.py --gguf`, which copies the GGUF expert bytes unchanged. Such a pack does **not** use Basalt's tensor-core expert tiles; its experts run on the same dp4a grouped kernel family our tree already has (3.2).
2. Basalt **deleted the helper-GPU tier** our patches 0002/0005-0017/0021 live in (`docs/changelog/0.2.1.md:47`), builds for exactly one compute capability (12.0 or 12.1) and needs CUDA >= 13.0, which cannot compile sm_50. There is no place for the M10s inside a Basalt process.
3. Upstream Strata at our pin **already contains its own Blackwell kernels** (`engine/src/kernels/cuda/nvfp4_decode_sm120.cu`, `engine/src/prefill/moe_fp4_tc.cu`, `dense_fp4_tc.cu`, `moe_fp8_mxf_tc.cu`), but our 5070 build `b120` was made with CUDA 12.9, so they are compiled as stubs (4.0).

---

## 1. Fork point and distance

- **Fork point:** Basalt's first own commit is `c712782` (Jesus Gulfo, 2026-10-03 "Linux: read ahead of the mapped loads at start"); its parent is `e69c1fb6f129bf813e655b818b91414fb894c0a3` (Niko1221, 2026-10-04 14:16 +0200, "setup: a tip (not a change) for images on a 12 GB card..."), commit 845 of BAS-H.
- Upstream later **rewrote its history**: the same commit (same author date and subject) is `a1641e9f77aacad4d201b53c8a7ae8fa21059ebb` in STR-H, also commit 845 from the root. Hashes quoted in Basalt commit messages ("Strata 465cd61") are the rewritten ones.
- `f73230dbdb18` = "Merge v0.2.27 (117c554a84) into main", 2026-12-04; engine version 0.1.74.2 (`engine/CMakeLists.txt:13`). It is not in Basalt's history.
- **Distance:** upstream `a1641e9f..f73230d` = 9,735 commits (8,112 non-merge). Basalt since the fork = about 5,245 commits [computed: 6,090 - 845]. Basalt took 26 back-ports from Strata (commits citing "Strata <hash>"), the last on 2026-10-13 (`5aae531`); renamed on 2026-10-06 (`09f96b8`). After that the trees are independent.
- **No line diff is meaningful**: both sides were restructured. File-level picture (source files `.cpp .cu .cuh .hpp .h .inc .inl .py .cmake .txt`):

| | UP (Strata) | BAS (Basalt) |
|---|---|---|
| Files / lines counted | 4,061 / 1,423,508 (with `engine/sycl`, `engine/metal`, `terminal`, third_party) | 1,776 / 533,816 |
| Layout | `engine/src/{core,kernels,prefill,program,q4lite,quant,qwen35,split,...}`, Python in `terminal/` | `src/{core,kernels,prefill,program,model}`, per model `src/models/<model>/`, Python in `serve/`, `tools/` |
| Engine basenames (src + include) | 1,352 | 961; **210 in common** |
| Backends | CUDA sm_50(exp.)..sm_121, HIP, SYCL, Metal | CUDA sm_120 / sm_121 only (`cmake/target_arch.cmake:27-29`) |

Files our patches touch, and what Basalt has in their place:

| OURS file (lines in UP) | Basalt counterpart (lines) |
|---|---|
| `engine/src/core/remote_experts.cpp` (501; 1,004 patched), `remote_expert_opt.cu`, `include/strata/core/remote_experts.hpp` | **none** (removed in 0.2.1) |
| `engine/src/program/generate.cpp` (26,360) | `src/program/generate.cpp` (13); logic spread over `src/program/serve/*` (27 files), `src/models/qwen4exp/load/*` (31), `src/models/qwen4exp/serve/*` (28) |
| `engine/src/core/expert_source.cpp` (7,408) | `src/core/expert_source.cpp` (1,952) + `src/models/qwen4exp/decode/expert_dispatch.cpp` (507) + `src/core/expert_tier.cpp` (2,503) |
| `engine/src/prefill/prefill.cpp` (10,296) | `src/models/qwen4exp/prefill/*` (43 files) + `src/prefill/*` |
| `engine/src/core/verify.cpp` (6,984) | `src/models/qwen4exp/decode/verify/*` (31 files) |
| `engine/src/core/dflash2.cpp` (1,264), `kernels/cuda/dflash2.cu` (1,999) | `src/models/qwen4exp/decode/dflash2.cpp` (1,199) |
| `engine/src/core/peer_experts.cpp` (740) | `src/core/peer_experts.cpp` (992) |
| `engine/src/core/device.cu` (380) | `src/core/device.cu` (342; refuses a card of another capability, lines 275-279) |
| `engine/src/kernels/cpu/expert_layout.cpp` (653) | `src/kernels/cpu/expert_layout.cpp` (352) |

---

## 2. Basalt's speed mechanisms (Qwen4-35B-A3B, engine `qwen4exp`, shape `kA3b`: 2048 hidden, 512 expert width, 256 experts, top-8)

Build requirements for everything below: CUDA >= 13.0 (`CMakeLists.txt:76-77`), one capability 120 or 121, and the "a" variant (`120a-real`, `BASALT_CUDA_ARCH_A`, `cmake/target_arch.cmake:33`) for every target that uses FP4/FP8 conversions. "Phase" = D decode, P prompt read, C concurrency.

| # | Mechanism | Files / functions | What it does | Needs | Phase | Numbers the repo states |
|---|---|---|---|---|---|---|
| M1 | **Expert tiles, 16-bit activations** | `src/kernels/cuda/expert_tile.cuh` (`xt::Cfg`, `gate_up_item`, `down_item`), `expert_tma.cuh` (`TmaCfg`, producer/consumer warps on `mbarrier`), `moe_tile.cu`, `include/basalt/kernels/moe_ffn.hpp` (`gate_up_tile`, `down_tile`, `tile_layout_ok`); chosen by `Verifier::tile_format/tile_type` in `src/models/qwen4exp/decode/verify/expert_resources.cpp:32-51`, called in `record_moe.cpp:69-84` | Routed experts as `mma m16n8k16`, weights decoded once per tile in registers, FP32 accumulate, weights streamed through shared memory with `cp.async` | **Type 40 (NVFP4) or 46 (MXFP8) only**; `cvt.rn.f16x2.e2m1x2` / `e4m3x2` (`src/kernels/cuda/fp4_cvt.cuh`) exist only on sm_120a/121a | D | 8-bit vs 16-bit activations: KLD 0.0713 vs 0.0708 (`docs/precision/qwen4-35b-a3b.md`, Activations). No tile-vs-dp4a speed figure in the docs read |
| M2 | **Device-planned MoE tail** ("DEC_MOE"), zero-doorbell graph | `include/basalt/models/qwen4exp/kernels/dec_moe.hpp` (`DmRing`, `DmPlan`, `dec_moe_route`, `dec_moe_glue`), `src/models/qwen4exp/kernels/dec_moe*.cuh` (about 2,850 lines), `Verifier::dm_init` in `expert_resources.cpp:60-150` | A route kernel on the card sorts each layer's routed experts into tiers from device residency tables, publishes the CPU/peer share to mapped host memory and rings a doorbell; the card never waits for the host unless the layer has off-card entries. With every expert resident the captured graph has no doorbell at all | Mapped pinned host memory; format pairs `DM_PAIRS` (`dec_moe.cuh:1147-1153`), see 3.3 | D | "800K 237 to 329 tok/s" when a card that lends expert slots keeps the tail (`docs/changelog/0.7.2.md`) |
| M3 | **Programmatic dependent launch chains** | `include/basalt/kernels/pdl.hpp` (`PdlScope`, `launch_pdl`, `pdl_wait`), used in `gu2.cuh:464-468` (gate/up -> SwiGLU -> down), `moe_tile.cu`, `window_gemm.hpp`, `q8_mma.hpp` | The next kernel starts and stages its (constant) weights while the previous one finishes | CUDA >= 12.3, sm_90+ | D | none separately |
| M4 | **Dense projections on tensor cores with bf16 activations** | `include/basalt/kernels/window_gemm.hpp` (`wgemm::Format {F8, Nvfp4, Bf16, Q8}`, `q8_planes`), `src/kernels/cuda/window_gemm*.cu*`, `q8_mma.cu` (NInfer's Q8 x BF16 GEMM), `src/models/qwen4exp/kernels/dense_tc.cu`, `dense_sk.cu`, `dense_w8a8.cu`, `mid_chain.cu` | Attention/GDN/shared-expert projections and the head as int8 or bf16 MMA, results independent of window width | sm_80+ MMA; F8/NVFP4 formats need the "a" target. `dense_tc.cu` covers GGUF Q8_0, Q6_K, Q5_K, Q4_K | D, C | "Q8_0, Q6_K, Q5_K and Q4_K wide products take exact masked tensor-core tiles above 8 columns" (0.7.2) |
| M5 | **Wide exact int8 tensor-core GEMV** | `src/kernels/cuda/native_mmvq_wide_q80.cu`, `native_mmvq_wide_kquant.cu`, `native_mmvq_wide.hpp` (`native_mmvq_wide`) | For more than 8 columns: `mma m16n8k32.s8`, k-masked, bitwise equal to the one-column dp4a kernel | sm_80+; Q8_0, Q4_K, Q5_K, Q6_K | D (wide windows), C | none |
| M6 | **FP8 hyper-connection chain** | `src/models/qwen4exp/kernels/hc_fp8_mix.cu` (NInfer port), `hc_fused.cu`; pack section `hc_fp8` | Hyper-connection read as E4M3 rows on FP8 tensor cores | Pack section `hc_fp8`, made only from a BF16 checkpoint (`convert.py --hc-fp8`); "a" target | D, P | "64 x 128 FP8 tiles at two CTAs a SM" (0.7.2), no tok/s |
| M7 | **Head as int8 rows + two-stage head** | `dense_w8a8.cu`, `q80_vhead.cu`, `q80_proxy.cu`, `src/kernels/cuda/head_topk.cu`; pack section `head_i8` | W8A8 head, top-k on a cluster kernel | `head_i8` needs the BF16 checkpoint; the GGUF head works without it | D | Decode top-k on the cluster kernel: "+16% at 200K, +31% at 500K, +30% at 800K" (0.7.2, RTX 5090) |
| M8 | **DFlash 2 block drafter + draft vocabulary + candidate walk** | `src/models/qwen4exp/decode/dflash2.cpp`, pack sections `dflash2`, `mtp/draft_vocab`, `data/draft-vocab/qwen4-mtp.txt`; HEAD commit `3548683` | 7-token causal block per pass, head scored over a listed subset | Drafter section in the pack (copied with `--sections-from`) | D | RTX 5090: conversation 313 (no draft) / 392 (MTP) / 445 (DFlash 2); structured 313 / 529 / 1,080; prose 313 / 346 / 369 tok/s (`docs/models/qwen4-35b-a3b.md`, Speed) |
| M9 | **Tensor-core attention, int8 and NVFP4 K/V** | `src/kernels/cuda/gqa_attn.cu`, `include/basalt/kernels/kv_fp4.cuh`, `src/models/qwen4exp/kernels/qsa_dec_attn*.{cu,inc}`, `fwht256.cuh` | K/V as int8 (11.8 KB/token) or NVFP4 (7.0 KB/token, Hadamard-rotated) | NVFP4 K/V needs the "a" target | D, P, C | int8 -> nvfp4 on a 5090: conversation 494 -> 540, 128K deep decode 387 -> 422, cold 128K read 29.6K -> 31.6K; quality +0.004..+0.008 KLD (`docs/models/qwen4-35b-a3b.md`) |
| M10 | **Continuous batching, one K/V pool** | `include/basalt/model/adapter.hpp`, `batch_driver.hpp`, `batch_window.hpp`; `src/program/serve/batch_round.cpp`, `batch_plan.hpp` (`batch_confident_shares`, lines 51-67), `session_engine.cpp`; `src/core/pooled_kv.cpp`, `elastic_array.cpp`, `include/basalt/core/kv_pool.hpp` | Slots are segments of one decode window (up to 64); every slot reaches the whole context from a shared pool; a short prompt folds into running windows | Whole serve runtime | C | RTX 5090, everything in VRAM: 1 / 4 / 8 / 32 requests = 1,059 / 2,398 / 3,386 / 5,581 tok/s. `docs/architecture/batching.md:266-269`: with experts on the card "a batch is close to free"; with experts in RAM "a batch costs close to linear in its slots" (a CPU product per distinct expert touched) |
| M11 | **Two chains of batch windows on a two-card layer split** | `src/models/qwen4exp/serve/batch.cpp`, `engine.hpp` ("pipe batch") | Second chain runs the next group's first half on card A while card B runs the first group's second half | Two cards, **every expert of both cards in VRAM** (`docs/configuration/gpus.md`, Split mode) | C | identical tokens at 2 and 4 slots on two 16 GB cards; no tok/s |
| M12 | **Prompt experts as FP4 / FP8 block-scaled products** | `src/prefill/moe_fp4.cu` (W4A4), `moe_mxfp8.cu`, selection in `src/models/qwen4exp/prefill/experts.hpp:97-111`, `experts.cpp:12-53` | Prompt reads of >= 1,024 tokens run NVFP4 experts on FP4 tensor cores | Type 40 / 46 only; "a" target | P | "about twice the prompt-read speed", KLD 0.0611 vs 0.0537 on long reads; 5090: 16K prompt 32,715 tok/s |
| M13 | **Prompt experts through MMQ, Q8_0 dense on int8 tensor cores** | `src/prefill/moe_mmq.cu`, `src/prefill/mmq/*` (llama.cpp MMQ), `src/prefill/i8_gemm.cu`, `q8_gemm.cu` | Quantized GGUF experts (i-quants, K-quants, Q5_0/Q5_1/Q8_0, NVFP4) multiplied without dequantizing | int8 MMA | P | Q8_0 dense on int8 tensor cores: 15.6K -> 17.9K tok/s at 32K (5090, Q8_0 experts; 0.7.2) |
| M14 | **Peer card tier, copies of the main card's experts, persistent peer kernel** | `src/core/peer_experts.cpp`, `dec_moe_peer.cuh`, `dec_moe_tile.cuh`, `dec_moe_peer_t_m*.cu`; `-DPEER_ADA=ON` for one sm_89 peer (`CMakeLists.txt:33,908`, `src/program/gpu_select.cpp:176-182`) | A second card holds experts and computes their rows; rows cross through mapped host memory | Peer must be sm_120, or sm_89 with the build flag. Nothing older | D, P | none for Qwen4 ("neither is measured on this model") |
| M15 | **Lazy GDN commit and L2 prefetch of the next layer** | `record_moe.cpp:95-137` (`gdn_commit_lazy`, `GdnLazyPf`), `src/kernels/cuda/gdn_window.cu`, `gdn_commit.cu` | While a layer waits for off-card rows, the card commits the next GDN layer and pulls the next layer's weights into L2 | - | D | none |

**Whole-engine figures in the repo** (`docs/community/runs/qwen4-35b-a3b/*.json`, preset community-1, `--kv int8 --max-context 66661`, one card). `decode` = the file's `decode_tps`, then conversation / structured / prose:

| Card | Pack | Runs | decode_tps | conv / struct / prose | 16K read |
|---|---|---|---|---|---|
| RTX 5070 12 GB | NVFP4 | 9 | 290 - 410 | 152-249 / 392-557 / 152-208 | 4.9K - 12.0K |
| RTX 5070 Ti 16 GB | NVFP4 | 20+ | 381 - 569 | 199-373 / 523-777 / 186-275 | 7.4K - 16.2K |
| RTX 5070 Ti 16 GB | **Q8_0** | 1 (`0ff0ba9df041`) | 326 | 185 / 425 / 187 | 9.6K |
| RTX 5080 16 GB | **Q8_0** | 1 (`095ddda48364`) | 333 | 167 / 448 / 185 | 10.6K |
| RTX 5060 Ti 16 GB | MXFP8 | 2 | 194 - 204 | 98-121 / 258-267 / 99-113 | 4.3K - 6.2K |
| RTX PRO 6000 96 GB | NVFP4 | 5 | 644 - 952 | 326-554 / 881-1,309 / 283-458 | 17.5K - 28.7K |
| RTX PRO 6000 96 GB | MXFP8 | 2 | 693 - 705 | 439-450 / 872-927 / 368-395 | 18.2K - 19.7K |

The owner's "220 -> 550 tok/s on an RTX Pro 6000" is consistent with the conversation column (440-554) [inferred]. There is **no 12 GB run with Q8_0 and no all-resident Q8_0 run** in the repo.

---

## 3. Weight-format coupling

### 3.1 Which mechanisms need which expert format

| Needs NVFP4 (type 40) or MXFP8 (type 46) experts | Works with GGUF Q8_0 / K-quant experts |
|---|---|
| M1 expert tiles (`tile_format` returns 0 for every other type: `expert_resources.cpp:42-50`) | M2 device-planned tail, for the pairs in 3.3 |
| M12 FP4 / MXFP8 prompt experts | M3 PDL, M4/M5 dense and wide int8 tensor-core products |
| `dec_moe_glue` at 2048 x 512 (`dec_moe_host.cuh:38`: NVFP4 only at this width) | M8 drafters (need the `dflash2` / `mtp` sections), M9 K/V formats, M10/M11 batching |
| Peer tiles (`moe::tile_layout_ok`) | M13 MMQ prompt experts, M14 peer with `native_expert_grouped`, M15 |
| M6 `hc_fp8` and M7 `head_i8` need a BF16 checkpoint, not a format of experts | CPU miss kernels (`src/kernels/cpu/kq_avx2.cpp`, `expert.cpp`, q8_1 activations) |

Exact formats: NVFP4 = 64 values in 36 bytes (four UE4M3 scales + 32 code bytes), blob `[gate | up | down]` + FP32 tail `{s_gate, s_up, s_down, 0}` (`include/basalt/kernels/moe_ffn.hpp:5-7`); 1,769,472 + 16 bytes per expert, 16.88 GiB for the model. MXFP8 = per 32 values one UE8M0 scale + 32 E4M3 codes, 3,244,032 bytes per expert, 33.2 GB (`docs/model-file/qwen4-35b-a3b.md`).

### 3.2 What the repo offers for other formats

| Route | Command | Input needed | Experts become | Tiles (M1)? |
|---|---|---|---|---|
| **GGUF pass-through** | `convert.py --gguf X-00001-of-N.gguf --compat-bf16 --sections-from Qwen4-35B-A3B-NVFP4.basalt --name ... --out X.basalt` (`docs/model-file/qwen4-35b-a3b.md`, EXL3 section; `docs/model-file.md`) | GGUF + the published pack for drafter and vision | **unchanged bytes**: `tools/convert/model_sections.py:329-381` (`Experts.chunks` concatenates each expert's gate, up, down slices) | **No** |
| MXFP8 from BF16 | `convert.py --checkpoint Qwen4-35B-A3B --experts-mxfp8 0-39 --dense-q8-0 --ple-q q8_0 --head-i8 --drafter ... --out ...MXFP8.basalt` | Qwen's BF16 checkpoint; refused without `--checkpoint` (`convert.py:2012`) | MXFP8, rounded once from BF16, 2.66% relative RMS (Q8_0 0.56%) | Yes |
| NVFP4 calibrated | five steps with `qwen4_expert_stats.py` (vLLM), `--expert-stats`, `--expert-device cuda` | BF16 checkpoint + calibration data | NVFP4 with GPTQ error feedback | Yes |
| NVFP4 from other checkpoints | `convert.py --checkpoint` on RadixArk's NVFP4 or Qwen's FP8 safetensors | that checkpoint | NVFP4 (FP8 is "dequantized and rounded to NVFP4 once") | Yes |
| EXL3, STQ-Trellis | `--exl3`, `tools/convert/stq_pack.py` | their own checkpoints / BF16 | trellis types 192..212 | No (own kernels) |

Nothing in `tools/` reads Q8_0 expert blocks and writes NVFP4 or MXFP8. The published 8-bit pack (`Qwen4-35B-A3B-MXFP8.basalt`, HF `jesdga/Qwen4-35B-A3B-Basalt`) is the ready-made "8-bit on tiles" option; it is not our Q8_0 weights.

**[inferred]** A Q8_0 -> MXFP8 transcoder is feasible as our own tool (dequantize Q8_0, round with the rule of `C.ExpertsMxfp8`, `convert.py:1380`), at the price of a second rounding (Q8_0's 0.56% then MXFP8's 2.66%). Unmeasured. On a 12 GB card it buys tiles but not residency: an MXFP8 expert is 3.24 MB, a Q8_0 one 3.34 MB [computed].

### 3.3 Exactly how a Q8_0 GGUF runs in Basalt

1. Convert with the pass-through route. The pack gets the GGUF's experts, dense projections, head and n-gram table as they are, plus the published pack's `dflash2`, `mtp/draft_vocab` and vision. It gets **no** `hc_fp8`, `dense_i8`, `head_i8` ("the published pack's own roundings ... are not copied"); the MTP layer is left out when only `hc_fp8` held its matrices, so the pack drafts with DFlash 2 only (`docs/model-file/qwen4-35b-a3b.md`, last bullets). The engine then reads hyper-connections from `hc8` int8 copies, the head from `output.weight`, dense from the GGUF tensors (same file, "A pack without `hc_fp8`...").
2. Decode, experts on the card: `native_expert_grouped` (`src/kernels/cuda/iq_kernels.cu`, formats `GU_FMTS` / `D_FMTS` at lines 773-774; dp4a on q8_1 activations), driven by the device-planned tail when the format pair is in `DM_PAIRS`. Windows wider than 8 columns: M5.
3. Decode, experts off the card: CPU pool (`src/models/qwen4exp/decode/expert_dispatch.cpp`, `expert_pool_dispatch_multi`); no PCIe share for a lone request since 0.7.2.
4. Prompt: experts through MMQ (M13), Q8_0 dense on int8 tensor cores.

Format pairs (gate/up type, down type; ggml ids 8 = Q8_0, 12 = Q4_K, 13 = Q5_K, 14 = Q6_K, 7 = Q5_1) the device-planned tail accepts: (8,8), (14,14), (14,8), (13,8), (13,14), (12,8), (12,7), (12,14), (12,13) (`dec_moe.cuh:1147-1153`). For our three files:

| Our weights (FINDINGS line 765-766) | Pair | Grouped kernel | Device-planned tail |
|---|---|---|---|
| Q8: ggml-org Q8_0 | (8,8) | yes | yes |
| Q6: Unsloth UD-Q6_K_XL, Q6_K everywhere | (14,14) | yes | yes |
| Q4: ggml-org Q4_K_M, Q4_K gate, up **and down** | (12,12) | yes (12 is in `D_FMTS`) | **no**: (12,12) is not listed, so the start logs "the device-planned MoE tail is off: an expert format the kernels do not cover" and windows are host-planned **[inferred from the lists; not run]** |

Residency on the 12 GB 5070 [computed, from "fixed non-expert VRAM overhead is about 4.5 GiB with DFlash 2" in `docs/models/qwen4-35b-a3b.md` and blob sizes]: about 6.5-7 GiB for experts before K/V = roughly 2,100-2,250 of 10,240 Q8_0 experts (21%), 2,700 Q6_K (27%), 3,900-4,200 Q4_K or NVFP4 (40%). The rest is computed on the CPU, which is where the M10s were worth +18% to +53% in our tree (FINDINGS Step 9 table).

**Consequence [inferred]:** with Q8/Q6/Q4 GGUF weights, Basalt's advantage over our tree is M2, M3, M4/M5, M8, M10, M13 and M15, not the FP4 tensor-core experts. How much that is on a 12 GB card is not in the repo and must be measured (6, step 0).

---

## 4. Retrofitting Basalt mechanisms into our tree

### 4.0 What our tree already has, and what our 5070 build leaves out

UP contains its own versions of several mechanisms: `engine/src/kernels/cuda/nvfp4_decode_sm120.cu` (424 lines; `nvfp4_decode_sm120_grouped`, NVFP4 experts as int8 MMA on q8_1 activations, up to 8 tokens a group, called from `native_expert_grouped` at `engine/src/kernels/cuda/iq_kernels.cu:7127`), `engine/src/prefill/moe_fp4_tc.cu` (611), `dense_fp4_tc.cu` (467), `moe_fp8_mxf_tc.cu` (791), `engine/src/kernels/cuda/dense_i8_tc.cu` (1,814; `dense_i8_tc_mmvq`, Q8_0 / Q4_K / Q5_K / Q6_K dense for T = 1..16 on int8 tensor cores, default on for sm_80+), the sm_120 switch set (`engine/include/strata/core/sm120_series.hpp`, `bw_dense_defaults.hpp`), PDL (`PdlScope` in `engine/src/core/verify.cpp`), an all-resident graph, and `engine/include/strata/core/peer_autonomous_policy.hpp` (a host-free peer window, sm_120 main card only). It has no `DmRing`, no `window_gemm` / `q8_mma`, no A16 expert tiles, no `hc_fp8`, no K/V pool (grep over `engine/src/{core,kernels/cuda,prefill,program}` and `engine/include/strata`).

`b120` (`~/ai-tools/strata/build/build-b120.sh`) is CUDA 12.9.1, `-DCMAKE_CUDA_ARCHITECTURES=120-real`. `engine/cmake/backends/cuda.cmake:102` builds the FP4 target only for CUDA >= 13.0, so `b120/build.ninja` compiles `nvfp4_decode_sm120_absent.cpp`, `moe_fp4_tc_absent.cpp`, `dense_fp4_tc_absent.cpp`, `moe_fp8_mxf_tc_absent.cpp`; the configure log also says "no ggml in this build (own CPU pool, no MMQ...)". Only `cuda12` and `cuda129` toolkits exist on the box. This only matters for NVFP4 / MXFP8 weights.

### 4.1 Per mechanism

| # | Contained patch? | Files it would touch in OURS | Conflicts with patches 0001-0021 | Verdict |
|---|---|---|---|---|
| M1 expert tiles | Kernels are self-contained (`expert_tile.cuh` 515, `expert_tma.cuh` 331, `moe_tile.cu` 381, `expert_plan.cu` 207, `expert_rows.hpp`, `fp4_cvt.cuh`). Host side is not: our hit path hands `native_expert_grouped` q8_1 rows, the tiles want the float rows | new files under `engine/src/kernels/cuda/`; `engine/cmake/backends/cuda.cmake` (add to `strata_pf_fp4`, line 122); `engine/src/kernels/cuda/iq_kernels.cu` (~7127) or `engine/src/core/verify.cpp` for the float rows | `cuda.cmake` is touched by 0003 (one line, no overlap). None with `remote_experts.cpp`, `generate.cpp`, `expert_source.cpp` | Possible, but **useless for Q8/Q6/Q4 GGUF**. Only with NVFP4/MXFP8 weights, where UP's own `nvfp4_decode_sm120` should be tried first (needs only a CUDA 13 build) |
| M2 device-planned tail | **No.** ~2,850 lines of `dec_moe*.cuh` plus the verifier's graph, residency tables, mapped rings and doorbells | `engine/src/core/verify.cpp`, `verify.hpp`, `engine/src/core/expert_source.cpp` 5395-6021 (pool dispatch), `engine/src/program/generate.cpp` | **Direct**: the pool dispatch at `expert_source.cpp:5403, 5467, 5813, 6021` is where our helper `begin` / `finish` calls sit (0002, 0010, 0013); `generate.cpp` carries 0002, 0010, 0013, 0018-0021 | Needs Basalt's structure. Do not retrofit |
| M3 PDL | Already in UP. Individual chains could be copied kernel by kernel | per kernel | none | Nothing to do until a profile names a kernel |
| M4 window_gemm / q8_mma | Kernels self-contained (`window_gemm.cu` 469, `.cuh` 451, `q8_mma.cu` 662). They need "Q8 planes" (codes then fp16 scales, `wgemm::q8_planes`) and bf16 activation rows: a second weight image and a second activation path | new kernel files; `engine/src/core/verify.cpp`, `native_dense.cpp`, `weights.cpp` | none with our patches | Medium work for an unknown gain: UP's `dense_i8_tc` already runs the same projections on int8 tensor cores. Only after a profile shows dense projections dominate |
| M5 wide int8 GEMV | Yes: `native_mmvq_wide_q80.cu` (221), `_kquant.cu` (464), `_common.cuh` (128), one dispatch in `engine/src/kernels/cuda/native_mmvq.cu` | those + cmake | none | Low value **[inferred]**: `dense_i8_tc_mmvq` covers T up to 16 already, and our windows hold up to 8 rows (configure log). Its bitwise claim is against Basalt's one-column kernel, not ours |
| M6 hc_fp8, M7 head_i8 | No: new pack sections from a BF16 checkpoint plus kernels (`hc_fp8_mix.cu` 1,074, `hc_fused.cu` 2,210) | weights loader, verify, prefill | 0012 / 0015 touch `prefill.cpp` | Not for GGUF weights |
| M8 drafter | Partly. UP has DFlash 2 and a draft vocabulary; ours is patched for the Qwen4 geometry | `engine/src/core/dflash2.cpp`, `engine/src/kernels/cuda/dflash2.cu`, `engine/include/strata/kernels/dflash2.hpp` | **0001** touches all three | Compare acceptance and draft length first (both engines log them); port single changes only if Basalt's are clearly higher on the same prompts |
| M9 K/V formats | No (attention kernels + K/V layout). UP has int8, fp8, k8v4, q4_0 (`docs/QWEN4_35B.md:87-88`) | - | - | Skip |
| M10 batching + K/V pool | **No.** It is the serve runtime | `generate.cpp`, `session.cpp`, `layer.cpp`, Python server | 0018-0020 implement another approach in `generate.cpp` | Needs Basalt's structure |
| M11 two chains | Our 0018 is the same idea on one card | - | - | Nothing to take; Basalt's version requires all experts in VRAM |
| M12 FP4 prompt | UP has its own; needs CUDA 13 build and NVFP4 weights | build only | none | Build flag, not a port |
| M13 MMQ prompt | UP removed llama.cpp's MMQ in 0.2.16 and has own prompt kernels (`cuda.cmake:94`) | - | 0012, 0015 in `prefill.cpp` | Skip |
| M14 peer copies, M15 lazy commit | No (tier manager `expert_tier.cpp` 2,503 lines; verifier graph) | - | - | Skip |

**New kernel worth considering in our tree (not in Basalt either) [inferred]:** a grouped Q8_0 / K-quant expert kernel on int8 tensor cores for the VRAM hits, modelled on UP's `nvfp4_decode_sm120.cu` (one pass over the weights for up to 8 tokens of a group, `mma m16n8k16/k32 .s8`) with the exact k-masked trick of Basalt's `native_mmvq_wide_q80.cu`, hooked at `iq_kernels.cu:7127` beside the NVFP4 case. Touches only `engine/src/kernels/cuda/` and `cuda.cmake`; no conflict with any of our patches. Its value depends on how much of a decode step the hit kernel takes on the 5070 (`strata::dispatch::kernel(kExpert, ...)` at `iq_kernels.cu:7122` already counts those calls).

---

## 5. Porting our patches onto Basalt

Hard limits first: a Basalt process refuses any card that is not 12.0 / 12.1 (`src/core/device.cu:275-279`), a peer may be sm_89 at most (`-DPEER_ADA=ON`), and CUDA 13 has no sm_50 target. So the M10s can only ever be reached **from another process**. That is exactly the shape of 0021.

| Patch | What it is | On Basalt |
|---|---|---|
| 0001 DFlash 2 Qwen4 geometry | `dflash2.cpp/.cu/.hpp` | Not needed: Basalt has its own Qwen4 DFlash 2 |
| 0003 / 0004 sm_50 floors | cmake + `device.cu` | Not applicable to the main process. Stay in the helper build |
| 0002, 0005, 0009, 0013, 0014, 0016 helper count, profile, groups, staging, keep-warm | `remote_experts.cpp/.hpp`, `expert_source.hpp`, `generate.cpp` | Stay in the **helper process**, which remains our Strata `b50` binary started with `STRATA_REMOTE_SERVER=<tag>` (`RemoteExperts::ipc_server_main`). No port |
| 0006, 0007, 0008, 0010, 0011, 0017 planar Q8 / K-quant M10 kernels, slices | `remote_expert_opt.cu`, `remote_experts.cpp` | Same: unchanged inside the helper process. They read the expert blob as GGUF blocks; a pass-through pack holds the same bytes (3.2) **[inferred: same layout `[gate | up | down]`, to be checked byte for byte on one expert]** |
| **0021 helper process over shared memory** (`coexist/remote_ipc.inc`) | Client: `RemoteExperts::ipc_preflight / ipc_open / ipc_begin / ipc_finish / ipc_close`; wire ops `OP_INIT, OP_PREFLIGHT, OP_OPEN, OP_BEGIN, OP_FINISH, OP_CLOSE`, 64 MiB segment `/dev/shm/strata-ripc-<tag>-<n>` per helper GPU | **New client in Basalt, about 300-400 lines [inferred]**, in `src/models/qwen4exp/decode/expert_dispatch.cpp`: `expert_pool_dispatch_multi` already has the three calls we need for a peer, `d.peer->has(layer, e)` (lines 155-260), `d.peer->launch(layer, x_f, ids, n_tok, k, kind, err, out)` (269) and `d.peer->finish(out, err)` (380), with `kind[i] = 2` for rows another tier owns. Our `begin(layer, x_f, ids, n_tok, k, kind, host_res, err)` / `owns(i)` / `finish(out, err)` / `holds(layer, e)` (`engine/include/strata/core/remote_experts.hpp`) have the same shape. Also: a flag or env in `src/models/qwen4exp/flags.cpp`, opening the channels in `src/models/qwen4exp/load/peers.cpp` or `sessions.cpp`, and marshalling the layout: `OP_INIT` sends Strata's `cpu::NativeFmt` array raw (`remote_ipc.inc`, `LayWire`), and Basalt's `NativeFmt` has other fields (`gu_act`, `up_type`), so the client must write Strata's struct |
| ... its interaction with M2 | | **The real risk.** With the device-planned tail on, the tier of every routed expert is decided on the card from `res0` / `res1` tables (`DmRouteArgs`, `dec_moe.hpp`), and the host only serves entries of kind -1. A helper process must be fed from that CPU share: split the kind -1 entries between the CPU pool and the helper inside the host loop. Whether the host side of the tail still passes through `expert_pool_dispatch_multi` was **not traced**; if not, the hook moves into `src/models/qwen4exp/decode/verify/expert_execution.cpp` |
| 0012, 0015 helper share of prompt reading | `prefill.cpp`, `pf_helper_share.hpp` | Drop. Not available through the IPC proxy even in our tree (`remote_ipc.inc` header), and FINDINGS Step 9: the M10s never helped prompt reading |
| 0018 same-card real stage (`STRATA_SPLIT_SAME_REAL`) | `generate.cpp` ~5015-5060 | Hard. Basalt refuses a card listed twice (`src/program/gpu_select.cpp:137`) and its pipelined batch starts only when every expert of both stages is in VRAM, the opposite of our case. Would touch `gpu_select.cpp`, `src/models/qwen4exp/load/split.cpp`, `serve/batch.cpp`, `load/cache_size.cpp`. First measure whether M10 batching makes it unnecessary |
| 0019 `STRATA_PW_WITH_HELPERS` | `generate.cpp` | Only meaningful after the helper client exists; then re-derive, not port |
| 0020 `STRATA_BATCH_DF2_MAX_BUSY` | `generate.cpp` | Probably not needed **[inferred]**: `batch_confident_shares` (`src/program/serve/batch_plan.hpp:51-67`) already cuts draft rows as the busy share of the slots rises |

Also to carry over: the coexistence setup (`coexist/prep_nvidiao.py`, `nvo-run.sh`, `nvo_shim.c`) is engine-independent; a Basalt binary would be started through `nvo-run.sh` like `nvo-strata-b120.sh` does. Basalt's prebuilt archives need glibc 2.38 and GCC 13's libstdc++ (`README.md`, Requirements).

---

## 6. Recommended order of work

Nothing below has been measured on our hardware. Gains are unknown until step 0; risks are my estimates.

| Step | Work | Why here | Risk | Needs |
|---|---|---|---|---|
| **0a** | Baseline of OURS `b120` on the 5070 alone: Q8, Q6, Q4, screen + full tiers, 1 and 4 slots; record expert residency and the `kExpert` dispatch counts | Every later number is a ratio to this. Not in any ledger yet | none | free GPU time |
| **0b** | Stock Basalt 0.7.3 on the 5070: (i) published NVFP4 pack = ceiling (repo: 290-410 decode_tps on this card), (ii) our Q8_0 GGUF through the pass-through converter, (iii) Q6 and Q4 GGUF the same way | Decides the whole direction: (ii) vs 0a says what Basalt's format-independent machinery is worth with 21% residency; (i) vs (ii) says what NVFP4 would add | Low-medium: CUDA 13 toolkit install, GCC 13 / glibc 2.38, run inside the `nvo` namespace, 26-46 GB pack download; ggml-org split GGUFs may not convert as shipped (docs only name Unsloth's and bartowski's Q8_0) | disk, CUDA 13 |
| **0c** | Same prompts through `tools/strata-probe.py` on both engines; note drafter acceptance and draft length | Basalt's speed includes its drafter; our quality floor is known only for our engine | low | - |
| **1** | Rebuild `b120` with CUDA 13 (FP4 target on, `cuda.cmake:102`); no source change | Costs a build; is the supported toolchain for sm_120 upstream; prerequisite for any NVFP4/MXFP8 test in our tree | low (upstream ships cuda13 builds; our patches do not touch the FP4 files) | CUDA 13 |
| **2** | Decide by 0b. **If Basalt-with-GGUF beats OURS clearly on the 5070 alone:** go to 3. **If not:** stay on OURS, go to 5 | | | |
| **3** | Helper client in Basalt (section 5, 0021): first with the device-planned tail forced off (host-planned windows, hook in `expert_pool_dispatch_multi`), Q8 only, one M10 GPU, compare answers with the helper off | Smallest change that brings the M10s to Basalt; server side unchanged | **Medium-high.** Unknowns: struct marshalling, blob layout equality, window sizes (Basalt's pool dispatch accepts windows up to `kVerifyMaxT` = 256 rows and the device-planned tail up to 32, `include/basalt/models/qwen4exp/kernels/verify_kernels.hpp:25,45`; our helper's `CAP` and `kWindowMaxT` come from a build whose windows hold 8 rows), and how much speed the host-planned mode gives up | 0b done |
| **4** | Helper share with the device-planned tail on | Recovers M2 while keeping the M10s | **High.** Touches the verifier's host loop; not traced in this analysis | step 3 working |
| **5** | (OURS path) int8 tensor-core grouped expert kernel for Q8_0 / Q6_K / Q4_K hits (4.1, last paragraph) | Contained, no patch conflicts, benefits all three quants | Medium: exactness against the dp4a kernel must hold bit for bit (our SQL oracle and probe catch drift); gain bounded by the hit kernel's share of a step from 0a | 0a profile |
| **6** | Optional, either path: 8-bit on tiles. Try the published MXFP8 pack on Basalt first (no work); only if it wins, consider a Q8_0 -> MXFP8 transcoder | Tiles are the one mechanism GGUF weights cannot reach | Medium; quality cost of double rounding unmeasured; residency unchanged on 12 GB | 0b |
| - | Not recommended: retrofitting M2 or M10 into OURS | Both need the verifier / serve structure and collide with 0002/0010/0013/0018-0021 in `expert_source.cpp` and `generate.cpp` | high | - |

**Must be measured before any code:** 0a and 0b(ii). The repo's own data cannot answer the central question, because every Q8_0 run in it is on a 16 GB card with about a third of the experts resident, and no run combines Basalt with a slow-CPU-route helper tier.

**Not established by this analysis**

- No Basalt code was compiled or run; all format-coverage statements for our GGUF files come from reading the format lists.
- Whether ggml-org's Q8_0 and Q4_K_M files and Unsloth's UD-Q6_K_XL convert with `convert.py --gguf` as shipped.
- Where exactly the host serves the CPU share when the device-planned tail is on (section 5).
- Speed of Basalt's grouped Q8_0 expert kernel against ours: both descend from the same pre-fork code and have diverged for two months.
- `docs/architecture/continuous.md` and `multi-gpu.md` were not read in full here; `batching.md` was read to line 120 plus lines 262-270.
