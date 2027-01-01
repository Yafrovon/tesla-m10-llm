# Reproduce the Q8 M10 setups on Linux

For **Mistral 5 Nano 95B Q4** with a Quadro RTX 4000 and two M10s, use the [separate Strata build and four measured profiles](turing/mistral-5-nano/README.md). The presets below cover Qwen4 Q8.

Choose your main GPU below. Its guide lists the presets and an example command. Run the shared scripts from `engines/`. The source archives and M10 helper code are included in [shared/](shared/README.md). Download weights separately.

| Primary | Build | One M10 | Two M10s, single request | Two M10s, concurrent |
|---|---|---|---|---|
| [GTX 1080](pascal/README.md) | `pascal` | `1080-one` | `1080` | `1080-8` |
| [Quadro P4000](pascal/README.md) | `pascal` | `p4000-one` | `p4000` | `p4000-8` |
| [RTX 2070 SUPER](turing/README.md) | `turing` | `2070s-one` | `2070s` | `2070s-8` |
| [RTX 5070](blackwell/README.md) | `blackwell` | `5070-one` | `5070` | `5070-8` with seven active requests |
| [Radeon RX Vega 56](vega/README.md) | `vega` | `vega-one` | `vega` | `vega-8` |

These recommendations prioritize short Q8 generation for one user or aggregate throughput for several users. Run `python3 launch.py list` for all 27 presets. A number at the end denotes configured slots. The word `one` denotes one physical M10. All setups use a single primary.

**Upgrading from the old layout?** Rebuild from `engines/` and recreate the virtual environment there. You can reuse weights with `--models ready/models` if you kept the old default model directory.

## 1. Build once per GPU family

Use Linux x86-64, Python 3.12, CMake, Ninja, Git, Bash, util-linux (flock), a C++20 compiler and the matching GPU development toolkit. The lab used GCC 13, CUDA 12.4 for Maxwell, Pascal and Turing, CUDA 13.0 for Blackwell and ROCm 6.3.4 with gfx900 rocBLAS kernels for Vega. The HIP path needs access to /dev/kfd and the render device. Allow substantial system RAM for the PLE table, pinned memory and, where enabled, 31.88 GiB for experts. The WRX80 has 192 GiB. Ensure the OS allows locking the required memory.

```bash
cd engines  # from repository root
export CUDA12=/usr/local/cuda-12.4
export CUDA13=/usr/local/cuda-13.0
export ROCM_PATH=/opt/rocm-6.3.4
export JOBS=8
family=pascal    # or turing, blackwell, vega
bash build.sh "$family"
python3 -m venv .venv
source .venv/bin/activate
src="build/$family/src"
if [ "$family" = blackwell ]; then
    python -m pip install -r "$src/requirements.txt"
else
    python -m pip install -r "$src/terminal/requirements.txt"
fi
```

Set the toolkit paths you use before building and launching. Skip unrelated exports. The build verifies checksums and creates a private tree under `build/`. Keep the tree in place. To rebuild changed sources move that family's build directory aside. Only the Blackwell main process uses CUDA 13. Vega and Blackwell each automatically build a matching CUDA 12 M10 service. Their relay uses 64 MiB of /dev/shm per die. Allow at least 512 MiB free for eight dies.

**5070 driver prerequisite.** The tested machine used separate driver namespaces. Review the [driver setup](../drivers/5070-m10/README.md) first. Supply an already configured, executable wrapper using `--wrapper /absolute/path/to/nvo-run.sh` when the primary requires it. The wrapper must preserve the Basalt environment. The helper runs outside that wrapper. This package performs no driver installation or rebinding.

## 2. Prepare weights

You may supply the prepared files listed below using `--models /absolute/path` and skip conversion. Otherwise use the Hugging Face CLI (`hf`) or download the same files manually. Allow space for the 59.4 GB source file and the converted weights. Use a fresh folder when changing inputs. Preparation reuses existing files.

```bash
python -m pip install huggingface_hub  # if hf is missing
mkdir -p models
hf download ggml-org/Qwen4-35B-A3B-GGUF Qwen4-35B-A3B-Q8_0.gguf --local-dir models
if [ "$family" = blackwell ]; then
    hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --local-dir models
else
    hf download RadixArk/Qwen4-35B-A3B-Dflash2 config.json model.safetensors --local-dir models/draft
fi
python prepare.py "$family" --models models
```

* Strata uses the original GGUF for PLE, `trunk.gguf` for the native model, `gguf-pack/` including its tokenizer and, for drafting, `qwen4-dflash2.q4_0-selq4.pack`. The auxiliary Q4 selector is compatible with the Q8 target. The lab draft pack is 222,655,488 bytes with SHA-256 `d6676db4a3979dc9ab930a7caec7c83928e9063f259180e05d90ca2d3b48e629`. The three Strata families can share prepared files.
* Basalt's converter uses the NVFP4 pack as a donor for auxiliary sections. Serve the resulting `Qwen4-35B-A3B-Q8_0.basalt`. A different donor or draft pack can change results.

## 3. Verify placement and launch

Inspect the GPU order with `nvidia-smi --query-gpu=index,pci.bus_id,name --format=csv`. Check the CUDA ordinals under PCI_BUS_ID. Each physical M10 contributes four adjacent entries in the **supplied list**. Pass the four dies of board A, then the four dies of B. Do not interleave boards. The launcher checks counts and duplicate ordinals. It cannot establish physical grouping from numbers alone.

```bash
# Example only. Main GPU 0, then M10 dies 1 through 8 in the same CUDA namespace.
python launch.py 1080 --main 0 --dies 1,2,3,4,5,6,7,8 --plan
python launch.py 1080 --main 0 --dies 1,2,3,4,5,6,7,8
```

Replace the preset and ordinals for your hardware. With one M10 use four entries. For Vega use the HIP primary index separately from CUDA, e.g. `python launch.py vega --main 0 --dies 0,1,2,3,4,5,6,7`. The same numbering works on Blackwell only if the primary and helpers have separate driver namespaces. Use `--plan` first. This mode prints the resolved settings without opening devices. The launcher starts a local server on 127.0.0.1, port 8094 by default, without authentication. Keep it local. Use Ctrl+C to stop it.

The launcher saves each session's configuration under `build/sessions/`. Inspect Strata's engine.log or Basalt's console and, for separate processes, helper.log. Confirm **four or eight positive expert fills**, with slices 0–3 on each physical M10, and actual helper work during generation. Check for a Q8 trunk, INT8 KV, prompt size, draft settings and any fallback warnings. A ready service alone proves only that the process started.

## 4. Compare a run

From a second shell at the repository root, get the server's model ID from `curl http://127.0.0.1:8094/v1/models`. Strata accepts the alias `qwen4`. Use the advertised ID on Basalt.

```bash
python3 tests/strata-bench.py --url http://127.0.0.1:8094 --model qwen4 \
  --prompts tests/prompts --oracle tests/score_research64.py --out run-local.json \
  short_python short_typescript medium_sql
```

Compare against [25 historical screens](reference.csv). Check all ten SQL assertions and the uncached input length. The three-task score is the harmonic mean of the three generated-token rates. SQL decode alone can be much higher. Blank means the historical record lacks the three-task screen. SQL on an eight-slot server measures a single request. For simultaneous traffic use the [concurrency harness](../tests/strata-conc.py). Compare the same slot count, active requests, prompt reuse and model pack.

For example, with an eight-slot Strata preset running, use the following from the repository root. Keep the rounds separate when comparing cold and repeated prompts.

```bash
python3 tests/strata-conc.py --url http://127.0.0.1:8094 --model qwen4 \
  --levels 1,2,4,6,8 --rounds 2 --max-tokens 256 --prompts tests/prompts --out run-waves.json
```

## Configuration notes

* **Pascal.** The GTX 1080 two-board presets keep routed weights in VRAM and leave the embedding and PLE in RAM. `1080-prefill` uses 4,096-token chunks and 35% streaming. The P4000 presets enable RAM expert backing. The first board alone has four slices, regardless of which Pascal GPU drives it.
* **Turing.** `2070s` uses 850 local slots and 512-token chunks. `2070s-balanced` trades a little decode speed for 4,096-token prefill with 40% streaming, full coverage and borrowing. `2070s-vram` and `2070s-vram-8` omit resident RAM experts. Keep the token embedding and PLE in RAM.
* **Blackwell.** The single-user two-board preset uses 32 rows and S19 direct summation. The eight-slot preset uses 64 rows, shared input and S20 helper summation. Keep the dispatch client and helper together.
* **Vega.** For two boards use `vega` for the short screen or `vega-general` for longer answers. Both retain 256-token prefill. Wider borrowed workspaces produced intermittent ROCm faults. They are excluded here.
* **Historical differences.** Each GPU folder contains a presets.json file with source run labels. `1080-one` reconstructs the B450 Pascal settings on the common one-board base. `2070s-one-8` lacks a saved SQL screen in the lab directory. S25 P4000 presets omit the second-primary IPC export. The combined sources include later changes than some runs, including the Pascal RAM switch, the Basalt dispatch code and Vega mode selection. Use the historical measurements as references. The [Precision 5820 study](../results/precision-5820/README.md) measured experimental Turing builds. The historical preset results predate the latest CUDA helper change.

## M10 CUDA dot products

The Pascal and Turing patches and the standalone Vega and Blackwell CUDA helpers carry [ABagOfPotato’s change from issue #1](https://github.com/Yafrovon/tesla-m10-llm/issues/1#issuecomment-7790618928). Each uses the pinned Strata header to select VMAD on Maxwell and native DP4A where available. Rebuild the affected family from a fresh build directory. Rebuilding Blackwell or Vega also requires moving the old `build/dispatch` or `build/helper` directory aside, respectively.

The [parity test](../tests/README.md#maxwell-dot-product-parity) used eight M10 dies and a Quadro RTX 4000. I checked that all four patches produce the same CUDA source. I ran inference on the 5820 with the Turing build. The other GPU families have source checks only for this change.

## Source provenance

The archives contain selected build, runtime and conversion files from [Strata f73230dbdb18](https://github.com/Niko1221/Strata/tree/f73230dbdb18) and [Basalt 3548683](https://github.com/jesdga95/basalt/tree/3548683). Their MIT licenses are included alongside the archives. Additional upstream notices are inside. Each patch applies once inside the extracted Strata engine directory or Basalt root. The build handles this automatically. Keep the historical numbered patches separate.

The standard helper and dispatch helper use the same M10 topology with different IPC handling. The one-board archive carries four earlier Strata files for the original host prefill path used on the GTX 1080 and Turing with one M10. The build relinks those three translation units and their IPC include against the same GPU kernels. The profile is a ranking of 10,240 layer/expert pairs collected over 45 varied prompts and the three benchmark prompts. It contains no prompt text. No model weights, driver binaries or private lab configuration are required from the original machine.
