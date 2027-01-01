# Mistral 5 Nano 95B Q4 with two M10s

[Measured SQL and vision results](../../../results/mistral-5-nano/README.md) · [Recorded native CLI profiles](profiles.json) · [Model checksums](models.sha256)

I built on [ABagOfPotato's NemoChonk peer farm](https://github.com/ABagOfPotato/NemoChonk-95B-on-a-RTX-4000-Tesla-M10/tree/92dd0179441fbcce9fe6cc0627cad00690e64be3) for [Strata](https://github.com/Niko1221/Strata/tree/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2). This is a separate build from the Qwen4 Turing presets. The patches here contain my changes on top of that contributor patch. The upstream [MIT notice](STRATA-LICENSE.txt) is included.

## Pick a profile

| Profile | Build | Context limit | Vision | Use |
|---|---|---:|---|---|
| `default` | r16 | 16,384 | CUDA | Fast prompt reading and image batches |
| `long` | r15 | 163,840 | Off | All three SQL prompts in one process |
| `draft` | r15 | 16,384 | CUDA | Q8_0 multi-token prediction at depth three |
| `reference` | r15 | 16,384 | CUDA | BF16 helper activations and higher-precision vision for comparison |

Logical GPU 0 is the Quadro RTX 4000. It runs all 40 blocks, including attention, dense and shared work, routing, vision and the busiest experts. GPUs 1–4 are the four dies on one M10 and GPUs 5–8 are the other board. Both boards have distinct expert lists. Each die on one board gets the same IDs as the other three, with a different quarter of every expert.

The model selects ten of 512 experts per routed layer across 28 layers. Each expert has a 768-wide input, a 4,096-wide intermediate projection with clamped squared ReLU, and a down projection. Each die takes 1,024 intermediate rows and the same 1,024 down-projection columns. Both dimensions align with the 32-value MXFP4 blocks. The Quadro adds the partial results in FP32. The released profiles keep the full base expert set in VRAM. Loading uses temporary host buffers and the vision profiles also cache projector data in RAM.

The first patch adds the two-board layout, grouped kernels that reuse decoded weights, checks against unsliced experts, overlapping layer reads and the CUDA vision path. The second adds SM50 arithmetic schedules. The default uses four independent integer sums and precomputed activation offsets (schedule 8). The higher-precision profile still uses the Quadro Tensor Core path. It tests sensitivity to the helper and vision settings.

## Build on Linux

I used GCC 13, CMake, Ninja and CUDA 12.4 for SM50 and SM75. Start at the root of this repository. Use a new working directory for the source and the two builds. Only the peer-farm patch is needed from the contributor repository.

```bash
set -e
nano="$PWD/engines/turing/mistral-5-nano"
lab="$(mktemp -d)"
echo "$lab"
git clone https://github.com/Niko1221/Strata.git "$lab/strata"
git -C "$lab/strata" checkout --detach 1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2
git clone https://github.com/ABagOfPotato/NemoChonk-95B-on-a-RTX-4000-Tesla-M10.git "$lab/peer"
git -C "$lab/peer" checkout --detach 92dd0179441fbcce9fe6cc0627cad00690e64be3
cd "$lab/strata"
git apply "$lab/peer/patches/m10-peer-farm.patch"
git apply "$nano/01-dual-m10.patch"

export CUDA_HOME=/usr/local/cuda-12.4
export PATH="$CUDA_HOME/bin:$PATH"
export CC=gcc-13 CXX=g++-13 CUDAHOSTCXX=g++-13 CUDACXX="$CUDA_HOME/bin/nvcc"
build_nano() {
    (cd engine/src/nemochonk && sha256sum -c "$nano/$1.sha256")
    cmake -S engine -B "$lab/$1" -G Ninja \
      -DCMAKE_CUDA_FLAGS=-D_AMXTILEINTRIN_H_INCLUDED -DCMAKE_BUILD_TYPE=Release \
      -DSTRATA_ENABLE_CUDA=ON '-DCMAKE_CUDA_ARCHITECTURES=50;75' \
      -DSTRATA_EXPERIMENTAL_SM60=ON -DSTRATA_GEOMETRY=q4_lite \
      -DSTRATA_BUILD_TESTS=OFF -DSTRATA_BUILD_NEMOCHONK=ON
    cmake --build "$lab/$1" --target strata-nemochonk -j 3
}
build_nano r15
git apply "$nano/02-sm50-schedule.patch"
build_nano r16
```

Build r15 before applying the second patch. Its binary remains usable after building r16. To rebuild r15 later, use a separate source tree with just the contributor and first local patches.

## Prepare an input batch

Get the files listed in [models.sha256](models.sha256) from [Unsloth's pinned GGUF release](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/tree/230bd63684ec5070de38c6feecec8ce2767de429). Keep both shards under `UD-Q4_K_XL/`. The F16 projector and Q8_0 draft sit directly under the model directory. Only the draft profile needs the draft. The following checksum command checks all four files.

```bash
models=/path/to/model-directory
(cd "$models" && sha256sum -c "$nano/models.sha256")
python3 "$nano/prepare.py" long "$lab/long-sql" \
  --models "$models" --binary "$lab/r15/nemochonk/strata-nemochonk"
python3 "$nano/prepare.py" long "$lab/context-sql" --contexts \
  --models "$models" --binary "$lab/r15/nemochonk/strata-nemochonk"
python3 "$nano/prepare.py" default "$lab/short-sql" \
  --models "$models" --binary "$lab/r16/nemochonk/strata-nemochonk"
```

The helper writes a separate directory per batch. It prepares the native engine arguments, checks the SQL prompt hashes, and writes `jobs.tsv`, numbered questions and `run.sh`. Use `context-sql` to reproduce the 65,536- and 131,072-token measurements. It removes evenly spaced archived log rows from the long SQL input, preserving the three current files and the question. The engine resets sequence state and generates a separate answer at each length.

The short SQL batch keeps the projector loaded. The original mixed runs asked image questions first, so a fresh SQL-only invocation can have different warm-up costs. To prepare one image question instead, append `--image /path/to/image.png --prompt "Describe the image"` with a fresh directory and a vision profile.

## Check placement and cooling before running

Set `CUDA_VISIBLE_DEVICES` to the nine comma-separated GPU UUIDs in the physical order described above. Verify the assignment locally with `nvidia-smi --query-gpu=index,name,pci.bus_id,uuid --format=csv`. The generated script checks the count only.

The lab used external monitoring, directed intake airflow, 34 W per M10 die and 125 W on the Quadro. The monitor stopped a run on thermal slowdown, M10 temperature at 78 °C, Quadro temperature at 85 °C, aggregate GPU power at 430 W, or loss of the 2,400 RPM intake minimum. These are the test conditions on this workstation. **The generated script only launches the engine.** Keep cooling, limits and independent thermal monitoring in place on your host.

Run one prepared batch at a time under your monitor, for example `bash "$lab/long-sql/run.sh"`. Look for the Quadro on logical GPU 0 with blocks 0–39, eight M10 entries with group and quarter IDs, and 14,336/14,336 VRAM experts (14,848 with draft). The long profile uses [cal02.csv](cal02.csv). The others use [mixed.csv](mixed.csv), which combines measured routes from text, an equipment description and a house image.

Read `answer-1.txt` and subsequent files in the batch directory. The output includes prompt and generation timings. See [the SQL checks](../../../tests/strata-bench.py) and [recorded results](../../../results/mistral-5-nano/sql.csv) for comparison.
