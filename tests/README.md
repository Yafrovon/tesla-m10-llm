# Benchmarks

With an OpenAI-compatible inference server already running, execute from the repository root:

```sh
python3 tests/strata-bench.py --url http://127.0.0.1:5300 --model YOUR_MODEL --prompts tests/prompts --oracle tests/score_research64.py --out run-solo.json short_python short_typescript medium_sql
```

Start a fresh engine with the helper enabled and repeat using a new output filename. Keep weights, prompts, context and sampling settings fixed. Confirm ten SQL checks in each output. Use the harmonic mean of the three decode rates for the chart metric. Prompt reading has its own rate. The included long prompts support separate context tests. The standalone CUDA sources under `m10/` measure helper kernels; run them on the intended die.

## Maxwell dot-product parity

[ABagOfPotato's change in #1](https://github.com/Yafrovon/tesla-m10-llm/issues/1#issuecomment-7790618928) uses Strata's existing `STRATA_DP4A` path for the signed dot products in `q8p_dot4`, `kq_dot4`, `kq_dot8_4` and `kq_dot8_6`. CUDA uses byte-selecting VMAD instructions on the M10 and native DP4A on compute capability 6.1 and above. The same helper code is bundled in the Pascal and Turing builds and both standalone CUDA helper patches.

[The archived parity program](m10/vmad_parity.cu) contains the scalar and revised function bodies used for the Precision 5820 comparison. It checks each against an independent integer reference and against each other. This snapshot expects eight Maxwell dies followed by the Turing primary. Run it from the repository root after extracting the Turing engine with the [build guide](../engines/README.md).

```bash
nvcc -std=c++17 -O3 -gencode arch=compute_50,code=sm_50 \
  -gencode arch=compute_75,code=sm_75 \
  -Iengines/build/turing/src/engine/include tests/m10/vmad_parity.cu \
  -o engines/build/turing/vmad-parity
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8 \
  engines/build/turing/vmad-parity
```

The run used CUDA 12.4.1 and compared 1,048,576 input tuples per function on each of nine GPUs. All reported zero mismatches. This check covers arithmetic only. The contributor's model measurement used Q4_K and an RTX 2060. The 5820 model comparison used UD-Q8_K_XL and a Quadro RTX 4000.
