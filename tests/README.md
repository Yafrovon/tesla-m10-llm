# Benchmarks

With an OpenAI-compatible inference server already running, execute from the repository root:

```sh
python3 tests/strata-bench.py --url http://127.0.0.1:5300 --model YOUR_MODEL --prompts tests/prompts --oracle tests/score_research64.py --out run-solo.json short_python short_typescript medium_sql
```

Start a fresh engine with the helper enabled and repeat using a new output filename. Keep weights, prompts, context and sampling settings fixed. Confirm ten SQL checks in each output. Use the harmonic mean of the three decode rates for the chart metric. Prompt reading has its own rate. The included long prompts support separate context tests. The standalone CUDA sources under `m10/` measure helper kernels; run them on the intended die.
