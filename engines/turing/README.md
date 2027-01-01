# RTX 2070 SUPER

For the Quadro RTX 4000 with two M10s, see the [Mistral 5 Nano Q4 engine](mistral-5-nano/README.md) and its [SQL and vision benchmarks](../../results/mistral-5-nano/README.md).

Use CUDA 12. The standard presets use RAM backing. Choose a `vram` preset to keep routed experts on the GPUs. The embedding and PLE table still use RAM.

[Follow the Linux setup guide](../README.md#1-build-once-per-gpu-family) with `family=turing`. Run commands from `engines/`. The build applies [engine.patch](engine.patch) automatically.

The [Quadro RTX 4000 experiments](../../results/precision-5820/README.md) use the Turing build with two four-die M10s and a different model pack. Their 128K results and experimental patches are separate from the 2070 SUPER presets below.

## Presets

| Preset | M10 boards | Slots | Use |
|---|---:|---:|---|
| `2070s-one` | 1 | 1 | Single stream |
| `2070s-one-8` | 1 | 8 | Concurrent |
| `2070s` | 2 | 1 | Single stream |
| `2070s-balanced` | 2 | 1 | Long prompts with RAM backing |
| `2070s-vram` | 2 | 1 | Single stream with VRAM experts |
| `2070s-8` | 2 | 8 | Concurrent |
| `2070s-vram-8` | 2 | 8 | Concurrent with VRAM experts |

## Preview a two-board launch

After [preparing the weights](../README.md#2-prepare-weights), substitute your GPU ordinals below. Keep each board’s four dies together. Remove `--plan` to start the server.

```bash
python launch.py 2070s --main 0 --dies 1,2,3,4,5,6,7,8 --plan
```

[Exact settings](presets.json) · [Historical measurements](../reference.csv)
