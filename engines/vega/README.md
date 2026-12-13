# Radeon RX Vega 56

Use ROCm with gfx900 support and CUDA 12 for the M10s. The build prepares both processes. HIP and CUDA have separate device numbering.

[Follow the Linux setup guide](../README.md#1-build-once-per-gpu-family) with `family=vega`. Run commands from `engines/`. The build applies [engine.patch](engine.patch) automatically.

## Presets

| Preset | M10 boards | Slots | Use |
|---|---:|---:|---|
| `vega-solo` | 0 | 1 | CPU/RAM baseline |
| `vega-one` | 1 | 1 | Single stream |
| `vega-one-8` | 1 | 8 | Concurrent |
| `vega` | 2 | 1 | Single stream |
| `vega-general` | 2 | 1 | Longer replies |
| `vega-8` | 2 | 8 | Concurrent |

## Preview a two-board launch

After [preparing the weights](../README.md#2-prepare-weights), substitute your GPU ordinals below. Keep each board’s four dies together. Remove `--plan` to start the server.

```bash
python launch.py vega --main 0 --dies 0,1,2,3,4,5,6,7 --plan
```

[Exact settings](presets.json) · [Historical measurements](../reference.csv)
