# RTX 5070

Basalt uses CUDA 13 on the primary. The build also prepares the CUDA 12 dispatch helper. Check the [driver setup](../../drivers/5070-m10/README.md) first. This example assumes separate driver namespaces and an existing wrapper.

[Follow the Linux setup guide](../README.md#1-build-once-per-gpu-family) with `family=blackwell`. Run commands from `engines/`. The build applies [engine.patch](engine.patch) automatically.

## Presets

| Preset | M10 boards | Slots | Use |
|---|---:|---:|---|
| `5070-one` | 1 | 1 | Single stream |
| `5070-one-4` | 1 | 4 | Concurrent |
| `5070` | 2 | 1 | Single stream |
| `5070-8` | 2 | 8 | Seven active requests recommended |

## Preview a two-board launch

After [preparing the weights](../README.md#2-prepare-weights), substitute your GPU ordinals below. Keep each board’s four dies together. Remove `--plan` to start the server.

```bash
python launch.py 5070 --main 0 --dies 0,1,2,3,4,5,6,7 --wrapper /path/to/nvo-run.sh --plan
```

[Exact settings](presets.json) · [Historical measurements](../reference.csv)
