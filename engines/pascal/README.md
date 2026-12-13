# GTX 1080 and Quadro P4000

Both cards use the same CUDA 12 build. Choose the preset for your card. The GTX 1080 two-board presets keep routed experts in VRAM. P4000 presets use RAM backing.

[Follow the Linux setup guide](../README.md#1-build-once-per-gpu-family) with `family=pascal`. Run commands from `engines/`. The build applies [engine.patch](engine.patch) automatically.

## Presets

| Preset | M10 boards | Slots | Use |
|---|---:|---:|---|
| `1080-one` | 1 | 1 | B450 settings, reconstructed |
| `1080` | 2 | 1 | Single stream |
| `1080-prefill` | 2 | 1 | Faster prompt processing |
| `1080-2` | 2 | 2 | Concurrent |
| `1080-4` | 2 | 4 | Concurrent |
| `1080-8` | 2 | 8 | Concurrent |
| `p4000-one` | 1 | 1 | Single stream |
| `p4000-one-8` | 1 | 8 | Concurrent |
| `p4000` | 2 | 1 | Single stream |
| `p4000-8` | 2 | 8 | Concurrent |

## Preview a two-board launch

After [preparing the weights](../README.md#2-prepare-weights), substitute your GPU ordinals below. Keep each board’s four dies together. Remove `--plan` to start the server.

```bash
python launch.py 1080 --main 0 --dies 1,2,3,4,5,6,7,8 --plan
```

[Exact settings](presets.json) · [Historical measurements](../reference.csv)
