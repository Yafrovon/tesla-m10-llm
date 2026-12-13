# Shared build inputs

Start with [your main GPU](../README.md). The build and launch scripts select these files automatically.

| Files | Used by |
|---|---|
| Strata source archive | Pascal, Turing, Vega and both M10 helper builds |
| Basalt source archive | Blackwell primary |
| `helper.patch` | Vega’s CUDA helper |
| `dispatch.patch` | Blackwell’s CUDA helper |
| `one.py` and `one-board.tar.gz` | Earlier one-M10 prompt path for GTX 1080 and RTX 2070 SUPER |
| `profile-measured.bin` | Expert ranking for all four families |

The archives contain the pinned sources and upstream notices. See [Strata’s license](LICENSE-STRATA) and [Basalt’s license](LICENSE-BASALT). The build verifies [checksums](../SHA256SUMS) from the parent directory.
