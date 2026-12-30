# Precision 5820 research patches

These diffs record the host-side changes in the [Precision 5820 experiments](../../../results/precision-5820/README.md). They are for source comparison and reproduction on matching hardware. The normal [engine builds](../../../engines/README.md) do not apply them. The 32 GB Dell used two four-die M10s, a Turing primary and the UD-Q8_K_XL pack. The host code assumes that geometry and disables CPU expert fallback in the GPU-only path.

## Reconstruct the measured code

Start from the pinned Strata archive and the Turing patch at [ece715a](https://github.com/Yafrovon/tesla-m10-llm/tree/ece715aef6b892a5ac56f30ee9de313e72eeaf38). Run from the repository root in a checkout with that history. This creates a separate source directory and stops at the common control.

```bash
set -eu
root=$PWD
patches="$root/archive/development-patches/precision-5820"
tree=$(mktemp -d)
tar -xzf "$root/engines/shared/strata-f73230dbdb18.tar.gz" -C "$tree"
git show ece715aef6b892a5ac56f30ee9de313e72eeaf38:engines/turing/engine.patch > "$tree/base.patch"
cd "$tree/engine"
git apply --no-index --whitespace=nowarn "$tree/base.patch"
for patch in "$patches"/0[1-7]-*.patch; do
    git apply --no-index --whitespace=nowarn "$patch"
done
pwd
```

The numbered files add the second worker implementation, compact projections, a configurable helper share, packed projection weights, overlapping reads, a per-board cap and the host input packing controls. Session IDs and executable hashes are in the [settings](../../../results/precision-5820/data/settings.csv) and [build manifest](../../../results/precision-5820/data/tuning-manifest.json). The build used the Turing flags from [build.sh](../../../engines/build.sh) plus `-mavx2` for the host packing translation unit.

Apply **one** of the following to a fresh copy of that control tree with `git apply --no-index "$patches/fanout.patch"` or the corresponding filename.

| Branch | Purpose | Sessions |
|---|---|---|
| [fanout.patch](fanout.patch) | Pack helper input on the Quadro and compare all selected rows with the M10 calculations | 135641, 144055 |
| [replicate.patch](replicate.patch) | Load extra slices into separate VRAM and schedule selected decode rows on one board | 145738 |
| [stride.patch](stride.patch) | Compare batched reads, paired gate and up reads, and extra CPU workers | 121404 |

[workers-v1.patch](workers-v1.patch) is an earlier alternative applied directly after the base Turing patch. It replaces the worker experiment at the start of the sequence. To examine the separate VMAD arm, use the current Turing CUDA helper with the common control and no branch above. The current helper already incorporates [issue #1](https://github.com/Yafrovon/tesla-m10-llm/issues/1).

## Reading the controls

The captured [session configurations](../../../results/precision-5820/data/sessions.json) include each build's arguments and environment. Model conversion and the local monitoring setup are outside these source diffs. Files named by `LAB_*` settings hold one integer per setting. In the packed-input sessions, `LAB_PF_SHARE_FILE` held 90, `LAB_CAP_FILE` held 1536, `LAB_COPY_FILE` held 2 and `LAB_HOST_FILE` and `LAB_PF_TILE_FILE` held 0. The target share is a percentage. The cap scales with the chunk size.

- `LAB_WIRE_FILE` values 0, 1 and 2 select the original FP32 transfer, FP32 without CPU packing and packed Q8_1 transfer. Mode 3 runs the byte comparison and traces routing. The measured sequence starts with a successful mode 3 check before using mode 2.
- The replica branch uses a one-byte `copies.txt` in `LAB_TRACE_ROOT`. ASCII 0, 1 and 2 permit zero, 256 and 1,024 copies for scheduling. The process maps this file at startup. All modes reserve the same additional VRAM. The fixed ranking comes from the SQL traces and requires the original placement.
- The short controls and main requests run serially. Between requests the harness updates the settings for the next variant. The prefill and decode measurements in the results exclude model loading and initial table warmup.

The unmodified Strata archive and [license](../../../engines/shared/LICENSE-STRATA) remain under `engines/shared/`.
