#!/usr/bin/env python3
"""HomeAI patch B002 for Basalt 0.7.3: the device-planned MoE tail also takes Q4_K down rows, i.e. the (Q4_K, Q4_K) pair of
ggml-org's Q4_K_M experts (stock: "the device-planned MoE tail is off: an expert format the kernels do not cover").

usage: apply_b002.py BASALT_DIR
Edits src/models/qwen4exp/kernels/dec_moe.cuh (original kept as dec_moe.cuh.preB002): adds type 12 to DM_D_FMTS and (12, 12) to DM_PAIRS.
The kernels are templates over the ggml type and Q4_K is already a gate/up format there and a down format of the grouped kernels.
"""
import shutil, sys
from pathlib import Path
f = Path(sys.argv[1]) / "src/models/qwen4exp/kernels/dec_moe.cuh"
pre = f.with_name("dec_moe.cuh.preB002")
if not pre.exists():
    shutil.copy2(f, pre)
t = pre.read_text()
for old, new in (("#define DM_D_FMTS(X) X(20) X(42) X(40) X(46) X(7) X(6) X(8) X(14) X(13)\n",
                  "#define DM_D_FMTS(X) X(20) X(42) X(40) X(46) X(7) X(6) X(8) X(14) X(13) X(12)   // HomeAI B002: Q4_K down\n"),
                 ("    X(12, 14) X(13, 14) X(14, 14) X(12, 13) X(23, 13)", "    X(12, 14) X(13, 14) X(14, 14) X(12, 13) X(23, 13) X(12, 12)")):
    if t.count(old) != 1:
        sys.exit(f"apply_b002: pattern not found once: {old[:60]!r}")
    t = t.replace(old, new)
f.write_text(t)
print("apply_b002: dec_moe.cuh patched")
