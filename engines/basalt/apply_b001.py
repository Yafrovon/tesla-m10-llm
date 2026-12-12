#!/usr/bin/env python3
"""HomeAI patch B001 for Basalt 0.7.3 (commit 3548683): M10 helper GPUs in another process take part of the CPU pool's share.

usage: apply_b001.py BASALT_DIR      (helper_ipc.inc must be beside this script)

Copies helper_ipc.inc to src/models/qwen4exp/decode/ and edits expert_dispatch.cpp (the original is kept as expert_dispatch.cpp.preB001).
Idempotent: always starts from the .preB001 copy.
"""
import shutil
import sys
from pathlib import Path

root = Path(sys.argv[1])
here = Path(__file__).resolve().parent
dec = root / "src/models/qwen4exp/decode"
src = dec / "expert_dispatch.cpp"
pre = dec / "expert_dispatch.cpp.preB001"
if not pre.exists():
    shutil.copy2(src, pre)
shutil.copy2(here / "helper_ipc.inc", dec / "helper_ipc.inc")
t = pre.read_text()


def sub(old, new, count=1):
    global t
    if t.count(old) != count:
        sys.exit(f"apply_b001: expected {count} x {old[:70]!r}, found {t.count(old)}")
    t = t.replace(old, new)


# 1. the client, before the adapter
sub('#include "basalt/log.hpp"\n\nnamespace basalt::core {\n',
    '#include "basalt/log.hpp"\n#include "helper_ipc.inc"   // HomeAI patch B001\n\nnamespace basalt::core {\n')
# 2. the helpers' share, decided after the card's and the peer's and before the CPU's activations and jobs
sub("    // the GPU's copy_rows_from_mapped zeroes the rows it computed itself\n",
    "    // HomeAI patch B001: the helper process (Tesla M10s) takes the CPU entries whose experts it holds (kind becomes hipc::kHelperKind)\n"
    "    const bool helper_used = hipc::begin(d, x_f, ids, n_tok, k, kind, H);\n"
    "    if (d.failed) return;\n"
    "    // the GPU's copy_rows_from_mapped zeroes the rows it computed itself\n")
# 3. the pool leaves those rows alone
sub("            if (kind[i] >= 0) {             // CUDA0, PCIe, or a peer result staged into this row below\n",
    "            if (kind[i] == hipc::kHelperKind) { ++d.offload_entries; continue; }   // HomeAI patch B001: written by hipc::finish below\n"
    "            if (kind[i] >= 0) {             // CUDA0, PCIe, or a peer result staged into this row below\n")
# 4. the helpers' rows, after the pool has run
sub("    if (peer_ok && !ext) {         // multi-GPU: the second GPU's rows, into the same mapped rows\n",
    "    if (helper_used && !hipc::finish(d, out, H)) return;   // HomeAI patch B001\n"
    "    if (peer_ok && !ext) {         // multi-GPU: the second GPU's rows, into the same mapped rows\n")
src.write_text(t)
print("apply_b001: expert_dispatch.cpp patched, helper_ipc.inc installed")
