#!/usr/bin/env python3
"""HomeAI patch B005 (Basalt): the bus-versus-pool split of missed experts takes its pool cost from BASALT_HELPER_CPU_US when set.
Needs B001 (helper_ipc.inc with hipc::bus_cpu_us). Usage: apply_b005.py <basalt source root>. Keeps expert_dispatch.cpp.preB005."""
import sys, pathlib, shutil
p = pathlib.Path(sys.argv[1]) / "src/models/qwen4exp/decode/expert_dispatch.cpp"
b = p.read_bytes()
old = b"ExpertTier::bus_by_rows(mrows, mcopy, nm, d.cpu_us_expert, bus_us,"
new = b"ExpertTier::bus_by_rows(mrows, mcopy, nm, hipc::bus_cpu_us(d.cpu_us_expert), bus_us,"
if new in b: sys.exit("already applied")
assert b.count(old) == 1, "anchor not found"
shutil.copy2(p, str(p) + ".preB005")
p.write_bytes(b.replace(old, new))
print("B005 applied")
