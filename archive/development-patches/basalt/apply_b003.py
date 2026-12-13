#!/usr/bin/env python3
"""HomeAI patch B003 for Basalt 0.7.3 (needs B001): the M10 helpers are filled at model load, not at the first decode window.

usage: apply_b003.py BASALT_DIR   (run apply_b001.py first: it installs the helper_ipc.inc that defines helper_ipc_warm)
Edits src/models/qwen4exp/load/token_path.cpp (original kept as token_path.cpp.preB003).
"""
import shutil
import sys
from pathlib import Path

f = Path(sys.argv[1]) / "src/models/qwen4exp/load/token_path.cpp"
pre = f.with_name("token_path.cpp.preB003")
if not pre.exists():
    shutil.copy2(f, pre)
t = pre.read_bytes().decode()
nl = "\r\n" if "\r\n" in t else "\n"
old = "        drive.d.host_res = host_res.data();" + nl
if t.count(old) != 1:
    sys.exit("apply_b003: anchor not found once")
t = t.replace(old, old + "        basalt::core::helper_ipc_warm(drive.d);   // HomeAI patch B003" + nl)
first = t.index("namespace ")
t = (t[:first] + "namespace basalt::core { struct ExpertDispatch; void helper_ipc_warm(ExpertDispatch&); }   // HomeAI patch B003" + nl
     + t[first:])
f.write_bytes(t.encode())
print("apply_b003: token_path.cpp patched")
