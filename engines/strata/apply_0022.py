#!/usr/bin/env python3
"""HomeAI patch 0022 (Strata helper): the helper-GPU path's window limit is separate from the engine's verify window (8/12/16).
Compile with -DSTRATA_REMOTE_CAP_T=<rows> (buffer capacity; default = the engine's kWindowMaxT, i.e. nothing changes) and choose the
limit at run time with STRATA_REMOTE_MAX_T=<rows> (default: the engine's kWindowMaxT; at most the capacity).
Usage: apply_0022.py <engine dir>. Keeps *.pre0022 copies."""
import sys, pathlib, shutil
root = pathlib.Path(sys.argv[1]) / "src/core"
def edit(name, pairs):
    p = root / name; b = p.read_bytes()
    if b"STRATA_REMOTE_CAP_T" in b and name != "remote_ipc.inc": sys.exit(name + ": already applied")
    shutil.copy2(p, str(p) + ".pre0022")
    for old, new in pairs:
        assert b.count(old) == 1, (name, old)
        b = b.replace(old, new)
    p.write_bytes(b)
DEF = (b"#ifndef STRATA_REMOTE_CAP_T\n#define STRATA_REMOTE_CAP_T strata::kernels::kWindowMaxT   // HomeAI patch 0022: the helper path's row capacity\n#endif\n")
edit("remote_experts.cpp", [
 (b"constexpr int64_t CAP = strata::kernels::kWindowMaxT * 10;   // a window's rows x top-10",
  DEF + b"constexpr int64_t CAP = (int64_t) (STRATA_REMOTE_CAP_T) * 10;   // a window's rows x top-10\n"
  b"// HomeAI patch 0022: STRATA_REMOTE_MAX_T=<rows> - the rows of a window the helpers take (default the engine's window, at most the capacity)\n"
  b"inline int64_t remote_max_t() {\n"
  b"    static const int64_t v = [] { const char* e = std::getenv(\"STRATA_REMOTE_MAX_T\"); int64_t t = e ? std::atoll(e) : (int64_t) strata::kernels::kWindowMaxT;\n"
  b"                                  return t < 1 ? 1 : t > (int64_t) (STRATA_REMOTE_CAP_T) ? (int64_t) (STRATA_REMOTE_CAP_T) : t; }();\n"
  b"    return v;\n}"),
 (b"if (n <= 0 || n > CAP || n_tok > strata::kernels::kWindowMaxT || k != (int) strata::core::kCompiledGeometry.n_expert_used",
  b"if (n <= 0 || n > CAP || n_tok > remote_max_t() || k != (int) strata::core::kCompiledGeometry.n_expert_used"),
])
edit("remote_ipc.inc", [
 (b"if (n <= 0 || n > CAP || n_tok > strata::kernels::kWindowMaxT || layer < 0", b"if (n <= 0 || n > CAP || n_tok > remote_max_t() || layer < 0"),
])
edit("remote_expert_opt.cu", [
 (b"constexpr int K = 10, MAXT = strata::kernels::kWindowMaxT, CAP = MAXT * K;",
  DEF + b"constexpr int K = 10, MAXT = STRATA_REMOTE_CAP_T, CAP = MAXT * K;"),
])
print("0022 applied")
