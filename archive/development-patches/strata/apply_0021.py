#!/usr/bin/env python3
"""HomeAI patch 0021: helper GPUs in another process (STRATA_REMOTE_IPC / STRATA_REMOTE_SERVER). See remote_ipc.inc for the design.
Usage: apply_0021.py ENGINE_DIR     (ENGINE_DIR = .../Strata-f73230dbdb18/engine; remote_ipc.inc next to this script)
Keeps .pre0021 copies of every file it edits."""
import shutil, sys
from pathlib import Path

eng = Path(sys.argv[1])
here = Path(__file__).resolve().parent
NL = chr(10)


def edit(rel, pairs, count=1):
    p = eng / rel
    t = p.read_text()
    if "HomeAI patch 0021" in t:
        print("already patched:", rel)
        return
    bak = p.with_name(p.name + ".pre0021")
    if not bak.exists():
        shutil.copy2(p, bak)
    for a, b in pairs:
        n = t.count(a)
        if n < 1:
            raise SystemExit(f"{rel}: pattern not found: {a[:70]!r}")
        if count == 1 and n != 1:
            raise SystemExit(f"{rel}: pattern occurs {n} times: {a[:70]!r}")
        t = t.replace(a, b)
    p.write_text(t)
    print("patched:", rel)


# 1. the class: proxy state, proxy/server entry points, and the three getters that must not touch the (absent) local cache
edit("include/strata/core/remote_experts.hpp", [
    ("    bool holds(int64_t layer, int32_t expert) const { return cache_.slot_of(layer, expert) >= 0; }",
     "    // HomeAI patch 0021: with STRATA_REMOTE_IPC the cache lives in the helper process; the proxy keeps the list of what it holds" + NL +
     "    bool holds(int64_t layer, int32_t expert) const {" + NL +
     "        return ipc_ ? ipc_held_[(size_t) layer * (size_t) n_expert_ + (size_t) expert] != 0 : cache_.slot_of(layer, expert) >= 0;" + NL +
     "    }" + NL +
     "    static int ipc_server_main();   ///< STRATA_REMOTE_SERVER=<tag>: serve this process's GPUs to a main process (never returns)"),
    ("    int64_t resident() const { return cache_.resident(); }", "    int64_t resident() const { return ipc_ ? ipc_resident_ : cache_.resident(); }"),
    ("    double gib() const { return cache_.gib(); }", "    double gib() const { return ipc_ ? ipc_gib_ : cache_.gib(); }"),
    ("    friend class RemoteExpertOpt;",
     "    friend class RemoteExpertOpt;" + NL +
     "    void* ipc_ = nullptr;               ///< patch 0021: this helper's shared-memory channel (main process only)" + NL +
     "    std::vector<uint8_t> ipc_held_;     ///< layers x experts: held by the helper process" + NL +
     "    int64_t ipc_resident_ = 0;" + NL +
     "    double ipc_gib_ = 0;" + NL +
     "    bool ipc_pending_ = false;" + NL +
     "    static bool ipc_preflight(int device, double& free_gib, std::string& err);" + NL +
     "    bool ipc_open(int device, int slots, int64_t layers, int64_t experts, const std::vector<std::pair<int32_t, int32_t>>& ranked," + NL +
     "                  const ExpertCache& primary, ExpertSource& source, std::vector<uint8_t>& claimed, std::string& err, bool auto_size);" + NL +
     "    void ipc_close();" + NL +
     "    bool ipc_begin(int64_t layer, const float* x, const int32_t* ids, int64_t n_tok, int64_t k, const int32_t* kind," + NL +
     "                   const int32_t* primary_res, std::string& err);" + NL +
     "    bool ipc_finish(float* out, std::string& err);" + NL +
     "    static void ipc_serve(int idx, void* base);"),
])

# 2. remote_experts.cpp: dispatch to the proxy, let the server use device 0, include the implementation
edit("src/core/remote_experts.cpp", [
    ("RemoteExperts::~RemoteExperts() { close(); }",
     "// HomeAI patch 0021 (remote_ipc.inc): helper GPUs in another process" + NL +
     "namespace ripc { const char* client_tag(); }" + NL +
     "static bool g_ripc_server = false;   // this process is the helper server: its device 0 is a helper, there is no primary here" + NL +
     "RemoteExperts::~RemoteExperts() { close(); }"),
    ("bool RemoteExperts::preflight(int device, double& free_gib, std::string& err) {" + NL + "    int count = 0;",
     "bool RemoteExperts::preflight(int device, double& free_gib, std::string& err) {" + NL +
     "    if (ripc::client_tag()) return ipc_preflight(device, free_gib, err);" + NL + "    int count = 0;"),
    ("    if (device == primary_device()) {   // the primary may be any visible ordinal; the helper cannot be it",
     "    if (device == primary_device() && !g_ripc_server) {   // the primary may be any visible ordinal; the helper cannot be it"),
    ("void RemoteExperts::close() {" + NL,
     "void RemoteExperts::close() {" + NL + "    if (ipc_) { ipc_close(); return; }" + NL),
    ("                         std::vector<uint8_t>& claimed, std::string& err, bool auto_size) {" + NL + "    close();",
     "                         std::vector<uint8_t>& claimed, std::string& err, bool auto_size) {" + NL + "    close();" + NL +
     "    if (ripc::client_tag()) return ipc_open(device, slots, layers, experts, ranked, primary, source, claimed, err, auto_size);"),
    ("        device == primary_device()) {   // the helper cannot be the primary device (any visible ordinal)",
     "        (device == primary_device() && !g_ripc_server)) {   // the helper cannot be the primary device (any visible ordinal)"),
    ("                          std::string& err) {" + NL + "    // cumulative host time in here (staging and launches), reported per request by the driver",
     "                          std::string& err) {" + NL + "    if (ipc_) return ipc_begin(layer, x, ids, n_tok, k, kind, primary_res, err);" + NL +
     "    // cumulative host time in here (staging and launches), reported per request by the driver"),
    ("bool RemoteExperts::finish(float* out, std::string& err) {" + NL,
     "bool RemoteExperts::finish(float* out, std::string& err) {" + NL + "    if (ipc_) return ipc_finish(out, err);" + NL),
    ("bool RemoteExperts::planar() const { return planar_kind() == 8; }",
     "bool RemoteExperts::planar() const { return !ripc::client_tag() && planar_kind() == 8; }"),
])
p = eng / "src/core/remote_experts.cpp"
t = p.read_text()
if "remote_ipc.inc" not in t.split("namespace ripc { const char* client_tag(); }")[1]:
    p.write_text(t.rstrip() + NL + NL + '#include "remote_ipc.inc"   // HomeAI patch 0021' + NL)
shutil.copy2(here / "remote_ipc.inc", eng / "src/core/remote_ipc.inc")

# 3. the layout setter the helper server needs
edit("src/kernels/cpu/expert_layout.cpp", [
    ("const ExpertLayout& expert_layout() { return g_layout; }",
     "const ExpertLayout& expert_layout() { return g_layout; }" + NL +
     "void expert_layout_set(const ExpertLayout& l) { g_layout = l; }   // HomeAI patch 0021: the helper server gets its layout from the main process"),
])
edit("include/strata/kernels/cpu/expert_layout.hpp", [
    ("const ExpertLayout& expert_layout();",
     "const ExpertLayout& expert_layout();" + NL + "void expert_layout_set(const ExpertLayout& l);   // HomeAI patch 0021"),
])

# 4. the server mode
edit("src/program/generate.cpp", [
    ("int main(int argc, char** argv) {",
     "int main(int argc, char** argv) {" + NL +
     "    // HomeAI patch 0021: STRATA_REMOTE_SERVER=<tag> turns this process into the helper-GPU server of another strata process" + NL +
     "    if (const char* rs = std::getenv(\"STRATA_REMOTE_SERVER\"); rs && rs[0]) return strata::core::RemoteExperts::ipc_server_main();"),
], count=0)
print("done")
