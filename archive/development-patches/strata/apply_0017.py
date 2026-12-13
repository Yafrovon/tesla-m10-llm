"""HomeAI patch 0017: wire the K-quant planar helper kernels (kq_engine_kernels.inc) into the engine tree.
Run on the box from the engine directory:  python3 apply_0017.py <engine dir> <kq_engine_kernels.inc>"""
import sys
from pathlib import Path

eng, inc = Path(sys.argv[1]), Path(sys.argv[2])
cu = eng / "src/core/remote_expert_opt.cu"
cpp = eng / "src/core/remote_experts.cpp"
for p in (cu, cpp):
    bak = p.with_suffix(p.suffix + ".pre0017")
    if not bak.exists():
        bak.write_bytes(p.read_bytes())
    else:
        p.write_bytes(bak.read_bytes())   # re-apply from the saved state

# 1. the kernels
s = cu.read_text()
s += "\n// ---------------------------------------------------------------------------------------------------------------------------\n" + inc.read_text()
cu.write_text(s)

# 2. remote_experts.cpp
s = cpp.read_text()


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (old, s.count(old))
    s = s.replace(old, new)


rep("void q8p_spin(int iters, unsigned* sink, void* stream);\n}",
    "void q8p_spin(int iters, unsigned* sink, void* stream);\n"
    "// HomeAI patch 0017: the same for K-quant experts; kq = 4 (Q4_K packed), 6 (Q6_K packed), 60 (Q6_K as int8)\n"
    "void kq_expert_grouped(int kq, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,\n"
    "                       const int32_t* ent_tok, int groups, const void* x_q8_1, void* scratch, float* out, void* stream, int ffs);\n"
    "void kq_relayout(int kq, const uint8_t* blob, size_t up_off, size_t down_off, uint8_t* dst, int slice, int nslices);\n"
    "size_t kq_slot_bytes(int kq, int nslices);\n}")

old_mode = s[s.index("bool q8p_mode() {"):s.index("// HomeAI patch 0010: STRATA_REMOTE_Q8S=N")]
new_mode = '''// HomeAI patch 0017: the experts' form on the helpers.  0 = not planar, 8 = Q8_0 (patch 0006), 4 = Q4_K packed, 60 = Q6_K as int8,
// 6 = Q6_K packed (STRATA_REMOTE_KQ6=packed: smaller slots, slower kernel).  The K-quant forms need STRATA_REMOTE_Q8S (their slot is not the
// blob's size, and only the sliced path sizes slots itself) and cannot be a weight source for prompt reading (no un-layout kernel).
int planar_kind() {
    static const int kind = [] {
        const char* v = std::getenv("STRATA_REMOTE_Q8P");
        if (!(v && v[0] == '1')) return 0;
        const auto& lay = strata::kernels::cpu::expert_layout();
        if (!lay.native || lay.fmt.empty()) return 0;
        const int gu = lay.fmt[0].gu_type, d = lay.fmt[0].d_type;
        for (const auto& f : lay.fmt)
            if (f.gu_type != gu || f.d_type != d || f.n_embd != 2048 || f.n_ff != 512 || f.had_gu || f.had_d) return 0;
        if (gu == 8 && d == 8) {
            std::fprintf(stderr, "strata generate: STRATA_REMOTE_Q8P=1: helper GPUs keep Q8_0 experts planar and run the GM107 kernel (HomeAI patch 0006)\\n");
            return 8;
        }
        if (!((gu == 14 && d == 14) || (gu == 12 && d == 12))) return 0;
        const char* sl = std::getenv("STRATA_REMOTE_Q8S");
        const int k = sl ? std::atoi(sl) : 0;
        const char* src = std::getenv("STRATA_PREFILL_HELPER_SOURCE");
        if (!(k == 2 || k == 4 || k == 8) || (src && src[0] == '1')) {
            std::fprintf(stderr, "strata generate: STRATA_REMOTE_Q8P=1 with K-quant experts needs STRATA_REMOTE_Q8S=2|4|8 and no STRATA_PREFILL_HELPER_SOURCE: the generic helper kernel runs\\n");
            return 0;
        }
        const char* p6 = std::getenv("STRATA_REMOTE_KQ6");
        const int kind = gu == 12 ? 4 : (p6 && std::strcmp(p6, "packed") == 0 ? 6 : 60);
        std::fprintf(stderr, "strata generate: STRATA_REMOTE_Q8P=1: helper GPUs keep %s experts planar (%s) and run the GM107 K-quant kernel (HomeAI patch 0017)\\n",
                     gu == 12 ? "Q4_K" : "Q6_K", kind == 60 ? "as int8" : "packed");
        return kind;
    }();
    return kind;
}
bool q8p_mode() { return planar_kind() != 0; }
size_t pl_slot_bytes(int nslices) { const int k = planar_kind(); return k == 8 ? strata::kernels::q8p_slot_bytes(nslices) : strata::kernels::kq_slot_bytes(k, nslices); }
void pl_relayout(const uint8_t* blob, size_t up_off, size_t down_off, uint8_t* dst, int slice, int nslices) {
    const int k = planar_kind();
    if (k == 8) strata::kernels::q8p_relayout(blob, up_off, down_off, dst, slice, nslices);
    else strata::kernels::kq_relayout(k, blob, up_off, down_off, dst, slice, nslices);
}
void pl_grouped(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok,
                int groups, const void* x_q8_1, void* scratch, float* out, void* stream, int ffs) {
    const int k = planar_kind();
    if (k == 8) strata::kernels::q8p_expert_grouped(grp_ptr, grp_start, n_groups, ent_dst, ent_tok, groups, x_q8_1, scratch, out, stream, ffs);
    else strata::kernels::kq_expert_grouped(k, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, groups, x_q8_1, scratch, out, stream, ffs);
}

'''
s = s.replace(old_mode, new_mode)
rep("(uint64_t) strata::kernels::q8p_slot_bytes(q8s)", "(uint64_t) pl_slot_bytes(q8s)")
rep("strata::kernels::q8p_relayout(blob, L.up_off, L.down_off, q8p_buf.data(), q8s ? q8s_slice_ : 0, q8s ? q8s : 1);",
    "pl_relayout(blob, L.up_off, L.down_off, q8p_buf.data(), q8s ? q8s_slice_ : 0, q8s ? q8s : 1);")
rep("strata::kernels::q8p_expert_grouped(d_ptr_, d_start_,", "pl_grouped(d_ptr_, d_start_,")
rep("strata::kernels::q8p_expert_grouped(dm->ptr,", "pl_grouped(dm->ptr,")
rep("bool RemoteExperts::planar() const { return q8p_mode(); }", "bool RemoteExperts::planar() const { return planar_kind() == 8; }   // (patch 0017: only Q8 has the un-layout kernel)")
# the slot fill used Q8_0 offsets for every type (the two other uses of this line are Q8-only paths: prompt share staging, un-layout)
rep("            const auto L = strata::kernels::native_expert_layout(8, 8, 2048, 512);\n            q8p_buf.resize(",
    "            const auto& f0 = lay.fmt[(size_t) pair.first];   // (patch 0017: the blob's own types, not Q8_0's offsets)\n"
    "            const auto L = strata::kernels::native_expert_layout(f0.gu_type, f0.d_type, 2048, 512);\n            q8p_buf.resize(")
cpp.write_text(s)
print("patched", cu, cpp)
