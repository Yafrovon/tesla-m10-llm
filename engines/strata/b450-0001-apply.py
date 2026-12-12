#!/usr/bin/env python3
"""b450-0001: STRATA_Q8_HEAD_INPLACE=1 - with STRATA_Q8_SM60=1 the Q8_0 output head is repacked IN PLACE for the Pascal kernel
(upstream's native_q8_0_sm60_pack_in_place, so far used only for the MTP draft head's subset) instead of getting a second, packed copy
(515 MiB on Qwen4). The GGUF-layout head is gone afterwards, so: no bit-plane head (it is built from the GGUF blocks), and the head's
other readers must go through native_mmvq (they do for a Q8_0 head: native_mmvq_il declines type 8; NativeHead::to_host already refuses a
repacked head; gather_rows is only used by the MTP / pruned DFlash2 draft heads, which this recipe does not load: STRATA_DF2_HEAD=native).
Usage: apply_b450_0001.py <engine dir>"""
import sys, pathlib
p = pathlib.Path(sys.argv[1]) / "src/core/native_head.cpp"
s = p.read_text()
old = '''        if (type_ == 8)   // STRATA_Q8_SM60=1 (a no-op otherwise); the MTP draft head reads the same matrix
            strata::kernels::native_q8_0_sm60_pack(weights_, n_in_, n_out_, "output head");
        if (host_ == nullptr && (type_ == 8 || type_ == 14) && strata::kernels::vhead_bitplane_enabled() &&'''
new = '''        // HomeAI patch b450-0001: STRATA_Q8_HEAD_INPLACE=1 - repack the Q8_0 head in place (no second 515 MiB copy on an 8 GB card).
        // Only for a head that lives whole in VRAM on this card; the GGUF blocks are gone afterwards, so the bit-plane head is not built.
        static const bool head_inplace = [] { const char* v = std::getenv("STRATA_Q8_HEAD_INPLACE"); return v && v[0] == '1'; }();
        bool head_in_place = false;
        if (type_ == 8) {   // STRATA_Q8_SM60=1 (a no-op otherwise); the MTP draft head reads the same matrix
            // (v2) only with STRATA_DF2_HEAD=native: the MTP drafter and DFlash2's pruned draft head gather GGUF-layout rows from this matrix
            // (measured: 0 of 1,582 drafts kept with the pruned head over an in-place head, experiments/strata-q8 b450-15)
            const char* df2h = std::getenv("STRATA_DF2_HEAD");
            const bool rows_unread = df2h != nullptr && std::strcmp(df2h, "native") == 0;
            if (head_inplace && !rows_unread)
                std::fprintf(stderr, "strata q8 sm60: STRATA_Q8_HEAD_INPLACE=1 ignored: it needs STRATA_DF2_HEAD=native (a draft head gathered from the head's rows reads the GGUF layout)\\n");
            if (head_inplace && rows_unread && host_ == nullptr && !is_split() && std::getenv("STRATA_Q8_SM60") != nullptr) {
                head_in_place = strata::kernels::native_q8_0_sm60_pack_in_place(weights_, n_in_, n_out_, "output head");
                if (head_in_place) std::fprintf(stderr, "strata q8 sm60: output head repacked in place (STRATA_Q8_HEAD_INPLACE=1, +0 MiB VRAM)\\n");
            } else
                strata::kernels::native_q8_0_sm60_pack(weights_, n_in_, n_out_, "output head");
        }
        if (!head_in_place && host_ == nullptr && (type_ == 8 || type_ == 14) && strata::kernels::vhead_bitplane_enabled() &&'''
orig = p.with_suffix(".cpp.preb450_0001")
if orig.exists():
    s = orig.read_text()          # re-apply from the unpatched file (v2 replaces v1)
else:
    orig.write_text(s)
assert old in s, "anchor not found"
if "#include <cstring>" not in s:
    s = s.replace("#include <cstdlib>", "#include <cstdlib>\n#include <cstring>", 1)
p.write_text(s.replace(old, new))
print("patched", p)
