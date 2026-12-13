"""HomeAI patch 0020: STRATA_BATCH_DF2_MAX_BUSY=N - the slots' DFlash2 drafts only while at most N slots are busy.
(Measured: slot drafts help at 1-2 busy slots and cost 15-20% of the total at 4.)  Run on the box:  python3 apply_0020_df2_max_busy.py <engine dir>"""
import sys

p = sys.argv[1] + "/src/program/generate.cpp"
s = open(p).read()
a = "                const int spare = std::max(0, win_cap - nact);\n"
assert s.count(a) == 1, s.count(a)
new = ("                // HomeAI patch 0020: STRATA_BATCH_DF2_MAX_BUSY=N - with more than N busy slots a round carries no draft rows (the slot drafters then do\n"
       "                // no work, as in a round with no spare row); measured on 2070 + M10: drafts help with 1-2 busy slots and cost 15-20% of the total at 4\n"
       "                static const int df2_max_busy = [] { const char* v = std::getenv(\"STRATA_BATCH_DF2_MAX_BUSY\"); return v ? std::atoi(v) : 0; }();\n"
       "                const int spare = df2_max_busy > 0 && nact > df2_max_busy ? 0 : std::max(0, win_cap - nact);\n")
open(p, "w").write(s.replace(a, new))
print("patched", p)
