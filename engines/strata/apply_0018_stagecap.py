"""HomeAI patch 0018, part: STRATA_STAGE_CACHE_SLOTS=N caps every later stage's expert cache.
Run on the box:  python3 apply_0018_stagecap.py <engine dir>"""
import sys

p = sys.argv[1] + "/src/program/generate.cpp"
s = open(p).read()
a = ("            if (used + b > room) break;\n"
     "            used += b;\n"
     "            sized.push_back((int64_t) nib::slot_bytes(pr.first));\n")
assert s.count(a) == 1, s.count(a)
new = ("            if (used + b > room) break;\n"
       "            {   // HomeAI patch 0018: STRATA_STAGE_CACHE_SLOTS=N caps every later stage's expert cache (several real stages on one card: the\n"
       "                // first later stage would otherwise take all the room and leave the next ones none)\n"
       "                static const long long cap = [] { const char* v = std::getenv(\"STRATA_STAGE_CACHE_SLOTS\"); return v ? std::atoll(v) : 0LL; }();\n"
       "                if (cap > 0 && (long long) sized.size() >= cap) break;\n"
       "            }\n"
       "            used += b;\n"
       "            sized.push_back((int64_t) nib::slot_bytes(pr.first));\n")
open(p, "w").write(s.replace(a, new))
print("patched", p)
