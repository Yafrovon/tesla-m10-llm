"""HomeAI patch 0019 (experiment): STRATA_PW_WITH_HELPERS=1 lets --pipeline-windows run with helper-GPU expert caches.
Run on the box:  python3 apply_0019_pw_helpers.py <engine dir>"""
import sys

p = sys.argv[1] + "/src/program/generate.cpp"
s = open(p).read()
a = '                        : helpers ? "not with the helper caches (--expert-cache-device1..3, --remote-expert-opt)"\n'
assert s.count(a) == 1, s.count(a)
new = ('                        // HomeAI patch 0019 (experiment): STRATA_PW_WITH_HELPERS=1 keeps the pipelined windows with helper caches\n'
       '                        : helpers && std::getenv("STRATA_PW_WITH_HELPERS") == nullptr ? "not with the helper caches (--expert-cache-device1..3, --remote-expert-opt)"\n')
open(p, "w").write(s.replace(a, new))
print("patched", p)
