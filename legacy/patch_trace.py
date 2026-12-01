# patch_trace.py -- per-decode best-so-far trace for formal runs (ga_ddqn_7s2a_core.hpp)
#   adds a thread_local hook; when it is not set (ablation exe) nothing changes.
#   Idempotent; updates the hash in verify_v5.py.
import hashlib, sys
P = "ga_ddqn_7s2a_core.hpp"
OLD_H, NEW_H = "e8b4641af7aeb4e9", "5e1f4ee57d967d61"
EDITS = [
    ("static constexpr int OLD_A2_ID = 7;  // 1-based in legacy core: subassembly defer\n",
     "static constexpr int OLD_A2_ID = 7;  // 1-based in legacy core: subassembly defer\n"
     "\n"
     "// Per-decode best-so-far trace (formal runs). nullptr = off; recording only, the search is unchanged.\n"
     "inline thread_local vector<double>* tl_bestByNfe = nullptr;\n"),
    ("    size_t calls = 0;\n",
     "    size_t calls = 0;\n"
     "    double traceBest = -numeric_limits<double>::infinity();\n"
     "    auto evalChr = [&](const vector<int>& chr) {\n"
     "        Individual x = evaluateChromosome(chr, calls);\n"
     "        if (tl_bestByNfe) {\n"
     "            if (x.dec.valid && x.dec.F > traceBest) traceBest = x.dec.F;\n"
     "            tl_bestByNfe->push_back(traceBest);   // one point per decoder call\n"
     "        }\n"
     "        return x;\n"
     "    };\n"),
    ("        Individual x = evaluateChromosome(chr, calls);\n        if (!x.dec.valid) continue;\n",
     "        Individual x = evalChr(chr);\n        if (!x.dec.valid) continue;\n"),
    ("Individual child = evaluateChromosome(k == 0 ? c1 : c2, calls);", "Individual child = evalChr(k == 0 ? c1 : c2);"),
    ("Individual imm = evaluateChromosome(chr, calls);", "Individual imm = evalChr(chr);"),
    ("evaluateChromosome(applyAction(x, a, p, g, &gbest), calls);", "evalChr(applyAction(x, a, p, g, &gbest));"),
]
def h(t):
    return hashlib.sha256(t.replace("\r", "").rstrip().encode("utf-8")).hexdigest()[:16]
raw = open(P, "rb").read().decode("utf-8-sig")
crlf = "\r\n" in raw
t = raw.replace("\r\n", "\n")
if "tl_bestByNfe" in t:
    print("ALREADY  " + P)
else:
    if h(t) != OLD_H:
        print("FAIL     " + P + " is not the v5 version (run the v5 blocks first)"); sys.exit(1)
    for o, n in EDITS:
        if t.count(o) != 1:
            print("FAIL     edit not found: " + o[:50]); sys.exit(1)
        t = t.replace(o, n)
    open(P, "wb").write((t.replace("\n", "\r\n") if crlf else t).encode("utf-8"))
    print("PATCHED  " + P)
v = open("verify_v5.py", "rb").read().decode("utf-8")
open("verify_v5.py", "wb").write(v.replace(OLD_H, NEW_H).encode("utf-8"))
print("ALL OK")
