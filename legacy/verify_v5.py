# verify_v5.py -- adds the v5 fields to ga_ddqn_core.hpp (idempotent) and checks all v5 files
import hashlib, os, sys
CORE = "ga_ddqn_core.hpp"
ADD = ("    int  stateSet = 0;             // 0 = 7s2a s1..s7 packing; 1 = v5 compact set [REL, S28, S05]\n"
       "    bool useRel = false;           // v5: include REL (A1 applicability) in the input\n"
       "    bool ruleRel = false;          // RANDOM_OP override: A2 iff REL == 0, else A1 (hand-crafted rule)\n")
raw = open(CORE, "rb").read()
bom = raw.startswith(b"\xef\xbb\xbf")
text = raw.decode("utf-8-sig")
crlf = "\r\n" in text
t = text.replace("\r\n", "\n")
if "ruleRel" not in t:
    lines = t.split("\n")
    hit = [i for i, l in enumerate(lines) if "vector<double> randWeights;" in l]
    if len(hit) != 1:
        print("FAIL     ga_ddqn_core.hpp: randWeights line found", len(hit), "times"); sys.exit(1)
    if not os.path.exists(CORE + ".bak_v5"):
        open(CORE + ".bak_v5", "wb").write(raw)
    lines[hit[0] + 1:hit[0] + 1] = ADD.rstrip("\n").split("\n")
    t = "\n".join(lines)
    out = t.replace("\n", "\r\n") if crlf else t
    open(CORE, "wb").write((b"\xef\xbb\xbf" if bom else b"") + out.encode("utf-8"))
    print("UPDATED  ga_ddqn_core.hpp (3 fields added, backup .bak_v5)")
else:
    print("ALREADY  ga_ddqn_core.hpp has the v5 fields")

def h(p):
    s = open(p, "rb").read().decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n").rstrip()
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]
EXP = {"ga_ddqn_7s2a_core.hpp": "5e1f4ee57d967d61",
       "final_ablation_7s2a.cpp": "f6c8c8f6a7dff895",
       "analyze tool/analyze_ablation_7s2a.py": "e77dc079d7a2ad89"}
bad = 0
for p, e in EXP.items():
    ok = h(p) == e
    bad += not ok
    print(("OK       " if ok else "DAMAGED  ") + p + ("" if ok else "  -> paste that block again"))
hc = h(CORE)
print("OK       ga_ddqn_core.hpp" if hc == "2c311950b12971e8"
      else "NOTE     ga_ddqn_core.hpp differs from my reference copy elsewhere (fields are in place; build will tell)")
print("ALL OK" if bad == 0 else "STOP: fix the damaged file(s) first")
sys.exit(1 if bad else 0)
