# patch_case_gaddqn.py -- deskfan_gaddqn_formal.cpp: find the ranked csv one folder up when run
#                          from a case sub-folder (case_fan / case_flashlight). Idempotent.
import sys
P = "deskfan_gaddqn_formal.cpp"
OLD = ('    const string ranked = (argc >= 4) ? argv[3]\n'
       '        : "results\\\\DP_minus010\\\\tune_7s2a\\\\tune7s2a_p2_B10000_rm1_ranked.csv";\n')
NEW = ('    string ranked = (argc >= 4) ? argv[3]\n'
       '        : "results\\\\DP_minus010\\\\tune_7s2a\\\\tune7s2a_p2_B10000_rm1_ranked.csv";\n'
       '    // case wrappers (case_fan.hpp / case_flashlight.hpp) run inside a sub-folder -> look one level up\n'
       '    if (!fs::exists(ranked) && fs::exists(fs::path("..") / ranked)) ranked = (fs::path("..") / ranked).string();\n')
raw = open(P, "rb").read().decode("utf-8")
crlf = "\r\n" in raw
t = raw.replace("\r\n", "\n")
if "look one level up" in t:
    print("ALREADY  " + P); sys.exit(0)
if t.count(OLD) != 1:
    print("FAIL     " + P + ": expected line not found"); sys.exit(1)
t = t.replace(OLD, NEW)
open(P, "wb").write((t.replace("\n", "\r\n") if crlf else t).encode("utf-8"))
print("PATCHED  " + P)
