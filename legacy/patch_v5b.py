# patch_v5b.py -- v5final without FULL7_DDQN (new-version ablation only, 12 configs)
#                 + analyze --exclude option; updates verify_v5.py hashes. Idempotent.
import hashlib, sys
def rd(p):
    raw = open(p, "rb").read().decode("utf-8-sig"); return raw, "\r\n" in raw, raw.replace("\r\n", "\n")
def wr(p, t, crlf):
    open(p, "wb").write((t.replace("\n", "\r\n") if crlf else t).encode("utf-8"))
def h(p):
    s = open(p, "rb").read().decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n").rstrip()
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]
EDITS = {
    "final_ablation_7s2a.cpp": [
        ('    v5("V5_NO_S05", true, {28}, p.reward_mode);\n'
         '    { AblationConfig cf; cf.name = "FULL7_DDQN"; cf.mask = maskOf(S7); cf.ctrl = Control::DDQN; cf.actions = A12; c.push_back(cf); }\n',
         '    v5("V5_NO_S05", true, {28}, p.reward_mode);\n'),
    ],
    "analyze tool/analyze_ablation_7s2a.py": [
        ('    ap.add_argument("--test-extra", action="store_true",\n',
         '    ap.add_argument("--exclude", default="", help="comma-separated configs to leave out")\n'
         '    ap.add_argument("--test-extra", action="store_true",\n'),
        ('    df = df.drop_duplicates([cc, sc], keep="first")\n',
         '    df = df.drop_duplicates([cc, sc], keep="first")\n'
         '    if a.exclude:\n'
         '        df = df[~df[cc].isin([x.strip() for x in a.exclude.split(",") if x.strip()])]\n'),
    ],
}
NEW = {"final_ablation_7s2a.cpp": "f6c8c8f6a7dff895", "analyze tool/analyze_ablation_7s2a.py": "e77dc079d7a2ad89"}
OLD = {"final_ablation_7s2a.cpp": "13eebf4ce4bd0e60", "analyze tool/analyze_ablation_7s2a.py": "532f5ff264774a0f"}
ok = True
for p, eds in EDITS.items():
    raw, crlf, t = rd(p)
    if h(p) == NEW[p]:
        print("ALREADY ", p); continue
    if h(p) != OLD[p]:
        print("FAIL    ", p, "is not the v5 version - run blocks 1-3 first"); ok = False; continue
    for o, n in eds:
        if t.count(o) != 1: print("FAIL    ", p, "edit not found"); ok = False; break
        t = t.replace(o, n)
    else:
        wr(p, t, crlf); print("PATCHED ", p)
raw, crlf, t = rd("verify_v5.py")
for p in OLD: t = t.replace(OLD[p], NEW[p])
wr("verify_v5.py", t, crlf)
print("ALL OK" if ok else "SOME FILES NOT PATCHED")
sys.exit(0 if ok else 1)
