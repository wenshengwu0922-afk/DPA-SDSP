#!/usr/bin/env python3
"""
check_par_equiv.py -- old (sequential / 4-thread) vs new (8 concurrent runs) formal outputs

usage (in D:\\c++\\DDQN_Final_test)
    python ".\\analyze tool\\check_par_equiv.py" seqcheck .

For every <old>/formal_B*_<ALG>.csv: the new file must give the same rows except TimeSec,
and <old>/convergence_curve/..._convergence.csv must be identical to the new trace.
Also prints the mean time per run old -> new.
"""
import glob
import hashlib
import os
import sys

import pandas as pd


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b.replace(b"\r\n", b"\n"))
    return h.hexdigest()


def main():
    old_dir, new_dir = sys.argv[1], sys.argv[2]
    files = sorted(f for f in glob.glob(os.path.join(old_dir, "formal_B*_*.csv"))
                   if not f.endswith(("_compare_table.csv", "_convergence.csv")))
    if not files:
        sys.exit(f"no formal_B*_<ALG>.csv in {old_dir}")
    bad = 0
    print(f"{'file':34s} {'rows':>4s}  {'result':10s} {'trace':10s} {'time old -> new (s)':>22s}")
    for f in files:
        name = os.path.basename(f)
        g = os.path.join(new_dir, name)
        if not os.path.exists(g):
            print(f"{name:34s}  new file missing");  bad += 1;  continue
        a, b = pd.read_csv(f), pd.read_csv(g)
        ta, tb = a.TimeSec.mean(), b.TimeSec.mean()
        a, b = a.drop(columns="TimeSec"), b.drop(columns="TimeSec")
        same = a.shape == b.shape and a.equals(b)
        to = os.path.join(old_dir, "convergence_curve", name[:-4] + "_convergence.csv")
        tn = os.path.join(new_dir, "convergence_curve", name[:-4] + "_convergence.csv")
        tr = "n/a" if not os.path.exists(to) else ("same" if os.path.exists(tn) and sha(to) == sha(tn) else "DIFF")
        bad += (not same) + (tr == "DIFF")
        print(f"{name:34s} {len(a):4d}  {'same' if same else 'DIFF':10s} {tr:10s} {ta:9.2f} -> {tb:9.2f}")
    print("\nALL IDENTICAL (only TimeSec differs)" if bad == 0 else f"\n{bad} DIFFERENCE(S) -- send me this output")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
