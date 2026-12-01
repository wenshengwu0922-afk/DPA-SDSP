# patch_v3.py -- reward_mode switch for tuning, abl30b seeds + core14 (reward family), Fisher test on failures
# run in D:\c++\DDQN_Final_test :  python patch_v3.py
import os, shutil, sys
HUNKS = {
    'deskfan_tune_7s2a.cpp': [
        ('//     11 factors in columns 1,2,5..13; columns 3,4 = gamma x lr interaction\n//\n//  Common: 7 states (FINAL_OLD_IDS), actions A1/A2, reward_mode = 0,\n//          tuning seeds 1001-1010, NFE budget 10000 (default)\n//\n',
         '//     11 factors in columns 1,2,5..13; columns 3,4 = gamma x lr interaction\n//\n//  Common: 7 states (FINAL_OLD_IDS), actions A1/A2, reward_mode from argv (default 0),\n//          tuning seeds 1001-1010, NFE budget 10000 (default)\n//\n'),
        ('//\n//  Usage\n//    deskfan_tune_7s2a.exe p1 [threads=8] [budget=10000] [outDir]\n//    deskfan_tune_7s2a.exe p2 <p1_ranked.csv> [threads=8] [budget=10000] [outDir]\n//  Output (append, resumable by ConfigKey+Seed)\n//    <outDir>/tune7s2a_p1_B<budget>_runs.csv   (one row per run)\n',
         '//\n//  Usage\n//    deskfan_tune_7s2a.exe p1 [threads=8] [budget=10000] [outDir] [reward_mode=0]\n//    deskfan_tune_7s2a.exe p2 <p1_ranked.csv> [threads=8] [budget=10000] [outDir] [reward_mode=0]\n//    reward_mode 1 = clipped reward max(0, .); output prefix then gets "_rm1"\n//  Output (append, resumable by ConfigKey+Seed)\n//    <outDir>/tune7s2a_p1_B<budget>_runs.csv   (one row per run)\n'),
        ('\n// Initial DDQN / improvement-step settings used in Phase 1 (middle levels of Phase 2)\nstatic Params initialParams(int budget) {\n    Params p;\n',
         '\n// Initial DDQN / improvement-step settings used in Phase 1 (middle levels of Phase 2)\nstatic int g_reward_mode = 0;   // set from the command line\n\nstatic Params initialParams(int budget) {\n    Params p;\n'),
        ('    p.batch_size = 32; p.replay_capacity = 5000; p.target_sync_steps = 500; p.hidden = 64;\n    p.epsilon0 = 1.0; p.epsilon_min = 0.05; p.epsilon_horizon = 100.0;\n    p.p_ls = 1.0; p.dedupe = true; p.reward_mode = 0;\n    p.n_actions = 2; p.max_decode_calls = budget;\n    return p;\n',
         '    p.batch_size = 32; p.replay_capacity = 5000; p.target_sync_steps = 500; p.hidden = 64;\n    p.epsilon0 = 1.0; p.epsilon_min = 0.05; p.epsilon_horizon = 100.0;\n    p.p_ls = 1.0; p.dedupe = true; p.reward_mode = g_reward_mode;\n    p.n_actions = 2; p.max_decode_calls = budget;\n    return p;\n'),
        ('\n    if (argc < 2 || (string(argv[1]) != "p1" && string(argv[1]) != "p2")) {\n        cerr << "Usage:\\n  deskfan_tune_7s2a.exe p1 [threads=8] [budget=10000] [outDir]\\n"\n                "  deskfan_tune_7s2a.exe p2 <p1_ranked.csv> [threads=8] [budget=10000] [outDir]\\n";\n        return 1;\n    }\n',
         '\n    if (argc < 2 || (string(argv[1]) != "p1" && string(argv[1]) != "p2")) {\n        cerr << "Usage:\\n  deskfan_tune_7s2a.exe p1 [threads=8] [budget=10000] [outDir] [reward_mode=0]\\n"\n                "  deskfan_tune_7s2a.exe p2 <p1_ranked.csv> [threads=8] [budget=10000] [outDir] [reward_mode=0]\\n";\n        return 1;\n    }\n'),
        ('    const int threads = (argc > a) ? (std::max)(1, stoi(argv[a])) : 8; ++a;\n    const int budget  = (argc > a) ? stoi(argv[a]) : 10000; ++a;\n    const string outDir = (argc > a) ? argv[a] : "results\\\\DP_minus010\\\\tune_7s2a";\n\n    vector<unsigned> seeds;\n',
         '    const int threads = (argc > a) ? (std::max)(1, stoi(argv[a])) : 8; ++a;\n    const int budget  = (argc > a) ? stoi(argv[a]) : 10000; ++a;\n    const string outDir = (argc > a) ? argv[a] : "results\\\\DP_minus010\\\\tune_7s2a"; ++a;\n    g_reward_mode = (argc > a) ? stoi(argv[a]) : 0;\n    if (g_reward_mode != 0 && g_reward_mode != 1) { cerr << "reward_mode must be 0 or 1\\n"; return 1; }\n\n    vector<unsigned> seeds;\n'),
        ('\n    fs::create_directories(outDir);\n    const string prefix = (fs::path(outDir) / ("tune7s2a_" + phase + "_B" + to_string(budget))).string();\n    const string runsFile = prefix + "_runs.csv", designFile = prefix + "_design.csv";\n\n',
         '\n    fs::create_directories(outDir);\n    const string prefix = (fs::path(outDir) / ("tune7s2a_" + phase + "_B" + to_string(budget) + (g_reward_mode ? "_rm1" : ""))).string();\n    const string runsFile = prefix + "_runs.csv", designFile = prefix + "_design.csv";\n\n'),
        ('    {\n        ofstream o(designFile);\n        o << "# phase=" << phase << " budget=" << budget << " seeds=1001-1010 states=7 actions=A1,A2 reward_mode=0\\n";\n        o << "# GA source=" << gaSrc << "\\n";\n        o << "Row,ConfigKey," << PARAM_HDR;\n',
         '    {\n        ofstream o(designFile);\n        o << "# phase=" << phase << " budget=" << budget << " seeds=1001-1010 states=7 actions=A1,A2 reward_mode=" << g_reward_mode << "\\n";\n        o << "# GA source=" << gaSrc << "\\n";\n        o << "Row,ConfigKey," << PARAM_HDR;\n'),
        ('    cout << "GA+DDQN 7s2a tuning  phase=" << phase << "  configs=" << design.size()\n         << "  seeds=" << seeds.size() << "  runs TODO=" << jobs.size() << "/" << design.size() * seeds.size()\n         << "  NFE=" << budget << "  threads=" << threads << "\\nGA source: " << gaSrc\n         << "\\nout: " << runsFile << "\\n\\n" << flush;\n\n',
         '    cout << "GA+DDQN 7s2a tuning  phase=" << phase << "  configs=" << design.size()\n         << "  seeds=" << seeds.size() << "  runs TODO=" << jobs.size() << "/" << design.size() * seeds.size()\n         << "  NFE=" << budget << "  threads=" << threads << "  reward_mode=" << g_reward_mode << "\\nGA source: " << gaSrc\n         << "\\nout: " << runsFile << "\\n\\n" << flush;\n\n'),
    ],
    'final_ablation_7s2a.cpp': [
        ('//    * output prefix carries the seed set, so different seed sets never mix\n//  Usage\n//    final_ablation_7s2a.exe <ranked.csv> [abl30] [threads=8] [budget=10000] [outDir] [core13|all]\n// ============================================================================\n\n',
         '//    * output prefix carries the seed set, so different seed sets never mix\n//  Usage\n//    final_ablation_7s2a.exe <ranked.csv> [abl30|abl30b] [threads=8] [budget=10000] [outDir] [core13|core14|all]\n//    core14 = core13 + FULL7 with the other reward_mode (FULL7_NOCLIP when the ranked row uses 1)\n//    abl30b = 4001-4030 (fresh seeds for the final ablation)\n// ============================================================================\n\n'),
        ('    if (argc < 2) {\n        cerr << "Usage:\\n"\n             << "  final_ablation_7s2a.exe <ranked.csv> [abl30|valid10|valid20|valid40] "\n             << "[threads=8] [budget=10000] [outDir] [core13|all]\\n";\n        return 1;\n    }\n',
         '    if (argc < 2) {\n        cerr << "Usage:\\n"\n             << "  final_ablation_7s2a.exe <ranked.csv> [abl30|abl30b|valid10|valid20|valid40] "\n             << "[threads=8] [budget=10000] [outDir] [core13|core14|all]\\n";\n        return 1;\n    }\n'),
        ('\n    const string configSet = (argc >= 7) ? argv[6] : "core13";\n    if (configSet != "core13" && configSet != "all") {\n        cerr << "config set must be core13 or all\\n";\n        return 1;\n    }\n',
         '\n    const string configSet = (argc >= 7) ? argv[6] : "core13";\n    if (configSet != "core13" && configSet != "core14" && configSet != "all") {\n        cerr << "config set must be core13, core14 or all\\n";\n        return 1;\n    }\n'),
        ('    if (seedSet == "abl30") {\n        for (unsigned s = 3001; s <= 3030; ++s) seeds.push_back(s);\n    } else if (seedSet == "valid10") {\n        for (unsigned s = 2001; s <= 2010; ++s) seeds.push_back(s);\n',
         '    if (seedSet == "abl30") {\n        for (unsigned s = 3001; s <= 3030; ++s) seeds.push_back(s);\n    } else if (seedSet == "abl30b") {\n        for (unsigned s = 4001; s <= 4030; ++s) seeds.push_back(s);\n    } else if (seedSet == "valid10") {\n        for (unsigned s = 2001; s <= 2010; ++s) seeds.push_back(s);\n'),
        ('        for (unsigned s = 2001; s <= 2040; ++s) seeds.push_back(s);\n    } else {\n        cerr << "seed set must be abl30 / valid10 / valid20 / valid40\\n";\n        return 1;\n    }\n',
         '        for (unsigned s = 2001; s <= 2040; ++s) seeds.push_back(s);\n    } else {\n        cerr << "seed set must be abl30 / abl30b / valid10 / valid20 / valid40\\n";\n        return 1;\n    }\n'),
        ('\n    vector<AblationConfig> configs = buildFinalAblationConfigs();\n    if (configSet == "core13") {\n        try { configs = keepCore13(std::move(configs)); }\n        catch (const exception& e) { cerr << "[CONFIG ERROR] " << e.what() << \'\\n\'; return 1; }\n',
         '\n    vector<AblationConfig> configs = buildFinalAblationConfigs();\n    if (configSet == "core13" || configSet == "core14") {\n        try { configs = keepCore13(std::move(configs)); }\n        catch (const exception& e) { cerr << "[CONFIG ERROR] " << e.what() << \'\\n\'; return 1; }\n'),
        ('        try { configs = keepCore13(std::move(configs)); }\n        catch (const exception& e) { cerr << "[CONFIG ERROR] " << e.what() << \'\\n\'; return 1; }\n    }\n\n',
         '        try { configs = keepCore13(std::move(configs)); }\n        catch (const exception& e) { cerr << "[CONFIG ERROR] " << e.what() << \'\\n\'; return 1; }\n    }\n    if (configSet == "core14") {\n        // reward family: FULL7 with the other reward definition (own Params copy)\n        AblationConfig cf;\n        cf.mask = maskOf(vector<int>(FINAL_OLD_IDS.begin(), FINAL_OLD_IDS.end()));\n        cf.ctrl = Control::DDQN;\n        cf.actions = {OLD_A1_ID, OLD_A2_ID};\n        cf.hasParams = true;\n        cf.params = p;\n        cf.params.reward_mode = (p.reward_mode == 1) ? 0 : 1;\n        cf.name = (p.reward_mode == 1) ? "FULL7_NOCLIP" : "FULL7_CLIP";\n        configs.push_back(std::move(cf));\n    }\n\n'),
        ('         << " kappa=" << p.kappa\n         << \'\\n\'\n         << "SeedSet=" << seedSet << " (" << seeds.front() << "-" << seeds.back() << ")"\n         << " ConfigSet=" << configSet << \'\\n\'\n',
         '         << " kappa=" << p.kappa\n         << \'\\n\'\n         << "reward_mode=" << p.reward_mode << \'\\n\'\n         << "SeedSet=" << seedSet << " (" << seeds.front() << "-" << seeds.back() << ")"\n         << " ConfigSet=" << configSet << \'\\n\'\n'),
        ('\n            try {\n                r = runOnce7s2a(p, job.seed, cfg, slog);\n            } catch (const exception& e) {\n                lock_guard<mutex> lk(ioMutex);\n',
         '\n            try {\n                r = runOnce7s2a(cfg.hasParams ? cfg.params : p, job.seed, cfg, slog);\n            } catch (const exception& e) {\n                lock_guard<mutex> lk(ioMutex);\n'),
    ],
    'analyze tool\\analyze_ablation_7s2a.py': [
        ('    # ---- families (each family: its own Friedman + its own Holm)\n    fams = {"component": [c for c in COMPONENT if c in order],\n            "state": [c for c in order if c.startswith("DROP_S")]}\n    if a.test_extra:\n        fams["extra"] = [c for c in order if c != a.ref and not any(c in v for v in fams.values())]\n',
         '    # ---- families (each family: its own Friedman + its own Holm)\n    fams = {"component": [c for c in COMPONENT if c in order],\n            "state": [c for c in order if c.startswith("DROP_S")],\n            "reward": [c for c in order if c in ("FULL7_NOCLIP", "FULL7_CLIP")]}\n    if a.test_extra:\n        fams["extra"] = [c for c in order if c != a.ref and not any(c in v for v in fams.values())]\n'),
        ('                   "win": int((diff > 1e-9).sum()), "tie": int((diff.abs() <= 1e-9).sum()),\n                   "loss": int((diff < -1e-9).sum()), "W_F": W, "p_F": p, "FriedmanRank": ranks[c]}\n            if kc:\n                Wk, pk = wilcoxon_p(K[c], K[a.ref])\n',
         '                   "win": int((diff > 1e-9).sum()), "tie": int((diff.abs() <= 1e-9).sum()),\n                   "loss": int((diff < -1e-9).sum()), "W_F": W, "p_F": p, "FriedmanRank": ranks[c]}\n            # failure count vs reference: Fisher exact test (2x2, two-sided)\n            fv, fr = int((sub[c] < FAIL_F).sum()), int((sub[a.ref] < FAIL_F).sum())\n            row.update({"fail": fv, "fail_ref": fr,\n                        "p_fail": stats.fisher_exact([[fv, n - fv], [fr, n - fr]])[1]})\n            if kc:\n                Wk, pk = wilcoxon_p(K[c], K[a.ref])\n'),
        ('        t["pHolm_F"] = multipletests(t["p_F"], method="holm")[1]\n        t["sig_F"] = np.where(t["pHolm_F"] < a.alpha, np.where(t["meanDiffF"] < 0, "worse", "better"), "n.s.")\n        if kc:\n            t["pHolm_conv"] = multipletests(t["p_conv"], method="holm")[1]\n',
         '        t["pHolm_F"] = multipletests(t["p_F"], method="holm")[1]\n        t["sig_F"] = np.where(t["pHolm_F"] < a.alpha, np.where(t["meanDiffF"] < 0, "worse", "better"), "n.s.")\n        t["pHolm_fail"] = multipletests(t["p_fail"], method="holm")[1]\n        t["sig_fail"] = np.where(t["pHolm_fail"] < a.alpha,\n                                 np.where(t["fail"] > t["fail_ref"], "more fails", "fewer fails"), "n.s.")\n        if kc:\n            t["pHolm_conv"] = multipletests(t["p_conv"], method="holm")[1]\n'),
        ('        rep.append(f"Wilcoxon signed-rank vs {a.ref} (two-sided), Holm over {len(members)} comparisons. "\n                   "win/tie/loss = seeds where the variant is better / equal / worse. "\n                   "Ties are dropped by the test.\\n")\n        rep.append(md_table(t.drop(columns=["family"])))\n        tests_all.append(t)\n',
         '        rep.append(f"Wilcoxon signed-rank vs {a.ref} (two-sided), Holm over {len(members)} comparisons. "\n                   "win/tie/loss = seeds where the variant is better / equal / worse. "\n                   "Ties are dropped by the test. Failure counts (F < 371) compared with Fisher\'s exact test, "\n                   "Holm within the family.\\n")\n        rep.append(md_table(t.drop(columns=["family"])))\n        tests_all.append(t)\n'),
        ('\n    # mean Friedman rank of the reference in each family -> descriptive table uses the component family\n    desc = desc.join(tests[["family", "pHolm_F", "sig_F"] + (["pHolm_conv", "sig_conv"] if kc else [])],\n                     how="left")\n    desc.to_csv(prefix + "_ablation_summary.csv", encoding="utf-8")\n',
         '\n    # mean Friedman rank of the reference in each family -> descriptive table uses the component family\n    desc = desc.join(tests[["family", "pHolm_F", "sig_F", "pHolm_fail", "sig_fail"]\n                           + (["pHolm_conv", "sig_conv"] if kc else [])],\n                     how="left")\n    desc.to_csv(prefix + "_ablation_summary.csv", encoding="utf-8")\n'),
        ('        o.write("\\n".join(rep) + "\\n")\n    print("\\n".join(rep[:4]))\n    print(tests[["family", "meanDiffF", "win", "tie", "loss", "pHolm_F", "sig_F"]].to_string())\n    print(f"\\nreport: {prefix}_ablation_report.md")\n\n',
         '        o.write("\\n".join(rep) + "\\n")\n    print("\\n".join(rep[:4]))\n    print(tests[["family", "meanDiffF", "win", "tie", "loss", "pHolm_F", "sig_F", "fail", "pHolm_fail"]].to_string())\n    print(f"\\nreport: {prefix}_ablation_report.md")\n\n'),
    ],
    'analyze tool\\analyze_tune_7s2a.py': [
        ('        "states=7 (FINAL_OLD_IDS) actions=A1,A2 reward_mode=0",',
         '        "states=7 (FINAL_OLD_IDS) actions=A1,A2 reward_mode="\n        + ",".join(str(int(v)) for v in sorted(df["reward_mode"].unique())),'),
    ],
}

ok = True
for path, hunks in HUNKS.items():
    if not os.path.exists(path):
        print("MISSING ", path); ok = False; continue
    raw = open(path, "rb").read().decode("utf-8")
    crlf = "\r\n" in raw
    text = raw.replace("\r\n", "\n")
    if "abl30b" in text or "g_reward_mode" in text or "FULL7_NOCLIP" in text or "sorted(df[\"reward_mode\"]" in text:
        print("ALREADY ", path); continue
    for i, (old, new) in enumerate(hunks, 1):
        if text.count(old) != 1:
            print(f"FAIL    {path}: hunk {i} matched {text.count(old)} times"); ok = False; break
        text = text.replace(old, new)
    else:
        shutil.copy2(path, path + ".bak_v2")
        if crlf: text = text.replace("\n", "\r\n")
        open(path, "wb").write(text.encode("utf-8"))
        print(f"PATCHED {path} ({len(hunks)} hunks, backup .bak_v2)")
print("ALL OK" if ok else "SOME FILES NOT PATCHED - nothing was changed in those files")
sys.exit(0 if ok else 1)
