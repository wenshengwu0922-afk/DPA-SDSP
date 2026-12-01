#include "ga_ddqn_core.hpp"
#include <functional>
#include <set>

// cd D:\c++\DDQN_Test
// cmake --build build --config Release --target deskfan_model_value
// .\build\Release\deskfan_model_value.exe 8 40000 10
//     參數 1 = 執行緒數（預設 8）、參數 2 = NFE 預算（預設 40000）、參數 3 = seeds 數（預設 10，分析用 seeds 3001–）
//     輸出 modelvalue_B<預算>_runs.csv（append、可中斷續跑）；再跑 python analyze_model_value.py
// ============================================================================
//  題目貢獻實驗：模型要素的價值（desk fan SDSP-DPP）
//
//  求解器一律用提出方法 PROPOSED（GA + DDQN{A1,A2}、T1 參數、截斷獎勵、SP 狀態 7 個），
//  只改「規劃時使用的模型」，再用完整模型評估該計畫。
//
//  A 組（模型要素的價值）：以簡化模型規劃 → 以完整模型評估同一計畫（同一排列、同一終止點）
//    A0_FULL        完整模型（參考）
//    A1_NO_PROP     不考慮損傷傳遞：π_l = 0（破壞性解除不傷及相鄰零件）
//    A2_STATIC_FAIL 不考慮損傷回饋：式 (2-8) 只用初始受損 δ^0（拆卸中累積之損傷不提高解除失敗率）
//    A3_DET_NDR     確定性拆卸：φ ≡ 0（非破壞性解除只要可行就必定成功）
//    A4_NO_DPP_AVG  無 DPP 零件狀態資訊：δ_i^0 以全部零件之平均值取代
//    A5_NO_DPP_NEW  無 DPP 零件狀態資訊：δ_i^0 = 0（視為全新）
//  B 組（選擇性終止之價值）：完整模型、限制終止點
//    B1_COMPLETE     完全拆卸（k = n）
//    B2_HAZARD_ONLY  終止於最後一個危害件（k = k_min；危害件位置由搜尋決定 → 搜尋會把危害件往後排，非真正「只拆危害件」）
//    B3_MIN_DEPTH    最淺拆解：只拆到能取出危害件為止（先使 k_min 最小，再比利潤），其餘隨殘體破碎
//  C 組（參數敏感度 / 管理意涵）：完整模型、單一參數乘上倍率（1.0 倍即 A0_FULL）
//    C_W   單位時間拆卸成本 w          × {0.5, 0.75, 1.25, 1.5, 2}
//    C_PI  條件受損機率 π_l             × {0.5, 1.5, 2}（×0 即 A1_NO_PROP）
//    C_FL0 基礎非破壞解除失敗率 φ_l^0    × {0, 0.5, 1.5, 2}
//    C_DM0 初始受損機率 δ_i^0（產品狀態）× {0.5, 1.5, 2}（×0 即 A5_NO_DPP_NEW）
//    C_R3  殘體材料回收比例 r_3          × {0.5, 0.75, 1.25}（上限 r_2）
//    機率一律截斷於 [0,1]
//
//  同一排列之解碼序列只取決於幾何（式 (2-3)~(2-7)），與機率參數無關，
//  故簡化模型之計畫可直接以完整模型重新解碼，並於原終止點評估（程式會檢查序列相同）。
// ============================================================================

// ---- 完整模型資料快照 ----
struct DataSnap {
    decltype(PART) part; decltype(LIA) lia; decltype(OPER) oper; double wb; decltype(R_TIER) tier;
};
static DataSnap BASE;
static void snapBase() { BASE = {PART, LIA, OPER, Wb, R_TIER}; }
static void restoreBase() {
    PART = BASE.part; LIA = BASE.lia; OPER = BASE.oper; Wb = BASE.wb; R_TIER = BASE.tier;
    modelSwitch() = ModelSwitch{};
}

struct Scenario {
    string group, name, param;
    double level = 1.0;
    function<void()> apply;   // 在 restoreBase() 之後修改資料 / 開關
};

static vector<Scenario> buildScenarios() {
    vector<Scenario> v;
    auto add = [&](string g, string n, string par, double lv, function<void()> f) {
        v.push_back({std::move(g), std::move(n), std::move(par), lv, std::move(f)});
    };
    // ---- A 組 ----
    add("A", "A0_FULL", "-", 1.0, [] {});
    add("A", "A1_NO_PROP", "pi", 0.0, [] { for (auto& l : LIA) l.pi = 0.0; });
    add("A", "A2_STATIC_FAIL", "-", 1.0, [] { modelSwitch().phiMode = 1; });
    add("A", "A3_DET_NDR", "-", 1.0, [] { modelSwitch().phiMode = 2; });
    add("A", "A4_NO_DPP_AVG", "Dm0", 1.0, [] {
        double m = 0.0; for (const auto& p : PART) m += p.Dm0; m /= NP;
        for (auto& p : PART) p.Dm0 = m;
    });
    add("A", "A5_NO_DPP_NEW", "Dm0", 0.0, [] { for (auto& p : PART) p.Dm0 = 0.0; });
    // ---- B 組 ----
    add("B", "B1_COMPLETE", "-", 1.0, [] { modelSwitch().stopMode = 1; });
    add("B", "B2_HAZARD_ONLY", "-", 1.0, [] { modelSwitch().stopMode = 2; });
    add("B", "B3_MIN_DEPTH", "-", 1.0, [] { modelSwitch().stopMode = 3; });
    // ---- C 組 ----
    auto tag = [](const string& p, double s) {
        ostringstream os; os << "C_" << p << "_x" << s; return os.str();
    };
    for (double s : {0.5, 0.75, 1.25, 1.5, 2.0})
        add("C", tag("W", s), "w", s, [s] { Wb = BASE.wb * s; });
    for (double s : {0.5, 1.5, 2.0})
        add("C", tag("PI", s), "pi", s, [s] { for (auto& l : LIA) l.pi = clip01(l.pi * s); });
    for (double s : {0.0, 0.5, 1.5, 2.0})
        add("C", tag("FL0", s), "Fl0", s, [s] { for (auto& l : LIA) l.Fl0 = clip01(l.Fl0 * s); });
    for (double s : {0.5, 1.5, 2.0})
        add("C", tag("DM0", s), "Dm0", s, [s] { for (auto& p : PART) p.Dm0 = clip01(p.Dm0 * s); });
    for (double s : {0.5, 0.75, 1.25})
        add("C", tag("R3", s), "r3", s, [s] { R_TIER[RC] = (std::min)(R_TIER[RM], BASE.tier[RC] * s); });
    return v;
}

// ---- 讀 T1 參數（與 deskfan_state_ablation_v2.cpp 相同）----
static Params loadT1(const string& path) {
    ifstream in(path);
    if (!in) throw runtime_error("Cannot read " + path + " (T1 parameters of the proposed method)");
    string line; getline(in, line);
    vector<string> hdr; { string c; stringstream ss(line); while (getline(ss, c, ',')) hdr.push_back(c); }
    auto col = [&](const string& n) {
        for (size_t i = 0; i < hdr.size(); ++i) if (hdr[i] == n) return (int)i;
        throw runtime_error(path + " missing column " + n);
    };
    getline(in, line);
    vector<string> f; { string c; stringstream ss(line); while (getline(ss, c, ',')) f.push_back(c); }
    Params q;
    q.pc = stod(f[col("pc")]); q.pm = stod(f[col("pm")]); q.tour_k = stoi(f[col("tour_k")]);
    q.delta_s = stoi(f[col("delta_s")]); q.delta_M = stoi(f[col("delta_M")]); q.ell_max = stoi(f[col("ell_max")]);
    q.kappa = stod(f[col("kappa")]); q.r_invalid = stod(f[col("r_invalid")]); q.gamma = stod(f[col("gamma")]);
    q.learning_rate = stod(f[col("lr")]);
    q.batch_size = (size_t)stoi(f[col("batch")]); q.replay_capacity = (size_t)stoi(f[col("replay")]);
    q.target_sync_steps = stoi(f[col("target_sync")]); q.hidden = stoi(f[col("hidden")]);
    q.epsilon0 = stod(f[col("eps0")]); q.epsilon_min = stod(f[col("eps_min")]);
    q.epsilon_horizon = stod(f[col("eps_horizon")]);
    q.p_ls = stod(f[col("p_ls")]); q.dedupe = stoi(f[col("dedupe")]) != 0;
    q.n_actions = 7;
    q.reward_mode = 1;                     // 截斷負獎勵（PROPOSED）
    return q;
}

// ---- 計畫之組成：前 k 步之回收價值、拆卸成本、期望破壞性解除數，以及殘體價值 ----
struct Decomp { double val = 0, cost = 0, resid = 0, expDestr = 0; };
static Decomp decompose(const DecodedSolution& X, int k) {
    Decomp d;
    const int n = (int)X.seq.size();
    for (int t = 1; t <= k && t <= n; ++t) { d.val += X.val[t-1]; d.cost += X.cost[t-1]; d.expDestr += X.pdPart[t-1]; }
    for (int t = k + 1; t <= n; ++t) {
        const int i = X.seq[t-1];
        const double dm = X.dmTrace[(size_t)k * NP + (i-1)];
        d.resid += (PART[i-1].Haz == 1) ? PART[i-1].R * R_TIER[DP] : PART[i-1].R * (1.0 - dm) * R_TIER[RC];
    }
    return d;
}
static string joinInts(vector<int> v, bool sortIt) {
    if (sortIt) sort(v.begin(), v.end());
    ostringstream os;
    for (size_t i = 0; i < v.size(); ++i) os << (i ? " " : "") << v[i];
    return os.str();
}

int main(int argc, char** argv) {
    const int threads = (std::max)(1, (argc >= 2) ? stoi(argv[1]) : 8);
    const int budget  = (argc >= 3) ? stoi(argv[2]) : 40000;
    const int nSeeds  = (argc >= 4) ? stoi(argv[3]) : 10;
    vector<unsigned> seeds;
    for (int s = 0; s < nSeeds; ++s) seeds.push_back(3001u + (unsigned)s);   // 分析用 seeds（與調參 / 驗證 / 正式 seeds 分開）

    Params p;
    try { p = loadT1("gaddqn_grid3_A7_B20000_FULL_ranked.csv"); }
    catch (const exception& e) { cerr << e.what() << '\n'; return 1; }
    p.max_decode_calls = budget;

    GroupMask SP = maskNone();
    for (const auto& gr : GROUPS) if (gr.tag == "SP") SP = maskOf(gr.ids);
    AblationConfig cfg{"PROPOSED", SP, Control::DDQN, -1.0, false};
    cfg.actions = {6, 7};
    cfg.hasParams = true; cfg.params = p;

    snapBase();
    (void)fastTables();
    (void)decodePermutation(vector<int>([] { vector<int> v(NP); iota(v.begin(), v.end(), 1); return v; }()));

    const string OUT = "modelvalue_B" + to_string(budget) + "_runs.csv";
    set<string> done;
    {
        ifstream f(OUT); string line; bool header = true;
        while (getline(f, line)) {
            if (header) { header = false; continue; }
            stringstream ss(line); string g, n, s;
            getline(ss, g, ','); getline(ss, n, ','); getline(ss, s, ',');   // Group, Scenario, Param
            string lv, seed; getline(ss, lv, ','); getline(ss, seed, ',');
            done.insert(n + "#" + seed);
        }
    }
    const bool newFile = [&] { ifstream f(OUT); return !f.good() || f.peek() == ifstream::traits_type::eof(); }();
    ofstream out(OUT, ios::app);
    if (!out) { cerr << "Cannot open " << OUT << '\n'; return 1; }
    if (newFile) {
        out << "Group,Scenario,Param,Level,Seed,F_own,kStar_own,kMin,nRemoved,ExpDestr_own,Val_own,Cost_own,Resid_own,"
               "F_true_fixed,F_true_reopt,kStar_true,ExpDestr_true,Val_true,Cost_true,Resid_true,SeqSame,"
               "Decodes,TimeSec,StopSet,Chromosome\n";
        out.flush();
    }

    const auto scen = buildScenarios();
    size_t todoTotal = 0;
    for (const auto& sc : scen) for (unsigned s : seeds) if (!done.count(sc.name + "#" + to_string(s))) ++todoTotal;
    cout << "MODEL VALUE  NP=" << NP << "  budget=" << budget << "  seeds=" << seeds.front() << "-" << seeds.back()
         << "  scenarios=" << scen.size() << "  todo runs=" << todoTotal << "  threads=" << threads << "\n"
         << "PARAMS " << p.key() << "\n\n" << flush;

    const auto t0 = chrono::steady_clock::now();
    size_t finished = 0;
    for (const auto& sc : scen) {
        vector<unsigned> todo;
        for (unsigned s : seeds) if (!done.count(sc.name + "#" + to_string(s))) todo.push_back(s);
        if (todo.empty()) continue;

        // ---- 以該情境之模型求解（多執行緒；資料與開關於執行緒啟動前設定、執行中不變）----
        restoreBase();
        sc.apply();
        vector<RunResult> res(todo.size());
        vector<char> ok(todo.size(), 0);
        atomic<size_t> next{0};
        auto worker = [&]() {
            for (;;) {
                const size_t j = next.fetch_add(1);
                if (j >= todo.size()) return;
                vector<string> slog;
                try { res[j] = runOnce(p, todo[j], cfg, slog); ok[j] = 1; }
                catch (const exception& e) {
                    lock_guard<mutex> lk(gIoMutex);
                    cerr << "[ERROR] " << sc.name << " seed " << todo[j] << ": " << e.what() << '\n';
                }
            }
        };
        vector<thread> pool;
        for (int t = 0; t < (std::min)(threads, (int)todo.size()); ++t) pool.emplace_back(worker);
        for (auto& th : pool) th.join();

        // ---- 以該情境之模型計算計畫組成（own）----
        vector<Decomp> own(todo.size());
        for (size_t j = 0; j < todo.size(); ++j)
            if (ok[j]) own[j] = decompose(res[j].best_dec, res[j].best_dec.kStar);

        // ---- 切回完整模型，重新解碼同一排列並於原終止點評估（true）----
        restoreBase();
        for (size_t j = 0; j < todo.size(); ++j) {
            if (!ok[j]) continue;
            const RunResult& r = res[j];
            const DecodedSolution& D = r.best_dec;
            const DecodedSolution T = decodePermutation(r.best_chromosome);
            const int k = D.kStar;
            const Decomp tr = decompose(T, k);
            const bool seqSame = (T.seq == D.seq);
            vector<int> prefix(D.seq.begin(), D.seq.begin() + k);

            out << sc.group << ',' << sc.name << ',' << sc.param << ',' << sc.level << ',' << todo[j] << ','
                << setprecision(10) << D.F << ',' << k << ',' << D.kMin << ',' << k << ','
                << own[j].expDestr << ',' << own[j].val << ',' << own[j].cost << ',' << own[j].resid << ','
                << valueAtStop(T, k) << ',' << T.F << ',' << T.kStar << ','
                << tr.expDestr << ',' << tr.val << ',' << tr.cost << ',' << tr.resid << ',' << (seqSame ? 1 : 0) << ','
                << r.decode_calls << ',' << setprecision(4) << r.time_sec << ','
                << joinInts(prefix, true) << ',' << joinInts(r.best_chromosome, false) << '\n';
            if (!seqSame) cerr << "[WARN] decoded sequence differs under full model: " << sc.name << " seed " << todo[j] << '\n';
        }
        out.flush();
        finished += todo.size();

        double mOwn = 0, mTrue = 0; int n = 0;
        for (size_t j = 0; j < todo.size(); ++j) if (ok[j]) {
            mOwn += res[j].best_dec.F;
            restoreBase();
            mTrue += valueAtStop(decodePermutation(res[j].best_chromosome), res[j].best_dec.kStar);
            ++n;
        }
        const double el = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
        cout << left << setw(16) << sc.name << right << "  runs=" << setw(3) << n
             << "  F_own=" << fixed << setprecision(4) << (n ? mOwn / n : 0.0)
             << "  F_true=" << (n ? mTrue / n : 0.0)
             << "  [" << finished << "/" << todoTotal << "  " << setprecision(1) << el / 60 << " min, ETA "
             << (finished ? el / finished * (todoTotal - finished) / 60 : 0.0) << " min]\n" << defaultfloat << flush;
    }
    restoreBase();
    cout << "\nDONE  → " << OUT << "\n";
    return 0;
}
