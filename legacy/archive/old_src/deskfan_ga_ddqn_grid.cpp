#include "ga_ddqn_core.hpp"

// cd D:\c++\DDQN_Test
// cmake --build build --config Release
// .\build\Release\deskfan_ga_ddqn_grid.exe                 (直接執行：800 組隨機 + 4 組錨點、FULL 狀態、8 執行緒)
// .\build\Release\deskfan_ga_ddqn_grid.exe 400 8 full      (參數：組數  執行緒  狀態 full|none)
//
// ---- 第三輪：a1–a7 版的 DDQN 參數重調（GA/算子參數固定為網格第 1 名）----
// .\build\Release\deskfan_ga_ddqn_grid.exe 150 8 full ddqn7 20000     (DDQN 選動作，150 組)
// .\build\Release\deskfan_ga_ddqn_grid.exe 10 8 random ddqn7 20000    (隨機選動作對照：只調 p_ls)
//   參數 4 = 搜尋空間 all（第二輪 19 參數，預設）| ddqn7（只調 DDQN/ε/p_ls，動作 a1–a7）
//   參數 5 = NFE 預算（預設 40000）
//   輸出：gaddqn_grid3_A7_B<預算>_FULL / _RANDOM_*
// ============================================================================
//  GA + DDQN 參數網格（隨機搜尋，19 個參數）
//   - N = 100、NFE = 40000、tuning seeds 1001–1010（和 QL-PSO / QL-GA / DMACO 調參相同）
//   - 狀態固定用 FULL（S01–S36）；狀態消融等參數定了再做
//   - 可續跑：以參數 key + seed 為準，中斷後重跑同一指令即可
//     （組數不同 → 抽到的前 N 組相同，只是多/少跑幾組，已跑的不會重跑）
//   - 要改搜尋範圍 → 改下面 Space；錨點（原本預設值等）一定會跑
// ============================================================================

struct Space {
    // ---- GA ----
    vector<double> pc          {0.5, 0.6, 0.7, 0.8, 0.9, 1.0};
    vector<double> pm          {0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9};
    vector<int>    tour_k      {2, 3, 4, 5};
    // ---- 局部算子 a1–a5 ----
    vector<int>    delta_s     {1, 2, 3, 5, 8};
    vector<int>    delta_M     {2, 3, 5, 8, 12, 16, 20};
    vector<int>    ell_max     {3, 4, 6, 8, 12, 16, 20};
    // ---- reward ----
    vector<double> kappa       {0.0, 0.05, 0.1, 0.2, 0.5, 1.0};
    vector<double> r_invalid   {-0.05, -0.1, -0.5};
    // ---- DDQN ----
    vector<double> gamma       {0.0, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99};
    vector<double> lr          {5e-5, 1e-4, 3e-4, 5e-4, 1e-3, 3e-3};
    vector<int>    batch       {32, 64, 128};
    vector<int>    replay      {5000, 20000, 50000};
    vector<int>    target_sync {50, 100, 200, 500, 1000};
    vector<int>    hidden      {32, 64, 128};
    // ---- ε-greedy：ε = max(ε_min, ε0·0.96^(H·進度)) ----
    vector<double> eps0        {0.5, 1.0};
    vector<double> eps_min     {0.01, 0.02, 0.05, 0.10, 0.20};
    vector<double> eps_horizon {25.0, 50.0, 100.0, 150.0, 200.0, 300.0};
    // ---- 預算分配 / 多樣性 ----
    vector<double> p_ls        {0.1, 0.25, 0.5, 0.75, 1.0};
    vector<int>    dedupe      {0, 1};
};

static const string PREFIX_BASE = "gaddqn_grid2_B40000";

template <class T> T pick(const vector<T>& v, mt19937& g) {
    uniform_int_distribution<size_t> D(0, v.size() - 1);
    return v[D(g)];
}

vector<Params> buildGrid(int maxConfigs) {
    const Space S;
    vector<Params> out;
    set<string> keys;
    auto add = [&](const Params& p) { if (keys.insert(p.key()).second) out.push_back(p); };

    // 錨點：原本設定、加 dedupe、減少局部步
    Params base;   // 預設值 = 目前 GA+DDQN
    add(base);
    { Params p = base; p.dedupe = true; add(p); }
    { Params p = base; p.p_ls = 0.5; add(p); }
    { Params p = base; p.p_ls = 0.25; p.dedupe = true; add(p); }

    mt19937 g(20260925u);   // 固定抽樣 → 每次產生同一批 config，續跑才對得上
    int guard = 0;
    while ((int)out.size() < maxConfigs + 4 && guard++ < maxConfigs * 50) {
        Params p;
        p.pc = pick(S.pc, g);             p.pm = pick(S.pm, g);           p.tour_k = pick(S.tour_k, g);
        p.delta_s = pick(S.delta_s, g);   p.delta_M = pick(S.delta_M, g); p.ell_max = pick(S.ell_max, g);
        p.kappa = pick(S.kappa, g);       p.r_invalid = pick(S.r_invalid, g);
        p.gamma = pick(S.gamma, g);       p.learning_rate = pick(S.lr, g);
        p.batch_size = (size_t)pick(S.batch, g);  p.replay_capacity = (size_t)pick(S.replay, g);
        p.target_sync_steps = pick(S.target_sync, g); p.hidden = pick(S.hidden, g);
        p.epsilon0 = pick(S.eps0, g);     p.epsilon_min = pick(S.eps_min, g);
        p.epsilon_horizon = pick(S.eps_horizon, g);
        p.p_ls = pick(S.p_ls, g);         p.dedupe = pick(S.dedupe, g) != 0;
        add(p);
    }
    return out;
}

// ---- 第三輪：a1–a7 下重調 DDQN 相關參數 ----
// 為什麼要重調：第二輪網格時動作只有 a1–a5，DDQN 選什麼都沒差，所以 ε、lr、γ、p_ls 等
// 其實是「在雜訊中被選出來的」。例如 eps_horizon=50 → 跑完時 ε 仍有 0.13、全程平均 ε≈0.43，
// 等於 DDQN 有四成時間在隨機選動作。a6/a7 加入後動作選擇開始有差，這些參數要重調。
// GA 與算子參數（pc、pm、tour_k、dedupe、Δ、ℓ）固定為第二輪第 1 名，不再動。
struct SpaceDDQN7 {
    vector<double> eps_horizon {50.0, 100.0, 150.0, 200.0, 300.0};
    vector<double> eps_min     {0.01, 0.02, 0.05, 0.10};
    vector<double> eps0        {0.5, 1.0};
    vector<double> p_ls        {0.25, 0.5, 0.75, 1.0};
    vector<double> lr          {1e-4, 3e-4, 1e-3, 3e-3};
    vector<double> gamma       {0.0, 0.5, 0.9, 0.99};
    vector<int>    target_sync {100, 500, 1000};
    vector<int>    replay      {5000, 20000};
    vector<int>    batch       {32, 64};
    vector<double> kappa       {0.0, 0.1, 0.5};
    vector<int>    hidden      {64, 128};
};

Params tunedBaseA7(int budget) {
    Params p;

    // Stage-1 winner, DP = -0.10
    p.pc = 0.9;
    p.pm = 0.5;
    p.tour_k = 4;

    p.delta_s = 1;
    p.delta_M = 20;
    p.ell_max = 3;

    p.kappa = 0.10;
    p.r_invalid = -0.10;

    p.gamma = 0.30;
    p.learning_rate = 5e-4;
    p.batch_size = 64;
    p.replay_capacity = 50000;

    p.target_sync_steps = 200;
    p.hidden = 32;

    p.epsilon0 = 0.5;
    p.epsilon_min = 0.20;
    p.epsilon_horizon = 25.0;

    p.p_ls = 0.10;
    p.dedupe = true;

    p.n_actions = 7;
    p.max_decode_calls = budget;

    return p;
}

vector<Params> buildGridDDQN7(int maxConfigs, int budget, bool randomOnly) {
    const SpaceDDQN7 S;
    vector<Params> out;
    set<string> keys;
    auto add = [&](const Params& p) { if (keys.insert(p.key()).second) out.push_back(p); };
    const Params base = tunedBaseA7(budget);
    if (randomOnly) {                       // 隨機選動作：DDQN 參數無作用，只調 p_ls（公平對照）
        for (double v : S.p_ls) { Params p = base; p.p_ls = v; add(p); }
        return out;
    }
    add(base);                              // 錨點：消融時用的參數
    mt19937 g(20260927u);
    int guard = 0;
    while ((int)out.size() < maxConfigs + 1 && guard++ < maxConfigs * 50) {
        Params p = base;
        p.epsilon_horizon = pick(S.eps_horizon, g); p.epsilon_min = pick(S.eps_min, g);
        p.epsilon0 = pick(S.eps0, g);               p.p_ls = pick(S.p_ls, g);
        p.learning_rate = pick(S.lr, g);            p.gamma = pick(S.gamma, g);
        p.target_sync_steps = pick(S.target_sync, g);
        p.replay_capacity = (size_t)pick(S.replay, g); p.batch_size = (size_t)pick(S.batch, g);
        p.kappa = pick(S.kappa, g);                 p.hidden = pick(S.hidden, g);
        add(p);
    }
    return out;
}

struct Row {
    string key; unsigned seed = 0;
    double F = 0, sec = 0; int k = 0, gens = 0; size_t conv = 0, dec = 0;
};

string paramCols(const Params& p) {
    ostringstream os;
    os << p.pc << ',' << p.pm << ',' << p.tour_k << ',' << p.delta_s << ',' << p.delta_M << ',' << p.ell_max << ','
       << p.kappa << ',' << p.r_invalid << ',' << p.gamma << ',' << p.learning_rate << ',' << p.batch_size << ','
       << p.replay_capacity << ',' << p.target_sync_steps << ',' << p.hidden << ',' << p.epsilon0 << ','
       << p.epsilon_min << ',' << p.epsilon_horizon << ',' << p.p_ls << ',' << (int)p.dedupe;
    return os.str();
}
static const string PARAM_HDR = "pc,pm,tour_k,delta_s,delta_M,ell_max,kappa,r_invalid,gamma,lr,batch,replay,target_sync,hidden,eps0,eps_min,eps_horizon,p_ls,dedupe";

int main(int argc, char** argv) {
    torch::set_num_threads(1);
    torch::set_num_interop_threads(1);

    const int maxConfigs = (argc >= 2) ? (std::max)(1, stoi(argv[1])) : 800;
    const int threads    = (argc >= 3) ? (std::max)(1, stoi(argv[2])) : 8;
    const string smode   = (argc >= 4) ? argv[3] : "full";
    const string space   = (argc >= 5) ? argv[4] : "all";
    const int budget     = (argc >= 6) ? stoi(argv[5]) : 40000;
    if (smode != "full" && smode != "none" && smode != "random") { cerr << "狀態參數只能是 full / none / random\n"; return 1; }
    if (space != "all" && space != "ddqn7") { cerr << "搜尋空間只能是 all 或 ddqn7\n"; return 1; }

    AblationConfig cfg;
    cfg.name = (smode == "full") ? "FULL" : (smode == "none" ? "NO_STATE" : "RANDOM");
    cfg.mask.fill(smode == "full");
    cfg.ctrl = (smode == "random") ? Control::RANDOM_OP : Control::DDQN;

    const string PREFIX = (space == "ddqn7")
        ? "gaddqn_grid3_A7_B" + to_string(budget) + "_" + cfg.name
        : (budget == 40000 ? PREFIX_BASE + "_" + cfg.name : "gaddqn_grid2_B" + to_string(budget) + "_" + cfg.name);
    const string RUNS = PREFIX + "_runs.csv", SUMMARY = PREFIX + "_summary.csv";

    vector<unsigned> seeds;
    for (unsigned s = 1001; s <= 1010; ++s) seeds.push_back(s);

    vector<Params> grid;
    if (space == "ddqn7") grid = buildGridDDQN7(maxConfigs, budget, smode == "random");
    else {
        grid = buildGrid(maxConfigs);
        for (auto& q : grid) q.max_decode_calls = budget;
    }
    map<string, Params> byKey;
    for (const auto& p : grid) byKey[p.key()] = p;

    (void)fastTables();
    (void)decodePermutation(vector<int>([] { vector<int> v(NP); iota(v.begin(), v.end(), 1); return v; }()));

    // ---- 讀既有結果（續跑）----
    map<string, map<unsigned, Row>> done;
    {
        ifstream in(RUNS);
        string line;
        if (in) getline(in, line);
        while (getline(in, line)) {
            vector<string> f; string c; stringstream ss(line);
            while (getline(ss, c, ',')) f.push_back(c);
            if (f.size() < 8) continue;
            try {
                Row r; r.key = f[0]; r.seed = (unsigned)stoul(f[1]); r.F = stod(f[2]); r.k = stoi(f[3]);
                r.conv = (size_t)stoull(f[4]); r.dec = (size_t)stoull(f[5]); r.gens = stoi(f[6]); r.sec = stod(f[7]);
                done[r.key][r.seed] = r;
            } catch (...) {}
        }
    }
    {
        ifstream t(RUNS);
        if (!t.good() || t.peek() == ifstream::traits_type::eof()) {
            ofstream o(RUNS);
            o << "key,seed,BestF,kStar,ConvCall,Decodes,Generations,TimeSec," << PARAM_HDR << ",DecodedSeq\n";
        }
    }

    struct Job { size_t cfg; unsigned seed; };
    vector<Job> jobs;
    for (size_t c = 0; c < grid.size(); ++c)
        for (unsigned s : seeds)
            if (!done[grid[c].key()].count(s)) jobs.push_back({c, s});

    auto writeSummary = [&]() {
        ofstream o(SUMMARY);
        o << "key," << PARAM_HDR << ",n,mean,std,median,best,worst,mean_kStar,frac_kStar_le40,mean_conv_call,mean_time\n";
        for (const auto& p : grid) {
            auto it = done.find(p.key());
            if (it == done.end() || it->second.empty()) continue;
            vector<double> f; double ks = 0, early = 0, cv = 0, tm = 0;
            for (const auto& kv : it->second) {
                const Row& r = kv.second;
                f.push_back(r.F); ks += r.k; early += (r.k <= 40); cv += r.conv; tm += r.sec;
            }
            const double n = (double)f.size();
            const double mean = accumulate(f.begin(), f.end(), 0.0) / n;
            double ss = 0; for (double v : f) ss += (v - mean) * (v - mean);
            sort(f.begin(), f.end());
            const double med = (f.size() % 2) ? f[f.size()/2] : 0.5 * (f[f.size()/2-1] + f[f.size()/2]);
            o << p.key() << ',' << paramCols(p) << ',' << f.size() << ',' << fixed << setprecision(6)
              << mean << ',' << (f.size() > 1 ? sqrt(ss / (n - 1)) : 0.0) << ',' << med << ',' << f.back() << ','
              << f.front() << ',' << setprecision(2) << ks / n << ',' << early / n << ','
              << setprecision(0) << cv / n << ',' << setprecision(3) << tm / n << '\n';
            o.unsetf(ios::fixed);
        }
    };

    cout << "GA+DDQN grid  mode=" << cfg.name << "  space=" << space << "  N=100 NFE=" << budget << "  seeds=1001-1010\n"
         << "configs=" << grid.size() << "  runs TODO=" << jobs.size() << "/" << grid.size() * seeds.size()
         << "  threads=" << threads << "\nout: " << RUNS << " / " << SUMMARY << "\n\n" << flush;

    atomic<size_t> next{0};
    atomic<int> nDone{0};
    mutex io;
    const auto t0 = chrono::steady_clock::now();

    auto worker = [&]() {
        for (;;) {
            const size_t j = next.fetch_add(1);
            if (j >= jobs.size()) return;
            const Params& p = grid[jobs[j].cfg];
            const unsigned seed = jobs[j].seed;
            vector<string> nolog;
            RunResult r;
            try { r = runOnce(p, seed, cfg, nolog); }
            catch (const exception& e) {
                lock_guard<mutex> lk(io);
                cerr << "[ERROR] " << p.key() << " seed " << seed << ": " << e.what() << '\n';
                continue;
            }
            Row row; row.key = p.key(); row.seed = seed; row.F = r.best_fitness; row.k = r.best_dec.kStar;
            row.conv = r.best_found_call; row.dec = r.decode_calls; row.gens = r.generations; row.sec = r.time_sec;

            ostringstream seq;
            for (int t = 0; t < (int)r.best_dec.seq.size(); ++t) {
                if (t) seq << ' ';
                seq << r.best_dec.seq[t];
                if (t + 1 == r.best_dec.kStar) seq << '|';
            }

            lock_guard<mutex> lk(io);
            {
                ofstream o(RUNS, ios::app);
                o << row.key << ',' << seed << ',' << fixed << setprecision(10) << row.F << ',' << row.k << ','
                  << row.conv << ',' << row.dec << ',' << row.gens << ',' << setprecision(3) << row.sec << ',';
                o.unsetf(ios::fixed);
                o << paramCols(p) << ',' << seq.str() << '\n';
            }
            done[row.key][seed] = row;
            const int d = ++nDone;
            if (d % 10 == 0 || d == (int)jobs.size()) writeSummary();
            const double el = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
            cout << "[" << d << "/" << jobs.size() << "] " << row.key << " s" << seed
                 << "  F=" << fixed << setprecision(4) << row.F << " k*=" << row.k
                 << "  " << setprecision(1) << row.sec << "s  ETA " << el / d * (jobs.size() - d) / 60 << " min\n" << flush;
            cout.unsetf(ios::fixed);
        }
    };

    vector<thread> pool;
    for (int t = 0; t < threads; ++t) pool.emplace_back(worker);
    for (auto& t : pool) t.join();
    writeSummary();
    cout << "\nDONE  → " << SUMMARY << "  （python analyze_ga_ddqn_grid.py）\n";
    return 0;
}
