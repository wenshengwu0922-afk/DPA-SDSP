#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <array>
#include <string>
#include <random>
#include <algorithm>
#include <numeric>
#include <limits>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <set>
#include <unordered_set>
#include <stdexcept>
#include <thread>
#include <mutex>
#include <atomic>

#include "deskfan_decoder.hpp"

using namespace std;
using namespace deskfan;
using namespace deskfansolver;

// cd D:\c++\DDQN_Test
// cmake --build build --config Release
// .\build\Release\deskfan_qlpso_grid.exe 8        
// ============================================================================
//  QL-PSO baseline (Xiao et al., 2025, CAIE 204:111133; adapted) — GRID SEARCH
//
//  演算法本體與 deskfan_qlpso.cpp 相同（改寫決策見該檔頭註解）
//
//  輸出（append 模式、每筆即時 flush，可中斷後續跑）:
//    qlpso_grid_runs.csv     每個 (config, seed) 一列
//    qlpso_grid_summary.csv  每個 config 一列（best/mean/std/median/worst...）
//  續跑: 重新執行即可，summary 裡已完成的 config(key) 會自動跳過
//  注意: 改了 grid 或 budget 請換輸出檔名（OUT_PREFIX），避免新舊結果混在一起
//
//  多執行緒: 以 config 為單位平行。前提是 decodePermutation() 沒有可寫的
//  static/global 暫存。第一次請先用 1 與 N 執行緒各跑一個小 grid，
//  比對同 key+seed 的 F 完全一致後再開整晚。
// ============================================================================


enum Neighborhood { NB_INSERT = 0, NB_FLIP = 1, NB_EXCHANGE = 2 };
static constexpr int NQ = 3;

struct Params {
    int swarm_size = 100;
    int max_generations = 1000000;
    std::size_t max_decode_calls = 40000;
    double exchange_rate = 0.30;
    double gbest_ox_rate = 0.0;
    int K = 20;
    double alpha = 0.01;
    double gamma = 0.90;
    double epsilon = 0.30;
    bool dedupe_merge = false;

    string key() const {
        ostringstream os;
        os << "N" << swarm_size << "_K" << K << "_a" << alpha << "_g" << gamma
           << "_e" << epsilon << "_x" << exchange_rate << "_ox" << gbest_ox_rate
           << "_d" << (dedupe_merge ? 1 : 0) << "_G" << max_generations << "_B" << max_decode_calls;
        return os.str();
    }
};

struct Particle {
    vector<int> chromosome;
    DecodedSolution dec;
};

// ----------------------------------------------------------------------------
// Shared Q-table
// ----------------------------------------------------------------------------
class QTable {
public:
    QTable() { for (auto& row : q_) row.fill(0.0); }

    int select(int s, double eps, mt19937& g) const {
        uniform_real_distribution<double> U(0.0, 1.0);
        uniform_int_distribution<int> A(0, NQ - 1);
        if (U(g) < eps) return A(g);
        const double best = *max_element(q_[s].begin(), q_[s].end());
        int ids[NQ]; int m = 0;
        for (int a = 0; a < NQ; ++a)
            if (fabs(q_[s][a] - best) <= 1e-12) ids[m++] = a;
        uniform_int_distribution<int> D(0, m - 1);
        return ids[D(g)];
    }

    void update(int s, int a, double r, int sp, double alpha, double gamma) {
        const double maxNext = *max_element(q_[sp].begin(), q_[sp].end());
        q_[s][a] += alpha * (r + gamma * maxNext - q_[s][a]);
    }

    const array<array<double, NQ>, NQ>& table() const { return q_; }

private:
    array<array<double, NQ>, NQ> q_{};
};

// ----------------------------------------------------------------------------
// Budget-aware evaluator
// ----------------------------------------------------------------------------
struct Evaluator {
    std::size_t calls = 0;
    std::size_t budget = 0;
    double bestF = -numeric_limits<double>::infinity();
    Particle best;
    int bestGen = 0;
    std::size_t bestCall = 0;

    bool exhausted() const { return calls >= budget; }

    Particle eval(const vector<int>& chr, int gen) {
        ++calls;
        Particle x;
        x.chromosome = chr;
        x.dec = decodePermutation(chr);
        if (x.dec.valid && x.dec.F > bestF) {
            bestF = x.dec.F;
            best = x;
            bestGen = gen;
            bestCall = calls;
        }
        return x;
    }
};

// ----------------------------------------------------------------------------
// Neighborhood moves (Fig. 8)
// ----------------------------------------------------------------------------
pair<int, int> twoDistinct(int n, mt19937& g) {
    uniform_int_distribution<int> D(0, n - 1);
    const int i = D(g);
    int j = D(g);
    while (j == i) j = D(g);
    return {i, j};
}

vector<int> moveInsert(const vector<int>& x, mt19937& g) {
    vector<int> y = x;
    const int n = static_cast<int>(y.size());
    if (n <= 1) return y;
    auto [i, j] = twoDistinct(n, g);
    if (j > i) rotate(y.begin() + i, y.begin() + j, y.begin() + j + 1);
    else       rotate(y.begin() + j, y.begin() + j + 1, y.begin() + i);
    return y;
}

vector<int> moveFlip(const vector<int>& x, mt19937& g) {
    vector<int> y = x;
    const int n = static_cast<int>(y.size());
    if (n <= 1) return y;
    auto [i, j] = twoDistinct(n, g);
    if (i > j) swap(i, j);
    reverse(y.begin() + i, y.begin() + j + 1);
    return y;
}

vector<int> moveExchange(const vector<int>& x, mt19937& g) {
    vector<int> y = x;
    const int n = static_cast<int>(y.size());
    if (n <= 1) return y;
    auto [i, j] = twoDistinct(n, g);
    swap(y[i], y[j]);
    return y;
}

vector<int> applyNeighborhood(const vector<int>& x, int nb, mt19937& g) {
    switch (nb) {
        case NB_INSERT:   return moveInsert(x, g);
        case NB_FLIP:     return moveFlip(x, g);
        case NB_EXCHANGE: return moveExchange(x, g);
        default:          return x;
    }
}

vector<int> orderCrossoverOne(const vector<int>& A, const vector<int>& B, mt19937& g) {
    const int n = static_cast<int>(A.size());
    uniform_int_distribution<int> D(0, n - 1);
    int c1 = D(g), c2 = D(g);
    if (c1 > c2) swap(c1, c2);
    if (c1 == c2) { if (c2 < n - 1) ++c2; else --c1; }

    vector<int> child(n, -1);
    vector<bool> used(NP + 1, false);
    for (int i = c1; i <= c2; ++i) { child[i] = A[i]; used[A[i]] = true; }

    int fill = (c2 + 1) % n;
    for (int k = 1; k <= n; ++k) {
        const int gene = B[(c2 + k) % n];
        if (used[gene]) continue;
        while (child[fill] != -1) fill = (fill + 1) % n;
        child[fill] = gene;
        used[gene] = true;
    }
    return child;
}

// ----------------------------------------------------------------------------
// One independent run
// ----------------------------------------------------------------------------
struct RunResult {
    double best_fitness = -numeric_limits<double>::infinity();
    vector<int> best_chromosome;
    DecodedSolution best_dec;
    double time_sec = 0.0;
    unsigned seed = 0;
    std::size_t decode_calls = 0;
    int generations = 0;
    int best_found_generation = 0;
    std::size_t best_found_call = 0;
    array<array<double, NQ>, NQ> q{};
    array<std::size_t, NQ> nb_used{};
    array<std::size_t, NQ> nb_improved{};
};

RunResult runOnce(const Params& p, unsigned seed) {
    const auto tic = chrono::high_resolution_clock::now();
    mt19937 g(seed);
    uniform_real_distribution<double> U(0.0, 1.0);
    uniform_int_distribution<int> S0(0, NQ - 1);

    Evaluator ev;
    ev.budget = p.max_decode_calls;
    QTable Q;
    RunResult r;

    vector<int> base(NP);
    iota(base.begin(), base.end(), 1);
    vector<Particle> swarm;
    swarm.reserve(p.swarm_size);
    for (int n = 0; n < p.swarm_size; ++n) {
        vector<int> chr = base;
        shuffle(chr.begin(), chr.end(), g);
        Particle x = ev.eval(chr, 0);
        if (!x.dec.valid)
            throw runtime_error("Initial swarm contains undecodable chromosome; check decoder data.");
        swarm.push_back(std::move(x));
    }

    int gen = 0;
    while (gen < p.max_generations && !ev.exhausted()) {
        ++gen;

        // 1) PCE
        vector<Particle> M;
        M.reserve(swarm.size());
        for (const auto& x : swarm) {
            if (ev.exhausted()) { M.push_back(x); continue; }
            vector<int> y = x.chromosome;
            bool changed = false;
            if (p.gbest_ox_rate > 0.0 && U(g) < p.gbest_ox_rate) {
                y = orderCrossoverOne(y, ev.best.chromosome, g);
                changed = true;
            }
            if (U(g) < p.exchange_rate) {
                y = moveExchange(y, g);
                changed = true;
            }
            if (changed) {
                Particle c = ev.eval(y, gen);
                M.push_back(c.dec.valid ? std::move(c) : x);
            } else {
                M.push_back(x);
            }
        }

        // 2) QL-VNS
        vector<Particle> W;
        W.reserve(M.size());
        for (const auto& m : M) {
            Particle cur = m;
            int s = S0(g);
            for (int step = 0; step < p.K && !ev.exhausted(); ++step) {
                const int a = Q.select(s, p.epsilon, g);
                ++r.nb_used[a];
                Particle cand = ev.eval(applyNeighborhood(cur.chromosome, a, g), gen);
                double reward = -1.0;
                if (cand.dec.valid && cand.dec.F > cur.dec.F) {
                    reward = 1.0;
                    ++r.nb_improved[a];
                    cur = std::move(cand);
                }
                Q.update(s, a, reward, a, p.alpha, p.gamma);
                s = a;
            }
            W.push_back(std::move(cur));
        }

        // 3) Merge M ∪ W, keep top N
        vector<Particle> pool;
        pool.reserve(M.size() + W.size());
        for (auto& x : M) pool.push_back(std::move(x));
        for (auto& x : W) pool.push_back(std::move(x));
        stable_sort(pool.begin(), pool.end(),
            [](const Particle& a, const Particle& b) { return a.dec.F > b.dec.F; });

        vector<Particle> next;
        next.reserve(p.swarm_size);
        if (p.dedupe_merge) {
            set<vector<int>> seen;
            vector<Particle> dup;
            for (auto& x : pool) {
                if (static_cast<int>(next.size()) >= p.swarm_size) break;
                if (seen.insert(x.chromosome).second) next.push_back(std::move(x));
                else dup.push_back(std::move(x));
            }
            for (auto& x : dup) {
                if (static_cast<int>(next.size()) >= p.swarm_size) break;
                next.push_back(std::move(x));
            }
        } else {
            for (int i = 0; i < p.swarm_size; ++i) next.push_back(std::move(pool[i]));
        }
        swarm = std::move(next);
    }

    const auto toc = chrono::high_resolution_clock::now();
    r.time_sec = chrono::duration_cast<chrono::microseconds>(toc - tic).count() / 1e6;
    r.best_fitness = ev.bestF;
    r.best_chromosome = ev.best.chromosome;
    r.best_dec = ev.best.dec;
    r.seed = seed;
    r.decode_calls = ev.calls;
    r.generations = gen;
    r.best_found_generation = ev.bestGen;
    r.best_found_call = ev.bestCall;
    r.q = Q.table();
    return r;
}

// ----------------------------------------------------------------------------
// CSV helpers
// ----------------------------------------------------------------------------
static string paramCols(const Params& p) {
    ostringstream os;
    os << p.key() << ',' << p.swarm_size << ',' << p.K << ',' << p.alpha << ','
       << p.gamma << ',' << p.epsilon << ',' << p.exchange_rate << ','
       << p.gbest_ox_rate << ',' << (p.dedupe_merge ? 1 : 0) << ',' << p.max_generations << ',' << p.max_decode_calls;
    return os.str();
}
static const char* PARAM_HEADER = "key,N,K,alpha,gamma,epsilon,exchange_rate,gbest_ox_rate,dedupe,max_gen,budget";

static bool fileEmptyOrMissing(const string& path) {
    ifstream f(path);
    return !f.good() || f.peek() == ifstream::traits_type::eof();
}

static unordered_set<string> loadDoneKeys(const string& summaryPath) {
    unordered_set<string> done;
    ifstream f(summaryPath);
    string line;
    bool header = true;
    while (getline(f, line)) {
        if (header) { header = false; continue; }
        const auto comma = line.find(',');
        if (comma != string::npos) done.insert(line.substr(0, comma));
    }
    return done;
}

// ----------------------------------------------------------------------------
// main: define grid here
// ----------------------------------------------------------------------------
int main(int argc, char** argv) {
    int nThreads = (argc >= 2) ? max(1, atoi(argv[1])) : 1;

    // ===== 固定 =====
    const int FIXED_N = 100;            // 族群大小固定（與 GA+DDQN 相同）

    // 終止條件（二選一）:
    //   USE_NFE_BUDGET = true  → 以 decode 次數預算終止（公平比較，建議主實驗用）
    //   USE_NFE_BUDGET = false → 固定 MAX_GEN 代（每代成本 = N*(1+K)，K 越大評估次數越多）
    const bool        USE_NFE_BUDGET = true;
    const std::size_t BUDGET  = 40000;  // 所有演算法統一 NFE = 40000
    const int         MAX_GEN = 200;

    const string OUT_PREFIX = USE_NFE_BUDGET
        ? "qlpso_grid_N100_B" + to_string(BUDGET)
        : "qlpso_grid_N100_G" + to_string(MAX_GEN);

    // ===== 寬範圍 levels =====
    const vector<int>    GRID_N      = {FIXED_N};
    const vector<int>    GRID_K      = {3, 5, 10, 15, 20, 25, 30, 40, 60};
    const vector<double> GRID_ALPHA  = {0.001, 0.005, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5};
    const vector<double> GRID_GAMMA  = {0.0, 0.5, 0.8, 0.9, 0.95, 0.99};
    const vector<double> GRID_EPS    = {0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0};
    const vector<double> GRID_EXCH   = {0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0};
    const vector<double> GRID_OX     = {0.0, 0.1, 0.3, 0.5, 0.8};   // 0 = 忠於原文
    const vector<bool>   GRID_DEDUPE = {false, true};               // false = 忠於原文

    // 全因子組合 = 1*9*8*6*8*8*5*2 ≈ 27.6 萬組，不可能全跑
    // → 全因子數 <= MAX_CONFIGS 時全跑；否則以固定 seed 隨機抽 MAX_CONFIGS 組（random search）
    //   抽樣 seed 固定 → 每次執行得到同一份清單，可安全續跑
    const size_t   MAX_CONFIGS   = 2500;       // ← 依 ETA 調整；總 run 數 = MAX_CONFIGS × seeds
    const unsigned SAMPLE_SEED   = 20260924u;

    // 調參用 seeds：刻意與最終比較的 seeds 不同，避免在測試集上調參
    const vector<unsigned> TUNE_SEEDS = {
        1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 1010
    };

    // ---- 1) 錨點：一定要跑的設定 ----
    vector<Params> configs;
    unordered_set<string> keys;
    auto addCfg = [&](Params p) {
        p.swarm_size = FIXED_N;
        if (USE_NFE_BUDGET) {
            p.max_generations  = 1000000;
            p.max_decode_calls = BUDGET;
        } else {
            p.max_generations  = MAX_GEN;
            p.max_decode_calls = numeric_limits<std::size_t>::max();
        }
        if (keys.insert(p.key()).second) configs.push_back(p);
    };
    {
        Params paper;  // 原文參數 (Table 5/7)
        paper.swarm_size = 100; paper.K = 20; paper.alpha = 0.01; paper.gamma = 0.9;
        paper.epsilon = 0.3; paper.exchange_rate = 0.3; paper.gbest_ox_rate = 0.0;
        paper.dedupe_merge = false;
        addCfg(paper);
        // 原文 sensitivity：K ∈ {10,15,20,25}，α ∈ {0.001,0.01,0.1}，其餘固定
        for (int K : {10, 15, 20, 25}) { Params q = paper; q.K = K; addCfg(q); }
        for (double a : {0.001, 0.01, 0.1}) { Params q = paper; q.alpha = a; addCfg(q); }
        // 單因子掃描（one-at-a-time，以原文參數為中心）→ 方便畫敏感度曲線
        for (int v : GRID_N)      { Params q = paper; q.swarm_size = v;    addCfg(q); }
        for (int v : GRID_K)      { Params q = paper; q.K = v;             addCfg(q); }
        for (double v : GRID_ALPHA){ Params q = paper; q.alpha = v;        addCfg(q); }
        for (double v : GRID_GAMMA){ Params q = paper; q.gamma = v;        addCfg(q); }
        for (double v : GRID_EPS)  { Params q = paper; q.epsilon = v;      addCfg(q); }
        for (double v : GRID_EXCH) { Params q = paper; q.exchange_rate = v;addCfg(q); }
        for (double v : GRID_OX)   { Params q = paper; q.gbest_ox_rate = v;addCfg(q); }
        for (bool v : GRID_DEDUPE) { Params q = paper; q.dedupe_merge = v; addCfg(q); }
    }
    const size_t nAnchors = configs.size();

    // ---- 2) 全因子 or 隨機抽樣 ----
    const size_t sizes[] = {GRID_N.size(), GRID_K.size(), GRID_ALPHA.size(), GRID_GAMMA.size(),
                            GRID_EPS.size(), GRID_EXCH.size(), GRID_OX.size(), GRID_DEDUPE.size()};
    size_t total = 1;
    for (size_t s : sizes) total *= s;

    auto fromIndex = [&](size_t idx) {
        Params p;
        size_t r = idx;
        auto take = [&](size_t n) { size_t v = r % n; r /= n; return v; };
        p.swarm_size    = GRID_N[take(GRID_N.size())];
        p.K             = GRID_K[take(GRID_K.size())];
        p.alpha         = GRID_ALPHA[take(GRID_ALPHA.size())];
        p.gamma         = GRID_GAMMA[take(GRID_GAMMA.size())];
        p.epsilon       = GRID_EPS[take(GRID_EPS.size())];
        p.exchange_rate = GRID_EXCH[take(GRID_EXCH.size())];
        p.gbest_ox_rate = GRID_OX[take(GRID_OX.size())];
        p.dedupe_merge  = GRID_DEDUPE[take(GRID_DEDUPE.size())];
        return p;
    };

    if (total + nAnchors <= MAX_CONFIGS) {
        for (size_t i = 0; i < total; ++i) addCfg(fromIndex(i));
    } else {
        mt19937_64 sg(SAMPLE_SEED);
        uniform_int_distribution<size_t> D(0, total - 1);
        unordered_set<size_t> picked;
        while (configs.size() < MAX_CONFIGS) {
            const size_t idx = D(sg);
            if (!picked.insert(idx).second) continue;
            addCfg(fromIndex(idx));
        }
    }
    cout << "full factorial = " << total << ", anchors = " << nAnchors
         << ", selected configs = " << configs.size()
         << ((total + nAnchors <= MAX_CONFIGS) ? " (full factorial)\n" : " (random search)\n");

    const string runsPath = OUT_PREFIX + "_runs.csv";
    const string sumPath  = OUT_PREFIX + "_summary.csv";

    const auto done = loadDoneKeys(sumPath);
    vector<Params> todo;
    for (const auto& p : configs) if (!done.count(p.key())) todo.push_back(p);

    const bool newRuns = fileEmptyOrMissing(runsPath);
    const bool newSum  = fileEmptyOrMissing(sumPath);
    ofstream runsOut(runsPath, ios::app);
    ofstream sumOut(sumPath, ios::app);
    if (!runsOut || !sumOut) { cerr << "Cannot open output CSV.\n"; return 1; }
    runsOut << setprecision(10);
    sumOut << setprecision(10);

    if (newRuns) {
        runsOut << PARAM_HEADER
                << ",seed,best_F,kStar,generations,conv_gen,conv_call,decode_calls,time_sec";
        const char* nb[NQ] = {"ins", "flip", "exch"};
        for (int a = 0; a < NQ; ++a) runsOut << ",used_" << nb[a] << ",impr_" << nb[a];
        for (int s = 0; s < NQ; ++s) for (int a = 0; a < NQ; ++a)
            runsOut << ",Q_" << nb[s] << "_" << nb[a];
        runsOut << ",chromosome\n";
        runsOut.flush();
    }
    if (newSum) {
        sumOut << PARAM_HEADER
               << ",n_seeds,best,mean,std,median,worst,mean_kStar,mean_conv_call,mean_time_sec\n";
        sumOut.flush();
    }

    cout << "QL-PSO grid search  [N=" << FIXED_N << ", "
         << (USE_NFE_BUDGET ? "NFE budget=" + to_string(BUDGET) : "fixed gens=" + to_string(MAX_GEN)) << "]\n"
         << "  total configs = " << configs.size()
         << ", already done = " << (configs.size() - todo.size())
         << ", to run = " << todo.size()
         << ", seeds/config = " << TUNE_SEEDS.size()
         << ", threads = " << nThreads << "\n"

         << "  output: " << runsPath << ", " << sumPath << "\n\n";

    if (todo.empty()) { cout << "Nothing to do.\n"; return 0; }

    mutex ioMu;
    atomic<size_t> nextIdx{0};
    atomic<size_t> finished{0};
    const auto t0 = chrono::steady_clock::now();

    auto worker = [&]() {
        while (true) {
            const size_t idx = nextIdx.fetch_add(1);
            if (idx >= todo.size()) break;
            const Params& p = todo[idx];

            vector<RunResult> rs;
            rs.reserve(TUNE_SEEDS.size());
            for (unsigned seed : TUNE_SEEDS) {
                RunResult r = runOnce(p, seed);

                ostringstream line;
                line << setprecision(10) << paramCols(p) << ',' << seed << ',' << r.best_fitness
                     << ',' << r.best_dec.kStar << ',' << r.generations << ','
                     << r.best_found_generation << ',' << r.best_found_call << ','
                     << r.decode_calls << ',' << r.time_sec;
                for (int a = 0; a < NQ; ++a) line << ',' << r.nb_used[a] << ',' << r.nb_improved[a];
                for (int s = 0; s < NQ; ++s) for (int a = 0; a < NQ; ++a) line << ',' << r.q[s][a];
                line << ',';
                for (size_t k = 0; k < r.best_chromosome.size(); ++k)
                    line << (k ? " " : "") << r.best_chromosome[k];
                line << '\n';
                {
                    lock_guard<mutex> lk(ioMu);
                    runsOut << line.str();
                    runsOut.flush();
                }
                rs.push_back(std::move(r));
            }

            vector<double> f;
            for (const auto& r : rs) f.push_back(r.best_fitness);
            const double n = static_cast<double>(f.size());
            const double mean = accumulate(f.begin(), f.end(), 0.0) / n;
            double ss = 0.0;
            for (double v : f) ss += (v - mean) * (v - mean);
            const double sd = (f.size() > 1) ? sqrt(ss / (n - 1)) : 0.0;
            vector<double> sorted = f;
            sort(sorted.begin(), sorted.end());
            const size_t m = sorted.size();
            const double median = (m % 2) ? sorted[m / 2] : 0.5 * (sorted[m / 2 - 1] + sorted[m / 2]);
            double kS = 0, cc = 0, tt = 0;
            for (const auto& r : rs) { kS += r.best_dec.kStar; cc += r.best_found_call; tt += r.time_sec; }

            {
                lock_guard<mutex> lk(ioMu);
                sumOut << paramCols(p) << ',' << m << ',' << sorted.back() << ',' << mean << ','
                       << sd << ',' << median << ',' << sorted.front() << ',' << kS / n << ','
                       << cc / n << ',' << tt / n << '\n';
                sumOut.flush();

                const size_t k = ++finished;
                const double el = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
                const double eta = el / k * (todo.size() - k);
                cout << "[" << k << "/" << todo.size() << "] " << p.key()
                     << "  mean=" << fixed << setprecision(6) << mean
                     << " best=" << sorted.back()
                     << "  elapsed=" << setprecision(1) << el / 60 << "m"
                     << " ETA=" << eta / 60 << "m\n" << defaultfloat;
            }
        }
    };

    vector<thread> pool;
    for (int t = 0; t < nThreads; ++t) pool.emplace_back(worker);
    for (auto& th : pool) th.join();

    cout << "\nDone. Analyze with: python analyze_qlpso_grid.py " << sumPath << " " << runsPath << "\n";
    return 0;
}