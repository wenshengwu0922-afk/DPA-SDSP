#include <iostream>
#include <vector>
#include <array>
#include <random>
#include <algorithm>
#include <numeric>
#include <limits>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <set>
#include <stdexcept>

#include <fstream>
#include <string>
#include <filesystem>
#include "deskfan_decoder.hpp"

using namespace std;
using namespace deskfan;
using namespace deskfansolver;

// cd D:\c++\DDQN_Test
// cmake --build build --config Release
// .\build\Release\deskfan_qlpso_tuned.exe 10000     (參數 1 = NFE 預算，預設 40000；輸出 formal_B<預算>_QL_PSO.csv)
// ============================================================================
//  Desk Fan EOL Disassembly: QL-PSO baseline (QL-VNS + PSO/PCE)
//  Reference: Xiao et al. (2025), Computers & Industrial Engineering 204, 111133
//
//  問題/decoder/fitness: 完全沿用 deskfan_decoder.hpp（與 GA+DDQN 相同）
//  原文流程 (Fig.4, Fig.5):
//    每代:
//      M  = PCE(P)                   V1 exchange (rate 0.3)
//      W  = QL-VNS(M)                每個粒子做 K 步，Q-learning 選鄰域
//      P  = top-N( M ∪ W )           (μ+λ) 截斷選擇
//
//  改寫到本問題的決策（論文 baseline 章節需註明 "adapted"）:
//    (1) 目標為 max F（原文 min），所有比較反向
//    (2) 原文 V2(人/機器人) 在本問題不存在 → 刪除 V2 的 crossover/mutation
//        原文 V1 只有 exchange；可選 gbest_ox_rate>0 加入「與 gbest 做 OX」
//        （PSO 社會學習的離散化，非原文，預設 0 = 忠於原文）
//    (3) 可行性由 decoder 保證（原文為懲罰 C1=10），C2 品質懲罰原文無資料 → 不使用
//    (4) Q-table 3x3 全族群共用、跨代保留（原文未說明）
//        state = 目前鄰域 {insert, flip, exchange}，action = 下一個鄰域
//        reward = +1 (F' > F) / -1 (否則或無效解)，逐步 TD 更新（依內文 4.2）
//    (5) 每個粒子的 VNS 起始 state 隨機；拿掉標準 VND 的 j=1 重置，
//        鄰域切換完全交給 Q-learning（否則與 QL 選鄰域互相衝突）
//    (6) 終止條件：decode 次數預算（與 GA+DDQN 對齊），另設 max_generations 上限
// ============================================================================

enum Neighborhood { NB_INSERT = 0, NB_FLIP = 1, NB_EXCHANGE = 2 };
static constexpr int NQ = 3;
static const char* NB_NAME[NQ] = {"insert", "flip", "exchange"};

struct Params {
    // --- PSO / PCE (Table 5, 7) ---
    int swarm_size = 100;
    int max_generations = 1000000;       // 實際由 decode 預算終止
    std::size_t max_decode_calls = 40000; // 與 GA+DDQN 相同 NFE 預算
    double exchange_rate = 0.30;
    double gbest_ox_rate = 0.0;           // 0 = 忠於原文；>0 = 加入與 gbest 的 OX

    // --- QL-VNS (Table 5, 7) ---
    int K = 20;
    double alpha = 0.01;
    double gamma = 0.90;
    double epsilon = 0.30;

    // --- 選擇 ---
    bool dedupe_merge = false;            // 原文無去重；true 可避免 M∪W 重複個體擠滿族群

    // --- 到達時間門檻（只記錄，不影響搜尋）---
    double target_f1 = 373.0;  // 到達時間門檻（只記錄，不影響搜尋；不進 key）
    double target_f2 = 373.7;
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
        vector<int> ids;
        for (int a = 0; a < NQ; ++a)
            if (fabs(q_[s][a] - best) <= 1e-12) ids.push_back(a);
        uniform_int_distribution<int> D(0, static_cast<int>(ids.size()) - 1);
        return ids[D(g)];
    }

    // 式(10): Q(s,a) += α [ r + γ max_a' Q(s',a') − Q(s,a) ]
    void update(int s, int a, double r, int sp, double alpha, double gamma) {
        const double maxNext = *max_element(q_[sp].begin(), q_[sp].end());
        q_[s][a] += alpha * (r + gamma * maxNext - q_[s][a]);
    }

    const array<array<double, NQ>, NQ>& table() const { return q_; }

private:
    array<array<double, NQ>, NQ> q_{};
};

// ----------------------------------------------------------------------------
// Budget-aware evaluator (tracks gbest and decode calls)
// ----------------------------------------------------------------------------
struct Evaluator {
    std::size_t calls = 0;
    std::size_t budget = 0;
    double bestF = -numeric_limits<double>::infinity();
    Particle best;
    int bestGen = 0;
    std::size_t bestCall = 0;
    double t1 = numeric_limits<double>::infinity(), t2 = numeric_limits<double>::infinity();
    std::size_t t1Call = 0, t2Call = 0;
    vector<double> best_by_nfe;          // 每次 decoder 後 cumulative best-so-far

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
            if (!t1Call && bestF >= t1) t1Call = calls;
            if (!t2Call && bestF >= t2) t2Call = calls;
        }
        // One point per actual decoder call. bestF can only stay equal or increase.
        best_by_nfe.push_back(bestF);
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

// insert: 將位置 j 的元素插到位置 i 的元素之前
vector<int> moveInsert(const vector<int>& x, mt19937& g) {
    vector<int> y = x;
    const int n = static_cast<int>(y.size());
    if (n <= 1) return y;
    auto [i, j] = twoDistinct(n, g);
    if (j > i) rotate(y.begin() + i, y.begin() + j, y.begin() + j + 1);
    else       rotate(y.begin() + j, y.begin() + j + 1, y.begin() + i);
    return y;
}

// flip: 反轉區段 [i..j]
vector<int> moveFlip(const vector<int>& x, mt19937& g) {
    vector<int> y = x;
    const int n = static_cast<int>(y.size());
    if (n <= 1) return y;
    auto [i, j] = twoDistinct(n, g);
    if (i > j) swap(i, j);
    reverse(y.begin() + i, y.begin() + j + 1);
    return y;
}

// exchange: 交換位置 i, j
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

// ----------------------------------------------------------------------------
// Optional: OX with gbest (discrete social-learning term; NOT in original paper)
// ----------------------------------------------------------------------------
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
    vector<double> best_history;          // 每代結束時的 gbest
    vector<double> best_by_nfe;           // 每次 decoder 後 cumulative best-so-far
    double time_sec = 0.0;
    unsigned seed = 0;
    std::size_t decode_calls = 0;
    int generations = 0;
    int best_found_generation = 0;
    std::size_t best_found_call = 0;
    std::size_t nfe_to_t1 = 0;            // gbest 第一次 ≥ target_f1 的 NFE（0 = 沒達到）
    std::size_t nfe_to_t2 = 0;
    array<array<double, NQ>, NQ> q{};
    array<std::size_t, NQ> nb_used{};     // 各鄰域被選次數
    array<std::size_t, NQ> nb_improved{}; // 各鄰域成功改善次數
};

RunResult runOnce(const Params& p, unsigned seed) {
    const auto tic = chrono::high_resolution_clock::now();
    mt19937 g(seed);
    uniform_real_distribution<double> U(0.0, 1.0);
    uniform_int_distribution<int> S0(0, NQ - 1);

    Evaluator ev;
    ev.budget = p.max_decode_calls;
    ev.best_by_nfe.reserve(p.max_decode_calls);
    ev.t1 = p.target_f1;
    ev.t2 = p.target_f2;
    QTable Q;
    RunResult r;

    // ---- 初始化：隨機排列 → decoder ----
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

    vector<double> history;
    history.push_back(ev.bestF);

    int gen = 0;
    while (gen < p.max_generations && !ev.exhausted()) {
        ++gen;

        // ------------------------------------------------------------
        // 1) PCE (global): M
        // ------------------------------------------------------------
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
                M.push_back(x);   // 未變動不重新 decode
            }
        }

        // ------------------------------------------------------------
        // 2) QL-VNS (local): W
        // ------------------------------------------------------------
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

        // ------------------------------------------------------------
        // 3) Merge M ∪ W, keep top N
        // ------------------------------------------------------------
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

        history.push_back(ev.bestF);
    }

    const auto toc = chrono::high_resolution_clock::now();
    r.time_sec = chrono::duration_cast<chrono::milliseconds>(toc - tic).count() / 1000.0;
    r.best_fitness = ev.bestF;
    r.best_chromosome = ev.best.chromosome;
    r.best_dec = ev.best.dec;
    r.best_history = std::move(history);
    r.best_by_nfe = std::move(ev.best_by_nfe);
    r.seed = seed;
    r.decode_calls = ev.calls;
    r.generations = gen;
    r.best_found_generation = ev.bestGen;
    r.best_found_call = ev.bestCall;
    r.nfe_to_t1 = ev.t1Call;
    r.nfe_to_t2 = ev.t2Call;
    r.q = Q.table();
    return r;
}

// ----------------------------------------------------------------------------
// Multi-seed evaluation (same output layout as GA+DDQN)
// ----------------------------------------------------------------------------
struct SummaryResult {
    double best = -numeric_limits<double>::infinity();
    double mean = 0.0;
    double stddev = 0.0;
    double mean_time = 0.0;
    double mean_calls = 0.0;
    unsigned best_seed = 0;
    RunResult best_run;
};

static std::ofstream* gCsv = nullptr;   // 正式實驗逐 seed 輸出（formal_B<預算>_QL_PSO.csv）
static std::ofstream* gTrace = nullptr; // 每個 decoder 的 cumulative best-so-far

SummaryResult evaluate(const Params& p, const vector<unsigned>& seeds) {
    vector<double> fit, times, calls;
    SummaryResult out;

    cout << "\n" << left
         << setw(10) << "Seed"
         << setw(16) << "Best F"
         << setw(8)  << "k*"
         << setw(10) << "Gens"
         << setw(10) << "ConvGen"
         << setw(12) << "ConvCall"
         << setw(10) << "Decodes"
         << setw(10) << "Time(s)" << "\n";
    cout << string(86, '-') << "\n";

    for (unsigned seed : seeds) {
        RunResult r = runOnce(p, seed);
        if (gTrace) {
            for (size_t i = 0; i < r.best_by_nfe.size(); ++i) {
                *gTrace << "QL_PSO," << seed << ',' << (i + 1) << ','
                        << fixed << setprecision(10) << r.best_by_nfe[i] << '\n';
            }
        }

        fit.push_back(r.best_fitness);
        times.push_back(r.time_sec);
        calls.push_back(static_cast<double>(r.decode_calls));

        cout << left
             << setw(10) << seed
             << setw(16) << fixed << setprecision(6) << r.best_fitness
             << setw(8)  << r.best_dec.kStar
             << setw(10) << r.generations
             << setw(10) << r.best_found_generation
             << setw(12) << r.best_found_call
             << setw(10) << r.decode_calls
             << setw(10) << fixed << setprecision(3) << r.time_sec << "\n";
        if (gCsv) {
            *gCsv << "QL_PSO," << seed << ',' << fixed << setprecision(10) << r.best_fitness << ','
                  << r.best_dec.kStar << ',' << r.best_found_call << ',' << r.nfe_to_t1 << ','
                  << r.nfe_to_t2 << ',' << r.decode_calls << ',' << setprecision(3) << r.time_sec << '\n';
            gCsv->flush();
        }

        if (r.best_fitness > out.best) {
            out.best = r.best_fitness;
            out.best_seed = seed;
            out.best_run = r;
        }
    }

    const double n = static_cast<double>(fit.size());
    out.mean = accumulate(fit.begin(), fit.end(), 0.0) / n;
    double ss = 0.0;
    for (double f : fit) ss += (f - out.mean) * (f - out.mean);
    out.stddev = (fit.size() > 1) ? sqrt(ss / (n - 1)) : 0.0;
    out.mean_time = accumulate(times.begin(), times.end(), 0.0) / n;
    out.mean_calls = accumulate(calls.begin(), calls.end(), 0.0) / n;

    cout << string(86, '-') << "\n";
    cout << left << setw(10) << "Mean" << setw(16) << fixed << setprecision(6) << out.mean
         << "mean decodes = " << setprecision(0) << out.mean_calls
         << ", mean time = " << setprecision(3) << out.mean_time << " s\n";
    cout << left << setw(10) << "STD" << setw(16) << fixed << setprecision(6) << out.stddev << "\n";
    return out;
}

int main(int argc, char** argv) {
    Params p;
    p.swarm_size = 100;           // 所有演算法統一 N=100
    p.max_decode_calls = (argc >= 2) ? static_cast<std::size_t>(std::stoul(argv[1])) : 40000;   // 參數 1 = NFE 預算（預設 40000）
    // ---- 最新調參結果（tuning.zip / 2026-09-30；N100_B40000, 2500 configs × 10 seeds，第 1 名）----
    //  K=30 α=0.001 γ=0.8 ε=0.2 exch=0.1 gbestOX=0.8 dedupe=off
    //  tuning mean=367.650102, std=5.134093, best=373.747252（seeds 1001–1010, DP=-0.10）
    //  註：gbestOX 非原文機制 → 論文中應標示為 tuned/adapted variant
    p.exchange_rate = 0.10;
    p.gbest_ox_rate = 0.80;
    p.K = 30;
    p.alpha = 0.001;
    p.gamma = 0.80;
    p.epsilon = 0.20;
    p.dedupe_merge = false;

    // 30 個正式 seeds（前 10 個與 GA+DDQN 原本相同）；GA+DDQN 請用同一組做 paired Wilcoxon
    vector<unsigned> seeds = {
        12345, 23456, 34567, 45678, 56789,
        67890, 78901, 89012, 90123, 13579,
        24680, 35791, 46802, 57913, 68024,
        79135, 80246, 91357, 10468, 21579,
        32680, 43791, 54802, 65913, 76024,
        87135, 98246, 19357, 20468, 31579
    };

    cout << "QL-PSO baseline (Xiao et al., 2025; adapted, tuned)\n"
         << "N=" << p.swarm_size << " K=" << p.K << " alpha=" << p.alpha
         << " gamma=" << p.gamma << " eps=" << p.epsilon
         << " exch=" << p.exchange_rate << " gbestOX=" << p.gbest_ox_rate
         << " budget=" << p.max_decode_calls
         << " dedupe=" << (p.dedupe_merge ? "on" : "off") << "\n";

    const std::string csvPath = "formal_B" + std::to_string(p.max_decode_calls) + "_QL_PSO.csv";
    std::ofstream csv(csvPath);
    csv << "Config,Seed,BestF,kStar,ConvCall,NFE_T1,NFE_T2,Decodes,TimeSec" << '\n';

    // Convergence trace: one row for EVERY actual decoder evaluation.
    std::filesystem::create_directories("convergence_curve");
    const std::string tracePath = "convergence_curve/formal_B" + std::to_string(p.max_decode_calls)
                                + "_QL_PSO_convergence.csv";
    std::ofstream trace(tracePath);
    trace << "Algorithm,Seed,NFE,BestF" << '\n';

    gCsv = &csv;
    gTrace = &trace;
    const SummaryResult s = evaluate(p, seeds);
    gCsv = nullptr;
    gTrace = nullptr;
    cout << "\nSaved: " << csvPath << "\n";
    cout << "Convergence: " << tracePath << "\n";
    const RunResult& b = s.best_run;

    cout << "\n=== Best Solution ===\n";
    cout << "best      = " << fixed << setprecision(6) << s.best << "\n";
    cout << "mean      = " << s.mean << "\n";
    cout << "std       = " << s.stddev << "\n";
    cout << "best seed = " << s.best_seed << "\n";
    cout << "k*        = " << b.best_dec.kStar << "\n";

    cout << "chromosome X: ";
    for (int v : b.best_chromosome) cout << v << ' ';
    cout << "\n";

    cout << "decoded S_X:  ";
    for (int t = 0; t < static_cast<int>(b.best_dec.seq.size()); ++t) {
        cout << b.best_dec.seq[t];
        if (t + 1 == b.best_dec.kStar) cout << '|';
        cout << ' ';
    }
    cout << "\n";

    // 診斷：Q-table 與鄰域使用/成功率（用來檢查 QL 是否真的有學到東西）
    cout << "\n=== Q-table (best seed, rows = state, cols = next neighborhood) ===\n";
    cout << setw(10) << "";
    for (int a = 0; a < NQ; ++a) cout << setw(12) << NB_NAME[a];
    cout << "\n";
    for (int st = 0; st < NQ; ++st) {
        cout << setw(10) << NB_NAME[st];
        for (int a = 0; a < NQ; ++a) cout << setw(12) << fixed << setprecision(4) << b.q[st][a];
        cout << "\n";
    }
    cout << "\nNeighborhood usage (best seed):\n";
    for (int a = 0; a < NQ; ++a) {
        const double rate = b.nb_used[a] ? 100.0 * b.nb_improved[a] / b.nb_used[a] : 0.0;
        cout << "  " << setw(10) << NB_NAME[a]
             << " used=" << setw(8) << b.nb_used[a]
             << " improved=" << setw(6) << b.nb_improved[a]
             << " (" << fixed << setprecision(2) << rate << "%)\n";
    }
    return 0;
}
