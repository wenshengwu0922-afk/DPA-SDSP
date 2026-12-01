#ifndef DPA_QLPSO_HPP
#define DPA_QLPSO_HPP
// ============================================================================
//  src/baselines/qlpso.hpp — QL-PSO
//  論文 4 節基準方法 [15]（Xiao et al., Comput. Ind. Eng. 2025）；參數見論文表 8
//  論文表 8 之參數：可變鄰域搜尋最大步數 K = 5、學習率 0.005、折扣因子 0、探索率 0.2、
//                  交換率 0.1、與 gbest 之 OX 比例 0.1（非原文機制，表 8 註）；N = 100
//  所有基準方法與 GA+DDQN 共用同一 EPCP 解碼與終止點掃描（src/model/epcp.hpp，演算法 1），
//  每次解碼計為一次評估；評估次數達 E_max 即停止（論文第 3 節、4.3 節）。
//  以下為原實作之改編說明：
//  Reference: Xiao et al. (2025), Computers & Industrial Engineering 204, 111133
//
//  問題/decoder/fitness：沿用 src/model/epcp.hpp（與 GA+DDQN 相同）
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

#include "../model/epcp.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>

namespace dpa::qlpso {
using namespace std;
using namespace dpa;

enum Neighborhood { NB_INSERT = 0, NB_FLIP = 1, NB_EXCHANGE = 2 };
static constexpr int NQ = 3;
static const char* NB_NAME[NQ] = {"insert", "flip", "exchange"};

struct Params {
    // 預設值 = 論文表 8（案例 3、E_max = 10,000 調參所得，apps/run_tuning.cpp）
    int swarm_size = 100;                 // 族群規模 N
    int max_generations = 1000000;        // 實際由評估預算終止
    std::size_t max_decode_calls = 40000; // 評估預算 E_max
    double exchange_rate = 0.10;          // 交換率
    double gbest_ox_rate = 0.10;          // 與 gbest 之 OX 比例（非原文機制，論文表 8 註）
    int K = 5;                            // 可變鄰域搜尋最大步數
    double alpha = 0.005;                 // 學習率
    double gamma = 0.00;                  // 折扣因子
    double epsilon = 0.20;                // 探索率
    bool dedupe_merge = false;            // 合併時去除重複個體（未使用）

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
    vector<double> best_by_nfe;          // 每次評估後之目前最佳值（收斂曲線）

    bool exhausted() const { return calls >= budget; }

    Particle eval(const vector<int>& chr, int gen) {
        ++calls;
        Particle x;
        x.chromosome = chr;
        x.dec = decode(chr);
        if (x.dec.valid && x.dec.F > bestF) {
            bestF = x.dec.F;
            best = x;
            bestGen = gen;
            bestCall = calls;
        }
        // 收斂曲線：每次評估記錄一次目前最佳值（論文圖 10、11）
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
    vector<double> best_by_nfe;           // 每次評估後之目前最佳值（收斂曲線）
    double time_sec = 0.0;
    unsigned seed = 0;
    std::size_t decode_calls = 0;
    int generations = 0;
    int best_found_generation = 0;
    std::size_t best_found_call = 0;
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
    r.q = Q.table();
    return r;
}

} // namespace dpa::qlpso
#endif
