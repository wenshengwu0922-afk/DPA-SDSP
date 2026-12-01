#ifndef MBOQL_CORE_HPP
#define MBOQL_CORE_HPP
// ============================================================================
//  MBO-QL baseline core（Yang et al., IEEE T-ASE 2026, "Adaptive Neighborhood
//  Selection With Q-Learning for Multi-Objective DLBP Considering Noise
//  Pollution"；MOMBO_QL1 / MOMBO_QL2 改編為單目標）
//  共用於 deskfan_mboql_grid.cpp（網格調參）與 deskfan_mboql_tuned.cpp（正式實驗）
//
//  問題 / decoder / fitness：完全沿用 deskfan_decoder.hpp
//  終止條件：decode 次數預算（含初始族群），與其他方法相同 N=100、NFE=40000
//
//  保留原文的部分
//    - MBO 架構（原文 Algorithm 1；Duman et al. 2012）：V 字隊形 = 領頭鳥 + 左右兩列
//        領頭改善：領頭鳥產生 k 個鄰居，最佳鄰居 F ≥ 原解即取代
//        區塊改善：每個跟隨者產生 (k−x) 個鄰居，再加前一隻鳥傳來的 x 個未使用最佳鄰居，
//                  最佳者 F ≥ 原解即取代；自己的 x 個未使用最佳鄰居再傳給下一隻
//        領頭更替：每 m 輪，領頭鳥移到某一列尾端（左右輪流），該列第一隻成為新領頭
//    - 5 個鄰域算子（原文 Fig. 6）：Inversion、Bind insertion、Insertion、Reverse、Swap
//    - Q-learning：輪盤選擇（機率 ∝ Q 值）、表格式更新 Q ← Q + α(r + γ max Q(s′) − Q)
//        QL1：狀態 = 個體（每隻鳥一列 Q 值），執行後轉移到下一隻鳥（原文 Table II）
//        QL2：狀態 = 上一次選的算子（5×5 Q 表），所選算子成為下一狀態（原文 Table III）
//    - 獎勵三級（原文式 16）：2 = 新解較好、0 = 新解較差、1 = 其他
//
//  單目標改編（原文為多目標，以下為本研究之假設，論文需註明）
//    A1 Pareto 支配 → 比較 F；「支配或相等即取代」→ F′ ≥ F 即取代
//    A2 獎勵：該鳥本身以所選算子產生之鄰居中最佳者 F_new 與原解 F_old 比較
//         F_new > F_old → 2；F_new < F_old → 0；相等 → 1
//       （跟隨者收到的 x 個共享鄰居不是自己算子產生的，不列入獎勵，但可用於取代）
//    A3 刪除多目標專用機制：外部 archive、非支配排序、擁擠距離、每輪「族群 ∪ 鄰居」重排
//       （這些只為維持 Pareto 前緣多樣性；單目標下回到原始 MBO 之逐位置取代）
//    A4 刪除拆卸模式向量（原文雙層編碼之 B 層）與工作站指派（Phase B）：
//       本研究之破壞性解除為機率結果，非決策變數；終止點由 decoder 掃描決定
//    A5 每隻鳥每輪選一次算子，其 k（或 k−x）個鄰居皆以該算子產生
//    A6 Bind insertion 依原文 Fig. 6(b)：任選兩個零件（依原相對順序綁成相鄰的一對）
//       移出後一起插入新位置；Inversion 與 Reverse 依原文皆為隨機區段反轉，
//       兩者在分布上等價，仍保留為兩個動作以維持原文之動作空間
//    A7 領頭鳥將 x 個未使用最佳鄰居同時傳給左右兩列的第一隻（原文 k=60、x=40，
//       k−1 < 2x，只能共用同一組）
//    A8 輪盤選擇：機率 ∝ max(Q,0) + 1e-9。原文未報告 Q 表初始值：
//         q0 = 0 → 某算子一拿到正獎勵，同一列其他算子（Q 仍為 0）機率趨近 0，該列即鎖定在第一個成功的算子
//         q0 = 1（= 中性獎勵）→ 各算子機率保持為正，輪盤仍有探索
//       兩種解讀都放進網格，由調參 seeds 決定（給 baseline 最好的機會）
// ============================================================================
#include "deskfan_decoder.hpp"
#include <vector>
#include <deque>
#include <array>
#include <random>
#include <algorithm>
#include <numeric>
#include <limits>
#include <cmath>
#include <chrono>
#include <sstream>
#include <string>
#include <stdexcept>

namespace mboql {
using namespace std;
using namespace deskfan;
using namespace deskfansolver;

static constexpr int N_OPS = 5;
static constexpr double TOL = 1e-12;

enum Variant { QL1 = 1, QL2 = 2 };

struct Individual {
    vector<int> chromosome;
    DecodedSolution dec;
};

struct Params {
    int    variant = QL1;
    int    pop_size = 100;            // 鳥群大小 n（含領頭）
    size_t max_decode_calls = 40000;
    int    k = 3;                     // 領頭鳥產生之鄰居數
    int    x = 1;                     // 傳給下一隻之鄰居數（跟隨者自產 k−x 個）
    int    m = 10;                    // 每 m 輪更換領頭
    double alpha = 0.9;               // Q-learning 學習率
    double gamma = 0.3;               // 折扣因子
    double q0 = 1.0;                  // Q 表初始值（原文未報告，見 A8）
    double target_f1 = 373.0;  // 到達時間門檻（只記錄，不影響搜尋；不進 key）
    double target_f2 = 373.7;

    string key() const {
        ostringstream os;
        os << "QL" << variant << "_N" << pop_size << "_k" << k << "_x" << x << "_m" << m
           << "_a" << alpha << "_g" << gamma << "_q" << q0 << "_B" << max_decode_calls;
        return os.str();
    }
    void check() const {
        if (variant != QL1 && variant != QL2) throw runtime_error("variant must be 1 or 2");
        if (pop_size < 3) throw runtime_error("pop_size must be >= 3");
        if (x < 1 || x >= k) throw runtime_error("need 1 <= x < k");
    }
    // 每一輪（領頭 + 全部跟隨者）所需之評估次數
    size_t decodesPerTour() const { return (size_t)k + (size_t)(pop_size - 1) * (size_t)(k - x); }
};

struct RunResult {
    double best_fitness = -numeric_limits<double>::infinity();
    vector<int> best_chromosome;
    DecodedSolution best_dec;
    vector<double> best_by_nfe;          // 每次 decoder 後的 cumulative best-so-far
    array<long long, N_OPS> action_counts{};
    array<long long, 3> reward_counts{};     // [0]=R0、[1]=R1、[2]=R2
    double time_sec = 0.0;
    unsigned seed = 0;
    size_t decode_calls = 0;
    int tours = 0;
    int leader_changes = 0;
    size_t best_found_call = 0;
    int best_found_tour = 0;
    size_t nfe_to_t1 = 0;                    // gbest 第一次 ≥ target_f1 的 NFE（0 = 沒達到）
    size_t nfe_to_t2 = 0;
};

inline const char* opName(int a) {
    switch (a) {
        case 0: return "Inversion";
        case 1: return "BindInsertion";
        case 2: return "Insertion";
        case 3: return "Reverse";
        case 4: return "Swap";
        default: return "Unknown";
    }
}

// ---------------------------------------------------------------------------
// 鄰域算子（原文 Fig. 6；位置皆於整條染色體上均勻隨機）
// ---------------------------------------------------------------------------
inline void twoDistinct(int n, mt19937& g, int& i, int& j) {
    uniform_int_distribution<int> D(0, n - 1);
    i = D(g); j = D(g);
    while (j == i) j = D(g);
    if (i > j) swap(i, j);
}
// (a) Inversion：選一對零件，兩者及其間之子序列整段反轉
inline vector<int> opInversion(const vector<int>& x, mt19937& g) {
    vector<int> y = x; int i, j; twoDistinct((int)y.size(), g, i, j);
    reverse(y.begin() + i, y.begin() + j + 1);
    return y;
}
// (b) Bind insertion：任選兩個零件，依原相對順序綁成相鄰的一對，移出後一起插入新位置
inline vector<int> opBindInsertion(const vector<int>& x, mt19937& g) {
    const int n = (int)x.size();
    for (int tries = 0; tries < 20; ++tries) {
        int i, j; twoDistinct(n, g, i, j);
        const int a = x[i], b = x[j];
        vector<int> rest; rest.reserve(n);
        for (int t = 0; t < n; ++t) if (t != i && t != j) rest.push_back(x[t]);
        uniform_int_distribution<int> P(0, (int)rest.size());
        const int p = P(g);
        vector<int> y; y.reserve(n);
        y.insert(y.end(), rest.begin(), rest.begin() + p);
        y.push_back(a); y.push_back(b);
        y.insert(y.end(), rest.begin() + p, rest.end());
        if (y != x) return y;
    }
    return x;   // 極少數情況（n 很小）無法產生不同序列
}
// (c) Insertion：一個零件移到另一位置，其餘依序位移
inline vector<int> opInsertion(const vector<int>& x, mt19937& g) {
    vector<int> y = x;
    const int n = (int)y.size();
    uniform_int_distribution<int> D(0, n - 1);
    const int from = D(g); int to = D(g);
    while (to == from) to = D(g);
    const int gene = y[from];
    y.erase(y.begin() + from);
    y.insert(y.begin() + to, gene);
    return y;
}
// (d) Reverse：由兩個零件界定之子序列反轉（與 Inversion 在分布上等價，見 A6）
inline vector<int> opReverse(const vector<int>& x, mt19937& g) {
    vector<int> y = x; int i, j; twoDistinct((int)y.size(), g, i, j);
    reverse(y.begin() + i, y.begin() + j + 1);
    return y;
}
// (e) Swap：兩個零件交換位置
inline vector<int> opSwap(const vector<int>& x, mt19937& g) {
    vector<int> y = x; int i, j; twoDistinct((int)y.size(), g, i, j);
    swap(y[i], y[j]);
    return y;
}
inline vector<int> applyOp(int a, const vector<int>& x, mt19937& g) {
    switch (a) {
        case 0: return opInversion(x, g);
        case 1: return opBindInsertion(x, g);
        case 2: return opInsertion(x, g);
        case 3: return opReverse(x, g);
        default: return opSwap(x, g);
    }
}

// ---------------------------------------------------------------------------
// 表格式 Q-learning（輪盤選擇）
// ---------------------------------------------------------------------------
class QTable {
public:
    QTable(int nStates, double alpha, double gamma, double q0)
        : q_(nStates, array<double, N_OPS>{}), alpha_(alpha), gamma_(gamma) {
        for (auto& row : q_) row.fill(q0);
    }
    int select(int s, mt19937& g) const {
        array<double, N_OPS> w{};
        for (int a = 0; a < N_OPS; ++a) w[a] = max(0.0, q_[s][a]) + 1e-9;
        discrete_distribution<int> D(w.begin(), w.end());
        return D(g);
    }
    void update(int s, int a, double r, int sp) {
        const double mx = *max_element(q_[sp].begin(), q_[sp].end());
        q_[s][a] += alpha_ * (r + gamma_ * mx - q_[s][a]);
    }
    const vector<array<double, N_OPS>>& table() const { return q_; }
private:
    vector<array<double, N_OPS>> q_;
    double alpha_, gamma_;
};

// ---------------------------------------------------------------------------
// One independent run
// ---------------------------------------------------------------------------
inline RunResult runOnce(const Params& p, unsigned seed) {
    p.check();
    const auto tic = chrono::high_resolution_clock::now();
    mt19937 g(seed);
    RunResult r;
    r.seed = seed;
    r.best_by_nfe.reserve(p.max_decode_calls);

    size_t calls = 0;
    double gbestF = -numeric_limits<double>::infinity();
    Individual gbest;
    int tour = 0;
    auto budgetLeft = [&] { return calls < p.max_decode_calls; };

    auto evaluate = [&](vector<int> chr) {
        ++calls;
        Individual x;
        x.chromosome = std::move(chr);
        x.dec = decodePermutation(x.chromosome);
        if (x.dec.valid && x.dec.F > gbestF) {
            gbestF = x.dec.F; gbest = x;
            r.best_found_call = calls; r.best_found_tour = tour;
            if (!r.nfe_to_t1 && gbestF >= p.target_f1) r.nfe_to_t1 = calls;
            if (!r.nfe_to_t2 && gbestF >= p.target_f2) r.nfe_to_t2 = calls;
        }
        // One point per actual decoder call. Since gbestF only improves, this trace is non-decreasing.
        r.best_by_nfe.push_back(gbestF);
        return x;
    };

    // ---- 初始鳥群：隨機排列 ----
    // bird[b] 為第 b 隻鳥（身分固定，QL1 之 Q 表列即對應此身分；鳥的「位置」由 leader / L / R 決定）
    vector<Individual> bird;
    bird.reserve(p.pop_size);
    vector<int> base(NP);
    iota(base.begin(), base.end(), 1);
    while ((int)bird.size() < p.pop_size && budgetLeft()) {
        vector<int> chr = base;
        shuffle(chr.begin(), chr.end(), g);
        Individual x = evaluate(std::move(chr));
        if (x.dec.valid) bird.push_back(std::move(x));
    }
    if ((int)bird.size() != p.pop_size)
        throw runtime_error("Decode budget exhausted before a full initial flock could be created.");

    // V 字隊形：bird 0 為領頭，其餘交錯分到左右兩列
    int leader = 0;
    deque<int> L, R;
    for (int b = 1; b < p.pop_size; ++b) ((b % 2) ? L : R).push_back(b);
    bool replaceToLeft = true;

    QTable Q(p.variant == QL1 ? p.pop_size : N_OPS, p.alpha, p.gamma, p.q0);
    uniform_int_distribution<int> A0(0, N_OPS - 1);
    int ql2State = A0(g);   // QL2：上一次選的算子

    auto byF = [](const Individual& a, const Individual& b) { return a.dec.F > b.dec.F; };

    // 一隻鳥的改善步：以所選算子產生 nOwn 個鄰居，加上 shared，最佳者 F ≥ 原解即取代
    // 回傳：未使用鄰居中最好的 x 個（傳給下一隻）；reward 經由 outReward 回傳
    auto improve = [&](int b, int nOwn, const vector<Individual>& shared, int state,
                       int& outAction, int& outReward) {
        const int a = Q.select(state, g);
        outAction = a;
        ++r.action_counts[a];
        vector<Individual> pool;
        pool.reserve(nOwn + shared.size());
        double bestOwn = -numeric_limits<double>::infinity();
        for (int t = 0; t < nOwn && budgetLeft(); ++t) {
            Individual nb = evaluate(applyOp(a, bird[b].chromosome, g));
            if (!nb.dec.valid) continue;
            bestOwn = max(bestOwn, nb.dec.F);
            pool.push_back(std::move(nb));
        }
        const double Fold = bird[b].dec.F;
        // 獎勵（A2）：只看自己算子產生的鄰居
        if (bestOwn == -numeric_limits<double>::infinity()) outReward = -1;   // 預算用罄、沒產生鄰居 → 不更新
        else if (bestOwn > Fold + TOL) outReward = 2;
        else if (bestOwn < Fold - TOL) outReward = 0;
        else outReward = 1;
        if (outReward >= 0) ++r.reward_counts[outReward];

        for (const auto& s : shared) pool.push_back(s);
        vector<Individual> unused;
        if (pool.empty()) return unused;
        stable_sort(pool.begin(), pool.end(), byF);
        size_t start = 0;
        if (pool[0].dec.F >= Fold - TOL) {   // 支配或相等 → 取代（A1）
            bird[b] = std::move(pool[0]);
            start = 1;
        }
        for (size_t t = start; t < pool.size() && (int)unused.size() < p.x; ++t) unused.push_back(pool[t]);
        return unused;
    };

    // 依處理順序（領頭 → 左列 → 右列）執行 Q 更新；QL1 之下一狀態 = 下一隻處理的鳥
    int pendS = -1, pendA = -1, pendR = -1;
    auto flushPending = [&](int nextState) {
        if (pendS >= 0 && pendR >= 0) Q.update(pendS, pendA, (double)pendR, nextState);
        pendS = pendA = pendR = -1;
    };
    auto process = [&](int b, int nOwn, const vector<Individual>& shared) {
        const int s = (p.variant == QL1) ? b : ql2State;
        if (p.variant == QL1) flushPending(s);          // 前一隻鳥的轉移：s → 這一隻
        int a = 0, rw = -1;
        vector<Individual> out = improve(b, nOwn, shared, s, a, rw);
        if (p.variant == QL1) { pendS = s; pendA = a; pendR = rw; }
        else {                                          // QL2：所選算子即下一狀態
            if (rw >= 0) Q.update(s, a, (double)rw, a);
            ql2State = a;
        }
        return out;
    };

    // 一「輪」(tour) = 原文 Algorithm 1 之 for i = 1..m 的一次：領頭改善 + 全部跟隨者之區塊改善
    while (budgetLeft()) {
        for (int it = 0; it < p.m && budgetLeft(); ++it) {
            ++tour;
            // ---- 領頭改善 ----
            vector<Individual> fromLeader = process(leader, p.k, {});
            // ---- 區塊改善：左、右兩列，各自由前往後傳遞 ----
            for (deque<int>* line : {&L, &R}) {
                vector<Individual> shared = fromLeader;
                for (int b : *line) {
                    if (!budgetLeft()) break;
                    shared = process(b, p.k - p.x, shared);
                }
            }
        }
        // QL1：最後一隻鳥的轉移留到下一次 process() 以「實際下一隻處理的鳥」（可能是新領頭）更新
        if (!budgetLeft()) break;
        // ---- 領頭更替：領頭移到某一列尾端，該列第一隻成為新領頭（左右輪流）----
        deque<int>& side = replaceToLeft ? L : R;
        if (!side.empty()) {
            const int newLeader = side.front();
            side.pop_front();
            side.push_back(leader);
            leader = newLeader;
            ++r.leader_changes;
        }
        replaceToLeft = !replaceToLeft;
    }

    const auto toc = chrono::high_resolution_clock::now();
    r.time_sec = chrono::duration<double>(toc - tic).count();
    r.best_fitness = gbestF;
    r.best_chromosome = gbest.chromosome;
    r.best_dec = gbest.dec;
    r.decode_calls = calls;
    r.tours = tour;
    return r;
}

} // namespace mboql
#endif
