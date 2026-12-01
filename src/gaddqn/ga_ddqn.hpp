#ifndef DPA_GA_DDQN_HPP
#define DPA_GA_DDQN_HPP
// =============================================================================
//  src/gaddqn/ga_ddqn.hpp — GA+DDQN（論文第 3 節）
//
//  論文對應
//    演算法 2、圖 4         GA+DDQN 流程（本檔 run()）
//    Step 1  初始化          N_P 條隨機優先排列，逐一以演算法 1 評估
//    Step 2  繁衍            競賽選擇（n_T）、OX 交配（p_c）、單點插入突變（p_m）；保留 n_e = 1 個菁英
//    Step 3  重複解檢查      被拆零件集合與適應值皆相同 → 以隨機優先排列取代並重新評估
//    Step 4  狀態計算        公式 (24)–(27)；標準化公式 (28) 見 ddqn.hpp
//    Step 5  動作選擇        公式 (29)、(30)；動作 A1（最佳解導引重連）、A2（liaison 子組件延後）
//    Step 6  局部搜尋與學習  接受準則公式 (31)、獎勵公式 (32)、網路學習公式 (33)–(35)
//    Step 7  族群更新        Pop ← 菁英 ∪ Off
//    Step 8  終止判斷        評估次數 e ≥ E_max
//    Step 9  輸出            S_best^pri、S_best、k⋆_best、F^best
//
//  第 4.4 節消融變體（論文表 13）以 Variant 指定，見本檔末之 ablationVariants()。
//
//  每次呼叫 decode()（演算法 1）即為一次評估 e；評估預算 E_max 用盡時立即停止繁衍與局部搜尋
//  （Step 8）。亂數產生器為 std::mt19937（seed 即論文所稱之隨機種子）。
// =============================================================================
#include "../model/epcp.hpp"
#include "ddqn.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace dpa::gaddqn {
using namespace dpa;

// -----------------------------------------------------------------------------
//  參數（預設值 = 論文表 7；調參前之設定，與 v110 相同。apps/run_tuning.cpp 之 GA+DDQN 結果供參數穩健性比較）
// -----------------------------------------------------------------------------
struct Params {
    // 固定
    int    N_P        = 100;      // 族群規模（菁英數 n_e = 1，固定）
    int    lambda_max = 12;       // A2 子組件大小上限 λ_max
    double eta        = 0.96;     // 探索率衰減底數 η
    double xi         = 1e-9;     // 公式 (32) 之 ξ
    // 調參階段 1a（840 組網格）
    double p_c     = 0.5;         // 交配率
    double p_m     = 0.9;         // 突變率
    int    n_T     = 5;           // 競賽規模
    int    delta_s = 2;           // 局部交換最大距離 Δ_s（A1、A2 之退化動作）
    bool   dedupe  = true;        // 重複解檢查（Step 3；演算法結構，固定啟用）
    // 調參階段 1b（729 組網格：p_ls、γ、α、ε₀、ε_min、h；B、M、C_syn、n_h 固定）
    double p_ls    = 1.0;         // 局部搜尋機率
    double gamma   = 0.5;         // 折扣因子 γ
    double alpha   = 1e-3;        // Adam 學習率 α
    std::size_t B  = 32;          // mini-batch 大小
    std::size_t M  = 20000;       // 經驗回放池容量
    int    C_syn   = 100;         // 目標網路同步間隔
    int    n_h     = 64;          // 隱藏層神經元數（兩層）
    double eps0    = 0.5;         // 初始探索率 ε₀
    double eps_min = 0.05;        // 最低探索率 ε_min
    double h       = 100.0;       // 探索率衰減速率
    // 評估預算
    std::size_t E_max = 40000;
};

// -----------------------------------------------------------------------------
//  第 4.4 節消融變體（論文表 13）
// -----------------------------------------------------------------------------
enum class Control { DDQN, RANDOM, GA_ONLY };
enum Action { A1 = 0, A2 = 1 };

struct Variant {
    std::string name;                 // 輸出檔中之變體名稱
    Control ctrl = Control::DDQN;
    std::vector<int> actions{A1, A2}; // 動作集合 𝒜（網路輸出索引 → 動作）
    std::vector<double> randWeights;  // Control::RANDOM 時各動作之抽選權重（空 = 均等）
    bool useS1 = true, useS2 = true, useS3 = true;   // 狀態特徵是否輸入（false → 該維恆為 0）
};

inline Variant proposed() { return Variant{"GA_DDQN"}; }

// -----------------------------------------------------------------------------
//  個體與執行結果
// -----------------------------------------------------------------------------
struct Individual {
    std::vector<int> Spri;            // 零件優先排列 S^pri
    DecodedSolution dec;              // 演算法 1 之解碼結果
};

struct RunResult {
    double best_fitness = -std::numeric_limits<double>::infinity();   // F^best
    std::vector<int> best_chromosome;                                  // S_best^pri
    DecodedSolution best_dec;                                          // S_best、k⋆_best
    std::vector<double> best_by_nfe;  // 收斂曲線：第 e 次評估後之 F^best（論文圖 10、11）
    std::size_t decode_calls = 0;     // 評估次數 e
    std::size_t best_found_call = 0;  // e^imp：最後一次刷新 F^best 時之評估次數
    int generations = 0;
    long long usedA1 = 0, usedA2 = 0, improvedA1 = 0, improvedA2 = 0;
    double time_sec = 0.0;
    unsigned seed = 0;
};

// 被拆零件集合 Π(S) = {S(1), …, S(k⋆)} 之遮罩（Step 3 比較、A1 使用）
inline std::uint64_t removedSet(const DecodedSolution& d) {
    std::uint64_t m = 0;
    for (int t = 0; t < d.kStar && t < (int)d.seq.size(); ++t) m |= (1ull << (d.seq[t] - 1));
    return m;
}

// -----------------------------------------------------------------------------
//  Step 2：競賽選擇、OX 交配、單點插入突變
// -----------------------------------------------------------------------------
inline int tournamentSelect(const std::vector<Individual>& pop, std::mt19937& g, int nT) {
    std::uniform_int_distribution<int> D(0, static_cast<int>(pop.size()) - 1);
    const int a = D(g);
    int b = D(g);
    while (b == a && pop.size() > 1) b = D(g);
    int best = (pop[a].dec.F >= pop[b].dec.F) ? a : b;
    for (int t = 2; t < nT; ++t) {
        const int c = D(g);
        if (pop[c].dec.F > pop[best].dec.F) best = c;
    }
    return best;
}

// 圖 5(a)：OX-1 選兩切點；OX-2 複製父代 A 之區段；OX-3/OX-4 依父代 B 第二切點後之循環順序填入
inline std::pair<std::vector<int>, std::vector<int>> orderCrossover(const std::vector<int>& p1, const std::vector<int>& p2, std::mt19937& g) {
    const int n = static_cast<int>(p1.size());
    std::uniform_int_distribution<int> D(0, n - 1);
    int c1 = D(g), c2 = D(g);
    if (c1 > c2) std::swap(c1, c2);
    if (c1 == c2) { if (c2 < n - 1) ++c2; else --c1; }
    auto makeChild = [&](const std::vector<int>& A, const std::vector<int>& B) {
        std::vector<int> child(n, -1);
        std::vector<bool> used(NP + 1, false);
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
    };
    return {makeChild(p1, p2), makeChild(p2, p1)};
}

// 圖 5(b)：M-1 隨機選取一個零件與插入點；M-2 移至插入點
inline void insertionMutation(std::vector<int>& x, std::mt19937& g) {
    const int n = static_cast<int>(x.size());
    if (n <= 1) return;
    std::uniform_int_distribution<int> D(0, n - 1);
    const int from = D(g);
    int to = D(g);
    while (to == from) to = D(g);
    const int gene = x[from];
    x.erase(x.begin() + from);
    x.insert(x.begin() + to, gene);
}

// -----------------------------------------------------------------------------
//  Step 5：動作 A1、A2
// -----------------------------------------------------------------------------
// 局部交換：隨機位置與距離 ≤ Δ_s 之另一位置交換（A1、A2 無法執行時採用）
inline std::vector<int> localSwap(const std::vector<int>& x, int delta_s, std::mt19937& g) {
    std::vector<int> y = x;
    const int n = static_cast<int>(y.size());
    if (n <= 1) return y;
    std::uniform_int_distribution<int> Di(0, n - 1);
    const int i = Di(g);
    const int L = (std::max)(0, i - (std::max)(1, delta_s));
    const int R = (std::min)(n - 1, i + (std::max)(1, delta_s));
    if (L == R) return y;
    std::uniform_int_distribution<int> Dj(L, R);
    int j = Dj(g);
    while (j == i) j = Dj(g);
    std::swap(y[i], y[j]);
    return y;
}

// 將選定零件依其於 S^pri 之原順序整組移至尾端（A1-3、A2-4）
inline std::vector<int> moveToTail(const std::vector<int>& Spri, const std::vector<char>& sel) {
    std::vector<int> head, tail;
    head.reserve(Spri.size());
    for (int part : Spri) (sel[part] ? tail : head).push_back(part);
    head.insert(head.end(), tail.begin(), tail.end());
    return head;
}

// 公式 (25)：多拆零件集合 ℛ(S) = (Π(S) \ Π(S_best)) \ H
inline std::vector<char> extraRemovedSet(const Individual& x, const Individual* best) {
    std::vector<char> sel(NP + 1, 0);
    if (!best || !best->dec.valid || !x.dec.valid) return sel;
    const std::uint64_t piBest = removedSet(best->dec);
    for (int t = 1; t <= x.dec.kStar; ++t) {
        const int i = x.dec.seq[t-1];
        if (PART[i-1].Haz == 0 && !(piBest & (1ull << (i - 1)))) sel[i] = 1;
    }
    return sel;
}

// A1 最佳解導引重連（圖 6）：A1-1 取已儲存之解碼結果；A1-2 找出 ℛ(S)；A1-3 ℛ(S) 移至尾端。
// ℛ(S) = ∅ 時改為局部交換。
inline std::vector<int> actionA1(const Individual& x, const Individual* best, int delta_s, std::mt19937& g) {
    const auto sel = extraRemovedSet(x, best);
    if (std::count(sel.begin(), sel.end(), 1) == 0) return localSwap(x.Spri, delta_s, g);
    return moveToTail(x.Spri, sel);
}

// A2 liaison 子組件延後（圖 7）：
//   A2-1 候選 = Π(S) 中之非危害性零件；A2-2 隨機起始零件 root，λ ~ U{2, …, min(λ_max, 候選數)}；
//   A2-3 自子組件 W 隨機選一零件，依原始 liaison 加入一個相連之候選零件，直到 |W| = λ 或無可加入者；
//   A2-4 W 依原順序整批移至尾端。候選零件少於 2 個時改為局部交換。
inline std::vector<int> actionA2(const Individual& x, int lambda_max, int delta_s, std::mt19937& g) {
    if (!x.dec.valid) return localSwap(x.Spri, delta_s, g);
    std::vector<char> isCand(NP + 1, 0);
    std::vector<int> cand;
    for (int t = 1; t <= x.dec.kStar; ++t) {                             // A2-1
        const int i = x.dec.seq[t-1];
        if (PART[i-1].Haz == 0) { isCand[i] = 1; cand.push_back(i); }
    }
    if (cand.size() < 2) return localSwap(x.Spri, delta_s, g);
    std::vector<std::vector<int>> adj(NP + 1);                           // 原始 liaison 關係（限候選零件）
    for (int l = 1; l <= NL; ++l) {
        const int a = LIA[l-1].e1, b = LIA[l-1].e2;
        if (a >= 1 && a <= NP && b >= 1 && b <= NP && a != b && isCand[a] && isCand[b]) {
            adj[a].push_back(b); adj[b].push_back(a);
        }
    }
    std::uniform_int_distribution<std::size_t> Droot(0, cand.size() - 1);  // A2-2
    const int maxL = (int)(std::min)((std::size_t)lambda_max, cand.size());
    std::uniform_int_distribution<int> Dlambda(2, (std::max)(2, maxL));
    const int lambda = Dlambda(g);
    std::vector<char> inW(NP + 1, 0);
    std::vector<int> W{cand[Droot(g)]};
    inW[W[0]] = 1;
    int size = 1;
    while (size < lambda && !W.empty()) {                                // A2-3
        std::uniform_int_distribution<std::size_t> Dw(0, W.size() - 1);
        const std::size_t k = Dw(g);
        const int u = W[k];
        std::vector<int> nb;
        for (int v : adj[u]) if (!inW[v]) nb.push_back(v);
        if (nb.empty()) { W.erase(W.begin() + k); continue; }            // 此零件已無可加入之相鄰候選
        std::uniform_int_distribution<std::size_t> Dn(0, nb.size() - 1);
        const int v = nb[Dn(g)];
        inW[v] = 1; W.push_back(v); ++size;
    }
    return moveToTail(x.Spri, inW);                                      // A2-4
}

// -----------------------------------------------------------------------------
//  Step 4：狀態向量 s = [s₁, s₂, s₃]（公式 (24)–(27)）
// -----------------------------------------------------------------------------
inline double clip01(double x) { return (std::max)(0.0, (std::min)(1.0, x)); }

inline StateVec stateOf(const Individual& x, const Individual& best, std::size_t e, std::size_t eImp,
                        std::size_t Emax, const Variant& v) {
    StateVec s{};
    s.fill(0.0f);
    if (v.useS1) {                                                       // 公式 (25)：多拆比例
        double s1 = 0.0;
        if (best.dec.valid && x.dec.valid && x.dec.kStar > 0) {
            const auto R = extraRemovedSet(x, &best);
            s1 = static_cast<double>(std::count(R.begin(), R.end(), 1)) / x.dec.kStar;
        }
        s[0] = static_cast<float>(s1);
    }
    if (v.useS2)                                                         // 公式 (26)：終止點差
        s[1] = (float)clip01(0.5 + (double)(x.dec.kStar - best.dec.kStar) / (2.0 * NP));
    if (v.useS3)                                                         // 公式 (27)：搜尋停滯程度
        s[2] = (float)clip01((std::min)(1.0, static_cast<double>(e - eImp) / Emax));
    return s;
}

// =============================================================================
//  演算法 2：GA+DDQN 一次獨立執行
// =============================================================================
inline RunResult run(const Params& p, unsigned seed, const Variant& v = proposed()) {
    const auto tic = std::chrono::high_resolution_clock::now();
    std::mt19937 g(seed);
    std::uniform_real_distribution<double> U(0.0, 1.0);
    const std::size_t Emax = p.E_max;
    const bool useDDQN = (v.ctrl == Control::DDQN);
    const int nA = static_cast<int>(v.actions.size());

    // Step 1：初始化線上 Q 網路、目標 Q 網路與經驗回放池
    std::unique_ptr<DDQNAgent> ddqn;
    if (useDDQN) {
        std::lock_guard<std::mutex> lk(torchSeedMutex());
        torch::manual_seed(static_cast<int64_t>(seed));
        ddqn = std::make_unique<DDQNAgent>(nA, p.M, p.B, p.gamma, p.alpha, p.C_syn, p.n_h);
    }

    RunResult r;
    r.seed = seed;
    r.best_by_nfe.reserve(Emax);
    std::size_t e = 0;                                                   // 評估次數
    double traceBest = -std::numeric_limits<double>::infinity();
    auto evaluate = [&](const std::vector<int>& Spri) {                  // 演算法 1，e ← e + 1
        ++e;
        Individual x;
        x.Spri = Spri;
        x.dec = decode(Spri);
        if (x.dec.valid && x.dec.F > traceBest) traceBest = x.dec.F;
        r.best_by_nfe.push_back(traceBest);
        return x;
    };
    auto budgetLeft = [&] { return e < Emax; };
    auto rho = [&] { return (std::min)(1.0, static_cast<double>(e) / Emax); };   // ρ = e / E_max

    Individual best;                                                     // S_best^pri 及其解碼結果
    double Fbest = -std::numeric_limits<double>::infinity();             // F^best
    std::size_t eImp = 0;                                                // e^imp
    auto updateBest = [&](const Individual& x) {
        if (x.dec.F > Fbest) { Fbest = x.dec.F; best = x; eImp = e; r.best_found_call = e; }
    };

    // Step 1：N_P 條隨機優先排列，逐一評估
    std::vector<int> base(NP);
    std::iota(base.begin(), base.end(), 1);
    std::vector<Individual> pop;
    pop.reserve(p.N_P);
    while (static_cast<int>(pop.size()) < p.N_P && budgetLeft()) {
        std::vector<int> chr = base;
        std::shuffle(chr.begin(), chr.end(), g);
        Individual x = evaluate(chr);
        if (!x.dec.valid) continue;
        updateBest(x);
        pop.push_back(std::move(x));
    }
    if (static_cast<int>(pop.size()) != p.N_P) throw std::runtime_error("initial population cannot be generated within budget");

    int gen = 0;
    while (budgetLeft()) {                                               // 演算法 2 第 3 行
        ++gen;
        // 公式 (30)：ε = max{ε_min, ε₀ η^{hρ}}（每代開始依目前之 ρ 計算）
        const double epsilon = (std::max)(p.eps_min, p.eps0 * std::pow(p.eta, p.h * rho()));

        // Step 2 / Step 7：保留 n_e = 1 個菁英
        Individual elite = *std::max_element(pop.begin(), pop.end(),
            [](const Individual& a, const Individual& b) { return a.dec.F < b.dec.F; });

        std::vector<Individual> off;                                     // Off
        std::vector<StateVec> states;
        off.reserve(p.N_P - 1);
        states.reserve(p.N_P - 1);

        // Step 3：本代已產生之個體（含菁英）之 (Π(S), F)
        std::vector<std::pair<std::uint64_t, double>> seen;
        if (p.dedupe) seen.push_back({removedSet(elite.dec), elite.dec.F});
        auto isDuplicate = [&](const Individual& c) {
            const std::uint64_t m = removedSet(c.dec);
            for (const auto& z : seen) if (z.first == m && std::fabs(z.second - c.dec.F) <= 1e-9) return true;
            return false;
        };

        // Step 2–4：繁衍、重複解檢查、狀態計算（演算法 2 第 5–15 行）
        while (static_cast<int>(off.size()) < p.N_P - 1 && budgetLeft()) {
            const int ia = tournamentSelect(pop, g, p.n_T);
            const int ib = tournamentSelect(pop, g, p.n_T);
            std::vector<int> c1 = pop[ia].Spri, c2 = pop[ib].Spri;
            if (U(g) < p.p_c) {
                auto ch = orderCrossover(pop[ia].Spri, pop[ib].Spri, g);
                c1 = std::move(ch.first);
                c2 = std::move(ch.second);
            }
            if (U(g) < p.p_m) insertionMutation(c1, g);
            if (U(g) < p.p_m) insertionMutation(c2, g);

            for (int k = 0; k < 2; ++k) {
                if (static_cast<int>(off.size()) >= p.N_P - 1 || !budgetLeft()) break;
                Individual child = evaluate(k == 0 ? c1 : c2);
                if (!child.dec.valid) continue;
                updateBest(child);
                if (p.dedupe) {                                          // Step 3
                    if (isDuplicate(child) && budgetLeft()) {
                        std::vector<int> chr = base;
                        std::shuffle(chr.begin(), chr.end(), g);
                        Individual imm = evaluate(chr);
                        if (imm.dec.valid) { updateBest(imm); child = std::move(imm); }
                    }
                    seen.push_back({removedSet(child.dec), child.dec.F});
                }
                if (useDDQN) states.push_back(stateOf(child, best, e, eImp, Emax, v));   // Step 4
                off.push_back(std::move(child));
            }
        }

        // Step 5–6：動作選擇、局部搜尋與學習（演算法 2 第 16–25 行）
        if (v.ctrl != Control::GA_ONLY) {
            std::vector<int> act(off.size(), 0);
            if (useDDQN) {
                act = ddqn->selectActions(states, epsilon, g);           // 公式 (29)
            } else if (!v.randWeights.empty()) {
                std::discrete_distribution<int> D(v.randWeights.begin(), v.randWeights.end());
                for (auto& a : act) a = D(g);
            } else {
                std::uniform_int_distribution<int> D(0, nA - 1);
                for (auto& a : act) a = D(g);
            }

            for (std::size_t i = 0; i < off.size(); ++i) {
                if (!budgetLeft()) break;
                if (p.p_ls < 1.0 && U(g) >= p.p_ls) continue;
                Individual& x = off[i];
                const int j = act[i];                                    // 網路輸出索引
                const int a = v.actions[j];                              // A1 或 A2
                const double Fx = x.dec.F;

                Individual cand = evaluate(a == A1 ? actionA1(x, &best, p.delta_s, g)
                                                   : actionA2(x, p.lambda_max, p.delta_s, g));
                double reward = 0.0;
                bool improved = false;
                if (cand.dec.valid) {
                    reward = (cand.dec.F - Fx) / (std::fabs(Fx) + p.xi); // 公式 (32)
                    if (reward < 0.0) reward = 0.0;
                    improved = (cand.dec.F > Fx);
                    updateBest(cand);
                    if (improved) x = std::move(cand);                   // 公式 (31)
                }
                (a == A1 ? r.usedA1 : r.usedA2)++;
                if (improved) (a == A1 ? r.improvedA1 : r.improvedA2)++;

                if (useDDQN) {                                           // Step 6 (3)
                    const StateVec sNext = stateOf(x, best, e, eImp, Emax, v);
                    ddqn->remember(states[i], j, static_cast<float>(reward), sNext);
                    ddqn->train(g);
                }
            }
        }

        // Step 7：Pop ← 菁英 ∪ Off
        std::vector<Individual> next;
        next.reserve(p.N_P);
        next.push_back(std::move(elite));
        for (auto& x : off) next.push_back(std::move(x));
        pop = std::move(next);
    }

    // Step 9：輸出
    r.best_fitness = Fbest;
    r.best_chromosome = best.Spri;
    r.best_dec = best.dec;
    r.decode_calls = e;
    r.generations = gen;
    r.time_sec = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - tic).count();
    return r;
}

// -----------------------------------------------------------------------------
//  論文表 13 之消融變體（第 4.4 節）
// -----------------------------------------------------------------------------
inline std::vector<Variant> ablationVariants() {
    std::vector<Variant> V;
    // 組件組
    V.push_back(proposed());                                                          // GA+DDQN：DDQN 選擇 𝒜 = {A1, A2}
    { Variant x{"NO_STATE"};  x.useS1 = x.useS2 = x.useS3 = false; V.push_back(x); }  // 無狀態：s̃ ≡ 0
    { Variant x{"RANDOM_50"}; x.ctrl = Control::RANDOM; x.randWeights = {0.5, 0.5}; V.push_back(x); }  // 隨機選擇
    { Variant x{"ONLY_A2"};   x.ctrl = Control::RANDOM; x.actions = {A2}; V.push_back(x); }            // 僅 A2：𝒜 = {A2}
    { Variant x{"ONLY_A1"};   x.ctrl = Control::RANDOM; x.actions = {A1}; V.push_back(x); }            // 僅 A1：𝒜 = {A1}
    { Variant x{"GA_ONLY"};   x.ctrl = Control::GA_ONLY; V.push_back(x); }                             // GA 骨架：不執行局部搜尋（p_ls = 0）
    // 狀態組
    { Variant x{"DROP_S3"};   x.useS3 = false; V.push_back(x); }                      // 移除 s₃：s = [s₁, s₂]
    { Variant x{"DROP_S1"};   x.useS1 = false; V.push_back(x); }                      // 移除 s₁：s = [s₂, s₃]
    { Variant x{"DROP_S2"};   x.useS2 = false; V.push_back(x); }                      // 移除 s₂：s = [s₁, s₃]
    return V;
}

} // namespace dpa::gaddqn
#endif
