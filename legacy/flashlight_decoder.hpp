#ifndef FLASHLIGHT_DECODER_HPP
#define FLASHLIGHT_DECODER_HPP
// =====================================================================
//  逐步可行性解碼器 + 終止點解析求解
//  對應論文式 (2-3)~(2-20)、(3-2)~(3-5)、(3-7)(3-9)(3-13)
// =====================================================================
#include "flashlight_data.h"
#include <array>
#include <vector>
#include <algorithm>
#include <limits>
#include <cmath>
#include <cstdint>

namespace flsolver {
using namespace fl;

// 解碼呼叫次數計數器 —— 論文 3.8 之運算資源上限依此計量
inline std::uint64_t& decodeCounter() { static std::uint64_t c = 0; return c; }

struct State {
    std::array<bool, NP+1>   inPart{};
    std::array<bool, NL+1>   inLia{};
    std::array<double, NP+1> Dm{};
    void init() {
        inPart.fill(false); inLia.fill(false); Dm.fill(0.0);
        for (int i = 1; i <= NP; ++i) { inPart[i] = true; Dm[i] = PART[i-1].Dm0; }
        for (int l = 1; l <= NL; ++l) inLia[l] = true;
    }
};

struct DecodedSolution {
    std::vector<int>    seq;        // S_X
    std::vector<double> val, cost;  // Val, C^dis
    std::vector<double> pdPart;     // Pd_i(t)，供式(3-9)
    std::vector<double> dmTrace;    // [step*NP + (i-1)] = Dm_i(step+1)
    int    kMax = 0, kMin = 0, kStar = 0;
    double F = -std::numeric_limits<double>::infinity();
    bool   valid = false;
};

// ---- 幾何層 式(2-3)(2-4)(2-5)(2-6) ----
inline bool freeBody(int i, const State& S) {
    for (int d = 0; d < ND; ++d) {
        int sum = 0;
        for (int j = 1; j <= NP; ++j) if (j != i && S.inPart[j]) sum += SMP[d][i-1][j-1];
        if (sum == 0) return true;
    }
    return false;
}
inline int blkN(int l, const State& S) {
    const auto& li = LIA[l-1];
    if (li.I_N == 0) return 1;
    for (int d = 0; d < ND; ++d) {
        if (!(li.DN & (1u<<d))) continue;
        int sum = 0;
        for (int j = 1; j <= NP; ++j)
            if (S.inPart[j] && j != li.e1 && j != li.e2) sum += SMN()[d][l-1][j-1];
        if (sum == 0) return 0;
    }
    return 1;
}
inline int blkD(int l, const State& S) {
    const auto& li = LIA[l-1];
    for (int d = 0; d < ND; ++d) {
        if (!(li.DD & (1u<<d))) continue;
        int sum = 0;
        for (int j = 1; j <= NP; ++j)
            if (S.inPart[j] && j != li.e1 && j != li.e2) sum += SMD()[d][l-1][j-1];
        if (sum == 0) return 0;
    }
    return 1;
}
inline int ND_op(int o, const State& S) { return blkN(OPER[o-1].liaison, S); }
inline int DB_op(int o, const State& S) { return blkD(OPER[o-1].liaison, S); }

inline std::vector<int> opOfPart(int i, const State& S) {
    std::vector<int> ops;
    for (const auto& o : OPER) {
        const int l = o.liaison;
        if (!S.inLia[l]) continue;
        if (LIA[l-1].e1 == i || LIA[l-1].e2 == i) ops.push_back(o.id);
    }
    return ops;
}

// Ω(t) 式(2-7)：硬約束
inline std::vector<int> feasibleSet(const State& S) {
    std::vector<int> omega;
    for (int i = 1; i <= NP; ++i) {
        if (!S.inPart[i] || !freeBody(i, S)) continue;
        bool ok = true;
        for (int o : opOfPart(i, S)) if (DB_op(o, S) != 0) { ok = false; break; }
        if (ok) omega.push_back(i);
    }
    return omega;
}

// ---- 單步評估 式(2-8)~(2-15) ----
inline void stepEvaluate(int i, State& S, double& outCost, double& outVal, double& outPd) {
    const std::vector<int> ops = opOfPart(i, S);
    double cost = tBase(i);                       // 基礎搬移時間
    double prodNoDestr = 1.0;
    std::vector<double> PdOp(ops.size(), 0.0);

    for (std::size_t m = 0; m < ops.size(); ++m) {
        const int o = ops[m], l = OPER[o-1].liaison;
        const int nd = ND_op(o, S);               // 1 = 非破壞不可行
        double FR = 0.0;
        if (nd == 0) {                            // 式(2-8)(2-9)
            const auto& li = LIA[l-1];
            FR = 1.0 - (1.0-li.Fl0)*(1.0-S.Dm[li.e1])*(1.0-S.Dm[li.e2]);
        }
        const double Pd = nd + (1.0-nd)*FR;       // 式(2-10)
        PdOp[m] = Pd;  prodNoDestr *= (1.0-Pd);
        const auto& op = OPER[o-1];               // 式(2-14)
        cost += (nd == 0) ? (op.tND + FR*op.tD) : op.tD;
    }
    cost *= Wb;
    const double PdPart = 1.0 - prodNoDestr;      // 式(2-11)

    // 損傷傳遞 式(2-12)：Dw = Pd_o * pi_l
    std::array<double, NP+1> keep{}; keep.fill(1.0);
    for (std::size_t m = 0; m < ops.size(); ++m) {
        const int l = OPER[ops[m]-1].liaison;
        const int j = otherEnd(l, i);
        if (!S.inPart[j]) continue;
        keep[j] *= (1.0 - PdOp[m]*LIA[l-1].pi);
    }

    // 回收價值 式(2-15)：使用移除前之 Dm_i
    const auto& p = PART[i-1];
    double val;
    if (p.Haz == 1) val = p.R * R_TIER[DP];
    else {
        const double dm = S.Dm[i];
        val = p.R * (PdPart*R_TIER[RC]
                   + (1.0-PdPart)*((1.0-dm)*R_TIER[RU] + dm*R_TIER[RM]));
    }
    // 損傷更新 式(2-13)
    for (int j = 1; j <= NP; ++j)
        if (S.inPart[j] && j != i && keep[j] < 1.0)
            S.Dm[j] = 1.0 - (1.0-S.Dm[j])*keep[j];

    outCost = cost; outVal = val; outPd = PdPart;
}

// ---- 終止點掃描 式(3-3)~(3-5) ----
inline void scanStoppingPoint(DecodedSolution& X) {
    const int n = (int)X.seq.size();
    if (n != NP) { X.valid = false; X.F = -std::numeric_limits<double>::infinity(); return; }

    X.kMin = 0;
    for (int t = 1; t <= n; ++t) if (PART[X.seq[t-1]-1].Haz == 1) X.kMin = t;

    double best = -std::numeric_limits<double>::infinity(); int bestK = X.kMin;
    for (int k = X.kMin; k <= n; ++k) {
        double f = 0.0;
        for (int t = 1; t <= k; ++t) f += X.val[t-1] - X.cost[t-1];
        for (int t = k+1; t <= n; ++t) {                          // 式(2-16)
            const int i = X.seq[t-1];
            const double dm = X.dmTrace[(std::size_t)k*NP + (i-1)];
            f += (PART[i-1].Haz == 1) ? PART[i-1].R*R_TIER[DP]
                                      : PART[i-1].R*(1.0-dm)*R_TIER[RC];
        }
        if (f > best) { best = f; bestK = k; }
    }
    X.kStar = bestK; X.F = best; X.valid = true;
}

// ---- 解碼主程序 式(3-2) ----
inline DecodedSolution decodePermutation(const std::vector<int>& chromosome) {
    ++decodeCounter();
    DecodedSolution X;
    if ((int)chromosome.size() != NP) return X;

    State S; S.init();
    X.dmTrace.reserve((std::size_t)(NP+1)*NP);
    for (int i = 1; i <= NP; ++i) X.dmTrace.push_back(S.Dm[i]);

    for (int t = 1; t <= NP; ++t) {
        const std::vector<int> omega = feasibleSet(S);
        if (omega.empty()) break;
        std::array<bool, NP+1> inOmega{}; inOmega.fill(false);
        for (int i : omega) inOmega[i] = true;

        int pick = -1;
        for (int gene : chromosome)                 // 由左至右取第一個可行者
            if (gene >= 1 && gene <= NP && S.inPart[gene] && inOmega[gene]) { pick = gene; break; }
        if (pick < 0) break;

        double c, v, pd;
        stepEvaluate(pick, S, c, v, pd);
        X.seq.push_back(pick); X.cost.push_back(c); X.val.push_back(v); X.pdPart.push_back(pd);

        S.inPart[pick] = false;                      // 式(2-19)
        for (int l = 1; l <= NL; ++l)
            if (S.inLia[l] && (LIA[l-1].e1 == pick || LIA[l-1].e2 == pick)) S.inLia[l] = false;
        for (int i = 1; i <= NP; ++i) X.dmTrace.push_back(S.Dm[i]);
    }
    X.kMax = (int)X.seq.size();
    scanStoppingPoint(X);
    return X;
}

// ---- 狀態指標所需 式(3-13) ----
inline double idealNonHazardRUValue() {
    double v = 0.0;
    for (int i = 1; i <= NP; ++i) if (PART[i-1].Haz == 0) v += PART[i-1].R*R_TIER[RU];
    return v;
}
inline double actualNonHazardRecoveryValue(const DecodedSolution& X) {
    if (!X.valid) return 0.0;
    double v = 0.0;
    for (int t = 1; t <= X.kStar; ++t) { const int i = X.seq[t-1];
        if (PART[i-1].Haz == 0) v += X.val[t-1]; }
    for (int t = X.kStar+1; t <= NP; ++t) { const int i = X.seq[t-1];
        if (PART[i-1].Haz != 0) continue;
        const double dm = X.dmTrace[(std::size_t)X.kStar*NP + (i-1)];
        v += PART[i-1].R*(1.0-dm)*R_TIER[RC]; }
    return v;
}

// ---- 算子評分所需 式(3-7)(3-9) ----
inline std::vector<int> chromosomePositions(const std::vector<int>& c) {
    std::vector<int> pos(NP+1, -1);
    for (int p = 0; p < (int)c.size(); ++p) if (c[p] >= 1 && c[p] <= NP) pos[c[p]] = p;
    return pos;
}
inline std::vector<int> decodedSteps(const DecodedSolution& X) {
    std::vector<int> tau(NP+1, 0);
    for (int t = 1; t <= (int)X.seq.size(); ++t) tau[X.seq[t-1]] = t;
    return tau;
}
inline double damageSourceScore(const DecodedSolution& X, int part) {   // G_i 式(3-7)
    if (!X.valid || part < 1 || part > NP) return 0.0;
    int t = 0;
    for (int s = 1; s <= (int)X.seq.size(); ++s) if (X.seq[s-1] == part) { t = s; break; }
    if (t <= 0) return 0.0;
    double sc = 0.0;
    const std::size_t b = (std::size_t)(t-1)*NP, a = (std::size_t)t*NP;
    for (int j = 1; j <= NP; ++j) { const double d = X.dmTrace[a+(j-1)] - X.dmTrace[b+(j-1)];
        if (d > 0.0) sc += d; }
    return sc;
}
inline double valueErosionScore(const DecodedSolution& X, int part) {   // VE_i 式(3-9)
    if (!X.valid || part < 1 || part > NP || PART[part-1].Haz != 0) return 0.0;
    int t = 0;
    for (int s = 1; s <= (int)X.seq.size(); ++s) if (X.seq[s-1] == part) { t = s; break; }
    if (t <= 0) return 0.0;
    const double dm = X.dmTrace[(std::size_t)(t-1)*NP + (part-1)];
    return PART[part-1].R * (1.0 - X.pdPart[t-1]) * dm * (R_TIER[RU] - R_TIER[RM]);
}

} // namespace flsolver
#endif