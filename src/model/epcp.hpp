#ifndef DPA_EPCP_HPP
#define DPA_EPCP_HPP
// =============================================================================
//  src/model/epcp.hpp — DPA-SDSP 模型：EPCP 解碼與終止點掃描
//
//  論文對應
//    第 2.2 節  數學模型，公式 (1)–(20)
//    第 2.3 節  期望回收利潤計算程序（EPCP），圖 2
//    第 3.1 節  演算法 1　可行性判斷解碼與終止點掃描
//
//  介面
//    decode(S_pri)          演算法 1：零件優先排列 S^pri → 拆卸序列 S、最佳終止點 k⋆、
//                           適應值 F(S) = f(S, k⋆)。每呼叫一次即為一次評估（論文第 3 節）。
//    profitAtStop(X, k)     給定終止點 k 之 f(S, k)（公式 (1)、(4)），用於 4.5.1 節以完整
//                           模型評估「忽略損傷傳遞」所得之計畫。
//    decodeReference(S_pri) 逐式直譯之參考實作（未使用位元運算），僅供驗證：
//                           tests/verify_decoder.cpp 檢查兩者結果逐位元相同。
//
//  兩個實作之浮點運算順序完全相同；decode() 只以 64 位元遮罩加速集合運算
//  （n、|L|、|𝒪| ≤ 64）。幾何與拓樸表於第一次解碼時快取；φ_l⁰、π_l、δ_i⁰、R_i、
//  τ、w、r 每次即時讀取，因此 4.5 節之情境分析可直接修改這些參數。
// =============================================================================
#include "case_select.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <vector>
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif

namespace dpa {
using namespace dpa::data;

static_assert(NP <= 64 && NL <= 64 && NO <= 64, "bitmask decoder requires n, |L|, |O| <= 64");

// -----------------------------------------------------------------------------
//  解碼結果（第 3.1 節）。陣列索引 t 為 0-based：v[t-1] 即論文之 v_{S(t)}(t)。
// -----------------------------------------------------------------------------
struct DecodedSolution {
    std::vector<int>    seq;      // 拆卸序列 S = (S(1), …, S(n))
    std::vector<double> v;        // v_{S(t)}(t)：期望回收價值，公式 (3)
    std::vector<double> c;        // c_{S(t)}(t)：期望拆卸成本，公式 (2)
    std::vector<double> beta;     // β_{S(t)}(t)：零件 S(t) 之破壞性拆卸機率，公式 (8)
    std::vector<double> delta;    // δ_i(t)：delta[(t-1)·n + (i-1)]，t = 1, …, n+1，公式 (10)、(17)
    int    kMin  = 0;             // k_min(S)，公式 (20)
    int    kStar = 0;             // 最佳終止點 k⋆
    double F     = -std::numeric_limits<double>::infinity();   // F(S) = f(S, k⋆)，公式 (1)
    bool   valid = false;         // 序列涵蓋全部 n 個零件（由性質 2 保證）
};

// -----------------------------------------------------------------------------
//  演算法 1 第 12–14 行：終止點掃描（公式 (1)、(4)、(20)）
//  k 由 k_min(S) 掃到 n，取 f(S, k) 最大者；並列時取最小之 k（嚴格 >）。
// -----------------------------------------------------------------------------
inline double profitAtStop(const DecodedSolution& X, int k) {           // f(S, k)，公式 (1)
    const int n = (int)X.seq.size();
    if (n != NP || k < 0 || k > n) return -std::numeric_limits<double>::infinity();
    double f = 0.0;
    for (int t = 1; t <= k; ++t) f += X.v[t-1] - X.c[t-1];                 // Σ_{t≤k} [v − c]
    for (int t = k + 1; t <= n; ++t) {                                      // Σ_{t>k} v̄_{S(t)}(k)，公式 (4)
        const int i = X.seq[t-1];
        const double dm = X.delta[(std::size_t)k * NP + (i-1)];              // δ_i(k+1)
        f += (PART[i-1].Haz == 1) ? PART[i-1].R * R_TIER[DP]
                                  : PART[i-1].R * (1.0 - dm) * R_TIER[RC];
    }
    return f;
}

inline void scanStoppingPoints(DecodedSolution& X) {
    const int n = (int)X.seq.size();
    if (n != NP) { X.valid = false; X.F = -std::numeric_limits<double>::infinity(); return; }
    X.kMin = 0;                                                             // 公式 (20)
    for (int t = 1; t <= n; ++t) if (PART[X.seq[t-1]-1].Haz == 1) X.kMin = t;
    double best = -std::numeric_limits<double>::infinity();
    int bk = X.kMin;
    for (int k = X.kMin; k <= n; ++k) {                                     // k ∈ K(S)
        double f = 0.0;
        for (int t = 1; t <= k; ++t) f += X.v[t-1] - X.c[t-1];
        for (int t = k + 1; t <= n; ++t) {
            const int i = X.seq[t-1];
            const double dm = X.delta[(std::size_t)k * NP + (i-1)];
            f += (PART[i-1].Haz == 1) ? PART[i-1].R * R_TIER[DP]
                                      : PART[i-1].R * (1.0 - dm) * R_TIER[RC];
        }
        if (f > best) { best = f; bk = k; }                                 // 並列取第一個（最小 k）
    }
    X.kStar = bk; X.F = best; X.valid = true;
}

// =============================================================================
//  decode() — 演算法 1（位元遮罩實作）
// =============================================================================
namespace bits {
inline std::uint64_t bitOf(int idx1) { return std::uint64_t(1) << (idx1 - 1); }   // 1-based → bit
inline int popLowest(std::uint64_t& m) {                                         // 回傳 1-based index
#if defined(_MSC_VER) && !defined(__clang__)
    unsigned long idx; _BitScanForward64(&idx, m); m &= m - 1; return int(idx) + 1;
#else
    const int idx = __builtin_ctzll(m); m &= m - 1; return idx + 1;
#endif
}

// 干涉與拓樸表（只依幾何資料，第一次解碼時建立）
struct Tables {
    std::array<std::array<std::uint64_t, NP+1>, ND> blkP{};   // Γ^P：阻擋零件 i 沿方向 d 移出之零件集合
    std::array<std::array<std::uint64_t, NL+1>, ND> blkN{};   // Γ^N：阻擋 liaison l 沿 d 非破壞拆卸之零件（不含 E(l)）
    std::array<std::array<std::uint64_t, NL+1>, ND> blkD{};   // Γ^D：阻擋 liaison l 沿 d 破壞拆卸之零件（不含 E(l)）
    std::array<int, NO+1> opLiaCnt{};
    std::array<std::array<int, NL>, NO+1> opLias{};           // L_o：依資料表順序
    std::array<std::uint64_t, NO+1> opLiaMask{};              // L_o 之遮罩
    std::array<std::uint64_t, NP+1> partLiaMask{};            // 與零件 i 相連之 liaison
    std::array<int, NL+1> liaOp{};                            // o(l)
    std::uint64_t allParts = 0, allLias = 0;

    void build() {
        *this = Tables{};
        for (int i = 1; i <= NP; ++i) allParts |= bitOf(i);
        for (int l = 1; l <= NL; ++l) allLias  |= bitOf(l);
        for (int d = 0; d < ND; ++d)
            for (int i = 1; i <= NP; ++i)
                for (int j = 1; j <= NP; ++j)
                    if (j != i && SMP[d][i-1][j-1] != 0) blkP[d][i] |= bitOf(j);
        const auto& MN = SMN(); const auto& MD = SMD();
        for (int l = 1; l <= NL; ++l) {
            const auto& li = LIA[l-1];
            const std::uint64_t ex = ~(bitOf(li.e1) | bitOf(li.e2));
            for (int d = 0; d < ND; ++d) {
                std::uint64_t mn = 0, md = 0;
                for (int j = 1; j <= NP; ++j) {
                    if (MN[d][l-1][j-1] != 0) mn |= bitOf(j);
                    if (MD[d][l-1][j-1] != 0) md |= bitOf(j);
                }
                blkN[d][l] = mn & ex;
                blkD[d][l] = md & ex;
            }
        }
        for (const auto& li : LIA) {
            const int o = li.op, l = li.id;
            liaOp[l] = o;
            opLias[o][opLiaCnt[o]++] = l;
            opLiaMask[o] |= bitOf(l);
            partLiaMask[li.e1] |= bitOf(l);
            partLiaMask[li.e2] |= bitOf(l);
        }
    }
};

inline const Tables& tables(bool rebuild = false) {
    static Tables T = [] { Tables t; t.build(); return t; }();
    if (rebuild) T.build();          // 只在單執行緒、無解碼進行中時呼叫
    return T;
}

// 公式 (12)：μ_i(t) = 1 ⇔ 至少一個方向不受在場零件阻擋
inline bool canMoveOut(const Tables& T, int i, std::uint64_t inP) {
    for (int d = 0; d < ND; ++d) if ((T.blkP[d][i] & inP) == 0) return true;
    return false;
}
// 公式 (13)：回傳 χ_l^N(t)（0 = 非破壞性拆卸可行）
inline int chiN(const Tables& T, int l, std::uint64_t inP) {
    const auto& li = LIA[l-1];
    if (li.I_N == 0) return 1;                                   // ν_l = 0
    for (int d = 0; d < ND; ++d) {
        if (!(li.DN & (1u << d))) continue;                      // d ∈ D_l^N
        if ((T.blkN[d][l] & inP) == 0) return 0;
    }
    return 1;
}
// 公式 (14)：回傳 χ_l^D(t)（0 = 破壞性拆卸可行）
inline int chiD(const Tables& T, int l, std::uint64_t inP) {
    const auto& li = LIA[l-1];
    for (int d = 0; d < ND; ++d) {
        if (!(li.DD & (1u << d))) continue;                      // d ∈ D_l^D
        if ((T.blkD[d][l] & inP) == 0) return 0;
    }
    return 1;
}
// 𝒪_i(t)：含與零件 i 相連之有效 liaison 之作業
inline std::uint64_t opsOfPart(const Tables& T, int i, std::uint64_t inL) {
    std::uint64_t m = T.partLiaMask[i] & inL, ops = 0;
    while (m) { const int l = popLowest(m); ops |= bitOf(T.liaOp[l]); }
    return ops;
}
} // namespace bits

inline const bits::Tables& decoderTables(bool rebuild = false) { return bits::tables(rebuild); }

inline DecodedSolution decode(const std::vector<int>& Spri) {
    using namespace bits;
    DecodedSolution X;
    if ((int)Spri.size() != NP) return X;
    const Tables& T = tables();

    // 演算法 1 第 1 行：P(1) ← P、L(1) ← L、δ_i(1) ← δ_i⁰（公式 (17)）
    std::uint64_t inP = T.allParts, inL = T.allLias;
    std::array<double, NP+1> delta{};
    for (int i = 1; i <= NP; ++i) delta[i] = PART[i-1].Dm0;

    X.seq.reserve(NP); X.c.reserve(NP); X.v.reserve(NP); X.beta.reserve(NP);
    X.delta.reserve((std::size_t)(NP + 1) * NP);
    for (int i = 1; i <= NP; ++i) X.delta.push_back(delta[i]);

    std::array<double, NP+1> keep{}, pnArr{};
    std::array<double, NO+1> betaOp{};
    std::array<int, NO> opList{};
    std::array<int, NL> lias{};

    for (int t = 1; t <= NP; ++t) {                                      // 演算法 1 第 2 行
        // χ_o^D(t) = 1 之作業（公式 (14)、(15)）
        std::uint64_t blockedOps = 0;
        for (int o = 1; o <= NO; ++o) {
            std::uint64_t act = T.opLiaMask[o] & inL;
            while (act) {
                const int l = popLowest(act);
                if (chiD(T, l, inP)) { blockedOps |= bitOf(o); break; }
            }
        }
        // 演算法 1 第 3–8 行：由左至右取第一個 S^pri(u) ∈ Ω(t)（公式 (16)、(18)）
        int pick = -1;
        for (int g : Spri) {
            if (g < 1 || g > NP || !(inP & bitOf(g))) continue;          // 已拆除
            if (!canMoveOut(T, g, inP)) continue;                        // 公式 (12)
            if (opsOfPart(T, g, inL) & blockedOps) continue;             // 公式 (15)、(16)
            pick = g; break;
        }
        if (pick < 0) break;                                             // 由性質 2，不會發生

        // 演算法 1 第 9 行：EPCP 計算 c、v，並更新 δ
        const std::uint64_t opsMask = opsOfPart(T, pick, inL);           // 𝒪_{S(t)}(t)
        int nOps = 0;
        { std::uint64_t m = opsMask; while (m) opList[nOps++] = popLowest(m); }

        double cost = tBase(pick);                                       // τ_i^b
        double prodNoDestr = 1.0;
        for (int m = 0; m < nOps; ++m) {
            const int o = opList[m];
            int nL = 0;                                                  // L_o(t)
            for (int k = 0; k < T.opLiaCnt[o]; ++k) { const int l = T.opLias[o][k]; if (inL & bitOf(l)) lias[nL++] = l; }
            int chiNo = 0;                                               // χ_o^N(t)，公式 (15)
            for (int k = 0; k < nL; ++k) chiNo = std::max(chiNo, chiN(T, lias[k], inP));
            double phiO = 0.0;                                           // φ_o(t)，公式 (5)、(6)
            if (chiNo == 0) {
                double ps = 1.0;
                for (int k = 0; k < nL; ++k) {
                    const auto& li = LIA[lias[k]-1];
                    const double phiL = 1.0 - (1.0 - li.Fl0) * (1.0 - delta[li.e1]) * (1.0 - delta[li.e2]);
                    ps *= (1.0 - phiL);
                }
                phiO = 1.0 - ps;
            }
            const double betaO = chiNo + (1.0 - chiNo) * phiO;           // β_o(t)，公式 (7)
            betaOp[m] = betaO;
            prodNoDestr *= (1.0 - betaO);
            const auto& op = OPER[o-1];
            cost += (chiNo == 0) ? (op.tND + phiO * op.tD) : op.tD;      // 公式 (2) 括號內
        }
        cost *= Wb;                                                      // c_i(t)，公式 (2)
        const double betaPart = 1.0 - prodNoDestr;                       // β_i(t)，公式 (8)

        // 損傷傳遞：ω_{o,j}(t)（公式 (9)）
        keep.fill(1.0);                                                  // keep[j] = Π_o [1 − ω_{o,j}(t)]
        for (int m = 0; m < nOps; ++m) {
            const int o = opList[m];
            std::uint64_t touched = 0;
            for (int k = 0; k < T.opLiaCnt[o]; ++k) {
                const int l = T.opLias[o][k];
                if (!(inL & bitOf(l))) continue;
                const auto& li = LIA[l-1];
                for (int j : {li.e1, li.e2}) {
                    if (j == pick || !(inP & bitOf(j))) continue;        // j ∈ P(t+1)
                    if (!(touched & bitOf(j))) { touched |= bitOf(j); pnArr[j] = 1.0; }
                    pnArr[j] *= (1.0 - li.pi);                           // Π (1 − π_l)，j ∈ E(l)
                }
            }
            while (touched) {
                const int j = popLowest(touched);
                keep[j] *= (1.0 - betaOp[m] * (1.0 - pnArr[j]));
            }
        }

        const auto& p = PART[pick-1];                                    // v_i(t)，公式 (3)
        double val;
        if (p.Haz == 1) val = p.R * R_TIER[DP];
        else {
            const double dm = delta[pick];
            val = p.R * ( betaPart * R_TIER[RC]
                        + (1.0 - betaPart) * ((1.0 - dm) * R_TIER[RU] + dm * R_TIER[RM]) );
        }
        for (int j = 1; j <= NP; ++j)                                    // δ_j(t+1)，公式 (10)
            if ((inP & bitOf(j)) && j != pick && keep[j] < 1.0)
                delta[j] = 1.0 - (1.0 - delta[j]) * keep[j];

        X.seq.push_back(pick); X.c.push_back(cost); X.v.push_back(val); X.beta.push_back(betaPart);

        // 演算法 1 第 10 行：P(t+1)、L(t+1)（公式 (19)）
        std::uint64_t doneLias = 0;
        for (int m = 0; m < nOps; ++m) doneLias |= T.opLiaMask[opList[m]];
        inP &= ~bitOf(pick);
        inL &= ~(T.partLiaMask[pick] | doneLias);
        for (int i = 1; i <= NP; ++i) X.delta.push_back(delta[i]);
    }
    scanStoppingPoints(X);                                               // 演算法 1 第 12–15 行
    return X;
}

// =============================================================================
//  decodeReference() — 逐式直譯之參考實作（僅供驗證，結果與 decode() 逐位元相同）
// =============================================================================
namespace reference {
struct State {
    std::array<bool, NP+1>   inPart{};     // P(t)
    std::array<bool, NL+1>   inLia{};      // L(t)
    std::array<double, NP+1> delta{};      // δ_i(t)
    void init() {
        inPart.fill(false); inLia.fill(false); delta.fill(0.0);
        for (int i = 1; i <= NP; ++i) { inPart[i] = true; delta[i] = PART[i-1].Dm0; }
        for (int l = 1; l <= NL; ++l) inLia[l] = true;
    }
};
inline bool mu(int i, const State& S) {                                  // 公式 (12)
    for (int d = 0; d < ND; ++d) {
        int s = 0;
        for (int j = 1; j <= NP; ++j) if (j != i && S.inPart[j]) s += SMP[d][i-1][j-1];
        if (s == 0) return true;
    }
    return false;
}
inline int chiN(int l, const State& S) {                                 // 公式 (13)
    const auto& li = LIA[l-1];
    if (li.I_N == 0) return 1;
    for (int d = 0; d < ND; ++d) {
        if (!(li.DN & (1u << d))) continue;
        int s = 0;
        for (int j = 1; j <= NP; ++j) if (S.inPart[j] && j != li.e1 && j != li.e2) s += SMN()[d][l-1][j-1];
        if (s == 0) return 0;
    }
    return 1;
}
inline int chiD(int l, const State& S) {                                 // 公式 (14)
    const auto& li = LIA[l-1];
    for (int d = 0; d < ND; ++d) {
        if (!(li.DD & (1u << d))) continue;
        int s = 0;
        for (int j = 1; j <= NP; ++j) if (S.inPart[j] && j != li.e1 && j != li.e2) s += SMD()[d][l-1][j-1];
        if (s == 0) return 0;
    }
    return 1;
}
inline std::vector<int> L_o(int o, const State& S) {                     // L_o(t)
    std::vector<int> ls;
    for (const auto& l : LIA) if (S.inLia[l.id] && l.op == o) ls.push_back(l.id);
    return ls;
}
inline std::vector<int> O_i(int i, const State& S) {                     // 𝒪_i(t)
    std::array<bool, NO+1> seen{};
    for (const auto& l : LIA) if (S.inLia[l.id] && (l.e1 == i || l.e2 == i)) seen[l.op] = true;
    std::vector<int> ops;
    for (int o = 1; o <= NO; ++o) if (seen[o]) ops.push_back(o);
    return ops;
}
inline int chiNo(int o, const State& S) { int x = 0; for (int l : L_o(o, S)) x = std::max(x, chiN(l, S)); return x; }  // 公式 (15)
inline int chiDo(int o, const State& S) { int x = 0; for (int l : L_o(o, S)) x = std::max(x, chiD(l, S)); return x; }  // 公式 (15)
inline double phiO(int o, const State& S) {                              // 公式 (5)、(6)
    double ps = 1.0;
    for (int l : L_o(o, S)) {
        const auto& li = LIA[l-1];
        const double phiL = 1.0 - (1.0 - li.Fl0) * (1.0 - S.delta[li.e1]) * (1.0 - S.delta[li.e2]);
        ps *= (1.0 - phiL);
    }
    return 1.0 - ps;
}
inline std::vector<int> Omega(const State& S) {                          // 公式 (16)
    std::vector<int> om;
    for (int i = 1; i <= NP; ++i) {
        if (!S.inPart[i] || !mu(i, S)) continue;
        bool ok = true;
        for (int o : O_i(i, S)) if (chiDo(o, S) != 0) { ok = false; break; }
        if (ok) om.push_back(i);
    }
    return om;
}
inline void epcpStep(int i, State& S, double& outC, double& outV, double& outBeta) {
    const auto ops = O_i(i, S);
    double cost = tBase(i);
    double prodNoDestr = 1.0;
    std::vector<double> betaOp(ops.size(), 0.0);
    for (std::size_t m = 0; m < ops.size(); ++m) {
        const int o = ops[m];
        const int xN = chiNo(o, S);
        const double ph = (xN == 0) ? phiO(o, S) : 0.0;
        const double b = xN + (1.0 - xN) * ph;                           // 公式 (7)
        betaOp[m] = b;
        prodNoDestr *= (1.0 - b);
        cost += (xN == 0) ? (OPER[o-1].tND + ph * OPER[o-1].tD) : OPER[o-1].tD;
    }
    cost *= Wb;                                                          // 公式 (2)
    const double betaPart = 1.0 - prodNoDestr;                           // 公式 (8)
    std::array<double, NP+1> keep{}; keep.fill(1.0);
    for (std::size_t m = 0; m < ops.size(); ++m) {                       // 公式 (9)
        std::map<int, std::vector<int>> byJ;
        for (int l : L_o(ops[m], S))
            for (int j : {LIA[l-1].e1, LIA[l-1].e2})
                if (j != i && S.inPart[j]) byJ[j].push_back(l);
        for (const auto& kv : byJ) {
            double pn = 1.0;
            for (int l : kv.second) pn *= (1.0 - LIA[l-1].pi);
            keep[kv.first] *= (1.0 - betaOp[m] * (1.0 - pn));
        }
    }
    const auto& p = PART[i-1];                                           // 公式 (3)
    double val;
    if (p.Haz == 1) val = p.R * R_TIER[DP];
    else {
        const double dm = S.delta[i];
        val = p.R * ( betaPart * R_TIER[RC] + (1.0 - betaPart) * ((1.0 - dm) * R_TIER[RU] + dm * R_TIER[RM]) );
    }
    for (int j = 1; j <= NP; ++j)                                        // 公式 (10)
        if (S.inPart[j] && j != i && keep[j] < 1.0) S.delta[j] = 1.0 - (1.0 - S.delta[j]) * keep[j];
    outC = cost; outV = val; outBeta = betaPart;
}
} // namespace reference

inline DecodedSolution decodeReference(const std::vector<int>& Spri) {
    using namespace reference;
    DecodedSolution X;
    if ((int)Spri.size() != NP) return X;
    State S; S.init();                                                   // 公式 (17)
    X.delta.reserve((std::size_t)(NP + 1) * NP);
    for (int i = 1; i <= NP; ++i) X.delta.push_back(S.delta[i]);
    for (int t = 1; t <= NP; ++t) {
        const auto om = Omega(S);                                        // Ω(t)
        if (om.empty()) break;
        std::array<bool, NP+1> inOm{};
        for (int i : om) inOm[i] = true;
        int pick = -1;
        for (int g : Spri) if (g >= 1 && g <= NP && S.inPart[g] && inOm[g]) { pick = g; break; }   // 公式 (18)
        if (pick < 0) break;
        const auto ops = O_i(pick, S);
        double cc, vv, bb;
        epcpStep(pick, S, cc, vv, bb);
        X.seq.push_back(pick); X.c.push_back(cc); X.v.push_back(vv); X.beta.push_back(bb);
        std::array<bool, NO+1> done{};                                   // 公式 (19)
        for (int o : ops) done[o] = true;
        S.inPart[pick] = false;
        for (int l = 1; l <= NL; ++l)
            if (S.inLia[l] && (LIA[l-1].e1 == pick || LIA[l-1].e2 == pick || done[LIA[l-1].op])) S.inLia[l] = false;
        for (int i = 1; i <= NP; ++i) X.delta.push_back(S.delta[i]);
    }
    scanStoppingPoints(X);
    return X;
}

} // namespace dpa
#endif
