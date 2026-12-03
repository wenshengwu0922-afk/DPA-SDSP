#ifndef DPA_EPCP_HPP
#define DPA_EPCP_HPP
// =============================================================================
//  src/model/epcp.hpp — DPA-SDSP model: EPCP decoding and stopping-point scan
//
//  Correspondence with the paper
//    Section 3.1  mathematical model, Eqs. (1)–(20)
//    Section 3.2  expected recovery profit computation procedure (EPCP), Fig. 2
//    Section 4.1  Algorithm 1, feasibility-based decoding and stopping-point scan
//
//  Interface
//    decode(S_pri)          Algorithm 1: component priority list S^pri -> disassembly sequence S, best stopping point k⋆,
//                           fitness F(S) = f(S, k⋆). Each call counts as one evaluation (Section 4).
//    profitAtStop(X, k)     f(S, k) for a given stopping point k (Eqs. (1), (4)); used in Section 5.5.1 to evaluate, with the full
//                           model, the plan obtained when damage propagation is ignored.
//    decodeReference(S_pri) literal equation-by-equation reference implementation (no bit operations), for verification only:
//                           tests/verify_decoder.cpp checks that both give bit-identical results.
//
//  Both implementations use exactly the same order of floating-point operations; decode() only uses 64-bit masks to speed up set operations
//  (n, |L|, |𝒪| <= 64). Geometry and topology tables are cached at the first decoding; φ_l⁰, π_l, δ_i⁰, R_i,
//  τ, w, r are read on every call, so the scenario analysis of Section 5.5 can modify these parameters directly.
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
//  Decoding result (Section 4.1). Arrays are indexed by t, 0-based: v[t-1] is v_{S(t)}(t) in the paper.
// -----------------------------------------------------------------------------
struct DecodedSolution {
    std::vector<int>    seq;      // disassembly sequence S = (S(1), …, S(n))
    std::vector<double> v;        // v_{S(t)}(t): expected recovery value, Eq. (3)
    std::vector<double> c;        // c_{S(t)}(t): expected disassembly cost, Eq. (2)
    std::vector<double> beta;     // β_{S(t)}(t): destructive disassembly probability of component S(t), Eq. (8)
    std::vector<double> delta;    // δ_i(t): delta[(t-1)·n + (i-1)], t = 1, …, n+1, Eqs. (10), (17)
    int    kMin  = 0;             // k_min(S), Eq. (20)
    int    kStar = 0;             // best stopping point k⋆
    double F     = -std::numeric_limits<double>::infinity();   // F(S) = f(S, k⋆), Eq. (1)
    bool   valid = false;         // the sequence covers all n components (guaranteed by Property 2)
};

// -----------------------------------------------------------------------------
//  Algorithm 1, lines 12–14: stopping-point scan (Eqs. (1), (4), (20))
//  k is scanned from k_min(S) to n and the k with the largest f(S, k) is taken; ties go to the smallest k (strict >).
// -----------------------------------------------------------------------------
inline double profitAtStop(const DecodedSolution& X, int k) {           // f(S, k), Eq. (1)
    const int n = (int)X.seq.size();
    if (n != NP || k < 0 || k > n) return -std::numeric_limits<double>::infinity();
    double f = 0.0;
    for (int t = 1; t <= k; ++t) f += X.v[t-1] - X.c[t-1];                 // Σ_{t≤k} [v − c]
    for (int t = k + 1; t <= n; ++t) {                                      // Σ_{t>k} v̄_{S(t)}(k), Eq. (4)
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
    X.kMin = 0;                                                             // Eq. (20)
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
        if (f > best) { best = f; bk = k; }                                 // ties keep the first (smallest k)
    }
    X.kStar = bk; X.F = best; X.valid = true;
}

// =============================================================================
//  decode() — Algorithm 1 (bit-mask implementation)
// =============================================================================
namespace bits {
inline std::uint64_t bitOf(int idx1) { return std::uint64_t(1) << (idx1 - 1); }   // 1-based → bit
inline int popLowest(std::uint64_t& m) {                                         // returns a 1-based index
#if defined(_MSC_VER) && !defined(__clang__)
    unsigned long idx; _BitScanForward64(&idx, m); m &= m - 1; return int(idx) + 1;
#else
    const int idx = __builtin_ctzll(m); m &= m - 1; return idx + 1;
#endif
}

// Interference and topology tables (depend only on geometry; built at the first decoding)
struct Tables {
    std::array<std::array<std::uint64_t, NP+1>, ND> blkP{};   // Γ^P: components blocking the removal of component i along direction d
    std::array<std::array<std::uint64_t, NL+1>, ND> blkN{};   // Γ^N: components blocking non-destructive removal of liaison l along d (excluding E(l))
    std::array<std::array<std::uint64_t, NL+1>, ND> blkD{};   // Γ^D: components blocking destructive removal of liaison l along d (excluding E(l))
    std::array<int, NO+1> opLiaCnt{};
    std::array<std::array<int, NL>, NO+1> opLias{};           // L_o: in data-table order
    std::array<std::uint64_t, NO+1> opLiaMask{};              // mask of L_o
    std::array<std::uint64_t, NP+1> partLiaMask{};            // liaisons connected to component i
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
    if (rebuild) T.build();          // call only single-threaded, with no decoding in progress
    return T;
}

// Eq. (12): μ_i(t) = 1 ⇔ at least one direction is not blocked by present components
inline bool canMoveOut(const Tables& T, int i, std::uint64_t inP) {
    for (int d = 0; d < ND; ++d) if ((T.blkP[d][i] & inP) == 0) return true;
    return false;
}
// Eq. (13): returns χ_l^N(t) (0 = non-destructive disassembly feasible)
inline int chiN(const Tables& T, int l, std::uint64_t inP) {
    const auto& li = LIA[l-1];
    if (li.I_N == 0) return 1;                                   // ν_l = 0
    for (int d = 0; d < ND; ++d) {
        if (!(li.DN & (1u << d))) continue;                      // d ∈ D_l^N
        if ((T.blkN[d][l] & inP) == 0) return 0;
    }
    return 1;
}
// Eq. (14): returns χ_l^D(t) (0 = destructive disassembly feasible)
inline int chiD(const Tables& T, int l, std::uint64_t inP) {
    const auto& li = LIA[l-1];
    for (int d = 0; d < ND; ++d) {
        if (!(li.DD & (1u << d))) continue;                      // d ∈ D_l^D
        if ((T.blkD[d][l] & inP) == 0) return 0;
    }
    return 1;
}
// 𝒪_i(t): operations that contain a valid liaison connected to component i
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

    // Algorithm 1, line 1: P(1) <- P, L(1) <- L, δ_i(1) <- δ_i⁰ (Eq. (17))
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

    for (int t = 1; t <= NP; ++t) {                                      // Algorithm 1, line 2
        // operations with χ_o^D(t) = 1 (Eqs. (14), (15))
        std::uint64_t blockedOps = 0;
        for (int o = 1; o <= NO; ++o) {
            std::uint64_t act = T.opLiaMask[o] & inL;
            while (act) {
                const int l = popLowest(act);
                if (chiD(T, l, inP)) { blockedOps |= bitOf(o); break; }
            }
        }
        // Algorithm 1, lines 3–8: take the first S^pri(u) ∈ Ω(t) from left to right (Eqs. (16), (18))
        int pick = -1;
        for (int g : Spri) {
            if (g < 1 || g > NP || !(inP & bitOf(g))) continue;          // already removed
            if (!canMoveOut(T, g, inP)) continue;                        // Eq. (12)
            if (opsOfPart(T, g, inL) & blockedOps) continue;             // Eqs. (15), (16)
            pick = g; break;
        }
        if (pick < 0) break;                                             // cannot happen by Property 2

        // Algorithm 1, line 9: EPCP computes c, v and updates δ
        const std::uint64_t opsMask = opsOfPart(T, pick, inL);           // 𝒪_{S(t)}(t)
        int nOps = 0;
        { std::uint64_t m = opsMask; while (m) opList[nOps++] = popLowest(m); }

        double cost = tBase(pick);                                       // τ_i^b
        double prodNoDestr = 1.0;
        for (int m = 0; m < nOps; ++m) {
            const int o = opList[m];
            int nL = 0;                                                  // L_o(t)
            for (int k = 0; k < T.opLiaCnt[o]; ++k) { const int l = T.opLias[o][k]; if (inL & bitOf(l)) lias[nL++] = l; }
            int chiNo = 0;                                               // χ_o^N(t), Eq. (15)
            for (int k = 0; k < nL; ++k) chiNo = std::max(chiNo, chiN(T, lias[k], inP));
            double phiO = 0.0;                                           // φ_o(t), Eqs. (5), (6)
            if (chiNo == 0) {
                double ps = 1.0;
                for (int k = 0; k < nL; ++k) {
                    const auto& li = LIA[lias[k]-1];
                    const double phiL = 1.0 - (1.0 - li.Fl0) * (1.0 - delta[li.e1]) * (1.0 - delta[li.e2]);
                    ps *= (1.0 - phiL);
                }
                phiO = 1.0 - ps;
            }
            const double betaO = chiNo + (1.0 - chiNo) * phiO;           // β_o(t), Eq. (7)
            betaOp[m] = betaO;
            prodNoDestr *= (1.0 - betaO);
            const auto& op = OPER[o-1];
            cost += (chiNo == 0) ? (op.tND + phiO * op.tD) : op.tD;      // bracketed term of Eq. (2)
        }
        cost *= Wb;                                                      // c_i(t), Eq. (2)
        const double betaPart = 1.0 - prodNoDestr;                       // β_i(t), Eq. (8)

        // damage propagation: ω_{o,j}(t) (Eq. (9))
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
                    pnArr[j] *= (1.0 - li.pi);                           // Π (1 − π_l), j ∈ E(l)
                }
            }
            while (touched) {
                const int j = popLowest(touched);
                keep[j] *= (1.0 - betaOp[m] * (1.0 - pnArr[j]));
            }
        }

        const auto& p = PART[pick-1];                                    // v_i(t), Eq. (3)
        double val;
        if (p.Haz == 1) val = p.R * R_TIER[DP];
        else {
            const double dm = delta[pick];
            val = p.R * ( betaPart * R_TIER[RC]
                        + (1.0 - betaPart) * ((1.0 - dm) * R_TIER[RU] + dm * R_TIER[RM]) );
        }
        for (int j = 1; j <= NP; ++j)                                    // δ_j(t+1), Eq. (10)
            if ((inP & bitOf(j)) && j != pick && keep[j] < 1.0)
                delta[j] = 1.0 - (1.0 - delta[j]) * keep[j];

        X.seq.push_back(pick); X.c.push_back(cost); X.v.push_back(val); X.beta.push_back(betaPart);

        // Algorithm 1, line 10: P(t+1), L(t+1) (Eq. (19))
        std::uint64_t doneLias = 0;
        for (int m = 0; m < nOps; ++m) doneLias |= T.opLiaMask[opList[m]];
        inP &= ~bitOf(pick);
        inL &= ~(T.partLiaMask[pick] | doneLias);
        for (int i = 1; i <= NP; ++i) X.delta.push_back(delta[i]);
    }
    scanStoppingPoints(X);                                               // Algorithm 1, lines 12–15
    return X;
}

// =============================================================================
//  decodeReference() — literal reference implementation (verification only; bit-identical to decode())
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
inline bool mu(int i, const State& S) {                                  // Eq. (12)
    for (int d = 0; d < ND; ++d) {
        int s = 0;
        for (int j = 1; j <= NP; ++j) if (j != i && S.inPart[j]) s += SMP[d][i-1][j-1];
        if (s == 0) return true;
    }
    return false;
}
inline int chiN(int l, const State& S) {                                 // Eq. (13)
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
inline int chiD(int l, const State& S) {                                 // Eq. (14)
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
inline int chiNo(int o, const State& S) { int x = 0; for (int l : L_o(o, S)) x = std::max(x, chiN(l, S)); return x; }  // Eq. (15)
inline int chiDo(int o, const State& S) { int x = 0; for (int l : L_o(o, S)) x = std::max(x, chiD(l, S)); return x; }  // Eq. (15)
inline double phiO(int o, const State& S) {                              // Eqs. (5), (6)
    double ps = 1.0;
    for (int l : L_o(o, S)) {
        const auto& li = LIA[l-1];
        const double phiL = 1.0 - (1.0 - li.Fl0) * (1.0 - S.delta[li.e1]) * (1.0 - S.delta[li.e2]);
        ps *= (1.0 - phiL);
    }
    return 1.0 - ps;
}
inline std::vector<int> Omega(const State& S) {                          // Eq. (16)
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
        const double b = xN + (1.0 - xN) * ph;                           // Eq. (7)
        betaOp[m] = b;
        prodNoDestr *= (1.0 - b);
        cost += (xN == 0) ? (OPER[o-1].tND + ph * OPER[o-1].tD) : OPER[o-1].tD;
    }
    cost *= Wb;                                                          // Eq. (2)
    const double betaPart = 1.0 - prodNoDestr;                           // Eq. (8)
    std::array<double, NP+1> keep{}; keep.fill(1.0);
    for (std::size_t m = 0; m < ops.size(); ++m) {                       // Eq. (9)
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
    const auto& p = PART[i-1];                                           // Eq. (3)
    double val;
    if (p.Haz == 1) val = p.R * R_TIER[DP];
    else {
        const double dm = S.delta[i];
        val = p.R * ( betaPart * R_TIER[RC] + (1.0 - betaPart) * ((1.0 - dm) * R_TIER[RU] + dm * R_TIER[RM]) );
    }
    for (int j = 1; j <= NP; ++j)                                        // Eq. (10)
        if (S.inPart[j] && j != i && keep[j] < 1.0) S.delta[j] = 1.0 - (1.0 - S.delta[j]) * keep[j];
    outC = cost; outV = val; outBeta = betaPart;
}
} // namespace reference

inline DecodedSolution decodeReference(const std::vector<int>& Spri) {
    using namespace reference;
    DecodedSolution X;
    if ((int)Spri.size() != NP) return X;
    State S; S.init();                                                   // Eq. (17)
    X.delta.reserve((std::size_t)(NP + 1) * NP);
    for (int i = 1; i <= NP; ++i) X.delta.push_back(S.delta[i]);
    for (int t = 1; t <= NP; ++t) {
        const auto om = Omega(S);                                        // Ω(t)
        if (om.empty()) break;
        std::array<bool, NP+1> inOm{};
        for (int i : om) inOm[i] = true;
        int pick = -1;
        for (int g : Spri) if (g >= 1 && g <= NP && S.inPart[g] && inOm[g]) { pick = g; break; }   // Eq. (18)
        if (pick < 0) break;
        const auto ops = O_i(pick, S);
        double cc, vv, bb;
        epcpStep(pick, S, cc, vv, bb);
        X.seq.push_back(pick); X.c.push_back(cc); X.v.push_back(vv); X.beta.push_back(bb);
        std::array<bool, NO+1> done{};                                   // Eq. (19)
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
