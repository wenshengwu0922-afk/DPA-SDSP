#ifndef DMACO_CORE_HPP
#define DMACO_CORE_HPP
// ============================================================================
//  DMACO baseline core — adapted to the desk-fan selective DSP
//  Reference: Chao B., Zhang C., Guo H. et al. (2025), Modeling and optimization of
//  destructive disassembly line balancing problem considering multiple failures,
//  Journal of Cleaner Production 521, 146210.
//
//  問題 / decoder / fitness：完全沿用 deskfan_decoder.hpp（max F，含 k* 掃描）
//  終止條件：decode 次數預算（每隻螞蟻建構完成 = 1 次 decode），N_ant = 100、NFE = 40000
//
//  保留（原文機制）:
//    - 螞蟻逐步建構：每步候選集合 allow = 目前可拆零件（此處由 decoder 的動態可行性決定）
//    - 混合搜尋機制 式(26)：I1 貪婪 argmax τ^α η^β / I2 費洛蒙輪盤 / I4 完全隨機
//    - r1、r2、r3 線性排程 式(39)–(41)（原文稱 SA operation），進度以 NFE 比例計
//    - 單路徑局部更新 式(29)：每隻螞蟻走完後 τ ← (1−ρ)τ + ρτ0；整代結束後重設回局部更新前
//    - 全域更新 式(31)(32)：所有邊蒸發 (1−γ)，最佳螞蟻路徑加 γ·Δτ
//
//  移除（本問題用不到）:
//    - 拆卸模式 φ 與 2N×2N 雙序列編碼（本問題破壞為機率性結果 Pd，非決策變數）→ 費洛蒙 (N+1)×N
//    - μa 可拆指標與 μ0 門檻（屬模式決策）
//    - 工作站分派 next-fit、節拍時間 CT（單工作站 DSP）
//    - 多目標：外部 Pareto 集 PS、快速非支配排序、PHn 分布費洛蒙、niche（rshare、Q、u、Cmax）
//    - I3（沿 PHn 的輪盤）：與 I2 同為費洛蒙輪盤，併入 I2 → I2 區間 (r1, max(r2,r3)]，I4 區間 (max(r2,r3), 1]
//    - ω2–ω4（其他目標方向權重）；保留 ω1 對應利潤目標 f1（與本問題 F 同性質）
//
//  改寫（需在論文 baseline 段註明）:
//    - 啟發值 η 式(27) 改為本問題可得之靜態零件屬性：
//        η_j = R_j/R_max + (T_max − T_j)/T_max + Haz_j/ΣHaz
//      T_j = τ_j^b + Σ(與 j 相連作業之 t^ND)；危害件對應原文「需求件早拆」項
//    - Δτ = ω · F_best / F_ref（F_ref = 第一代最佳 F，使量級 ~ω，與 τ0 = 1 同尺度）
// ============================================================================
#include "deskfan_decoder.hpp"
#include <vector>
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

namespace dmaco {
using namespace std;
using namespace deskfan;
using namespace deskfansolver;

struct Params {
    int    n_ants = 100;
    size_t max_decode_calls = 40000;
    double alpha = 1.5;
    double beta  = 2.0;
    double rho   = 0.1;    // 局部蒸發
    double gamma = 0.4;    // 全域蒸發
    double omega = 30.0;   // 全域增量權重（原文 ω1）
    double tau0  = 1.0;
    // r 排程 {r^0, r^G}（原文 Table 3）
    double r1_0 = 0.2, r1_G = 0.0;
    double r2_0 = 1.0, r2_G = 0.5;
    double r3_0 = 0.8, r3_G = 0.8;
    double target_f1 = 373.0;  // 到達時間門檻（只記錄，不影響搜尋；不進 key）
    double target_f2 = 373.7;

    string key() const {
        ostringstream os;
        os << "A" << n_ants << "_a" << alpha << "_b" << beta << "_rho" << rho
           << "_g" << gamma << "_w" << omega
           << "_r1_" << r1_0 << "-" << r1_G << "_r2_" << r2_0 << "-" << r2_G
           << "_r3_" << r3_0 << "-" << r3_G << "_B" << max_decode_calls;
        return os.str();
    }
};

struct RunResult {
    double best_fitness = -numeric_limits<double>::infinity();
    vector<int> best_chromosome;
    DecodedSolution best_dec;
    vector<double> best_history;       // 每代結束時 best-so-far
    vector<double> best_by_nfe;          // 每次 decoder 後的 cumulative best-so-far
    array<long long, 3> strategy_counts{};  // I1 / I2 / I4 使用次數
    double time_sec = 0.0;
    unsigned seed = 0;
    size_t decode_calls = 0;
    int generations = 0;
    int best_found_generation = 0;
    size_t best_found_call = 0;
    size_t invalid_ants = 0;
    size_t nfe_to_t1 = 0;       // gbest 第一次 ≥ target_f1 的 NFE（0 = 沒達到）
    size_t nfe_to_t2 = 0;
};

// ---------------------------------------------------------------------------
// 靜態啟發值 η_j（式 27 改寫）
// ---------------------------------------------------------------------------
inline const array<double, NP + 1>& heuristicEta() {
    static const array<double, NP + 1> eta = [] {
        array<double, NP + 1> e{};
        array<double, NP + 1> T{};
        double Rmax = 0, Tmax = 0, sumHaz = 0;
        for (int j = 1; j <= NP; ++j) {
            array<bool, NO + 1> seen{};
            double t = PART[j - 1].tBase;
            for (const auto& l : LIA)
                if ((l.e1 == j || l.e2 == j) && !seen[l.op]) {
                    seen[l.op] = true;
                    t += max(0.0, OPER[l.op - 1].tND);   // 焊接等 tND=-1 視為 0
                }
            T[j] = t;
            Rmax = max(Rmax, PART[j - 1].R);
            Tmax = max(Tmax, t);
            sumHaz += PART[j - 1].Haz;
        }
        for (int j = 1; j <= NP; ++j) {
            double v = (Rmax > 0 ? PART[j - 1].R / Rmax : 0.0)
                     + (Tmax > 0 ? (Tmax - T[j]) / Tmax : 0.0)
                     + (sumHaz > 0 ? PART[j - 1].Haz / sumHaz : 0.0);
            e[j] = max(v, 1e-6);
        }
        return e;
    }();
    return eta;
}

// ---------------------------------------------------------------------------
// 可行性追蹤（與 decoder 同規則：freeBody 且所屬作業皆未被 DB 阻擋）
// ---------------------------------------------------------------------------
struct FeasState {
    uint64_t inP = 0, inL = 0;

    void init(const fastdec::Tables& T) { inP = T.allParts; inL = T.allLias; }

    int candidates(const fastdec::Tables& T, int* out) const {
        using namespace fastdec;
        uint64_t blocked = 0;
        for (int o = 1; o <= NO; ++o) {
            uint64_t act = T.opLiaMask[o] & inL;
            while (act) {
                const int l = popLowest(act);
                if (blkDF(T, l, inP)) { blocked |= bitOf(o); break; }
            }
        }
        int n = 0;
        uint64_t m = inP;
        while (m) {
            const int i = popLowest(m);
            if (!freeBodyF(T, i, inP)) continue;
            if (opsOfPartF(T, i, inL) & blocked) continue;
            out[n++] = i;
        }
        return n;
    }

    void remove(const fastdec::Tables& T, int pick) {
        using namespace fastdec;
        uint64_t ops = opsOfPartF(T, pick, inL), done = 0;
        while (ops) done |= T.opLiaMask[popLowest(ops)];
        inP &= ~bitOf(pick);
        inL &= ~(T.partLiaMask[pick] | done);
    }
};

// ---------------------------------------------------------------------------
// One independent run
// ---------------------------------------------------------------------------
inline RunResult runOnce(const Params& p, unsigned seed) {
    const auto tic = chrono::high_resolution_clock::now();
    mt19937 rng(seed);
    uniform_real_distribution<double> U(0.0, 1.0);
    const auto& T = fastTables();
    const auto& eta = heuristicEta();

    // τ[i][j]：由節點 i（0 = 起點）走到零件 j
    vector<array<double, NP + 1>> tau(NP + 1);
    for (auto& row : tau) row.fill(p.tau0);
    array<double, NP + 1> etaPow{};
    for (int j = 1; j <= NP; ++j) etaPow[j] = pow(eta[j], p.beta);

    RunResult r;
    size_t calls = 0;
    double gbestF = -numeric_limits<double>::infinity();
    vector<int> gbestSeq;
    DecodedSolution gbestDec;
    double Fref = 0.0;
    bool FrefSet = false;
    vector<double> history;
    vector<double> bestByNfe;
    bestByNfe.reserve(p.max_decode_calls);

    int cand[NP];
    double w[NP];
    int gen = 0;

    while (calls < p.max_decode_calls) {
        ++gen;
        const double prog = static_cast<double>(calls) / p.max_decode_calls;
        const double r1 = p.r1_0 + prog * (p.r1_G - p.r1_0);
        const double r2 = p.r2_0 + prog * (p.r2_G - p.r2_0);
        const double r3 = p.r3_0 + prog * (p.r3_G - p.r3_0);
        const double rI2 = max(r2, r3);   // I3 併入 I2

        vector<array<double, NP + 1>> tauW = tau;   // 局部更新用工作副本（整代結束後丟棄）
        double iterBestF = -numeric_limits<double>::infinity();

        for (int a = 0; a < p.n_ants && calls < p.max_decode_calls; ++a) {
            FeasState S; S.init(T);
            vector<int> seq; seq.reserve(NP);
            int cur = 0;
            for (int step = 0; step < NP; ++step) {
                const int nc = S.candidates(T, cand);
                if (nc == 0) break;
                int pick;
                const double rnd = U(rng);
                if (rnd <= r1) {                                   // I1 貪婪
                    ++r.strategy_counts[0];
                    double best = -1; int nb = 0; int ties[NP];
                    for (int k = 0; k < nc; ++k) {
                        const double v = pow(tauW[cur][cand[k]], p.alpha) * etaPow[cand[k]];
                        if (v > best + 1e-15) { best = v; nb = 0; ties[nb++] = cand[k]; }
                        else if (fabs(v - best) <= 1e-15) ties[nb++] = cand[k];
                    }
                    pick = ties[uniform_int_distribution<int>(0, nb - 1)(rng)];
                } else if (rnd <= rI2) {                           // I2 費洛蒙輪盤
                    ++r.strategy_counts[1];
                    double sum = 0;
                    for (int k = 0; k < nc; ++k) {
                        w[k] = pow(tauW[cur][cand[k]], p.alpha) * etaPow[cand[k]];
                        sum += w[k];
                    }
                    double x = U(rng) * sum;
                    pick = cand[nc - 1];
                    for (int k = 0; k < nc; ++k) { x -= w[k]; if (x <= 0) { pick = cand[k]; break; } }
                } else {                                           // I4 隨機
                    ++r.strategy_counts[2];
                    pick = cand[uniform_int_distribution<int>(0, nc - 1)(rng)];
                }
                seq.push_back(pick);
                S.remove(T, pick);
                cur = pick;
            }

            // 評估：建構序列本身即為可行優先序 → decoder 逐步重現同一序列
            ++calls;
            vector<int> chr = seq;
            if (static_cast<int>(chr.size()) < NP) {               // 卡死：補齊未拆零件（decoder 仍判無效）
                vector<char> used(NP + 1, 0);
                for (int v : chr) used[v] = 1;
                for (int j = 1; j <= NP; ++j) if (!used[j]) chr.push_back(j);
            }
            DecodedSolution dec = decodePermutation(chr);
            if (!dec.valid) { ++r.invalid_ants; }
            else {
                if (dec.F > iterBestF) iterBestF = dec.F;
                if (dec.F > gbestF) {
                    gbestF = dec.F; gbestSeq = chr; gbestDec = dec;
                    r.best_found_generation = gen; r.best_found_call = calls;
                    if (!r.nfe_to_t1 && gbestF >= p.target_f1) r.nfe_to_t1 = calls;
                    if (!r.nfe_to_t2 && gbestF >= p.target_f2) r.nfe_to_t2 = calls;
                }
            }
            // One point per actual decoder call. Since gbestF only improves, this trace is non-decreasing.
            bestByNfe.push_back(gbestF);

            // 式(29) 單路徑局部更新
            int prev = 0;
            for (int v : seq) { tauW[prev][v] = (1 - p.rho) * tauW[prev][v] + p.rho * p.tau0; prev = v; }
        }

        // 整代結束：局部更新重設（丟棄 tauW），執行全域更新 式(31)(32)
        if (!FrefSet && iterBestF > -numeric_limits<double>::infinity()) {
            Fref = max(fabs(iterBestF), 1e-9); FrefSet = true;
        }
        for (auto& row : tau) for (int j = 1; j <= NP; ++j) row[j] *= (1 - p.gamma);
        if (!gbestSeq.empty() && FrefSet) {
            const double dTau = max(0.0, p.omega * gbestF / Fref);
            int prev = 0;
            for (int t = 0; t < static_cast<int>(gbestDec.seq.size()); ++t) {
                const int v = gbestDec.seq[t];
                tau[prev][v] += p.gamma * dTau;
                prev = v;
            }
        }
        history.push_back(gbestF);
    }

    const auto toc = chrono::high_resolution_clock::now();
    r.time_sec = chrono::duration<double>(toc - tic).count();
    r.best_fitness = gbestF;
    r.best_chromosome = gbestSeq;
    r.best_dec = gbestDec;
    r.best_history = std::move(history);
    r.best_by_nfe = std::move(bestByNfe);
    r.seed = seed;
    r.decode_calls = calls;
    r.generations = gen;
    return r;
}

} // namespace dmaco
#endif
