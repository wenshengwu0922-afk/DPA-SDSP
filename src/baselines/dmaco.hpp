#ifndef DPA_DMACO_HPP
#define DPA_DMACO_HPP
// ============================================================================
//  src/baselines/dmaco.hpp — DMACO
//  Baseline method of Section 5 [14] (Chao et al., J. Clean. Prod. 2025); parameters in Table 8
//  Table 8 parameters: α = 2.0, β = 1.5, local evaporation ρ = 0.05, global evaporation γ = 0.5, ω = 10, thresholds r1 0.2->0, r2 1.0->0.5, r3 0.8; 100 ants
//  All baselines share the same EPCP decoding and stopping-point scan as GA+DDQN (src/model/epcp.hpp, Algorithm 1);
//  each decoding counts as one evaluation, and the run stops when the number of evaluations reaches E_max (Sections 4 and 5.3).
//  Adaptations of the original method (what "adapted" refers to in the paper):
//  Reference: Chao B., Zhang C., Guo H. et al. (2025), Modeling and optimization of
//  destructive disassembly line balancing problem considering multiple failures,
//  Journal of Cleaner Production 521, 146210.
//
//  Problem / decoder / fitness: src/model/epcp.hpp is used as is (max F, including the k* scan)
//  Termination: budget of decode calls (one completed ant construction = 1 decode), N_ant = 100, E_max given at run time
//
//  Kept (original mechanisms):
//    - step-by-step construction by each ant: the candidate set allow at each step = currently removable components (determined here by the dynamic feasibility of the decoder)
//    - hybrid search mechanism, Eq. (26): I1 greedy argmax τ^α η^β / I2 pheromone roulette / I4 fully random
//    - linear schedules of r1, r2, r3, Eqs. (39)–(41) (called SA operation in the original), progress measured as the NFE fraction
//    - single-path local update, Eq. (29): τ <- (1−ρ)τ + ρτ0 after each ant; reset to the pre-local-update values at the end of each generation
//    - global update, Eqs. (31)(32): all edges evaporate by (1−γ), the path of the best ant receives γ·Δτ
//
//  Removed (not needed for this problem):
//    - disassembly mode φ and the 2N×2N dual-sequence encoding (destruction is a probabilistic outcome Pd here, not a decision variable) -> pheromone (N+1)×N
//    - removability indicator μa and threshold μ0 (belong to the mode decision)
//    - workstation assignment next-fit and cycle time CT (single-station DSP)
//    - multi-objective parts: external Pareto set PS, fast non-dominated sorting, PHn distribution pheromone, niche (rshare, Q, u, Cmax)
//    - I3 (roulette along PHn): a pheromone roulette like I2, merged into I2 -> I2 interval (r1, max(r2,r3)], I4 interval (max(r2,r3), 1]
//    - ω2–ω4 (weights of the other objectives); ω1 for the profit objective f1 is kept (same nature as F here)
//
//  Modified (to be stated in the baseline description of the paper):
//    - the heuristic value η of Eq. (27) uses static component attributes available in this problem:
//        η_j = R_j/R_max + (T_max − T_j)/T_max + Haz_j/ΣHaz
//      T_j = τ_j^b + Σ(t^ND of the operations connected to j); the hazardous term corresponds to "early removal of demanded parts" in the original
//    - Δτ = ω · F_best / F_ref (F_ref = best F of the first generation, so the magnitude is ~ω, the same scale as τ0 = 1)
// ============================================================================
#include "../model/epcp.hpp"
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

namespace dpa::dmaco {
using namespace std;
using namespace dpa;

struct Params {
    // default values = Table 8 (tuned on Case 3 with E_max = 10,000, apps/run_tuning.cpp)
    int    n_ants = 100;             // number of ants
    size_t max_decode_calls = 40000; // evaluation budget E_max
    double alpha = 2.0;    // pheromone importance
    double beta  = 1.5;    // heuristic importance
    double rho   = 0.05;   // local evaporation coefficient
    double gamma = 0.5;    // global evaporation coefficient
    double omega = 10.0;   // pheromone weight (ω1 in the original)
    double tau0  = 1.0;    // initial pheromone
    // three strategy-selection thresholds {r^0 -> r^G} (linear change from the start value to the end value, Table 8)
    double r1_0 = 0.2, r1_G = 0.0;
    double r2_0 = 1.0, r2_G = 0.5;
    double r3_0 = 0.8, r3_G = 0.8;

};

struct RunResult {
    double best_fitness = -numeric_limits<double>::infinity();
    vector<int> best_chromosome;
    DecodedSolution best_dec;
    vector<double> best_history;       // best-so-far at the end of each generation
    vector<double> best_by_nfe;          // current best value after each evaluation (convergence curve)
    array<long long, 3> strategy_counts{};  // usage counts of I1 / I2 / I4
    double time_sec = 0.0;
    unsigned seed = 0;
    size_t decode_calls = 0;
    int generations = 0;
    int best_found_generation = 0;
    size_t best_found_call = 0;
    size_t invalid_ants = 0;
};

// ---------------------------------------------------------------------------
// Static heuristic value η_j (modified Eq. (27))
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
                    t += max(0.0, OPER[l.op - 1].tND);   // tND = -1 (e.g., welds) is treated as 0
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
// Feasibility tracking (same rule as the decoder: freeBody and none of its operations blocked by DB)
// ---------------------------------------------------------------------------
struct FeasState {
    uint64_t inP = 0, inL = 0;

    void init(const bits::Tables& T) { inP = T.allParts; inL = T.allLias; }

    int candidates(const bits::Tables& T, int* out) const {
        using namespace bits;
        uint64_t blocked = 0;
        for (int o = 1; o <= NO; ++o) {
            uint64_t act = T.opLiaMask[o] & inL;
            while (act) {
                const int l = popLowest(act);
                if (chiD(T, l, inP)) { blocked |= bitOf(o); break; }
            }
        }
        int n = 0;
        uint64_t m = inP;
        while (m) {
            const int i = popLowest(m);
            if (!canMoveOut(T, i, inP)) continue;
            if (opsOfPart(T, i, inL) & blocked) continue;
            out[n++] = i;
        }
        return n;
    }

    void remove(const bits::Tables& T, int pick) {
        using namespace bits;
        uint64_t ops = opsOfPart(T, pick, inL), done = 0;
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
    const auto& T = decoderTables();
    const auto& eta = heuristicEta();

    // τ[i][j]: from node i (0 = start) to component j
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
        const double rI2 = max(r2, r3);   // I3 merged into I2

        vector<array<double, NP + 1>> tauW = tau;   // working copy for the local update (discarded at the end of the generation)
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
                if (rnd <= r1) {                                   // I1 greedy
                    ++r.strategy_counts[0];
                    double best = -1; int nb = 0; int ties[NP];
                    for (int k = 0; k < nc; ++k) {
                        const double v = pow(tauW[cur][cand[k]], p.alpha) * etaPow[cand[k]];
                        if (v > best + 1e-15) { best = v; nb = 0; ties[nb++] = cand[k]; }
                        else if (fabs(v - best) <= 1e-15) ties[nb++] = cand[k];
                    }
                    pick = ties[uniform_int_distribution<int>(0, nb - 1)(rng)];
                } else if (rnd <= rI2) {                           // I2 pheromone roulette
                    ++r.strategy_counts[1];
                    double sum = 0;
                    for (int k = 0; k < nc; ++k) {
                        w[k] = pow(tauW[cur][cand[k]], p.alpha) * etaPow[cand[k]];
                        sum += w[k];
                    }
                    double x = U(rng) * sum;
                    pick = cand[nc - 1];
                    for (int k = 0; k < nc; ++k) { x -= w[k]; if (x <= 0) { pick = cand[k]; break; } }
                } else {                                           // I4 random
                    ++r.strategy_counts[2];
                    pick = cand[uniform_int_distribution<int>(0, nc - 1)(rng)];
                }
                seq.push_back(pick);
                S.remove(T, pick);
                cur = pick;
            }

            // evaluation: the constructed sequence is itself a feasible priority list -> the decoder reproduces the same sequence step by step
            ++calls;
            vector<int> chr = seq;
            if (static_cast<int>(chr.size()) < NP) {               // dead end: append the unremoved components (the decoder still marks it invalid)
                vector<char> used(NP + 1, 0);
                for (int v : chr) used[v] = 1;
                for (int j = 1; j <= NP; ++j) if (!used[j]) chr.push_back(j);
            }
            DecodedSolution dec = decode(chr);
            if (!dec.valid) { ++r.invalid_ants; }
            else {
                if (dec.F > iterBestF) iterBestF = dec.F;
                if (dec.F > gbestF) {
                    gbestF = dec.F; gbestSeq = chr; gbestDec = dec;
                    r.best_found_generation = gen; r.best_found_call = calls;
                }
            }
            // convergence curve: record the current best value after each evaluation (Figs. 10, 11)
            bestByNfe.push_back(gbestF);

            // single-path local update, Eq. (29)
            int prev = 0;
            for (int v : seq) { tauW[prev][v] = (1 - p.rho) * tauW[prev][v] + p.rho * p.tau0; prev = v; }
        }

        // end of the generation: discard the local update (tauW) and apply the global update, Eqs. (31)(32)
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

} // namespace dpa::dmaco
#endif
