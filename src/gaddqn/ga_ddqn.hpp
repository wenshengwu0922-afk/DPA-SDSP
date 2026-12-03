#ifndef DPA_GA_DDQN_HPP
#define DPA_GA_DDQN_HPP
// =============================================================================
//  src/gaddqn/ga_ddqn.hpp — GA+DDQN (Section 4 of the paper)
//
//  Correspondence with the paper
//    Algorithm 2, Fig. 4    GA+DDQN procedure (run() in this file)
//    Step 1  Initialization          N_P random priority lists, each evaluated by Algorithm 1
//    Step 2  Reproduction            tournament selection (n_T), OX crossover (p_c), single-point insertion mutation (p_m); n_e = 1 elite kept
//    Step 3  Duplicate check         same removed-component set and same fitness -> replaced by a random priority list and re-evaluated
//    Step 4  State computation       Eqs. (24)–(27); standardization Eq. (28) in ddqn.hpp
//    Step 5  Action selection        Eqs. (29), (30); action A1 (best-solution-guided relinking), A2 (liaison subassembly deferral)
//    Step 6  Local search, learning  acceptance criterion Eq. (31), reward Eq. (32), network learning Eqs. (33)–(35)
//    Step 7  Population update       Pop <- elite ∪ Off
//    Step 8  Termination             number of evaluations e >= E_max
//    Step 9  Output                  S_best^pri, S_best, k⋆_best, F^best
//
//  The ablation variants of Section 5.4 (Table 13) are specified by Variant; see ablationVariants() at the end of this file.
//
//  Each call of decode() (Algorithm 1) counts as one evaluation e; reproduction and local search stop as soon as the
//  evaluation budget E_max is used up (Step 8). The random number generator is std::mt19937 (the seed is the random seed in the paper).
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
//  Parameters (default values = Table 7)
// -----------------------------------------------------------------------------
struct Params {
    // fixed
    int    N_P        = 100;      // population size (number of elites n_e = 1, fixed)
    int    lambda_max = 12;       // maximum subassembly size λ_max in A2
    double eta        = 0.96;     // base of the exploration decay η
    double xi         = 1e-9;     // ξ in Eq. (32)
    // GA parameters (Stage 1 of the GA+DDQN tuning, Section 5.2)
    double p_c     = 0.5;         // crossover rate
    double p_m     = 0.9;         // mutation rate
    int    n_T     = 5;           // tournament size
    int    delta_s = 2;           // maximum local swap distance Δ_s (fallback move of A1 and A2)
    bool   dedupe  = true;        // duplicate check (Step 3; part of the algorithm, always enabled)
    // DDQN and local search parameters (Stage 2 of the GA+DDQN tuning, L27 orthogonal array)
    double p_ls    = 1.0;         // local search probability
    double gamma   = 0.5;         // discount factor γ
    double alpha   = 1e-3;        // Adam learning rate α
    std::size_t B  = 32;          // mini-batch size
    std::size_t M  = 20000;       // replay buffer capacity
    int    C_syn   = 100;         // target network synchronization interval
    int    n_h     = 64;          // number of neurons per hidden layer (two layers)
    double eps0    = 0.5;         // initial exploration rate ε₀
    double eps_min = 0.05;        // minimum exploration rate ε_min
    double h       = 100.0;       // exploration decay rate
    // evaluation budget
    std::size_t E_max = 40000;
};

// -----------------------------------------------------------------------------
//  Ablation variants of Section 5.4 (Table 13)
// -----------------------------------------------------------------------------
enum class Control { DDQN, RANDOM, GA_ONLY };
enum Action { A1 = 0, A2 = 1 };

struct Variant {
    std::string name;                 // variant name in the output file
    Control ctrl = Control::DDQN;
    std::vector<int> actions{A1, A2}; // action set 𝒜 (network output index -> action)
    std::vector<double> randWeights;  // sampling weights of the actions for Control::RANDOM (empty = uniform)
    bool useS1 = true, useS2 = true, useS3 = true;   // whether each state feature is used (false -> that dimension is always 0)
};

inline Variant proposed() { return Variant{"GA_DDQN"}; }

// -----------------------------------------------------------------------------
//  Individual and run result
// -----------------------------------------------------------------------------
struct Individual {
    std::vector<int> Spri;            // component priority list S^pri
    DecodedSolution dec;              // decoding result of Algorithm 1
};

struct RunResult {
    double best_fitness = -std::numeric_limits<double>::infinity();   // F^best
    std::vector<int> best_chromosome;                                  // S_best^pri
    DecodedSolution best_dec;                                          // S_best, k⋆_best
    std::vector<double> best_by_nfe;  // convergence curve: F^best after the e-th evaluation (Figs. 10, 11)
    std::size_t decode_calls = 0;     // number of evaluations e
    std::size_t best_found_call = 0;  // e^imp: evaluation at which F^best was last improved
    int generations = 0;
    long long usedA1 = 0, usedA2 = 0, improvedA1 = 0, improvedA2 = 0;
    double time_sec = 0.0;
    unsigned seed = 0;
};

// Mask of the removed-component set Π(S) = {S(1), …, S(k⋆)} (used by the Step 3 comparison and A1)
inline std::uint64_t removedSet(const DecodedSolution& d) {
    std::uint64_t m = 0;
    for (int t = 0; t < d.kStar && t < (int)d.seq.size(); ++t) m |= (1ull << (d.seq[t] - 1));
    return m;
}

// -----------------------------------------------------------------------------
//  Step 2: tournament selection, OX crossover, single-point insertion mutation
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

// Fig. 5(a): OX-1 selects two cut points; OX-2 copies the segment of parent A; OX-3/OX-4 fill the rest in the cyclic order of parent B after the second cut point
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

// Fig. 5(b): M-1 randomly selects a component and an insertion point; M-2 moves it to the insertion point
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
//  Step 5: actions A1 and A2
// -----------------------------------------------------------------------------
// Local swap: swap a random position with another position at distance <= Δ_s (used when A1 or A2 cannot be applied)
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

// Move the selected components as a block to the end, keeping their original order in S^pri (A1-3, A2-4)
inline std::vector<int> moveToTail(const std::vector<int>& Spri, const std::vector<char>& sel) {
    std::vector<int> head, tail;
    head.reserve(Spri.size());
    for (int part : Spri) (sel[part] ? tail : head).push_back(part);
    head.insert(head.end(), tail.begin(), tail.end());
    return head;
}

// Eq. (25): set of extra removed components ℛ(S) = (Π(S) \ Π(S_best)) \ H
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

// A1 best-solution-guided relinking (Fig. 6): A1-1 take the stored decoding result; A1-2 find ℛ(S); A1-3 move ℛ(S) to the end.
// If ℛ(S) = ∅, a local swap is used instead.
inline std::vector<int> actionA1(const Individual& x, const Individual* best, int delta_s, std::mt19937& g) {
    const auto sel = extraRemovedSet(x, best);
    if (std::count(sel.begin(), sel.end(), 1) == 0) return localSwap(x.Spri, delta_s, g);
    return moveToTail(x.Spri, sel);
}

// A2 liaison subassembly deferral (Fig. 7):
//   A2-1 candidates = non-hazardous components in Π(S); A2-2 random start component root, λ ~ U{2, …, min(λ_max, number of candidates)};
//   A2-3 pick a random component of the subassembly W and add one candidate connected to it by an original liaison, until |W| = λ or none can be added;
//   A2-4 move W as a block to the end in its original order. If fewer than 2 candidates exist, a local swap is used instead.
inline std::vector<int> actionA2(const Individual& x, int lambda_max, int delta_s, std::mt19937& g) {
    if (!x.dec.valid) return localSwap(x.Spri, delta_s, g);
    std::vector<char> isCand(NP + 1, 0);
    std::vector<int> cand;
    for (int t = 1; t <= x.dec.kStar; ++t) {                             // A2-1
        const int i = x.dec.seq[t-1];
        if (PART[i-1].Haz == 0) { isCand[i] = 1; cand.push_back(i); }
    }
    if (cand.size() < 2) return localSwap(x.Spri, delta_s, g);
    std::vector<std::vector<int>> adj(NP + 1);                           // original liaison relations (restricted to candidates)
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
        if (nb.empty()) { W.erase(W.begin() + k); continue; }            // this component has no remaining adjacent candidate
        std::uniform_int_distribution<std::size_t> Dn(0, nb.size() - 1);
        const int v = nb[Dn(g)];
        inW[v] = 1; W.push_back(v); ++size;
    }
    return moveToTail(x.Spri, inW);                                      // A2-4
}

// -----------------------------------------------------------------------------
//  Step 4: state vector s = [s₁, s₂, s₃] (Eqs. (24)–(27))
// -----------------------------------------------------------------------------
inline double clip01(double x) { return (std::max)(0.0, (std::min)(1.0, x)); }

inline StateVec stateOf(const Individual& x, const Individual& best, std::size_t e, std::size_t eImp,
                        std::size_t Emax, const Variant& v) {
    StateVec s{};
    s.fill(0.0f);
    if (v.useS1) {                                                       // Eq. (25): extra removal ratio
        double s1 = 0.0;
        if (best.dec.valid && x.dec.valid && x.dec.kStar > 0) {
            const auto R = extraRemovedSet(x, &best);
            s1 = static_cast<double>(std::count(R.begin(), R.end(), 1)) / x.dec.kStar;
        }
        s[0] = static_cast<float>(s1);
    }
    if (v.useS2)                                                         // Eq. (26): stopping-point difference
        s[1] = (float)clip01(0.5 + (double)(x.dec.kStar - best.dec.kStar) / (2.0 * NP));
    if (v.useS3)                                                         // Eq. (27): search stagnation
        s[2] = (float)clip01((std::min)(1.0, static_cast<double>(e - eImp) / Emax));
    return s;
}

// =============================================================================
//  Algorithm 2: one independent run of GA+DDQN
// =============================================================================
inline RunResult run(const Params& p, unsigned seed, const Variant& v = proposed()) {
    const auto tic = std::chrono::high_resolution_clock::now();
    std::mt19937 g(seed);
    std::uniform_real_distribution<double> U(0.0, 1.0);
    const std::size_t Emax = p.E_max;
    const bool useDDQN = (v.ctrl == Control::DDQN);
    const int nA = static_cast<int>(v.actions.size());

    // Step 1: initialize the online Q network, the target Q network, and the replay buffer
    std::unique_ptr<DDQNAgent> ddqn;
    if (useDDQN) {
        std::lock_guard<std::mutex> lk(torchSeedMutex());
        torch::manual_seed(static_cast<int64_t>(seed));
        ddqn = std::make_unique<DDQNAgent>(nA, p.M, p.B, p.gamma, p.alpha, p.C_syn, p.n_h);
    }

    RunResult r;
    r.seed = seed;
    r.best_by_nfe.reserve(Emax);
    std::size_t e = 0;                                                   // number of evaluations
    double traceBest = -std::numeric_limits<double>::infinity();
    auto evaluate = [&](const std::vector<int>& Spri) {                  // Algorithm 1, e <- e + 1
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

    Individual best;                                                     // S_best^pri and its decoding result
    double Fbest = -std::numeric_limits<double>::infinity();             // F^best
    std::size_t eImp = 0;                                                // e^imp
    auto updateBest = [&](const Individual& x) {
        if (x.dec.F > Fbest) { Fbest = x.dec.F; best = x; eImp = e; r.best_found_call = e; }
    };

    // Step 1: N_P random priority lists, each evaluated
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
    while (budgetLeft()) {                                               // Algorithm 2, line 3
        ++gen;
        // Eq. (30): ε = max{ε_min, ε₀ η^{hρ}} (computed from the current ρ at the start of each generation)
        const double epsilon = (std::max)(p.eps_min, p.eps0 * std::pow(p.eta, p.h * rho()));

        // Step 2 / Step 7: keep n_e = 1 elite
        Individual elite = *std::max_element(pop.begin(), pop.end(),
            [](const Individual& a, const Individual& b) { return a.dec.F < b.dec.F; });

        std::vector<Individual> off;                                     // Off
        std::vector<StateVec> states;
        off.reserve(p.N_P - 1);
        states.reserve(p.N_P - 1);

        // Step 3: (Π(S), F) of the individuals generated in this generation (including the elite)
        std::vector<std::pair<std::uint64_t, double>> seen;
        if (p.dedupe) seen.push_back({removedSet(elite.dec), elite.dec.F});
        auto isDuplicate = [&](const Individual& c) {
            const std::uint64_t m = removedSet(c.dec);
            for (const auto& z : seen) if (z.first == m && std::fabs(z.second - c.dec.F) <= 1e-9) return true;
            return false;
        };

        // Steps 2–4: reproduction, duplicate check, state computation (Algorithm 2, lines 5–15)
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

        // Steps 5–6: action selection, local search, and learning (Algorithm 2, lines 16–25)
        if (v.ctrl != Control::GA_ONLY) {
            std::vector<int> act(off.size(), 0);
            if (useDDQN) {
                act = ddqn->selectActions(states, epsilon, g);           // Eq. (29)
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
                const int j = act[i];                                    // network output index
                const int a = v.actions[j];                              // A1 or A2
                const double Fx = x.dec.F;

                Individual cand = evaluate(a == A1 ? actionA1(x, &best, p.delta_s, g)
                                                   : actionA2(x, p.lambda_max, p.delta_s, g));
                double reward = 0.0;
                bool improved = false;
                if (cand.dec.valid) {
                    reward = (cand.dec.F - Fx) / (std::fabs(Fx) + p.xi); // Eq. (32)
                    if (reward < 0.0) reward = 0.0;
                    improved = (cand.dec.F > Fx);
                    updateBest(cand);
                    if (improved) x = std::move(cand);                   // Eq. (31)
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

        // Step 7: Pop <- elite ∪ Off
        std::vector<Individual> next;
        next.reserve(p.N_P);
        next.push_back(std::move(elite));
        for (auto& x : off) next.push_back(std::move(x));
        pop = std::move(next);
    }

    // Step 9: output
    r.best_fitness = Fbest;
    r.best_chromosome = best.Spri;
    r.best_dec = best.dec;
    r.decode_calls = e;
    r.generations = gen;
    r.time_sec = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - tic).count();
    return r;
}

// -----------------------------------------------------------------------------
//  Ablation variants of Table 13 (Section 5.4)
// -----------------------------------------------------------------------------
inline std::vector<Variant> ablationVariants() {
    std::vector<Variant> V;
    // component group
    V.push_back(proposed());                                                          // GA+DDQN: DDQN selects from 𝒜 = {A1, A2}
    { Variant x{"NO_STATE"};  x.useS1 = x.useS2 = x.useS3 = false; V.push_back(x); }  // no state: s̃ ≡ 0
    { Variant x{"RANDOM_50"}; x.ctrl = Control::RANDOM; x.randWeights = {0.5, 0.5}; V.push_back(x); }  // random selection
    { Variant x{"ONLY_A2"};   x.ctrl = Control::RANDOM; x.actions = {A2}; V.push_back(x); }            // A2 only: 𝒜 = {A2}
    { Variant x{"ONLY_A1"};   x.ctrl = Control::RANDOM; x.actions = {A1}; V.push_back(x); }            // A1 only: 𝒜 = {A1}
    { Variant x{"GA_ONLY"};   x.ctrl = Control::GA_ONLY; V.push_back(x); }                             // GA backbone: no local search (p_ls = 0)
    // state group
    { Variant x{"DROP_S3"};   x.useS3 = false; V.push_back(x); }                      // drop s₃: s = [s₁, s₂]
    { Variant x{"DROP_S1"};   x.useS1 = false; V.push_back(x); }                      // drop s₁: s = [s₂, s₃]
    { Variant x{"DROP_S2"};   x.useS2 = false; V.push_back(x); }                      // drop s₂: s = [s₁, s₃]
    return V;
}

} // namespace dpa::gaddqn
#endif
