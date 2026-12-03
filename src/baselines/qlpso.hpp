#ifndef DPA_QLPSO_HPP
#define DPA_QLPSO_HPP
// ============================================================================
//  src/baselines/qlpso.hpp — QL-PSO
//  Baseline method of Section 5 [15] (Xiao et al., Comput. Ind. Eng. 2025); parameters in Table 8
//  Table 8 parameters: maximum VNS steps K = 5, learning rate 0.005, discount factor 0, exploration rate 0.2,
//                  exchange rate 0.1, OX with gbest ratio 0.1 (not an original mechanism, note of Table 8); N = 100
//  All baselines share the same EPCP decoding and stopping-point scan as GA+DDQN (src/model/epcp.hpp, Algorithm 1);
//  each decoding counts as one evaluation, and the run stops when the number of evaluations reaches E_max (Sections 4 and 5.3).
//  Adaptations of the original method:
//  Reference: Xiao et al. (2025), Computers & Industrial Engineering 204, 111133
//
//  Problem / decoder / fitness: src/model/epcp.hpp (same as GA+DDQN)
//  Original procedure (Fig. 4, Fig. 5):
//    each generation:
//      M  = PCE(P)                   V1 exchange (rate 0.3)
//      W  = QL-VNS(M)                K steps per particle, neighborhoods selected by Q-learning
//      P  = top-N( M ∪ W )           (μ+λ) truncation selection
//
//  Decisions made to adapt the method to this problem (the baseline description in the paper states "adapted"):
//    (1) the objective is max F (min in the original), so all comparisons are reversed
//    (2) V2 (human/robot) of the original does not exist in this problem -> the crossover/mutation of V2 is removed
//        V1 of the original has only exchange; gbest_ox_rate > 0 optionally adds "OX with gbest"
//        (a discretization of the PSO social learning, not in the original; 0 = faithful to the original)
//    (3) feasibility is guaranteed by the decoder (the original uses the penalty C1 = 10); no data for the quality penalty C2 -> not used
//    (4) one 3x3 Q-table shared by the whole swarm and kept across generations (not specified in the original)
//        state = current neighborhood {insert, flip, exchange}, action = next neighborhood
//        reward = +1 (F' > F) / -1 (otherwise or infeasible), stepwise TD update (Section 4.2 of the original)
//    (5) random starting state of the VNS of each particle; the j = 1 reset of the standard VND is removed,
//        so neighborhood switching is left entirely to Q-learning (otherwise it conflicts with the QL neighborhood selection)
//    (6) termination: budget of decode calls (aligned with GA+DDQN), plus an upper limit max_generations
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
    // default values = Table 8 (tuned on Case 3 with E_max = 10,000, apps/run_tuning.cpp)
    int swarm_size = 100;                 // population size N
    int max_generations = 1000000;        // in practice terminated by the evaluation budget
    std::size_t max_decode_calls = 40000; // evaluation budget E_max
    double exchange_rate = 0.10;          // exchange rate
    double gbest_ox_rate = 0.10;          // OX with gbest ratio (not an original mechanism, note of Table 8)
    int K = 5;                            // maximum number of VNS steps
    double alpha = 0.005;                 // learning rate
    double gamma = 0.00;                  // discount factor
    double epsilon = 0.20;                // exploration rate
    bool dedupe_merge = false;            // remove duplicate individuals when merging (disabled)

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

    // Eq. (10) of the original: Q(s,a) += α [ r + γ max_a' Q(s',a') − Q(s,a) ]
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
    vector<double> best_by_nfe;          // current best value after each evaluation (convergence curve)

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
        // convergence curve: record the current best value after each evaluation (Figs. 10, 11)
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

// insert: insert the element at position j before the element at position i
vector<int> moveInsert(const vector<int>& x, mt19937& g) {
    vector<int> y = x;
    const int n = static_cast<int>(y.size());
    if (n <= 1) return y;
    auto [i, j] = twoDistinct(n, g);
    if (j > i) rotate(y.begin() + i, y.begin() + j, y.begin() + j + 1);
    else       rotate(y.begin() + j, y.begin() + j + 1, y.begin() + i);
    return y;
}

// flip: reverse the segment [i..j]
vector<int> moveFlip(const vector<int>& x, mt19937& g) {
    vector<int> y = x;
    const int n = static_cast<int>(y.size());
    if (n <= 1) return y;
    auto [i, j] = twoDistinct(n, g);
    if (i > j) swap(i, j);
    reverse(y.begin() + i, y.begin() + j + 1);
    return y;
}

// exchange: swap positions i and j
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
    vector<double> best_history;          // gbest at the end of each generation
    vector<double> best_by_nfe;           // current best value after each evaluation (convergence curve)
    double time_sec = 0.0;
    unsigned seed = 0;
    std::size_t decode_calls = 0;
    int generations = 0;
    int best_found_generation = 0;
    std::size_t best_found_call = 0;
    array<array<double, NQ>, NQ> q{};
    array<std::size_t, NQ> nb_used{};     // number of times each neighborhood is selected
    array<std::size_t, NQ> nb_improved{}; // number of successful improvements of each neighborhood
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

    // ---- initialization: random permutations -> decoder ----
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
                M.push_back(x);   // unchanged, not decoded again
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
