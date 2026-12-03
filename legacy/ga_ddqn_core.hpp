#pragma once
// ============================================================================
//  GA + DDQN core (desk fan SDSP-DPP): DDQN, GA, a1–a5, state pool S01–S36, runOnce
//  used through ga_ddqn_7s2a_core.hpp by deskfan_tune_7s2a.cpp
// ============================================================================
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <torch/torch.h>
#include <iostream>
#include <vector>
#include <array>
#include <deque>
#include <random>
#include <algorithm>
#include <numeric>
#include <limits>
#include <cmath>
#include <chrono>
#include <memory>
#include <cstdint>
#include <iomanip>
#include <unordered_set>
#include <fstream>
#include <sstream>
#include <string>
#include <map>
#include <set>
#include <thread>
#include <mutex>
#include <atomic>
#include <bit>
#include <functional>

#include "deskfan_decoder.hpp"

using namespace std;
using namespace deskfan;
using namespace deskfansolver;

// State pool S01–S36: S20 and S36 have nA channels each (one per action), the others 1 dimension each
//   nA = 5 (a1–a5) -> 44-dimensional network input (identical to the earlier results)
//   nA = 7 (a1–a7; a6 phenotype relinking, a7 random subassembly deferral) -> 48-dimensional network input
// StateVec in memory always has the maximum 48 dimensions; the network only uses the first stateDim(nA)
static constexpr int NUM_STATES      = 36;
static constexpr int DDQN_ACTION_DIM = 7;                            // maximum number of actions
static constexpr int DDQN_STATE_DIM  = 34 + 2 * DDQN_ACTION_DIM;   // 48 (buffer size)

inline int stateDim(int nA) { return 34 + 2 * nA; }
inline int stateWidth(int id, int nA = 5) { return (id == 20 || id == 36) ? nA : 1; }
inline int stateOffset(int id, int nA = 5) {   // id is 1-based
    int off = 0;
    for (int k = 1; k < id; ++k) off += stateWidth(k, nA);
    return off;
}

static mutex gTorchInitMutex;   // torch::manual_seed is global -> lock while building networks
static mutex gIoMutex;

// ----------------------------------------------------------------------------
// Q Network
// ----------------------------------------------------------------------------
struct QNetworkImpl : torch::nn::Module {
    torch::nn::Linear fc1{nullptr}, fc2{nullptr}, out{nullptr};
    QNetworkImpl(int state_dim, int action_dim, int hidden = 64) {
        fc1 = register_module("fc1", torch::nn::Linear(state_dim, hidden));
        fc2 = register_module("fc2", torch::nn::Linear(hidden, hidden));
        out = register_module("out", torch::nn::Linear(hidden, action_dim));
    }
    torch::Tensor forward(torch::Tensor x) {
        x = torch::relu(fc1(x));
        x = torch::relu(fc2(x));
        return out(x);
    }
};
TORCH_MODULE(QNetwork);

using StateVec = array<float, DDQN_STATE_DIM>;

struct Transition {
    StateVec state{};
    int action = 0;
    float reward = 0.0f;
    StateVec next_state{};
};

class ReplayBuffer {
public:
    explicit ReplayBuffer(size_t capacity) : capacity_(capacity) {}
    void push(const Transition& tr) {
        if (buffer_.size() >= capacity_) buffer_.pop_front();
        buffer_.push_back(tr);
    }
    size_t size() const { return buffer_.size(); }
    vector<Transition> sample(size_t batch_size, mt19937& g) const {
        const size_t N = buffer_.size();
        const size_t B = (std::min)(batch_size, N);
        unordered_set<size_t> chosen;
        chosen.reserve(B * 2 + 1);
        for (size_t j = N - B; j < N; ++j) {           // Floyd sampling
            uniform_int_distribution<size_t> D(0, j);
            const size_t t = D(g);
            if (!chosen.insert(t).second) chosen.insert(j);
        }
        vector<size_t> idx(chosen.begin(), chosen.end());
        sort(idx.begin(), idx.end());                   // fixed order -> reproducible across platforms
        vector<Transition> batch;
        batch.reserve(B);
        for (size_t i : idx) batch.push_back(buffer_[i]);
        return batch;
    }
private:
    size_t capacity_;
    deque<Transition> buffer_;
};

// Online input standardization (Welford): (x-μ)/σ per dimension, clipped at ±5
// Purpose: features such as S02, S06, S16 have very narrow raw ranges (~0.01); without standardization the network hardly sees them,
//       and an ablation would mistake "too small a scale" for "no information". Dimensions with σ≈0 (masked or constant) output 0.
struct RunningNorm {
    array<double, DDQN_STATE_DIM> mean{}, m2{};
    double n = 0.0;
    void update(const StateVec& x) {
        n += 1.0;
        for (int j = 0; j < DDQN_STATE_DIM; ++j) {
            const double d = x[j] - mean[j];
            mean[j] += d / n;
            m2[j] += d * (x[j] - mean[j]);
        }
    }
    float apply(int j, float x) const {
        if (n < 2.0) return 0.0f;
        const double var = m2[j] / (n - 1.0);
        if (var < 1e-12) return 0.0f;
        const double z = (x - mean[j]) / sqrt(var);
        return static_cast<float>((std::max)(-5.0, (std::min)(5.0, z)));
    }
};

class DDQNAgent {
public:
    DDQNAgent(int state_dim, int action_dim, torch::Device device,
              size_t replay_capacity, size_t batch_size, double gamma,
              double learning_rate, int target_sync_steps, bool normalize_input, int hidden = 64)
        : state_dim_(state_dim), action_dim_(action_dim), device_(device),
          online_(state_dim, action_dim, hidden), target_(state_dim, action_dim, hidden),
          replay_(replay_capacity), batch_size_(batch_size), gamma_(gamma),
          target_sync_steps_(target_sync_steps), normalize_(normalize_input)
    {
        online_->to(device_);
        target_->to(device_);
        optimizer_ = make_unique<torch::optim::Adam>(
            online_->parameters(), torch::optim::AdamOptions(learning_rate));
        hardUpdateTarget();
        target_->eval();
    }

    // greedy[i] = 1 means action i is chosen by the network argmax (not ε-random)
    vector<int> selectActionsBatch(const vector<StateVec>& states, double epsilon,
                                   mt19937& g, vector<char>& greedy)
    {
        const int n = static_cast<int>(states.size());
        vector<int> actions(n, 0);
        greedy.assign(n, 0);
        if (n == 0) return actions;
        if (normalize_) for (const auto& s : states) norm_.update(s);

        auto cpu_states = torch::empty({n, state_dim_}, torch::kFloat32);
        auto acc = cpu_states.accessor<float, 2>();
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < state_dim_; ++j) acc[i][j] = in(j, states[i][j]);

        torch::Tensor am;
        {
            torch::NoGradGuard no_grad;
            online_->eval();
            am = online_->forward(cpu_states.to(device_)).argmax(1).to(torch::kCPU);
            online_->train();
        }
        auto am_acc = am.accessor<int64_t, 1>();
        uniform_real_distribution<double> U(0.0, 1.0);
        uniform_int_distribution<int> A(0, action_dim_ - 1);
        for (int i = 0; i < n; ++i) {
            if (U(g) < epsilon) actions[i] = A(g);
            else { actions[i] = static_cast<int>(am_acc[i]); greedy[i] = 1; }
        }
        return actions;
    }

    void remember(const StateVec& s, int a, float r, const StateVec& sp) {
        replay_.push({s, a, r, sp});
    }

    bool trainOneBatch(mt19937& g) {
        if (replay_.size() < batch_size_) return false;
        const auto batch = replay_.sample(batch_size_, g);
        const int B = static_cast<int>(batch.size());

        auto states = torch::empty({B, state_dim_}, torch::kFloat32);
        auto next_states = torch::empty({B, state_dim_}, torch::kFloat32);
        auto actions = torch::empty({B}, torch::kInt64);
        auto rewards = torch::empty({B}, torch::kFloat32);
        auto s_acc = states.accessor<float, 2>();
        auto ns_acc = next_states.accessor<float, 2>();
        auto a_acc = actions.accessor<int64_t, 1>();
        auto r_acc = rewards.accessor<float, 1>();
        for (int i = 0; i < B; ++i) {
            for (int j = 0; j < state_dim_; ++j) {
                s_acc[i][j] = in(j, batch[i].state[j]);
                ns_acc[i][j] = in(j, batch[i].next_state[j]);
            }
            a_acc[i] = batch[i].action;
            r_acc[i] = batch[i].reward;
        }
        states = states.to(device_); next_states = next_states.to(device_);
        actions = actions.to(device_); rewards = rewards.to(device_);

        online_->train();
        const auto current_q = online_->forward(states).gather(1, actions.unsqueeze(1)).squeeze(1);
        torch::Tensor target_q;
        {
            torch::NoGradGuard no_grad;
            if (gamma_ > 0.0) {   // Double DQN: online network selects a*, target network evaluates a*
                const auto next_actions = online_->forward(next_states).argmax(1, true);
                const auto next_q = target_->forward(next_states).gather(1, next_actions).squeeze(1);
                target_q = rewards + static_cast<float>(gamma_) * next_q;
            } else {
                target_q = rewards;   // γ=0: reduces to a contextual bandit (control setting)
            }
        }
        const auto loss = torch::mse_loss(current_q, target_q);
        optimizer_->zero_grad();
        loss.backward();
        optimizer_->step();

        ++training_steps_;
        if (target_sync_steps_ > 0 && training_steps_ % target_sync_steps_ == 0) hardUpdateTarget();
        return true;
    }

private:
    float in(int j, float x) const { return normalize_ ? norm_.apply(j, x) : x; }
    void hardUpdateTarget() {
        torch::NoGradGuard no_grad;
        const auto src = online_->parameters();
        auto dst = target_->parameters();
        for (size_t i = 0; i < src.size(); ++i) dst[i].copy_(src[i]);
    }
    int state_dim_, action_dim_;
    torch::Device device_;
    QNetwork online_, target_;
    unique_ptr<torch::optim::Adam> optimizer_;
    ReplayBuffer replay_;
    size_t batch_size_;
    double gamma_;
    int target_sync_steps_;
    int training_steps_ = 0;
    bool normalize_ = true;
    RunningNorm norm_;
};

// ----------------------------------------------------------------------------
// GA / parameters
// ----------------------------------------------------------------------------
struct Individual {
    vector<int> chromosome;
    DecodedSolution dec;
    double parentBestF = numeric_limits<double>::quiet_NaN();   // used by S33: F of the better parent
};

// bitmask of the removed set (first k* steps); NP <= 64
inline uint64_t prefixMask(const DecodedSolution& d) {
    uint64_t m = 0;
    for (int t = 0; t < d.kStar && t < (int)d.seq.size(); ++t) m |= (1ull << (d.seq[t] - 1));
    return m;
}

struct Params {
    int pop_size = 100;
    int max_decode_calls = 40000;   // NFE budget (same as the baselines)
    double pc = 0.80;
    double pm = 0.30;
    int tour_k = 2;                 // tournament size
    int n_actions = 5;              // 5 = a1–a5; 7 = plus a6 (relinking toward the removed set of gbest) and a7 (random subassembly deferral)
    int hidden = 64;                // width of the two hidden layers of the Q network

    int delta_s = 3;
    int delta_M = 5;
    int ell_max = 6;

    double kappa = 0.10;
    double xi = 1e-9;
    double r_invalid = -0.10;

    size_t replay_capacity = 20000;
    size_t batch_size = 64;
    double gamma = 0.90;
    double learning_rate = 5e-4;
    int target_sync_steps = 100;

    // ε = max(ε_min, ε0 · η^(H·progress)), progress = NFE used / budget
    // H = 100 -> same decay shape as the old "100 generations, ×0.96 per generation" (reaches 0.05 at about 73% of the budget)
    double epsilon0 = 1.00;
    double epsilon_min = 0.05;
    double epsilon_eta = 0.96;
    double epsilon_horizon = 100.0;

    double log_prob = 0.05;         // sampling rate of the state log (only for configs with logStates)

    bool   normalize_input = true;  // online standardization of the network input (same for all configs)
    double stop_tol = 0.01;         // S26: F(k) >= F(k*)·(1−tol) counts as an "almost as good" stopping point
    double second_peak_band = 0.05; // S27: comparison scale of the second peak height (5% of F(k*))
    int    gain_window = 200;       // S36: mean improvement of each action over its most recent uses

    // ---- budget allocation / diversity (defaults = original behavior) ----
    double p_ls = 1.0;              // probability that an offspring enters the DDQN local operator step (1 = all; lower -> more NFE for the GA)
    bool   dedupe = false;          // true: an offspring duplicating a solution already generated in this generation (removed set + F) -> replaced by a random new individual

    // ---- reward definition ----
    // 0 = original: r = (F_cand − F_x)/|F_x| (may be negative) + κ·[new gbest]
    // 1 = clipped: r = max(0, (F_cand − F_x)/|F_x|) + κ·[new gbest]
    //     reason: the local operator step accepts only improvements; when a candidate is rejected, whether it is worse by 0.1 or by 20,
    //     the effect on the population is the same (only 1 NFE is wasted). The original negative reward penalizes "by how much",
    //     which systematically penalizes high-variance exploratory operators (a7) and tends to unlearn a7 later -> stuck in the wrong basin.
    int    reward_mode = 0;

    // ---- time-to-target: NFE used when gbest first reaches a threshold (recorded only, does not affect the search) ----
    double target_f1 = 373.0;  // time-to-target threshold (recorded only, does not affect the search; not part of the key)
    double target_f2 = 373.7;

    string key() const {            // used to resume the grid
        ostringstream os;
        os << "pc" << pc << "_pm" << pm << "_tk" << tour_k << "_ds" << delta_s << "_dM" << delta_M
           << "_l" << ell_max << "_k" << kappa << "_ri" << r_invalid << "_g" << gamma << "_lr" << learning_rate
           << "_b" << batch_size << "_rc" << replay_capacity << "_ts" << target_sync_steps << "_h" << hidden
           << "_e0" << epsilon0 << "_em" << epsilon_min << "_eh" << epsilon_horizon
           << "_pls" << p_ls << "_dd" << (int)dedupe;
        if (n_actions != 5) os << "_na" << n_actions;   // the key is unchanged for the default 5 -> old grid results can still be resumed
        if (reward_mode != 0) os << "_rm" << reward_mode;
        return os.str();
    }
};

enum class Control { DDQN, RANDOM_OP, GA_ONLY };
inline const char* controlName(Control c) {
    switch (c) { case Control::DDQN: return "DDQN"; case Control::RANDOM_OP: return "RANDOM_OP";
                 default: return "GA_ONLY"; }
}

struct RunResult {
    double best_fitness = -numeric_limits<double>::infinity();
    vector<int> best_chromosome;
    DecodedSolution best_dec;
    double time_sec = 0.0;
    unsigned seed = 0;
    size_t decode_calls = 0;
    size_t best_found_call = 0;
    size_t nfe_to_t1 = 0;          // NFE when gbest first >= target_f1 (0 = not reached)
    size_t nfe_to_t2 = 0;          // NFE when gbest first >= target_f2 (0 = not reached)
    int generations = 0;
    array<array<long long, DDQN_ACTION_DIM>, 10> act_used{};   // [budget decile][action]
    array<array<long long, DDQN_ACTION_DIM>, 10> act_imp{};    // number of times the individual improved
};

inline Individual evaluateChromosome(const vector<int>& chromosome, size_t& calls) {
    ++calls;
    Individual x;
    x.chromosome = chromosome;
    x.dec = decodePermutation(chromosome);
    return x;
}

int tournamentSelect(const vector<Individual>& pop, mt19937& g, int k = 2) {
    uniform_int_distribution<int> D(0, static_cast<int>(pop.size()) - 1);
    const int a = D(g);
    int b = D(g);
    while (b == a && pop.size() > 1) b = D(g);
    int best = (pop[a].dec.F >= pop[b].dec.F) ? a : b;   // identical to the original when k = 2
    for (int t = 2; t < k; ++t) {
        const int c = D(g);
        if (pop[c].dec.F > pop[best].dec.F) best = c;
    }
    return best;
}

pair<vector<int>, vector<int>> orderCrossover(const vector<int>& p1, const vector<int>& p2, mt19937& g) {
    const int n = static_cast<int>(p1.size());
    uniform_int_distribution<int> D(0, n - 1);
    int c1 = D(g), c2 = D(g);
    if (c1 > c2) swap(c1, c2);
    if (c1 == c2) { if (c2 < n - 1) ++c2; else --c1; }
    auto makeChild = [&](const vector<int>& A, const vector<int>& B) {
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
    };
    return {makeChild(p1, p2), makeChild(p2, p1)};
}

void singleInsertionMutation(vector<int>& x, mt19937& g) {
    const int n = static_cast<int>(x.size());
    if (n <= 1) return;
    uniform_int_distribution<int> D(0, n - 1);
    const int from = D(g);
    int to = D(g);
    while (to == from) to = D(g);
    const int gene = x[from];
    x.erase(x.begin() + from);
    x.insert(x.begin() + to, gene);
}

// ----------------------------------------------------------------------------
// DDQN actions a1–a5 (same as the original)
// ----------------------------------------------------------------------------
vector<int> actionLocalSwap(const vector<int>& x, int delta_s, mt19937& g) {
    vector<int> y = x;
    const int n = static_cast<int>(y.size());
    if (n <= 1) return y;
    uniform_int_distribution<int> Di(0, n - 1);
    const int i = Di(g);
    const int L = (std::max)(0, i - (std::max)(1, delta_s));
    const int R = (std::min)(n - 1, i + (std::max)(1, delta_s));
    if (L == R) return y;
    uniform_int_distribution<int> Dj(L, R);
    int j = Dj(g);
    while (j == i) j = Dj(g);
    swap(y[i], y[j]);
    return y;
}

vector<int> actionBoundedInsertion(const vector<int>& x, int delta_M, mt19937& g) {
    vector<int> y = x;
    const int n = static_cast<int>(y.size());
    if (n <= 1) return y;
    uniform_int_distribution<int> Di(0, n - 1);
    const int from = Di(g);
    const int span = (std::max)(1, delta_M);
    const int L = (std::max)(0, from - span);
    const int R = (std::min)(n - 1, from + span);
    if (L == R) return y;
    uniform_int_distribution<int> Dj(L, R);
    int to = Dj(g);
    while (to == from) to = Dj(g);
    if (to < from) rotate(y.begin() + to, y.begin() + from, y.begin() + from + 1);
    else           rotate(y.begin() + from, y.begin() + from + 1, y.begin() + to + 1);
    return y;
}

int argmaxRandomTie(const vector<pair<int,double>>& candidate, mt19937& g, double eps = 1e-15) {
    if (candidate.empty()) return -1;
    double best = -numeric_limits<double>::infinity();
    for (const auto& z : candidate) best = (std::max)(best, z.second);
    if (!(best > eps)) return -1;
    vector<int> ids;
    for (const auto& z : candidate) if (fabs(z.second - best) <= 1e-12) ids.push_back(z.first);
    uniform_int_distribution<int> D(0, static_cast<int>(ids.size()) - 1);
    return ids[D(g)];
}

vector<int> actionDamageSuppression(const Individual& x, int delta_M, int delta_s, mt19937& g) {
    const auto pos = chromosomePositions(x.chromosome);
    const auto tau = decodedSteps(x.dec);
    vector<pair<int,double>> cand;
    for (int i = 1; i <= NP; ++i) {
        if (tau[i] <= 0 || tau[i] > x.dec.kStar) continue;
        if (pos[i] < 0 || pos[i] >= NP - 1) continue;
        cand.push_back({i, damageSourceScore(x.dec, i)});
    }
    const int part = argmaxRandomTie(cand, g);
    if (part < 0) return actionLocalSwap(x.chromosome, delta_s, g);
    vector<int> y = x.chromosome;
    const int p = pos[part];
    const int hi = (std::min)(NP - 1, p + (std::max)(1, delta_M));
    if (hi <= p) return actionLocalSwap(x.chromosome, delta_s, g);
    uniform_int_distribution<int> D(p + 1, hi);
    const int q = D(g);
    const int gene = y[p];
    y.erase(y.begin() + p);
    y.insert(y.begin() + q, gene);
    return y;
}

vector<int> actionValuePriority(const Individual& x, int delta_M, int delta_s, mt19937& g) {
    const auto pos = chromosomePositions(x.chromosome);
    const auto tau = decodedSteps(x.dec);
    vector<pair<int,double>> cand;
    for (int i = 1; i <= NP; ++i) {
        if (PART[i-1].Haz != 0) continue;
        if (tau[i] <= 0 || tau[i] > x.dec.kStar) continue;
        if (pos[i] <= 0) continue;
        cand.push_back({i, valueErosionScore(x.dec, i)});
    }
    const int part = argmaxRandomTie(cand, g);
    if (part < 0) return actionLocalSwap(x.chromosome, delta_s, g);
    vector<int> y = x.chromosome;
    const int p = pos[part];
    const int lo = (std::max)(0, p - (std::max)(1, delta_M));
    if (lo >= p) return actionLocalSwap(x.chromosome, delta_s, g);
    uniform_int_distribution<int> D(lo, p - 1);
    const int q = D(g);
    const int gene = y[p];
    y.erase(y.begin() + p);
    y.insert(y.begin() + q, gene);
    return y;
}

vector<int> actionBoundaryPerturbation(const Individual& x, int ell_max, mt19937& g) {
    vector<int> y = x.chromosome;
    if (!x.dec.valid || NP <= 1) return y;
    const int Lmax = (std::max)(2, (std::min)(ell_max, NP));
    uniform_int_distribution<int> Dell(2, Lmax);
    const int ell = Dell(g);
    const int centered = x.dec.kStar - ((ell - 1) / 2);
    const int b = (std::max)(1, (std::min)(centered, NP - ell + 1));
    vector<int> parts;
    for (int t = b; t <= b + ell - 1; ++t) parts.push_back(x.dec.seq[t-1]);
    const auto posMap = chromosomePositions(x.chromosome);
    vector<int> positions;
    for (int part : parts) positions.push_back(posMap[part]);
    sort(positions.begin(), positions.end());
    vector<int> genes;
    for (int p : positions) genes.push_back(y[p]);
    const vector<int> before = genes;
    for (int attempt = 0; attempt < 5; ++attempt) {
        shuffle(genes.begin(), genes.end(), g);
        if (genes != before) break;
    }
    if (genes == before && genes.size() >= 2) swap(genes[0], genes[1]);
    for (int k = 0; k < ell; ++k) y[positions[k]] = genes[k];
    return y;
}

// ----------------------------------------------------------------------------
// Diagnostics: marginal value / cascade dependence / negative net-value branches (printed by verification programs, not used as actions)
//  marginal m_i = (val_i − cost_i) − R_i·(1 − Dm_i)·R_RC
//        = net gain of removing it before k* − its value when left in the residual product as a recycled part (Dm = accumulated damage before removal)
//  m_i < 0 -> removing this component before k* loses money. Moving it to the end of the chromosome lets the decoder skip it when not needed;
//  if it blocks a component that must be removed later, the decoder still removes it first when necessary (feasibility guaranteed by the decoder).
//  Hazardous components (Haz=1) must be removed and are excluded.
// ----------------------------------------------------------------------------
inline vector<pair<int,double>> prefixMargins(const DecodedSolution& D) {
    vector<pair<int,double>> out;
    if (!D.valid) return out;
    for (int t = 1; t <= D.kStar; ++t) {
        const int i = D.seq[t-1];
        if (PART[i-1].Haz != 0) continue;
        const double dm = D.dmTrace[(size_t)(t-1) * NP + (i-1)];
        const double resid = PART[i-1].R * (1.0 - dm) * R_TIER[RC];
        out.push_back({i, (D.val[t-1] - D.cost[t-1]) - resid});
    }
    return out;
}

inline vector<int> moveToTail(const vector<int>& chr, const vector<char>& sel) {
    vector<int> head, tail;
    head.reserve(chr.size());
    for (int gne : chr) (sel[gne] ? tail : head).push_back(gne);   // both parts keep the original relative order
    head.insert(head.end(), tail.begin(), tail.end());
    return head;
}

// ---- Cascade dependence: which components of the first k* steps can no longer be removed when some components are skipped ----
// Simulates "remove the prefix in the original order but skip the set skip" with the same feasibility rules as the decoder (freeBody + DB_op);
// components that are temporarily not removable are queued and removed once feasible; those still not removable at the end depend on the skip set.
// Bitmask version (same feasibility and liaison update rules as decodePermutationFast), tens of times faster than the State version
inline vector<int> cascadeBlocked(const vector<int>& order, const vector<char>& skip) {
    using namespace fastdec;
    const Tables& T = fastTables();
    uint64_t inP = T.allParts, inL = T.allLias;
    auto blockedOps = [&]() {
        uint64_t bo = 0;
        for (int o = 1; o <= NO; ++o) {
            uint64_t act = T.opLiaMask[o] & inL;
            while (act) { const int l = popLowest(act); if (blkDF(T, l, inP)) { bo |= bitOf(o); break; } }
        }
        return bo;
    };
    auto removePart = [&](int pick) {
        uint64_t ops = opsOfPartF(T, pick, inL), done = 0;
        while (ops) { const int o = popLowest(ops); done |= T.opLiaMask[o]; }
        inP &= ~bitOf(pick);
        inL &= ~(T.partLiaMask[pick] | done);
    };
    vector<int> pending;
    for (int p : order) {
        if (skip[p]) continue;
        pending.push_back(p);
        bool progress = true;
        while (progress && !pending.empty()) {
            progress = false;
            const uint64_t bo = blockedOps();
            for (size_t k = 0; k < pending.size(); ++k) {
                const int q = pending[k];
                if (freeBodyF(T, q, inP) && !(opsOfPartF(T, q, inL) & bo)) {
                    removePart(q); pending.erase(pending.begin() + k); progress = true; break;
                }
            }
        }
    }
    return pending;
}

// Negative net-value "branch": component c together with all components depending on it (not removable without c) forms a group,
// group net value = Σ m_i; if < 0 and the group contains no hazardous component -> removing the whole group before k* loses money.
// The marginal value of a single component is not enough: many low-value, high-cost components are "required passages to high-value components (e.g., 14)";
// their own m < 0, but the whole group (including the high-value components they block) is profitable -> they cannot be deferred.
struct NegGroup { vector<int> parts; double value = 0.0; };

inline vector<NegGroup> negativeBranches(const DecodedSolution& D, bool greedyAll) {
    vector<NegGroup> out;
    if (!D.valid || D.kStar <= 0) return out;
    vector<int> order(D.seq.begin(), D.seq.begin() + D.kStar);
    vector<double> m(NP + 1, 0.0);
    for (const auto& z : prefixMargins(D)) m[z.first] = z.second;
    vector<int> cand;
    for (int i : order) if (PART[i-1].Haz == 0) cand.push_back(i);
    stable_sort(cand.begin(), cand.end(), [&](int a, int b) { return m[a] < m[b]; });

    vector<char> skip(NP + 1, 0);
    for (int c : cand) {
        if (skip[c]) continue;
        vector<char> trial = skip;
        trial[c] = 1;
        const auto blocked = cascadeBlocked(order, trial);
        NegGroup gp;
        gp.parts.push_back(c);
        bool hasHaz = false;
        for (int q : blocked) { gp.parts.push_back(q); if (PART[q-1].Haz != 0) hasHaz = true; }
        if (hasHaz) continue;
        for (int q : gp.parts) gp.value += m[q];
        if (gp.value >= 0) continue;
        if (greedyAll) for (int q : gp.parts) skip[q] = 1;   // a6: accept and accumulate
        out.push_back(std::move(gp));
    }
    return out;
}

// ----------------------------------------------------------------------------
// a6 / a7: phenotype path relinking — move toward the "removed set" of gbest
//  D = { i removed in the first k* steps of x : i not in the removed set of gbest and not hazardous }
//  Move D to the end of the chromosome (the other components keep the relative order of x) -> the decoder naturally stops earlier.
//  Why not use single-component marginal values or feasibility dependence: component values interact in this model (ND/destructive release, Dm propagation);
//  whether a fixing component is present affects whether other components can be removed non-destructively; analytical estimates are badly off (confirmed by the verification program).
//  The gbest actually evaluated in the population serves as evidence of "which components should not be removed", at the cost of only 1 decoding.
//  a6: defer D as a block (jumps to the stopping-point region of gbest at once)
//  (a7 below: random subassembly deferral, responsible for exploration)
// ----------------------------------------------------------------------------
inline vector<char> relinkSet(const Individual& x, const Individual* gb) {
    vector<char> sel(NP + 1, 0);
    if (!gb || !gb->dec.valid || !x.dec.valid) return sel;
    const uint64_t mg = prefixMask(gb->dec);
    for (int t = 1; t <= x.dec.kStar; ++t) {
        const int i = x.dec.seq[t-1];
        if (PART[i-1].Haz == 0 && !(mg & (1ull << (i - 1)))) sel[i] = 1;
    }
    return sel;
}

vector<int> actionRelinkAll(const Individual& x, const Individual* gb, int delta_s, mt19937& g) {
    const auto sel = relinkSet(x, gb);
    if (count(sel.begin(), sel.end(), 1) == 0) return actionLocalSwap(x.chromosome, delta_s, g);
    return moveToTail(x.chromosome, sel);
}

// a7: random subassembly deferral (explores stopping sets, independent of gbest)
//  Start from a non-hazardous component before k* and perform a random BFS along liaisons among the "non-hazardous components removed before k*",
//  collecting L connected components (L ~ U[2, 12]) and moving the group to the end of the chromosome -> tries a stopping set where "this whole subassembly is not removed".
//  Complements a6: a6 can only bring individuals to regions gbest has already found; a7 searches new regions (e.g., jumping from k*≈46 to k*≈39 or 29).
vector<int> actionClusterDefer(const Individual& x, int delta_s, mt19937& g) {
    if (!x.dec.valid) return actionLocalSwap(x.chromosome, delta_s, g);
    vector<char> inP(NP + 1, 0);
    vector<int> pool;
    for (int t = 1; t <= x.dec.kStar; ++t) {
        const int i = x.dec.seq[t-1];
        if (PART[i-1].Haz == 0) { inP[i] = 1; pool.push_back(i); }
    }
    if (pool.size() < 2) return actionLocalSwap(x.chromosome, delta_s, g);
    vector<vector<int>> adj(NP + 1);
    for (int l = 1; l <= NL; ++l) {
        const int a = LIA[l-1].e1, b = LIA[l-1].e2;
        if (a >= 1 && a <= NP && b >= 1 && b <= NP && a != b && inP[a] && inP[b]) {
            adj[a].push_back(b); adj[b].push_back(a);
        }
    }
    uniform_int_distribution<size_t> Ds(0, pool.size() - 1);
    const int maxL = (int)(std::min)((size_t)12, pool.size());
    uniform_int_distribution<int> DL(2, (std::max)(2, maxL));
    const int L = DL(g);
    vector<char> sel(NP + 1, 0);
    vector<int> frontier{pool[Ds(g)]};
    sel[frontier[0]] = 1;
    int got = 1;
    while (got < L && !frontier.empty()) {
        uniform_int_distribution<size_t> Df(0, frontier.size() - 1);
        const size_t k = Df(g);
        const int u = frontier[k];
        vector<int> nb;
        for (int v : adj[u]) if (!sel[v]) nb.push_back(v);
        if (nb.empty()) { frontier.erase(frontier.begin() + k); continue; }
        uniform_int_distribution<size_t> Dn(0, nb.size() - 1);
        const int v = nb[Dn(g)];
        sel[v] = 1; frontier.push_back(v); ++got;
    }
    return moveToTail(x.chromosome, sel);
}

vector<int> applyAction(const Individual& x, int action, const Params& p, mt19937& g,
                        const Individual* gbest = nullptr) {
    switch (action) {
        case 0: return actionLocalSwap(x.chromosome, p.delta_s, g);
        case 1: return actionBoundedInsertion(x.chromosome, p.delta_M, g);
        case 2: return actionDamageSuppression(x, p.delta_M, p.delta_s, g);
        case 3: return actionValuePriority(x, p.delta_M, p.delta_s, g);
        case 4: return actionBoundaryPerturbation(x, p.ell_max, g);
        case 5: return actionRelinkAll(x, gbest, p.delta_s, g);
        case 6: return actionClusterDefer(x, p.delta_s, g);
        default: return x.chromosome;
    }
}

// ----------------------------------------------------------------------------
// State pool S01–S36 and problem-oriented groups
// The network input is fixed at 44 dimensions; inactive states are filled with 0 -> all configs share the same network structure
// ----------------------------------------------------------------------------
using GroupMask = array<bool, NUM_STATES>;

static const array<string, NUM_STATES> STATE_NAME = {
    "S01_ValueErosion",          "S02_GapToGbest",          "S03_StopCrowding",
    "S04_SearchProgress",        "S05_Stagnation",          "S06_FitnessSpread",
    "S07_FitnessRank",           "S08_GenotypeDistBest",    "S09_StopDiversity",
    "S10_HazardDepth",           "S11_PostHazardSlack",     "S12_DamageBurden",
    "S13_DestructivePressure",   "S14_BoundaryFlexibility", "S15_ActiveLiaisonRatio",
    "S16_StopMargin",            "S17_ResidualValueRatio",  "S18_ContinuationPenalty",
    "S19_ImprovementTrend",      "S20_OperatorSuccess(x5)",
    "S21_DamageSourceConc",      "S22_EarlyDamageIndex",    "S23_ErosionConc",
    "S24_ValueOrderAlign",       "S25_CostValueRatio",      "S26_StopAmbiguity",
    "S27_SecondStopPeak",        "S28_StopOffsetToBest",    "S29_DecoderOverride",
    "S30_PhenoDistBest",         "S31_PhenoUniqueness",     "S32_CloneFlag",
    "S33_CrossoverGain",         "S34_NormFitnessInPop",    "S35_NeutralMoveRate",
    "S36_OperatorGain(x5)"
};

struct StateGroup {
    string tag;          // used in the config name
    string title;        // used in the paper description
    vector<int> ids;     // 1-based state id
    bool problemAware;   // true = derived from SDSP-DPP model quantities; false = generic search statistics
};

// Grouping criterion: the model mechanism from which each state is computed
//   HZ hazard/topology/decoding : k_min (mandatory removal of hazardous components), feasible set Ω, liaisons, decoder overriding of the priority order
//   DM damage propagation      : Dm propagation, destructive release β, concentration of damage sources, timing of damage
//   VR recovery value          : RU/RM/RC value tiers, concentration of value loss, consistency between removal order and value, cost/value
//   SP stopping point k*       : F(k) scan curve (margin, flatness, second peak), population k* distribution, k* difference from gbest
//   PH phenotype diversity     : distance and duplication measured on the "removed set" (decoder output) (generic concept computed through the decoder)
//   SD search dynamics (generic)
//   OF operator feedback (generic): success rates of a1–a5, mean improvement, neutral move rate
static const vector<StateGroup> GROUPS = {
    {"HZ", "Hazard, topology & decoding",  {10, 11, 14, 15, 29},        true },
    {"DM", "Damage propagation",           {12, 13, 21, 22},            true },
    {"VR", "Recovery value & economics",   {1, 17, 23, 24, 25},         true },
    {"SP", "Stopping point k*",            {3, 9, 16, 18, 26, 27, 28},  true },
    {"PH", "Phenotype diversity (decoded)",{30, 31, 32},                false},
    {"SD", "Search dynamics (generic)",    {2, 4, 5, 6, 7, 8, 19, 33, 34}, false},
    {"OF", "Operator feedback (generic)",  {20, 35, 36},                false},
};

inline double clip01(double x) { return (std::max)(0.0, (std::min)(1.0, x)); }

struct OperatorHistory {
    array<uint64_t, DDQN_ACTION_DIM> used{}, improved{};
    array<deque<double>, DDQN_ACTION_DIM> gains;   // relative improvements of the most recent W uses (0 if not improved)
    int window = 200;

    array<float, DDQN_ACTION_DIM> rates() const {
        array<float, DDQN_ACTION_DIM> r{};
        for (int a = 0; a < DDQN_ACTION_DIM; ++a)
            r[a] = static_cast<float>((improved[a] + 1.0) / (used[a] + 2.0));   // Beta(1,1)
        return r;
    }
    // S36: mean improvement of each action over its most recent W uses, divided by the maximum of the five -> [0,1] (average-improvement feature of DE-DDQN)
    array<float, DDQN_ACTION_DIM> meanGains() const {
        array<double, DDQN_ACTION_DIM> m{};
        double mx = 0.0;
        for (int a = 0; a < DDQN_ACTION_DIM; ++a) {
            if (!gains[a].empty()) m[a] = accumulate(gains[a].begin(), gains[a].end(), 0.0) / gains[a].size();
            mx = (std::max)(mx, m[a]);
        }
        array<float, DDQN_ACTION_DIM> r{};
        for (int a = 0; a < DDQN_ACTION_DIM; ++a) r[a] = (mx > 0) ? (float)(m[a] / mx) : 0.0f;
        return r;
    }
    void record(int action, bool success, double gain) {
        if (action < 0 || action >= DDQN_ACTION_DIM) return;
        ++used[action];
        if (success) ++improved[action];
        gains[action].push_back((std::max)(0.0, gain));
        if ((int)gains[action].size() > window) gains[action].pop_front();
    }
};

struct PopStats {
    double meanF = 0, stdF = 0, meanK = 0, stdK = 0;
    double maxF = 0, minF = 0;
    vector<pair<uint64_t, double>> pheno;   // (removed-set mask, F)
    double uniqueness = 1.0;                // S31
};

PopStats calcPopStats(const vector<Individual>& pop) {
    PopStats s;
    if (pop.empty()) return s;
    s.maxF = -numeric_limits<double>::infinity();
    s.minF =  numeric_limits<double>::infinity();
    for (const auto& x : pop) {
        s.meanF += x.dec.F; s.meanK += x.dec.kStar;
        s.maxF = (std::max)(s.maxF, x.dec.F); s.minF = (std::min)(s.minF, x.dec.F);
        s.pheno.push_back({prefixMask(x.dec), x.dec.F});
    }
    s.meanF /= pop.size(); s.meanK /= pop.size();
    if (pop.size() > 1) {
        double qf = 0, qk = 0;
        for (const auto& x : pop) {
            qf += (x.dec.F - s.meanF) * (x.dec.F - s.meanF);
            qk += (x.dec.kStar - s.meanK) * (x.dec.kStar - s.meanK);
        }
        s.stdF = sqrt(qf / (pop.size() - 1));
        s.stdK = sqrt(qk / (pop.size() - 1));
    }
    // proportion of unique phenotypes: (removed set, F) identical counts as the same solution
    auto ph = s.pheno;
    sort(ph.begin(), ph.end());
    int uniq = 0;
    for (size_t i = 0; i < ph.size(); ++i)
        if (i == 0 || ph[i].first != ph[i-1].first || fabs(ph[i].second - ph[i-1].second) > 1e-9) ++uniq;
    s.uniqueness = (double)uniq / pop.size();
    return s;
}

struct StateContext {
    const vector<Individual>* pop = nullptr;
    const PopStats* popStats = nullptr;
    const Individual* globalBest = nullptr;
    double globalBestF = 0.0;
    double bestLookback = 0.0;   // gbest about 10 generations ago
    double progress = 0.0;       // NFE used / budget
    double stagnation = 0.0;     // NFE since the last gbest improvement / budget
    double neutralRate = 0.0;    // proportion of ΔF=0 in the local operator steps of the previous generation
    const OperatorHistory* opHist = nullptr;
    const vector<int>* actMap = nullptr;   // j-th network output -> actual action id (0-based); nullptr = identity
    const Params* prm = nullptr;
};

double fitnessAtK(const DecodedSolution& X, int k) {
    if (!X.valid || k < X.kMin || k > NP) return -numeric_limits<double>::infinity();
    double f = 0.0;
    for (int t = 1; t <= k; ++t) f += X.val[t-1] - X.cost[t-1];
    for (int t = k + 1; t <= NP; ++t) {
        const int i = X.seq[t-1];
        const double dm = X.dmTrace[(size_t)k * NP + (i-1)];
        f += (PART[i-1].Haz == 1) ? PART[i-1].R * R_TIER[DP]
                                  : PART[i-1].R * (1.0 - dm) * R_TIER[RC];
    }
    return f;
}

State reconstructStateAtK(const DecodedSolution& X, int k, bool collectBeta, double& avgBeta) {
    State S; S.init();
    double betaSum = 0.0;
    int betaN = 0;
    const int K = (std::max)(0, (std::min)(k, NP));
    for (int t = 1; t <= K; ++t) {
        for (int j = 1; j <= NP; ++j) S.Dm[j] = X.dmTrace[(size_t)(t-1) * NP + (j-1)];
        const int pick = X.seq[t-1];
        const auto ops = opOfPart(pick, S);
        if (collectBeta) {
            for (int o : ops) {
                const int nd = ND_op(o, S);
                const double fr = (nd == 0) ? FR_op(o, S) : 0.0;
                betaSum += nd + (1.0 - nd) * fr;
                ++betaN;
            }
        }
        array<bool, NO+1> done{};
        for (int o : ops) done[o] = true;
        S.inPart[pick] = false;
        for (int l = 1; l <= NL; ++l)
            if (S.inLia[l] && (LIA[l-1].e1 == pick || LIA[l-1].e2 == pick || done[LIA[l-1].op]))
                S.inLia[l] = false;
    }
    for (int j = 1; j <= NP; ++j) S.Dm[j] = X.dmTrace[(size_t)K * NP + (j-1)];
    avgBeta = (betaN > 0) ? betaSum / betaN : 0.0;
    return S;
}

string activeStateString(const GroupMask& mask) {
    ostringstream os;
    bool first = true;
    for (int i = 0; i < NUM_STATES; ++i) if (mask[i]) {
        if (!first) os << '+';
        os << 'S' << setw(2) << setfill('0') << (i + 1);
        first = false;
    }
    return first ? "NONE" : os.str();
}

StateVec buildState(const Individual& x, const StateContext& ctx, const GroupMask& mask, double xi) {
    StateVec s{};
    s.fill(0.0f);
    const int nA = ctx.prm ? ctx.prm->n_actions : 5;
    auto on  = [&](int id) { return mask[id-1]; };
    auto put = [&](int id, double v) { s[stateOffset(id, nA)] = (float)clip01(v); };
    const auto& D = x.dec;
    const int K = D.kStar;
    const PopStats* ps = ctx.popStats;
    const double popRange = ps ? (ps->maxF - ps->minF) : 0.0;

    // ===== original S01–S20 =====
    if (on(1)) {
        const double Vi = idealNonHazardRUValue();
        put(1, (Vi - actualNonHazardRecoveryValue(D)) / (Vi + xi));
    }
    if (on(2)) put(2, (ctx.globalBestF - D.F) / (fabs(ctx.globalBestF) + xi));
    if (on(3) && ctx.pop && !ctx.pop->empty()) {
        int c = 0;
        for (const auto& y : *ctx.pop) if (abs(y.dec.kStar - K) <= 2) ++c;
        put(3, (double)c / ctx.pop->size());
    }
    if (on(4)) put(4, ctx.progress);
    if (on(5)) put(5, ctx.stagnation);
    if (on(6) && ps) put(6, ps->stdF / (fabs(ps->meanF) + xi));
    if (on(7) && ctx.pop && !ctx.pop->empty()) {
        int better = 0;
        for (const auto& y : *ctx.pop) if (y.dec.F > D.F) ++better;
        put(7, (double)better / ctx.pop->size());
    }
    if (on(8) && ctx.globalBest && ctx.globalBest->chromosome.size() == x.chromosome.size()) {
        int diff = 0;
        for (int p = 0; p < NP; ++p) if (x.chromosome[p] != ctx.globalBest->chromosome[p]) ++diff;
        put(8, (double)diff / NP);
    }
    if (on(9) && ps) put(9, 2.0 * ps->stdK / (double)NP);
    if (on(10)) put(10, (double)D.kMin / NP);
    if (on(11)) put(11, (double)(K - D.kMin) / NP);
    if (on(12)) {
        double num = 0.0, den = 0.0;
        for (int t = K + 1; t <= NP; ++t) {
            const int i = D.seq[t-1];
            if (PART[i-1].Haz != 0) continue;
            num += PART[i-1].R * D.dmTrace[(size_t)K * NP + (i-1)];
            den += PART[i-1].R;
        }
        put(12, num / (den + xi));
    }
    if (on(13) || on(14) || on(15)) {
        double avgBeta = 0.0;
        State S = reconstructStateAtK(D, K, on(13), avgBeta);
        if (on(13)) put(13, avgBeta);
        if (on(14)) {
            const int rem = NP - K;
            put(14, (rem > 0) ? (double)feasibleSet(S).size() / rem : 0.0);
        }
        if (on(15)) {
            int active = 0;
            for (int l = 1; l <= NL; ++l) if (S.inLia[l]) ++active;
            put(15, (double)active / NL);
        }
    }
    if (on(16)) {
        double neigh = -numeric_limits<double>::infinity();
        if (K > D.kMin) neigh = (std::max)(neigh, fitnessAtK(D, K - 1));
        if (K < NP)     neigh = (std::max)(neigh, fitnessAtK(D, K + 1));
        put(16, isfinite(neigh) ? (D.F - neigh) / (fabs(D.F) + xi) : 0.0);
    }
    if (on(17)) {
        double residual = 0.0, total = 0.0;
        for (int i = 1; i <= NP; ++i)
            total += (PART[i-1].Haz == 1) ? PART[i-1].R * R_TIER[DP] : PART[i-1].R * R_TIER[RU];
        for (int t = K + 1; t <= NP; ++t) {
            const int i = D.seq[t-1];
            const double dm = D.dmTrace[(size_t)K * NP + (i-1)];
            residual += (PART[i-1].Haz == 1) ? PART[i-1].R * R_TIER[DP]
                                             : PART[i-1].R * (1.0 - dm) * R_TIER[RC];
        }
        put(17, residual / (total + xi));
    }
    if (on(18)) put(18, (K < NP) ? (D.F - fitnessAtK(D, K + 1)) / (fabs(D.F) + xi) : 0.0);
    if (on(19)) put(19, (ctx.globalBestF - ctx.bestLookback) / (fabs(ctx.globalBestF) + xi));
    if (on(20) && ctx.opHist) {
        const auto q = ctx.opHist->rates();
        for (int a = 0; a < nA; ++a) s[stateOffset(20, nA) + a] = q[ctx.actMap ? (*ctx.actMap)[a] : a];
    }

    // ===== added S21–S36 =====
    // S21 concentration of damage sources: share of the total Dm increase in the first k* steps caused by a single component
    //     high -> damage is caused mainly by one component; a3 (moving the damage source later) has a clear target
    if (on(21)) {
        double mx = 0.0, sum = 0.0;
        for (int t = 1; t <= K; ++t) {
            const double sc = damageSourceScore(D, D.seq[t-1]);
            mx = (std::max)(mx, sc); sum += sc;
        }
        put(21, sum > xi ? mx / sum : 0.0);
    }
    // S22 early-damage index: Σ_t ΔDm(t)·(1−(t−1)/k*) / Σ_t ΔDm(t)
    //     high -> damage concentrates early in the sequence; components removed later all suffer it -> value loss is amplified
    if (on(22)) {
        double w = 0.0, sum = 0.0;
        for (int t = 1; t <= K; ++t) {
            double inc = 0.0;
            const size_t a = (size_t)t * NP, b = (size_t)(t-1) * NP;
            for (int j = 0; j < NP; ++j) inc += (std::max)(0.0, D.dmTrace[a + j] - D.dmTrace[b + j]);
            sum += inc;
            w += inc * (1.0 - (double)(t - 1) / (std::max)(1, K));
        }
        put(22, sum > xi ? w / sum : 0.0);
    }
    // S23 concentration of value loss: max valueErosionScore / Σ valueErosionScore (non-hazardous components of the first k* steps)
    //     high -> a single high-value component is dragged down by damage; a4 (moving it earlier) has a clear target
    if (on(23)) {
        double mx = 0.0, sum = 0.0;
        for (int t = 1; t <= K; ++t) {
            const int i = D.seq[t-1];
            if (PART[i-1].Haz != 0) continue;
            const double sc = valueErosionScore(D, i);
            mx = (std::max)(mx, sc); sum += sc;
        }
        put(23, sum > xi ? mx / sum : 0.0);
    }
    // S24 order-value consistency: Spearman ρ between removal step and component value R for the non-hazardous components of the first k* steps
    //     mapped to (1−ρ)/2 -> 1 = high-value components are removed first (removed earlier = less accumulated damage)
    if (on(24)) {
        vector<pair<double,double>> tv;   // (step, R)
        for (int t = 1; t <= K; ++t) {
            const int i = D.seq[t-1];
            if (PART[i-1].Haz == 0) tv.push_back({(double)t, PART[i-1].R});
        }
        double v = 0.5;
        if (tv.size() >= 3) {
            auto rankOf = [](vector<double> a) {
                const size_t n = a.size();
                vector<size_t> id(n); iota(id.begin(), id.end(), 0);
                sort(id.begin(), id.end(), [&](size_t p, size_t q) { return a[p] < a[q]; });
                vector<double> r(n);
                for (size_t i = 0; i < n;) {           // ties get the average rank
                    size_t j = i;
                    while (j + 1 < n && a[id[j+1]] == a[id[i]]) ++j;
                    for (size_t k = i; k <= j; ++k) r[id[k]] = 0.5 * (i + j);
                    i = j + 1;
                }
                return r;
            };
            vector<double> A, B;
            for (auto& z : tv) { A.push_back(z.first); B.push_back(z.second); }
            const auto ra = rankOf(A), rb = rankOf(B);
            const double ma = accumulate(ra.begin(), ra.end(), 0.0) / ra.size();
            const double mb = accumulate(rb.begin(), rb.end(), 0.0) / rb.size();
            double sab = 0, saa = 0, sbb = 0;
            for (size_t i = 0; i < ra.size(); ++i) {
                sab += (ra[i]-ma)*(rb[i]-mb); saa += (ra[i]-ma)*(ra[i]-ma); sbb += (rb[i]-mb)*(rb[i]-mb);
            }
            if (saa > 0 && sbb > 0) v = (1.0 - sab / sqrt(saa * sbb)) / 2.0;
        }
        put(24, v);
    }
    // S25 cost/value ratio: Σcost / Σval of the first k* steps -> economic efficiency of disassembly
    if (on(25)) {
        double c = 0, v = 0;
        for (int t = 1; t <= K; ++t) { c += D.cost[t-1]; v += D.val[t-1]; }
        put(25, v > xi ? c / v : 1.0);
    }
    // S26–S27 shape of the stopping curve (scan F(k), k = k_min..NP)
    if ((on(26) || on(27)) && D.valid) {
        const double tol = ctx.prm ? ctx.prm->stop_tol : 0.01;
        const double band = ctx.prm ? ctx.prm->second_peak_band : 0.05;
        int nearCnt = 0, total = 0;
        double second = -numeric_limits<double>::infinity();
        for (int k = D.kMin; k <= NP; ++k) {
            const double fk = fitnessAtK(D, k);
            ++total;
            if (fk >= D.F - tol * fabs(D.F)) ++nearCnt;
            if (abs(k - K) >= 3) second = (std::max)(second, fk);
        }
        // S26 stopping-point ambiguity: share of k that are "almost as good as k*" -> high = flat curve, stopping anywhere is similar
        if (on(26)) put(26, total > 0 ? (double)(nearCnt - 1) / (std::max)(1, total - 1) : 0.0);
        // S27 second peak height: how close the best F(k) at least 3 steps from k* is to F(k*) -> high = a competing stopping point exists, a5 may jump to it
        if (on(27)) put(27, isfinite(second) ? 1.0 - (D.F - second) / (band * fabs(D.F) + xi) : 0.0);
    }
    // S28 stopping-point difference from gbest: 0.5 + (k*_x − k*_gbest)/(2·NP) -> <0.5 stops too early, >0.5 stops too late
    if (on(28) && ctx.globalBest) put(28, 0.5 + (double)(K - ctx.globalBest->dec.kStar) / (2.0 * NP));
    // S29 decoder override strength: share of pairs in the first k* steps whose removal order is opposite to their chromosome priority order
    //     high -> feasibility constraints heavily rewrite the priority order; small perturbations (a1/a2) are mostly neutral moves
    if (on(29) && K >= 2) {
        const auto pos = chromosomePositions(x.chromosome);
        long long inv = 0;
        for (int t = 0; t < K; ++t)
            for (int u = t + 1; u < K; ++u)
                if (pos[D.seq[t]] > pos[D.seq[u]]) ++inv;
        put(29, (double)inv / (0.5 * K * (K - 1)));
    }
    // S30 phenotype distance: 1 − Jaccard(removed set_x, removed set_gbest)
    //     complements S08 (chromosome Hamming): many chromosomes decode to the same solution, so the phenotype distance is the true distance
    const uint64_t mx = prefixMask(D);
    if (on(30) && ctx.globalBest) {
        const uint64_t mg = prefixMask(ctx.globalBest->dec);
        const int uni = std::popcount(mx | mg);
        put(30, uni > 0 ? 1.0 - (double)std::popcount(mx & mg) / uni : 0.0);
    }
    // S31 proportion of unique phenotypes in the population (population level)
    if (on(31) && ps) put(31, ps->uniqueness);
    // S32 duplicate flag: this offspring's (removed set, F) already appears in the population -> 1 (corresponds to the unseen flag of DRLH)
    if (on(32) && ps) {
        bool dup = false;
        for (const auto& z : ps->pheno)
            if (z.first == mx && fabs(z.second - D.F) <= 1e-9) { dup = true; break; }
        put(32, dup ? 1.0 : 0.0);
    }
    // S33 crossover gain: 0.5 + 0.5·tanh((F_child − F_better parent)/population F range)
    if (on(33) && !std::isnan(x.parentBestF))
        put(33, 0.5 + 0.5 * tanh((D.F - x.parentBestF) / (popRange + xi)));
    // S34 normalized fitness within the population (F − F_min)/(F_max − F_min) (feature 1 of DE-DDQN)
    if (on(34) && ps) put(34, popRange > xi ? (D.F - ps->minF) / popRange : 1.0);
    // S35 neutral move rate (population level): share of ΔF = 0 in the local operator steps of the previous generation (neutrality of the fitness landscape)
    if (on(35)) put(35, ctx.neutralRate);
    // S36 mean improvement of each action (5 channels)
    if (on(36) && ctx.opHist) {
        const auto q = ctx.opHist->meanGains();
        for (int a = 0; a < nA; ++a) s[stateOffset(36, nA) + a] = q[ctx.actMap ? (*ctx.actMap)[a] : a];
    }
    return s;
}

// ----------------------------------------------------------------------------
// Ablation configs
// ----------------------------------------------------------------------------
struct AblationConfig {
    string name;
    GroupMask mask{};
    Control ctrl = Control::DDQN;
    double gammaOverride = -1.0;   // <0 -> use Params::gamma
    bool logStates = false;
    int nActions = -1;             // <0 -> use Params::n_actions; 5 or 7
    vector<int> actions;           // action set mask (1-based, e.g., {1,2,4,5,6,7}); empty = the first n_actions
    bool hasParams = false;        // true -> this config uses its own Params (confirmation experiment: each with the parameters selected by its grid)
    Params params;
    vector<double> randWeights;    // for RANDOM_OP: sampling weights of the actions (in the order of actions); empty = uniform
    int  stateSet = 0;             // 0 = 7s2a s1..s7 packing; 1 = v5 compact set [REL, S28, S05]
    bool useRel = false;           // v5: include REL (A1 applicability) in the input
    bool ruleRel = false;          // RANDOM_OP override: A2 iff REL == 0, else A1 (hand-crafted rule)
};

GroupMask maskNone() { GroupMask m{}; m.fill(false); return m; }
GroupMask maskAll()  { GroupMask m{}; m.fill(true);  return m; }
GroupMask maskOf(const vector<int>& ids) { auto m = maskNone(); for (int id : ids) m[id-1] = true; return m; }
GroupMask maskGroups(bool problemAware) {
    auto m = maskNone();
    for (const auto& gr : GROUPS) if (gr.problemAware == problemAware) for (int id : gr.ids) m[id-1] = true;
    return m;
}

vector<int> parseIds(const string& s) {   // "S01,S12,13" → {1,12,13}
    vector<int> ids;
    string tok;
    stringstream ss(s);
    while (getline(ss, tok, ',')) {
        tok.erase(remove_if(tok.begin(), tok.end(), [](char c){ return c=='S'||c=='s'||c==' '; }), tok.end());
        if (tok.empty()) continue;
        const int id = stoi(tok);
        if (id < 1 || id > NUM_STATES) throw runtime_error("state id must be in 1–36: " + tok);
        ids.push_back(id);
    }
    sort(ids.begin(), ids.end());
    ids.erase(unique(ids.begin(), ids.end()), ids.end());
    if (ids.empty()) throw runtime_error("state list is empty");
    return ids;
}

string idsTag(const vector<int>& ids) {
    ostringstream os;
    for (int id : ids) os << 'S' << setw(2) << setfill('0') << id;
    return os.str();
}


// ----------------------------------------------------------------------------
// One run
// ----------------------------------------------------------------------------
// The state log always uses the column layout of 7 action channels (column a of S20/S36 = actual action a+1; 0 for actions not in the set)
inline string canonicalStateRow(const StateVec& s, int nA, const vector<int>& actMap) {
    ostringstream os;
    os << setprecision(5) << fixed;
    for (int id = 1; id <= NUM_STATES; ++id) {
        const int off = stateOffset(id, nA);
        if (id == 20 || id == 36) {
            array<float, DDQN_ACTION_DIM> ch{};
            for (int j = 0; j < nA; ++j) ch[actMap[j]] = s[off + j];
            for (int a = 0; a < DDQN_ACTION_DIM; ++a) os << ',' << ch[a];
        } else os << ',' << s[off];
    }
    return os.str();
}

RunResult runOnce(const Params& p0, unsigned seed, const AblationConfig& cfg, vector<string>& stateLog) {
    Params p = p0;
    if (cfg.nActions > 0) p.n_actions = cfg.nActions;
    if (p.n_actions < 1 || p.n_actions > DDQN_ACTION_DIM) throw runtime_error("n_actions must be in 1–7");
    vector<int> actMap;                    // network output index -> actual action id (0-based)
    if (!cfg.actions.empty()) {
        for (int id : cfg.actions) {
            if (id < 1 || id > DDQN_ACTION_DIM) throw runtime_error("action id must be in 1–7");
            actMap.push_back(id - 1);
        }
    } else {
        for (int a = 0; a < p.n_actions; ++a) actMap.push_back(a);
    }
    p.n_actions = (int)actMap.size();
    if (!cfg.randWeights.empty() && cfg.randWeights.size() != actMap.size())
        throw runtime_error(cfg.name + ": the number of randWeights must equal the number of actions");
    const auto tic = chrono::high_resolution_clock::now();
    mt19937 g(seed);
    mt19937 logRng(seed ^ 0x9E3779B9u);   // for log sampling; does not disturb the main random stream
    uniform_real_distribution<double> U(0.0, 1.0);
    const size_t budget = static_cast<size_t>(p.max_decode_calls);
    const bool useDDQN = (cfg.ctrl == Control::DDQN);

    unique_ptr<DDQNAgent> ddqn;
    if (useDDQN) {
        lock_guard<mutex> lk(gTorchInitMutex);
        torch::manual_seed(static_cast<int64_t>(seed));
        ddqn = make_unique<DDQNAgent>(stateDim(p.n_actions), p.n_actions, torch::Device(torch::kCPU),
                                      p.replay_capacity, p.batch_size,
                                      cfg.gammaOverride >= 0 ? cfg.gammaOverride : p.gamma,
                                      p.learning_rate, p.target_sync_steps, p.normalize_input, p.hidden);
    }

    RunResult r;
    r.seed = seed;
    size_t calls = 0;
    auto budgetLeft = [&] { return calls < budget; };
    auto progress   = [&] { return (std::min)(1.0, (double)calls / budget); };
    auto decile     = [&] { return (std::min)(9, (int)(10.0 * calls / budget)); };

    vector<int> base(NP);
    iota(base.begin(), base.end(), 1);
    vector<Individual> pop;
    pop.reserve(p.pop_size);
    double gbestF = -numeric_limits<double>::infinity();
    Individual gbest;
    size_t lastImproveCall = 0;
    OperatorHistory opHist;
    opHist.window = p.gain_window;
    double neutralRate = 0.0;   // S35: neutral move rate of the local operator steps in the previous generation

    auto tryUpdateBest = [&](const Individual& x) {
        if (x.dec.F > gbestF) {
            gbestF = x.dec.F;
            gbest = x;
            lastImproveCall = calls;
            r.best_found_call = calls;
            if (!r.nfe_to_t1 && gbestF >= p.target_f1) r.nfe_to_t1 = calls;
            if (!r.nfe_to_t2 && gbestF >= p.target_f2) r.nfe_to_t2 = calls;
        }
    };

    while ((int)pop.size() < p.pop_size && budgetLeft()) {
        vector<int> chr = base;
        shuffle(chr.begin(), chr.end(), g);
        Individual x = evaluateChromosome(chr, calls);
        if (!x.dec.valid) continue;
        tryUpdateBest(x);
        pop.push_back(std::move(x));
    }
    if ((int)pop.size() != p.pop_size) throw runtime_error("the initial population cannot be generated within the budget");

    vector<double> history{gbestF};
    int gen = 0;

    while (budgetLeft()) {
        ++gen;
        const double epsilon = (std::max)(p.epsilon_min,
            p.epsilon0 * pow(p.epsilon_eta, p.epsilon_horizon * progress()));
        const PopStats ps = calcPopStats(pop);
        const double lookback = history[(size_t)(std::max)(0, (int)history.size() - 10)];
        Individual elite = *max_element(pop.begin(), pop.end(),
            [](const Individual& a, const Individual& b) { return a.dec.F < b.dec.F; });

        auto makeCtx = [&]() {
            StateContext ctx;
            ctx.pop = &pop; ctx.popStats = &ps; ctx.prm = &p;
            ctx.neutralRate = neutralRate;
            ctx.globalBest = &gbest; ctx.globalBestF = gbestF;
            ctx.bestLookback = lookback;
            ctx.progress = progress();
            ctx.stagnation = (std::min)(1.0, (double)(calls - lastImproveCall) / budget);
            ctx.opHist = &opHist;
            ctx.actMap = &actMap;
            return ctx;
        };

        // ---- GA: tournament + OX + insertion mutation ----
        vector<Individual> offspring;
        vector<StateVec> states;
        offspring.reserve(p.pop_size - 1);
        vector<pair<uint64_t, double>> seen;           // for dedupe: (removed set, F) already generated in this generation
        if (p.dedupe) seen.push_back({prefixMask(elite.dec), elite.dec.F});
        auto isDup = [&](const Individual& c) {
            const uint64_t m = prefixMask(c.dec);
            for (const auto& z : seen) if (z.first == m && fabs(z.second - c.dec.F) <= 1e-9) return true;
            return false;
        };
        while ((int)offspring.size() < p.pop_size - 1 && budgetLeft()) {
            const int ia = tournamentSelect(pop, g, p.tour_k);
            const int ib = tournamentSelect(pop, g, p.tour_k);
            vector<int> c1 = pop[ia].chromosome, c2 = pop[ib].chromosome;
            if (U(g) < p.pc) {
                auto ch = orderCrossover(pop[ia].chromosome, pop[ib].chromosome, g);
                c1 = std::move(ch.first); c2 = std::move(ch.second);
            }
            if (U(g) < p.pm) singleInsertionMutation(c1, g);
            if (U(g) < p.pm) singleInsertionMutation(c2, g);

            for (int k = 0; k < 2; ++k) {
                if ((int)offspring.size() >= p.pop_size - 1 || !budgetLeft()) break;
                Individual child = evaluateChromosome(k == 0 ? c1 : c2, calls);
                if (!child.dec.valid) continue;
                child.parentBestF = (std::max)(pop[ia].dec.F, pop[ib].dec.F);
                tryUpdateBest(child);
                if (p.dedupe) {
                    if (isDup(child) && budgetLeft()) {       // duplicate -> random new individual (costs 1 more NFE)
                        vector<int> chr = base;
                        shuffle(chr.begin(), chr.end(), g);
                        Individual imm = evaluateChromosome(chr, calls);
                        if (imm.dec.valid) { tryUpdateBest(imm); child = std::move(imm); }
                    }
                    seen.push_back({prefixMask(child.dec), child.dec.F});
                }
                if (useDDQN) states.push_back(buildState(child, makeCtx(), cfg.mask, p.xi));
                offspring.push_back(std::move(child));
            }
        }

        // ---- local operator step (skipped by GA_ONLY, the whole budget goes to the GA) ----
        if (cfg.ctrl != Control::GA_ONLY) {
            vector<int> actions(offspring.size());
            vector<char> greedy(offspring.size(), 0);
            if (useDDQN) {
                actions = ddqn->selectActionsBatch(states, epsilon, g, greedy);
            } else if (!cfg.randWeights.empty()) {   // random control with fixed frequencies, independent of the state
                discrete_distribution<int> A(cfg.randWeights.begin(), cfg.randWeights.end());
                for (auto& a : actions) a = A(g);
            } else {
                uniform_int_distribution<int> A(0, p.n_actions - 1);
                for (auto& a : actions) a = A(g);
            }

            int nApplied = 0, nNeutral = 0;
            for (size_t i = 0; i < offspring.size(); ++i) {
                if (!budgetLeft()) break;
                if (p.p_ls < 1.0 && U(g) >= p.p_ls) continue;   // this offspring skips the local operator step
                Individual& x = offspring[i];
                const int j = actions[i];          // network output index
                const int a = actMap[j];           // actual action id (0-based)
                const int dcl = decile();
                const double Fbefore = x.dec.F;
                const double gbestBefore = gbestF;

                if (useDDQN && cfg.logStates && U(logRng) < p.log_prob) {
                    ostringstream os;
                    os << cfg.name << ',' << seed << ',' << fixed << setprecision(4) << progress()
                       << ',' << a << ',' << (int)greedy[i];
                    os << canonicalStateRow(states[i], p.n_actions, actMap);
                    stateLog.push_back(os.str());
                }

                Individual cand = evaluateChromosome(applyAction(x, a, p, g, &gbest), calls);
                double reward = p.r_invalid;
                bool improved = false;
                double gain = 0.0;
                ++nApplied;
                if (cand.dec.valid) {
                    gain = (cand.dec.F - Fbefore) / (fabs(Fbefore) + p.xi);
                    if (fabs(cand.dec.F - Fbefore) <= 1e-12) ++nNeutral;
                    cand.parentBestF = x.parentBestF;
                    reward = (cand.dec.F - Fbefore) / (fabs(Fbefore) + p.xi);
                    if (p.reward_mode == 1 && reward < 0.0) reward = 0.0;   // rejected candidates always get 0 (see Params::reward_mode)
                    if (cand.dec.F > gbestBefore) reward += p.kappa;
                    improved = (cand.dec.F > Fbefore);
                    tryUpdateBest(cand);
                    if (improved) x = std::move(cand);
                }
                opHist.record(a, improved, gain);
                ++r.act_used[dcl][a];
                if (improved) ++r.act_imp[dcl][a];

                if (useDDQN) {
                    const StateVec ns = buildState(x, makeCtx(), cfg.mask, p.xi);
                    ddqn->remember(states[i], j, (float)reward, ns);
                    ddqn->trainOneBatch(g);
                }
            }
            if (nApplied > 0) neutralRate = (double)nNeutral / nApplied;
        }

        vector<Individual> next;
        next.reserve(p.pop_size);
        next.push_back(std::move(elite));
        for (auto& x : offspring) next.push_back(std::move(x));
        pop = std::move(next);
        history.push_back(gbestF);
    }

    r.best_fitness = gbestF;
    r.best_chromosome = gbest.chromosome;
    r.best_dec = gbest.dec;
    r.decode_calls = calls;
    r.generations = gen;
    r.time_sec = chrono::duration<double>(chrono::high_resolution_clock::now() - tic).count();
    return r;
}