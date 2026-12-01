#pragma once
// ============================================================================
//  GA + DDQN 核心（desk fan SDSP-DPP）：DDQN、GA、a1–a5、狀態池 S01–S36、runOnce
//  由 deskfan_state_ablation_v2.cpp 與 deskfan_ga_ddqn_grid.cpp 共用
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

// 狀態池 S01–S36：S20、S36 各 nA 個通道（每個 action 一個），其餘各 1 維
//   nA = 5（a1–a5）→ 網路輸入 44 維（和先前結果完全相同）
//   nA = 7（a1–a7，a6 表現型重連、a7 隨機子組件後移）→ 網路輸入 48 維
// 記憶體中的 StateVec 一律開最大 48 維；網路只吃前 stateDim(nA) 維
static constexpr int NUM_STATES      = 36;
static constexpr int DDQN_ACTION_DIM = 7;                            // action 數上限
static constexpr int DDQN_STATE_DIM  = 34 + 2 * DDQN_ACTION_DIM;   // 48（緩衝區大小）

inline int stateDim(int nA) { return 34 + 2 * nA; }
inline int stateWidth(int id, int nA = 5) { return (id == 20 || id == 36) ? nA : 1; }
inline int stateOffset(int id, int nA = 5) {   // id 為 1-based
    int off = 0;
    for (int k = 1; k < id; ++k) off += stateWidth(k, nA);
    return off;
}

static mutex gTorchInitMutex;   // torch::manual_seed 是全域的 → 建網路時鎖住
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
        sort(idx.begin(), idx.end());                   // 固定順序 → 跨平台可重現
        vector<Transition> batch;
        batch.reserve(B);
        for (size_t i : idx) batch.push_back(buffer_[i]);
        return batch;
    }
private:
    size_t capacity_;
    deque<Transition> buffer_;
};

// 線上輸入標準化（Welford）：各維 (x-μ)/σ，截在 ±5
// 目的：S02、S06、S16 等特徵原始值域很窄（~0.01），不標準化的話網路幾乎看不到它們，
//       消融會把「尺度太小」誤判成「沒資訊」。σ≈0 的維度（被 mask 的、常數的）輸出 0。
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

    // greedy[i] = 1 表示第 i 個動作由網路 argmax 決定（非 ε 隨機）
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
            if (gamma_ > 0.0) {   // Double DQN: online 選 a*，target 評估 a*
                const auto next_actions = online_->forward(next_states).argmax(1, true);
                const auto next_q = target_->forward(next_states).gather(1, next_actions).squeeze(1);
                target_q = rewards + static_cast<float>(gamma_) * next_q;
            } else {
                target_q = rewards;   // γ=0：退化成 contextual bandit（對照組用）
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
// GA / 參數
// ----------------------------------------------------------------------------
struct Individual {
    vector<int> chromosome;
    DecodedSolution dec;
    double parentBestF = numeric_limits<double>::quiet_NaN();   // S33 用：較好父代的 F
};

// 已拆集合（前 k* 步）的 bitmask；NP ≤ 64
inline uint64_t prefixMask(const DecodedSolution& d) {
    uint64_t m = 0;
    for (int t = 0; t < d.kStar && t < (int)d.seq.size(); ++t) m |= (1ull << (d.seq[t] - 1));
    return m;
}

struct Params {
    int pop_size = 100;
    int max_decode_calls = 40000;   // NFE 預算（和 baseline 相同）
    double pc = 0.80;
    double pm = 0.30;
    int tour_k = 2;                 // tournament 大小
    int n_actions = 5;              // 5 = a1–a5；7 = 再加 a6（向 gbest 已拆集合重連）、a7（隨機子組件後移）
    int hidden = 64;                // Q 網路兩層隱藏層寬度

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

    // ε = max(ε_min, ε0 · η^(H·進度))，進度 = 已用 NFE / 預算
    // H = 100 → 和舊版「100 代、每代 ×0.96」的衰減曲線形狀相同（約 73% 預算時降到 0.05）
    double epsilon0 = 1.00;
    double epsilon_min = 0.05;
    double epsilon_eta = 0.96;
    double epsilon_horizon = 100.0;

    double log_prob = 0.05;         // state log 抽樣率（只對 logStates 的 config）

    bool   normalize_input = true;  // 網路輸入線上標準化（所有 config 一致）
    double stop_tol = 0.01;         // S26：F(k) ≥ F(k*)·(1−tol) 視為「差不多好」的停止點
    double second_peak_band = 0.05; // S27：第二峰高度的比較尺度（F(k*) 的 5%）
    int    gain_window = 200;       // S36：每個 action 最近幾次的平均改善幅度

    // ---- 預算分配 / 多樣性（預設值 = 原本行為）----
    double p_ls = 1.0;              // 每個子代進入 DDQN 局部算子步的機率（1 = 全部；越低 → 越多 NFE 給 GA）
    bool   dedupe = false;          // true：子代與本代已產生的解（已拆集合＋F）重複 → 換成隨機新個體

    // ---- 獎勵定義 ----
    // 0 = 原本：r = (F_cand − F_x)/|F_x|（可為負）＋κ·[新 gbest]
    // 1 = 截斷：r = max(0, (F_cand − F_x)/|F_x|)＋κ·[新 gbest]
    //     理由：局部算子步是「改善才接受」，候選解被拒絕時，不論它差 0.1 還是差 20，
    //     對族群的影響都一樣（只浪費 1 次 NFE）。原本的負獎勵會按「差多少」懲罰，
    //     等於系統性懲罰高變異的探索型算子（a7），容易在後期把 a7 學掉 → 卡在錯的盆地。
    int    reward_mode = 0;

    // ---- 到達時間（time-to-target）：gbest 第一次達到門檻時已用的 NFE（只記錄，不影響搜尋）----
    double target_f1 = 373.0;  // 到達時間門檻（只記錄，不影響搜尋；不進 key）
    double target_f2 = 373.7;

    string key() const {            // 網格續跑用
        ostringstream os;
        os << "pc" << pc << "_pm" << pm << "_tk" << tour_k << "_ds" << delta_s << "_dM" << delta_M
           << "_l" << ell_max << "_k" << kappa << "_ri" << r_invalid << "_g" << gamma << "_lr" << learning_rate
           << "_b" << batch_size << "_rc" << replay_capacity << "_ts" << target_sync_steps << "_h" << hidden
           << "_e0" << epsilon0 << "_em" << epsilon_min << "_eh" << epsilon_horizon
           << "_pls" << p_ls << "_dd" << (int)dedupe;
        if (n_actions != 5) os << "_na" << n_actions;   // 預設 5 時 key 不變 → 舊網格結果仍可續跑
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
    size_t nfe_to_t1 = 0;          // gbest 第一次 ≥ target_f1 時的 NFE（0 = 沒達到）
    size_t nfe_to_t2 = 0;          // gbest 第一次 ≥ target_f2 時的 NFE（0 = 沒達到）
    int generations = 0;
    array<array<long long, DDQN_ACTION_DIM>, 10> act_used{};   // [預算十分位][action]
    array<array<long long, DDQN_ACTION_DIM>, 10> act_imp{};    // 讓個體變好的次數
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
    int best = (pop[a].dec.F >= pop[b].dec.F) ? a : b;   // k = 2 時和原版完全相同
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
// DDQN actions a1–a5（和原版相同）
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
// 診斷用：邊際 / 串聯依賴 / 負淨值分支（驗證程式印表用，不作為 action）
//  邊際 m_i = (val_i − cost_i) − R_i·(1 − Dm_i)·R_RC
//        ＝ 在 k* 前拆掉的淨收益 − 留在殘體按回收件計價的價值（Dm 取拆卸前的累積破壞）
//  m_i < 0 → 這個零件在 k* 前拆是虧的。把它排到染色體尾端，decoder 會在不需要時不拆它；
//  若它擋住後面要拆的零件，decoder 仍會在需要時先拆（可行性由 decoder 保證）。
//  危害件（Haz=1）必拆，不列入。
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
    for (int gne : chr) (sel[gne] ? tail : head).push_back(gne);   // 兩邊都保留原相對順序
    head.insert(head.end(), tail.begin(), tail.end());
    return head;
}

// ---- 串聯依賴（cascade）：跳過某些零件時，前 k* 步還有哪些零件會拆不到 ----
// 用 decoder 同一套可行性（freeBody + DB_op）模擬「照原順序拆 prefix，但跳過 skip 集合」；
// 暫時拆不到的零件先排隊，之後可行了就拆；最後仍拆不到的 = 依賴 skip 集合的零件。
// 位元遮罩版（和 decodePermutationFast 相同的可行性與 liaison 更新規則），比 State 版快約數十倍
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

// 負淨值「分支」：把零件 c 連同所有依賴它的零件（拿掉 c 就拆不到的）視為一組，
// 組淨值 = Σ m_i；< 0 且組內沒有危害件 → 這整組在 k* 前拆是虧的。
// 單一零件的邊際不夠：很多低價值高成本零件是「通往高價值零件（例如 14）的必經件」，
// 它們自己 m<0，但整組（含被它擋住的高價值件）是賺的 → 不能後移。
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
        if (greedyAll) for (int q : gp.parts) skip[q] = 1;   // a6：接受並累積
        out.push_back(std::move(gp));
    }
    return out;
}

// ----------------------------------------------------------------------------
// a6 / a7：表現型重連（phenotype path relinking）——向 gbest 的「已拆集合」靠攏
//  D = { i ∈ 前 k* 步已拆(x) ：i 不在 gbest 的已拆集合，且非危害件 }
//  把 D 移到染色體尾端（其餘零件保持 x 原本的相對順序）→ decoder 自然在更早處停止。
//  為什麼不用單零件邊際或可行性依賴：本模型的零件價值互相牽動（ND/破壞性釋放、Dm 傳遞），
//  固定件在不在會影響其他零件能否「非破壞」拆下；解析估算會嚴重失準（驗證程式已證實）。
//  以族群中實際評估過的 gbest 作為「哪些零件不該拆」的證據，只花 1 次解碼。
//  a6：D 整批後移（一次跳到 gbest 的停止點區域）
//  （a7 見下方：隨機子組件後移，負責探索）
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

// a7：隨機子組件後移（探索停止集合，不依賴 gbest）
//  從 k* 前的某個非危害零件出發，沿 liaison 在「k* 前已拆的非危害零件」中做隨機 BFS，
//  收集 L 個相連零件（L ~ U[2, 12]），整組移到染色體尾端 → 嘗試「這一整組子組件不拆」的停止集合。
//  和 a6 互補：a6 只能把個體帶到 gbest 已經找到的區域；a7 負責找新的區域（例如從 k*≈46 跳到 k*≈39 或 29）。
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
// S01–S36 狀態池與問題導向分組
// 網路輸入固定 44 維，未啟用的狀態補 0 → 所有 config 網路結構相同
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
    string tag;          // config 名稱用
    string title;        // 論文敘述用
    vector<int> ids;     // 1-based state id
    bool problemAware;   // true = 由 SDSP-DPP 模型量推導；false = 一般搜尋統計
};

// 分組依據：每個狀態是由模型中哪個機制算出來的
//   HZ 危害/拓撲/解碼 : k_min（危害件必拆約束）、可行集 Ω、liaison、decoder 對優先序的覆寫
//   DM 破壞傳遞      : Dm 傳遞、破壞性釋放 β、破壞來源集中度、破壞發生時點
//   VR 回收價值      : RU/RM/RC 價值層級、價值流失集中度、拆序與價值的一致性、成本/價值
//   SP 停止點 k*      : F(k) 掃描曲線（邊際、平坦度、第二峰）、族群 k* 分布、與 gbest 的 k* 差
//   PH 表現型多樣性   : 以「已拆集合」（decoder 輸出）量距離與重複（通用概念，經 decoder 計算）
//   SD 搜尋動態（通用）
//   OF 算子回饋（通用）: a1–a5 成功率、平均改善幅度、中性移動率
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
    array<deque<double>, DDQN_ACTION_DIM> gains;   // 最近 W 次的相對改善（未改善記 0）
    int window = 200;

    array<float, DDQN_ACTION_DIM> rates() const {
        array<float, DDQN_ACTION_DIM> r{};
        for (int a = 0; a < DDQN_ACTION_DIM; ++a)
            r[a] = static_cast<float>((improved[a] + 1.0) / (used[a] + 2.0));   // Beta(1,1)
        return r;
    }
    // S36：各 action 最近 W 次平均改善幅度，除以五者最大值 → [0,1]（DE-DDQN 的 average-improvement 特徵）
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
    vector<pair<uint64_t, double>> pheno;   // (已拆集合 mask, F)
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
    // 表現型唯一比例：(已拆集合, F) 相同視為同一個解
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
    double bestLookback = 0.0;   // 約 10 代前的 gbest
    double progress = 0.0;       // 已用 NFE / 預算
    double stagnation = 0.0;     // 距上次 gbest 改善所用 NFE / 預算
    double neutralRate = 0.0;    // 上一代局部算子步中 ΔF=0 的比例
    const OperatorHistory* opHist = nullptr;
    const vector<int>* actMap = nullptr;   // 網路輸出第 j 個 → 實際 action id（0-based）；nullptr = 恆等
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

    // ===== 原 S01–S20 =====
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

    // ===== 新增 S21–S36 =====
    // S21 破壞來源集中度：前 k* 步中，單一零件造成的 Dm 增量佔總增量的比例
    //     高 → 破壞主要由一個零件引起，a3（把破壞源往後移）有明確目標
    if (on(21)) {
        double mx = 0.0, sum = 0.0;
        for (int t = 1; t <= K; ++t) {
            const double sc = damageSourceScore(D, D.seq[t-1]);
            mx = (std::max)(mx, sc); sum += sc;
        }
        put(21, sum > xi ? mx / sum : 0.0);
    }
    // S22 破壞早發指數：Σ_t ΔDm(t)·(1−(t−1)/k*) / Σ_t ΔDm(t)
    //     高 → 破壞集中在序列前段，後面拆的零件都承受到 → 價值流失被放大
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
    // S23 價值流失集中度：max valueErosionScore / Σ valueErosionScore（前 k* 步非危害件）
    //     高 → 有單一高價值零件被破壞拖累，a4（把它往前移）有明確目標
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
    // S24 拆序—價值一致性：前 k* 步非危害件，拆卸步序與零件價值 R 的 Spearman ρ
    //     映射為 (1−ρ)/2 → 1 = 高價值件都先拆（先拆 = 少受破壞累積）
    if (on(24)) {
        vector<pair<double,double>> tv;   // (步序, R)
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
                for (size_t i = 0; i < n;) {           // 同值取平均名次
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
    // S25 成本/價值比：前 k* 步 Σcost / Σval → 拆卸的經濟效率
    if (on(25)) {
        double c = 0, v = 0;
        for (int t = 1; t <= K; ++t) { c += D.cost[t-1]; v += D.val[t-1]; }
        put(25, v > xi ? c / v : 1.0);
    }
    // S26–S27 停止曲線形狀（掃 F(k), k = k_min..NP）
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
        // S26 停止點模糊度：「和 k* 差不多好」的 k 所佔比例 → 高 = 曲線平坦，停哪都差不多
        if (on(26)) put(26, total > 0 ? (double)(nearCnt - 1) / (std::max)(1, total - 1) : 0.0);
        // S27 第二峰高度：離 k* ≥3 步的最佳 F(k) 有多接近 F(k*) → 高 = 存在競爭的停止點，a5 有機會跳過去
        if (on(27)) put(27, isfinite(second) ? 1.0 - (D.F - second) / (band * fabs(D.F) + xi) : 0.0);
    }
    // S28 與 gbest 的停止點差：0.5 + (k*_x − k*_gbest)/(2·NP) → <0.5 停太早、>0.5 停太晚
    if (on(28) && ctx.globalBest) put(28, 0.5 + (double)(K - ctx.globalBest->dec.kStar) / (2.0 * NP));
    // S29 decoder 覆寫強度：前 k* 步，「拆卸先後」與「染色體優先序先後」相反的配對比例
    //     高 → 可行性限制大量改寫了優先序，小幅擾動 (a1/a2) 多半是中性移動
    if (on(29) && K >= 2) {
        const auto pos = chromosomePositions(x.chromosome);
        long long inv = 0;
        for (int t = 0; t < K; ++t)
            for (int u = t + 1; u < K; ++u)
                if (pos[D.seq[t]] > pos[D.seq[u]]) ++inv;
        put(29, (double)inv / (0.5 * K * (K - 1)));
    }
    // S30 表現型距離：1 − Jaccard(已拆集合_x, 已拆集合_gbest)
    //     和 S08（染色體 Hamming）互補：多個染色體會解碼成同一個解，表現型距離才是真距離
    const uint64_t mx = prefixMask(D);
    if (on(30) && ctx.globalBest) {
        const uint64_t mg = prefixMask(ctx.globalBest->dec);
        const int uni = std::popcount(mx | mg);
        put(30, uni > 0 ? 1.0 - (double)std::popcount(mx & mg) / uni : 0.0);
    }
    // S31 族群表現型唯一比例（族群層級）
    if (on(31) && ps) put(31, ps->uniqueness);
    // S32 重複解旗標：這個子代的（已拆集合, F）已在族群中出現 → 1（對應 DRLH 的 unseen 旗標）
    if (on(32) && ps) {
        bool dup = false;
        for (const auto& z : ps->pheno)
            if (z.first == mx && fabs(z.second - D.F) <= 1e-9) { dup = true; break; }
        put(32, dup ? 1.0 : 0.0);
    }
    // S33 交配增益：0.5 + 0.5·tanh((F_child − F_較好父代)/族群 F 全距)
    if (on(33) && !std::isnan(x.parentBestF))
        put(33, 0.5 + 0.5 * tanh((D.F - x.parentBestF) / (popRange + xi)));
    // S34 族群內正規化適應值 (F − F_min)/(F_max − F_min)（DE-DDQN 的 feature 1）
    if (on(34) && ps) put(34, popRange > xi ? (D.F - ps->minF) / popRange : 1.0);
    // S35 中性移動率（族群層級）：上一代局部算子步 ΔF = 0 的比例（適應值地景的 neutrality）
    if (on(35)) put(35, ctx.neutralRate);
    // S36 各 action 平均改善幅度（5 通道）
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
    double gammaOverride = -1.0;   // <0 → 用 Params::gamma
    bool logStates = false;
    int nActions = -1;             // <0 → 用 Params::n_actions；5 或 7
    vector<int> actions;           // 動作集遮罩（1-based，例如 {1,2,4,5,6,7}）；空 = 前 n_actions 個
    bool hasParams = false;        // true → 這個 config 用自己的 Params（確認實驗：各自用網格選出的參數）
    Params params;
    vector<double> randWeights;    // RANDOM_OP 用：各動作（依 actions 順序）的抽選權重；空 = 均勻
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
        if (id < 1 || id > NUM_STATES) throw runtime_error("state id 必須在 1–36: " + tok);
        ids.push_back(id);
    }
    sort(ids.begin(), ids.end());
    ids.erase(unique(ids.begin(), ids.end()), ids.end());
    if (ids.empty()) throw runtime_error("state 清單是空的");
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
// state log 一律用 7 個 action 通道的欄位排列（S20/S36 的第 a 欄 = 實際 action a+1；不在動作集者補 0）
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
    if (p.n_actions < 1 || p.n_actions > DDQN_ACTION_DIM) throw runtime_error("n_actions 必須在 1–7");
    vector<int> actMap;                    // 網路輸出 index → 實際 action id（0-based）
    if (!cfg.actions.empty()) {
        for (int id : cfg.actions) {
            if (id < 1 || id > DDQN_ACTION_DIM) throw runtime_error("action id 必須在 1–7");
            actMap.push_back(id - 1);
        }
    } else {
        for (int a = 0; a < p.n_actions; ++a) actMap.push_back(a);
    }
    p.n_actions = (int)actMap.size();
    if (!cfg.randWeights.empty() && cfg.randWeights.size() != actMap.size())
        throw runtime_error(cfg.name + "：randWeights 數量必須等於動作數");
    const auto tic = chrono::high_resolution_clock::now();
    mt19937 g(seed);
    mt19937 logRng(seed ^ 0x9E3779B9u);   // 抽樣 log 用，不干擾主亂數流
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
    double neutralRate = 0.0;   // S35：上一代局部算子步的中性移動比例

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
    if ((int)pop.size() != p.pop_size) throw runtime_error("初始族群無法在預算內產生");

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

        // ---- GA：tournament + OX + insertion mutation ----
        vector<Individual> offspring;
        vector<StateVec> states;
        offspring.reserve(p.pop_size - 1);
        vector<pair<uint64_t, double>> seen;           // dedupe 用：本代已產生的（已拆集合, F）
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
                    if (isDup(child) && budgetLeft()) {       // 重複 → 隨機新個體（多花 1 次 NFE）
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

        // ---- 局部算子步（GA_ONLY 跳過，全部預算給 GA）----
        if (cfg.ctrl != Control::GA_ONLY) {
            vector<int> actions(offspring.size());
            vector<char> greedy(offspring.size(), 0);
            if (useDDQN) {
                actions = ddqn->selectActionsBatch(states, epsilon, g, greedy);
            } else if (!cfg.randWeights.empty()) {   // 同頻率隨機對照：固定比例、不看狀態
                discrete_distribution<int> A(cfg.randWeights.begin(), cfg.randWeights.end());
                for (auto& a : actions) a = A(g);
            } else {
                uniform_int_distribution<int> A(0, p.n_actions - 1);
                for (auto& a : actions) a = A(g);
            }

            int nApplied = 0, nNeutral = 0;
            for (size_t i = 0; i < offspring.size(); ++i) {
                if (!budgetLeft()) break;
                if (p.p_ls < 1.0 && U(g) >= p.p_ls) continue;   // 這個子代不做局部算子步
                Individual& x = offspring[i];
                const int j = actions[i];          // 網路輸出 index
                const int a = actMap[j];           // 實際 action id（0-based）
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
                    if (p.reward_mode == 1 && reward < 0.0) reward = 0.0;   // 被拒絕的候選解一律 0（見 Params::reward_mode）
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