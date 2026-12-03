#ifndef DPA_DDQN_HPP
#define DPA_DDQN_HPP
// =============================================================================
//  src/gaddqn/ddqn.hpp — DDQN 動作選擇器（論文第 4.2 節 Step 4–6）
//
//  論文對應
//    公式 (28)      狀態線上標準化 s̃_q = min{5, max[−5, (s_q − μ̂_q)/σ̂_q]}
//    公式 (29)      ε-greedy 動作選擇
//    公式 (33)      Double DQN 目標值 y = r + γ Q⁻(s′, argmax_a′ Q(s′, a′; θ); θ⁻)
//    公式 (34)      mini-batch 均方誤差，以 Adam（學習率 α）更新線上網路
//    公式 (35)      每訓練 C_syn 次同步目標網路 θ⁻ ← θ
//    Step 6 (3)     Q 網路：輸入 s̃（3 維）→ 兩層 ReLU 全連接隱藏層（各 n_h 個神經元）
//                   → 輸出 A1、A2 之 Q 值；經驗回放池容量 M、mini-batch 大小 B
// =============================================================================
#include <torch/torch.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <memory>
#include <mutex>
#include <random>
#include <unordered_set>
#include <vector>

namespace dpa::gaddqn {

inline constexpr int STATE_DIM = 3;                    // s = [s₁, s₂, s₃]，公式 (24)
using StateVec = std::array<float, STATE_DIM>;

inline std::mutex& torchSeedMutex() { static std::mutex m; return m; }   // torch::manual_seed 為全域

// Q 網路（Step 6 (3)）
struct QNetworkImpl : torch::nn::Module {
    torch::nn::Linear fc1{nullptr}, fc2{nullptr}, out{nullptr};
    QNetworkImpl(int stateDim, int actionDim, int nh) {
        fc1 = register_module("fc1", torch::nn::Linear(stateDim, nh));
        fc2 = register_module("fc2", torch::nn::Linear(nh, nh));
        out = register_module("out", torch::nn::Linear(nh, actionDim));
    }
    torch::Tensor forward(torch::Tensor x) {
        x = torch::relu(fc1(x));
        x = torch::relu(fc2(x));
        return out(x);
    }
};
TORCH_MODULE(QNetwork);

struct Transition { StateVec s{}; int a = 0; float r = 0.0f; StateVec sNext{}; };   // (s, a, r, s′)

// 經驗回放池（容量 M；滿時移除最舊經驗）
class ReplayBuffer {
public:
    explicit ReplayBuffer(std::size_t M) : M_(M) {}
    void push(const Transition& tr) {
        if (buf_.size() >= M_) buf_.pop_front();
        buf_.push_back(tr);
    }
    std::size_t size() const { return buf_.size(); }
    std::vector<Transition> sample(std::size_t B, std::mt19937& g) const {     // 不重複隨機抽取 B 筆（Floyd 抽樣）
        const std::size_t N = buf_.size();
        const std::size_t b = (std::min)(B, N);
        std::unordered_set<std::size_t> chosen;
        chosen.reserve(b * 2 + 1);
        for (std::size_t j = N - b; j < N; ++j) {
            std::uniform_int_distribution<std::size_t> D(0, j);
            const std::size_t t = D(g);
            if (!chosen.insert(t).second) chosen.insert(j);
        }
        std::vector<std::size_t> idx(chosen.begin(), chosen.end());
        std::sort(idx.begin(), idx.end());
        std::vector<Transition> batch;
        batch.reserve(b);
        for (std::size_t i : idx) batch.push_back(buf_[i]);
        return batch;
    }
private:
    std::size_t M_;
    std::deque<Transition> buf_;
};

// 公式 (28)：線上平均數與標準差（Welford），標準化後限制於 [−5, 5]
struct RunningNorm {
    std::array<double, STATE_DIM> mean{}, m2{};
    double n = 0.0;
    void update(const StateVec& x) {
        n += 1.0;
        for (int q = 0; q < STATE_DIM; ++q) {
            const double d = x[q] - mean[q];
            mean[q] += d / n;
            m2[q] += d * (x[q] - mean[q]);
        }
    }
    float apply(int q, float x) const {
        if (n < 2.0) return 0.0f;
        const double var = m2[q] / (n - 1.0);
        if (var < 1e-12) return 0.0f;                                   // σ̂ ≈ 0（例如被消融之特徵）
        const double z = (x - mean[q]) / std::sqrt(var);
        return static_cast<float>((std::max)(-5.0, (std::min)(5.0, z)));
    }
};

class DDQNAgent {
public:
    DDQNAgent(int nActions, std::size_t M, std::size_t B, double gamma, double alpha, int Csyn, int nh)
        : nA_(nActions), online_(STATE_DIM, nActions, nh), target_(STATE_DIM, nActions, nh),
          replay_(M), B_(B), gamma_(gamma), Csyn_(Csyn)
    {
        online_->to(torch::kCPU);
        target_->to(torch::kCPU);
        optimizer_ = std::make_unique<torch::optim::Adam>(online_->parameters(), torch::optim::AdamOptions(alpha));
        syncTarget();
        target_->eval();
    }

    // 公式 (29)：同一線上網路一次為所有子代選擇動作（Step 5）
    std::vector<int> selectActions(const std::vector<StateVec>& states, double epsilon, std::mt19937& g) {
        const int n = static_cast<int>(states.size());
        std::vector<int> actions(n, 0);
        if (n == 0) return actions;
        for (const auto& s : states) norm_.update(s);
        auto x = torch::empty({n, STATE_DIM}, torch::kFloat32);
        auto acc = x.accessor<float, 2>();
        for (int i = 0; i < n; ++i)
            for (int q = 0; q < STATE_DIM; ++q) acc[i][q] = norm_.apply(q, states[i][q]);
        torch::Tensor am;
        {
            torch::NoGradGuard noGrad;
            online_->eval();
            am = online_->forward(x).argmax(1).to(torch::kCPU);
            online_->train();
        }
        auto amAcc = am.accessor<int64_t, 1>();
        std::uniform_real_distribution<double> U(0.0, 1.0);
        std::uniform_int_distribution<int> A(0, nA_ - 1);
        for (int i = 0; i < n; ++i) {
            if (U(g) < epsilon) actions[i] = A(g);                     // 機率 ε：隨機選擇
            else actions[i] = static_cast<int>(amAcc[i]);              // 否則：argmax_a Q(s̃, a; θ)
        }
        return actions;
    }

    void remember(const StateVec& s, int a, float r, const StateVec& sNext) { replay_.push({s, a, r, sNext}); }

    // 公式 (33)–(35)：經驗數達 B 後，每次局部搜尋訓練一次
    bool train(std::mt19937& g) {
        if (replay_.size() < B_) return false;
        const auto batch = replay_.sample(B_, g);
        const int b = static_cast<int>(batch.size());
        auto s  = torch::empty({b, STATE_DIM}, torch::kFloat32);
        auto sn = torch::empty({b, STATE_DIM}, torch::kFloat32);
        auto a  = torch::empty({b}, torch::kInt64);
        auto r  = torch::empty({b}, torch::kFloat32);
        auto sA = s.accessor<float, 2>(); auto snA = sn.accessor<float, 2>();
        auto aA = a.accessor<int64_t, 1>(); auto rA = r.accessor<float, 1>();
        for (int i = 0; i < b; ++i) {
            for (int q = 0; q < STATE_DIM; ++q) {
                sA[i][q]  = norm_.apply(q, batch[i].s[q]);
                snA[i][q] = norm_.apply(q, batch[i].sNext[q]);
            }
            aA[i] = batch[i].a;
            rA[i] = batch[i].r;
        }
        online_->train();
        const auto q = online_->forward(s).gather(1, a.unsqueeze(1)).squeeze(1);   // Q(s_b, a_b; θ)
        torch::Tensor y;
        {
            torch::NoGradGuard noGrad;
            if (gamma_ > 0.0) {                                          // 公式 (33)：Double DQN
                const auto aStar = online_->forward(sn).argmax(1, true);
                const auto qNext = target_->forward(sn).gather(1, aStar).squeeze(1);
                y = r + static_cast<float>(gamma_) * qNext;
            } else {
                y = r;                                                   // γ = 0（調參水準之一）
            }
        }
        const auto loss = torch::mse_loss(q, y);                         // 公式 (34)
        optimizer_->zero_grad();
        loss.backward();
        optimizer_->step();
        ++steps_;
        if (Csyn_ > 0 && steps_ % Csyn_ == 0) syncTarget();              // 公式 (35)
        return true;
    }

private:
    void syncTarget() {
        torch::NoGradGuard noGrad;
        const auto src = online_->parameters();
        auto dst = target_->parameters();
        for (std::size_t i = 0; i < src.size(); ++i) dst[i].copy_(src[i]);
    }
    int nA_;
    QNetwork online_, target_;
    std::unique_ptr<torch::optim::Adam> optimizer_;
    ReplayBuffer replay_;
    std::size_t B_;
    double gamma_;
    int Csyn_;
    int steps_ = 0;
    RunningNorm norm_;
};

} // namespace dpa::gaddqn
#endif
