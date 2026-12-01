#ifndef QLGA_CORE_HPP
#define QLGA_CORE_HPP
// ============================================================================
//  QL-GA baseline core (Li et al., JMS 2025; adapted to single objective)
//  共用於 deskfan_qlga_grid.cpp（網格調參）與 deskfan_qlga_tuned.cpp（正式實驗）
//
//  問題 / decoder / fitness：完全沿用 deskfan_decoder.hpp
//  終止條件：decode 次數預算（含初始族群），與 QL-PSO、GA+DDQN 相同 N=100、NFE=40000
//
//  演算法（保留原作者流程）:
//    - 20 個離散 state（[0,1] 每 0.05 一格），4 個 action：
//        a1 TPX+Exchange, a2 TPX+Insertion, a3 PPX+Exchange, a4 PPX+Insertion
//    - 每代以 greedy（平手隨機）選一個 action，整代子代都用該 action 產生
//    - 父母均勻隨機選取；parent ∪ offspring 截斷取前 N（菁英保留）
//    - state = discretize(oldBest / newBest)，reward = newBest − oldBest（原文 HV → best F）
//    - 表格式 Q 更新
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

namespace qlga {
using namespace std;
using namespace deskfan;
using namespace deskfansolver;

static constexpr int QL_STATE_COUNT  = 20;
static constexpr int QL_ACTION_COUNT = 4;
static constexpr double EPS = 1e-12;

struct Individual {
    vector<int> chromosome;
    DecodedSolution dec;
};

struct Params {
    int    pop_size = 100;
    size_t max_decode_calls = 40000;
    double pc = 0.80;
    double pm = 0.15;
    double alpha = 0.15;
    double gamma = 0.80;
    double target_f1 = 373.0;  // 到達時間門檻（只記錄，不影響搜尋；不進 key）
    double target_f2 = 373.7;


    string key() const {
        ostringstream os;
        os << "N" << pop_size << "_pc" << pc << "_pm" << pm
           << "_a" << alpha << "_g" << gamma << "_B" << max_decode_calls;
        return os.str();
    }
};

struct RunResult {
    double best_fitness = -numeric_limits<double>::infinity();
    vector<int> best_chromosome;
    DecodedSolution best_dec;
    vector<double> best_history;
    vector<double> best_by_nfe;          // 每次 decoder 後的 cumulative best-so-far
    array<array<double, QL_ACTION_COUNT>, QL_STATE_COUNT> qtable{};
    array<long long, QL_STATE_COUNT> state_visits{};
    array<long long, QL_ACTION_COUNT> action_counts{};
    double time_sec = 0.0;
    unsigned seed = 0;
    size_t decode_calls = 0;
    int generations = 0;
    int best_found_generation = 0;
    size_t best_found_call = 0;
    size_t nfe_to_t1 = 0;       // gbest 第一次 ≥ target_f1 的 NFE（0 = 沒達到）
    size_t nfe_to_t2 = 0;
};

inline const char* actionName(int a) {
    switch (a) {
        case 0: return "TPX+Exchange";
        case 1: return "TPX+Insertion";
        case 2: return "PPX+Exchange";
        case 3: return "PPX+Insertion";
        default: return "Unknown";
    }
}

// ---------------------------------------------------------------------------
class QTableAgent {
public:
    QTableAgent(double alpha, double gamma) : alpha_(alpha), gamma_(gamma) {
        for (auto& row : q_) row.fill(0.0);
    }
    int selectAction(int s, mt19937& rng) const {
        const auto& row = q_[s];
        const double best = *max_element(row.begin(), row.end());
        int ties[QL_ACTION_COUNT]; int m = 0;
        for (int a = 0; a < QL_ACTION_COUNT; ++a) if (fabs(row[a] - best) <= 1e-12) ties[m++] = a;
        uniform_int_distribution<int> D(0, m - 1);
        return ties[D(rng)];
    }
    void update(int s, int a, double r, int sp) {
        const double mx = *max_element(q_[sp].begin(), q_[sp].end());
        q_[s][a] += alpha_ * (r + gamma_ * mx - q_[s][a]);
    }
    const array<array<double, QL_ACTION_COUNT>, QL_STATE_COUNT>& table() const { return q_; }
private:
    double alpha_, gamma_;
    array<array<double, QL_ACTION_COUNT>, QL_STATE_COUNT> q_{};
};

inline double populationQualityRatio(double oldBest, double newBest) {
    if (newBest > 0.0 && oldBest >= 0.0) return clamp(oldBest / (newBest + EPS), 0.0, 1.0);
    const double imp = max(0.0, newBest - oldBest);
    const double den = fabs(oldBest) + fabs(newBest) + EPS;
    return clamp(1.0 - imp / den, 0.0, 1.0);
}
inline int discretizeState(double ratio) {
    ratio = clamp(ratio, 0.0, 1.0);
    if (ratio >= 1.0 - EPS) return QL_STATE_COUNT - 1;
    return clamp(static_cast<int>(floor(ratio / 0.05)), 0, QL_STATE_COUNT - 1);
}

// ---------------------------------------------------------------------------
// Operators
// ---------------------------------------------------------------------------
inline pair<vector<int>, vector<int>> twoPointMappedCrossover(
    const vector<int>& p1, const vector<int>& p2, mt19937& rng)
{
    const int n = static_cast<int>(p1.size());
    if (n <= 1) return {p1, p2};
    uniform_int_distribution<int> D(0, n - 1);
    int c1 = D(rng), c2 = D(rng);
    while (c2 == c1) c2 = D(rng);
    if (c1 > c2) swap(c1, c2);

    auto makeChild = [&](const vector<int>& A, const vector<int>& B) {
        vector<int> child = A;
        vector<char> inSeg(NP + 1, 0);
        for (int i = c1; i <= c2; ++i) inSeg[A[i]] = 1;
        int k = c1;
        for (int gene : B) if (gene >= 1 && gene <= NP && inSeg[gene]) child[k++] = gene;
        if (k != c2 + 1) throw runtime_error("TPX segment reconstruction failed.");
        return child;
    };
    return {makeChild(p1, p2), makeChild(p2, p1)};
}

inline vector<int> ppxChild(const vector<int>& p1, const vector<int>& p2, const vector<int>& mask) {
    const int n = static_cast<int>(p1.size());
    vector<char> used(NP + 1, 0);
    vector<int> child; child.reserve(n);
    size_t i1 = 0, i2 = 0;
    for (int k = 0; k < n; ++k) {
        // 取所選父代中第一個尚未使用的基因（等價於「取首元素後自兩父代刪除」）
        const vector<int>& src = (mask[k] == 0) ? p1 : p2;
        size_t& idx = (mask[k] == 0) ? i1 : i2;
        while (idx < src.size() && used[src[idx]]) ++idx;
        if (idx >= src.size()) throw runtime_error("PPX source unexpectedly empty.");
        const int gene = src[idx];
        used[gene] = 1;
        child.push_back(gene);
    }
    return child;
}

inline pair<vector<int>, vector<int>> precedencePreservativeCrossover(
    const vector<int>& p1, const vector<int>& p2, mt19937& rng)
{
    const int n = static_cast<int>(p1.size());
    if (n <= 1) return {p1, p2};
    uniform_int_distribution<int> B(0, 1);
    vector<int> mask(n), comp(n);
    for (int k = 0; k < n; ++k) { mask[k] = B(rng); comp[k] = 1 - mask[k]; }
    return {ppxChild(p1, p2, mask), ppxChild(p1, p2, comp)};
}

inline void exchangeMutation(vector<int>& x, mt19937& rng) {
    const int n = static_cast<int>(x.size());
    if (n <= 1) return;
    uniform_int_distribution<int> D(0, n - 1);
    int i = D(rng), j = D(rng);
    while (j == i) j = D(rng);
    swap(x[i], x[j]);
}

inline void insertionMutation(vector<int>& x, mt19937& rng) {
    const int n = static_cast<int>(x.size());
    if (n <= 1) return;
    uniform_int_distribution<int> D(0, n - 1);
    const int from = D(rng);
    int to = D(rng);
    while (to == from) to = D(rng);
    const int gene = x[from];
    x.erase(x.begin() + from);
    x.insert(x.begin() + to, gene);
}

inline bool usesTPX(int a) { return a == 0 || a == 1; }
inline bool usesExchange(int a) { return a == 0 || a == 2; }

// ---------------------------------------------------------------------------
// One independent run
// ---------------------------------------------------------------------------
inline RunResult runOnce(const Params& p, unsigned seed) {
    const auto tic = chrono::high_resolution_clock::now();
    mt19937 rng(seed);
    uniform_real_distribution<double> U(0.0, 1.0);

    size_t calls = 0;
    double gbestF = -numeric_limits<double>::infinity();
    Individual gbest;
    int gbestGen = 0;
    size_t gbestCall = 0;
    size_t t1Call = 0, t2Call = 0;
    vector<double> bestByNfe;
    bestByNfe.reserve(p.max_decode_calls);

    auto evaluate = [&](const vector<int>& chr, int gen) {
        ++calls;
        Individual x;
        x.chromosome = chr;
        x.dec = decodePermutation(chr);
        if (x.dec.valid && x.dec.F > gbestF) {
            gbestF = x.dec.F; gbest = x; gbestGen = gen; gbestCall = calls;
            if (!t1Call && gbestF >= p.target_f1) t1Call = calls;
            if (!t2Call && gbestF >= p.target_f2) t2Call = calls;
        }
        // One point per actual decoder call. Since gbestF only improves, this trace is non-decreasing.
        bestByNfe.push_back(gbestF);
        return x;
    };
    auto popBest = [](const vector<Individual>& pop) {
        double b = -numeric_limits<double>::infinity();
        for (const auto& x : pop) b = max(b, x.dec.F);
        return b;
    };

    vector<int> base(NP);
    iota(base.begin(), base.end(), 1);

    vector<Individual> pop;
    pop.reserve(p.pop_size);
    while (static_cast<int>(pop.size()) < p.pop_size && calls < p.max_decode_calls) {
        vector<int> chr = base;
        shuffle(chr.begin(), chr.end(), rng);
        Individual x = evaluate(chr, 0);
        if (x.dec.valid) pop.push_back(std::move(x));
    }
    if (static_cast<int>(pop.size()) != p.pop_size)
        throw runtime_error("Decode budget exhausted before a full initial population could be created.");

    QTableAgent ql(p.alpha, p.gamma);
    int state = QL_STATE_COUNT - 1;
    RunResult r;
    vector<double> history;
    history.push_back(gbestF);

    int gen = 0;
    while (calls < p.max_decode_calls) {
        ++gen;
        const double oldBestF = popBest(pop);

        const int action = ql.selectAction(state, rng);
        ++r.state_visits[state];
        ++r.action_counts[action];

        vector<Individual> offspring;
        offspring.reserve(p.pop_size);
        uniform_int_distribution<int> Dp(0, static_cast<int>(pop.size()) - 1);

        while (static_cast<int>(offspring.size()) < p.pop_size && calls < p.max_decode_calls) {
            const int ia = Dp(rng);
            int ib = Dp(rng);
            while (ib == ia && pop.size() > 1) ib = Dp(rng);

            vector<int> c1 = pop[ia].chromosome;
            vector<int> c2 = pop[ib].chromosome;
            if (U(rng) < p.pc) {
                auto ch = usesTPX(action)
                    ? twoPointMappedCrossover(pop[ia].chromosome, pop[ib].chromosome, rng)
                    : precedencePreservativeCrossover(pop[ia].chromosome, pop[ib].chromosome, rng);
                c1 = std::move(ch.first);
                c2 = std::move(ch.second);
            }
            if (U(rng) < p.pm) { if (usesExchange(action)) exchangeMutation(c1, rng); else insertionMutation(c1, rng); }
            if (U(rng) < p.pm) { if (usesExchange(action)) exchangeMutation(c2, rng); else insertionMutation(c2, rng); }

            Individual x1 = evaluate(c1, gen);
            if (x1.dec.valid) offspring.push_back(std::move(x1));
            if (static_cast<int>(offspring.size()) >= p.pop_size || calls >= p.max_decode_calls) break;
            Individual x2 = evaluate(c2, gen);
            if (x2.dec.valid) offspring.push_back(std::move(x2));
        }
        if (offspring.empty()) break;

        vector<Individual> merged;
        merged.reserve(pop.size() + offspring.size());
        for (auto& x : pop) merged.push_back(std::move(x));
        for (auto& x : offspring) merged.push_back(std::move(x));
        stable_sort(merged.begin(), merged.end(),
            [](const Individual& a, const Individual& b) { return a.dec.F > b.dec.F; });
        if (merged.size() > static_cast<size_t>(p.pop_size)) merged.resize(p.pop_size);
        pop = std::move(merged);

        const double newBestF = popBest(pop);
        const int nextState = discretizeState(populationQualityRatio(oldBestF, newBestF));
        const double reward = newBestF - oldBestF;
        ql.update(state, action, reward, nextState);
        state = nextState;

        history.push_back(gbestF);
    }

    const auto toc = chrono::high_resolution_clock::now();
    r.time_sec = chrono::duration<double>(toc - tic).count();
    r.best_fitness = gbestF;
    r.best_chromosome = gbest.chromosome;
    r.best_dec = gbest.dec;
    r.best_history = std::move(history);
    r.best_by_nfe = std::move(bestByNfe);
    r.qtable = ql.table();
    r.seed = seed;
    r.decode_calls = calls;
    r.generations = gen;
    r.best_found_generation = gbestGen;
    r.best_found_call = gbestCall;
    r.nfe_to_t1 = t1Call;
    r.nfe_to_t2 = t2Call;
    return r;
}

} // namespace qlga
#endif
