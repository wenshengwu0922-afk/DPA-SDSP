// =============================================================================
//  tests/verify_decoder.cpp — 解碼器驗證
//
//  (1) decode()（位元遮罩實作）與 decodeReference()（逐式直譯）對隨機優先排列之結果逐位元相同
//  (2) 性質 2 (iii)：任一可行序列作為優先排列時，解碼結果即為該序列本身
//  (3) 案例 1：列舉全部可行拆卸序列，最佳目標值 = 論文表 6 之 BKS 97.2234
//
//  用法    verify_decoder_case<k> [random_permutations=20000]
// =============================================================================
#include "../src/model/epcp.hpp"

#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>

using namespace dpa;

static bool sameBits(double a, double b) { return std::memcmp(&a, &b, sizeof(double)) == 0; }
static bool identical(const DecodedSolution& a, const DecodedSolution& b) {
    if (a.valid != b.valid || a.kStar != b.kStar || a.kMin != b.kMin || a.seq != b.seq || !sameBits(a.F, b.F)) return false;
    auto eq = [](const std::vector<double>& x, const std::vector<double>& y) {
        if (x.size() != y.size()) return false;
        for (std::size_t i = 0; i < x.size(); ++i) if (!sameBits(x[i], y[i])) return false;
        return true;
    };
    return eq(a.v, b.v) && eq(a.c, b.c) && eq(a.beta, b.beta) && eq(a.delta, b.delta);
}

// 以參考實作之 Ω(t) 列舉全部可行序列（深度優先）
static void enumerate(reference::State& S, std::vector<int>& seq, long long& count, double& bestF, std::vector<int>& bestSeq, int& badSelf) {
    if ((int)seq.size() == NP) {
        ++count;
        const DecodedSolution X = decode(seq);
        if (X.seq != seq) ++badSelf;                                     // 性質 2 (iii)
        if (X.F > bestF) { bestF = X.F; bestSeq = X.seq; }
        return;
    }
    for (int i : reference::Omega(S)) {
        reference::State keep = S;
        const auto ops = reference::O_i(i, S);
        std::array<bool, NO+1> done{};
        for (int o : ops) done[o] = true;
        S.inPart[i] = false;
        for (int l = 1; l <= NL; ++l)
            if (S.inLia[l] && (LIA[l-1].e1 == i || LIA[l-1].e2 == i || done[LIA[l-1].op])) S.inLia[l] = false;
        seq.push_back(i);
        enumerate(S, seq, count, bestF, bestSeq, badSelf);
        seq.pop_back();
        S = keep;
    }
}

int main(int argc, char** argv) {
    const int nRand = (argc >= 2) ? std::stoi(argv[1]) : 20000;
    std::cout << data::CASE_NAME << "  (n = " << NP << ")\n";

    std::mt19937 g(20261112);
    std::vector<int> perm(NP);
    std::iota(perm.begin(), perm.end(), 1);
    int mismatch = 0;
    for (int k = 0; k < nRand; ++k) {
        std::shuffle(perm.begin(), perm.end(), g);
        const DecodedSolution a = decode(perm), b = decodeReference(perm);
        if (!identical(a, b)) ++mismatch;
        if (a.seq != decode(a.seq).seq) ++mismatch;                      // 性質 2 (iii)
    }
    std::cout << "(1)(2) random priority lists: " << nRand << "  mismatches: " << mismatch << '\n';
    int rc = mismatch ? 1 : 0;

#if DPA_CASE == 1
    reference::State S; S.init();
    std::vector<int> seq, bestSeq;
    long long count = 0; double bestF = -1e300; int badSelf = 0;
    enumerate(S, seq, count, bestF, bestSeq, badSelf);
    const DecodedSolution X = decode(bestSeq);
    std::cout << "(3) feasible sequences: " << count << "  property-2(iii) violations: " << badSelf
              << "\n    best F = " << std::fixed << std::setprecision(4) << bestF << "  (paper Table 6 BKS = "
              << data::BKS << ")  k* = " << X.kStar << "\n    S = " ;
    for (int t = 0; t < (int)X.seq.size(); ++t) std::cout << X.seq[t] << (t + 1 == X.kStar ? " | " : " ");
    std::cout << '\n';
    if (std::fabs(bestF - data::BKS) > 5e-5 || badSelf) rc = 1;
#endif
    std::cout << (rc ? "FAILED\n" : "ALL CHECKS PASSED\n");
    return rc;
}
