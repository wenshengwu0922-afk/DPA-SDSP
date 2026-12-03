// =============================================================================
//  tests/verify_decoder.cpp — decoder verification
//
//  (1) decode() (bit-mask implementation) and decodeReference() (literal equation-by-equation version) are identical on random priority lists
//  (2) Property 2 (iii): when any feasible sequence is used as the priority list, the decoded sequence is that sequence itself
//  (3) Case 1: all feasible disassembly sequences are enumerated; the best objective value equals the BKS 97.2234 in Table 6
//
//  Usage   verify_decoder_case<k> [random_permutations=20000]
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

// Enumerate all feasible sequences with Ω(t) of the reference implementation (depth-first)
static void enumerate(reference::State& S, std::vector<int>& seq, long long& count, double& bestF, std::vector<int>& bestSeq, int& badSelf) {
    if ((int)seq.size() == NP) {
        ++count;
        const DecodedSolution X = decode(seq);
        if (X.seq != seq) ++badSelf;                                     // Property 2 (iii)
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
        if (a.seq != decode(a.seq).seq) ++mismatch;                      // Property 2 (iii)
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
