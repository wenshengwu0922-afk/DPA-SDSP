// =============================================================================
//  apps/run_comparison.cpp — Section 5.3: algorithm comparison (Tables 10–12, Figs. 10–11)
//
//  GA+DDQN (Table 7 parameters) and QL-PSO, QL-GA, DMACO, MBO-QL (Table 8 parameters) are each run 30 times
//  with the same 30 seeds; E_max as in Table 6:
//      Case 1  200, 300, 400        Case 2  1,000, 1,500, 2,000        Case 3  10,000, 20,000, 40,000
//
//  Usage
//      run_comparison_case<k> [method=all] [E_max=all] [threads=4]
//      method ∈ {all, GA_DDQN, QL_PSO, QL_GA, DMACO, MBO_QL}
//  Output: results/<case>/formal_B<E_max>_<method>.csv and convergence_curve/ (see experiment.hpp)
//  Stats (Best, Mean, Std, Worst, Friedman mean rank): scripts/table_comparison.py
// =============================================================================
#include "../src/gaddqn/ga_ddqn.hpp"
#include "../src/baselines/qlpso.hpp"
#include "../src/baselines/qlga.hpp"
#include "../src/baselines/dmaco.hpp"
#include "../src/baselines/mboql.hpp"
#include "../src/common/experiment.hpp"

#include <map>

using namespace dpa;

static std::vector<std::size_t> paperBudgets() {                    // Table 6
#if DPA_CASE == 1
    return {200, 300, 400};
#elif DPA_CASE == 2
    return {1000, 1500, 2000};
#else
    return {10000, 20000, 40000};
#endif
}

static void runMethod(const std::string& m, std::size_t Emax, int threads) {
    const auto& seeds = exp::formalSeeds();
    if (m == "GA_DDQN") {
        gaddqn::Params p; p.E_max = Emax;                              // Table 7
        exp::writeComparison(m, Emax, seeds, exp::runSeeds(seeds, threads, [&](unsigned s) { return gaddqn::run(p, s); }, m));
    } else if (m == "QL_PSO") {
        qlpso::Params p; p.max_decode_calls = Emax;                    // Table 8
        exp::writeComparison(m, Emax, seeds, exp::runSeeds(seeds, threads, [&](unsigned s) { return qlpso::runOnce(p, s); }, m));
    } else if (m == "QL_GA") {
        qlga::Params p; p.max_decode_calls = Emax;                     // Table 8
        exp::writeComparison(m, Emax, seeds, exp::runSeeds(seeds, threads, [&](unsigned s) { return qlga::runOnce(p, s); }, m));
    } else if (m == "DMACO") {
        dmaco::Params p; p.max_decode_calls = Emax;                    // Table 8
        exp::writeComparison(m, Emax, seeds, exp::runSeeds(seeds, threads, [&](unsigned s) { return dmaco::runOnce(p, s); }, m));
    } else if (m == "MBO_QL") {
        mboql::Params p; p.max_decode_calls = Emax;                    // Table 8
        exp::writeComparison(m, Emax, seeds, exp::runSeeds(seeds, threads, [&](unsigned s) { return mboql::runOnce(p, s); }, m));
    } else {
        throw std::runtime_error("unknown method " + m);
    }
}

int main(int argc, char** argv) {
    torch::set_num_threads(1);
    torch::set_num_interop_threads(1);
    const std::string method = (argc >= 2) ? argv[1] : "all";
    const std::string budget = (argc >= 3) ? argv[2] : "all";
    const int threads = (argc >= 4) ? (std::max)(1, std::stoi(argv[3])) : 4;

    data::enterResultDir();
    const std::vector<std::string> methods = (method == "all")
        ? std::vector<std::string>{"GA_DDQN", "QL_PSO", "QL_GA", "DMACO", "MBO_QL"}
        : std::vector<std::string>{method};
    const std::vector<std::size_t> budgets = (budget == "all")
        ? paperBudgets() : std::vector<std::size_t>{(std::size_t)std::stoul(budget)};

    try {
        for (std::size_t Emax : budgets)
            for (const auto& m : methods) runMethod(m, Emax, threads);
    } catch (const std::exception& e) {
        std::cerr << "[STOP] " << e.what() << '\n';
        return 1;
    }
    return 0;
}
