// =============================================================================
//  apps/run_comparison.cpp — 論文 5.3 節：方法比較（表 10–12、圖 10–11）
//
//  GA+DDQN（表 7 參數）與 QL-PSO、QL-GA、DMACO、MBO-QL（表 8 參數）以相同之 30 個 seeds
//  各獨立執行 30 次；E_max 依論文表 6：
//      案例 1  200, 300, 400        案例 2  1,000, 1,500, 2,000        案例 3  10,000, 20,000, 40,000
//
//  用法
//      run_comparison_case<k> [method=all] [E_max=all] [threads=4]
//      method ∈ {all, GA_DDQN, QL_PSO, QL_GA, DMACO, MBO_QL}
//  輸出：results/<案例>/formal_B<E_max>_<method>.csv 與 convergence_curve/（見 experiment.hpp）
//  統計（Best、Mean、Std、Worst、Friedman 平均排名）：scripts/table_comparison.py
// =============================================================================
#include "../src/gaddqn/ga_ddqn.hpp"
#include "../src/baselines/qlpso.hpp"
#include "../src/baselines/qlga.hpp"
#include "../src/baselines/dmaco.hpp"
#include "../src/baselines/mboql.hpp"
#include "../src/common/experiment.hpp"

#include <map>

using namespace dpa;

static std::vector<std::size_t> paperBudgets() {                    // 論文表 6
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
        gaddqn::Params p; p.E_max = Emax;                              // 表 7
        exp::writeComparison(m, Emax, seeds, exp::runSeeds(seeds, threads, [&](unsigned s) { return gaddqn::run(p, s); }, m));
    } else if (m == "QL_PSO") {
        qlpso::Params p; p.max_decode_calls = Emax;                    // 表 8
        exp::writeComparison(m, Emax, seeds, exp::runSeeds(seeds, threads, [&](unsigned s) { return qlpso::runOnce(p, s); }, m));
    } else if (m == "QL_GA") {
        qlga::Params p; p.max_decode_calls = Emax;                     // 表 8
        exp::writeComparison(m, Emax, seeds, exp::runSeeds(seeds, threads, [&](unsigned s) { return qlga::runOnce(p, s); }, m));
    } else if (m == "DMACO") {
        dmaco::Params p; p.max_decode_calls = Emax;                    // 表 8
        exp::writeComparison(m, Emax, seeds, exp::runSeeds(seeds, threads, [&](unsigned s) { return dmaco::runOnce(p, s); }, m));
    } else if (m == "MBO_QL") {
        mboql::Params p; p.max_decode_calls = Emax;                    // 表 8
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
