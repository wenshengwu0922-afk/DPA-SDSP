// =============================================================================
//  apps/run_ablation.cpp — 論文 4.4 節：消融分析（表 13、圖 12）
//
//  案例 3、E_max = 10,000、seeds 6001–6050（共 50 次），其餘參數同表 7。
//  變體（src/gaddqn/ga_ddqn.hpp 之 ablationVariants()）：
//    組件組  GA_DDQN（DDQN 選擇 𝒜 = {A1, A2}）、NO_STATE（s̃ ≡ 0）、RANDOM_50（A1、A2 各 50%）、
//            ONLY_A2（𝒜 = {A2}）、ONLY_A1（𝒜 = {A1}）、GA_ONLY（不執行局部搜尋，p_ls = 0）
//    狀態組  DROP_S3（s = [s₁, s₂]）、DROP_S1（s = [s₂, s₃]）、DROP_S2（s = [s₁, s₃]）
//
//  用法    run_ablation_case3 [E_max=10000] [threads=4]
//  輸出    results/<案例>/ablation_B<E_max>_runs.csv（每個變體、每個 seed 一列）
//  統計    scripts/table_ablation.py（Mean、Std、失敗次數 F < 371、達 BKS 次數、Wilcoxon + Holm）
// =============================================================================
#include "../src/gaddqn/ga_ddqn.hpp"
#include "../src/common/experiment.hpp"

using namespace dpa;

int main(int argc, char** argv) {
    torch::set_num_threads(1);
    torch::set_num_interop_threads(1);
    const std::size_t Emax = (argc >= 2) ? (std::size_t)std::stoul(argv[1]) : 10000;
    const int threads = (argc >= 3) ? (std::max)(1, std::stoi(argv[2])) : 4;

    data::enterResultDir();
    gaddqn::Params p; p.E_max = Emax;                                  // 表 7
    const auto seeds = exp::ablationSeeds();
    const std::string path = "ablation_B" + std::to_string(Emax) + "_runs.csv";
    std::ofstream o(path);
    o << "Variant,Seed,BestF,kStar,ConvCall,Decodes,Generations,UsedA1,UsedA2,TimeSec,DecodedSeq\n";

    for (const auto& v : gaddqn::ablationVariants()) {
        const auto res = exp::runSeeds(seeds, threads, [&](unsigned s) { return gaddqn::run(p, s, v); }, v.name);
        for (std::size_t i = 0; i < seeds.size(); ++i) {
            const auto& r = res[i];
            o << v.name << ',' << seeds[i] << ',' << std::fixed << std::setprecision(10) << r.best_fitness << ','
              << r.best_dec.kStar << ',' << r.best_found_call << ',' << r.decode_calls << ',' << r.generations << ','
              << r.usedA1 << ',' << r.usedA2 << ',' << std::setprecision(3) << r.time_sec << ','
              << exp::joinInts(r.best_dec.seq) << '\n';
        }
        o.flush();
    }
    std::cout << "Saved: " << path << '\n';
    return 0;
}
