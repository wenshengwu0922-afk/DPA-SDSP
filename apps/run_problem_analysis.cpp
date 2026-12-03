// =============================================================================
//  apps/run_problem_analysis.cpp — 論文 5.5 節：問題特性分析（表 14、表 15、圖 13）
//
//  案例 3；基準設定 r₃ = 0.60、w = 0.15。每個情境以 GA+DDQN（表 7 參數）求解 10 次
//  （E_max = 20,000，seeds 8001–8010），取目標值最高者為該情境之最佳解。
//
//  情境
//    4.5.1 損傷傳遞（表 14）
//      ACC_FULL   以完整模型規劃與評估
//      ACC_NONE   以「忽略損傷傳遞」模型規劃（π_l = 0，零件受損機率維持 δ_i⁰），
//                 再以完整模型評估同一計畫（同一優先排列、同一終止點 k）
//    5.5.2–5.5.3 材料回收價值比例與單位時間拆卸成本（表 15、圖 13）
//      GRID_r<r₃>_w<w>   r₃ ∈ {0.30, 0.40, 0.50, 0.60, 0.70, 0.80}
//                        w  ∈ {0.5, 0.75, 1.0, 1.25, 1.5, 2.0} × 0.15，共 36 組（完整模型）
//      表 15 之單因子結果即 w = 0.15（r₃ 變動）與 r₃ = 0.60（w 變動）兩個切面。
//
//  最佳解之目標值分解（5.5 節）：f = V − C + V̄
//    V  前 k⋆ 步之期望回收價值 Σ v、C 期望拆卸成本 Σ c、V̄ 殘體期望價值 Σ v̄（公式 (4)）、
//    B̄ 前 k⋆ 步之期望破壞性拆卸次數 Σ β_{S(t)}(t)
//
//  用法    run_problem_analysis_case3 [E_max=20000] [threads=4] [seeds=10]
//  輸出    results/<案例>/problem_analysis_B<E_max>_runs.csv
//  統計    scripts/table_problem_analysis.py
// =============================================================================
#include "../src/gaddqn/ga_ddqn.hpp"
#include "../src/common/experiment.hpp"

#include <sstream>

using namespace dpa;

struct Scenario { std::string name, group; double r3, w; bool propagation; };

struct Decomposition { double V = 0, C = 0, Vbar = 0, Bbar = 0; };
static Decomposition decompose(const DecodedSolution& X, int k) {
    Decomposition q;
    for (int t = 1; t <= k; ++t) { q.V += X.v[t-1]; q.C += X.c[t-1]; q.Bbar += X.beta[t-1]; }
    for (int t = k + 1; t <= (int)X.seq.size(); ++t) {
        const int i = X.seq[t-1];
        const double dm = X.delta[(std::size_t)k * NP + (i - 1)];
        q.Vbar += (PART[i-1].Haz == 1) ? PART[i-1].R * R_TIER[DP] : PART[i-1].R * (1.0 - dm) * R_TIER[RC];
    }
    return q;
}

int main(int argc, char** argv) {
    torch::set_num_threads(1);
    torch::set_num_interop_threads(1);
    const std::size_t Emax = (argc >= 2) ? (std::size_t)std::stoul(argv[1]) : 20000;
    const int threads = (argc >= 3) ? (std::max)(1, std::stoi(argv[2])) : 4;
    const int nSeeds = (argc >= 4) ? (std::max)(1, std::stoi(argv[3])) : 10;

    data::enterResultDir();
    gaddqn::Params p; p.E_max = Emax;                                  // 表 7
    const auto seeds = exp::seedRange(8001, (unsigned)nSeeds);

    // 完整模型之資料備份（情境間還原）
    const auto liaBase = LIA; const double wBase = Wb; const auto tierBase = R_TIER;
    auto restore = [&] { LIA = liaBase; Wb = wBase; R_TIER = tierBase; };

    std::vector<Scenario> sc;
    sc.push_back({"ACC_FULL", "ACC", tierBase[RC], wBase, true});
    sc.push_back({"ACC_NONE", "ACC", tierBase[RC], wBase, false});
    for (double r3 : {0.30, 0.40, 0.50, 0.60, 0.70, 0.80})
        for (double m : {0.5, 0.75, 1.0, 1.25, 1.5, 2.0}) {
            std::ostringstream nm; nm << "GRID_r" << std::fixed << std::setprecision(2) << r3 << "_w" << std::setprecision(4) << wBase * m;
            sc.push_back({nm.str(), "GRID", r3, wBase * m, true});
        }

    const std::string path = "problem_analysis_B" + std::to_string(Emax) + "_runs.csv";
    std::ofstream o(path);
    o << "Scenario,Group,r3,w,Propagation,Seed,PlanF,TrueF,kStar,V,C,Vbar,Bbar,ConvCall,TimeSec,DecodedSeq\n";

    for (const auto& s : sc) {
        // 規劃模型
        restore();
        R_TIER[RC] = s.r3;
        Wb = s.w;
        if (!s.propagation) for (auto& l : LIA) l.pi = 0.0;            // 忽略損傷傳遞：π_l = 0
        const auto res = exp::runSeeds(seeds, threads, [&](unsigned sd) { return gaddqn::run(p, sd); }, s.name);

        // 評估模型：同一 r₃、w，損傷傳遞恆開啟
        restore();
        R_TIER[RC] = s.r3;
        Wb = s.w;
        for (std::size_t i = 0; i < seeds.size(); ++i) {
            const auto& r = res[i];
            const int k = r.best_dec.kStar;
            const DecodedSolution E = decode(r.best_chromosome);          // 拆卸序列只取決於幾何，與規劃時相同
            if (E.seq != r.best_dec.seq) throw std::runtime_error("decoded sequence changed between planning and evaluation");
            const double trueF = profitAtStop(E, k);
            const Decomposition q = decompose(E, k);
            o << s.name << ',' << s.group << ',' << std::fixed << std::setprecision(4) << s.r3 << ','
              << std::setprecision(5) << s.w << ',' << (int)s.propagation << ',' << seeds[i] << ','
              << std::setprecision(8) << r.best_fitness << ',' << trueF << ',' << k << ','
              << q.V << ',' << q.C << ',' << q.Vbar << ',' << std::setprecision(5) << q.Bbar << ','
              << r.best_found_call << ',' << std::setprecision(3) << r.time_sec << ','
              << exp::joinInts(E.seq) << '\n';
        }
        o.flush();
    }
    restore();
    std::cout << "Saved: " << path << '\n';
    return 0;
}
