// =============================================================================
//  apps/run_problem_analysis.cpp — Section 5.5: problem characteristic analysis (Tables 14, 15, Fig. 13)
//
//  Case 3; base setting r₃ = 0.60, w = 0.15. Each scenario is solved 10 times by GA+DDQN (Table 7 parameters)
//  (E_max = 20,000, seeds 8001–8010); the run with the highest objective value gives the best solution of the scenario.
//
//  Scenarios
//    5.5.1 Damage propagation (Table 14)
//      ACC_FULL   planned and evaluated with the full model
//      ACC_NONE   planned with the model that ignores damage propagation (π_l = 0, damage probabilities stay at δ_i⁰),
//                 then the same plan is evaluated with the full model (same priority list, same stopping point k)
//    5.5.2–5.5.3 Material recovery value ratio and unit time disassembly cost (Table 15, Fig. 13)
//      GRID_r<r₃>_w<w>   r₃ ∈ {0.30, 0.40, 0.50, 0.60, 0.70, 0.80}
//                        w  ∈ {0.5, 0.75, 1.0, 1.25, 1.5, 2.0} × 0.15, 36 combinations in total (full model)
//      The one-factor results in Table 15 are the two slices w = 0.15 (r₃ varies) and r₃ = 0.60 (w varies).
//
//  Decomposition of the best objective value (Section 5.5): f = V − C + V̄
//    V  expected recovery value Σ v of the first k⋆ steps, C expected disassembly cost Σ c, V̄ expected residual value Σ v̄ (Eq. (4)),
//    B̄ expected number of destructive disassemblies Σ β_{S(t)}(t) in the first k⋆ steps
//
//  Usage   run_problem_analysis_case3 [E_max=20000] [threads=4] [seeds=10]
//  Output  results/<case>/problem_analysis_B<E_max>_runs.csv
//  Stats   scripts/table_problem_analysis.py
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
    gaddqn::Params p; p.E_max = Emax;                                  // Table 7
    const auto seeds = exp::seedRange(8001, (unsigned)nSeeds);

    // Backup of the full-model data (restored between scenarios)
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
        // Planning model
        restore();
        R_TIER[RC] = s.r3;
        Wb = s.w;
        if (!s.propagation) for (auto& l : LIA) l.pi = 0.0;            // ignore damage propagation: π_l = 0
        const auto res = exp::runSeeds(seeds, threads, [&](unsigned sd) { return gaddqn::run(p, sd); }, s.name);

        // Evaluation model: same r₃ and w, damage propagation always on
        restore();
        R_TIER[RC] = s.r3;
        Wb = s.w;
        for (std::size_t i = 0; i < seeds.size(); ++i) {
            const auto& r = res[i];
            const int k = r.best_dec.kStar;
            const DecodedSolution E = decode(r.best_chromosome);          // the disassembly sequence depends only on geometry, identical to planning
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
