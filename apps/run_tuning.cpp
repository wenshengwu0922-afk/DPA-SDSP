// =============================================================================
//  apps/run_tuning.cpp — Section 5.2: parameter tuning of the baselines (Table 8)
//  The GA_DDQN option is not used for the reported results; the GA+DDQN parameters in Table 7 come from
//  legacy/deskfan_tune_7s2a.cpp.
//
//  Procedure:
//    Common setting  Case 3 (desk fan), E_max = 10,000, population size 100
//    Stage 1 screening  grid search; each configuration is run once per seed 1001–1010 and ranked by mean objective value
//                ties in the mean are broken by: fewer failures (F < 371), more BKS hits, fewer mean evaluations to convergence
//      - full grid <= 2,500 configurations: the full grid is run at once (QL-GA, DMACO, MBO-QL)
//      - full grid  > 2,500 configurations: two full grids are run in sequence (QL-PSO, GA+DDQN)
//          1a search parameters: learning parameters fixed at their default values
//          1b learning parameters: search parameters fixed at the rank-1 configuration of 1a
//    Stage 2 confirmation  the top 5 screening configurations are rerun once per seed 2001–2030 (no overlap with screening or other experiments);
//                scripts/table_tuning.py applies the Friedman test and, if significant, Wilcoxon signed-rank tests
//                (two-sided, Holm-adjusted) between the highest-mean configuration and the other 4; the highest mean is selected (Table 8).
//
//  Candidate parameters (number of configurations)
//    GA+DDQN  1a  p_c 6 × p_m 7 × n_T 4 × Δ_s 5 = 840 (the duplicate check is part of the algorithm, Step 3, and always enabled)
//                 (in 1a the learning parameters are fixed at p_ls = 1, γ = 0.5, α = 10⁻³, ε₀ = 0.5, ε_min = 0.05, h = 100)
//             1b  p_ls 3 × γ 3 × α 3 × ε₀ 3 × ε_min 3 × h 3 = 729
//                 (B = 32, M = 20,000, C_syn = 100, n_h = 64, λ_max = 12, η = 0.96 fixed)
//    QL-PSO   1a  K 9 × exchange rate 8 × gbest OX ratio 5 × merge dedupe 2 = 720 (α, γ, ε fixed at the original values 0.01, 0.9, 0.3)
//             1b  α 8 × γ 6 × ε 8 = 384
//    QL-GA        p_c 6 × p_m 6 × α 6 × γ 6 = 1,296
//    DMACO        (α, β) 4 × global evaporation γ 4 × local evaporation ρ 4 × threshold schedule 4 × ω 3 = 768
//    MBO-QL       variant 2 × (k, x) 14 × m 3 × α 3 × γ 4 × q0 2 = 2,016, plus 6 original-paper settings = 2,022
//
//  Usage   run_tuning_case3 [method=all] [E_max=10000] [threads=4]
//          method ∈ {all, GA_DDQN, QL_PSO, QL_GA, DMACO, MBO_QL}
//          run_tuning_case3 <method> list      only list the candidates of stage 1 (or 1a)
//  Output  results/<case>/tuning/<method>_<stage>_B<E>_runs.csv     stage = grid, s1a, s1b
//                               <method>_<stage>_B<E>_summary.csv  one row per configuration (written on completion; an interrupted run resumes)
//                               <method>_<stage>_B<E>_ranked.csv   sorted by mean
//                               <method>_confirm_B<E>_runs.csv    stage 2: top 5 × 30 seeds
//          python scripts/table_tuning.py results/<case>/tuning   produces the confirmation tests and Table 8
// =============================================================================
#include "../src/gaddqn/ga_ddqn.hpp"
#include "../src/baselines/qlpso.hpp"
#include "../src/baselines/qlga.hpp"
#include "../src/baselines/dmaco.hpp"
#include "../src/baselines/mboql.hpp"
#include "../src/common/experiment.hpp"

#include <map>
#include <set>
#include <sstream>

using namespace dpa;
namespace fs = std::filesystem;

constexpr int TOP_CONFIRM = 5;
constexpr double FAIL_F = 371.0;        // failure threshold (same as the ablation analysis, Section 5.4)
constexpr double BKS_F  = 373.78992;    // BKS of Case 3 (Table 6: 373.7899)
inline std::vector<unsigned> confirmSeeds() { return exp::seedRange(2001, 30); }   // Section 5.2 confirmation stage

struct Outcome { double F; int kStar; std::size_t conv; };

template <class P> struct Cand { std::string key, cols; P p; };
template <class P> using Grid = std::vector<Cand<P>>;

template <class... T>
std::string csvJoin(const T&... v) { std::ostringstream os; ((os << v << ','), ...); std::string s = os.str(); s.pop_back(); return s; }

template <class P>
void push(Grid<P>& G, const std::string& cols, const P& p) {
    std::string key = cols;
    std::replace(key.begin(), key.end(), ',', '_');                         // the key (first CSV column) contains no commas
    G.push_back({key, cols, p});
}

static std::vector<std::string> splitCsv(const std::string& line) {
    std::vector<std::string> f; std::stringstream ss(line); std::string x;
    while (std::getline(ss, x, ',')) f.push_back(x);
    return f;
}

static void progress(std::size_t k, std::size_t n, std::chrono::steady_clock::time_point t0) {
    if (k % 25 != 0 && k != n) return;
    const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "  [" << k << "/" << n << "]  elapsed " << std::fixed << std::setprecision(1) << el / 60
              << " min  ETA " << el / k * (n - k) / 60 << " min\n" << std::flush;
}

// ---------------------------------------------------------------- Stage 1: grid screening (returns the sorted indices)
template <class P, class Run>
std::vector<std::size_t> screen(const std::string& prefix, const std::string& header, const Grid<P>& G, Run run, int threads) {
    const auto seeds = exp::tuningSeeds();
    const std::string runsPath = prefix + "_runs.csv", sumPath = prefix + "_summary.csv", rankPath = prefix + "_ranked.csv";
    const std::string sumHeader = "Key," + header + ",N,Best,Mean,Std,Median,Worst,Mean_kStar,Mean_ConvCall";

    std::map<std::string, std::string> done;                                // resume: configurations already completed
    { std::ifstream f(sumPath); std::string line; bool h = true;
      while (std::getline(f, line)) { if (h) { h = false; continue; } const auto c = line.find(','); if (c != std::string::npos) done[line.substr(0, c)] = line; } }
    std::vector<std::size_t> todo;
    for (std::size_t i = 0; i < G.size(); ++i) if (!done.count(G[i].key)) todo.push_back(i);

    const bool fresh = done.empty();
    std::ofstream runs(runsPath, fresh ? std::ios::trunc : std::ios::app), sum(sumPath, fresh ? std::ios::trunc : std::ios::app);
    if (fresh) { runs << "Key," << header << ",Seed,BestF,kStar,ConvCall\n"; sum << sumHeader << '\n'; }
    std::cout << prefix << "  candidates = " << G.size() << "  done = " << G.size() - todo.size() << "  to run = " << todo.size()
              << "  seeds = 1001-1010\n" << std::flush;

    std::atomic<std::size_t> next{0}, fin{0};
    std::mutex io;
    const auto t0 = std::chrono::steady_clock::now();
    auto worker = [&]() {
        for (;;) {
            const std::size_t j = next.fetch_add(1);
            if (j >= todo.size()) return;
            const Cand<P>& c = G[todo[j]];
            std::vector<double> F; double kS = 0, cc = 0;
            std::ostringstream rl;
            rl << std::fixed;
            for (unsigned s : seeds) {
                const Outcome o = run(c.p, s);
                F.push_back(o.F); kS += o.kStar; cc += (double)o.conv;
                rl << c.key << ',' << c.cols << ',' << s << ',' << std::setprecision(10) << o.F << ',' << o.kStar << ',' << o.conv << '\n';
            }
            const double n = (double)F.size();
            const double mean = std::accumulate(F.begin(), F.end(), 0.0) / n;
            double ss = 0; for (double f : F) ss += (f - mean) * (f - mean);
            std::vector<double> s = F; std::sort(s.begin(), s.end());
            const double med = (s.size() % 2) ? s[s.size() / 2] : 0.5 * (s[s.size() / 2 - 1] + s[s.size() / 2]);
            std::ostringstream sl;
            sl << c.key << ',' << c.cols << ',' << s.size() << ',' << std::fixed << std::setprecision(10) << s.back() << ','
               << mean << ',' << (s.size() > 1 ? std::sqrt(ss / (n - 1)) : 0.0) << ',' << med << ',' << s.front() << ','
               << std::setprecision(4) << kS / n << ',' << cc / n;
            std::lock_guard<std::mutex> lk(io);
            runs << rl.str(); runs.flush();
            sum << sl.str() << '\n'; sum.flush();
            done[c.key] = sl.str();
            progress(++fin, todo.size(), t0);
        }
    };
    std::vector<std::thread> pool;
    for (int t = 0; t < (std::max)(1, threads); ++t) pool.emplace_back(worker);
    for (auto& th : pool) th.join();

    // Ranking (statistics recomputed from the runs file, using the ranking rule of the original tuning program):
    //   higher Mean first; for equal Mean (difference < 10⁻⁹) compare fewer failures (F < 371), more BKS hits,
    //   fewer mean evaluations to convergence e^imp, and finally the candidate order.
    std::set<std::string> keys; for (const auto& c : G) keys.insert(c.key);
    std::map<std::string, std::map<unsigned, std::array<double, 3>>> R;     // key → seed → {F, k⋆, e^imp}
    { std::ifstream f(runsPath); std::string line; bool h = true;
      while (std::getline(f, line)) {
          if (h) { h = false; continue; }
          const auto v = splitCsv(line);
          if (v.size() < 5 || !keys.count(v[0])) continue;
          const std::size_t m = v.size();
          R[v[0]][(unsigned)std::stoul(v[m - 4])] = {std::stod(v[m - 3]), std::stod(v[m - 2]), std::stod(v[m - 1])};
      } }
    struct Row { std::size_t idx; double mean, sd, best, worst, med, kS, conv; int fail, hits, n; };
    std::vector<Row> rows;
    for (std::size_t i = 0; i < G.size(); ++i) {
        const auto& m = R[G[i].key];
        Row r{i, 0, 0, -1e300, 1e300, 0, 0, 0, 0, 0, (int)m.size()};
        std::vector<double> F;
        for (const auto& [sd, x] : m) {
            F.push_back(x[0]); r.mean += x[0]; r.kS += x[1]; r.conv += x[2];
            r.best = (std::max)(r.best, x[0]); r.worst = (std::min)(r.worst, x[0]);
            r.fail += (x[0] < FAIL_F); r.hits += (x[0] >= BKS_F);
        }
        if (F.empty()) continue;
        const double n = (double)F.size();
        r.mean /= n; r.kS /= n; r.conv /= n;
        for (double f : F) r.sd += (f - r.mean) * (f - r.mean);
        r.sd = F.size() > 1 ? std::sqrt(r.sd / (n - 1)) : 0.0;
        std::sort(F.begin(), F.end());
        r.med = (F.size() % 2) ? F[F.size() / 2] : 0.5 * (F[F.size() / 2 - 1] + F[F.size() / 2]);
        rows.push_back(r);
    }
    std::stable_sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) {
        if (std::abs(a.mean - b.mean) > 1e-9) return a.mean > b.mean;
        if (a.fail != b.fail) return a.fail < b.fail;
        if (a.hits != b.hits) return a.hits > b.hits;
        if (std::abs(a.conv - b.conv) > 1e-9) return a.conv < b.conv;
        return a.idx < b.idx; });
    std::ofstream rk(rankPath);
    rk << "Rank,Key," << header << ",N,Best,Mean,Std,Median,Worst,Fail,BKSHits,Mean_kStar,Mean_ConvCall\n";
    std::vector<std::size_t> order;
    std::size_t ties = 0;
    for (std::size_t r = 0; r < rows.size(); ++r) {
        const Row& x = rows[r];
        rk << (r + 1) << ',' << G[x.idx].key << ',' << G[x.idx].cols << ',' << x.n << ',' << std::fixed << std::setprecision(10)
           << x.best << ',' << x.mean << ',' << x.sd << ',' << x.med << ',' << x.worst << ',' << x.fail << ',' << x.hits << ','
           << std::setprecision(4) << x.kS << ',' << x.conv << '\n';
        order.push_back(x.idx);
        if (std::abs(x.mean - rows[0].mean) <= 1e-9) ++ties;
    }
    std::cout << "  Rank 1: " << header << " = " << G[order[0]].cols << "  Mean = " << std::fixed << std::setprecision(4)
              << rows[0].mean << "  (configs tied on Mean: " << ties << ")\n" << std::flush;
    return order;
}

// ---------------------------------------------------------------- Stage 2: confirm the top 5 with 30 new seeds
template <class P, class Run>
void confirm(const std::string& path, const std::string& header, const Grid<P>& G, const std::vector<std::size_t>& order, Run run, int threads) {
    const auto seeds = confirmSeeds();
    const int top = (std::min)((int)order.size(), TOP_CONFIRM);
    {   // skip if the file exists and contains the current top 5; rerun if the ranking changed
        std::set<std::string> want, have; std::size_t lines = 0;
        for (int r = 0; r < top; ++r) want.insert(G[order[r]].key);
        std::ifstream f(path); std::string l; bool h = true;
        while (std::getline(f, l)) { if (h) { h = false; continue; } ++lines; const auto v = splitCsv(l); if (v.size() > 1) have.insert(v[1]); }
        if (lines == (std::size_t)top * seeds.size() && have == want) { std::cout << path << "  already complete\n\n"; return; }
    }
    struct Job { int rank; unsigned seed; };
    std::vector<Job> jobs;
    for (int r = 0; r < top; ++r) for (unsigned s : seeds) jobs.push_back({r, s});
    std::vector<Outcome> out(jobs.size());
    std::cout << path << "  top " << top << " x seeds 2001-2030\n" << std::flush;
    std::atomic<std::size_t> next{0}, fin{0};
    std::mutex io;
    const auto t0 = std::chrono::steady_clock::now();
    auto worker = [&]() {
        for (;;) {
            const std::size_t j = next.fetch_add(1);
            if (j >= jobs.size()) return;
            out[j] = run(G[order[jobs[j].rank]].p, jobs[j].seed);
            std::lock_guard<std::mutex> lk(io);
            progress(++fin, jobs.size(), t0);
        }
    };
    std::vector<std::thread> pool;
    for (int t = 0; t < (std::max)(1, threads); ++t) pool.emplace_back(worker);
    for (auto& th : pool) th.join();
    std::ofstream o(path);
    o << "ScreenRank,Key," << header << ",Seed,BestF,kStar,ConvCall\n" << std::fixed;
    for (std::size_t j = 0; j < jobs.size(); ++j) {
        const auto& c = G[order[jobs[j].rank]];
        o << jobs[j].rank + 1 << ',' << c.key << ',' << c.cols << ',' << jobs[j].seed << ',' << std::setprecision(10)
          << out[j].F << ',' << out[j].kStar << ',' << out[j].conv << '\n';
    }
    std::cout << "\n";
}

template <class R> Outcome outcomeOf(const R& r) { return {r.best_fitness, r.best_dec.kStar, r.best_found_call}; }

// ================================================================ Candidate parameters of each method
// ---------------------------------------------------------------- GA+DDQN
static const std::string GD_HEADER = "p_c,p_m,n_T,delta_s,dedupe,p_ls,gamma,alpha,eps0,eps_min,h";
static std::string gdCols(const gaddqn::Params& p) {
    return csvJoin(p.p_c, p.p_m, p.n_T, p.delta_s, (int)p.dedupe, p.p_ls, p.gamma, p.alpha, p.eps0, p.eps_min, p.h);
}
static Grid<gaddqn::Params> gdStage1a(std::size_t E) {
    Grid<gaddqn::Params> G;
    for (double pc : {0.5, 0.6, 0.7, 0.8, 0.9, 1.0}) for (double pm : {0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9})
    for (int nT : {2, 3, 4, 5}) for (int ds : {1, 2, 3, 5, 8}) {
        gaddqn::Params p; p.E_max = E;
        p.p_ls = 1.0; p.gamma = 0.5; p.alpha = 1e-3;                        // learning parameters fixed at the Table 7 values
        p.eps0 = 0.5; p.eps_min = 0.05; p.h = 100.0;
        p.p_c = pc; p.p_m = pm; p.n_T = nT; p.delta_s = ds;
        p.dedupe = true;                                                    // the duplicate check is part of the algorithm (Step 3), always enabled
        push(G, gdCols(p), p);
    }
    return G;
}
static Grid<gaddqn::Params> gdStage1b(const gaddqn::Params& base) {
    Grid<gaddqn::Params> G;
    for (double pls : {0.5, 0.75, 1.0}) for (double g : {0.0, 0.5, 0.9}) for (double a : {3e-4, 1e-3, 3e-3})
    for (double e0 : {0.5, 0.75, 1.0}) for (double em : {0.01, 0.05, 0.10}) for (double h : {50.0, 100.0, 200.0}) {
        gaddqn::Params p = base;
        p.p_ls = pls; p.gamma = g; p.alpha = a; p.eps0 = e0; p.eps_min = em; p.h = h;
        push(G, gdCols(p), p);
    }
    return G;
}
static Outcome gdRun(const gaddqn::Params& p, unsigned s) { return outcomeOf(gaddqn::run(p, s)); }

// ---------------------------------------------------------------- QL-PSO
static const std::string PSO_HEADER = "K,alpha,gamma,epsilon,exchange_rate,gbest_ox_rate,dedupe";
static std::string psoCols(const qlpso::Params& p) {
    return csvJoin(p.K, p.alpha, p.gamma, p.epsilon, p.exchange_rate, p.gbest_ox_rate, (int)p.dedupe_merge);
}
static Grid<qlpso::Params> psoStage1a(std::size_t E) {
    Grid<qlpso::Params> G;
    for (int K : {3, 5, 10, 15, 20, 25, 30, 40, 60}) for (double x : {0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0})
    for (double ox : {0.0, 0.1, 0.3, 0.5, 0.8}) for (bool dd : {false, true}) {
        qlpso::Params p; p.max_decode_calls = E;
        p.alpha = 0.01; p.gamma = 0.9; p.epsilon = 0.3;                     // original values (Xiao et al., 2025)
        p.K = K; p.exchange_rate = x; p.gbest_ox_rate = ox; p.dedupe_merge = dd;
        push(G, psoCols(p), p);
    }
    return G;
}
static Grid<qlpso::Params> psoStage1b(const qlpso::Params& base) {
    Grid<qlpso::Params> G;
    for (double a : {0.001, 0.005, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5}) for (double g : {0.0, 0.5, 0.8, 0.9, 0.95, 0.99})
    for (double e : {0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0}) {
        qlpso::Params p = base; p.alpha = a; p.gamma = g; p.epsilon = e;
        push(G, psoCols(p), p);
    }
    return G;
}
static Outcome psoRun(const qlpso::Params& p, unsigned s) { return outcomeOf(qlpso::runOnce(p, s)); }

// ---------------------------------------------------------------- QL-GA
static const std::string QLGA_HEADER = "pc,pm,alpha,gamma";
static Grid<qlga::Params> qlgaGrid(std::size_t E) {
    Grid<qlga::Params> G;
    for (double pc : {0.70, 0.75, 0.80, 0.85, 0.90, 0.95}) for (double pm : {0.05, 0.10, 0.15, 0.20, 0.25, 0.30})
    for (double a : {0.05, 0.10, 0.20, 0.30, 0.50, 0.70}) for (double g : {0.00, 0.30, 0.50, 0.70, 0.90, 0.99}) {
        qlga::Params p; p.max_decode_calls = E; p.pc = pc; p.pm = pm; p.alpha = a; p.gamma = g;
        push(G, csvJoin(pc, pm, a, g), p);
    }
    return G;
}
static Outcome qlgaRun(const qlga::Params& p, unsigned s) { return outcomeOf(qlga::runOnce(p, s)); }

// ---------------------------------------------------------------- DMACO
static const std::string DMACO_HEADER = "alpha,beta,gamma,rho,omega,r1_0,r1_G,r2_0,r2_G,r3_0,r3_G";
static Grid<dmaco::Params> dmacoGrid(std::size_t E) {
    struct R { double r10, r1G, r20, r2G, r30, r3G; };
    const std::vector<std::pair<double, double>> AB{{1.5, 1.5}, {2, 1.5}, {1.5, 2}, {2, 2}};
    const std::vector<R> RS{{0.3, 0.1, 1.0, 0.5, 0.7, 0.7}, {0.2, 0.0, 1.0, 0.5, 0.7, 0.7},
                            {0.2, 0.0, 0.9, 0.4, 0.7, 0.7}, {0.2, 0.0, 1.0, 0.5, 0.8, 0.8}};
    Grid<dmaco::Params> G;
    for (auto ab : AB) for (double g : {0.2, 0.3, 0.4, 0.5}) for (double rh : {0.0, 0.05, 0.1, 0.15})
    for (const auto& rs : RS) for (double w : {10.0, 30.0, 50.0}) {
        dmaco::Params p; p.max_decode_calls = E;
        p.alpha = ab.first; p.beta = ab.second; p.gamma = g; p.rho = rh; p.omega = w;
        p.r1_0 = rs.r10; p.r1_G = rs.r1G; p.r2_0 = rs.r20; p.r2_G = rs.r2G; p.r3_0 = rs.r30; p.r3_G = rs.r3G;
        push(G, csvJoin(p.alpha, p.beta, p.gamma, p.rho, p.omega, p.r1_0, p.r1_G, p.r2_0, p.r2_G, p.r3_0, p.r3_G), p);
    }
    return G;
}
static Outcome dmacoRun(const dmaco::Params& p, unsigned s) { return outcomeOf(dmaco::runOnce(p, s)); }

// ---------------------------------------------------------------- MBO-QL
static const std::string MBO_HEADER = "variant,k,x,m,alpha,gamma,q0";
static Grid<mboql::Params> mboqlGrid(std::size_t E) {
    const std::vector<std::pair<int, int>> KX{{3, 1}, {3, 2}, {5, 1}, {5, 2}, {5, 3}, {5, 4},
                                              {7, 1}, {7, 2}, {7, 3}, {7, 4}, {9, 1}, {9, 2}, {9, 3}, {9, 4}};
    Grid<mboql::Params> G;
    auto add = [&](const mboql::Params& p) { push(G, csvJoin(p.variant, p.k, p.x, p.m, p.alpha, p.gamma, p.q0), p); };
    for (int v : {(int)mboql::QL1, (int)mboql::QL2}) for (auto kx : KX) for (int mm : {5, 10, 20})
    for (double a : {0.1, 0.5, 0.9}) for (double g : {0.1, 0.3, 0.6, 0.9}) for (double q0 : {0.0, 1.0}) {
        mboql::Params p; p.max_decode_calls = E;
        p.variant = v; p.k = kx.first; p.x = kx.second; p.m = mm; p.alpha = a; p.gamma = g; p.q0 = q0;
        add(p);
    }
    for (int mm : {5, 10, 20}) {                                            // original settings (Yang et al., 2026)
        mboql::Params p1; p1.max_decode_calls = E;
        p1.variant = mboql::QL1; p1.k = 60; p1.x = 40; p1.m = mm; p1.alpha = 0.9; p1.gamma = 0.3; p1.q0 = 1.0;
        add(p1);
        mboql::Params p2 = p1; p2.variant = mboql::QL2; p2.x = 20; p2.alpha = 0.8;
        add(p2);
    }
    return G;
}
static Outcome mboqlRun(const mboql::Params& p, unsigned s) { return outcomeOf(mboql::runOnce(p, s)); }

// ================================================================ main
template <class P>
void list(const std::string& header, const Grid<P>& G) {
    std::cout << header << '\n';
    for (const auto& c : G) std::cout << c.cols << '\n';
}

template <class P, class Run>
void oneStage(const std::string& m, const std::string& header, const Grid<P>& G, Run run, std::size_t E, int threads) {
    const std::string B = "_B" + std::to_string(E);
    const auto order = screen("tuning/" + m + "_grid" + B, header, G, run, threads);
    confirm("tuning/" + m + "_confirm" + B + "_runs.csv", header, G, order, run, threads);
}

template <class P, class Run, class Next>
void twoStage(const std::string& m, const std::string& header, const Grid<P>& G1, Next stage1b, Run run, std::size_t E, int threads) {
    const std::string B = "_B" + std::to_string(E);
    const auto o1 = screen("tuning/" + m + "_s1a" + B, header, G1, run, threads);
    const Grid<P> G2 = stage1b(G1[o1[0]].p);
    const auto o2 = screen("tuning/" + m + "_s1b" + B, header, G2, run, threads);
    confirm("tuning/" + m + "_confirm" + B + "_runs.csv", header, G2, o2, run, threads);
}

int main(int argc, char** argv) {
    const std::string method = (argc >= 2) ? argv[1] : "all";
    const bool listOnly = (argc >= 3) && std::string(argv[2]) == "list";
    const std::size_t E = (argc >= 3 && !listOnly) ? (std::size_t)std::stoul(argv[2]) : 10000;
    const int threads = (argc >= 4) ? (std::max)(1, std::stoi(argv[3])) : 4;
    torch::set_num_threads(1);
    const std::vector<std::string> ms = (method == "all")
        ? std::vector<std::string>{"GA_DDQN", "QL_PSO", "QL_GA", "DMACO", "MBO_QL"} : std::vector<std::string>{method};
    if (listOnly) {
        for (const auto& m : ms) {
            if (m == "GA_DDQN") list(GD_HEADER, gdStage1a(E));
            else if (m == "QL_PSO") list(PSO_HEADER, psoStage1a(E));
            else if (m == "QL_GA") list(QLGA_HEADER, qlgaGrid(E));
            else if (m == "DMACO") list(DMACO_HEADER, dmacoGrid(E));
            else if (m == "MBO_QL") list(MBO_HEADER, mboqlGrid(E));
            else { std::cerr << "unknown method " << m << '\n'; return 1; }
        }
        return 0;
    }
    data::enterResultDir();
    fs::create_directories("tuning");
    std::cout << "E_max = " << E << "  threads = " << threads << "\n\n";
    for (const auto& m : ms) {
        if (m == "GA_DDQN") twoStage(m, GD_HEADER, gdStage1a(E), gdStage1b, gdRun, E, threads);
        else if (m == "QL_PSO") twoStage(m, PSO_HEADER, psoStage1a(E), psoStage1b, psoRun, E, threads);
        else if (m == "QL_GA") oneStage(m, QLGA_HEADER, qlgaGrid(E), qlgaRun, E, threads);
        else if (m == "DMACO") oneStage(m, DMACO_HEADER, dmacoGrid(E), dmacoRun, E, threads);
        else if (m == "MBO_QL") oneStage(m, MBO_HEADER, mboqlGrid(E), mboqlRun, E, threads);
        else { std::cerr << "unknown method " << m << '\n'; return 1; }
    }
    return 0;
}
