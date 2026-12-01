// ============================================================================
//  Desk fan -- problem experiments with the FINAL GA+DDQN
//    (3 states REL+S28+S05, 2 actions A1/A2, clipped reward, P2 rm1 Rank-1 parameters)
//
//  ACC   value of modelling accumulated damage
//        ACC_FULL  : plan and evaluate with the full model
//        ACC_NONE  : plan with pi_l = 0 (no damage propagation -> no accumulation),
//                    then evaluate that SAME plan (same permutation, same stop k) with the full model
//                    (the decoded sequence depends only on geometry, checked for every run)
//  GRID  residue recovery ratio r3 x unit disassembly cost w   (full model)
//        r3 in {0.30,0.40,0.50,0.60,0.70,0.80}   (base 0.60, upper bound r2 = 0.80)
//        w  in {0.075,0.1125,0.15,0.1875,0.225,0.30} = base 0.15 x {0.5,0.75,1,1.25,1.5,2}
//        one-way sweeps are the slices w = 0.15 (r3 sweep) and r3 = 0.60 (w sweep)
//
//  cd D:\c++\DDQN_Final_test
//  .\build\Release\deskfan_sensitivity.exe [budget=20000] [threads=4] [seeds=10] [ranked.csv]
//  output: sensitivity\sens_B<budget>_runs.csv   (one row per scenario x seed)
//  then  : python ".\analyze tool\analyze_sensitivity.py" sensitivity\sens_B<budget>_runs.csv
// ============================================================================
#include "ga_ddqn_7s2a_core.hpp"

#include <filesystem>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <iostream>
#include <atomic>
#include <thread>
#include <mutex>
#include <map>
#include <functional>

using namespace std;
namespace fs = std::filesystem;

static vector<string> splitCsvS(const string& line) {
    vector<string> f; string x; stringstream ss(line);
    while (getline(ss, x, ',')) f.push_back(x);
    return f;
}

static Params loadRank1S(const string& rankedCsv, int budget, string& key) {
    ifstream in(rankedCsv);
    if (!in) throw runtime_error("cannot open ranked csv: " + rankedCsv);
    string hline, line;
    while (getline(in, hline)) if (!hline.empty() && hline[0] != '#') break;
    while (getline(in, line))  if (!line.empty() && line[0] != '#') break;
    const auto h = splitCsvS(hline), f = splitCsvS(line);
    map<string, int> I;
    for (int i = 0; i < (int)h.size(); ++i) I[h[i]] = i;
    auto need = [&](const string& n) -> const string& {
        auto it = I.find(n);
        if (it == I.end() || it->second >= (int)f.size()) throw runtime_error("ranked csv missing column: " + n);
        return f[it->second];
    };
    if (stoi(need("Rank")) != 1) throw runtime_error("first ranked row is not Rank=1");
    Params p;
    key = need("ConfigKey");
    p.pc = stod(need("pc"));               p.pm = stod(need("pm"));
    p.tour_k = stoi(need("tour_k"));       p.delta_s = stoi(need("delta_s"));
    p.delta_M = stoi(need("delta_M"));     p.ell_max = stoi(need("ell_max"));
    p.kappa = stod(need("kappa"));         p.r_invalid = stod(need("r_invalid"));
    p.gamma = stod(need("gamma"));         p.learning_rate = stod(need("lr"));
    p.batch_size = (size_t)stoull(need("batch"));
    p.replay_capacity = (size_t)stoull(need("replay"));
    p.target_sync_steps = stoi(need("target_sync"));
    p.hidden = stoi(need("hidden"));
    p.epsilon0 = stod(need("eps0"));       p.epsilon_min = stod(need("eps_min"));
    p.epsilon_horizon = stod(need("eps_horizon"));
    p.p_ls = stod(need("p_ls"));           p.dedupe = stoi(need("dedupe")) != 0;
    p.reward_mode = stoi(need("reward_mode"));
    p.n_actions = 2;
    p.max_decode_calls = budget;
    return p;
}

// ---- full-model data snapshot ----
struct Snap { decltype(LIA) lia; double wb; decltype(R_TIER) tier; };
static Snap BASE;
static void restoreBase() { LIA = BASE.lia; Wb = BASE.wb; R_TIER = BASE.tier; modelSwitch() = ModelSwitch{}; }

struct Scenario {
    string name, group;
    double r3, w;
    bool accumulate;          // false -> pi_l = 0 while planning
};

struct Parts { double rev = 0, cost = 0, resid = 0, expDestr = 0; };
static Parts decompose(const DecodedSolution& X, int k) {
    Parts q;
    for (int t = 1; t <= k; ++t) { q.rev += X.val[t-1]; q.cost += X.cost[t-1]; q.expDestr += X.pdPart[t-1]; }
    for (int t = k + 1; t <= (int)X.seq.size(); ++t) {
        const int i = X.seq[t-1];
        const double dm = X.dmTrace[(size_t)k * NP + (i - 1)];
        q.resid += (PART[i-1].Haz == 1) ? PART[i-1].R * R_TIER[DP] : PART[i-1].R * (1.0 - dm) * R_TIER[RC];
    }
    return q;
}

static string joinI(const vector<int>& v) {
    ostringstream os; for (size_t i = 0; i < v.size(); ++i) { if (i) os << ' '; os << v[i]; } return os.str();
}

int main(int argc, char** argv) {
    torch::set_num_threads(1);
    torch::set_num_interop_threads(1);
    const int budget  = (argc >= 2) ? stoi(argv[1]) : 20000;
    const int threads = (argc >= 3) ? (std::max)(1, stoi(argv[2])) : 4;
    const int nSeeds  = (argc >= 4) ? (std::max)(1, stoi(argv[3])) : 10;
    string ranked = (argc >= 5) ? argv[4]
        : "results\\DP_minus010\\tune_7s2a\\tune7s2a_p2_B10000_rm1_ranked.csv";

    string key;
    Params p;
    try { p = loadRank1S(ranked, budget, key); }
    catch (const exception& e) { cerr << "[RANK1 LOAD ERROR] " << e.what() << '\n'; return 1; }
    if (p.reward_mode != 1) { cerr << "[STOP] ranked row is not reward_mode 1 (clipped)\n"; return 1; }

    AblationConfig cfg;                         // final GA+DDQN = V5_DDQN of the P3 ablation
    cfg.name = "GA_DDQN"; cfg.mask = maskOf({28, 5}); cfg.ctrl = Control::DDQN;
    cfg.actions = {OLD_A1_ID, OLD_A2_ID}; cfg.stateSet = 1; cfg.useRel = true;

    vector<unsigned> seeds;                     // 8001.. : not used by tuning / ablation / formal runs
    for (int s = 0; s < nSeeds; ++s) seeds.push_back(8001u + (unsigned)s);

    BASE = {LIA, Wb, R_TIER};
    const double r3Base = R_TIER[RC], wBase = Wb;
    vector<Scenario> sc;
    sc.push_back({"ACC_FULL", "ACC", r3Base, wBase, true});
    sc.push_back({"ACC_NONE", "ACC", r3Base, wBase, false});
    for (double r3 : {0.30, 0.40, 0.50, 0.60, 0.70, 0.80})
        for (double m : {0.5, 0.75, 1.0, 1.25, 1.5, 2.0}) {
            ostringstream nm; nm << "GRID_r" << fixed << setprecision(2) << r3 << "_w" << setprecision(4) << wBase * m;
            sc.push_back({nm.str(), "GRID", r3, wBase * m, true});
        }

    fs::create_directories("sensitivity");
    const string out = "sensitivity/sens_B" + to_string(budget) + "_runs.csv";
    ofstream o(out);
    o << "Scenario,Group,r3,w,Accumulate,Seed,PlanF,TrueF,kStar,Revenue,DisCost,Residual,ExpDestructive,"
         "ConvCall,TimeSec,SeqCheck,DecodedSeq\n";

    cout << "Desk fan problem experiments with the final GA+DDQN\nRank-1 key = " << key
         << "\nbudget=" << budget << " threads=" << threads << " seeds=" << seeds.front() << "-" << seeds.back()
         << " scenarios=" << sc.size() << " runs=" << sc.size() * seeds.size() << "\n\n";

    (void)fastTables();
    { vector<int> v(NP); iota(v.begin(), v.end(), 1); (void)decodePermutation(v); }
    const auto t0 = chrono::steady_clock::now();
    int seqBad = 0;

    for (size_t si = 0; si < sc.size(); ++si) {
        const Scenario& s = sc[si];
        // ---- planning model ----
        restoreBase();
        R_TIER[RC] = s.r3;
        Wb = s.w;
        if (!s.accumulate) for (auto& l : LIA) l.pi = 0.0;

        vector<RunResult> res(seeds.size());
        atomic<size_t> next{0};
        auto worker = [&]() {
            for (;;) {
                const size_t i = next.fetch_add(1);
                if (i >= seeds.size()) return;
                vector<string> slog;
                res[i] = runOnce7s2a(p, seeds[i], cfg, slog);
            }
        };
        vector<thread> pool;
        for (int t = 0; t < threads; ++t) pool.emplace_back(worker);
        for (auto& th : pool) th.join();

        // ---- evaluation model: same r3 / w, accumulation always ON ----
        restoreBase();
        R_TIER[RC] = s.r3;
        Wb = s.w;
        double best = -1e300;
        for (size_t i = 0; i < seeds.size(); ++i) {
            const RunResult& r = res[i];
            const int k = r.best_dec.kStar;
            const DecodedSolution E = decodePermutation(r.best_chromosome);
            const bool same = (E.seq == r.best_dec.seq);
            if (!same) ++seqBad;
            const double trueF = valueAtStop(E, k);
            const Parts q = decompose(E, k);
            best = (std::max)(best, trueF);
            o << s.name << ',' << s.group << ',' << fixed << setprecision(4) << s.r3 << ',' << setprecision(5) << s.w << ','
              << (int)s.accumulate << ',' << seeds[i] << ',' << setprecision(8) << r.best_fitness << ',' << trueF << ','
              << k << ',' << q.rev << ',' << q.cost << ',' << q.resid << ',' << setprecision(5) << q.expDestr << ','
              << r.best_found_call << ',' << setprecision(3) << r.time_sec << ',' << (same ? "OK" : "MISMATCH") << ','
              << joinI(E.seq) << '\n';
        }
        o.flush();
        const double el = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
        cout << left << setw(26) << s.name << " best F(full model)=" << fixed << setprecision(4) << best
             << "  [" << (si + 1) << '/' << sc.size() << "  " << setprecision(1) << el / 60.0 << " min]\n" << flush;
    }
    restoreBase();
    if (seqBad) cerr << "[WARN] " << seqBad << " runs: decoded sequence changed between planning and evaluation\n";
    cout << "\nSaved: " << out << "\nnext : python \".\\analyze tool\\analyze_sensitivity.py\" " << out << '\n';
    return seqBad ? 2 : 0;
}
