// ============================================================================
//  GA+DDQN (final v5) -- formal comparison run
//    states  : REL + S28 + S05 (3-D input)
//    actions : A1 = path relinking (old a6), A2 = subassembly defer (old a7)
//    reward  : clipped (reward_mode 1); all parameters = Rank 1 of the P2 rm1 ranked csv
//  Same 30 formal seeds and output format as the baselines (deskfan_qlga_tuned_rank1.cpp):
//    formal_B<budget>_GA_DDQN.csv
//    convergence_curve/formal_B<budget>_GA_DDQN_convergence.csv
//      (Algorithm,Seed,NFE,BestF; one row per decoder call, cumulative best-so-far)
//
//  cd D:\c++\DDQN_Final_test
//  .\build\Release\deskfan_gaddqn_formal.exe [budget=40000] [threads=4] [ranked.csv]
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

using namespace std;
namespace fs = std::filesystem;

static const char* EXPECTED_KEY =
    "pc0.5_pm0.9_tk5_ds2_dd1_ka0_g0.5_lr0.001_b32_rp20000_ts100_h64_e00.5_em0.05_eh100_pls1_rm1";

static vector<string> splitCsvF(const string& line) {
    vector<string> f; string x; stringstream ss(line);
    while (getline(ss, x, ',')) f.push_back(x);
    return f;
}

// same reader as final_ablation_7s2a.cpp (comment lines '#' skipped, first data row = Rank 1)
static Params loadRank1F(const string& rankedCsv, int budget, string& key) {
    ifstream in(rankedCsv);
    if (!in) throw runtime_error("cannot open ranked csv: " + rankedCsv);
    string hline, line;
    while (getline(in, hline)) if (!hline.empty() && hline[0] != '#') break;
    while (getline(in, line))  if (!line.empty() && line[0] != '#') break;
    const auto h = splitCsvF(hline), f = splitCsvF(line);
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

int main(int argc, char** argv) {
    torch::set_num_threads(1);
    torch::set_num_interop_threads(1);

    const int budget  = (argc >= 2) ? stoi(argv[1]) : 40000;
    const int threads = (argc >= 3) ? (std::max)(1, stoi(argv[2])) : 4;
    string ranked = (argc >= 4) ? argv[3]
        : "results\\DP_minus010\\tune_7s2a\\tune7s2a_p2_B10000_rm1_ranked.csv";
    // case wrappers (case_fan.hpp / case_flashlight.hpp) run inside a sub-folder -> look one level up
    if (!fs::exists(ranked) && fs::exists(fs::path("..") / ranked)) ranked = (fs::path("..") / ranked).string();

    string key;
    Params p;
    try { p = loadRank1F(ranked, budget, key); }
    catch (const exception& e) { cerr << "[RANK1 LOAD ERROR] " << e.what() << '\n'; return 1; }
    if (p.reward_mode != 1) { cerr << "[STOP] ranked row is not reward_mode 1 (clipped)\n"; return 1; }
    if (key != EXPECTED_KEY)
        cerr << "[WARN] Rank-1 key differs from the P2 rm1 key used in P3:\n  " << key << '\n';

    // final configuration = V5_DDQN of the P3 ablation
    AblationConfig cfg;
    cfg.name = "GA_DDQN";
    cfg.mask = maskOf({28, 5});
    cfg.ctrl = Control::DDQN;
    cfg.actions = {OLD_A1_ID, OLD_A2_ID};
    cfg.stateSet = 1;
    cfg.useRel = true;

    const vector<unsigned> seeds = {
        12345, 23456, 34567, 45678, 56789,
        67890, 78901, 89012, 90123, 13579,
        24680, 35791, 46802, 57913, 68024,
        79135, 80246, 91357, 10468, 21579,
        32680, 43791, 54802, 65913, 76024,
        87135, 98246, 19357, 20468, 31579
    };

    cout << "GA+DDQN final (3 states REL+S28+S05, 2 actions A1/A2, clipped reward)\n"
         << "Rank-1 key = " << key << '\n'
         << "N=" << p.pop_size << " budget=" << budget << " threads=" << threads
         << " pc=" << p.pc << " pm=" << p.pm << " tour_k=" << p.tour_k
         << " gamma=" << p.gamma << " lr=" << p.learning_rate << " p_ls=" << p.p_ls << "\n\n";

    (void)fastTables();
    { vector<int> v(NP); iota(v.begin(), v.end(), 1); (void)decodePermutation(v); }

    const size_t S = seeds.size();
    vector<RunResult> res(S);
    vector<vector<double>> traces(S);
    vector<char> ok(S, 0);
    atomic<size_t> next{0};
    mutex io;

    auto worker = [&]() {
        for (;;) {
            const size_t i = next.fetch_add(1);
            if (i >= S) return;
            traces[i].reserve((size_t)budget);
            tl_bestByNfe = &traces[i];
            vector<string> slog;
            try {
                res[i] = runOnce7s2a(p, seeds[i], cfg, slog);
                ok[i] = 1;
            } catch (const exception& e) {
                lock_guard<mutex> lk(io);
                cerr << "[ERROR] seed " << seeds[i] << ": " << e.what() << '\n';
            }
            tl_bestByNfe = nullptr;
            lock_guard<mutex> lk(io);
            if (ok[i])
                cout << left << setw(8) << seeds[i] << " F=" << fixed << setprecision(6) << res[i].best_fitness
                     << " k*=" << setw(3) << res[i].best_dec.kStar << " conv=" << setw(7) << res[i].best_found_call
                     << " decodes=" << setw(7) << res[i].decode_calls << " trace=" << setw(7) << traces[i].size()
                     << " t=" << setprecision(1) << res[i].time_sec << "s\n" << flush;
        }
    };
    vector<thread> pool;
    for (int t = 0; t < threads; ++t) pool.emplace_back(worker);
    for (auto& th : pool) th.join();

    // ---------------- outputs (seed order, same format as the baselines) ----------------
    const string csvPath = "formal_B" + to_string(budget) + "_GA_DDQN.csv";
    ofstream csv(csvPath);
    csv << "Config,Seed,BestF,kStar,ConvCall,NFE_T1,NFE_T2,Decodes,TimeSec,UsedA1,UsedA2\n";
    fs::create_directories("convergence_curve");
    const string tracePath = "convergence_curve/formal_B" + to_string(budget) + "_GA_DDQN_convergence.csv";
    ofstream trace(tracePath);
    trace << "Algorithm,Seed,NFE,BestF\n";

    vector<double> fit;
    long long a1 = 0, a2 = 0;
    int bad = 0;
    for (size_t i = 0; i < S; ++i) {
        if (!ok[i]) { ++bad; continue; }
        const RunResult& r = res[i];
        long long u1 = 0, u2 = 0;
        for (int d = 0; d < 10; ++d) { u1 += r.act_used[d][OLD_A1_ID - 1]; u2 += r.act_used[d][OLD_A2_ID - 1]; }
        a1 += u1; a2 += u2;
        if (traces[i].size() != r.decode_calls) {
            cerr << "[WARN] seed " << seeds[i] << ": trace length " << traces[i].size()
                 << " != decodes " << r.decode_calls << '\n';
            ++bad;
        }
        csv << "GA_DDQN," << seeds[i] << ',' << fixed << setprecision(10) << r.best_fitness << ','
            << r.best_dec.kStar << ',' << r.best_found_call << ',' << r.nfe_to_t1 << ',' << r.nfe_to_t2 << ','
            << r.decode_calls << ',' << setprecision(3) << r.time_sec << ',' << u1 << ',' << u2 << '\n';
        for (size_t k = 0; k < traces[i].size(); ++k)
            trace << "GA_DDQN," << seeds[i] << ',' << (k + 1) << ',' << setprecision(10) << traces[i][k] << '\n';
        fit.push_back(r.best_fitness);
    }

    if (!fit.empty()) {
        const double n = (double)fit.size();
        const double mean = accumulate(fit.begin(), fit.end(), 0.0) / n;
        double ss = 0.0; for (double v : fit) ss += (v - mean) * (v - mean);
        const double sd = fit.size() > 1 ? sqrt(ss / (n - 1)) : 0.0;
        size_t bi = 0;
        for (size_t i = 0; i < S; ++i) if (ok[i] && res[i].best_fitness > res[bi].best_fitness) bi = i;
        cout << string(70, '-') << '\n'
             << "runs=" << fit.size() << "  mean=" << fixed << setprecision(6) << mean << "  std=" << sd
             << "  best=" << *max_element(fit.begin(), fit.end())
             << "  worst=" << *min_element(fit.begin(), fit.end()) << '\n'
             << "A2 share = " << setprecision(3) << (a1 + a2 ? (double)a2 / (a1 + a2) : 0.0) << '\n'
             << "best seed = " << seeds[bi] << "  k* = " << res[bi].best_dec.kStar << "\ndecoded S_X: ";
        for (int t = 0; t < (int)res[bi].best_dec.seq.size(); ++t) {
            cout << res[bi].best_dec.seq[t];
            if (t + 1 == res[bi].best_dec.kStar) cout << '|';
            cout << ' ';
        }
        cout << '\n';
    }
    cout << "\nSaved: " << csvPath << "\nConvergence: " << tracePath << '\n';
    return bad ? 2 : 0;
}
