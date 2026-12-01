#include <iostream>
#include <iomanip>
#include <vector>
#include <fstream>
#include <sstream>
#include <string>
#include <map>

#include "mboql_core.hpp"

using namespace std;
using namespace mboql;

// cd D:\c++\DDQN_Test
// cmake --build build --config Release
// .\build\Release\deskfan_mboql_tuned.exe 10000
//     參數 1 = NFE 預算（預設 40000）；輸出 formal_B<預算>_MBO_QL.csv
//     參數預設讀 mboql_grid_N100_B40000_ranked.csv 的第 1 列（analyze_mboql_grid.py 產生）
// .\build\Release\deskfan_mboql_tuned.exe 10000 1 3 1 10 0.9 0.3 1
//     手動指定：預算 variant k x m alpha gamma q0（會覆蓋 ranked CSV）
// ============================================================================
//  MBO-QL baseline（Yang et al., IEEE T-ASE 2026；改編為單目標）— 正式實驗
//  N = 100；30 個正式 seeds（與 QL-PSO、QL-GA、DMACO、GA+DDQN 相同）
// ============================================================================

static bool readRankedTop(const string& path, Params& p) {
    ifstream f(path);
    if (!f) return false;
    string header, row;
    if (!getline(f, header) || !getline(f, row)) return false;
    auto split = [](const string& s) {
        vector<string> v; string cur; stringstream ss(s);
        while (getline(ss, cur, ',')) v.push_back(cur);
        return v;
    };
    const auto H = split(header), V = split(row);
    map<string, string> kv;
    for (size_t i = 0; i < H.size() && i < V.size(); ++i) kv[H[i]] = V[i];
    for (const char* c : {"variant", "k", "x", "m", "alpha", "gamma", "q0"})
        if (!kv.count(c)) { cerr << "ranked CSV missing column " << c << "\n"; return false; }
    p.variant = (int)stod(kv["variant"]);
    p.k       = (int)stod(kv["k"]);
    p.x       = (int)stod(kv["x"]);
    p.m       = (int)stod(kv["m"]);
    p.alpha   = stod(kv["alpha"]);
    p.gamma   = stod(kv["gamma"]);
    p.q0      = stod(kv["q0"]);
    if (kv.count("mean")) cout << "(ranked CSV row 1: tuning mean=" << kv["mean"]
                               << ", std=" << (kv.count("std") ? kv["std"] : "?") << ")\n";
    return true;
}

int main(int argc, char** argv) {
    Params p;
    p.pop_size = 100;
    p.max_decode_calls = (argc >= 2) ? static_cast<size_t>(stoul(argv[1])) : 40000;

    const string rankedPath = "mboql_grid_N100_B40000_ranked.csv";
    if (argc >= 9) {
        p.variant = atoi(argv[2]); p.k = atoi(argv[3]); p.x = atoi(argv[4]); p.m = atoi(argv[5]);
        p.alpha = atof(argv[6]); p.gamma = atof(argv[7]); p.q0 = atof(argv[8]);
        cout << "Parameters from: command line\n";
    } else if (readRankedTop(rankedPath, p)) {
        cout << "Parameters from: " << rankedPath << " (row 1)\n";
    } else {
        cerr << "Cannot find " << rankedPath << ". Run deskfan_mboql_grid.exe and analyze_mboql_grid.py first,\n"
             << "or pass: deskfan_mboql_tuned.exe <budget> <variant> <k> <x> <m> <alpha> <gamma> <q0>\n";
        return 1;
    }
    p.check();

    const vector<unsigned> seeds = {
        12345, 23456, 34567, 45678, 56789,
        67890, 78901, 89012, 90123, 13579,
        24680, 35791, 46802, 57913, 68024,
        79135, 80246, 91357, 10468, 21579,
        32680, 43791, 54802, 65913, 76024,
        87135, 98246, 19357, 20468, 31579
    };

    cout << "MBO-QL baseline (Yang et al., IEEE T-ASE 2026; adapted to single objective)\n"
         << "variant=QL" << p.variant << " N=" << p.pop_size << " budget=" << p.max_decode_calls
         << " k=" << p.k << " x=" << p.x << " m=" << p.m
         << " alpha=" << p.alpha << " gamma=" << p.gamma << " q0=" << p.q0
         << "  (decodes per tour = " << p.decodesPerTour() << ")\n\n";

    cout << left << setw(10) << "Seed" << setw(16) << "Best F" << setw(8) << "k*"
         << setw(8) << "Tours" << setw(10) << "ConvTour" << setw(12) << "ConvCall"
         << setw(10) << "Decodes" << setw(10) << "Time(s)" << "\n";
    cout << string(84, '-') << "\n";

    vector<double> fit, times;
    RunResult best;
    array<long long, N_OPS> opTotal{};
    array<long long, 3> rwTotal{};

    const string csvPath = "formal_B" + to_string(p.max_decode_calls) + "_MBO_QL.csv";
    ofstream csv(csvPath);
    csv << "Config,Seed,BestF,kStar,ConvCall,NFE_T1,NFE_T2,Decodes,TimeSec" << '\n';
    for (unsigned seed : seeds) {
        RunResult r = runOnce(p, seed);
        csv << "MBO_QL," << seed << ',' << fixed << setprecision(10) << r.best_fitness << ','
            << r.best_dec.kStar << ',' << r.best_found_call << ',' << r.nfe_to_t1 << ','
            << r.nfe_to_t2 << ',' << r.decode_calls << ',' << setprecision(3) << r.time_sec << '\n';
        csv.flush();
        fit.push_back(r.best_fitness);
        times.push_back(r.time_sec);
        for (int a = 0; a < N_OPS; ++a) opTotal[a] += r.action_counts[a];
        for (int k = 0; k < 3; ++k) rwTotal[k] += r.reward_counts[k];

        cout << left << setw(10) << seed
             << setw(16) << fixed << setprecision(6) << r.best_fitness
             << setw(8) << r.best_dec.kStar << setw(8) << r.tours
             << setw(10) << r.best_found_tour << setw(12) << r.best_found_call
             << setw(10) << r.decode_calls << setw(10) << setprecision(3) << r.time_sec << "\n";

        if (r.best_fitness > best.best_fitness) best = std::move(r);
    }

    const double n = static_cast<double>(fit.size());
    const double mean = accumulate(fit.begin(), fit.end(), 0.0) / n;
    double ss = 0; for (double v : fit) ss += (v - mean) * (v - mean);
    const double sd = sqrt(ss / (n - 1));
    const double mt = accumulate(times.begin(), times.end(), 0.0) / n;

    cout << string(84, '-') << "\n";
    cout << "Mean      " << fixed << setprecision(6) << mean << "   mean time = " << setprecision(3) << mt << " s\n";
    cout << "STD       " << setprecision(6) << sd << "\n";

    cout << "\n=== Best Solution ===\n";
    cout << "best      = " << setprecision(6) << best.best_fitness << "\n";
    cout << "best seed = " << best.seed << "\n";
    cout << "k*        = " << best.best_dec.kStar << "\n";
    cout << "chromosome X: ";
    for (int v : best.best_chromosome) cout << v << ' ';
    cout << "\ndecoded S_X:  ";
    for (int t = 0; t < static_cast<int>(best.best_dec.seq.size()); ++t) {
        cout << best.best_dec.seq[t];
        if (t + 1 == best.best_dec.kStar) cout << '|';
        cout << ' ';
    }
    cout << "\n";

    const long long totA = accumulate(opTotal.begin(), opTotal.end(), 0LL);
    cout << "\n=== Operator usage (all seeds) ===\n";
    for (int a = 0; a < N_OPS; ++a)
        cout << "  " << setw(15) << opName(a) << " " << setw(9) << opTotal[a]
             << " (" << setprecision(1) << 100.0 * opTotal[a] / max(1LL, totA) << "%)\n";
    const long long totR = rwTotal[0] + rwTotal[1] + rwTotal[2];
    cout << "\n=== Reward distribution (all seeds) ===\n"
         << "  R=2 improved " << setprecision(1) << 100.0 * rwTotal[2] / max(1LL, totR) << "%"
         << "   R=1 equal " << 100.0 * rwTotal[1] / max(1LL, totR) << "%"
         << "   R=0 worse " << 100.0 * rwTotal[0] / max(1LL, totR) << "%\n";
    cout << "\nSaved: " << csvPath << "\n";
    return 0;
}
